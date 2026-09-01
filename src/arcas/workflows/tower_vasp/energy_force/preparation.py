"""현재 서버에서 Tower VASP energy/force 입력을 준비한다."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from arcas.calculations.calculation_identifiers import (
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.vasp.vasp_inputs import make_right_handed_cell_copy
from arcas.config import file_sha256, load_yaml_mapping, text_sha256
from arcas.storage import atoms_fingerprint, write_atomic_yaml
from arcas.storage.adsorption_traj_repository import ReconstructedAdsorptionFrame
from arcas.storage.vasp_validation_repository import (
    VaspValidationRepository,
    structure_from_prepared_frame_row,
)
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.bundle import (
    copy_tower_vasp_snapshot_files,
    create_nurion_bundle,
    find_arcas_git_repository,
    read_clean_arcas_git_identity,
)
from arcas.workflows.tower_vasp.energy_force.frame_sampling import (
    order_frame_rows,
    select_frame_rows_by_group,
    select_frame_rows_by_ids,
)
from arcas.workflows.tower_vasp.configuration import (
    EnergyForceVaspBundleConfig,
    TowerVaspConfig,
)


ENERGY_FORCE_VALIDATION_CASE_ID = "energy-force-validation"


def _source_input_paths(config: TowerVaspConfig) -> tuple[Path, ...]:
    """계산 코드와 실제로 읽은 설정/lookup source 경로를 고정한다.

    ``docs``와 ``tests``는 계산 결과를 바꾸지 않으므로 포함하지 않습니다. 모델 checkpoint
    본체의 hash는 SevenNet result에 별도로 기록하고, 여기서는 모델 경로를 정하는 artifact
    registry를 포함합니다.
    """

    root = find_arcas_git_repository()
    files = [
        root / "pyproject.toml",
        config.energy_force.source_path,
        config.nurion.source_path,
        config.vasp_protocol.source_path,
        config.calculation_source_path,
        config.anomaly_source_path,
        config.method_registry.source_path,
        config.batch_profiles.path,
        root / "resources" / "artifacts.yaml",
    ]
    files.extend(sorted((root / "src" / "arcas").rglob("*.py")))
    resolved = tuple(Path(path).expanduser().resolve() for path in files)
    missing = [str(path) for path in resolved if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Tower VASP source fingerprint inputs are missing: {missing}")
    return tuple(dict.fromkeys(resolved))


def calculate_arcas_source_tree_fingerprint(
    config: TowerVaspConfig,
) -> tuple[str, dict[str, str]]:
    """source path별 SHA256과 그 목록을 대표하는 SHA256을 반환한다."""

    root = find_arcas_git_repository()
    entries: dict[str, str] = {}
    for path in _source_input_paths(config):
        try:
            key = path.relative_to(root).as_posix()
        except ValueError:
            key = str(path)
        if key in entries:
            raise ValueError(f"duplicate source fingerprint key: {key}")
        entries[key] = file_sha256(path)
    canonical = "\n".join(f"{name}\0{entries[name]}" for name in sorted(entries))
    return text_sha256(canonical), entries


def copy_tower_vasp_config_snapshots(
    config: TowerVaspConfig,
    destination: Path,
) -> dict[str, str]:
    """prepare가 실제 읽은 YAML/lookup을 campaign 안에 byte-exact하게 복사한다."""

    sources = {
        "energy_force.yaml": config.energy_force.source_path,
        "nurion.yaml": config.nurion.source_path,
        "vasp_protocol.yaml": config.vasp_protocol.source_path,
        "execution.yaml": config.calculation_source_path,
        "anomalies.yaml": config.anomaly_source_path,
        "calculation_methods.yaml": config.method_registry.source_path,
        "execution_batch_profiles.yaml": config.batch_profiles.path,
    }
    return copy_tower_vasp_snapshot_files(sources, destination)


def _flatten_f64(values) -> list[float]:
    """좌표/cell/force 배열을 Arrow list column용 float list로 편다."""

    return np.asarray(values, dtype=np.float64).reshape(-1).tolist()


def _prepared_frame_row(
    frame: ReconstructedAdsorptionFrame,
    comparison: AtomicStructure,
    basis_permutation: tuple[int, int, int],
    campaign_id: str,
) -> dict[str, Any]:
    """복원 frame과 최종 comparison copy를 explicit prepared-frame row로 바꾼다."""

    source_initial = frame.initial_structure.to_atoms(copy=False)
    source_selected = frame.selected_structure.to_atoms(copy=False)
    comparison_atoms = comparison.to_atoms(copy=False)
    metadata = dict(frame.selected_structure.metadata)
    anomaly = dict(metadata["selected_frame_anomaly"])
    atom_indices = (
        comparison_atoms.get_array("atom_index")
        if comparison_atoms.has("atom_index")
        else np.arange(len(comparison_atoms), dtype=np.int32)
    )
    return {
        "campaign_id": campaign_id,
        "frame_id": str(comparison.structure_id),
        "surface_id": frame.surface_id,
        "adsorbate": frame.adsorbate,
        "source": frame.source,
        "config_idx": frame.config_idx,
        "frame_index": frame.frame_index,
        "source_row_index": frame.source_row_index,
        "row_name": frame.row_name,
        "shard": frame.shard,
        "trajectory_campaign": frame.trajectory_campaign,
        "n_frames": frame.n_frames,
        "n_steps": frame.n_steps,
        "in_db_position": frame.in_db_position,
        "is_fallback": frame.is_fallback,
        "is_screened_out": frame.is_screened_out,
        "source_anomaly_raw": frame.source_anomaly_raw,
        "selected_anomaly_primary_code": int(anomaly["primary_code"]),
        "selected_anomaly_detected_codes": [
            int(value) for value in anomaly["detected_codes"]
        ],
        "audit_membership_codes": [
            int(value) for value in metadata["audit_membership_codes"]
        ],
        "primary_parity_included": bool(metadata["primary_parity_included"]),
        "surface_reference": str(anomaly["surface_reference"]),
        "initial_adsorbate_bond_count": int(anomaly["initial_adsorbate_bond_count"]),
        "broken_adsorbate_bond_count": int(anomaly["broken_adsorbate_bond_count"]),
        "adsorbate_min_height_from_surface_top_A": float(
            anomaly["adsorbate_min_height_from_surface_top_A"]
        ),
        "adsorbate_max_depth_below_surface_bottom_A": float(
            anomaly["adsorbate_max_depth_below_surface_bottom_A"]
        ),
        "surface_new_bond_count": int(anomaly["surface_new_bond_count"]),
        "surface_lost_bond_count": int(anomaly["surface_lost_bond_count"]),
        "tag_source": frame.tag_source,
        "adsorbate_smiles": frame.adsorbate_smiles,
        "atomic_numbers": np.asarray(comparison_atoms.numbers, dtype=np.int16).tolist(),
        "atom_indices": np.asarray(atom_indices, dtype=np.int32).tolist(),
        "tags": np.asarray(comparison_atoms.get_tags(), dtype=np.int8).tolist(),
        "initial_positions_A": _flatten_f64(source_initial.positions),
        "source_selected_positions_A": _flatten_f64(source_selected.positions),
        "comparison_positions_A": _flatten_f64(comparison_atoms.positions),
        "source_cell_A": _flatten_f64(source_selected.cell.array),
        "comparison_cell_A": _flatten_f64(comparison_atoms.cell.array),
        "source_pbc": np.asarray(source_selected.pbc, dtype=bool).tolist(),
        "comparison_pbc": np.asarray(comparison_atoms.pbc, dtype=bool).tolist(),
        "source_to_comparison_cell_basis_permutation": list(basis_permutation),
        "trajectory_file_path": frame.trajectory_file_path,
        "trajectory_file_size": frame.trajectory_file_size,
        "trajectory_file_mtime_ns": frame.trajectory_file_mtime_ns,
        "trajectory_file_num_rows": frame.trajectory_file_num_rows,
        "trajectory_file_num_row_groups": frame.trajectory_file_num_row_groups,
        "trajectory_schema_text_sha256": frame.trajectory_schema_text_sha256,
        "static_structure_file_path": frame.static_structure_file_path,
        "static_structure_file_size": frame.static_structure_file_size,
        "static_structure_file_mtime_ns": frame.static_structure_file_mtime_ns,
        "static_structure_file_num_rows": frame.static_structure_file_num_rows,
        "static_structure_file_num_row_groups": frame.static_structure_file_num_row_groups,
        "static_structure_schema_text_sha256": frame.static_structure_schema_text_sha256,
        "initial_content_sha256": frame.initial_content_sha256,
        "source_selected_content_sha256": frame.selected_content_sha256,
        "comparison_content_sha256": atoms_fingerprint(comparison_atoms),
    }


def build_energy_force_comparison_structures(
    frames: Iterable[ReconstructedAdsorptionFrame],
    config: TowerVaspConfig,
) -> tuple[tuple[AtomicStructure, ...], tuple[dict[str, Any], ...]]:
    """source TTF frame을 동일 좌표의 right-handed TTT comparison copy로 만든다."""

    structures: list[AtomicStructure] = []
    rows: list[dict[str, Any]] = []
    for frame in frames:
        source_atoms = frame.selected_structure.to_atoms()
        source_atoms.set_pbc(config.energy_force.comparison_pbc)
        candidate = AtomicStructure(
            source_atoms,
            structure_id=frame.selected_structure.structure_id,
            metadata=frame.selected_structure.metadata,
        )
        comparison, permutation = make_right_handed_cell_copy(
            candidate,
            config.vasp_protocol,
        )
        structures.append(comparison)
        rows.append(
            _prepared_frame_row(
                frame,
                comparison,
                permutation,
                config.energy_force.campaign_id,
            )
        )
    return tuple(structures), tuple(rows)


def build_sevennet_result_rows(
    results,
    campaign_id: str,
) -> tuple[dict[str, Any], ...]:
    """기존 ``SinglePointResult``를 Tower VASP의 고정 Arrow schema로 변환한다."""

    rows: list[dict[str, Any]] = []
    for result in results:
        if result.calculation_id is None or result.run_id is None or result.structure_id is None:
            raise ValueError("Tower VASP SevenNet result requires calculation/run/structure IDs")
        if result.forces_eV_A is None or result.mobility_mask is None:
            raise ValueError("Tower VASP SevenNet result requires full forces and mobility mask")
        rows.append(
            {
                "campaign_id": campaign_id,
                "frame_id": result.structure_id,
                "calculation_id": result.calculation_id,
                "run_id": result.run_id,
                "structure_id": result.structure_id,
                "task": result.task.value,
                "purpose": result.purpose.value,
                "case_id": result.case_id,
                "method_id": result.method_id,
                "protocol_id": result.protocol_id,
                "status": result.status.value,
                "natoms": result.natoms,
                "energy_eV": result.energy_eV,
                "forces_eV_A": _flatten_f64(result.forces_eV_A),
                "mobility_mask": np.asarray(result.mobility_mask, dtype=bool).tolist(),
                "profile_id": result.profile_id,
                "profile_validation_status": result.profile_validation_status,
                "requested_batch_size": result.requested_batch_size,
                "actual_batch_size": result.actual_batch_size,
                "method_registry_sha256": result.method_registry_sha256,
                "batch_profile_sha256": result.batch_profile_sha256,
                "model_artifact_id": result.model_artifact_id,
                "model_artifact_sha256": result.model_artifact_sha256,
            }
        )
    return tuple(rows)


def build_vasp_task_rows(
    structures: Iterable[AtomicStructure],
    config: TowerVaspConfig,
    *,
    campaign_id: str | None = None,
    input_part_reference_by_frame_id: Mapping[str, str] | None = None,
):
    """comparison structure마다 VASP static task/run ID와 정확한 input part를 고정한다."""

    selected_campaign_id = config.energy_force.campaign_id if campaign_id is None else campaign_id
    if not selected_campaign_id:
        raise ValueError("VASP task campaign_id cannot be empty")
    rows = []
    for structure in structures:
        if structure.structure_id is None:
            raise ValueError("Tower VASP comparison structure requires structure_id")
        if input_part_reference_by_frame_id is None:
            input_part_reference = "inputs/prepared_frames/part-prepare.parquet"
        else:
            try:
                input_part_reference = str(
                    input_part_reference_by_frame_id[structure.structure_id]
                )
            except KeyError as exc:
                raise ValueError(
                    f"prepared-frame part is missing for {structure.structure_id}"
                ) from exc
        task_id = make_calculation_id(
            structure.structure_id,
            CalculationTask.SINGLE_POINT_WITH_FORCES,
            ENERGY_FORCE_VALIDATION_CASE_ID,
            config.vasp_protocol.method_id,
            config.vasp_protocol.protocol_id,
        )
        rows.append(
            {
                "campaign_id": selected_campaign_id,
                "task_id": task_id,
                "run_id": make_run_id(task_id, 1),
                "frame_id": structure.structure_id,
                "vasp_protocol_id": config.vasp_protocol.protocol_id,
                "attempt": 1,
                "input_part_reference": input_part_reference,
            }
        )
    return tuple(rows)


def _prepared_frame_part_plan(
    rows: Sequence[Mapping[str, Any]],
    rows_per_part: int,
) -> tuple[tuple[str, tuple[dict[str, Any], ...]], ...]:
    """prepared frame을 YAML 크기대로 나누고 part 이름을 결정론적으로 부여한다."""

    if rows_per_part < 1:
        raise ValueError("prepared frame rows_per_part must be positive")
    ordered = order_frame_rows(rows)
    return tuple(
        (
            f"prepare-{start // rows_per_part:05d}",
            tuple(ordered[start : start + rows_per_part]),
        )
        for start in range(0, len(ordered), rows_per_part)
    )


def _load_explicit_frame_ids(path: Path) -> tuple[str, ...]:
    """paired benchmark용 명시적 frame ID YAML을 엄격한 단일 schema로 읽는다."""

    document = load_yaml_mapping(path)
    if document.get("schema_version") != 1:
        raise ValueError("explicit frame ID YAML requires schema_version: 1")
    values = document.get("frame_ids")
    if not isinstance(values, list):
        raise ValueError("explicit frame ID YAML requires a frame_ids list")
    return tuple(str(value) for value in values)


def _write_vasp_bundle_config_snapshots(
    tower_config: TowerVaspConfig,
    bundle_config: EnergyForceVaspBundleConfig,
    destination: Path,
) -> dict[str, str]:
    """이번 VASP campaign의 계산 설정과 누리온 template을 한 directory에 고정한다.

    ReferencePool의 energy-force YAML에서 구조 source·비교 protocol은 그대로 가져오되,
    campaign ID·VASP 표본 수·selection seed만 이번 bundle YAML 값으로 바꿉니다. 이 세 값은
    물리 상수가 아니라 campaign provenance이므로 새 bundle의 정본과 일치해야 합니다.
    """

    if any(destination.iterdir()):
        raise FileExistsError(f"config snapshot directory is not empty: {destination}")
    shutil.copyfile(bundle_config.source_path, destination / "bundle_config.yaml")
    if bundle_config.frame_ids_path is not None:
        shutil.copyfile(bundle_config.frame_ids_path, destination / "frame_ids.yaml")

    energy_document = load_yaml_mapping(tower_config.energy_force.source_path)
    energy_document["campaign_id"] = bundle_config.campaign_id
    comparison = energy_document.get("comparison")
    if not isinstance(comparison, dict):
        raise ValueError("ReferencePool energy_force.yaml has no comparison mapping")
    # protocol override campaign에서도 snapshot이 자기완결·자기일관이 되도록, 실제 로드된
    # protocol의 신원을 snapshot에 기록한다 (sibling vasp_protocol.yaml과 항상 일치).
    energy_document["comparison"] = {
        **comparison,
        "vasp_protocol_id": tower_config.vasp_protocol.protocol_id,
        "vasp_protocol_config": tower_config.energy_force.vasp_protocol_config,
    }
    if tower_config.energy_force.source_type == "adsorption_trajectory":
        sampling = energy_document.get("sampling")
        if not isinstance(sampling, dict):
            raise ValueError("ReferencePool energy_force.yaml has no sampling mapping")
        energy_document["sampling"] = {
            **sampling,
            "base_seed": bundle_config.selection_seed,
            "datapoints_per_adsorbate": dict(bundle_config.datapoints_per_group),
        }
    # structure_db 갈래의 pool 설정에는 sampling 절이 없다. 이번 campaign의 표본 선택은
    # 같은 snapshot 디렉터리의 bundle_config.yaml이 정본으로 보존한다.
    write_atomic_yaml(
        destination / "energy_force.yaml",
        energy_document,
        replace_existing=False,
    )

    sources = {
        "vasp_protocol.yaml": tower_config.vasp_protocol.source_path,
        "execution.yaml": tower_config.calculation_source_path,
        "anomalies.yaml": tower_config.anomaly_source_path,
        "calculation_methods.yaml": tower_config.method_registry.source_path,
        "execution_batch_profiles.yaml": tower_config.batch_profiles.path,
    }
    for name, source in sources.items():
        shutil.copyfile(source, destination / name)

    # 이 파일은 archive 생성·자체 검증에 쓰는 준비 시점 template입니다. 누리온에서 실제로
    # 사용할 PBS/runtime 정책은 submit-bundle의 외부 YAML을 runtime/nurion.yaml로 따로
    # 고정합니다. 두 파일의 역할을 이름으로 구분해 live site 설정을 bundle이 덮지 못하게 합니다.
    shutil.copyfile(
        tower_config.nurion.source_path,
        destination / "nurion_template.yaml",
    )
    return {
        path.name: file_sha256(path)
        for path in sorted(destination.iterdir())
        if path.is_file()
    }


def _reference_pool_input_hashes(reference_pool_directory: Path) -> dict[str, str]:
    """ReferencePool에서 실제 소비한 manifest·Parquet·provenance의 SHA256을 계산한다."""

    paths = [reference_pool_directory / "manifest.yaml"]
    paths.extend(
        sorted(
            path
            for directory in (
                reference_pool_directory / "inputs/frames",
                reference_pool_directory / "inputs/prepared_frames",
                reference_pool_directory / "inputs/sevennet_results",
            )
            if directory.is_dir()
            for path in directory.glob("part-*.parquet")
        )
    )
    paths.extend(
        sorted((reference_pool_directory / "provenance").glob("gpu-shard-*.yaml"))
    )
    source_files = reference_pool_directory / "provenance/source_files.yaml"
    if source_files.is_file():
        paths.append(source_files)
    unique_paths = tuple(dict.fromkeys(path.resolve() for path in paths))
    missing = [str(path) for path in unique_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"ReferencePool provenance inputs are missing: {missing}")
    return {
        path.relative_to(reference_pool_directory).as_posix(): file_sha256(path)
        for path in unique_paths
    }


def _validate_reference_pool(
    bundle_config: EnergyForceVaspBundleConfig,
    tower_config: TowerVaspConfig,
) -> tuple[
    VaspValidationRepository,
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    dict[str, Any],
    dict[str, str],
]:
    """ReferencePool 전체의 ID·개수·PBC·energy·force·hash 계약을 read-only로 검사한다."""

    root = bundle_config.reference_pool_directory
    repository = VaspValidationRepository.open_existing(root)
    manifest = load_yaml_mapping(root / "manifest.yaml")
    if manifest.get("validation_type") != "energy_force_reference_pool":
        raise ValueError("input directory is not an energy-force ReferencePool")
    if manifest.get("status") not in {"prepared", "complete"}:
        raise ValueError(f"ReferencePool has unsupported status: {manifest.get('status')!r}")
    # 검사 루프는 공유 컬럼만 사용하므로 pool 종류가 달라도 하나다. 그룹 컬럼과 manifest
    # 개수 키만 출처에 따라 다르다 (HEC 계획서 §4.3 분기 2).
    is_structure_db = repository.structure_source == "structure_db"
    group_column = "source_label" if is_structure_db else "adsorbate"
    counts_key = (
        "reference_datapoints_per_source_label"
        if is_structure_db
        else "reference_datapoints_per_adsorbate"
    )

    frame_rows = order_frame_rows(repository.read_prepared_frames().to_pylist())
    result_rows = order_frame_rows(repository.read_sevennet_results().to_pylist())
    frame_ids = tuple(str(row["frame_id"]) for row in frame_rows)
    result_ids = tuple(str(row["frame_id"]) for row in result_rows)
    if frame_ids != result_ids:
        raise ValueError("ReferencePool prepared-frame and SevenNet frame IDs differ")

    available_raw = manifest.get(counts_key)
    if not isinstance(available_raw, Mapping):
        raise ValueError(f"ReferencePool manifest lacks {counts_key}")
    available = {str(label): int(count) for label, count in available_raw.items()}
    actual_counts = Counter(str(row[group_column]) for row in frame_rows)
    expected_total = sum(available.values())
    if (
        len(frame_rows) != expected_total
        or len(result_rows) != expected_total
        or dict(actual_counts) != available
        or int(manifest.get("prepared_frame_count", -1)) != expected_total
    ):
        raise ValueError(
            "ReferencePool manifest/counts do not match stored rows: "
            f"manifest={available}, actual={dict(actual_counts)}"
        )
    missing_groups = sorted(
        set(bundle_config.datapoints_per_group).difference(available)
    )
    if missing_groups:
        raise ValueError(
            f"ReferencePool lacks requested groups: {missing_groups}"
        )
    too_large = {
        label: count
        for label, count in bundle_config.datapoints_per_group.items()
        if count > available[label]
    }
    if too_large:
        raise ValueError(f"VASP sample exceeds ReferencePool quota: {too_large}")

    result_by_id = {str(row["frame_id"]): row for row in result_rows}
    required_hash_fields = (
        "method_registry_sha256",
        "batch_profile_sha256",
        "model_artifact_sha256",
    )
    for frame in frame_rows:
        frame_id = str(frame["frame_id"])
        result = result_by_id[frame_id]
        natoms = len(frame["atomic_numbers"])
        if natoms < 1 or int(result["natoms"]) != natoms:
            raise ValueError(f"ReferencePool natoms mismatch for {frame_id}")
        if not bool(frame["primary_parity_included"]):
            raise ValueError(f"ReferencePool contains a non-primary frame: {frame_id}")
        if tuple(bool(value) for value in frame["comparison_pbc"]) != (True, True, True):
            raise ValueError(f"ReferencePool comparison PBC is not TTT: {frame_id}")
        positions = np.asarray(frame["comparison_positions_A"], dtype=float)
        cell = np.asarray(frame["comparison_cell_A"], dtype=float)
        indices = np.asarray(frame["atom_indices"], dtype=int)
        if (
            positions.size != 3 * natoms
            or cell.size != 9
            or not np.isfinite(positions).all()
            or not np.isfinite(cell).all()
            or not np.array_equal(np.sort(indices), np.arange(natoms))
        ):
            raise ValueError(f"ReferencePool structure arrays are invalid: {frame_id}")
        forces = np.asarray(result["forces_eV_A"], dtype=float)
        if (
            result["status"] != "success"
            or result["method_id"] != tower_config.energy_force.sevennet_method_id
            or result["protocol_id"]
            != tower_config.calculation.single_point.with_forces_protocol_id
            or forces.size != 3 * natoms
            or not np.isfinite(forces).all()
            or not np.isfinite(float(result["energy_eV"]))
        ):
            raise ValueError(f"ReferencePool SevenNet result is invalid: {frame_id}")
        for field in required_hash_fields:
            value = str(result.get(field, ""))
            if len(value) != 64:
                raise ValueError(f"ReferencePool {field} is missing for {frame_id}")
        if not str(result.get("model_artifact_id", "")).strip():
            raise ValueError(f"ReferencePool model artifact ID is missing: {frame_id}")
        if is_structure_db:
            # bundle 재검증에서도 재계산-저장 energy 정합이 다시 확인되게 한다 (결정 10).
            tolerance = float(tower_config.energy_force.stored_energy_tolerance_eV)
            difference = abs(
                float(result["energy_eV"])
                - float(frame["stored_sevennet_total_energy_eV"])
            )
            if not difference <= tolerance:
                raise ValueError(
                    "ReferencePool recomputed energy disagrees with stored scalar "
                    f"for {frame_id}: |dE|={difference:.6g} eV > {tolerance:g} eV"
                )

    hashes = _reference_pool_input_hashes(root)
    result_parts = sorted((root / "inputs/sevennet_results").glob("part-*.parquet"))
    for part in result_parts:
        part_name = part.stem.removeprefix("part-")
        provenance_path = root / "provenance" / f"{part_name}.yaml"
        provenance = load_yaml_mapping(provenance_path)
        if provenance.get("part_sha256") != file_sha256(part):
            raise ValueError(f"ReferencePool result part hash mismatch: {part.name}")
    source_tree_hash = str(manifest.get("source_tree_sha256", ""))
    if len(source_tree_hash) != 64:
        raise ValueError("ReferencePool manifest lacks source_tree_sha256")
    return repository, frame_rows, result_rows, manifest, hashes


def _selected_bundle_rows(
    frame_rows: Sequence[Mapping[str, Any]],
    result_rows: Sequence[Mapping[str, Any]],
    bundle_config: EnergyForceVaspBundleConfig,
    tower_config: TowerVaspConfig,
    *,
    group_column: str,
) -> tuple[
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    tuple[tuple[str, tuple[dict[str, Any], ...]], ...],
]:
    """고정 pool에서 표본을 고르고 세 table의 campaign ID를 새 ID로 맞춘다."""

    if bundle_config.frame_ids_path is None:
        selected_source_frames = select_frame_rows_by_group(
            frame_rows,
            bundle_config.datapoints_per_group,
            bundle_config.selection_seed,
            group_column=group_column,
        )
    else:
        selected_source_frames = select_frame_rows_by_ids(
            frame_rows,
            _load_explicit_frame_ids(bundle_config.frame_ids_path),
        )
        selected_counts = Counter(
            str(row[group_column]) for row in selected_source_frames
        )
        if dict(selected_counts) != dict(bundle_config.datapoints_per_group):
            raise ValueError(
                "explicit frame IDs do not match datapoints_per_group: "
                f"selected={dict(selected_counts)}, "
                f"requested={dict(bundle_config.datapoints_per_group)}"
            )
    selected_frames = tuple(
        {**row, "campaign_id": bundle_config.campaign_id}
        for row in selected_source_frames
    )
    result_by_id = {str(row["frame_id"]): row for row in result_rows}
    selected_results = tuple(
        {
            **result_by_id[str(frame["frame_id"])],
            "campaign_id": bundle_config.campaign_id,
        }
        for frame in selected_frames
    )
    structures = tuple(
        structure_from_prepared_frame_row(row) for row in selected_frames
    )
    part_plan = _prepared_frame_part_plan(
        selected_frames,
        bundle_config.prepared_frames_per_part,
    )
    part_reference_by_frame_id = {
        str(row["frame_id"]): f"inputs/prepared_frames/part-{part_name}.parquet"
        for part_name, part_rows in part_plan
        for row in part_rows
    }
    tasks = build_vasp_task_rows(
        structures,
        tower_config,
        campaign_id=bundle_config.campaign_id,
        input_part_reference_by_frame_id=part_reference_by_frame_id,
    )
    return selected_frames, selected_results, tasks, part_plan


def create_energy_force_vasp_bundle(
    *,
    config_path: str | Path,
) -> Path:
    """완성된 SevenNet ReferencePool에서 검증된 누리온 VASP bundle을 만든다.

    입력값
    ------
    config_path
        EnergyForceVaspBundleConfig 형식의 YAML 경로입니다.

    기능
    ----
    ReferencePool을 수정하지 않고 전체 무결성을 먼저 검사한 뒤, 흡착종별 seeded 표본을
    선택합니다. 선택 구조·기존 SevenNet 결과·VASP task·설정·Git provenance를 sibling 임시
    directory에 기록하고 tgz를 다시 검증한 뒤에만 최종 경로로 원자적으로 이동합니다.

    반환값
    ------
    누리온으로 전달할 campaign_id.tgz의 절대 Path입니다.

    주의
    ------
    이 함수는 SevenNet이나 VASP를 새로 계산하지 않습니다. ARCAS Git worktree가 dirty이면
    같은 commit으로 다른 코드가 실행되는 것을 막기 위해 시작 전에 중단합니다.
    """

    bundle_config = EnergyForceVaspBundleConfig.from_yaml(config_path)
    project_root = find_arcas_git_repository()
    git = read_clean_arcas_git_identity(project_root)

    pool_energy_config = (
        bundle_config.reference_pool_directory / "configs/energy_force.yaml"
    )
    if not pool_energy_config.is_file():
        raise FileNotFoundError(pool_energy_config)
    source_tower_config = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=pool_energy_config,
    )
    if bundle_config.vasp_protocol_config is not None:
        # 같은 pool에서 protocol만 다른 campaign(ISPIN=2 paired 등). protocol을 바꿔치운
        # 뒤 dataclasses.replace가 __post_init__을 다시 실행하므로 method·protocol_type·
        # KPAR/NCORE 교차검증이 전부 재적용된다 — 검증을 우회하는 입구가 아니다.
        from dataclasses import replace as dataclass_replace

        from arcas.calculations.vasp.vasp_config import VaspProtocolConfig

        override_protocol = VaspProtocolConfig.from_yaml(
            bundle_config.vasp_protocol_config
        )
        workflow = source_tower_config.energy_force_workflow
        if workflow is None:
            raise ValueError("protocol override requires an energy-force campaign")
        source_tower_config = dataclass_replace(
            source_tower_config,
            vasp_protocol=override_protocol,
            campaign=dataclass_replace(
                source_tower_config.campaign,
                vasp_protocol_id=override_protocol.protocol_id,
            ),
            energy_force_workflow=dataclass_replace(
                workflow,
                validation=dataclass_replace(
                    workflow.validation,
                    vasp_protocol_id=override_protocol.protocol_id,
                    vasp_protocol_config=str(bundle_config.vasp_protocol_config),
                ),
            ),
        )
    starting_source_hash, source_entries = calculate_arcas_source_tree_fingerprint(
        source_tower_config
    )
    (
        pool_repository,
        frame_rows,
        result_rows,
        pool_manifest,
        pool_input_hashes,
    ) = _validate_reference_pool(bundle_config, source_tower_config)
    campaign_structure_source = pool_repository.structure_source
    group_column = (
        "source_label" if campaign_structure_source == "structure_db" else "adsorbate"
    )
    selected_frames, selected_results, task_rows, prepared_frame_parts = _selected_bundle_rows(
        frame_rows,
        result_rows,
        bundle_config,
        source_tower_config,
        group_column=group_column,
    )

    bundle_config.local_run_directory.mkdir(parents=True, exist_ok=True)
    bundle_config.outgoing_directory.mkdir(parents=True, exist_ok=True)
    campaign = bundle_config.campaign_directory
    bundle = bundle_config.bundle_path
    if campaign.exists() or bundle.exists():
        raise FileExistsError(
            f"campaign or bundle already exists: {campaign}, {bundle}"
        )

    campaign_staging_parent = Path(
        tempfile.mkdtemp(
            prefix=f".{bundle_config.campaign_id}-",
            dir=bundle_config.local_run_directory,
        )
    )
    bundle_staging_parent = Path(
        tempfile.mkdtemp(
            prefix=f".{bundle_config.campaign_id}-",
            dir=bundle_config.outgoing_directory,
        )
    )
    staged_campaign = campaign_staging_parent / bundle_config.campaign_id
    staged_bundle = bundle_staging_parent / bundle.name
    campaign_was_committed = False
    try:
        repository = VaspValidationRepository.create_new(
            staged_campaign,
            structure_source=campaign_structure_source,
            calculation_type="energy_force_validation",
        )
        config_hashes = _write_vasp_bundle_config_snapshots(
            source_tower_config,
            bundle_config,
            staged_campaign / "configs",
        )
        runtime_tower_config = TowerVaspConfig.from_yaml_paths(
            energy_force_config_path=staged_campaign / "configs/energy_force.yaml",
            nurion_config_path=staged_campaign / "configs/nurion_template.yaml",
            vasp_protocol_config_path=(
                staged_campaign / "configs/vasp_protocol.yaml"
            ),
            calculation_config_path=staged_campaign / "configs/execution.yaml",
            anomaly_config_path=staged_campaign / "configs/anomalies.yaml",
            method_registry_path=(
                staged_campaign / "configs/calculation_methods.yaml"
            ),
            batch_profile_path=(
                staged_campaign / "configs/execution_batch_profiles.yaml"
            ),
        )
        for part_name, part_rows in prepared_frame_parts:
            repository.write_prepared_frames(part_name, part_rows)
        repository.write_sevennet_results("prepare", selected_results)
        repository.write_tasks("prepare", task_rows)

        selected_ids = tuple(str(row["frame_id"]) for row in selected_frames)
        selected_counts = Counter(str(row[group_column]) for row in selected_frames)
        producer_git = pool_manifest.get("git")
        producer_commit = (
            producer_git.get("commit")
            if isinstance(producer_git, Mapping)
            else None
        )
        arcas_source = {
            **git,
            "source_tree_sha256": starting_source_hash,
        }
        write_atomic_yaml(
            staged_campaign / "provenance/arcas_git.yaml",
            {"schema_version": 1, **arcas_source},
            replace_existing=False,
        )
        write_atomic_yaml(
            staged_campaign / "provenance/reference_pool.yaml",
            {
                "schema_version": 1,
                "reference_pool_directory": str(
                    bundle_config.reference_pool_directory
                ),
                "manifest_sha256": file_sha256(
                    bundle_config.reference_pool_directory / "manifest.yaml"
                ),
                "producer_arcas_commit": producer_commit,
                "producer_source_tree_sha256": pool_manifest[
                    "source_tree_sha256"
                ],
                "producer_identity_status": (
                    "git_commit_recorded"
                    if producer_commit
                    else "legacy_source_tree_hash_only"
                ),
                "model_artifact_ids": sorted(
                    {
                        str(row["model_artifact_id"])
                        for row in result_rows
                    }
                ),
            },
            replace_existing=False,
        )
        write_atomic_yaml(
            staged_campaign / "provenance/input_hashes.yaml",
            {
                "schema_version": 1,
                "reference_pool_file_sha256": pool_input_hashes,
                "bundle_config_sha256": file_sha256(bundle_config.source_path),
                "arcas_source_file_sha256": source_entries,
            },
            replace_existing=False,
        )
        manifest = {
            "schema_version": 1,
            "validation_type": "energy_force",
            "structure_source": campaign_structure_source,
            "campaign_id": bundle_config.campaign_id,
            "status": "ready_for_nurion",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "comparison": {
                "sevennet_method_id": (
                    runtime_tower_config.energy_force.sevennet_method_id
                ),
                "sevennet_protocol_id": (
                    runtime_tower_config.calculation.single_point.with_forces_protocol_id
                ),
                "vasp_method_id": runtime_tower_config.vasp_protocol.method_id,
                "vasp_protocol_id": runtime_tower_config.vasp_protocol.protocol_id,
                "source_pbc": list(
                    runtime_tower_config.energy_force.source_pbc
                ),
                "comparison_pbc": list(
                    runtime_tower_config.energy_force.comparison_pbc
                ),
                "primary_energy_target": "vasp_e0_per_atom_eV",
                "energy_unit": "eV/atom",
                "force_unit": "eV/A",
                "raw_total_energy_preserved": True,
            },
            "sampling": {
                "selection_policy": (
                    "explicit_frame_ids"
                    if bundle_config.frame_ids_path is not None
                    else "deterministic_per_group_without_replacement"
                ),
                "selection_seed": bundle_config.selection_seed,
                "frame_ids_source_sha256": (
                    None
                    if bundle_config.frame_ids_path is None
                    else file_sha256(bundle_config.frame_ids_path)
                ),
                "requested_datapoints_per_group": dict(
                    bundle_config.datapoints_per_group
                ),
                "selected_datapoints_per_group": dict(selected_counts),
                "selected_frame_ids_sha256": text_sha256(
                    "\n".join(selected_ids)
                ),
            },
            "counts": {
                "prepared_frames": len(selected_frames),
                "sevennet_results": len(selected_results),
                "vasp_tasks": len(task_rows),
            },
            "config_snapshot_sha256": config_hashes,
            "reference_pool": {
                "manifest_sha256": file_sha256(
                    bundle_config.reference_pool_directory / "manifest.yaml"
                ),
                "producer_source_tree_sha256": pool_manifest[
                    "source_tree_sha256"
                ],
            },
            "arcas_source": arcas_source,
        }
        write_atomic_yaml(
            staged_campaign / "manifest.yaml",
            manifest,
            replace_existing=False,
        )
        ending_source_hash, ending_entries = calculate_arcas_source_tree_fingerprint(
            source_tower_config
        )
        if (
            ending_source_hash != starting_source_hash
            or ending_entries != source_entries
        ):
            raise RuntimeError(
                "ARCAS source changed during VASP bundle creation"
            )

        create_nurion_bundle(
            staged_campaign,
            staged_bundle,
            runtime_tower_config,
        )
        os.replace(staged_campaign, campaign)
        campaign_was_committed = True
        os.replace(staged_bundle, bundle)
    except Exception:
        if campaign_was_committed and campaign.exists() and not bundle.exists():
            shutil.rmtree(campaign)
        raise
    finally:
        shutil.rmtree(campaign_staging_parent, ignore_errors=True)
        shutil.rmtree(bundle_staging_parent, ignore_errors=True)
    return bundle


__all__ = [
    "ENERGY_FORCE_VALIDATION_CASE_ID",
    "build_energy_force_comparison_structures",
    "build_sevennet_result_rows",
    "build_vasp_task_rows",
    "calculate_arcas_source_tree_fingerprint",
    "copy_tower_vasp_config_snapshots",
    "create_energy_force_vasp_bundle",
]
