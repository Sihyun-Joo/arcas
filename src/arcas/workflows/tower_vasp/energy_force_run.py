"""Tower VASP energy/force 검증의 현재 서버 준비 workflow."""

from __future__ import annotations

import shutil
import subprocess
import sys
import os
import time
import getpass
import yaml
import importlib.metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from arcas.calculations.calculation_identifiers import (
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.execution import CalculationExecutor
from arcas.calculations.vasp.vasp_inputs import make_right_handed_cell_copy
from arcas.calculations.vasp.vasp_inputs import build_potcar_snapshot
from arcas.config import file_sha256, text_sha256
from arcas.storage import atoms_fingerprint, write_atomic_yaml
from arcas.storage.adsorption_trajectory_repository import (
    AdsorptionTrajectoryRepository,
    ReconstructedAdsorptionFrame,
)
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.energy_force_sampling import (
    select_energy_force_frames,
)
from arcas.workflows.tower_vasp.tower_vasp_bundle import create_nurion_bundle
from arcas.workflows.tower_vasp.tower_vasp_bundle import extract_nurion_bundle
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig
from arcas.workflows.tower_vasp.tower_vasp_config import (
    NurionConfig,
    pbs_walltime_seconds,
)


_CASE_ID = "energy-force-validation"


def _project_root() -> Path:
    """설치 전 exact wheel을 만들 현재 ARCAS 저장소 root를 반환한다."""

    return Path(__file__).resolve().parents[4]


def _source_input_paths(config: TowerVaspConfig) -> tuple[Path, ...]:
    """계산 코드와 실제로 읽은 설정/lookup source 경로를 고정한다.

    ``docs``와 ``tests``는 계산 결과를 바꾸지 않으므로 포함하지 않습니다. 모델 checkpoint
    본체의 hash는 SevenNet result에 별도로 기록하고, 여기서는 모델 경로를 정하는 artifact
    registry를 포함합니다.
    """

    root = _project_root()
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


def _source_tree_fingerprint(config: TowerVaspConfig) -> tuple[str, dict[str, str]]:
    """source path별 SHA256과 그 목록을 대표하는 SHA256을 반환한다."""

    root = _project_root()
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


def _git_provenance(root: Path) -> dict[str, Any]:
    """현재 source snapshot의 Git commit과 dirty 여부를 기록한다.

    Git 저장소가 아닌 exported source도 wheel로 고정할 수 있으므로 그 경우에는 오류 대신
    ``available=false``를 기록합니다. Git 명령은 source를 변경하지 않습니다.
    """

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"available": False, "commit": None, "dirty": None}
    return {"available": True, "commit": commit, "dirty": bool(status)}


def _installed_version(distribution_name: str) -> str | None:
    """build 환경 package version을 반환하고 설치되지 않았으면 ``None``을 기록한다."""

    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _copy_config_snapshots(config: TowerVaspConfig, destination: Path) -> dict[str, str]:
    """prepare가 실제 읽은 YAML/lookup을 campaign 안에 byte-exact하게 복사한다."""

    sources = {
        "energy_force.yaml": config.energy_force.source_path,
        "nurion.yaml": config.nurion.source_path,
        "oc20_rpbe_d3_static.yaml": config.vasp_protocol.source_path,
        "execution.yaml": config.calculation_source_path,
        "anomalies.yaml": config.anomaly_source_path,
        "calculation_methods.yaml": config.method_registry.source_path,
        "execution_batch_profiles.yaml": config.batch_profiles.path,
    }
    hashes: dict[str, str] = {}
    for name, source in sources.items():
        target = destination / name
        if target.exists():
            raise FileExistsError(target)
        shutil.copyfile(source, target)
        source_hash = file_sha256(source)
        if file_sha256(target) != source_hash:
            raise RuntimeError(f"config snapshot changed while copying: {name}")
        hashes[name] = source_hash
    return hashes


def _build_exact_wheel(package_directory: Path) -> Path:
    """현재 source tree의 dependency 없는 wheel 하나를 campaign에 만든다.

    입력값
    ------
    package_directory
        ``VaspValidationRepository``가 미리 만든 빈 ``package/`` directory.

    반환값
    ------
    ``pip wheel --no-deps``로 만들어진 유일한 wheel 경로.

    오류
    ------
    build 실패 또는 wheel이 0개/2개 이상이면 bundle을 만들지 않습니다.
    """

    if any(package_directory.iterdir()):
        raise FileExistsError(f"wheel output directory is not empty: {package_directory}")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--wheel-dir",
            str(package_directory),
            str(_project_root()),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "exact ARCAS wheel build failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    wheels = tuple(package_directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"exactly one campaign wheel is required; found={len(wheels)}")
    return wheels[0]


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


def _comparison_structures(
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


def _sevennet_rows(results, campaign_id: str) -> tuple[dict[str, Any], ...]:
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


def _task_rows(structures: Iterable[AtomicStructure], config: TowerVaspConfig):
    """comparison structure마다 VASP static task/run ID를 한 번 고정한다."""

    rows = []
    for structure in structures:
        if structure.structure_id is None:
            raise ValueError("Tower VASP comparison structure requires structure_id")
        task_id = make_calculation_id(
            structure.structure_id,
            CalculationTask.SINGLE_POINT_WITH_FORCES,
            _CASE_ID,
            config.vasp_protocol.method_id,
            config.vasp_protocol.protocol_id,
        )
        rows.append(
            {
                "campaign_id": config.energy_force.campaign_id,
                "task_id": task_id,
                "run_id": make_run_id(task_id, 1),
                "frame_id": structure.structure_id,
                "vasp_protocol_id": config.vasp_protocol.protocol_id,
                "attempt": 1,
                "input_part_reference": (
                    f"inputs/frames/part-prepare.parquet#frame_id={structure.structure_id}"
                ),
            }
        )
    return tuple(rows)


def prepare_energy_force_validation(
    output_directory: str | Path,
    *,
    tower_config: TowerVaspConfig | None = None,
) -> Path:
    """현재 서버에서 energy/force parity campaign을 준비해 누리온 tgz를 만든다.

    입력값
    ------
    output_directory
        새 campaign directory. 기존 non-empty directory나 기존 tgz는 덮어쓰지 않습니다.
    tower_config
        실행 시작 시 한 번 읽은 immutable root 설정. 생략할 때만 기본 YAML 일곱 개를
        이 함수 입구에서 읽습니다.

    기능
    ------
    trajectory frame을 row-group-aware 방식으로 선택·복원하고 source PBC에서 anomaly를 판정합니다. 그 후
    좌표를 바꾸지 않은 right-handed TTT comparison copy를 SevenNet force 계산과 VASP task
    양쪽의 단일 입력으로 고정합니다. frame/result/task/config/exact wheel/manifest를 저장한 뒤
    checksum을 검증한 tgz를 만듭니다.

    반환값
    ------
    누리온으로 전달할 새 ``.tgz`` 경로. 대용량 구조 객체는 반환하지 않습니다.

    주의
    ------
    이 함수는 실제 VASP나 PBS를 실행하지 않습니다. prepare 도중 계산 source가 바뀌면 wheel과
    SevenNet 결과가 달라질 수 있으므로 마지막 bundle 생성을 거부합니다.
    """

    config = tower_config or TowerVaspConfig.from_yaml_paths()
    if not isinstance(config, TowerVaspConfig):
        raise TypeError("tower_config must be TowerVaspConfig or None")
    output = Path(output_directory).expanduser().resolve()
    if not output.parent.is_dir():
        raise FileNotFoundError(f"campaign parent directory does not exist: {output.parent}")
    bundle_path = output.parent / f"{output.name}.tgz"
    if bundle_path.exists():
        raise FileExistsError(bundle_path)

    starting_fingerprint, source_entries = _source_tree_fingerprint(config)
    repository = VaspValidationRepository.create_new(output)
    config_hashes = _copy_config_snapshots(config, output / "configs")

    source_repository = AdsorptionTrajectoryRepository(
        config.energy_force.static_structure_path,
        config.energy_force.trajectory_paths,
        campaign_tags_path=config.energy_force.campaign_tags_path,
        source_pbc=config.energy_force.source_pbc,
        maximum_cached_row_groups=config.energy_force.maximum_cached_row_groups,
        maximum_row_group_uncompressed_bytes=(
            config.energy_force.maximum_row_group_uncompressed_bytes
        ),
    )
    rng = np.random.Generator(np.random.PCG64(config.energy_force.base_seed))
    selected_frames, sampling_summary = select_energy_force_frames(
        source_repository,
        config.energy_force,
        config.anomaly,
        rng,
    )
    if not selected_frames:
        raise RuntimeError("energy-force sampling selected no structures")
    comparison_structures, prepared_rows = _comparison_structures(
        selected_frames,
        config,
    )

    executor = CalculationExecutor(
        config.energy_force.sevennet_method_id,
        config=config.calculation,
        method_registry=config.method_registry,
        profile_registry=config.batch_profiles,
    )
    try:
        sevennet_results = executor.single_point_with_forces(
            comparison_structures,
            purpose="adsorption",
            mobility="all",
            case_ids=_CASE_ID,
            run_numbers=1,
        )
    finally:
        executor.close()
    if len(sevennet_results) != len(comparison_structures):
        raise RuntimeError("SevenNet result count does not match selected frame count")

    sevennet_rows = _sevennet_rows(
        sevennet_results,
        config.energy_force.campaign_id,
    )
    tasks = _task_rows(comparison_structures, config)
    repository.write_prepared_frames("prepare", prepared_rows)
    repository.write_sevennet_results("prepare", sevennet_rows)
    repository.write_tasks("prepare", tasks)

    wheel = _build_exact_wheel(output / "package")
    ending_fingerprint, ending_entries = _source_tree_fingerprint(config)
    if ending_fingerprint != starting_fingerprint or ending_entries != source_entries:
        raise RuntimeError(
            "ARCAS calculation source changed during Tower VASP prepare; "
            "the campaign bundle was not created"
        )

    git = _git_provenance(_project_root())
    source_document = write_atomic_yaml(
        output / "provenance/source_files.yaml",
        {
            "schema_version": 1,
            "source_tree_sha256": starting_fingerprint,
            "file_sha256": source_entries,
        },
        replace_existing=False,
    )
    build_document = write_atomic_yaml(
        output / "provenance/build_environment.yaml",
        {
            "schema_version": 1,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "build_tools": {
                name: _installed_version(name) for name in ("pip", "setuptools", "wheel")
            },
            "exact_wheel_filename": wheel.name,
            "exact_wheel_sha256": file_sha256(wheel),
            "git": git,
        },
        replace_existing=False,
    )
    manifest = {
        "schema_version": 1,
        "validation_type": "energy_force",
        "campaign_id": config.energy_force.campaign_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": {
            "sevennet_method_id": config.energy_force.sevennet_method_id,
            "sevennet_protocol_id": config.calculation.single_point.with_forces_protocol_id,
            "vasp_method_id": config.vasp_protocol.method_id,
            "vasp_protocol_id": config.vasp_protocol.protocol_id,
            "source_pbc": list(config.energy_force.source_pbc),
            "comparison_pbc": list(config.energy_force.comparison_pbc),
            "primary_energy_target": "vasp_e0_per_atom_eV",
            "energy_unit": "eV/atom",
            "force_unit": "eV/A",
            "raw_total_energy_preserved": True,
        },
        "sampling": sampling_summary,
        "counts": {
            "prepared_frames": len(prepared_rows),
            "sevennet_results": len(sevennet_rows),
            "vasp_tasks": len(tasks),
        },
        "config_snapshot_sha256": config_hashes,
        "source_tree": {
            "sha256": starting_fingerprint,
            "source_files_document": source_document.relative_to(output).as_posix(),
            "source_files_document_sha256": file_sha256(source_document),
        },
        "exact_wheel": {
            "filename": wheel.name,
            "sha256": file_sha256(wheel),
        },
        "build_environment_document": build_document.relative_to(output).as_posix(),
        "build_environment_document_sha256": file_sha256(build_document),
        "git": git,
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    write_atomic_yaml(
        output / "manifest.yaml",
        manifest,
        replace_existing=False,
    )
    return create_nurion_bundle(output, bundle_path, config)


def _bundled_tower_config(campaign: Path) -> TowerVaspConfig:
    """추출된 bundle의 일곱 snapshot만 읽어 누리온 root config를 만든다."""

    config_directory = campaign / "configs"
    return TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=config_directory / "energy_force.yaml",
        nurion_config_path=config_directory / "nurion.yaml",
        vasp_protocol_config_path=config_directory / "oc20_rpbe_d3_static.yaml",
        calculation_config_path=config_directory / "execution.yaml",
        anomaly_config_path=config_directory / "anomalies.yaml",
        method_registry_path=config_directory / "calculation_methods.yaml",
        batch_profile_path=config_directory / "execution_batch_profiles.yaml",
    )


def _required_executable(value: str | Path, name: str) -> Path:
    """누리온 preflight executable이 절대 regular file인지 검사한다."""

    path = Path(value).expanduser().resolve()
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Nurion {name} executable is missing/not executable: {path}")
    return path


def _nurion_preflight(campaign: Path, config: TowerVaspConfig) -> dict[str, Any]:
    """실제 누리온 runtime/POTCAR/PBS 신원을 검사하고 snapshot을 원자적으로 고정한다."""

    import shutil as system_shutil
    from ase.data import chemical_symbols

    configured_python = _required_executable(
        str(config.nurion.runtime["python_executable"]), "Python"
    )
    if Path(sys.executable).resolve() != configured_python:
        raise RuntimeError(
            "Nurion submission child is not running with configured Python: "
            f"runtime={Path(sys.executable).resolve()}, configured={configured_python}"
        )
    mpi_launcher = _required_executable(
        str(config.nurion.runtime["mpi_launcher"]), "MPI launcher"
    )
    vasp_environment = str(
        config.nurion.runtime["vasp_binary_environment_variable"]
    )
    potcar_environment = str(
        config.nurion.runtime["potcar_root_environment_variable"]
    )
    if vasp_environment not in os.environ or potcar_environment not in os.environ:
        raise RuntimeError(
            "Nurion preflight requires environment variables "
            f"{vasp_environment!r} and {potcar_environment!r}"
        )
    vasp_binary = _required_executable(os.environ[vasp_environment], "VASP")
    potcar_root = Path(os.environ[potcar_environment]).expanduser().resolve()
    if not potcar_root.is_dir():
        raise FileNotFoundError(f"Nurion POTCAR root is missing: {potcar_root}")
    scheduler_paths = {}
    for command in ("qsub", "qstat", "qdel"):
        found = system_shutil.which(command)
        if found is None:
            raise FileNotFoundError(f"Nurion scheduler command is missing: {command}")
        scheduler_paths[command] = str(_required_executable(found, command))
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Tower VASP validation requires the ARCAS 'validation' extra (matplotlib)"
        ) from exc

    repository = VaspValidationRepository.open_existing(campaign)
    atomic_numbers = sorted(
        {
            int(number)
            for row in repository.read_prepared_frames().to_pylist()
            for number in row["atomic_numbers"]
        }
    )
    symbols = [chemical_symbols[number] for number in atomic_numbers]
    potcar_snapshot = build_potcar_snapshot(
        symbols,
        config.vasp_protocol,
        potcar_root=potcar_root,
    )
    potcar_path = campaign / "provenance/potcar_snapshot.yaml"
    if potcar_path.exists():
        existing = yaml.safe_load(potcar_path.read_text(encoding="utf-8"))
        if existing != potcar_snapshot:
            raise RuntimeError("Nurion POTCAR identity changed after preflight")
    else:
        write_atomic_yaml(potcar_path, potcar_snapshot, replace_existing=False)
    runtime_snapshot = {
        "schema_version": 1,
        "python_executable": str(configured_python),
        "python_executable_sha256": file_sha256(configured_python),
        "python_version": sys.version.split()[0],
        "python_prefix": sys.prefix,
        "arcas_version": importlib.metadata.version("arcas"),
        "vasp_binary": str(vasp_binary),
        "vasp_binary_sha256": file_sha256(vasp_binary),
        "vasp_version_source": "each_worker_OUTCAR",
        "potcar_root": str(potcar_root),
        "mpi_launcher": str(mpi_launcher),
        "mpi_launcher_sha256": file_sha256(mpi_launcher),
        "mpi_arguments": list(config.nurion.runtime["mpi_arguments"]),
        "qsub_executable": scheduler_paths["qsub"],
        "qsub_executable_sha256": file_sha256(scheduler_paths["qsub"]),
        "qstat_executable": scheduler_paths["qstat"],
        "qstat_executable_sha256": file_sha256(scheduler_paths["qstat"]),
        "qdel_executable": scheduler_paths["qdel"],
        "qdel_executable_sha256": file_sha256(scheduler_paths["qdel"]),
        "user": getpass.getuser(),
        "dependency_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "ase",
                "numpy",
                "pyarrow",
                "scipy",
                "pymatgen",
                "matplotlib",
            )
        },
    }
    import arcas

    installed_root = (campaign / "runtime/site-packages").resolve()
    arcas_path = Path(arcas.__file__).resolve()
    if not arcas_path.is_relative_to(installed_root):
        raise RuntimeError(
            "submission child imported ARCAS outside campaign exact wheel: "
            f"{arcas_path}"
        )
    runtime_path = campaign / "provenance/runtime_snapshot.yaml"
    if runtime_path.exists():
        existing = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        if existing != runtime_snapshot:
            raise RuntimeError("Nurion runtime identity changed after preflight")
    else:
        write_atomic_yaml(runtime_path, runtime_snapshot, replace_existing=False)
    return runtime_snapshot


def _register_bundle_tasks(campaign: Path) -> None:
    """입력 task table을 file queue에 정확히 한 번 등록한다."""

    from arcas.workflows.tower_vasp.tower_vasp_queue import (
        TowerVaspFileQueue,
        TowerVaspTaskReference,
    )

    queue = TowerVaspFileQueue(campaign)
    if queue.counts()["total"]:
        return
    repository = VaspValidationRepository.open_existing(campaign)
    references = [
        TowerVaspTaskReference(
            task_id=row["task_id"],
            frame_id=row["frame_id"],
            vasp_protocol_id=row["vasp_protocol_id"],
            attempt=int(row["attempt"]),
            input_part_reference=row["input_part_reference"],
        )
        for row in repository.read_tasks().to_pylist()
    ]
    queue.register(references)


def submit_energy_force_validation_campaign(campaign_directory: str | Path) -> Path:
    """campaign-local wheel의 새 process에서 preflight 후 controller를 한 번 제출한다."""

    from arcas.workflows.tower_vasp.tower_vasp_controller import (
        _job_name,
        _select_queue,
    )
    from arcas.workflows.tower_vasp.tower_vasp_pbs import (
        query_nurion_jobs,
        submit_nurion_job,
        write_controller_pbs_script,
    )

    campaign = Path(campaign_directory).expanduser().resolve()
    config = _bundled_tower_config(campaign)
    runtime = _nurion_preflight(campaign, config)
    _register_bundle_tasks(campaign)
    submission_path = campaign / "submission.yaml"
    maximum_name = int(config.nurion.pbs["job_name_maximum_length"])
    job_name = _job_name(
        str(config.nurion.pbs["controller_job_name_prefix"]),
        config.energy_force.campaign_id,
        maximum_name,
    )
    if submission_path.is_file():
        state = yaml.safe_load(submission_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("invalid Tower VASP submission state")
        if state.get("status") == "submitted" and state.get("controller_job_id"):
            return campaign
        if state.get("status") == "submitting":
            grace = int(config.nurion.controller["submission_recovery_grace_s"])
            interval = int(config.nurion.controller["submission_recovery_polling_s"])
            deadline = time.time() + grace
            while True:
                jobs = query_nurion_jobs(
                    str(runtime["qstat_executable"]), user=getpass.getuser()
                )
                matches = [job for job in jobs if job.get("Job_Name") == job_name]
                if len(matches) == 1:
                    write_atomic_yaml(
                        submission_path,
                        {
                            **state,
                            "status": "submitted",
                            "controller_job_id": matches[0]["job_id"],
                            "recovered_after_ambiguous_window": True,
                        },
                        replace_existing=True,
                    )
                    return campaign
                if len(matches) > 1:
                    raise RuntimeError("multiple controller jobs match ambiguous submission")
                if time.time() >= deadline:
                    write_atomic_yaml(
                        submission_path,
                        {**state, "status": "submission_ambiguous"},
                        replace_existing=True,
                    )
                    raise RuntimeError(
                        "controller submission remains ambiguous; refusing duplicate qsub"
                    )
                time.sleep(interval)
        raise RuntimeError(f"Tower VASP submission is not resumable: {state.get('status')}")

    jobs = query_nurion_jobs(str(runtime["qstat_executable"]), user=getpass.getuser())
    selected_queue = _select_queue(jobs, config)
    if selected_queue is None:
        raise RuntimeError("no configured Nurion queue has room for the controller")
    launch_claim = campaign / "queue/submission_claim"
    launch_claim.mkdir()
    try:
        script = campaign / "launchers/controller-00001.pbs"
        controller_resources = {
            **dict(config.nurion.controller),
            "walltime": str(config.nurion.controller["walltime"]),
        }
        write_controller_pbs_script(
            script,
            job_name=job_name,
            queue_name=selected_queue,
            account=str(config.nurion.pbs["account"]),
            queue=config.nurion.queues[selected_queue],
            controller_resources=controller_resources,
            module_loads=config.nurion.runtime["module_loads"],
            python_executable=str(runtime["python_executable"]),
            campaign_site_packages=campaign / "runtime/site-packages",
            config_root=campaign / "configs",
            campaign_directory=campaign,
            walltime_seconds=pbs_walltime_seconds(
                str(config.nurion.controller["walltime"])
            ),
        )
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "submitting",
                "campaign_id": config.energy_force.campaign_id,
                "controller_job_name": job_name,
                "controller_queue": selected_queue,
                "controller_script": script.relative_to(campaign).as_posix(),
            },
            replace_existing=False,
        )
        job_id = submit_nurion_job(str(runtime["qsub_executable"]), script)
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "submitted",
                "campaign_id": config.energy_force.campaign_id,
                "controller_job_name": job_name,
                "controller_queue": selected_queue,
                "controller_script": script.relative_to(campaign).as_posix(),
                "controller_job_id": job_id,
            },
            replace_existing=True,
        )
    finally:
        launch_claim.rmdir()
    return campaign


def run_energy_force_validation(
    bundle_path: str | Path,
    campaign_parent_directory: str | Path,
) -> Path:
    """누리온에서 bundle을 검증·설치하고 controller 제출까지 수행한다.

    반환 시점은 비동기 PBS controller가 제출된 시점입니다. 최종 result tgz는 controller가
    모든 task를 terminal로 확인한 뒤 별도로 생성합니다.
    """

    campaign = extract_nurion_bundle(bundle_path, campaign_parent_directory)
    nurion = NurionConfig.from_yaml(campaign / "configs/nurion.yaml")
    python = _required_executable(str(nurion.runtime["python_executable"]), "Python")
    wheels = tuple((campaign / "package").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Tower VASP campaign requires exactly one exact wheel")
    target = campaign / "runtime/site-packages"
    installation_path = campaign / "provenance/wheel_installation.yaml"
    wheel_hash = file_sha256(wheels[0])
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_target = target.parent / ".site-packages-installing"
        if temporary_target.exists():
            raise FileExistsError(
                f"incomplete previous campaign wheel installation: {temporary_target}"
            )
        temporary_target.mkdir()
        completed = subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(temporary_target),
                str(wheels[0]),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            shutil.rmtree(temporary_target, ignore_errors=True)
            raise RuntimeError(
                "campaign wheel installation failed:\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        os.replace(temporary_target, target)
        write_atomic_yaml(
            installation_path,
            {
                "schema_version": 1,
                "wheel_filename": wheels[0].name,
                "wheel_sha256": wheel_hash,
                "site_packages_path": str(target),
            },
            replace_existing=False,
        )
    else:
        if not installation_path.is_file():
            raise RuntimeError(
                "campaign site-packages exists without wheel installation provenance"
            )
        installation = yaml.safe_load(installation_path.read_text(encoding="utf-8"))
        if (
            not isinstance(installation, dict)
            or installation.get("wheel_filename") != wheels[0].name
            or installation.get("wheel_sha256") != wheel_hash
            or Path(str(installation.get("site_packages_path", ""))).resolve() != target
        ):
            raise RuntimeError("campaign wheel installation provenance is inconsistent")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(target)
    environment["ARCAS_CONFIG_ROOT"] = str(campaign / "configs")
    completed = subprocess.run(
        [
            str(python),
            "-m",
            "arcas.workflows.tower_vasp.tower_vasp_entrypoint",
            "submit",
            str(campaign),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        cwd=campaign,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Tower VASP submission child failed:\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return campaign


__all__ = ["prepare_energy_force_validation", "run_energy_force_validation"]
