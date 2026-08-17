"""완료된 Tower VASP energy-force 결과에서 재현 가능한 부분집합을 내보낸다."""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from arcas.config import file_sha256, load_yaml_mapping, text_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.bundle import (
    find_arcas_git_repository,
    read_clean_arcas_git_identity,
    verify_nurion_bundle,
)
from arcas.workflows.tower_vasp.configuration import (
    EnergyForceReportConfig,
    EnergyForceSubsetConfig,
)
from arcas.workflows.tower_vasp.energy_force.frame_sampling import (
    select_frame_rows_by_adsorbate,
)
from arcas.workflows.tower_vasp.energy_force.validation_results import (
    build_energy_force_metric_rows,
    write_energy_force_parity_plots,
)


_ENERGY_COLUMNS = (
    "campaign_id",
    "frame_id",
    "task_id",
    "surface_id",
    "adsorbate",
    "natoms",
    "method_id",
    "sevennet_protocol_id",
    "vasp_protocol_id",
    "sevennet_energy_eV",
    "vasp_e0_eV",
    "vasp_free_energy_eV",
    "sevennet_energy_per_atom_eV",
    "vasp_e0_per_atom_eV",
    "energy_per_atom_error_sevennet_minus_vasp_e0_eV",
)

_FORCE_COLUMNS = (
    "campaign_id",
    "frame_id",
    "surface_id",
    "adsorbate",
    "arcas_atom_index",
    "atomic_number",
    "tag",
    "sevennet_fx_eV_A",
    "sevennet_fy_eV_A",
    "sevennet_fz_eV_A",
    "vasp_fx_eV_A",
    "vasp_fy_eV_A",
    "vasp_fz_eV_A",
    "force_error_sevennet_minus_vasp_fx_eV_A",
    "force_error_sevennet_minus_vasp_fy_eV_A",
    "force_error_sevennet_minus_vasp_fz_eV_A",
)

_METRIC_COLUMNS = (
    "campaign_id",
    "metric_scope",
    "group_key",
    "metric_name",
    "metric_status",
    "n",
    "value",
    "unit",
)


def _source_result_settings(
    result_directory: Path,
) -> tuple[str, float, EnergyForceReportConfig, dict[str, Any]]:
    """result snapshot에서 subset metric·plot에 필요한 설정과 manifest만 읽는다."""

    manifest_path = result_directory / "manifest.yaml"
    manifest = load_yaml_mapping(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("source result has unsupported manifest schema_version")
    campaign_id = str(manifest.get("campaign_id", ""))
    if not campaign_id:
        raise ValueError("source result manifest requires campaign_id")

    energy_force_path = result_directory / "configs/energy_force.yaml"
    energy_force = load_yaml_mapping(energy_force_path)
    if energy_force.get("schema_version") != 2:
        raise ValueError("source result has unsupported energy-force config")
    metrics = energy_force.get("metrics")
    report = energy_force.get("report")
    if not isinstance(metrics, Mapping) or not isinstance(report, Mapping):
        raise ValueError("source energy-force config requires metrics/report mappings")
    direction_threshold = float(metrics["force_direction_min_norm_eV_A"])
    if not np.isfinite(direction_threshold) or direction_threshold <= 0:
        raise ValueError("source force direction threshold must be positive and finite")
    return (
        campaign_id,
        direction_threshold,
        EnergyForceReportConfig.from_mapping(report),
        dict(manifest),
    )


def _validated_primary_pairs(
    result_directory: Path,
    campaign_id: str,
) -> tuple[dict[str, Any], ...]:
    """source summary와 1:1인 정상 primary pair를 원자 배열까지 검증한다."""

    repository = VaspValidationRepository.open_existing(result_directory)
    rows = tuple(repository.read_energy_force_pairs().to_pylist())
    summary = load_yaml_mapping(result_directory / "reports/summary.yaml")
    if str(summary.get("campaign_id", "")) != campaign_id:
        raise ValueError("source summary campaign_id differs from manifest")
    if int(summary.get("paired_result_count", -1)) != len(rows):
        raise ValueError("source summary paired_result_count differs from pair table")
    frame_ids = [str(row["frame_id"]) for row in rows]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("source energy-force pairs contain duplicate frame_id values")

    primary: list[dict[str, Any]] = []
    for row in rows:
        if str(row["campaign_id"]) != campaign_id:
            raise ValueError("source pair campaign_id differs from manifest")
        if not bool(row["primary_parity_included"]):
            continue
        natoms = int(row["natoms"])
        numbers = np.asarray(row["atomic_numbers"], dtype=int)
        tags = np.asarray(row["tags"], dtype=int)
        sevennet = np.asarray(row["sevennet_forces_eV_A"], dtype=float)
        vasp = np.asarray(row["vasp_forces_eV_A"], dtype=float)
        error = np.asarray(row["force_error_eV_A"], dtype=float)
        if natoms < 1 or len(numbers) != natoms or len(tags) != natoms:
            raise ValueError(f"pair {row['frame_id']} has inconsistent atom metadata")
        if not (sevennet.size == vasp.size == error.size == 3 * natoms):
            raise ValueError(f"pair {row['frame_id']} has inconsistent force lengths")
        if not all(
            np.isfinite(values).all() for values in (sevennet, vasp, error)
        ):
            raise ValueError(f"pair {row['frame_id']} has non-finite forces")
        if not np.array_equal(error, sevennet - vasp):
            raise ValueError(f"pair {row['frame_id']} has inconsistent force errors")
        energy_values = np.asarray(
            [
                row["sevennet_energy_eV"],
                row["vasp_e0_eV"],
                row["vasp_free_energy_eV"],
                row["sevennet_energy_per_atom_eV"],
                row["vasp_e0_per_atom_eV"],
                row["energy_per_atom_error_sevennet_minus_vasp_e0_eV"],
            ],
            dtype=float,
        )
        if not np.isfinite(energy_values).all():
            raise ValueError(f"pair {row['frame_id']} has non-finite energies")
        primary.append(dict(row))
    if not primary:
        raise RuntimeError("source result has no normal primary energy-force pairs")
    return tuple(primary)


def _write_csv(
    path: Path,
    columns: Sequence[str],
    rows,
) -> int:
    """명시적 열 순서로 CSV를 쓰고 실제 data row 수를 반환한다."""

    count = 0
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return count


def _energy_csv_rows(pairs: Sequence[Mapping[str, Any]]):
    """structure당 한 행의 energy 비교 컬럼만 원본 이름 그대로 내보낸다."""

    for row in pairs:
        yield {name: row[name] for name in _ENERGY_COLUMNS}


def _force_csv_rows(pairs: Sequence[Mapping[str, Any]]):
    """중첩 force 배열을 ARCAS 원자당 xyz 열 한 행으로 편다."""

    for row in pairs:
        natoms = int(row["natoms"])
        sevennet = np.asarray(row["sevennet_forces_eV_A"], dtype=float).reshape(
            natoms, 3
        )
        vasp = np.asarray(row["vasp_forces_eV_A"], dtype=float).reshape(natoms, 3)
        error = sevennet - vasp
        for atom_index in range(natoms):
            yield {
                "campaign_id": row["campaign_id"],
                "frame_id": row["frame_id"],
                "surface_id": row["surface_id"],
                "adsorbate": row["adsorbate"],
                "arcas_atom_index": atom_index,
                "atomic_number": row["atomic_numbers"][atom_index],
                "tag": row["tags"][atom_index],
                "sevennet_fx_eV_A": sevennet[atom_index, 0],
                "sevennet_fy_eV_A": sevennet[atom_index, 1],
                "sevennet_fz_eV_A": sevennet[atom_index, 2],
                "vasp_fx_eV_A": vasp[atom_index, 0],
                "vasp_fy_eV_A": vasp[atom_index, 1],
                "vasp_fz_eV_A": vasp[atom_index, 2],
                "force_error_sevennet_minus_vasp_fx_eV_A": error[atom_index, 0],
                "force_error_sevennet_minus_vasp_fy_eV_A": error[atom_index, 1],
                "force_error_sevennet_minus_vasp_fz_eV_A": error[atom_index, 2],
            }


def export_energy_force_subset(*, config_path: str | Path) -> Path:
    """완료된 result에서 seeded balanced subset의 CSV·metric·parity plot을 만든다.

    입력값
    ------
    config_path
        원본 result, 흡착종별 구조 수, seed, 선택적 공통축과 새 출력 경로를 기록한 YAML.

    기능
    ----
    원본 result checksum을 먼저 전부 검증하고, 기존 흡착종별 selector로 구조를 선택합니다.
    force는 구조를 고른 뒤 모든 원자를 보존하며 별도로 재표집하지 않습니다. 임시 형제
    디렉터리에서 모든 CSV·metric·그림과 checksum을 만든 뒤에만 최종 경로로 이동합니다.

    반환값
    ------
    완성된 subset output directory의 절대 ``Path``.

    오류
    ----
    원본 checksum/schema/count가 어긋나거나 요청 표본이 부족하거나 출력이 이미 존재하거나
    ARCAS Git worktree가 dirty이면 원본과 기존 출력은 건드리지 않고 중단합니다.
    """

    config = EnergyForceSubsetConfig.from_yaml(config_path)
    verify_nurion_bundle(config.result_directory, allow_runtime_files=True)
    campaign_id, direction_threshold, report_config, manifest = (
        _source_result_settings(config.result_directory)
    )
    primary_pairs = _validated_primary_pairs(config.result_directory, campaign_id)
    selected = select_frame_rows_by_adsorbate(
        primary_pairs,
        config.structures_per_adsorbate,
        config.random_seed,
    )
    metrics = build_energy_force_metric_rows(
        selected,
        campaign_id=campaign_id,
        adsorbates=tuple(sorted(config.structures_per_adsorbate)),
        force_direction_min_norm_eV_A=direction_threshold,
    )
    repository_root = find_arcas_git_repository()
    exporter_git = read_clean_arcas_git_identity(repository_root)
    source_arcas = manifest.get("arcas_source")
    if not isinstance(source_arcas, Mapping):
        raise ValueError("source result manifest requires arcas_source provenance")

    output = config.output_directory
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent)
    )
    try:
        tables = temporary / "tables"
        reports = temporary / "reports"
        tables.mkdir()
        reports.mkdir()
        energy_path = tables / "energy_pairs.csv"
        force_path = tables / "force_atom_pairs.csv"
        metric_path = tables / "metrics.csv"
        energy_row_count = _write_csv(
            energy_path, _ENERGY_COLUMNS, _energy_csv_rows(selected)
        )
        force_atom_count = _write_csv(
            force_path, _FORCE_COLUMNS, _force_csv_rows(selected)
        )
        metric_row_count = _write_csv(metric_path, _METRIC_COLUMNS, metrics)
        write_energy_force_parity_plots(
            selected,
            metrics,
            reports,
            report_config,
            energy_per_atom_axis_limits_eV=(
                config.energy_per_atom_axis_limits_eV
            ),
            force_component_axis_limits_eV_A=(
                config.force_component_axis_limits_eV_A
            ),
        )

        selected_frame_ids = [str(row["frame_id"]) for row in selected]
        selected_counts = {
            adsorbate: sum(row["adsorbate"] == adsorbate for row in selected)
            for adsorbate in sorted(config.structures_per_adsorbate)
        }
        output_files = sorted(
            path for path in temporary.rglob("*") if path.is_file()
        )
        output_hashes = {
            path.relative_to(temporary).as_posix(): file_sha256(path)
            for path in output_files
        }
        pair_path = (
            config.result_directory
            / "results/energy_force_pairs/part-finalize.parquet"
        )
        if not pair_path.is_file():
            raise FileNotFoundError(pair_path)
        write_atomic_yaml(
            temporary / "subset_metadata.yaml",
            {
                "schema_version": 1,
                "source": {
                    "campaign_id": campaign_id,
                    "result_directory": str(config.result_directory),
                    "energy_force_pair_path": str(pair_path),
                    "energy_force_pair_sha256": file_sha256(pair_path),
                    "source_campaign_arcas_commit": str(source_arcas.get("commit", "")),
                },
                "selection": {
                    "random_seed": config.random_seed,
                    "requested_structures_per_adsorbate": dict(
                        config.structures_per_adsorbate
                    ),
                    "selected_structures_per_adsorbate": selected_counts,
                    "selected_frame_ids_sha256": text_sha256(
                        "\n".join(selected_frame_ids)
                    ),
                },
                "counts": {
                    "energy_structure_count": energy_row_count,
                    "force_atom_vector_count": force_atom_count,
                    "force_cartesian_component_count": 3 * force_atom_count,
                    "metric_row_count": metric_row_count,
                },
                "plot": {
                    "energy_per_atom_axis_limits_eV": (
                        None
                        if config.energy_per_atom_axis_limits_eV is None
                        else list(config.energy_per_atom_axis_limits_eV)
                    ),
                    "force_component_axis_limits_eV_A": (
                        None
                        if config.force_component_axis_limits_eV_A is None
                        else list(config.force_component_axis_limits_eV_A)
                    ),
                    "metrics_use_all_selected_data": True,
                },
                "provenance": {
                    "subset_exporter_arcas_commit": exporter_git["commit"],
                    "subset_exporter_arcas_remote_url": exporter_git["remote_url"],
                    "subset_config": config.to_dict(),
                },
                "output_file_sha256": output_hashes,
            },
            replace_existing=False,
        )
        if energy_row_count != sum(config.structures_per_adsorbate.values()):
            raise AssertionError("energy CSV row count differs from requested subset")
        if selected_counts != dict(config.structures_per_adsorbate):
            raise AssertionError("selected adsorbate counts differ from requested subset")
        if output.exists():
            raise FileExistsError(output)
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return output


__all__ = ["export_energy_force_subset"]
