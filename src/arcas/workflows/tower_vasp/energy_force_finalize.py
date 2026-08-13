"""완료된 Tower VASP task를 1:1 join해 metric과 result bundle을 만든다."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from arcas.config import file_sha256
from arcas.properties.energy_force_metrics import (
    calculate_energy_error_summary,
    calculate_force_error_summary,
)
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.energy_force_report import (
    write_energy_force_parity_plots,
)
from arcas.workflows.tower_vasp.tower_vasp_bundle import create_nurion_bundle
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig
from arcas.workflows.tower_vasp.tower_vasp_queue import TowerVaspFileQueue


def _unique_rows(rows: Sequence[Mapping[str, Any]], key: str, name: str):
    """table row를 key별 mapping으로 만들며 중복을 명확히 거부한다."""

    values: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in values:
            raise ValueError(f"duplicate {name} {key}: {identity}")
        values[identity] = row
    return values


def _join_success_pairs(repository: VaspValidationRepository, campaign_id: str):
    """prepared/SevenNet/VASP success를 frame/task 기준 1:1 pair row로 결합한다."""

    frames = _unique_rows(
        repository.read_prepared_frames().to_pylist(), "frame_id", "prepared frame"
    )
    sevennet = _unique_rows(
        repository.read_sevennet_results().to_pylist(), "frame_id", "SevenNet result"
    )
    tasks = _unique_rows(repository.read_tasks().to_pylist(), "task_id", "VASP task")
    vasp = _unique_rows(repository.read_vasp_results().to_pylist(), "task_id", "VASP result")
    if set(frames) != set(sevennet):
        raise ValueError("prepared frame and SevenNet frame IDs do not match exactly")
    unknown_results = sorted(set(vasp).difference(tasks))
    if unknown_results:
        raise ValueError(f"VASP results refer to unknown tasks: {unknown_results}")
    task_frame_ids = [str(row["frame_id"]) for row in tasks.values()]
    if len(task_frame_ids) != len(set(task_frame_ids)):
        raise ValueError("first energy-force campaign requires one VASP task per frame")

    pairs: list[dict[str, Any]] = []
    for task_id in sorted(vasp):
        task = tasks[task_id]
        result = vasp[task_id]
        frame_id = str(task["frame_id"])
        if result["frame_id"] != frame_id:
            raise ValueError(f"task/result frame mismatch for {task_id}")
        frame = frames[frame_id]
        model = sevennet[frame_id]
        if model["status"] != "success" or result["status"] != "success":
            raise ValueError(f"non-success result reached success pair join: {task_id}")
        natoms = int(model["natoms"])
        model_forces = np.asarray(model["forces_eV_A"], dtype=float).reshape(-1, 3)
        vasp_forces = np.asarray(result["forces_arcas_order_eV_A"], dtype=float).reshape(
            -1, 3
        )
        if model_forces.shape != (natoms, 3) or vasp_forces.shape != (natoms, 3):
            raise ValueError(f"force shape mismatch for frame {frame_id}")
        numbers = np.asarray(frame["atomic_numbers"], dtype=int)
        tags = np.asarray(frame["tags"], dtype=int)
        if numbers.shape != (natoms,) or tags.shape != (natoms,):
            raise ValueError(f"prepared atom arrays do not match natoms for {frame_id}")
        poscar_forces = np.asarray(
            result["forces_poscar_order_eV_A"], dtype=float
        ).reshape(-1, 3)
        poscar_to_arcas = np.asarray(
            result["poscar_to_arcas_atom_index"], dtype=int
        )
        arcas_to_poscar = np.asarray(
            result["arcas_to_poscar_atom_index"], dtype=int
        )
        if (
            poscar_forces.shape != (natoms, 3)
            or not np.array_equal(np.sort(poscar_to_arcas), np.arange(natoms))
            or not np.array_equal(np.sort(arcas_to_poscar), np.arange(natoms))
            or not np.array_equal(
                arcas_to_poscar[poscar_to_arcas], np.arange(natoms)
            )
        ):
            raise ValueError(f"invalid stored atom permutation for {frame_id}")
        independently_restored = np.empty_like(poscar_forces)
        independently_restored[poscar_to_arcas] = poscar_forces
        if not np.array_equal(independently_restored, vasp_forces):
            raise ValueError(f"stored ARCAS-order forces fail inverse check for {frame_id}")
        if list(result["source_to_comparison_cell_basis_permutation"]) != list(
            frame["source_to_comparison_cell_basis_permutation"]
        ):
            raise ValueError(f"comparison cell basis provenance mismatch for {frame_id}")
        sevennet_energy_eV = float(model["energy_eV"])
        vasp_e0_eV = float(result["vasp_e0_eV"])
        sevennet_energy_per_atom_eV = sevennet_energy_eV / natoms
        vasp_e0_per_atom_eV = vasp_e0_eV / natoms
        pairs.append(
            {
                "campaign_id": campaign_id,
                "frame_id": frame_id,
                "task_id": task_id,
                "surface_id": frame["surface_id"],
                "adsorbate": frame["adsorbate"],
                "natoms": natoms,
                "atomic_numbers": frame["atomic_numbers"],
                "tags": frame["tags"],
                "primary_parity_included": frame["primary_parity_included"],
                "selected_anomaly_detected_codes": frame[
                    "selected_anomaly_detected_codes"
                ],
                "audit_membership_codes": frame["audit_membership_codes"],
                # 엔진의 raw total energy는 재현·감사용으로 그대로 보존합니다.
                "sevennet_energy_eV": sevennet_energy_eV,
                "vasp_e0_eV": vasp_e0_eV,
                "vasp_free_energy_eV": result["vasp_free_energy_eV"],
                # Validation에서 실제로 비교하는 energy 단위는 오직 eV/atom입니다.
                "sevennet_energy_per_atom_eV": sevennet_energy_per_atom_eV,
                "vasp_e0_per_atom_eV": vasp_e0_per_atom_eV,
                "energy_per_atom_error_sevennet_minus_vasp_e0_eV": (
                    sevennet_energy_per_atom_eV - vasp_e0_per_atom_eV
                ),
                "sevennet_forces_eV_A": model_forces.reshape(-1).tolist(),
                "vasp_forces_eV_A": vasp_forces.reshape(-1).tolist(),
                "force_error_eV_A": (model_forces - vasp_forces).reshape(-1).tolist(),
                "method_id": model["method_id"],
                "sevennet_protocol_id": model["protocol_id"],
                "vasp_protocol_id": task["vasp_protocol_id"],
            }
        )
    return tuple(pairs)


def _metric_unit(name: str) -> str:
    """metric field 이름을 report용 명시 단위로 바꾼다."""

    if "direction_cosine" in name:
        return "dimensionless"
    if "energy_per_atom" in name:
        return "eV/atom"
    if "energy" in name:
        return "eV"
    if "force" in name:
        return "eV/A"
    return "dimensionless"


def _summary_metric_rows(
    campaign_id: str,
    scope: str,
    group_key: str,
    summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """순수 metric 함수의 scalar summary를 고정 Arrow metric row로 편다."""

    status = str(summary.get("metric_status", "no_rows"))
    count = int(summary.get("n", summary.get("n_atoms", 0)))
    ignored = {
        "metric_status",
        "direction_metric_status",
        "error_definition",
        "n",
        "n_atoms",
        "n_components",
        "direction_n_atoms",
        "direction_min_force_norm_eV_A",
    }
    numeric = [
        (str(name), float(value))
        for name, value in summary.items()
        if name not in ignored and isinstance(value, (int, float, np.integer, np.floating))
    ]
    if not numeric:
        return [
            {
                "campaign_id": campaign_id,
                "metric_scope": scope,
                "group_key": group_key,
                "metric_name": "group_availability",
                "metric_status": status,
                "n": count,
                "value": None,
                "unit": "dimensionless",
            }
        ]
    rows = []
    for name, value in numeric:
        metric_status = (
            str(summary.get("direction_metric_status", status))
            if name.startswith("force_direction")
            else status
        )
        metric_n = (
            int(summary.get("direction_n_atoms", count))
            if name.startswith("force_direction")
            else count
        )
        rows.append(
            {
                "campaign_id": campaign_id,
                "metric_scope": scope,
                "group_key": group_key,
                "metric_name": name,
                "metric_status": metric_status,
                "n": metric_n,
                "value": value,
                "unit": _metric_unit(name),
            }
        )
    return rows


def _normal_metric_rows(
    pairs: Sequence[Mapping[str, Any]], config: TowerVaspConfig
) -> tuple[dict[str, Any], ...]:
    """normal pair의 eV/atom energy와 eV/A force metric을 만든다."""

    normal = [row for row in pairs if bool(row["primary_parity_included"])]
    campaign_id = config.energy_force.campaign_id
    output: list[dict[str, Any]] = []
    energy_groups: dict[str, list[Mapping[str, Any]]] = {"all": normal}
    for adsorbate in config.energy_force.adsorbates:
        energy_groups[f"adsorbate={adsorbate}"] = [
            row for row in normal if row["adsorbate"] == adsorbate
        ]
    for group_key, rows in energy_groups.items():
        summary = calculate_energy_error_summary(
            [row["sevennet_energy_eV"] for row in rows],
            [row["vasp_e0_eV"] for row in rows],
            [row["natoms"] for row in rows],
        )
        output.extend(
            _summary_metric_rows(campaign_id, "normal_energy", group_key, summary)
        )

    if normal:
        sevennet_forces = np.concatenate(
            [np.asarray(row["sevennet_forces_eV_A"]).reshape(-1, 3) for row in normal]
        )
        vasp_forces = np.concatenate(
            [np.asarray(row["vasp_forces_eV_A"]).reshape(-1, 3) for row in normal]
        )
        tags = np.concatenate([np.asarray(row["tags"], dtype=int) for row in normal])
        numbers = np.concatenate(
            [np.asarray(row["atomic_numbers"], dtype=int) for row in normal]
        )
    else:
        sevennet_forces = np.empty((0, 3))
        vasp_forces = np.empty((0, 3))
        tags = np.empty(0, dtype=int)
        numbers = np.empty(0, dtype=int)
    masks: dict[str, np.ndarray] = {"all": np.ones(len(tags), dtype=bool)}
    for tag in (0, 1, 2):
        masks[f"tag={tag}"] = tags == tag
    for atomic_number in sorted(set(int(value) for value in numbers)):
        masks[f"atomic_number={atomic_number}"] = numbers == atomic_number
    for group_key, mask in masks.items():
        summary = calculate_force_error_summary(
            sevennet_forces,
            vasp_forces,
            mask,
            config.energy_force.force_direction_min_norm_eV_A,
        )
        output.extend(
            _summary_metric_rows(campaign_id, "normal_force", group_key, summary)
        )
    return tuple(output)


def _create_result_bundle(
    campaign: Path,
    output_tgz: Path,
    config: TowerVaspConfig,
) -> Path:
    """raw work를 제외한 campaign snapshot을 검증된 deterministic tgz로 만든다."""

    temporary_parent = Path(
        tempfile.mkdtemp(prefix=".tower-vasp-result-", dir=campaign.parent)
    )
    staged = temporary_parent / campaign.name
    try:
        shutil.copytree(
            campaign,
            staged,
            ignore=shutil.ignore_patterns("work", "checksums.sha256", "finalization.yaml"),
        )
        return create_nurion_bundle(staged, output_tgz, config)
    finally:
        shutil.rmtree(temporary_parent, ignore_errors=True)


def finalize_energy_force_validation(
    campaign_directory: str | Path,
    tower_config: TowerVaspConfig,
) -> Path:
    """terminal campaign을 join·metric·plot한 뒤 누리온 result tgz로 고정한다.

    pending/claimed task가 하나라도 있으면 중간 결과를 정상 parity로 가장하지 않고 중단합니다.
    terminal failure는 failure table과 summary 분모에 남기며, 성공 task만 1:1 pair가 됩니다.
    같은 완료 campaign을 다시 호출하면 ``finalization.yaml``의 bundle hash를 검사하고 기존
    결과를 반환합니다.
    """

    if not isinstance(tower_config, TowerVaspConfig):
        raise TypeError("tower_config must be TowerVaspConfig")
    campaign = Path(campaign_directory).expanduser().resolve()
    repository = VaspValidationRepository.open_existing(campaign)
    queue = TowerVaspFileQueue(campaign)
    result_bundle = campaign.parent / f"{campaign.name}_result.tgz"
    finalization_path = campaign / "finalization.yaml"
    if finalization_path.is_file():
        state = yaml.safe_load(finalization_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or state.get("status") != "complete"
            or Path(str(state.get("result_bundle_path", ""))).resolve() != result_bundle
            or not result_bundle.is_file()
            or state.get("result_bundle_sha256") != file_sha256(result_bundle)
        ):
            raise ValueError("Tower VASP finalization state is inconsistent")
        return result_bundle

    counts = queue.counts()
    if counts["pending"] or counts["claimed"]:
        raise RuntimeError(f"cannot finalize non-terminal Tower VASP queue: {counts}")
    if counts["total"] == 0:
        raise RuntimeError("cannot finalize a campaign with no registered tasks")
    tasks = repository.read_tasks()
    if tasks.num_rows != counts["total"]:
        raise ValueError("queue task count does not match input task table")

    pair_part = campaign / "results/energy_force_pairs/part-finalize.parquet"
    if pair_part.is_file():
        pairs = tuple(repository.read_energy_force_pairs().to_pylist())
    else:
        pairs = _join_success_pairs(
            repository,
            tower_config.energy_force.campaign_id,
        )
        if len(pairs) != counts["done"]:
            raise ValueError(
                "queue done count does not match committed successful VASP result count"
            )
        if pairs:
            repository.write_energy_force_pairs("finalize", pairs)
            anomaly = tuple(row for row in pairs if row["audit_membership_codes"])
            if anomaly:
                repository.write_anomaly_audit_pairs("finalize", anomaly)
    metrics_part = campaign / "results/normal_metrics/part-finalize.parquet"
    if metrics_part.is_file():
        metrics = tuple(repository.read_energy_force_metrics().to_pylist())
    else:
        metrics = _normal_metric_rows(pairs, tower_config)
        repository.write_energy_force_metrics("finalize", metrics)

    report_metadata = campaign / "reports/parity_plot_metadata.yaml"
    if not report_metadata.is_file():
        write_energy_force_parity_plots(
            pairs,
            metrics,
            campaign / "reports",
            tower_config.energy_force.report,
        )
    failures = repository.read_failures()
    summary_path = campaign / "reports/summary.yaml"
    if not summary_path.is_file():
        write_atomic_yaml(
            summary_path,
            {
                "schema_version": 1,
                "campaign_id": tower_config.energy_force.campaign_id,
                "requested_task_count": counts["total"],
                "successful_task_count": counts["done"],
                "terminal_failed_task_count": counts["failed"],
                "failure_attempt_record_count": failures.num_rows,
                "paired_result_count": len(pairs),
                "normal_primary_pair_count": sum(
                    bool(row["primary_parity_included"]) for row in pairs
                ),
                "anomaly_audit_pair_count": sum(
                    bool(row["audit_membership_codes"]) for row in pairs
                ),
                "primary_energy_target": "vasp_e0_per_atom_eV",
                "energy_error_definition": "sevennet_minus_vasp_e0_per_atom",
                "energy_unit": "eV/atom",
                "force_unit": "eV/A",
            },
            replace_existing=False,
        )
    if result_bundle.exists():
        raise FileExistsError(
            f"result bundle exists without finalization state; audit before retry: {result_bundle}"
        )
    _create_result_bundle(campaign, result_bundle, tower_config)
    write_atomic_yaml(
        finalization_path,
        {
            "schema_version": 1,
            "status": "complete",
            "result_bundle_path": str(result_bundle),
            "result_bundle_sha256": file_sha256(result_bundle),
        },
        replace_existing=False,
    )
    return result_bundle


__all__ = ["finalize_energy_force_validation"]
