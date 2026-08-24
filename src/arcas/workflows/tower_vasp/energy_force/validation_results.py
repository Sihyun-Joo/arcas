"""완료된 Tower VASP energy/force task를 결합해 metric·그림·result bundle을 만든다."""

from __future__ import annotations

import gzip
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from arcas.config import file_sha256, text_sha256
from arcas.properties.energy_force_metrics import (
    calculate_energy_error_summary,
    calculate_force_error_summary,
)
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.bundle import create_nurion_bundle
from arcas.workflows.tower_vasp.configuration import (
    EnergyForceReportConfig,
    TowerVaspConfig,
)
from arcas.workflows.tower_vasp.for_nurion.task_queue import TowerVaspFileQueue



def _equal_axis(values_x, values_y, minimum_span: float, padding_fraction: float):
    """x/y 양쪽에 똑같이 적용할 유한 axis 범위를 계산한다."""

    combined = np.concatenate(
        (np.asarray(values_x, dtype=float), np.asarray(values_y, dtype=float))
    )
    if combined.size == 0 or not np.isfinite(combined).all():
        raise ValueError("parity plot values must be non-empty and finite")
    center = float((np.min(combined) + np.max(combined)) / 2.0)
    span = max(float(np.max(combined) - np.min(combined)), minimum_span)
    half = span * (0.5 + padding_fraction)
    return center - half, center + half


def _resolved_axis_limits(
    values_x,
    values_y,
    minimum_span: float,
    padding_fraction: float,
    requested_limits: tuple[float, float] | None,
) -> tuple[float, float]:
    """자동축 또는 사용자가 명시한 x/y 공통축 한 쌍을 반환한다."""

    if requested_limits is None:
        return _equal_axis(values_x, values_y, minimum_span, padding_fraction)
    lower, upper = (float(value) for value in requested_limits)
    if not np.isfinite((lower, upper)).all() or lower >= upper:
        raise ValueError("parity axis limits require finite minimum < maximum")
    return lower, upper


def _outside_axis_count(values_x, values_y, axis_limits: tuple[float, float]) -> int:
    """reference 또는 prediction 중 하나라도 공통축 밖인 pair 수를 센다."""

    values_x = np.asarray(values_x, dtype=float)
    values_y = np.asarray(values_y, dtype=float)
    lower, upper = axis_limits
    return int(
        np.count_nonzero(
            (values_x < lower)
            | (values_x > upper)
            | (values_y < lower)
            | (values_y > upper)
        )
    )


def _plot_axis_variants(
    variants: Sequence[tuple[float, float] | None] | None,
) -> tuple[tuple[float, float] | None, ...]:
    """호출자가 생략한 자동축 또는 명시한 중복 없는 축 variant를 검증한다."""

    if variants is None:
        return (None,)
    normalized = tuple(
        None if limits is None else tuple(float(value) for value in limits)
        for limits in variants
    )
    if not normalized:
        raise ValueError("parity plot requires at least one axis variant")
    if any(
        limits is not None
        and (
            len(limits) != 2
            or not np.isfinite(limits).all()
            or limits[0] >= limits[1]
        )
        for limits in normalized
    ):
        raise ValueError("parity axis variants require finite minimum < maximum")
    if len(normalized) != len(set(normalized)):
        raise ValueError("parity axis variants cannot contain duplicates")
    return normalized


def _axis_variant_name(limits: tuple[float, float] | None) -> str:
    """자동축 또는 수동축 범위를 사람이 알아볼 수 있는 파일 suffix로 바꾼다."""

    if limits is None:
        return "auto"
    lower, upper = (format(value, ".12g") for value in limits)
    return f"{lower}_to_{upper}"


def _write_parity_plot(
    path: Path,
    x,
    y,
    labels: Sequence[str],
    *,
    x_label: str,
    y_label: str,
    title: str,
    minimum_span: float,
    config: EnergyForceReportConfig,
    requested_axis_limits: tuple[float, float] | None = None,
    annotation_lines: Sequence[str] = (),
) -> dict[str, Any]:
    """label별 scatter·y=x·통계 각주를 같은 x/y 축 범위로 PNG 하나에 쓴다."""

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values_x = np.asarray(x, dtype=float)
    values_y = np.asarray(y, dtype=float)
    label_array = np.asarray(labels, dtype=object)
    if values_x.shape != values_y.shape or label_array.shape != values_x.shape:
        raise ValueError("parity x/y/label arrays must have equal 1D shape")
    lower, upper = _resolved_axis_limits(
        values_x,
        values_y,
        minimum_span,
        config.axis_padding_fraction,
        requested_axis_limits,
    )
    figure, axis = plt.subplots(
        figsize=(config.figure_width_in, config.figure_height_in),
        dpi=config.dpi,
    )
    for label in sorted(set(str(value) for value in labels)):
        mask = label_array == label
        axis.scatter(
            values_x[mask],
            values_y[mask],
            s=config.marker_size_pt2,
            alpha=config.marker_alpha,
            label=label,
        )
    axis.plot([lower, upper], [lower, upper], color="black")
    axis.set_xlim(lower, upper)
    axis.set_ylim(lower, upper)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.set_title(title)
    if annotation_lines:
        from matplotlib.offsetbox import AnchoredText

        # 축 좌표 숫자를 새 상수로 만들지 않고 matplotlib의 의미 기반 위치를 사용합니다.
        axis.add_artist(
            AnchoredText("\n".join(annotation_lines), loc="upper left", frameon=True)
        )
    if len(set(labels)) > 1:
        # 통계 상자는 왼쪽 위에 고정되므로 범례를 반대편 아래에 두어 겹치지 않게 합니다.
        axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return {
        "file": path.name,
        "axis_mode": "manual" if requested_axis_limits is not None else "automatic",
        "axis_limits": [lower, upper],
        "scatter_input_n": int(values_x.size),
    }


def _write_parity_plot_variants(
    output_directory: Path,
    file_stem: str,
    x,
    y,
    labels: Sequence[str],
    *,
    axis_variants: Sequence[tuple[float, float] | None],
    explicit_variants: bool,
    x_label: str,
    y_label: str,
    title: str,
    minimum_span: float,
    config: EnergyForceReportConfig,
    total_n: int,
    outside_value_groups,
    annotation_prefix: Sequence[str] = (),
) -> tuple[dict[str, Any], tuple[Path, ...]]:
    """같은 데이터·metric으로 축만 다른 parity 그림들을 중복 없이 생성한다."""

    details_by_variant: dict[str, Any] = {}
    written: list[Path] = []
    for requested_limits in axis_variants:
        resolved_limits = _resolved_axis_limits(
            x,
            y,
            minimum_span,
            config.axis_padding_fraction,
            requested_limits,
        )
        outside_count = sum(
            _outside_axis_count(group_x, group_y, resolved_limits)
            for group_x, group_y in outside_value_groups
        )
        annotation = (
            (*annotation_prefix, f"Outside view = {outside_count:,}")
            if annotation_prefix
            else ()
        )
        variant_name = _axis_variant_name(requested_limits)
        file_name = (
            f"{file_stem}_{variant_name}.png"
            if explicit_variants
            else f"{file_stem}.png"
        )
        path = output_directory / file_name
        details = _write_parity_plot(
            path,
            x,
            y,
            labels,
            x_label=x_label,
            y_label=y_label,
            title=title,
            minimum_span=minimum_span,
            config=config,
            requested_axis_limits=requested_limits,
            annotation_lines=annotation,
        )
        details.update({"total_n": total_n, "outside_axis_n": outside_count})
        details_by_variant[variant_name] = details
        written.append(path)
    return details_by_variant, tuple(written)


def _required_metric(
    metric_summaries: Sequence[Mapping[str, Any]],
    *,
    scope: str,
    group_key: str,
    metric_name: str,
) -> Mapping[str, Any]:
    """plot 각주가 참조하는 정상 metric row가 정확히 하나인지 검사한다."""

    matches = [
        row
        for row in metric_summaries
        if row["metric_scope"] == scope
        and row["group_key"] == group_key
        and row["metric_name"] == metric_name
    ]
    if len(matches) != 1 or matches[0].get("metric_status") != "ok":
        raise ValueError(
            "parity plot requires one successful metric row: "
            f"scope={scope}, group={group_key}, metric={metric_name}"
        )
    return matches[0]


def write_energy_force_parity_plots(
    pair_records: Sequence[Mapping[str, Any]],
    metric_summaries: Sequence[Mapping[str, Any]],
    output_directory: str | Path,
    report_config: EnergyForceReportConfig,
    *,
    energy_per_atom_axis_limits_eV: (
        Sequence[tuple[float, float] | None] | None
    ) = None,
    force_component_axis_limits_eV_A: (
        Sequence[tuple[float, float] | None] | None
    ) = None,
    metrics_reference: str = "../results/normal_metrics/part-finalize.parquet",
) -> tuple[Path, ...]:
    """normal primary와 anomaly audit parity 그림/metadata를 분리해 쓴다.

    입력값
    ------
    pair_records
        finalize가 1:1 join한 energy/force pair. 이 함수는 DB를 다시 읽지 않습니다.
    metric_summaries
        이미 계산된 metric row. 그림에서 수치를 다시 계산하지 않고 sidecar에 보존합니다.
    output_directory, report_config
        미리 존재하는 빈 report 경로와 YAML에서 읽은 표현 설정.
    energy_per_atom_axis_limits_eV, force_component_axis_limits_eV_A
        전체 인자를 생략하면 기존 자동축 한 장, sequence를 주면 각 ``None``/공통축마다
        별도 그림을 만듭니다. 축 밖 값도 metric에서는 제외하지 않고 metadata와 그림
        각주에 개수를 남깁니다.
    metrics_reference
        report directory에서 metric 원본 CSV/Parquet으로 가는 상대경로입니다. metric 행을
        metadata에 다시 복사하지 않고 이 경로만 기록합니다.

    반환값
    ------
    실제 생성한 PNG와 ``parity_plot_metadata.yaml`` 경로. normal 성공 pair가 없으면
    정상 그림을 가장하지 않고 metadata만 씁니다.
    """

    if not isinstance(report_config, EnergyForceReportConfig):
        raise TypeError("report_config must be EnergyForceReportConfig")
    if not isinstance(metrics_reference, str) or not metrics_reference.strip():
        raise ValueError("metrics_reference must be a non-empty relative path")
    if Path(metrics_reference).is_absolute():
        raise ValueError("metrics_reference must be relative to the report directory")
    energy_axis_variants = _plot_axis_variants(energy_per_atom_axis_limits_eV)
    force_axis_variants = _plot_axis_variants(force_component_axis_limits_eV_A)
    explicit_energy_variants = energy_per_atom_axis_limits_eV is not None
    explicit_force_variants = force_component_axis_limits_eV_A is not None
    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    if any(output.iterdir()):
        raise FileExistsError(f"report output directory must be empty: {output}")
    normal = [row for row in pair_records if bool(row["primary_parity_included"])]
    anomaly = [row for row in pair_records if row["audit_membership_codes"]]
    written: list[Path] = []
    plot_details: dict[str, dict[str, Any]] = {}
    if normal:
        vasp_energy_per_atom = np.asarray(
            [row["vasp_e0_per_atom_eV"] for row in normal], dtype=float
        )
        sevennet_energy_per_atom = np.asarray(
            [row["sevennet_energy_per_atom_eV"] for row in normal], dtype=float
        )
        group_labels = [str(row["group_label"]) for row in normal]
        energy_mae = _required_metric(
            metric_summaries,
            scope="normal_energy",
            group_key="all",
            metric_name="energy_per_atom_mae_eV",
        )
        energy_rmse = _required_metric(
            metric_summaries,
            scope="normal_energy",
            group_key="all",
            metric_name="energy_per_atom_rmse_eV",
        )
        energy_details, energy_paths = _write_parity_plot_variants(
            output,
            "energy_per_atom_parity",
            vasp_energy_per_atom,
            sevennet_energy_per_atom,
            group_labels,
            axis_variants=energy_axis_variants,
            explicit_variants=explicit_energy_variants,
            x_label="VASP E0 (eV/atom)",
            y_label="SevenNet energy (eV/atom)",
            title="Normal primary: energy (eV/atom)",
            minimum_span=report_config.minimum_energy_per_atom_axis_span_eV,
            config=report_config,
            total_n=len(normal),
            outside_value_groups=((vasp_energy_per_atom, sevennet_energy_per_atom),),
            annotation_prefix=(
                f"MAE = {1000.0 * float(energy_mae['value']):.3f} meV/atom",
                f"RMSE = {1000.0 * float(energy_rmse['value']):.3f} meV/atom",
                f"N_structures = {int(energy_mae['n']):,}",
            ),
        )
        plot_details["energy_per_atom"] = energy_details
        written.extend(energy_paths)

        vasp_force: list[float] = []
        sevennet_force: list[float] = []
        force_labels: list[str] = []
        candidates_by_tag: dict[int, list[tuple[str, float, float]]] = {}
        for row in normal:
            tags = np.asarray(row["tags"], dtype=int)
            vasp = np.asarray(row["vasp_forces_eV_A"], dtype=float).reshape(-1, 3)
            sevennet = np.asarray(row["sevennet_forces_eV_A"], dtype=float).reshape(-1, 3)
            for tag in sorted(set(int(value) for value in tags)):
                indices = np.flatnonzero(tags == tag)
                candidates = candidates_by_tag.setdefault(tag, [])
                for atom_index in indices:
                    for component in range(3):
                        stable_key = text_sha256(
                            f"{row['frame_id']}:{int(atom_index)}:{component}"
                        )
                        candidates.append(
                            (
                                stable_key,
                                float(vasp[atom_index, component]),
                                float(sevennet[atom_index, component]),
                            )
                        )
        for tag, candidates in sorted(candidates_by_tag.items()):
            selected = sorted(candidates, key=lambda item: item[0])[
                : report_config.maximum_force_plot_points_per_tag
            ]
            vasp_force.extend(item[1] for item in selected)
            sevennet_force.extend(item[2] for item in selected)
            force_labels.extend([f"tag={tag}"] * len(selected))
        full_force_component_count = sum(
            len(candidates) for candidates in candidates_by_tag.values()
        )
        force_mae = _required_metric(
            metric_summaries,
            scope="normal_force",
            group_key="all",
            metric_name="force_component_mae_eV_A",
        )
        force_rmse = _required_metric(
            metric_summaries,
            scope="normal_force",
            group_key="all",
            metric_name="force_component_rmse_eV_A",
        )
        force_details, force_paths = _write_parity_plot_variants(
            output,
            "force_component_parity",
            vasp_force,
            sevennet_force,
            force_labels,
            axis_variants=force_axis_variants,
            explicit_variants=explicit_force_variants,
            x_label="VASP force component (eV/A)",
            y_label="SevenNet force component (eV/A)",
            title="Normal primary: force components",
            minimum_span=report_config.minimum_force_axis_span_eV_A,
            config=report_config,
            total_n=full_force_component_count,
            outside_value_groups=tuple(
                (
                    [item[1] for item in candidates],
                    [item[2] for item in candidates],
                )
                for candidates in candidates_by_tag.values()
            ),
            annotation_prefix=(
                f"MAE = {1000.0 * float(force_mae['value']):.3f} meV/A",
                f"RMSE = {1000.0 * float(force_rmse['value']):.3f} meV/A",
                f"N_components = {int(force_mae['n']):,}",
            ),
        )
        plot_details["force_component"] = force_details
        written.extend(force_paths)

    if anomaly:
        labels = [
            "+".join(str(value) for value in row["audit_membership_codes"])
            for row in anomaly
        ]
        anomaly_vasp = [row["vasp_e0_per_atom_eV"] for row in anomaly]
        anomaly_sevennet = [row["sevennet_energy_per_atom_eV"] for row in anomaly]
        anomaly_details, anomaly_paths = _write_parity_plot_variants(
            output,
            "anomaly_audit_parity",
            anomaly_vasp,
            anomaly_sevennet,
            labels,
            axis_variants=energy_axis_variants,
            explicit_variants=explicit_energy_variants,
            x_label="VASP E0 (eV/atom)",
            y_label="SevenNet energy (eV/atom)",
            title="Anomaly audit: energy (eV/atom; memberships may overlap)",
            minimum_span=report_config.minimum_energy_per_atom_axis_span_eV,
            config=report_config,
            total_n=len(anomaly),
            outside_value_groups=((anomaly_vasp, anomaly_sevennet),),
        )
        plot_details["anomaly_energy_per_atom"] = anomaly_details
        written.extend(anomaly_paths)

    metadata: dict[str, Any] = {
        "schema_version": 3,
        "counts": {
            "normal_pairs": len(normal),
            "anomaly_audit_pairs": len(anomaly),
        },
        "metrics": metrics_reference,
        "metrics_use_all_selected_data": True,
        "plots": plot_details,
    }
    if anomaly:
        metadata["anomaly_membership_may_overlap"] = True
    metadata_path = write_atomic_yaml(
        output / "parity_plot_metadata.yaml",
        metadata,
        replace_existing=False,
        inline_sequences=True,
    )
    written.append(metadata_path)
    return tuple(written)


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
    """prepared/SevenNet/VASP success를 frame/task 기준 1:1 pair row로 결합한다.

    pair 테이블은 두 계보가 공유하므로 식별 컬럼은 중립 이름을 쓴다.
    ``structure_ref``/``group_label``에는 흡착 계보의 surface_id/adsorbate 값 또는
    bulk 구조 DB 계보의 structure_hash/source_label 값이 들어가며(HEC 계획서 §4.3
    분기 4), 어느 쪽인지는 finalize summary의 ``structure_ref_holds``/
    ``group_label_holds``가 명시한다. bulk에는 anomaly 개념이 없으므로 audit code
    목록은 빈 list다.
    """

    bulk = repository.structure_source == "structure_db"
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
                "structure_ref": (
                    frame["structure_hash"] if bulk else frame["surface_id"]
                ),
                "group_label": (
                    frame["source_label"] if bulk else frame["adsorbate"]
                ),
                "natoms": natoms,
                "atomic_numbers": frame["atomic_numbers"],
                "tags": frame["tags"],
                "primary_parity_included": frame["primary_parity_included"],
                "selected_anomaly_detected_codes": (
                    [] if bulk else frame["selected_anomaly_detected_codes"]
                ),
                "audit_membership_codes": (
                    [] if bulk else frame["audit_membership_codes"]
                ),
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
        # 힘 metric은 같은 배열에서 계산해도 통계의 실제 분모가 서로 다릅니다.
        # component 오차는 3N개 Cartesian 성분을, vector norm 오차는 N개 원자를,
        # direction cosine은 작은 force를 제외하고 방향이 정의된 원자만 셉니다.
        # 논문과 비교할 때 ``n``을 원자 수 하나로 통일하면 component 표본 수가 1/3로
        # 잘못 기록되므로 metric 이름에 맞는 분모를 그대로 보존합니다.
        if name.startswith("force_component"):
            metric_n = int(summary.get("n_components", count))
        elif name.startswith("force_direction"):
            metric_n = int(summary.get("direction_n_atoms", count))
        else:
            metric_n = count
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


def build_energy_force_metric_rows(
    pairs: Sequence[Mapping[str, Any]],
    *,
    campaign_id: str,
    group_labels: Sequence[str],
    force_direction_min_norm_eV_A: float,
) -> tuple[dict[str, Any], ...]:
    """normal pair의 eV/atom energy와 eV/A force metric row를 한 번 만든다.

    finalize와 완료 결과 subset이 같은 metric 정의를 사용하도록 config root 대신 필요한
    식별자·그룹 라벨·direction threshold만 받습니다.
    """

    normal = [row for row in pairs if bool(row["primary_parity_included"])]
    output: list[dict[str, Any]] = []
    energy_groups: dict[str, list[Mapping[str, Any]]] = {"all": normal}
    for group_label in group_labels:
        energy_groups[f"group_label={group_label}"] = [
            row for row in normal if row["group_label"] == group_label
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
            force_direction_min_norm_eV_A,
        )
        output.extend(
            _summary_metric_rows(campaign_id, "normal_force", group_key, summary)
        )
    return tuple(output)


def _write_artifact_archive(
    artifact_directories: Sequence[Path],
    output_path: Path,
) -> None:
    """성공 artifact 묶음을 고정 경로·mtime·owner의 tar.gz 한 개로 보존한다."""

    with output_path.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(
                fileobj=compressed,
                mode="w",
                format=tarfile.PAX_FORMAT,
            ) as archive:
                for root in artifact_directories:
                    for path in (root, *sorted(root.rglob("*"))):
                        if path.is_symlink() or not (path.is_file() or path.is_dir()):
                            raise ValueError(f"unsupported success artifact type: {path}")
                        relative = Path("artifacts") / path.relative_to(root.parent)
                        info = archive.gettarinfo(str(path), arcname=relative.as_posix())
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mtime = 0
                        if path.is_file():
                            with path.open("rb") as source:
                                archive.addfile(info, source)
                        else:
                            archive.addfile(info)


def _pack_success_artifacts(
    campaign: Path,
    staged: Path,
    tasks_per_archive: int,
    expected_artifact_paths: Sequence[str],
) -> None:
    """task별 artifact directory를 YAML 크기로 묶어 filesystem file 수를 줄인다."""

    source = campaign / "artifacts"
    destination = staged / "artifact_archives"
    destination.mkdir(exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f"artifact archive directory is not empty: {destination}")
    artifact_directories = tuple(sorted(path for path in source.iterdir() if path.is_dir()))
    unexpected = [path.name for path in source.iterdir() if not path.is_dir()]
    if unexpected:
        raise ValueError(f"unexpected files in success artifact directory: {unexpected[:5]}")
    expected = {
        (campaign / relative).resolve()
        for relative in expected_artifact_paths
    }
    actual = {path.resolve() for path in artifact_directories}
    if actual != expected or any(
        not path.is_relative_to(source.resolve()) for path in expected
    ):
        raise ValueError("successful VASP results and artifact directories do not match")
    archive_records = []
    for start in range(0, len(artifact_directories), tasks_per_archive):
        members = artifact_directories[start : start + tasks_per_archive]
        name = f"artifacts-{start // tasks_per_archive:05d}.tar.gz"
        output = destination / name
        _write_artifact_archive(members, output)
        archive_records.append(
            {
                "archive": name,
                "task_count": len(members),
                "task_directory_names": [path.name for path in members],
                "sha256": file_sha256(output),
            }
        )
    write_atomic_yaml(
        destination / "manifest.yaml",
        {
            "schema_version": 1,
            "tasks_per_archive": tasks_per_archive,
            "artifact_task_count": len(artifact_directories),
            "archives": archive_records,
        },
        replace_existing=False,
    )


def _create_result_bundle(
    campaign: Path,
    output_tgz: Path,
    config: TowerVaspConfig,
) -> Path:
    """raw work·per-task part를 compact한 뒤 검증된 deterministic tgz를 만든다."""

    temporary_parent = Path(
        tempfile.mkdtemp(prefix=".tower-vasp-result-", dir=campaign.parent)
    )
    staged = temporary_parent / campaign.name
    try:
        shutil.copytree(
            campaign,
            staged,
            ignore=shutil.ignore_patterns(
                "work",
                "checksums.sha256",
                "finalization.yaml",
                "artifacts",
                "artifact_archives",
                "vasp_parts",
                "failure_parts",
            ),
        )
        (staged / "artifacts").mkdir()
        (staged / "artifact_archives").mkdir()
        (staged / "work").mkdir()
        (staged / "results/vasp_parts").mkdir()
        (staged / "results/failure_parts").mkdir()
        staged_repository = VaspValidationRepository.open_existing(staged)
        source_repository = VaspValidationRepository.open_existing(campaign)
        vasp_rows = source_repository.read_vasp_results().to_pylist()
        if vasp_rows:
            staged_repository.write_vasp_results("finalized", vasp_rows)
        failure_rows = source_repository.read_failures().to_pylist()
        if failure_rows:
            staged_repository.write_failures("finalized", failure_rows)
        _pack_success_artifacts(
            campaign,
            staged,
            int(config.nurion.artifacts["tasks_per_archive"]),
            [str(row["artifact_path"]) for row in vasp_rows],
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
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(tower_config.nurion.worker["queue_state_shard_count"]),
    )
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

    counts = queue.validate_terminal()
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
        metrics = build_energy_force_metric_rows(
            pairs,
            campaign_id=tower_config.energy_force.campaign_id,
            group_labels=tower_config.energy_force.group_labels,
            force_direction_min_norm_eV_A=(
                tower_config.energy_force.force_direction_min_norm_eV_A
            ),
        )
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
    failure_rows = failures.to_pylist()
    summary_path = campaign / "reports/summary.yaml"
    if not summary_path.is_file():
        write_atomic_yaml(
            summary_path,
            {
                "schema_version": 2,
                "campaign_id": tower_config.energy_force.campaign_id,
                "requested_task_count": counts["total"],
                # pair 테이블의 중립 컬럼이 실제로 담고 있는 계보별 원본 필드 이름.
                "structure_ref_holds": (
                    "structure_hash"
                    if repository.structure_source == "structure_db"
                    else "surface_id"
                ),
                "group_label_holds": (
                    "source_label"
                    if repository.structure_source == "structure_db"
                    else "adsorbate"
                ),
                "successful_task_count": counts["done"],
                "terminal_failed_task_count": counts["failed"],
                "failure_attempt_record_count": failures.num_rows,
                "calculation_failure_record_count": sum(
                    row["failure_category"] == "calculation"
                    for row in failure_rows
                ),
                "infrastructure_failure_record_count": sum(
                    row["failure_category"] == "infrastructure"
                    for row in failure_rows
                ),
                "input_failure_record_count": sum(
                    row["failure_category"] == "input" for row in failure_rows
                ),
                "internal_failure_record_count": sum(
                    row["failure_category"] == "internal" for row in failure_rows
                ),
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



__all__ = [
    "build_energy_force_metric_rows",
    "finalize_energy_force_validation",
    "write_energy_force_parity_plots",
]
