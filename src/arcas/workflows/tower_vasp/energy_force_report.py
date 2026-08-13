"""SevenNet–VASP energy/force parity 결과를 headless 그림으로 기록한다."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.tower_vasp_config import EnergyForceReportConfig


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
) -> None:
    """label별 scatter와 y=x 선을 같은 축 범위로 PNG 하나에 쓴다."""

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values_x = np.asarray(x, dtype=float)
    values_y = np.asarray(y, dtype=float)
    label_array = np.asarray(labels, dtype=object)
    if values_x.shape != values_y.shape or label_array.shape != values_x.shape:
        raise ValueError("parity x/y/label arrays must have equal 1D shape")
    lower, upper = _equal_axis(
        values_x,
        values_y,
        minimum_span,
        config.axis_padding_fraction,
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
    if len(set(labels)) > 1:
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_energy_force_parity_plots(
    pair_records: Sequence[Mapping[str, Any]],
    metric_summaries: Sequence[Mapping[str, Any]],
    output_directory: str | Path,
    report_config: EnergyForceReportConfig,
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

    반환값
    ------
    실제 생성한 PNG와 ``parity_plot_metadata.yaml`` 경로. normal 성공 pair가 없으면
    정상 그림을 가장하지 않고 metadata만 씁니다.
    """

    if not isinstance(report_config, EnergyForceReportConfig):
        raise TypeError("report_config must be EnergyForceReportConfig")
    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise FileNotFoundError(output)
    if any(output.iterdir()):
        raise FileExistsError(f"report output directory must be empty: {output}")
    normal = [row for row in pair_records if bool(row["primary_parity_included"])]
    anomaly = [row for row in pair_records if row["audit_membership_codes"]]
    written: list[Path] = []
    if normal:
        vasp_energy_per_atom = np.asarray(
            [row["vasp_e0_per_atom_eV"] for row in normal], dtype=float
        )
        sevennet_energy_per_atom = np.asarray(
            [row["sevennet_energy_per_atom_eV"] for row in normal], dtype=float
        )
        adsorbates = [str(row["adsorbate"]) for row in normal]
        per_atom_path = output / "energy_per_atom_parity.png"
        _write_parity_plot(
            per_atom_path,
            vasp_energy_per_atom,
            sevennet_energy_per_atom,
            adsorbates,
            x_label="VASP E0 (eV/atom)",
            y_label="SevenNet energy (eV/atom)",
            title="Normal primary: energy (eV/atom)",
            minimum_span=report_config.minimum_energy_per_atom_axis_span_eV,
            config=report_config,
        )
        written.append(per_atom_path)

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
        force_path = output / "force_component_parity.png"
        _write_parity_plot(
            force_path,
            vasp_force,
            sevennet_force,
            force_labels,
            x_label="VASP force component (eV/A)",
            y_label="SevenNet force component (eV/A)",
            title="Normal primary: force components",
            minimum_span=report_config.minimum_force_axis_span_eV_A,
            config=report_config,
        )
        written.append(force_path)

    if anomaly:
        path = output / "anomaly_audit_parity.png"
        labels = [
            "+".join(str(value) for value in row["audit_membership_codes"])
            for row in anomaly
        ]
        _write_parity_plot(
            path,
            [row["vasp_e0_per_atom_eV"] for row in anomaly],
            [row["sevennet_energy_per_atom_eV"] for row in anomaly],
            labels,
            x_label="VASP E0 (eV/atom)",
            y_label="SevenNet energy (eV/atom)",
            title="Anomaly audit: energy (eV/atom; memberships may overlap)",
            minimum_span=report_config.minimum_energy_per_atom_axis_span_eV,
            config=report_config,
        )
        written.append(path)

    metadata_path = write_atomic_yaml(
        output / "parity_plot_metadata.yaml",
        {
            "schema_version": 1,
            "normal_pair_count": len(normal),
            "anomaly_audit_pair_count": len(anomaly),
            "anomaly_membership_may_overlap": True,
            "plot_files": [path.name for path in written],
            "metrics": [dict(row) for row in metric_summaries],
        },
        replace_existing=False,
    )
    written.append(metadata_path)
    return tuple(written)


__all__ = ["write_energy_force_parity_plots"]
