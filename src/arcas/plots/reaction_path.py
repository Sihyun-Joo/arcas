"""NEB 반응 경로, 수렴 이력, 반응 에너지 도식 그림.

경로 높이·peak·반응 에너지는 :mod:`arcas.properties.reaction_path`가 이미 계산한 값을
그대로 쓴다. 이 모듈은 장벽 공식을 다시 구현하지 않는다. 저장은 workflow가
:func:`arcas.plots.sheet.save_sheet`로 한다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import ReactionPathPlotConfig, SheetConfig
from arcas.plots.sheet import (
    PlotSheet,
    add_legend,
    format_description,
    new_sheet,
    style_context,
)
from arcas.properties.reaction_path import ReactionPathSummary


def _summary_values(summary: ReactionPathSummary | Mapping) -> dict:
    """이미 properties에서 계산한 값만 쓰고 장벽 공식을 복제하지 않는다."""
    if isinstance(summary, ReactionPathSummary):
        return summary.to_dict()
    return dict(summary)


def plot_path_profile(
    summary: ReactionPathSummary | Mapping,
    *,
    status: str = "unknown",
    config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """NEB image 에너지를 누적 이동거리에 대해 그린 sheet를 만든다.

    입력값
    ------
    summary
        :func:`arcas.properties.reaction_path.analyze_reaction_path` 결과 또는 그 ``to_dict()``.
    status
        수치 상태(예: ``converged``). 그림에는 쓰지 않고 설명에만 남긴다(MANUAL Plot [1]).

    기능
    ----
    실제 image 점만 직선으로 잇는다. TS 포물선 도식과 섞지 않는다. 가장 높은 image는 다른
    색의 ○로 표시한다.
    """
    config = config or ReactionPathPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    values = _summary_values(summary)
    x = list(values["cumulative_displacement_A"])
    y = list(values["relative_energies_eV"])
    peak = int(values["maximum_index"])
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        ax.axhline(
            0.0,
            color=config.path_color,
            linestyle=config.reference_line_style,
            linewidth=config.reference_line_width,
        )
        ax.plot(
            x,
            y,
            color=config.path_color,
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size,
            label="NEB images",
        )
        ax.plot(
            x[peak],
            y[peak],
            linestyle="none",
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size,
            color=config.maximum_color,
            label="Path maximum",
        )
        ax.set_xlabel("Cumulative displacement (Å)")
        ax.set_ylabel(r"$E - E_\mathrm{IS}$ (eV)")
        add_legend(ax, sheet_config, loc="best")
    table = pa.table(
        {
            "image_index": list(range(len(x))),
            "cumulative_displacement_A": x,
            "energy_eV": list(values["energies_eV"]),
            "relative_energy_eV": y,
            "is_path_maximum": [index == peak for index in range(len(x))],
        }
    )
    description = format_description(
        "NEB image 에너지 경로",
        f"실제 NEB image 에너지를 누적 이동거리에 대해 그렸다. 수치 상태: {status}. "
        f"forward path height = {values['forward_path_height_eV']!r} eV, "
        f"reverse = {values['reverse_path_height_eV']!r} eV, "
        f"ΔE = {values['reaction_energy_eV']!r} eV.",
        [
            ("x축", "IS부터 누적한 mobile 원자 이동거리 (Å)"),
            ("y축", "E(image) − E(IS) (eV)"),
            ("○와 선", "NEB image와 그 사이 직선 연결(보간 아님)"),
            ("다른 색 ○", "에너지가 가장 높은 image"),
            ("점선", "0 eV(IS) 기준선"),
        ],
        [
            ("image_index", "image 순서"),
            ("cumulative_displacement_A", "누적 이동거리 (Å)"),
            ("energy_eV", "image 에너지 (eV)"),
            ("relative_energy_eV", "IS 기준 상대 에너지 (eV)"),
            ("is_path_maximum", "가장 높은 image 여부"),
        ],
        [
            "path maximum은 climbing image 수렴 여부와 무관한 image 최고점이다.",
            "수치 실패 상태의 경로를 장벽으로 해석하지 않는다.",
        ],
    )
    return replace(sheet, table=table, description=description)


def plot_convergence_history(
    history: Iterable[Mapping],
    *,
    status: str = "unknown",
    thresholds: Mapping[str, float] | None = None,
    config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """stage별 최대 NEB 힘 잔차를 optimizer step에 대해 그린 sheet를 만든다.

    입력값
    ------
    history
        ``stage_id``, ``step``, ``residual``(eV/Å)을 가진 기록. IDPP 목적함수는 물리 NEB
        residual이 아니므로 넣지 않는다.
    thresholds
        stage별 수렴 기준(eV/Å). 같은 색 파선으로 그린다.

    오류
    ----
    기록이 비었거나 유한하지 않으면 ``ValueError``.
    """
    config = config or ReactionPathPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    grouped: dict[str, tuple[list[float], list[float]]] = {}
    for row in history:
        stage, step, residual = row["stage_id"], row["step"], row["residual"]
        if not np.isfinite(residual) or not np.isfinite(step):
            raise ValueError("convergence history must be finite")
        steps, residuals = grouped.setdefault(str(stage), ([], []))
        steps.append(step)
        residuals.append(residual)
    if not grouped:
        raise ValueError("convergence history is empty")
    thresholds = dict(thresholds or {})
    rows: list[dict[str, object]] = []
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        for stage, (steps, residuals) in grouped.items():
            (line,) = ax.plot(steps, residuals, label=stage)
            if stage in thresholds:
                # 기준선은 데이터가 아니므로 같은 색의 파선으로 구분한다.
                ax.axhline(
                    thresholds[stage],
                    color=line.get_color(),
                    linestyle=config.diagram_line_style,
                    linewidth=config.reference_line_width,
                )
            rows += [
                {
                    "stage_id": stage,
                    "step": step,
                    "residual_eV_per_A": residual,
                    "threshold_eV_per_A": thresholds.get(stage),
                }
                for step, residual in zip(steps, residuals, strict=True)
            ]
        ax.set_yscale("log")
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel(r"Max. NEB force (eV $\mathrm{Å^{-1}}$)")
        add_legend(ax, sheet_config, loc="upper right")
    description = format_description(
        "NEB 수렴 이력",
        f"stage별 최대 mobile NEB 힘 잔차를 optimizer step에 대해 그렸다. 수치 상태: {status}.",
        [
            ("x축", "stage 안의 optimizer step"),
            ("y축", "최대 mobile NEB 힘 잔차 (eV Å⁻¹), log 축"),
            ("실선 색", "stage"),
            ("같은 색 파선", "그 stage의 수렴 기준"),
        ],
        [
            ("stage_id", "NEB stage 이름"),
            ("step", "stage 안의 step"),
            ("residual_eV_per_A", "최대 NEB 힘 잔차 (eV Å⁻¹)"),
            ("threshold_eV_per_A", "수렴 기준 (eV Å⁻¹). 없으면 비어 있음"),
        ],
        ["IDPP 목적함수는 물리 NEB residual이 아니므로 포함하지 않는다."],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)


def check_diagram_inputs(
    state_energies_eV: Sequence[float],
    transition_state_energies_eV: Sequence[float | None],
    state_labels: Sequence[str],
) -> tuple[np.ndarray, list[float | None], list[str]]:
    """반응 에너지 도식 입력을 그림 없이 검증하고 정규화한다.

    그림을 끈 설정에서도 같은 입력 오류를 똑같이 알리도록 matplotlib 없이 동작한다.

    반환값
    ------
    ``(상태 에너지 배열, float 또는 None인 TS 목록, 상태 이름 목록)``.

    오류
    ----
    개수가 맞지 않거나, 값이 유한하지 않거나, TS가 양쪽 상태보다 낮으면 ``ValueError``.
    """
    states = np.asarray(state_energies_eV, dtype=float)
    peaks = list(transition_state_energies_eV)
    labels = list(state_labels)
    if states.ndim != 1 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("state energies require at least two finite scalar values")
    if len(peaks) != len(states) - 1 or len(labels) != len(states):
        raise ValueError("TS and label counts must match the state sequence")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("state_labels must be nonempty strings")
    for index, peak in enumerate(peaks):
        if peak is None:
            continue
        if (
            isinstance(peak, (bool, np.bool_))
            or not np.isscalar(peak)
            or not np.isfinite(float(peak))
            or float(peak) < max(states[index], states[index + 1])
        ):
            raise ValueError(
                "TS height must be finite and at least both adjacent state energies"
            )
        peaks[index] = float(peak)
    return states, peaks, labels


def plot_reaction_diagram(
    state_energies_eV: Sequence[float],
    transition_state_energies_eV: Sequence[float | None],
    *,
    state_labels: Sequence[str],
    energy_label: str = r"$E$ (eV)",
    config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """같은 기준의 상태/TS 높이를 보존하며 TS를 포물선 모양으로 잇는 도식을 만든다.

    입력값
    ------
    state_energies_eV
        n개 중간 상태의 상대 에너지. CHE 보정과 공통 기준은 호출자가 정한다.
    transition_state_energies_eV
        n−1개 구간의 TS 절대 높이 또는 ``None``. activation barrier가 아니라 해당 IS 높이에
        barrier를 더한 높이다. ``None``은 TS가 없는 구간으로 직선만 잇는다.
    state_labels
        n개 상태 이름.
    energy_label
        계산 근거에 맞춘 세로축 이름(예: ``$\\Delta G$ (eV)``).

    오류
    ----
    개수가 맞지 않거나, 값이 유한하지 않거나, TS가 양쪽 상태보다 낮으면 ``ValueError``.
    낮은 TS를 임의로 올리지 않는다.

    주의
    ----
    두 포물선 가지는 endpoint와 TS를 잇는 도식이다. 곡률과 가로축에는 kinetics 의미가 없다.
    """
    config = config or ReactionPathPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    states, peaks, labels = check_diagram_inputs(
        state_energies_eV, transition_state_energies_eV, state_labels
    )

    half = config.diagram_plateau_width / 2.0
    rows: list[dict[str, object]] = [
        {"kind": "state", "index": index, "label": label, "energy_eV": float(energy)}
        for index, (label, energy) in enumerate(zip(labels, states, strict=True))
    ]
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        for index, energy in enumerate(states):
            ax.plot(
                [index - half, index + half],
                [energy, energy],
                color=config.path_color,
                solid_capstyle="butt",
            )
        for index, peak in enumerate(peaks):
            left, right = index + half, index + 1 - half
            if peak is None:
                ax.plot(
                    [left, right],
                    states[index : index + 2],
                    color=config.path_color,
                    linestyle=config.diagram_line_style,
                    linewidth=config.reference_line_width,
                )
                continue
            middle = (left + right) / 2.0
            # 가운데 꼭짓점을 공유하는 두 포물선: IS/FS 높이가 달라도 TS 높이를 정확히 지킨다.
            count = (config.diagram_curve_points + 1) // 2
            x_left = np.linspace(left, middle, count)
            x_right = np.linspace(middle, right, count)
            y_left = (
                peak
                - (peak - states[index]) * ((x_left - middle) / (left - middle)) ** 2
            )
            y_right = (
                peak
                - (peak - states[index + 1])
                * ((x_right - middle) / (right - middle)) ** 2
            )
            ax.plot(
                np.concatenate([x_left, x_right[1:]]),
                np.concatenate([y_left, y_right[1:]]),
                color=config.maximum_color,
                linestyle=config.diagram_line_style,
            )
            if config.annotate_transition_states:
                ax.annotate(
                    config.transition_state_label_format.format(peak),
                    (middle, peak),
                    xytext=(0.0, sheet_config.font_size_pt / 2.0),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                )
            rows.append(
                {
                    "kind": "transition_state",
                    "index": index,
                    "label": f"TS{index + 1}",
                    "energy_eV": peak,
                }
            )
        ax.set_xticks(np.arange(len(states)), labels)
        ax.set_xlabel("Reaction coordinate")
        ax.set_ylabel(energy_label)
        ax.margins(y=config.diagram_vertical_margin)
    description = format_description(
        "반응 에너지 도식",
        "상태 에너지는 수평선, TS는 양쪽 상태와 TS 높이를 잇는 두 포물선 도식으로 그렸다.",
        [
            ("수평선", "중간 상태 에너지"),
            (
                "다른 색 파선 곡선",
                "TS 연결 도식. 곡률과 가로축에는 kinetics 의미가 없음",
            ),
            ("같은 색 파선 직선", "TS가 주어지지 않은 구간"),
            ("숫자", "TS 높이 (eV)"),
            ("y축", energy_label.replace("$", "")),
        ],
        [
            ("kind", "state 또는 transition_state"),
            ("index", "상태 순서 또는 TS가 있는 구간 번호(0부터)"),
            ("label", "상태 이름 또는 TS 번호"),
            ("energy_eV", "공통 기준의 에너지 (eV). TS는 barrier가 아니라 높이"),
        ],
        ["전위·용매·진동 보정은 이 함수가 만들지 않는다. 입력값의 기준을 따른다."],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)
