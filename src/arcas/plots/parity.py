"""계산값 대 기준값 parity 그림(예: SevenNet 대 VASP energy·force).

축 범위·표본 선택·통계는 호출자(Tower VASP 검증 workflow와 ``properties.energy_force_metrics``)가
정한다. 이 모듈은 받은 점과 축 범위를 그리기만 한다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import SheetConfig
from arcas.plots.sheet import (
    PlotSheet,
    add_legend,
    format_description,
    new_sheet,
    style_context,
)


def plot_parity(
    x,
    y,
    labels: Sequence[str],
    *,
    axis_limits: tuple[float, float],
    x_label: str,
    y_label: str,
    width_mm: float,
    height_mm: float,
    marker_area_pt2: float,
    marker_alpha: float,
    annotation_lines: Sequence[str] = (),
    title: str | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """label별 산점도와 y = x 선을 같은 x·y 범위로 그린 sheet를 만든다.

    입력값
    ------
    x, y, labels
        같은 길이의 1차원 값과 그룹 이름.
    axis_limits
        x·y 공통 범위. 축 밖 점도 표에는 남는다(호출자가 개수를 따로 기록한다).
    width_mm, height_mm, marker_area_pt2, marker_alpha
        Tower VASP report 설정에서 오는 크기·점 표현.
    annotation_lines
        축 안 왼쪽 위 상자에 넣을 통계 문장. 검증 report의 기존 계약이라 유지한다.
    title
        그림에 쓰지 않고 설명·출처에만 남긴다(MANUAL Plot [1]).

    오류
    ----
    배열 모양이 다르면 ``ValueError``.
    """
    sheet_config = sheet_config or SheetConfig.from_yaml()
    values_x = np.asarray(x, dtype=float)
    values_y = np.asarray(y, dtype=float)
    label_array = np.asarray(labels, dtype=object)
    if values_x.shape != values_y.shape or label_array.shape != values_x.shape:
        raise ValueError("parity x/y/label arrays must have equal 1D shape")
    lower, upper = axis_limits
    groups = sorted({str(value) for value in label_array})
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, width_mm, 1, 1, height_mm=height_mm)
        ax = sheet.axes[0]
        for label in groups:
            mask = label_array == label
            ax.scatter(
                values_x[mask],
                values_y[mask],
                s=marker_area_pt2,
                alpha=marker_alpha,
                marker=sheet_config.marker,
                linewidths=0.0,
                label=label,
            )
        ax.plot([lower, upper], [lower, upper], color=sheet_config.ink_color)
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        if annotation_lines:
            from matplotlib.offsetbox import AnchoredText

            ax.add_artist(
                AnchoredText(
                    "\n".join(annotation_lines), loc="upper left", frameon=False
                )
            )
        if len(groups) > 1:
            # 통계 상자가 왼쪽 위에 있으므로 범례는 반대편 아래에 둔다.
            add_legend(ax, sheet_config, loc="lower right")
    table = pa.table(
        {
            "label": [str(value) for value in label_array],
            "x": values_x.tolist(),
            "y": values_y.tolist(),
        }
    )
    description = format_description(
        title or "Parity",
        "같은 범위의 x·y 축에 계산값 대 기준값을 찍고 y = x 선을 겹쳤다.",
        [
            ("x축", x_label.replace("$", "")),
            ("y축", y_label.replace("$", "")),
            ("○", "표본. 색은 그룹(범례)"),
            ("선", "y = x"),
            ("왼쪽 위 글", "통계(호출자가 계산)"),
        ],
        [("label", "그룹"), ("x", x_label), ("y", y_label)],
        ["축 밖 점은 그림에서 보이지 않지만 표와 통계에는 포함된다."],
    )
    return replace(
        sheet,
        table=table,
        description=description,
        metadata={"axis_limits": [lower, upper], "title": title},
    )
