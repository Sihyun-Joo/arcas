"""Plot of computed values versus reference values parity (e.g., SevenNet versus VASP
energy·force).

The caller selects samples, axis limits and statistics. See ``properties.energy_force_metrics``
for metric definitions. This module draws the supplied points and axes.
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
    """Create a sheet that plots scatter points by label along with the y = x line within the same x-y
    range.

    Parameters
    ----------
    x, y, labels
        A list of one-dimensional values of the same length with group names.
    axis_limits
        Shared range of x·y. Points outside the axes remain in the table (caller records the
        count separately).
    width_mm, height_mm, marker_area_pt2, marker_alpha
        Dimensions and marker settings for the parity plot.
    annotation_lines
        Statistics to display in the upper left of the axes.
    title
        Include this information only in the description and provenance record.

    Raises
    ------
    ValueError if the shapes do not match.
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
            # The statistics box is in the top-left, so the legend is placed on the opposite
            # bottom side.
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
        "Computed and reference values share the same axis limits, with the line y = x for comparison.",
        [
            ("x-axis", x_label.replace("$", "")),
            ("y-axis", y_label.replace("$", "")),
            ("○", "Samples colored by group (see legend)"),
            ("Line", "y = x"),
            ("Upper-left annotation", "Statistics supplied by the caller"),
        ],
        [("label", "Group"), ("x", x_label), ("y", y_label)],
        ["The table and statistics include points outside the displayed range."],
    )
    return replace(
        sheet,
        table=table,
        description=description,
        metadata={"axis_limits": [lower, upper], "title": title},
    )
