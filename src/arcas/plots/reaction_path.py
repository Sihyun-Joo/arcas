"""NEB reaction path, convergence history, reaction energy profile diagram.

The path height, peak, and reaction energy values are directly taken from those already computed
by :mod:`arcas.properties.reaction_path`. This module does not re-implement the barrier formula.
Saving is handled by the workflow via :func:`arcas.plots.sheet.save_sheet`.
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
    """Do not copy the barrier formula; use only values already computed in properties."""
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
    """Generate a sheet plotting NEB image energy accumulated against migration distance.

    Parameters
    ----------
    summary
        Result of :func:`arcas.properties.reaction_path.analyze_reaction_path` or its
        ``to_dict()``.
    status
        Numerical status, such as ``converged``, recorded in the description.

    Behavior
    --------
    Only actual image points are connected by straight lines. It does not mix with TS potential
    energy surface plots. The highest image is marked with a ○ of a different color.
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
        "Energy along the NEB path",
        f"Energies of the NEB images versus cumulative displacement. Numerical status: {status}. "
        f"forward path height = {values['forward_path_height_eV']!r} eV, "
        f"reverse = {values['reverse_path_height_eV']!r} eV, "
        f"ΔE = {values['reaction_energy_eV']!r} eV.",
        [
            (
                "x-axis",
                "Cumulative displacement of mobile atoms from the initial state (Å)",
            ),
            ("y-axis", "E(image) − E(IS) (eV)"),
            (
                "Circles and lines",
                "NEB images connected by straight segments without interpolation",
            ),
            ("Contrasting circle", "Highest-energy image"),
            ("Dotted line", "Baseline at 0 eV (initial state)"),
        ],
        [
            ("image_index", "Image index"),
            ("cumulative_displacement_A", "Cumulative displacement (Å)"),
            ("energy_eV", "Image energy (eV)"),
            ("relative_energy_eV", "Energy relative to the initial state (eV)"),
            ("is_path_maximum", "Whether this image has the highest energy"),
        ],
        [
            "The path maximum is the highest image energy regardless of climbing-image convergence.",
            "Do not interpret a failed optimization as a barrier measurement.",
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
    """Generate a sheet that plots the maximum NEB force residuals per optimization step for each
    stage.

    Parameters
    ----------
    history
        Records the stage_id, step, and residual (eV/Å); the IDPP objective function does not
        include physical NEB residual.
    thresholds
        Convergence criteria per stage (eV/Å). Plotted with the same color lines.

    Raises
    ------
    Raises ValueError if the record is empty or infinite.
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
                # The reference line is not data and is therefore represented by a dashed line
                # of the same color.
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
        "NEB convergence history",
        f"Maximum NEB force residual on mobile atoms by stage and optimizer step. Numerical status: {status}.",
        [
            ("x-axis", "Optimizer step within the stage"),
            (
                "y-axis",
                "Maximum NEB force residual on mobile atoms (eV Å⁻¹), logarithmic scale",
            ),
            ("Solid line color", "stage"),
            ("Dashed line of the same color", "Convergence threshold for this stage"),
        ],
        [
            ("stage_id", "NEB stage name"),
            ("step", "Step within the stage"),
            ("residual_eV_per_A", "Maximum NEB force residual (eV Å⁻¹)"),
            (
                "threshold_eV_per_A",
                "Convergence threshold (eV Å⁻¹), empty if unspecified",
            ),
        ],
        [
            "The IDPP objective is excluded because it does not measure a physical NEB force residual."
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)


def check_diagram_inputs(
    state_energies_eV: Sequence[float],
    transition_state_energies_eV: Sequence[float | None],
    state_labels: Sequence[str],
) -> tuple[np.ndarray, list[float | None], list[str]]:
    """Validate and normalize reaction energy diagrams without graphical representation.

    Works identically to matplotlib-free plotting by issuing the same input error messages in
    all input settings.

    Returns
    -------
    (TS energy array, list of float or None, list of state names)

    Raises
    ------
    Raises a ``ValueError`` if the number does not match, the values are not finite, or the
    transition state energy is lower than both initial and final states.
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
    """Generate a schematic that connects transition states in a parabolic shape while preserving the
    same reference state/TS height.

    Parameters
    ----------
    state_energies_eV
        Relative energies of n intermediate states. CHE correction and common reference are
        defined by the caller.
    transition_state_energies_eV
        The absolute height of the TS in n−1 intervals or None. This is not the activation
        barrier but the height of the IS plus the barrier. None means the interval has no TS and
        is connected only by a straight line.
    state_labels
        n state names.
    energy_label
        Y-axis label consistent with the computational basis (e.g., ``$\\Delta G$ (eV)``).

    Raises
    ------
    Raises a ``ValueError`` if the number does not match, values are infinite, or the transition
    state (TS) is lower than both reactant and product states. The transition state energy is
    not arbitrarily increased.

    Notes
    -----
    A schematic connecting the endpoints and transition state of a double parabola; curvature
    and x-axis have no kinetic meaning.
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
            # Two parabolas sharing a common vertex: despite differing IS/FS heights, the TS
            # height is preserved exactly.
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
        "Reaction energy diagram",
        "Horizontal lines mark state energies. Two parabolic arcs connect each transition state (TS) to its adjacent states.",
        [
            ("Horizontal lines", "Intermediate state energy"),
            (
                "Contrasting dashed curve",
                "Schematic TS connection. Curvature and horizontal positions have no kinetic interpretation.",
            ),
            ("Straight dashed line of the same color", "Segment with no specified TS"),
            ("Numbers", "TS energy (eV)"),
            ("y-axis", energy_label.replace("$", "")),
        ],
        [
            ("kind", "state or transition_state"),
            ("index", "Zero-based index of the state or the segment containing the TS"),
            ("label", "State name or TS index"),
            (
                "energy_eV",
                "Energy relative to the common reference (eV). TS entries give energies before subtraction of the initial state.",
            ),
        ],
        [
            "Input energies set the reference. This function adds no potential, solvent or vibrational corrections."
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)
