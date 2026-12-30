"""Free energy diagrams and volcano plots for HER/OER/ORR.

The input is a :class:`ElectrocatalysisResult` whose ``properties`` have already been computed.
The free energy vs. potential, overpotential, and volcano plot limit are all computed by
:mod:`arcas.properties.electrocatalysis`; this module only arranges and plots them. Saving is
handled by the workflow via :func:`arcas.plots.sheet.save_sheet`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import (
    FreeEnergyDiagramConfig,
    SheetConfig,
    VolcanoConfig,
)
from arcas.plots.sheet import (
    PlotSheet,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.electrocatalysis import (
    ElectrocatalysisResult,
    volcano_apex,
    volcano_descriptor,
    volcano_overpotential,
)
from arcas.properties.property_config import ElectrocatalysisConfig

#: Thermal ordering of free energy diagrams. Matches the correction condition name in
#: ``ElectrocatalysisResult``.
_CORRECTIONS = ("solv", "nonsolv")

#: Reaction name notation.
_REACTION_NAMES = {"her": "HER", "oer": "OER", "orr": "ORR"}

#: Volcano plot x-axis name. Must be equal to ``properties.volcano_descriptor``.
_DESCRIPTOR_LABELS = {
    "her": r"$\Delta G_\mathrm{H}$ (eV)",
    "oer": r"$\Delta G_\mathrm{O} - \Delta G_\mathrm{OH}$ (eV)",
    "orr": r"$\Delta G_\mathrm{OH}$ (eV)",
}

#: Convert Unicode subscripts and superscripts in state labels to Matplotlib math text for fonts
#: that lack the corresponding glyphs.
_SCRIPT_GLYPHS = {
    **{chr(0x2080 + digit): f"$_{digit}$" for digit in range(10)},
    "⁺": "$^{+}$",
    "⁻": "$^{-}$",
}


def _script_label(label: str) -> str:
    """Convert a state name like ``O₂ + *`` into a formatted string with matching subscript notation."""
    return "".join(_SCRIPT_GLYPHS.get(character, character) for character in label)


def _draw_path(
    ax,
    energies_eV: tuple[float, ...],
    *,
    config: FreeEnergyDiagramConfig,
    color: str,
    label: str,
    pds_step_index: int | None = None,
):
    """Draw each state as a horizontal solid line, state intervals as dashed lines or PDS arrows.

    The free energy of a state is represented by the plateau where the intermediate resides,
    i.e., the horizontal line. Dashed lines indicate visual connectivity, not the computed
    transition-state barrier. The PDS arrow also does not represent a barrier but simply
    highlights the most unfavorable step relative to the equilibrium potential.
    """
    half = config.state_width_fraction / 2.0
    handle = None
    for index, energy in enumerate(energies_eV):
        (line,) = ax.plot(
            (index - half, index + half),
            (energy, energy),
            color=color,
            linewidth=config.state_line_width,
            solid_capstyle="butt",
            label=label if index == 0 else "_nolegend_",
        )
        handle = handle or line
        if index + 1 == len(energies_eV):
            continue
        start = (index + half, energy)
        end = (index + 1 - half, energies_eV[index + 1])
        if index == pds_step_index:
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": config.pds_arrow_color,
                    "linewidth": config.pds_arrow_line_width,
                    "mutation_scale": config.pds_arrow_head_size,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
            )
        else:
            ax.plot(
                (start[0], end[0]),
                (start[1], end[1]),
                color=color,
                linestyle=config.connector_line_style,
                linewidth=config.connector_line_width,
            )
    return handle


def plot_free_energy_diagram(
    result: ElectrocatalysisResult,
    electrocatalysis_config: ElectrocatalysisConfig,
    *,
    config: FreeEnergyDiagramConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Generate a free energy diagram sheet with reactions as rows and solv/nonsolv as columns.

    Parameters
    ----------
    result
        Results of :func:`arcas.properties.electrocatalysis.calculate_overpotentials`; if H is
        absent, the HER row is missing, resulting in two rows.
    electrocatalysis_config
        Physical setup for reading the equilibrium potential. Must match the one used when
        computing the result.
    config, sheet_config
        Plot configuration. If None, reads the default value from `configs/plots/`.

    Behavior
    --------
    The solv/nonsolv panels for the same reaction share only the y-axis; by preventing the small
    energy difference in HER from being overshadowed by the large scale of OER/ORR, both
    correction conditions can be directly compared.

    Returns
    -------
    A plot, reproducibility table (state-dependent free energy), and explanation contained in
    :class:`PlotSheet`.
    """
    config = config or FreeEnergyDiagramConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    reactions = result.reactions
    rows: list[dict[str, object]] = []
    legend: dict[str, object] = {}
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            len(reactions),
            len(_CORRECTIONS),
            height_mm=config.row_height_mm * len(reactions),
        )
        for row, reaction in enumerate(reactions):
            equilibrium = electrocatalysis_config.equilibrium_potential(reaction)
            potentials: list[tuple[float, str]] = []
            if config.show_zero_potential:
                potentials.append((0.0, config.zero_potential_color))
            # The equilibrium potential of HER is 0 V, so the same line is not drawn twice.
            if config.show_equilibrium_potential and not (
                config.show_zero_potential and equilibrium == 0.0
            ):
                potentials.append((equilibrium, config.equilibrium_potential_color))
            axes = sheet.axes[row * len(_CORRECTIONS) : (row + 1) * len(_CORRECTIONS)]
            for column, (ax, correction) in enumerate(
                zip(axes, _CORRECTIONS, strict=True)
            ):
                path = result.path(reaction, correction)
                for potential, color in potentials:
                    label = f"U = {potential:g} V"
                    pds = None
                    if (
                        config.pds_arrow_show
                        and reaction in {"oer", "orr"}
                        and potential == equilibrium
                    ):
                        pds = path.potential_determining_step_index
                    energies = path.free_energies_at_potential(potential)
                    handle = _draw_path(
                        ax,
                        energies,
                        config=config,
                        color=color,
                        label=label,
                        pds_step_index=pds,
                    )
                    legend.setdefault(label, handle)
                    for index, (state, energy) in enumerate(
                        zip(path.state_labels, energies, strict=True)
                    ):
                        rows.append(
                            {
                                "reaction": reaction,
                                "correction": correction,
                                "potential_V": potential,
                                "state_index": index,
                                "state_label": state,
                                "free_energy_eV": energy,
                                "overpotential_V": path.overpotential_V,
                                "potential_determining_step": (
                                    path.potential_determining_step
                                ),
                                "limiting_potential_V": path.limiting_potential_V,
                            }
                        )
                ax.set_xticks(
                    range(len(path.state_labels)),
                    [_script_label(state) for state in path.state_labels],
                )
                ax.set_title(f"{_REACTION_NAMES[reaction]}, {correction}")
                if column == 0:
                    ax.set_ylabel(r"$\Delta G$ (eV)")
                if row == len(reactions) - 1:
                    ax.set_xlabel("Reaction coordinate")
                if config.show_overpotential:
                    upper = config.annotation_location(reaction) == "upper_left"
                    margin = config.annotation_margin_fraction
                    ax.text(
                        margin,
                        1.0 - margin if upper else margin,
                        rf"$\eta$ = {path.overpotential_V:.2f} V",
                        transform=ax.transAxes,
                        ha="left",
                        va="top" if upper else "bottom",
                    )
            # Compare only two correction conditions for the same reaction within the same y
            # range.
            axes[1].sharey(axes[0])
            for ax in axes:
                ax.margins(y=config.vertical_margin)
            axes[1].tick_params(labelleft=False)
        sheet.figure.legend(
            handles=list(legend.values()),
            labels=list(legend),
            loc="outside upper center",
            ncols=len(legend),
            frameon=sheet_config.legend_frameon,
            handlelength=sheet_config.legend_handle_length,
        )
        panel_labels(sheet)
    description = format_description(
        "Reaction free energies at different potentials",
        "Rows correspond to reactions (HER/OER/ORR) and columns to adsorption free energy corrections (solv, nonsolv). "
        "The panels in each row share a y-axis.",
        [
            (
                "Solid horizontal lines",
                "Free energy ΔG (eV) of each intermediate relative to the initial state at 0 eV",
            ),
            (
                "Dotted line",
                "Visual connections between states. These do not represent calculated barriers.",
            ),
            (
                "Arrows",
                "Potential-determining step (PDS) at equilibrium. The arrow does not measure a kinetic barrier.",
            ),
            ("Color", "Potential U relative to RHE (see legend)"),
            ("η", "Thermodynamic overpotential (V). For HER the descriptor is |ΔG_H|."),
        ],
        [
            ("reaction, correction", "Reaction and correction scheme"),
            ("potential_V", "Potential U (V) for this curve"),
            ("state_index, state_label", "State index and name"),
            ("free_energy_eV", "Free energy of the state at potential U (eV)"),
            ("overpotential_V", "Overpotential along this pathway (V)"),
            ("potential_determining_step", "Name of the PDS"),
            ("limiting_potential_V", "Limiting potential U_L (V), empty for HER"),
        ],
        [
            "ΔG = E_ads + G_corr. The correction_source field in the electrocatalysis settings identifies the source of the corrections.",
            "For HER, |ΔG_H| is a CHE descriptor. It does not predict a kinetic overpotential.",
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)


def plot_volcano(
    results: Mapping[str, ElectrocatalysisResult],
    reaction: str,
    correction: str,
    electrocatalysis_config: ElectrocatalysisConfig,
    *,
    config: VolcanoConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Plot the overpotentials of multiple catalysts against the descriptor and overlay the scaling
    relation limit lines.

    Parameters
    ----------
    results
        Catalyst name → :class:`ElectrocatalysisResult`. The result must come from the same
        method and reference set.
    reaction
        ``her``, ``oer``, ``orr``.
    correction
        'solv' or 'nonsolv'
    electrocatalysis_config
        Physical setup with equilibrium potential and scaling value c = ΔG_OOH − ΔG_OH.

    Behavior
    --------
    The y-axis is −η(V). Higher values indicate better catalysts, so the volcano peak appears at
    the top. The points represent the overpotential calculated over all four stages, while the
    lines correspond to the two-stage limit lines of :func:`volcano_overpotential`.

    Returns
    -------
    :class:`PlotSheet` groups points and lines together based on the ``kind`` column.

    Raises
    ------
    Raises ValueError if ``results`` is empty or if the reaction/adjustment name is incorrect.
    """
    if not results:
        raise ValueError("volcano requires at least one result")
    if reaction not in _REACTION_NAMES:
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
    config = config or VolcanoConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    names = list(results)
    descriptors = np.array(
        [volcano_descriptor(results[name], reaction, correction) for name in names]
    )
    overpotentials = np.array(
        [results[name].path(reaction, correction).overpotential_V for name in names]
    )
    # Include the apex (the descriptor where the two boundaries meet) within the range to
    # prevent the volcano shape from being cut off.
    apex = volcano_apex(reaction, config=electrocatalysis_config)
    low = min(descriptors.min(), apex) - config.descriptor_padding_eV
    high = max(descriptors.max(), apex) + config.descriptor_padding_eV
    line_x = np.linspace(low, high, config.line_points)
    line_y = volcano_overpotential(line_x, reaction, config=electrocatalysis_config)

    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        ax.plot(line_x, -line_y, color=config.line_color)
        ax.plot(
            descriptors,
            -overpotentials,
            linestyle="none",
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size,
            color=config.point_color,
        )
        if config.label_points:
            for name, x, y in zip(names, descriptors, overpotentials, strict=True):
                ax.annotate(
                    name,
                    (x, -y),
                    xytext=config.label_offset_points,
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                )
        ax.set_xlabel(_DESCRIPTOR_LABELS[reaction])
        ax.set_ylabel(rf"$-\eta_\mathrm{{{_REACTION_NAMES[reaction]}}}$ (V)")
    rows = [
        {
            "kind": "catalyst",
            "name": name,
            "descriptor_eV": float(x),
            "overpotential_V": float(y),
        }
        for name, x, y in zip(names, descriptors, overpotentials, strict=True)
    ] + [
        {
            "kind": "limit_line",
            "name": None,
            "descriptor_eV": float(x),
            "overpotential_V": float(y),
        }
        for x, y in zip(line_x, line_y, strict=True)
    ]
    description = format_description(
        f"{_REACTION_NAMES[reaction]} volcano ({correction})",
        "Thermodynamic overpotential versus the descriptor for each catalyst, with the limit from the scaling relation overlaid. "
        "The vertical axis shows −η, so higher points have smaller overpotentials.",
        [
            ("x-axis", _DESCRIPTOR_LABELS[reaction].replace("$", "")),
            ("y-axis", "−η (V)"),
            ("Points (○)", "Overpotential from all four steps for each catalyst"),
            (
                "Line",
                "Two-step limit from the scaling relation ΔG_OOH = ΔG_OH + c "
                f"(c = {electrocatalysis_config.ooh_oh_scaling_eV:g} eV)",
            ),
        ],
        [
            ("kind", "catalyst (point) or limit_line (line)"),
            ("name", "Catalyst name, empty for the line"),
            ("descriptor_eV", "Horizontal coordinate (eV)"),
            ("overpotential_V", "Overpotential η (V), plotted as −η"),
        ],
        [
            f"Source of c: {electrocatalysis_config.scaling_source}.",
            "The distance from the line reflects how far each catalyst deviates from the scaling relation.",
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)
