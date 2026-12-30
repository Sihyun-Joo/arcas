"""Two-panel oxygen reaction diagram for the fourth README example."""

from collections.abc import Mapping
from dataclasses import replace

import pyarrow as pa

from arcas.plots.electrocatalysis import _draw_path, _script_label
from arcas.plots.plot_config import FreeEnergyDiagramConfig, SheetConfig
from arcas.plots.sheet import PlotSheet, new_sheet, panel_labels, style_context
from arcas.properties.electrocatalysis import (
    ReactionFreeEnergyPath,
    _apply_free_energy_corrections,
    _build_oer_path,
    _reverse_oer_path_to_orr,
    _validate_adsorption_energies,
)
from arcas.properties.property_config import ElectrocatalysisConfig


def oxygen_reaction_diagram(
    adsorption_energies_eV: Mapping[str, float], *, config: ElectrocatalysisConfig
) -> tuple[ReactionFreeEnergyPath, ReactionFreeEnergyPath, PlotSheet]:
    """Return OER and four-electron ORR paths and their shared figure and data."""
    # Use the same ARCAS path builders as calculate_overpotentials for just one
    # set of intermediates. Reversing OER keeps both directions consistent.
    energies = _validate_adsorption_energies(adsorption_energies_eV)
    correction = "nonsolv"
    offsets = config.corrections(correction)
    equilibrium = config.equilibrium_potential("oer")
    settings = dict(
        equilibrium_potential_V=equilibrium,
        sum_tolerance_eV=config.free_energy_sum_tolerance_eV,
    )
    oer = _build_oer_path(
        _apply_free_energy_corrections(energies, offsets),
        correction=correction,
        **settings,
    )
    orr = _reverse_oer_path_to_orr(oer, **settings)

    style = SheetConfig.from_yaml()
    plot = FreeEnergyDiagramConfig.from_yaml()
    rows = []
    with style_context(style):
        sheet = new_sheet(style, plot.width, ncols=2)
        for ax, path, title in zip(
            sheet.axes, (oer, orr), ("OER", "4e-ORR"), strict=True
        ):
            for potential, color in (
                (0.0, plot.zero_potential_color),
                (equilibrium, plot.equilibrium_potential_color),
            ):
                levels = path.free_energies_at_potential(potential)
                _draw_path(
                    ax,
                    levels,
                    config=plot,
                    color=color,
                    label=f"U = {potential:g} V vs RHE",
                    pds_step_index=(
                        path.potential_determining_step_index
                        if potential == equilibrium
                        else None
                    ),
                )
                for index, energy in enumerate(levels):
                    rows.append(
                        {
                            "reaction": path.reaction,
                            "potential_V": potential,
                            "state_index": index,
                            "state_label": path.state_labels[index],
                            "free_energy_eV": energy,
                            "overpotential_V": path.overpotential_V,
                            "potential_determining_step": path.potential_determining_step,
                            "limiting_potential_V": path.limiting_potential_V,
                        }
                    )
            ax.set_xticks(
                range(len(path.state_labels)),
                [_script_label(s) for s in path.state_labels],
            )
            ax.set_title(rf"{title}   ($\eta$ = {path.overpotential_V:.2f} V)")
            ax.set_ylabel(r"$\Delta G$ (eV)")
            ax.set_xlabel("Reaction coordinate")
            ax.margins(y=plot.vertical_margin)
        handles, labels = sheet.axes[0].get_legend_handles_labels()
        sheet.figure.legend(
            handles,
            labels,
            loc="outside upper center",
            ncols=len(handles),
            frameon=style.legend_frameon,
            handlelength=style.legend_handle_length,
        )
        panel_labels(sheet)

    description = f"""# OER and four-electron ORR

Panels a and b show oxygen evolution and reduction at 0 and {equilibrium:g} V
vs RHE. Each horizontal line gives a state energy relative to the first state
in that direction. The dotted lines connect successive states. The arrow
marks the largest uphill step at equilibrium. The curves show thermodynamic
state energies and contain no transition-state barrier estimates.

Each CSV row identifies a reaction, potential (V vs RHE), state index and
label, and relative free energy (eV). The remaining columns give the
overpotential (V), potential-determining step and limiting potential (V vs RHE).
"""
    return (
        oer,
        orr,
        replace(
            sheet,
            table=pa.Table.from_pylist(rows),
            description=description,
            metadata={
                "adsorption_energies_eV": energies,
                "free_energy_corrections_eV": {
                    key: value
                    for key, value in offsets.as_dict().items()
                    if key in energies
                },
                "equilibrium_potential_V": equilibrium,
                "correction_source": config.correction_source,
            },
        ),
    )
