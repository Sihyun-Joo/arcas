"""Neutral reaction pathway CSV and plot output separated from the executor/model.

:mod:`arcas.plots.reaction_path` creates the figures. This module chooses the output paths and
formats and retains the established mapping from format to output path.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

from arcas.plots.plot_config import ReactionPathPlotConfig, SheetConfig
from arcas.plots.reaction_path import (
    check_diagram_inputs,
    plot_convergence_history,
    plot_path_profile,
    plot_reaction_diagram,
)
from arcas.plots.sheet import PlotSheet, save_sheet, style_context
from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary


def check_plot(config: ReactionPathConfig) -> None:
    """Warn if automatic plotting is requested but plot settings, fonts, or matplotlib are missing
    before expensive computations.
    """
    if config.plot_enabled:
        sheet_config = SheetConfig.from_yaml()
        ReactionPathPlotConfig.from_yaml()
        with style_context(sheet_config):
            pass


def _summary(value):
    """Output only the values already computed in properties without copying the barrier formula."""
    return value.to_dict() if isinstance(value, ReactionPathSummary) else dict(value)


def _save(
    sheet: PlotSheet, output_prefix, config: ReactionPathConfig, context: dict
) -> dict[str, Path]:
    """Return a list of plot format paths and save plots using the ``ReactionPathConfig.plot_formats``
    format.

    If the same run is regenerated (`regenerate_neb_outputs`), the previous run is moved to
    `archives/`.
    """
    prefix = Path(output_prefix).expanduser()
    sheet = replace(sheet, config=replace(sheet.config, formats=config.plot_formats))
    paths = save_sheet(
        sheet,
        prefix.parent,
        prefix.name,
        provenance={"reaction_path_config": config.to_dict(), **context},
        archive_existing=True,
    )
    return {fmt: paths[fmt] for fmt in config.plot_formats}


def plot_path(
    summary,
    *,
    output_prefix,
    config: ReactionPathConfig,
    status="unknown",
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """Return a summary of properties with a specified output prefix and common settings and numerical
    states.

    Return value: a path string for a formatted plot. Connects actual image points without
    mixing in TS potential energy curves. Returns an empty dict if the plot is disabled.
    """
    if not config.plot_enabled:
        return {}
    sheet = plot_path_profile(
        _summary(summary), status=status, config=plot_config, sheet_config=sheet_config
    )
    return _save(sheet, output_prefix, config, {"status": status})


def plot_convergence(
    history,
    *,
    output_prefix,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """Return a convergence plot path formatted by stage_id/step/residual record.

    Creates no plots if no record exists. The IDPP objective function is not a physical NEB
    residual and thus is not mixed into the history.
    """
    if not config.plot_enabled:
        return {}
    history = list(history)
    if not history:
        return {}
    sheet = plot_convergence_history(
        history,
        status=status,
        thresholds=thresholds,
        config=plot_config,
        sheet_config=sheet_config,
    )
    return _save(sheet, output_prefix, config, {"status": status})


def export_report(
    summary,
    history,
    *,
    output_directory,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
) -> dict[str, Path]:
    """Return the CSV and formatted plot paths from stored summary/convergence scalar records.

    Function: Outputs neutral observational values without knowing the backend repository. Note:
    Do not elevate numerical failures to successes or replace ordinary path height with CI
    barrier.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    if summary is not None:
        values = _summary(summary)
        output = directory / "path_profile.csv"
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "image_index",
                    "cumulative_displacement_A",
                    "energy_eV",
                    "relative_energy_eV",
                    "is_path_maximum",
                ]
            )
            for index, (distance, energy, relative) in enumerate(
                zip(
                    values["cumulative_displacement_A"],
                    values["energies_eV"],
                    values["relative_energies_eV"],
                    strict=True,
                )
            ):
                writer.writerow(
                    [
                        index,
                        distance,
                        energy,
                        relative,
                        index == values["maximum_index"],
                    ]
                )
        paths["path_profile"] = output
        paths.update(
            {
                "energy_profile_" + key: value
                for key, value in plot_path(
                    values,
                    output_prefix=directory / "plots" / "energy_profile",
                    config=config,
                    status=status,
                ).items()
            }
        )
    paths.update(
        {
            "convergence_" + key: value
            for key, value in plot_convergence(
                history,
                output_prefix=directory / "plots" / "convergence",
                config=config,
                status=status,
                thresholds=thresholds,
            ).items()
        }
    )
    return paths


def plot_diagram(
    state_energies_eV,
    transition_state_energies_eV,
    *,
    state_labels,
    output_prefix,
    config: ReactionPathConfig,
    title=None,
    energy_label=r"$E$ (eV)",
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """Save a schematic that connects transition states in a parabolic shape while preserving the same
    reference state/TS height.

    Parameters
    ----------
    state_energies_eV, transition_state_energies_eV, state_labels, energy_label
        Same as :func:`arcas.plots.reaction_path.plot_reaction_diagram`
    output_prefix
        Output path excluding the extension.
    title
        Retained for compatibility. Stored in the provenance record only.

    Returns
    -------
    Path format for plot output. Raises a ``ValueError`` if the input is invalid, regardless of
    plot settings.
    """
    if not isinstance(config, ReactionPathConfig):
        raise TypeError("config must be ReactionPathConfig")
    if not config.plot_enabled:
        # Errors in input are equally reported even in the bond-breaking setup.
        check_diagram_inputs(
            state_energies_eV, transition_state_energies_eV, state_labels
        )
        return {}
    sheet = plot_reaction_diagram(
        state_energies_eV,
        transition_state_energies_eV,
        state_labels=state_labels,
        energy_label=energy_label,
        config=plot_config,
        sheet_config=sheet_config,
    )
    return _save(sheet, output_prefix, config, {"title": title})
