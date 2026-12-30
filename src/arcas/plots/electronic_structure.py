"""DOS, projected DOS, and band structure (with side DOS) plots.

The input is the result from :mod:`arcas.properties.electronic_structure` already sorted and
summed with respect to E − E_F. This module does not reperform Fermi level alignment, orbital
summation, or gap calculation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import (
    TOTAL_DOS_CURVE,
    BandStructurePlotConfig,
    DosPanelSpec,
    DosPlotConfig,
    DosStackPlotConfig,
    SheetConfig,
)
from arcas.plots.sheet import (
    PlotSheet,
    add_legend,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.electronic_structure import BandStructureSummary, DosSummary

_ENERGY_LABEL = r"$E - E_\mathrm{F}$ (eV)"
_DOS_LABEL = r"DOS (states $\mathrm{eV^{-1}}$)"

#: Symbol representation for high-symmetry points. Matches the common Γ notation used in VASP
#: KPOINTS into a single standard.
_GAMMA_NAMES = {"G", "GAMMA", "Gamma", r"\Gamma", "Γ"}


def _kpoint_label(label: str) -> str:
    return "|".join("Γ" if part in _GAMMA_NAMES else part for part in label.split("|"))


def _spin_sign(spin: int, negative: bool) -> float:
    """Determine whether to plot spin-down in the negative direction (the diagram notation only; DOS
    values are positive).
    """
    return -1.0 if (spin == 1 and negative) else 1.0


def _draw_dos(ax, dos: DosSummary, config: DosPlotConfig, sheet_config, *, vertical):
    """Plot the DOS. If ``vertical`` is True, energy is along the vertical axis (band side panel)."""
    energies = dos.energies_eV
    window = (energies >= config.energy_window_eV[0]) & (
        energies <= config.energy_window_eV[1]
    )

    def line(values, **kwargs):
        if vertical:
            return ax.plot(values, energies, **kwargs)
        return ax.plot(energies, values, **kwargs)

    colors = list(sheet_config.categorical_colors)
    for spin in range(dos.total.shape[0]):
        sign = _spin_sign(spin, config.spin_down_negative)
        values = sign * dos.total[spin]
        if vertical:
            ax.fill_betweenx(
                energies, 0.0, values, color=config.total_color,
                alpha=config.total_fill_alpha, linewidth=0.0,
            )  # fmt: skip
        else:
            ax.fill_between(
                energies, 0.0, values, color=config.total_color,
                alpha=config.total_fill_alpha, linewidth=0.0,
            )  # fmt: skip
        line(values, color=config.total_color, label="Total" if spin == 0 else None)
        for index, (name, density) in enumerate(dos.projections.items()):
            line(
                sign * density[spin],
                color=colors[index % len(colors)],
                label=name if spin == 0 else None,
            )
    peak = max(
        [np.abs(dos.total[:, window]).max()]
        + [np.abs(value[:, window]).max() for value in dos.projections.values()]
    )
    low = -peak if (dos.spin_polarized and config.spin_down_negative) else 0.0
    limits = (low * 1.05, peak * 1.05)
    if vertical:
        ax.set_xlim(*limits)
        ax.axhline(0.0, color=config.total_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip
    else:
        ax.set_xlim(*config.energy_window_eV)
        ax.set_ylim(*limits)
        ax.axvline(0.0, color=config.total_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip


def _dos_table(dos: DosSummary) -> pa.Table:
    spins = ["up", "down"][: dos.total.shape[0]]
    columns: dict[str, list[float]] = {
        "energy_minus_fermi_eV": dos.energies_eV.tolist()
    }
    for spin, name in enumerate(spins):
        columns[f"total_{name}"] = dos.total[spin].tolist()
        for label, density in dos.projections.items():
            columns[f"{label}_{name}"] = density[spin].tolist()
    return pa.table(columns)


def _centers_text(dos: DosSummary, names) -> str:
    """Describe the band center; for DOS groups defined with zero, state that the DOS is undefined."""
    parts = []
    for name in names:
        value = dos.band_centers_eV.get(name)
        parts.append(f"{name} = {'undefined' if value is None else f'{value:.4f} eV'}")
    return ", ".join(parts) or "None"


def _dos_elements(dos: DosSummary) -> list[tuple[str, str]]:
    elements = [
        ("x-axis", "E − E_F (eV)"),
        ("y-axis", "DOS (states eV⁻¹). Spin-down values are negative for ISPIN=2."),
        ("Light fill and black line", "Total DOS"),
        (
            "Colored lines",
            "Projected DOS summed over the atoms and orbitals listed in the legend",
        ),
        ("Dashed line", "E_F"),
    ]
    return elements


def plot_dos(
    dos: DosSummary,
    *,
    config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Generate a sheet plotting the total DOS and projected DOS against E − E_F.

    Returns
    -------
    :class:`PlotSheet` contains the DOS of the entire energy grid without rounding.
    """
    config = config or DosPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        _draw_dos(ax, dos, config, sheet_config, vertical=False)
        ax.set_xlabel(_ENERGY_LABEL)
        ax.set_ylabel(_DOS_LABEL)
        add_legend(ax, sheet_config, loc="best")
    description = format_description(
        "Total and projected DOS",
        f"DOS relative to the Fermi level (E_F = {dos.fermi_eV!r} eV). "
        f"band center: {_centers_text(dos, dos.projections)}.",
        _dos_elements(dos),
        [
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
            (
                "total_up, total_down",
                "Total DOS (states eV⁻¹), with spin down only for ISPIN=2",
            ),
            ("<name>_up, <name>_down", "Projected DOS (states eV⁻¹)"),
        ],
        [
            "The band center is the first moment of the projected DOS over the interval set in electronic_structure."
        ],
    )
    return replace(
        sheet,
        table=_dos_table(dos),
        description=description,
        metadata={"fermi_eV": dos.fermi_eV, "band_centers_eV": dos.band_centers_eV},
    )


def plot_dos_stack(
    dos: DosSummary,
    panels,
    *,
    config: DosStackPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Plot stacked pDOS, with total at the top and elemental or atomic groups below.

    Parameters
    ----------
    dos
        The curve name is the ``groups`` name from
        :func:`arcas.properties.electronic_structure.summarize_dos`.
    panels
        List of :class:`DosPanelSpec` from above (or a dict with the same key). The curve name
        "total" refers to the total DOS. The same curve can be included in multiple panels.

    Behavior
    --------
    All panels share the same E − E_F axis, with a dashed line drawn at E_F. If ISPIN=2, the
    spin-down part is plotted in the negative direction. If `independent_y` is set, the y-range
    is set to the maximum value of each panel's displayed range to ensure small projected DOS is
    visible, and thus panel-to-panel vertical sizes are not compared (this is noted in the
    legend file).

    Returns
    -------
    :class:`PlotSheet`. The table contains all plotted curves without rounding.

    Raises
    ------
    If no panel is provided or if a curve name is specified that does not exist in ``dos``, a
    ``ValueError`` is raised.
    """
    config = config or DosStackPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    specs = [
        panel if isinstance(panel, DosPanelSpec) else DosPanelSpec(**panel)
        for panel in panels
    ]
    if not specs:
        raise ValueError("at least one DOS panel is required")
    known = {TOTAL_DOS_CURVE, *dos.projections}
    unknown = sorted({c for spec in specs for c in spec.curves} - known)
    if unknown:
        raise ValueError(
            f"DOS panels use unknown curves {unknown}; known: {sorted(known)}"
        )

    def curve(name: str) -> np.ndarray:
        return dos.total if name == TOTAL_DOS_CURVE else dos.projections[name]

    energies = dos.energies_eV
    window = (energies >= config.energy_window_eV[0]) & (
        energies <= config.energy_window_eV[1]
    )
    negative = dos.spin_polarized and config.spin_down_negative
    peaks = [
        max(float(np.abs(curve(name)[:, window]).max()) for name in spec.curves)
        for spec in specs
    ]
    shared_peak = max(peaks)
    ratios = [
        config.total_height_ratio if spec.curves == (TOTAL_DOS_CURVE,) else 1.0
        for spec in specs
    ]
    palette = list(sheet_config.categorical_colors)
    upper = config.title_location == "upper_left"
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            len(specs),
            1,
            height_mm=config.panel_height_mm * sum(ratios),
            height_ratios=ratios,
        )
        # Set the gap between panels to the specified value (0 means attached as in the
        # referenced paper figure).
        sheet.figure.get_layout_engine().set(h_pad=0.0, hspace=config.panel_spacing)
        first = sheet.axes[0]
        for ax, spec, peak in zip(sheet.axes, specs, peaks, strict=True):
            if ax is not first:
                ax.sharex(first)
            for index, name in enumerate(spec.curves):
                color = spec.colors[index] if spec.colors else None
                if color is None:
                    color = (
                        config.total_color
                        if name == TOTAL_DOS_CURVE
                        else palette[index % len(palette)]
                    )
                values = curve(name)
                for spin in range(values.shape[0]):
                    sign = _spin_sign(spin, config.spin_down_negative)
                    if name == TOTAL_DOS_CURVE and config.total_fill_alpha > 0:
                        ax.fill_between(
                            energies,
                            0.0,
                            sign * values[spin],
                            color=color,
                            alpha=config.total_fill_alpha,
                            linewidth=0.0,
                        )
                    ax.plot(
                        energies,
                        sign * values[spin],
                        color=color,
                        label=name if spin == 0 else None,
                    )
            ax.axvline(
                0.0,
                color=sheet_config.ink_color,
                linestyle=config.fermi_line_style,
                linewidth=config.fermi_line_width,
            )
            scale = (peak if config.independent_y else shared_peak) or 1.0
            scale *= 1.0 + config.y_margin_fraction
            ax.set_ylim(-scale if negative else 0.0, scale)
            margin = config.title_margin_fraction
            ax.text(
                margin if upper else 1.0 - margin,
                1.0 - margin,
                spec.title,
                transform=ax.transAxes,
                ha="left" if upper else "right",
                va="top",
            )
            if config.show_curve_legend and len(spec.curves) > 1:
                # When written in a single line, it occupies less vertical space and reduces the
                # prominence of the peak.
                add_legend(
                    ax,
                    sheet_config,
                    loc=config.legend_location,
                    ncols=len(spec.curves) if config.legend_one_row else 1,
                )
            if not config.show_y_ticks:
                ax.tick_params(axis="y", left=False, labelleft=False)
            if ax is not sheet.axes[-1]:
                # The inner panel's x-tick protrudes outward, creating a gap between panels, so
                # it is hidden.
                ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        first.set_xlim(*config.energy_window_eV)
        sheet.axes[-1].set_xlabel(_ENERGY_LABEL)
        sheet.figure.supylabel(config.y_label, fontsize=sheet_config.label_size_pt)
    used = list(dict.fromkeys(c for spec in specs for c in spec.curves))
    spins = ["up", "down"][: dos.total.shape[0]]
    columns: dict[str, list[float]] = {"energy_minus_fermi_eV": energies.tolist()}
    for name in used:
        for spin, suffix in enumerate(spins):
            columns[f"{name}_{suffix}"] = curve(name)[spin].tolist()
    description = format_description(
        "Stacked total and projected DOS",
        f"Energies relative to the Fermi level (E_F = {dos.fermi_eV!r} eV). From top to bottom, "
        + ", ".join(f"{spec.title}({', '.join(spec.curves)})" for spec in specs)
        + f". band center: {_centers_text(dos, [c for c in used if c != TOTAL_DOS_CURVE])}.",
        [
            ("x-axis", "E − E_F (eV), shared across panels"),
            ("y-axis", f"{config.y_label}. Spin-down values are negative for ISPIN=2."),
            (
                "Panel",
                "Panels appear in the supplied order, from top to bottom. Each label appears in the upper left.",
            ),
            (
                "Line color",
                "Curve within each panel (see legend). Total denotes the total DOS.",
            ),
            ("Dashed line", "E_F"),
        ],
        [
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
            (
                "<curve>_up, <curve>_down",
                "DOS for this curve (states eV⁻¹), with spin down only for ISPIN=2",
            ),
        ],
        [
            "Each panel has its own vertical scale (independent_y). Heights cannot be compared across panels."
            if config.independent_y
            else "All panels use the same vertical scale.",
            "The groups entry in the provenance record lists the atoms, orbitals and per-atom normalization for each curve.",
        ],
    )
    return replace(
        sheet,
        table=pa.table(columns),
        description=description,
        metadata={
            "fermi_eV": dos.fermi_eV,
            "panels": [spec.to_dict() for spec in specs],
            "band_centers_eV": {c: dos.band_centers_eV.get(c) for c in used},
        },
    )


def plot_band_structure(
    bands: BandStructureSummary,
    dos: DosSummary | None = None,
    *,
    config: BandStructurePlotConfig | None = None,
    dos_config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Plot the band structure and, given the DOS, append the same energy axis DOS to the right.

    Parameters
    ----------
    bands
        Summarizes the band structure result (SCF E_F sorted) from
        :func:`arcas.properties.electronic_structure.summarize_band_structure`.
    dos
        :class:`DosSummary` aligned on the same E_F. If using different references, the 0 eV of
        the two panels will be misaligned.

    Raises
    ------
    If the Fermi level of the dos differs from that of the band, a ValueError is raised.
    """
    config = config or BandStructurePlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    if dos is not None and dos.fermi_eV != bands.fermi_eV:
        raise ValueError("band and DOS panels must share the same Fermi level")
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            1,
            1 if dos is None else 2,
            height_mm=config.height_mm,
            width_ratios=None if dos is None else (1.0, config.side_dos_width_ratio),
        )
        ax = sheet.axes[0]
        colors = (config.band_color, config.spin_down_color)
        for spin in range(bands.energies_eV.shape[0]):
            for band in range(bands.energies_eV.shape[2]):
                ax.plot(
                    bands.distances,
                    bands.energies_eV[spin, :, band],
                    color=colors[spin],
                    label=(("Spin up", "Spin down")[spin] if band == 0 else None)
                    if bands.energies_eV.shape[0] == 2
                    else None,
                )
        for position, _ in bands.ticks:
            ax.axvline(position, color=sheet_config.ink_color,
                       linewidth=config.kpath_line_width)  # fmt: skip
        ax.axhline(0.0, color=sheet_config.ink_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip
        ax.set_xticks(
            [position for position, _ in bands.ticks],
            [_kpoint_label(label) for _, label in bands.ticks],
        )
        ax.set_xlim(bands.distances[0], bands.distances[-1])
        ax.set_ylim(*config.energy_window_eV)
        ax.set_ylabel(_ENERGY_LABEL)
        if bands.energies_eV.shape[0] == 2:
            add_legend(ax, sheet_config, loc="lower left")
        if dos is not None:
            side = sheet.axes[1]
            side.sharey(ax)
            _draw_dos(side, dos, dos_config or DosPlotConfig.from_yaml(),
                      sheet_config, vertical=True)  # fmt: skip
            side.tick_params(labelleft=False)
            side.set_xlabel("DOS")
            panel_labels(sheet)
    rows = [
        {
            "spin": spin,
            "band": band,
            "k_index": k,
            "distance_inv_A": float(bands.distances[k]),
            "energy_minus_fermi_eV": float(bands.energies_eV[spin, k, band]),
        }
        for spin in range(bands.energies_eV.shape[0])
        for band in range(bands.energies_eV.shape[2])
        for k in range(bands.energies_eV.shape[1])
    ]
    gap = (
        "Metal (a band crosses E_F)"
        if bands.is_metal
        else f"gap {bands.band_gap_eV:.4f} eV ({'direct' if bands.is_direct else 'indirect'})"
    )
    description = format_description(
        "Band structure",
        f"Bands relative to the SCF Fermi level (E_F = {bands.fermi_eV!r} eV). {gap}. "
        + (
            "The right panel shows the DOS relative to the same E_F."
            if dos is not None
            else ""
        ),
        [
            (
                "x-axis",
                "Cumulative distance along the k path (Å⁻¹, including 2π). Ticks mark high-symmetry points.",
            ),
            ("y-axis", "E − E_F (eV)"),
            ("Line", "Bands, with separate colors for each spin when ISPIN=2"),
            ("Vertical lines", "High-symmetry points"),
            ("Dashed line", "E_F"),
        ],
        [
            ("spin", "0 = up, 1 = down"),
            ("band", "Band index (zero-based)"),
            ("k_index, distance_inv_A", "k-point index and path distance (Å⁻¹)"),
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
        ],
        [
            "The SCF calculation supplies E_F for alignment. The Fermi level from the non-SCF band calculation is ignored."
        ],
    )
    return replace(
        sheet,
        table=pa.Table.from_pylist(rows),
        description=description,
        metadata={
            "fermi_eV": bands.fermi_eV,
            "band_gap_eV": bands.band_gap_eV,
            "is_direct": bands.is_direct,
            "ticks": [list(tick) for tick in bands.ticks],
        },
    )
