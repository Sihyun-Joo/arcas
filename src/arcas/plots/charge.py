"""Bader charge density coloring, plane integral Δρ(z) plot, Δρ isosurface (CDD) plot.

The charge q = ZVAL − N, Δρ, and plane integral are computed by :mod:`arcas.properties.charge`.
Atomic structure is rendered by :mod:`arcas.plots.render` following the same snapshot and scale
rules.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, to_hex

from arcas.plots.plot_config import (
    BaderPlotConfig,
    ChargeProfilePlotConfig,
    IsosurfaceConfig,
    RenderConfig,
    SheetConfig,
)
from arcas.plots.render import (
    ATOM_ZORDER_BASE,
    atom_table,
    boundary_images,
    draw_structure,
    prepare_view,
)
from arcas.plots.sheet import (
    PlotSheet,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.charge import ChargeProfile


def plot_bader_charges(
    structure,
    net_charges_e,
    *,
    role: str = "slab",
    mode: str | None = None,
    config: BaderPlotConfig | None = None,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
    workdir=None,
    python: str | None = None,
) -> PlotSheet:
    """Return a structure sheet where atomic Bader charges (or charge differences Δq) are colored by
    atom.

    Parameters
    ----------
    structure
        Atomic order structure such as from a Bader calculation.
    net_charges_e
        (atom,) q = ZVAL − N or Δq (e) relative to the reference structure: exceeds the result
        of :func:`arcas.properties.charge.bader_net_charges`.
    mode
        'light' or 'webgl'. Color is the same in both modes.

    Raises
    ------
    The number of charges must match the number of atoms; otherwise, a ValueError is raised.
    """
    config = config or BaderPlotConfig.from_yaml()
    render_config = render_config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    charges = np.asarray(net_charges_e, dtype=float)
    limit = config.charge_limit_e or float(np.max(np.abs(charges))) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    cmap = colormaps[config.colormap]
    colors = [to_hex(cmap(norm(value))) for value in charges]
    view = prepare_view(structure, role=role, colors=colors, config=render_config)
    if len(charges) != len(view.symbols):
        raise ValueError("one Bader charge per atom is required")
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            1,
            2,
            height_mm=config.height_mm,
            width_ratios=(1.0, config.colorbar_width_ratio),
        )
        metadata = draw_structure(
            sheet.axes[0],
            view,
            mode=mode,
            config=render_config,
            workdir=workdir,
            python=python,
        )
        colorbar = sheet.figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=sheet.axes[1]
        )
        colorbar.set_label(r"$q$ (e)")
    description = format_description(
        "Bader net charge distribution",
        "Atom colors represent Bader net charge q = ZVAL − N. Positive values (red) indicate electron loss and negative values (blue) "
        f"indicate electron gain. The scale spans ±{limit:.4g} e.",
        [
            (
                "Sphere color",
                "Charge q per atom (e), as shown on the color bar at right",
            ),
            (
                "Sphere size",
                f"Radius of {render_config.display_radius_A:g} Å for display only",
            ),
            ("View", f"{role}, {metadata['mode']} mode"),
            *(
                [
                    (
                        "Periodic images",
                        "Atoms on a cell face appear in the same color on the opposite face. Number of copies: "
                        f"{metadata['boundary_image_count']}",
                    )
                ]
                if metadata["boundary_image_count"]
                else []
            ),
        ],
        [
            ("atom_index, element", "Atom index and element"),
            ("net_charge_e", "q = ZVAL − N (e)"),
            ("x_A, y_A, z_A", "Display coordinates (Å)"),
            ("color", "Display color (hex)"),
            (
                "image_a, image_b, image_c",
                "Lattice translation in cells. All zeros indicate the original atom. Its periodic images retain the same charge.",
            ),
        ],
        [
            "Bader partitioning depends on the density grid and core corrections (including whether the AECCAR files were summed). Check the provenance record."
        ],
    )
    return replace(
        sheet,
        table=atom_table(view, render_config, {"net_charge_e": charges.tolist()}),
        description=description,
        metadata={**metadata, "charge_limit_e": limit, "colormap": config.colormap},
    )


def plot_charge_profile(
    profile: ChargeProfile,
    *,
    atom_heights_A=None,
    config: ChargeProfilePlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Plot the planar integral Δρ λ(z) and the cumulative Δq(z) in two panels.

    Parameters
    ----------
    profile
        Plane-integrated charge profile from
        :func:`arcas.properties.charge.plane_integrated_profile`
    atom_heights_A
        Atomic height (Å, normal direction according to a×b). The slab position is indicated by
        a thin vertical line on the facet.
    """
    config = config or ChargeProfilePlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 2, 1, height_mm=config.height_mm)
        top, bottom = sheet.axes
        bottom.sharex(top)
        for ax, values in (
            (top, profile.line_density_e_per_A),
            (bottom, profile.cumulative_e),
        ):
            if config.show_atom_layers and atom_heights_A is not None:
                for height in np.unique(np.round(np.asarray(atom_heights_A), 3)):
                    ax.axvline(height, color=config.layer_line_color,
                               linewidth=config.layer_line_width, zorder=0)  # fmt: skip
            ax.axhline(0.0, color=sheet_config.ink_color, linestyle=config.zero_line_style,
                       linewidth=config.zero_line_width)  # fmt: skip
            ax.plot(profile.heights_A, values, color=config.line_color)
        top.set_ylabel(r"$\lambda$ (e $\mathrm{Å^{-1}}$)")
        top.tick_params(labelbottom=False)
        bottom.set_ylabel(r"$\Delta q$ (e)")
        bottom.set_xlabel(r"$z$ (Å)")
        top.set_xlim(profile.heights_A[0], profile.heights_A[-1])
        panel_labels(sheet)
    table = pa.table(
        {
            "z_A": profile.heights_A.tolist(),
            "line_density_e_per_A": profile.line_density_e_per_A.tolist(),
            "cumulative_charge_e": profile.cumulative_e.tolist(),
        }
    )
    description = format_description(
        "Charge transfer along the surface normal",
        "Panel a integrates Δρ over the plane spanned by a and b to give the linear density. Panel b accumulates charge from z = 0.",
        [
            (
                "x-axis",
                "Height z (Å) along the a×b normal, measured from the plane through the cell origin",
            ),
            (
                "Panel a, y-axis",
                "λ(z) = ∬Δρ dx dy (e Å⁻¹). Positive values indicate electron accumulation.",
            ),
            ("Panel b, y-axis", "Δq(z) = ∫₀^z λ dz′ (e)"),
            ("Light vertical lines", "Atomic heights"),
            ("Dotted line", "0"),
        ],
        [
            ("z_A", "Height (Å)"),
            ("line_density_e_per_A", "λ(z) (e Å⁻¹)"),
            ("cumulative_charge_e", "Δq(z) (e)"),
        ],
        [
            "Δρ = ρ_total − Σρ_component. Calculate all component densities using the same cell, grid and atomic positions."
        ],
    )
    return replace(sheet, table=table, description=description)


def plot_charge_isosurface(
    structure,
    delta_density,
    *,
    role: str = "slab",
    config: IsosurfaceConfig | None = None,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Overlay the ±equivalent Δρ facets sequentially onto the light mode atomic structure.

    Parameters
    ----------
    structure
        Structure (same cell) with computed Δρ.
    delta_density
        (nx, ny, nz) Δρ (e/Å³). Result from :func:`arcas.properties.charge.density_difference`.

    Behavior
    --------
    Creates +iso (increase) and −iso (decrease) surfaces using scikit-image marching cubes,
    periodically connecting grid edges by one cell to prevent surface breaks at cell boundaries.
    Projects each triangle onto the atomic perspective as a orthographic view, and assigns a
    zorder based on the atomic depth ranking between the triangle center depth and atomic depth.

    Notes
    -----
    WebGL mode is not supported yet. Crystal Toolkit isosurface support has not been verified.

    Raises
    ------
    If scikit-image is not available, an ImportError occurs. If no equivalence classes are found
    in the lattice, a ValueError occurs.
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:  # pragma: no cover - varies by installation environment
        raise ImportError("charge isosurfaces require scikit-image") from exc
    config = config or IsosurfaceConfig.from_yaml()
    render_config = render_config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    rho = np.asarray(delta_density, dtype=float)
    view = prepare_view(structure, role=role, config=render_config)
    padded = np.pad(rho, [(0, 1)] * 3, mode="wrap")
    surfaces = []
    for sign, color in ((1.0, config.positive_color), (-1.0, config.negative_color)):
        level = sign * config.iso_value_e_per_A3
        if not padded.min() < level < padded.max():
            continue
        vertices, faces, _, _ = marching_cubes(
            padded, level=level, step_size=config.step_size
        )
        cartesian = (vertices / np.asarray(rho.shape)) @ view.cell_A
        surfaces.append((sign, color, cartesian[faces]))
    if not surfaces:
        raise ValueError("no isosurface at the requested iso value")
    # Depth of all spheres drawn in light mode (original atoms + boundary images). Must match
    # the zorder list of render to properly place triangles in the correct gaps between atoms.
    spheres = np.concatenate(
        [view.positions_A, boundary_images(view, render_config)[1]]
    )
    atom_depth = np.sort((spheres @ view.basis.T)[:, 2])
    rows = []
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        metadata = draw_structure(ax, view, mode="light", config=render_config)
        for sign, color, triangles in surfaces:
            projected = triangles @ view.basis.T  # (tri, 3, 3): right, up, eye
            depth = projected[:, :, 2].mean(axis=1)
            # Fewer atoms beyond a triangular arrangement k → place them on top of those atoms
            # and below the closer ones.
            slot = np.searchsorted(atom_depth, depth)
            for k in np.unique(slot):
                chosen = np.flatnonzero(slot == k)
                chosen = chosen[np.argsort(depth[chosen])]
                ax.add_collection(
                    PolyCollection(
                        projected[chosen, :, :2],
                        facecolors=color,
                        edgecolors="none",
                        alpha=config.alpha,
                        zorder=ATOM_ZORDER_BASE + 2 * k - 0.5,
                    )
                )
            rows += [
                {
                    "sign": int(sign),
                    **{
                        f"{axis}{corner + 1}_A": float(triangle[corner, index])
                        for corner in range(3)
                        for index, axis in enumerate("xyz")
                    },
                }
                for triangle in triangles
            ]
    description = format_description(
        "Charge density difference isosurfaces",
        f"Isosurfaces at Δρ = ±{config.iso_value_e_per_A3:g} e Å⁻³ overlaid on the atomic structure.",
        [
            ("Yellow", "Δρ > 0, electron accumulation"),
            ("Teal", "Δρ < 0, electron depletion"),
            (
                "Spheres",
                f"Atoms drawn with a radius of {render_config.display_radius_A:g} Å",
            ),
            ("View", f"{role}, orthographic projection in light mode"),
        ],
        [
            ("sign", "+1 for accumulation or −1 for depletion"),
            ("x1_A … z3_A", "Display coordinates of the three triangle vertices (Å)"),
        ],
        [
            "The full Δρ grid is too large for the CSV. See the provenance record for its path and checksum.",
            "The isovalue strongly affects the shape. Use the same value across figures for comparison.",
        ],
    )
    return replace(
        sheet,
        table=pa.Table.from_pylist(rows),
        description=description,
        metadata={**metadata, "iso_value_e_per_A3": config.iso_value_e_per_A3},
    )
