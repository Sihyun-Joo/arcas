"""Atomic structure rendering: Switches mode to "light" | "webgl" within one API.

Shared behavior
---------------
- Coordinate frame: rigidly rotate the atoms and lattice such that a → +x, a×b → +z (surface
  normal pointing up); fractional coordinates remain unchanged. The surface only clips the
  fractional coordinates of a·b to [0, 1), while c is not clipped.
- Viewpoint: Orthographic. Roles' elevation, frame, and yaw defined in
  ``configs/plots/render.yaml``; the ``b_edge`` frame computes azimuth such that the b vector is
  nearly horizontal in the screen plane.
- Color: ``render.yaml``'s ``color_scheme`` (pymatgen's ``ElementColorSchemes.yaml``'s VESTA or
  Jmol). Atom-specific colors (``colors``) take precedence (e.g., atom coloring by Bader charge
  in :mod:`arcas.plots.charge`).
- Size: all atoms have the same van der Waals radius of 0.8 Å (not physical radius), bond length
  of 0.1 Å.
- Bond display: if ``show_bonds`` is false, no bonds are drawn for either mode.
- Boundary atoms: if ``show_boundary_atoms`` is True, atoms on the cell faces are duplicated to
  the opposite faces and drawn (:func:`boundary_images`). The surface role corresponds to a·b,
  while the bulk role corresponds to a·b·c. In webgl mode, this list is directly applied; if
  disabled, no duplication occurs in either mode.

Differences between modes
-------------------------
- ``light``: A vector plot deeply ordered by matplotlib, showing bonds, atoms, and cell
  structure using only basic dependencies. Bonds are drawn only between original atom pairs
  within the same cell, where the bond distance is less than or equal to the sum of shared-bond
  radii multiplied by ``bond_cutoff_scale``.
- ``webgl``: RASTER image of the Crystal Toolkit WebGL view captured by running the SCALAR kit
  (``webgl_kit/``) as a separate Python process, combined with CrystalNN. If
  ``show_outside_atoms`` is True (default), neighboring atoms outside the cell are also
  displayed; if False, only bonds between displayed atoms are shown (similar to the behavior of
  light). Intended for publication figures and takes several seconds to generate.

This module does not modify the structure. Slab generation, relaxation, and symmetry operations
are handled by the ``structures`` and the calculation layer.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import yaml
from ase import Atoms
from ase.neighborlist import natural_cutoffs, neighbor_list
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

from arcas.plots.plot_config import RENDER_MODES, RenderConfig, SheetConfig, ViewSpec
from arcas.plots.sheet import PlotSheet, format_description, new_sheet, style_context
from arcas.structures.base import AtomicStructure

#: Entry point for WebGL mode. `webgl_kit/` is a package resource that should not be imported.
_WEBGL_DRIVER = Path(__file__).resolve().parent / "webgl_kit" / "arcas_webgl.py"

#: Environment variable used when providing a webgl Python path instead of YAML.
WEBGL_PYTHON_ENV = "ARCAS_WEBGL_PYTHON"

#: Starting zorder value for atoms in light mode: atoms at depth rank r have zorder BASE + 2r,
#: with bond halves one step below; this rule applies when other plots (e.g., charge density
#: isosurfaces) intersect atom depths.
ATOM_ZORDER_BASE = 10

#: 12 edges of the lattice parallelepiped (fractional coordinate vertex pairs).
_CELL_CORNERS = np.array(
    [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
)
_CELL_EDGES = [
    (a, b)
    for a in range(8)
    for b in range(a + 1, 8)
    if np.abs(_CELL_CORNERS[a] - _CELL_CORNERS[b]).sum() == 1
]


@lru_cache(maxsize=None)
def _element_palette(scheme: str) -> dict[str, str]:
    """Return the RGB color palette (0–255) provided by pymatgen as a hex string."""
    import pymatgen.vis

    path = Path(pymatgen.vis.__file__).with_name("ElementColorSchemes.yaml")
    table = yaml.safe_load(path.read_text(encoding="utf-8"))[scheme]
    return {element: to_hex(np.asarray(rgb) / 255.0) for element, rgb in table.items()}


def element_colors(symbols, scheme: str = "VESTA") -> tuple[str, ...]:
    """Return a hex color for each element symbol. If the element is not in the palette, raise an
    error.
    """
    palette = _element_palette(scheme)
    missing = sorted({symbol for symbol in symbols if symbol not in palette})
    if missing:
        raise ValueError(f"{scheme} palette has no color for {missing}")
    return tuple(palette[symbol] for symbol in symbols)


def _as_atoms(structure) -> Atoms:
    """Convert ASE Atoms, ARCAS structure objects, or pymatgen Structures to ASE Atoms copies."""
    if isinstance(structure, Atoms):
        return structure.copy()
    if isinstance(structure, AtomicStructure):
        return structure.to_atoms()
    try:
        from pymatgen.core import Structure
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError:  # pragma: no cover - pymatgen is a core dependency
        Structure = None
    if Structure is not None and isinstance(structure, Structure):
        return AseAtomsAdaptor.get_atoms(structure)
    raise TypeError(
        "structure must be ase.Atoms, an ARCAS structure or a pymatgen Structure"
    )


def view_basis(view: ViewSpec, cell_A: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute the (right, up, eye) vector of the camera and the actual azimuth (in degrees) from a
    sorted lattice.

    Similar to the `resolve_view` method in the SCALAR kit `camera.basis`, `eye` denotes the
    direction outward from the screen (observer).

    Raises
    ------
    In the ``b_edge`` frame, raise ``ValueError`` unless the a and b lattice vectors lie in the
    xy plane.
    """
    azimuth = float(view.azimuth_deg)
    if view.frame == "b_edge":
        if np.max(np.abs(cell_A[:2, 2])) > 1e-7:
            raise ValueError(
                "the b-edge view requires the aligned surface-normal frame"
            )
        b = cell_A[1]
        azimuth = -float(np.rad2deg(np.arctan2(b[1], b[0]))) - float(view.yaw_deg)
    elevation, azimuth_rad = np.deg2rad([view.elevation_deg, azimuth])
    right = np.array([np.cos(azimuth_rad), -np.sin(azimuth_rad), 0.0])
    up = np.array(
        [
            np.sin(azimuth_rad) * np.sin(elevation),
            np.cos(azimuth_rad) * np.sin(elevation),
            np.cos(elevation),
        ]
    )
    return np.stack([right, up, np.cross(right, up)]), azimuth


@dataclass(frozen=True)
class StructureView:
    """Shared display structure and viewpoint for two modes.

    Attributes
    ----------
    source
        Input structure copy (in webgl mode, this is passed to the kit, which then re-applies
        the same alignment).
    symbols, positions_A, cell_A
        A display coordinate system (Å) and lattice enclosed by a·b, rotated such that a → x and
        a×b → z.
    rotation
        The rows (u, v, n) of the rotation matrix multiplied by the original orthogonal
        coordinates.
    basis, azimuth_deg
        Camera (right, up, eye) coordinates and actual azimuth.
    colors
        Per-atom hex color. If ``custom_colors`` is True, the color is provided by the caller.
    """

    source: Atoms
    role: str
    view: ViewSpec
    symbols: tuple[str, ...]
    positions_A: np.ndarray
    cell_A: np.ndarray
    rotation: np.ndarray
    basis: np.ndarray
    azimuth_deg: float
    colors: tuple[str, ...]
    custom_colors: bool


def prepare_view(
    structure,
    *,
    role: str = "slab",
    colors=None,
    config: RenderConfig | None = None,
) -> StructureView:
    """Arrange the structure into a visualization frame and set the viewpoint and color.

    Parameters
    ----------
    structure
        ``ase.Atoms``, ARCAS structure object (via ``to_atoms()``), pymatgen ``Structure``.
    role
        The viewpoint names in ``render.yaml`` (slab, slab_unit, top, bulk, oriented_bulk) do
        not enable structural transformation. For example, ``top`` does not automatically select
        the topmost layer.
    colors
        Per-atom matplotlib color list. Uses element color map if None.

    Raises
    ------
    Raises a ValueError if there are no atoms, the lattice is not 3D, or the number of colors
    differs from the number of atoms.
    """
    config = config or RenderConfig.from_yaml()
    view = config.view(role)
    atoms = _as_atoms(structure)
    if len(atoms) == 0:
        raise ValueError("cannot render an empty structure")
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError("rendering requires a full three-dimensional cell")
    fractional = atoms.cell.scaled_positions(atoms.positions)
    if view.surface:
        # Follow the same rule as kit's export_structure: only round a·b to integers, leave c
        # unchanged; values very close to integers are rounded to the nearest integer, ensuring
        # that 1.0 is not pushed toward 0.0.
        ab = fractional[:, :2]
        nearest = np.rint(ab)
        snap = np.abs(ab - nearest) <= config.wrap_tolerance
        ab[snap] = nearest[snap]
        fractional[:, :2] = np.mod(ab, 1.0)
    a = cell[0] / np.linalg.norm(cell[0])
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    rotation = np.stack([a, np.cross(normal, a), normal])
    aligned_cell = cell @ rotation.T
    positions = fractional @ aligned_cell
    basis, azimuth = view_basis(view, aligned_cell)
    symbols = tuple(atoms.get_chemical_symbols())
    if colors is None:
        resolved = element_colors(symbols, config.color_scheme)
    else:
        colors = list(colors)
        if len(colors) != len(symbols):
            raise ValueError("colors must contain one entry per atom")
        resolved = tuple(to_hex(color) for color in colors)
    return StructureView(
        source=atoms,
        role=role,
        view=view,
        symbols=symbols,
        positions_A=positions,
        cell_A=aligned_cell,
        rotation=rotation,
        basis=basis,
        azimuth_deg=azimuth,
        colors=resolved,
        custom_colors=colors is not None,
    )


def boundary_images(
    view: StructureView, config: RenderConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the opposite face replica (boundary image) of atoms on a cell face. Two modes share the
    same rule.

    Parameters
    ----------
    view
        The result of :func:`prepare_view` has surface role as the displayed coordinates
        enclosing a·b, and bulk role as the input unchanged.
    config
        Reads `show_boundary_atoms` and `boundary_atom_tolerance`.

    Behavior
    --------
    If the fraction f is 0, copies are made in the +1 direction if |f| ≤ tol; if f is 1, copies
    are made in the −1 direction if |f − 1| ≤ tol. All combinations of surface directions are
    generated: one direction yields one copy, two directions (edge) yield three copies, and
    three directions (corner) yield seven copies. Surface mode (:func:`surface: true`) only
    considers a·b and omits c direction (to avoid copying vacuum slab bottom layers upward).
    Bulk mode considers all a·b·c directions.

    Returns
    -------
    (atom_indices, positions_A, images): original atom indices (M,), displayed coordinates (M,
    3) Å, lattice images (M, 3) integers. If the species acts as a surface, the c-component is
    always 0. If the option is off, M = 0.

    Notes
    -----
    WebGL mode passes the list directly to the kit; these modes render the same copy, so no
    separate decision rules are needed in the kit (including Crystal Toolkit's 0.05 rule).
    """
    indices: list[int] = []
    images: list[tuple[int, int, int]] = []
    if config.show_boundary_atoms:
        tolerance = config.boundary_atom_tolerance
        axes = (0, 1) if view.view.surface else (0, 1, 2)
        fractional = view.positions_A @ np.linalg.inv(view.cell_A)
        # Judged by distance to the face; since bulk coordinates are outside the cell, atoms
        # outside the cell (e.g., f = −0.3) are not considered to lie on a face. Even if the
        # inverse matrix rounding makes zero become a small negative value (on the order of
        # 1e-16), it is still classified as lying on the zero face.
        sides = np.where(
            np.abs(fractional) <= tolerance,
            1,
            np.where(np.abs(fractional - 1) <= tolerance, -1, 0),
        )
        for index, side in enumerate(sides.tolist()):
            on_faces = [axis for axis in axes if side[axis]]
            # Creates in order: one at a time, two at a time, three at a time (for surface
            # roles: a, b, a+b order).
            for count in range(1, len(on_faces) + 1):
                for chosen in combinations(on_faces, count):
                    image = [0, 0, 0]
                    for axis in chosen:
                        image[axis] = side[axis]
                    indices.append(index)
                    images.append(tuple(image))
    atom_indices = np.asarray(indices, dtype=int)
    shifts = np.asarray(images, dtype=int).reshape(-1, 3)
    positions = view.positions_A[atom_indices] + shifts @ view.cell_A
    return atom_indices, positions, shifts


def _bond_pairs(view: StructureView, config: RenderConfig) -> list[tuple[int, int]]:
    """Return bonded atom pairs within a cell where the sum of covalent radii multiplied by the scaling
    factor is less than or equal to the threshold.
    """
    atoms = Atoms(
        symbols=view.symbols,
        positions=view.positions_A,
        cell=view.cell_A,
        pbc=[True, True, not view.view.surface],
    )
    cutoffs = natural_cutoffs(atoms, mult=config.bond_cutoff_scale)
    first, second, shifts = neighbor_list("ijS", atoms, cutoffs)
    keep = (first < second) & np.all(shifts == 0, axis=1)
    return list(zip(first[keep].tolist(), second[keep].tolist(), strict=True))


def _darken(color: str, factor: float) -> tuple[float, float, float]:
    return tuple(channel * factor for channel in to_rgb(color))


def _draw_light(ax, view: StructureView, config: RenderConfig) -> dict[str, Any]:
    """Project the covalent cell into screen coordinates (Å) in depth order.

    A sphere is a list of atoms originally followed by boundary images
    (:func:`boundary_images`). The first N entries correspond to the original atoms, so the
    half-bond is found using the original atom indices to determine the depth ranking.
    """
    image_owner, image_positions, _ = boundary_images(view, config)
    # Original atomic number to assign a color to each group. Boundary images use the color of
    # the original atoms.
    owner = np.concatenate([np.arange(len(view.symbols)), image_owner])
    sphere_positions = np.concatenate([view.positions_A, image_positions])
    projected = (
        sphere_positions @ view.basis.T
    )  # Heat: right, up, eye (eye side is larger)
    order = np.argsort(projected[:, 2], kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    radius = config.display_radius_A
    # Set zorder depth-wise from the first atom; place the bonded half atom directly below its
    # own atom.
    base = ATOM_ZORDER_BASE
    extents = [
        projected[:, :2].min(axis=0) - radius,
        projected[:, :2].max(axis=0) + radius,
    ]
    if config.show_cell:
        corners = (_CELL_CORNERS @ view.cell_A) @ view.basis.T
        for start, end in _CELL_EDGES:
            ax.plot(
                corners[[start, end], 0],
                corners[[start, end], 1],
                color=config.cell_color,
                linewidth=config.cell_line_width,
                zorder=1,
            )
        extents = [
            np.minimum(extents[0], corners[:, :2].min(axis=0)),
            np.maximum(extents[1], corners[:, :2].max(axis=0)),
        ]
    bonds = _bond_pairs(view, config) if config.show_bonds else []
    for first, second in bonds:
        start, end = projected[first, :2], projected[second, :2]
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1e-9:
            continue
        normal = np.array([-direction[1], direction[0]]) / length * config.bond_radius_A
        middle = (start + end) / 2.0
        for index, (p0, p1) in ((first, (start, middle)), (second, (middle, end))):
            ax.add_patch(
                Polygon(
                    [p0 + normal, p1 + normal, p1 - normal, p0 - normal],
                    closed=True,
                    facecolor=view.colors[index],
                    edgecolor="none",
                    zorder=base + 2 * rank[index] - 1,
                )
            )
    for index in order:
        color = view.colors[owner[index]]
        ax.add_patch(
            Circle(
                projected[index, :2],
                radius,
                facecolor=color,
                edgecolor=_darken(color, config.atom_edge_darken),
                linewidth=config.atom_edge_width,
                zorder=base + 2 * rank[index],
            )
        )
    ax.set_xlim(extents[0][0], extents[1][0])
    ax.set_ylim(extents[0][1], extents[1][1])
    return {
        "bond_count": len(bonds),
        "bond_rule": "covalent radii sum x scale, same cell",
    }


def _webgl_python(config: RenderConfig, python: str | None) -> str:
    resolved = python or os.environ.get(WEBGL_PYTHON_ENV) or config.webgl_python
    if not resolved:
        raise RuntimeError(
            "webgl mode needs the WebGL Python interpreter; set render.yaml webgl.python "
            f"or the {WEBGL_PYTHON_ENV} environment variable"
        )
    if not Path(resolved).expanduser().is_file():
        raise FileNotFoundError(f"webgl Python not found: {resolved}")
    return str(Path(resolved).expanduser())


def render_webgl_png(
    view: StructureView,
    *,
    config: RenderConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run the optional renderer in a separate Python environment and capture a PNG.

    Parameters
    ----------
    view
        The result of :func:`prepare_view`. It extends the original structure
        (:attr:`view.source`) with a new viewpoint and color scheme.
    workdir
        Creates a new working directory. If None, creates a temporary directory. If already
        exists, the kit stops.
    python
        Python-specific kit. If ``None``, searches in order: environment variable → YAML.

    Returns
    -------
    (PNG path, kit capture manifest). The manifest returns the display settings passed to the
    kit (show_bonds, show_outside_atoms, show_boundary_atoms, boundary_atom_tolerance,
    wrap_tolerance, bond_radius_A, show_cell, cell_color, cell_radius_A) along with
    boundary_image_count.

    Raises
    ------
    If the kit execution fails or times out, a ``RuntimeError`` is raised. It does not silently
    switch to an alternative renderer.

    Notes
    -----
    Boundary images are not re-evaluated by the kit. The list of (atomic number, lattice
    translation) passed to the request is used, and even if empty, the kit does not use its own
    copy (0.05 rule) from Crystal Toolkit. The kit wraps a·b with the same ``wrap_tolerance``,
    preserving atomic numbers and translations exactly. If ``show_outside_atoms`` is false,
    atoms outside the cell are not drawn along bonds. Colors are assigned per atom
    (:attr:`StructureView.colors`) and applied to the bond halves. ``cell_line_width``,
    ``atom_edge_*``, and ``bond_cutoff_scale`` are WebGL-only (due to WebGL line width limits
    and CrystalNN bonds). The cell line width in WebGL is set to ``cell_radius_A`` (in Å, the
    radius of a cylinder).
    """
    config = config or RenderConfig.from_yaml()
    from pymatgen.io.ase import AseAtomsAdaptor

    executable = _webgl_python(config, python)
    output = (
        Path(tempfile.mkdtemp(prefix="arcas_webgl_")) / "run"
        if workdir is None
        else Path(workdir).expanduser().resolve()
    )
    image_owner, _, image_shifts = boundary_images(view, config)
    # Passes the render.yaml values (like light mode) to the kit. The original kit fixed these
    # values.
    display = {
        "show_bonds": config.show_bonds,
        "show_outside_atoms": config.show_outside_atoms,
        "show_boundary_atoms": config.show_boundary_atoms,
        "boundary_atom_tolerance": config.boundary_atom_tolerance,
        "wrap_tolerance": config.wrap_tolerance,
        "bond_radius_A": config.bond_radius_A,
        "show_cell": config.show_cell,
        # Matplotlib color names like 'black' are also converted to hex by kit.
        "cell_color": to_hex(config.cell_color),
        "cell_radius_A": config.cell_radius_A,
    }
    request = {
        "structure": AseAtomsAdaptor.get_structure(view.source).as_dict(),
        "role": view.role,
        "radius_A": config.display_radius_A,
        "view": {
            "elevation_deg": view.view.elevation_deg,
            "frame": view.view.frame,
            "azimuth_deg": view.view.azimuth_deg,
            "yaw_deg": view.view.yaw_deg,
        },
        # Regardless of the element color scheme or atom-specific colors, it always overrides
        # colors like those of "light". The kit applies these colors to bond halves in spheres,
        # thus not using VESTA's fixed color schemes from Crystal Toolkit.
        "colors": list(view.colors),
        "port": config.webgl_port,
        **display,
        "boundary_images": [
            [index, shift]
            for index, shift in zip(
                image_owner.tolist(), image_shifts.tolist(), strict=True
            )
        ],
    }
    request_file = output.parent / f"{output.name}_request.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Site properties (tags, etc.) from ASE are numpy arrays, so they are serialized using
    # pymatgen's monty encoder.
    from monty.json import MontyEncoder

    request_file.write_text(json.dumps(request, cls=MontyEncoder), encoding="utf-8")
    try:
        completed = subprocess.run(
            [
                executable,
                str(_WEBGL_DRIVER),
                "--request",
                str(request_file),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=config.webgl_timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"webgl render timed out after {config.webgl_timeout_s} s"
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            "webgl render failed:\n" + (completed.stderr or completed.stdout)[-4000:]
        )
    png = output / "render" / "sample.png"
    manifest = json.loads((output / "render" / "manifest.json").read_text())
    manifest.update(display, boundary_image_count=len(image_owner))
    return png, manifest


def draw_structure(
    ax,
    view: StructureView,
    *,
    mode: str | None = None,
    config: RenderConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> dict[str, Any]:
    """Plot the prepared structure along one axis. Use it when placing the structure into multiple
    sheets.

    Parameters
    ----------
    mode
        ``light`` or ``webgl``. If ``None``, use ``default_mode`` from ``render.yaml``.

    Returns
    -------
    Metadata for provenance recording (mode, snapshot, bonding/boundary atom display settings
    and boundary image count, bonding rules or WebGL PNG/manifest)

    Notes
    -----
    Fixes the axes to have the same horizontal-to-vertical ratio and removes ticks and tick
    labels. No axes are displayed in the structure plot.
    """
    config = config or RenderConfig.from_yaml()
    mode = mode or config.default_mode
    if mode not in RENDER_MODES:
        raise ValueError(f"mode must be one of {RENDER_MODES}")
    metadata: dict[str, Any] = {
        "mode": mode,
        "role": view.role,
        "view": {
            "elevation_deg": view.view.elevation_deg,
            "frame": view.view.frame,
            "azimuth_deg": view.azimuth_deg,
            "yaw_deg": view.view.yaw_deg,
        },
        "show_bonds": config.show_bonds,
        "show_boundary_atoms": config.show_boundary_atoms,
        "boundary_atom_tolerance": config.boundary_atom_tolerance,
        "boundary_image_count": len(boundary_images(view, config)[0]),
    }
    if mode == "light":
        metadata.update(_draw_light(ax, view, config))
    else:
        from PIL import Image

        png, manifest = render_webgl_png(
            view, config=config, workdir=workdir, python=python
        )
        with Image.open(png) as image:
            ax.imshow(np.asarray(image.convert("RGBA")), interpolation="lanczos")
        metadata.update({"webgl_png": str(png), "webgl_manifest": manifest})
    ax.set_aspect("equal")
    ax.set_axis_off()
    return metadata


def element_legend(ax, view: StructureView, sheet_config: SheetConfig):
    """Return a color and symbol legend for elements present in the structure (scalar guide section 7)."""
    elements = list(dict.fromkeys(view.symbols))
    colors = dict(zip(view.symbols, view.colors, strict=True))
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size * 2.0,
            markerfacecolor=colors[element],
            markeredgecolor="none",
            label=element,
        )
        for element in elements
    ]
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=sheet_config.legend_frameon,
        handlelength=1.0,
        borderaxespad=0.0,
    )


def atom_table(
    view: StructureView, config: RenderConfig, extra: dict | None = None
) -> pa.Table:
    """Generate a atomic table for reproducing structural diagrams. All sheets responsible for drawing
    atomic structures use this table.

    Parameters
    ----------
    view
        Result of :func:`prepare_view`.
    config
        Add the row if boundary images (:func:`boundary_images`) have been plotted.
    extra
        Per-atom values column ``{column name: list of atom number lengths}`` (e.g., Bader
        ``net_charge_e``). Placed after elemental columns.

    Behavior
    --------
    Each row represents one sphere. Periodic images follow the original atoms and share their
    atom indices, elements, extra values and colors. Only the display coordinates differ by a
    lattice translation, so the table contains everything needed to reproduce the rendering.

    Returns
    -------
    PyArrow table with columns ``atom_index``, ``element``, (extra), ``x_A``, ``y_A``, ``z_A``,
    ``color``, ``image_a``, ``image_b``, ``image_c``; if the row represents a surface,
    ``image_c`` is always 0.

    Raises
    ------
    If the length of the extra column differs from the number of atoms, a ValueError is raised.
    """
    count = len(view.symbols)
    image_owner, image_positions, image_shifts = boundary_images(view, config)
    owner = np.concatenate([np.arange(count), image_owner]).tolist()
    positions = np.concatenate([view.positions_A, image_positions])
    shifts = np.concatenate([np.zeros((count, 3), dtype=int), image_shifts])

    def per_sphere(name: str, values) -> list:
        # Expands atomic values into distinct values; if lengths differ, it indicates mixed
        # values from different structures, thus stops.
        values = list(values)
        if len(values) != count:
            raise ValueError(f"{name} must contain one entry per atom")
        return [values[index] for index in owner]

    return pa.table(
        {
            "atom_index": owner,
            "element": per_sphere("element", view.symbols),
            **{
                name: per_sphere(name, values) for name, values in (extra or {}).items()
            },
            "x_A": positions[:, 0].tolist(),
            "y_A": positions[:, 1].tolist(),
            "z_A": positions[:, 2].tolist(),
            "color": per_sphere("color", view.colors),
            "image_a": shifts[:, 0].tolist(),
            "image_b": shifts[:, 1].tolist(),
            "image_c": shifts[:, 2].tolist(),
        }
    )


def render_structure(
    structure,
    *,
    role: str = "slab",
    mode: str | None = None,
    colors=None,
    config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> PlotSheet:
    """Create a sheet depicting a structure; light·webgl is modified only by ``mode``.

    Parameters
    ----------
    structure, role, colors
        Same as :func:`prepare_view`.
    mode
        ``light`` (default, vector) or ``webgl`` (SCALAR capture, raster)
    workdir, python
        WebGL mode uses the working directory and kit Python; light mode is not used.

    Returns
    -------
    Figure, atomic table (:func:`atom_table`), and explanatory :class:`PlotSheet`.
    """
    config = config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    view = prepare_view(structure, role=role, colors=colors, config=config)
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        metadata = draw_structure(
            ax, view, mode=mode, config=config, workdir=workdir, python=python
        )
        if config.show_legend and not view.custom_colors:
            element_legend(ax, view, sheet_config)
    table = atom_table(view, config)
    marks = [
        (
            "Spheres",
            f"Atoms drawn with a common display radius of {config.display_radius_A:g} Å, independent of physical radii",
        ),
        (
            "Color",
            "Colors assigned per atom"
            if view.custom_colors
            else f"Element colors from {config.color_scheme}",
        ),
    ]
    if metadata["boundary_image_count"]:
        marks.append(
            (
                "Periodic images",
                f"Atoms within a fractional tolerance of {config.boundary_atom_tolerance:g} of a cell face are copied to the opposite face "
                f"in the same color. Number of copies: {metadata['boundary_image_count']}"
                + ("(a and b only)" if view.view.surface else "(a, b and c)"),
            )
        )
    if config.show_bonds:
        marks.append(
            (
                "Sticks",
                "CrystalNN neighbors (WebGL)"
                if metadata["mode"] == "webgl"
                else f"Pairs in the same cell separated by at most {config.bond_cutoff_scale:g} times the sum of their covalent radii",
            )
        )
    marks.append(("Line", "unit cell"))
    description = format_description(
        f"Atomic structure ({view.role}, {metadata['mode']} mode)",
        "The atoms and lattice are rotated together to align a with x and a×b (the surface normal) with z, then projected "
        f"orthographically. View: elevation {view.view.elevation_deg:g}°, frame {view.view.frame}, "
        f"azimuth {view.azimuth_deg:.3f}°.",
        marks,
        [
            ("atom_index", "Atom index in the input structure"),
            ("element", "Element"),
            (
                "x_A, y_A, z_A",
                "Display coordinates after alignment and wrapping along a and b (Å)",
            ),
            ("color", "Display color (hex)"),
            (
                "image_a, image_b, image_c",
                "Lattice translation in cells. Zeros identify the original atom. Other values identify periodic images.",
            ),
        ],
        [
            *(
                [
                    "Sticks show geometric connections only and do not establish bond order or a reaction mechanism."
                ]
                if config.show_bonds
                else []
            ),
            "The input coordinates are unchanged. Translations along a and b and boundary images affect only the rendering.",
        ],
    )
    metadata.update(
        render_config=config.to_dict(),
        rotation_rows=view.rotation.tolist(),
        custom_colors=view.custom_colors,
    )
    return replace(sheet, table=table, description=description, metadata=metadata)
