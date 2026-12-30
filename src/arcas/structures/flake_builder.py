"""Cuts a finite-size flake from SlabUnit.

Procedure
---------
```text
SlabUnit with the selected termination
  → Periodic slices of thickness t (:mod:`arcas.structures.slicing`)
  → Choose n slices ("slice") or n bonded layers ("layer", for van der Waals materials).
  → Group by formula unit (units) or treat atoms individually (trim, none).
  → Select centers inside the same in-plane shape in each slice or layer, then expand units.
  → Remove excess atoms (trim), rotate 180° about x (flip) and put the Flake in a vacuum box.
```

Centering shapes across multiple slices (``slice_alignment``)
-------------------------------------------------------------
- "translate" (default setting): a shape shifted by k·t in periodic k-direction, with lattice
  vector-scale repositioning toward the axis; slices are congruent, each having the same
  composition and count, and sharing lattice planes (including t and in-plane lattice vectors);
  instead, the shape center is offset by the in-plane components of t, causing overall lateral
  translation along the axis. `axis_xy` denotes the center of the interface slice.
- ``common_axis``: All slices are cut along the same vertical axis center. For symmetric crystal
  facets (e.g., fcc(111)), the entire flake exhibits rotational symmetry around this axis. If
  the in-plane component of the surface is large (e.g., o-HfO₂(111): 4.1 Å), the upper slice
  becomes smaller (warning).

The unit cell (``units``) preserves the exact composition but places atomic species in the same
direction from the unit cell center, resulting in atomic arrangements possessing only the
symmetry of the unit cell-centered lattice (e.g., SrTiO₃(100) square). Actual atomic symmetry
can be verified via ``metadata['atomic_rotational_order']``.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from arcas.structures.base import composition_of
from arcas.structures.flake import LAYER_ARRAY, SLICE_ARRAY, Flake
from arcas.structures.flake_shapes import FlakeShape
from arcas.structures.formula_units import (
    STOICHIOMETRY_MODES,
    FormulaUnits,
    Stoichiometry,
    assign_formula_units,
    bonded_components,
    box_in_vacuum,
    carry_arrays,
    coordination_numbers,
    expand_units,
    reduced_composition,
    reference_symbol,
    trim_to_stoichiometry,
)
from arcas.structures.inplane_frames import (
    DirectionSpec,
    angle_deg,
    minimum_image_xy,
    resolve_inplane_direction,
    rotation_matrix_2d,
    rotational_order,
)
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.slicing import (
    conventional_cell_in_frame,
    lowest_slice,
    shortest_inplane_translation,
)
from arcas.structures.structure_config import SLICE_ALIGNMENTS, FlakeConfig

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk

ThicknessUnit = Literal["slice", "layer"]
SliceAlignment = Literal["common_axis", "translate"]


def _reference_spacing(cell: Atoms, indices: np.ndarray) -> float:
    """Return the nearest-neighbor distance between reference element atoms (Å, including in-plane
    periodicity). The length scale of the shape boundary margin.
    """

    positions = cell.positions[indices]
    _, distances = get_distances(positions, positions, cell=cell.cell, pbc=cell.pbc)
    np.fill_diagonal(distances, np.inf)
    shortest = float(distances.min())
    if np.isfinite(shortest):
        return shortest
    a, b = cell.cell.array[0], cell.cell.array[1]
    return float(min(np.linalg.norm(v) for v in (a, b, a + b, a - b)))


def build_flake(
    slab_unit: SlabUnit,
    shape: FlakeShape,
    *,
    thickness: int = 1,
    thickness_unit: ThicknessUnit = "slice",
    stoichiometry: Stoichiometry = "units",
    unit_symbol: str | None = None,
    flip: bool = False,
    orientation: DirectionSpec = "shortest",
    angle_offset_deg: float = 0.0,
    center_atom: int | None = None,
    center_offset_frac: tuple[float, float] = (0.0, 0.0),
    slice_alignment: SliceAlignment | None = None,
    oriented_bulk: "OrientedBulk | None" = None,
    config: FlakeConfig | None = None,
) -> Flake:
    """Cut a flake from a SlabUnit.

    Parameters
    ----------
    slab_unit
        A :class:`SlabUnit` with specified termination; its bottom face (cutting face) becomes a
        flake interface.
    shape
        Shape types available in :mod:`arcas.structures.flake_shapes` (Circle, Hexagon,
        Triangle, Square, Rectangle, Polygon).
    thickness, thickness_unit
        Thickness and unit. "slice" (periodic slice, termination and stoichiometry preserved) or
        "layer" (layer bonded by interactions, vdW materials; error if cutting across bonds).
        Here, "layer" refers to a bonded cluster (vdW layer), distinct from the atomic layer
        used for termination (as defined in `termination_strategies`). In layer mode, atoms
        along the axis are selected from the interface layer.
    stoichiometry
        "units": cuts by chemical formula units (preserves exact stoichiometry), "trim": cuts by
        atoms and removes excess atoms starting from those with lowest coordination number
        (records number removed), "none": cuts by atoms without adjusting stoichiometry.
    unit_symbol
        Element at the unit cell center (or at the shape center with trim/none as reference for
        spacing). If None, the element with the highest atomic number among the one per unit
        cell.
    flip
        If True, flips the slab along the x-axis by 180° (intrinsic rotation) to set the
        original top face as the surface (reverses the P-direction for polar materials).
    orientation, angle_offset_deg
        Direction aligned with the shape reference (shape coordinates +x vertex/edge) and
        additional rotation (°). Default `"shortest"` finds the shortest in-plane lattice
        translation (including in-plane centering translation here). Other options: `"a"`,
        `"b"`, `[u, v, w]` (requires `oriented_bulk`), `(x, y)`. `(x, y)` are slab unit cell
        coordinates before flipping (y sign flips in output if `flip=True`). Crystal directions
        (`"a"`, `[uvw]`, etc.) are equivalent regardless of flipping.
    center_atom, center_offset_frac
        Atom index at the center of the shape (reference element, bottommost slice) and
        fractional displacement (a, b) within the SlabUnit from that position. If None, it is
        the atom among the reference element atoms in the bottommost slice closest to the cell
        center.
    slice_alignment
        "translate" or "common_axis" (module docstring). None implies the default setting
        ("translate").
    oriented_bulk
        Parent class of SlabUnit. Stores a conventional cell for specifying the [uvw] direction
        of the facet.
    config
        :class:`FlakeConfig`. If ``None``, defaults to ``configs/structures/flake.yaml``.

    Returns
    -------
    :class:`Flake`.

    Raises
    ------
    ValueError if invalid arguments, unable to create a composition with given units, the cut
    face cuts through the slab, or the geometry contains no atoms.
    """

    if not isinstance(slab_unit, SlabUnit):
        raise TypeError(f"slab_unit must be a SlabUnit, got {type(slab_unit).__name__}")
    if not isinstance(shape, FlakeShape):
        raise TypeError(
            "shape must be a FlakeShape (Circle, Hexagon, Triangle, Square, Rectangle, Polygon)"
        )
    offset_frac = np.asarray(center_offset_frac, dtype=float)
    if offset_frac.shape != (2,) or not np.all(np.isfinite(offset_frac)):
        raise ValueError("center_offset_frac needs two finite numbers")
    if not np.isfinite(float(angle_offset_deg)):
        raise ValueError("angle_offset_deg must be finite")
    if center_atom is not None and (
        isinstance(center_atom, (bool, np.bool_)) or int(center_atom) != center_atom
    ):
        raise ValueError("center_atom must be an atom index (int)")
    cfg = config or FlakeConfig.from_yaml()
    alignment = cfg.slice_alignment if slice_alignment is None else slice_alignment
    if thickness < 1:
        raise ValueError("thickness must be at least 1")
    if thickness_unit not in ("slice", "layer"):
        raise ValueError("thickness_unit must be 'slice' or 'layer'")
    if stoichiometry not in STOICHIOMETRY_MODES:
        raise ValueError(f"stoichiometry must be one of {STOICHIOMETRY_MODES}")
    if alignment not in SLICE_ALIGNMENTS:
        raise ValueError(f"slice_alignment must be one of {SLICE_ALIGNMENTS}")
    if (
        oriented_bulk is not None
        and slab_unit.oriented_bulk_id is not None
        and oriented_bulk.oriented_bulk_id is not None
        and slab_unit.oriented_bulk_id != oriented_bulk.oriented_bulk_id
    ):
        raise ValueError("oriented_bulk is not the parent of slab_unit")

    unit_atoms = slab_unit.to_atoms()
    cell = np.asarray(unit_atoms.cell.array, dtype=float)
    cell2d = cell[:2, :2]

    # Most bottom periodic slice
    translation, slices_per_unit, base = lowest_slice(
        slab_unit, symprec_A=cfg.translation_symprec_A
    )
    slice_cell = Atoms(
        numbers=unit_atoms.numbers[base],
        positions=unit_atoms.positions[base],
        cell=[cell[0], cell[1], translation],
        pbc=(True, True, False),
    )

    # Van der Waals layer
    if thickness_unit == "layer":
        stacked = slice_cell.copy()
        upper = slice_cell.copy()
        upper.positions += translation
        stacked += upper
        labels = bonded_components(stacked, bond_scale=cfg.bond_scale)
        if set(labels[: len(base)].tolist()) & set(labels[len(base) :].tolist()):
            raise ValueError(
                "the termination cuts through a bonded layer; choose a termination in the vdW gap "
                "or use thickness_unit='slice'"
            )
        groups = labels[: len(base)] - labels[: len(base)].min()
        layers_per_slice = int(groups.max()) + 1
        slices_needed = -(-thickness // layers_per_slice)
    else:
        groups = np.zeros(len(base), dtype=int)
        layers_per_slice = 1
        slices_needed = thickness

    # Group units
    if stoichiometry == "units":
        units = assign_formula_units(
            slice_cell,
            groups=groups,
            unit_symbol=unit_symbol,
            max_unit_radius_A=cfg.max_unit_radius_A,
        )
    else:
        units = FormulaUnits.atomwise(
            slice_cell, reference_symbol(slice_cell, unit_symbol)
        )
    symbols = np.asarray(slice_cell.get_chemical_symbols(), dtype=str)
    reference_atoms = np.flatnonzero(symbols == units.unit_symbol)
    spacing = _reference_spacing(slice_cell, reference_atoms)
    tolerance = cfg.boundary_tolerance_fraction * spacing

    # Orientation and center axis
    conventional = (
        None if oriented_bulk is None else conventional_cell_in_frame(oriented_bulk)
    )
    if isinstance(orientation, str) and orientation == "shortest":
        reference = shortest_inplane_translation(
            slab_unit, symprec_A=cfg.translation_symprec_A
        )
    else:
        reference = resolve_inplane_direction(
            orientation, frame_cell=cell, conventional_cell=conventional
        )
    shape_angle = angle_deg(reference) + float(angle_offset_deg)
    to_shape = rotation_matrix_2d(-shape_angle)

    # Atoms are aligned along the axis to form a surface at the layer interface. In layer mode,
    # if multiple layers exist within a slice, the interface is the bottommost layer (group 0)
    # when not flipped, and the topmost layer (layer number thickness − 1) when flipped.
    interface_group = (
        (thickness - 1) % layers_per_slice
        if (flip and thickness_unit == "layer")
        else 0
    )
    candidates = reference_atoms[groups[reference_atoms] == interface_group]
    if center_atom is None:
        middle = cell2d.sum(axis=0) / 2.0
        distance = np.linalg.norm(slice_cell.positions[candidates, :2] - middle, axis=1)
        axis_local = int(candidates[np.argmin(distance)])
    else:
        hits = np.flatnonzero(base == int(center_atom))
        if len(hits) != 1 or int(hits[0]) not in set(candidates.tolist()):
            raise ValueError(
                f"center_atom must be a {units.unit_symbol} atom of the interface layer in the lowest slice "
                "of the slab unit"
            )
        axis_local = int(hits[0])
    axis_xy = slice_cell.positions[axis_local, :2] + offset_frac @ cell2d

    # Lattice image range
    reach = (
        shape.circumradius
        + tolerance
        + cfg.max_unit_radius_A
        + spacing
        + slices_needed * float(np.linalg.norm(translation[:2]))
    )
    box = (
        np.array([[sx, sy] for sx in (-reach, reach) for sy in (-reach, reach)])
        + axis_xy
    )
    corners = box @ np.linalg.inv(cell2d)
    lo = np.floor(corners.min(axis=0)).astype(int) - 1
    hi = np.ceil(corners.max(axis=0)).astype(int) + 1
    ii, jj = np.meshgrid(
        np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij"
    )
    shifts = np.c_[np.c_[ii.reshape(-1), jj.reshape(-1)] @ cell2d, np.zeros(ii.size)]

    # Slice equally across each layer; center of slice k shape. translate moves by the in-plane
    # component of k·t (minimum image).
    if alignment == "translate":
        slice_centers = np.array(
            [
                axis_xy + minimum_image_xy(k * translation[:2], cell2d)
                for k in range(slices_needed)
            ]
        )
    else:
        slice_centers = np.repeat(axis_xy[None], slices_needed, axis=0)
    centers = units.centers
    picked_points, picked_owner, picked_slice, picked_layer = [], [], [], []
    for k in range(slices_needed):
        center_k = slice_centers[k]
        for group in range(layers_per_slice):
            layer_number = k * layers_per_slice + group
            if thickness_unit == "layer" and layer_number >= thickness:
                continue
            own = centers[groups[centers] == group]
            points = (
                slice_cell.positions[own][None] + shifts[:, None] + k * translation
            ).reshape(-1, 3)
            owners = np.tile(own, len(shifts))
            inside = shape.contains(
                (points[:, :2] - center_k) @ to_shape.T, tolerance=tolerance
            )
            picked_points.append(points[inside])
            picked_owner.append(owners[inside])
            picked_slice.append(np.full(int(inside.sum()), k))
            picked_layer.append(np.full(int(inside.sum()), layer_number))
    points = np.vstack(picked_points)
    if len(points) == 0:
        raise ValueError("the shape contains no atoms; enlarge it")
    # Check congruence of slices (before trimming): slicing does not uniformly remove atoms, so
    # it is not considered afterward.
    units_per_slice = np.bincount(
        np.concatenate(picked_slice), minlength=slices_needed
    ).tolist()
    if flip:
        units_per_slice = units_per_slice[::-1]
    tags = {SLICE_ARRAY: np.concatenate(picked_slice)}
    if thickness_unit == "layer":
        tags[LAYER_ARRAY] = np.concatenate(picked_layer)
    flake, source = expand_units(
        points, np.concatenate(picked_owner), units, slice_cell.numbers, tags=tags
    )
    carry_arrays(flake, unit_atoms, base[source])

    # Composition tuning (trim)
    removed: dict[str, int] = {}
    if stoichiometry == "trim":
        keep, removed = trim_to_stoichiometry(
            flake,
            reduced_composition(symbols),
            center=slice_centers.mean(axis=0),
            bond_scale=cfg.bond_scale,
        )
        flake = flake[keep]

    # Flip and box
    frame = np.vstack([cell[0], cell[1], translation])
    if flip:
        turn = np.diag([1.0, -1.0, -1.0])
        flake.positions = flake.positions @ turn.T
        frame = frame @ turn.T
        conventional = None if conventional is None else conventional @ turn.T
        # When flipped, the top slice becomes the surface, so use the center of that slice as
        # the axis.
        axis_xy = slice_centers[-1] * np.array([1.0, -1.0])
        for name in (SLICE_ARRAY, LAYER_ARRAY):
            if name in flake.arrays:
                flake.arrays[name] = flake.arrays[name].max() - flake.arrays[name]
    shift = box_in_vacuum(flake, cfg.box_vacuum_A)
    if thickness_unit == "slice" and len(set(units_per_slice)) > 1:
        warnings.warn(
            f"slices hold different numbers of units {units_per_slice} under slice_alignment={alignment!r}; "
            "use slice_alignment='translate' for congruent slices",
            stacklevel=2,
        )
    axis_xy = axis_xy + shift[:2]
    final_symbols = np.asarray(flake.get_chemical_symbols(), dtype=str)
    interface = (
        flake.arrays[LAYER_ARRAY if LAYER_ARRAY in flake.arrays else SLICE_ARRAY] == 0
    )
    bottom = np.flatnonzero(interface & (final_symbols == units.unit_symbol))
    axis_index = int(
        bottom[np.argmin(np.linalg.norm(flake.positions[bottom, :2] - axis_xy, axis=1))]
    )
    # Bond quality: Did the trim operation leave behind atoms without bonds?
    finite = flake.copy()
    finite.pbc = False
    coordination = coordination_numbers(finite, bond_scale=cfg.bond_scale)
    isolated = int(np.sum(coordination == 0)) if len(flake) > 1 else 0
    if isolated:
        warnings.warn(
            f"the flake has {isolated} atom(s) without any bond; enlarge the shape or change the cut",
            stacklevel=2,
        )

    metadata = {
        "builder": "build_flake",
        "shape": shape.describe(),
        "outline_rotational_order": int(shape.rotational_order),
        "atomic_rotational_order": rotational_order(
            flake.positions,
            flake.numbers,
            axis_xy,
            tolerance_A=cfg.symmetry_tolerance_A,
        ),
        "units_per_slice": units_per_slice,
        "shape_angle_deg": shape_angle,
        "orientation": orientation
        if isinstance(orientation, str)
        else [float(v) for v in orientation],
        "thickness": int(thickness),
        "thickness_unit": thickness_unit,
        "layers_per_slice": int(layers_per_slice),
        "slices_per_unit": int(slices_per_unit),
        "slice_translation_A": translation.tolist(),
        "slice_alignment": alignment,
        # Center of the slice shape in box coordinates, ordered by slice_index (facet 0-based)
        "slice_centers_xy": (
            (slice_centers[::-1] * np.array([1.0, -1.0]) if flip else slice_centers)
            + shift[:2]
        ).tolist(),
        "stoichiometry": stoichiometry,
        "unit_symbol": units.unit_symbol,
        "max_unit_radius_A": float(units.max_radius_A),
        "reference_spacing_A": spacing,
        "boundary_tolerance_A": tolerance,
        "center_atom": int(base[axis_local]),
        "center_offset_frac": [float(v) for v in center_offset_frac],
        "flip": bool(flip),
        "trimmed": removed,
        "min_coordination": int(coordination.min()),
        "isolated_atoms": isolated,
        "composition": composition_of(final_symbols),
        # Keep the slab coordinate system recoverable from the file alone.
        "frame_cell": frame.tolist(),
        "axis_xy": [float(v) for v in axis_xy],
        "axis_index": axis_index,
        "conventional_cell": None
        if conventional is None
        else np.asarray(conventional).tolist(),
        "parent_surface_id": slab_unit.surface_id
        or slab_unit.metadata.get("parent_surface_id"),
        "parent_shift": slab_unit.shift,
        "flake_config": asdict(cfg),
    }
    return Flake(
        flake,
        frame_cell=frame,
        axis_xy=axis_xy,
        axis_index=axis_index,
        conventional_cell=conventional,
        surface_id=slab_unit.surface_id,
        bulk_id=slab_unit.bulk_id,
        oriented_bulk_id=slab_unit.oriented_bulk_id,
        miller=slab_unit.miller,
        t_idx=slab_unit.t_idx,
        metadata=metadata,
    )
