"""Compares flake-shaped candidate configurations on a slab using geometric indicators for
rotational angle scanning.

This module does not evaluate. It only presents indicators obtainable without calculation.
Whether shape effects mix into E(θ) is determined through convergence checks by computing and
comparing E(θ) for different shapes (e.g., hexagonal and circular) of the same size.

Metrics
-------
| Name | Meaning |
| --- | --- |
| ``substrate_rotational_order`` | Rotational symmetry order n of the entire substrate around the placement anchor plus offset |
| ``scan_period_deg`` | Angular scan range, 360°/n |
| ``outline_rotational_order`` | Rotational symmetry order m of the flake outline (0 for a circle) |
| ``atomic_rotational_order`` | Actual rotational symmetry order of the flake atoms about the axis |
| ``symmetry_compatible`` | True for a circle or a multiple m of n. Otherwise the outline introduces extra angular periodicity in E(θ). |
| ``edge_fraction`` | Fraction of unit centers with fewer neighbors in their slice than the maximum |
| ``min_coordination`` | Minimum atomic coordination number |
| ``total_atoms`` | Total atom count, including a substrate that preserves image spacing at all angles |
| ``duplicate_of`` | Earlier candidate with the same atoms. Different outlines can select the same lattice sites. |
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from arcas.structures.assembly import (
    overlayer_radius,
    size_substrate,
    slab_frame,
    substrate_anchor,
)
from arcas.structures.flake import SLICE_ARRAY, Flake
from arcas.structures.formula_units import UNIT_CENTER_ARRAY, coordination_numbers
from arcas.structures.heterostructure import Placement
from arcas.structures.inplane_frames import rotational_order
from arcas.structures.slab import Slab
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import (
    AssemblyConfig,
    FlakeConfig,
    SlabBuildConfig,
)


@dataclass(frozen=True)
class ShapeAssessment:
    """A geometric indicator for a flake candidate (module docstring entry).

    ``circumradius_A`` is the distance in the xy-plane from the assembly origin (rotation axis)
    to the farthest atom, not the circumradius of the shape (:attr:`FlakeShape.circumradius`);
    it defines the slab size.
    """

    label: str
    shape: str
    outline_rotational_order: int
    atomic_rotational_order: int
    substrate_rotational_order: int
    symmetry_compatible: bool
    scan_period_deg: float
    flake_atoms: int
    composition: dict
    circumradius_A: float
    edge_fraction: float
    min_coordination: int
    substrate_repeat: tuple[int, int, int]
    total_atoms: int
    duplicate_of: str | None


def substrate_rotational_order(
    substrate: Slab | SlabUnit,
    *,
    placement: Placement | None = None,
    config: AssemblyConfig | None = None,
) -> int:
    """Compute the highest rotational symmetry order of the slab around the placement slab origin plus
    offset.

    Distinguishes cases where the top surface has S atoms with sixfold symmetry (like MoS₂) and
    the full lattice has threefold symmetry, and if the symmetry is low at a site such as a
    bridge, the site's coordination number is reported.

    Inputs: a slab or SlabUnit, a ``placement`` (None for default placement), and ``config``
    (reference facet tolerance and ``symmetry_tolerance_A``). Outputs: the highest possible
    order among 6, 4, 3, 2, or 1 if none. Error: if the reference point index is out of range, a
    ``ValueError`` is raised.
    """

    cfg = config or AssemblyConfig.from_yaml()
    place = placement or Placement()
    atoms = substrate.to_atoms()
    cell2d = np.asarray(atoms.cell.array, dtype=float)[:2, :2]
    anchor = substrate_anchor(
        atoms, place.anchor_substrate, tolerance_A=cfg.interface_tolerance_A
    )
    axis = (
        atoms.positions[anchor, :2]
        + np.asarray(place.offset_frac, dtype=float) @ slab_frame(substrate)[:2, :2]
        + np.asarray(place.offset_xy_A, dtype=float)
    )
    return rotational_order(
        atoms.positions,
        atoms.numbers,
        axis,
        tolerance_A=cfg.symmetry_tolerance_A,
        cell2d=cell2d,
    )


def _edge_fraction(flake: Flake, factor: float) -> float:
    atoms = flake.to_atoms()
    centers = np.flatnonzero(atoms.arrays[UNIT_CENTER_ARRAY])
    edge = 0
    for k in np.unique(atoms.arrays[SLICE_ARRAY][centers]):
        layer = centers[atoms.arrays[SLICE_ARRAY][centers] == k]
        if len(layer) < 2:
            edge += len(layer)
            continue
        xyz = atoms.positions[layer]
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        np.fill_diagonal(d, np.inf)
        neighbors = (d < factor * d.min()).sum(axis=1)
        edge += int(np.sum(neighbors < neighbors.max()))
    return edge / len(centers)


def _same_atoms(a: Flake, b: Flake, tolerance: float) -> bool:
    """Return whether two flakes have the same atomic arrangement along the axis (element-wise, within
    positional tolerance).
    """

    x, y = a.to_atoms(), b.to_atoms()
    if len(x) != len(y) or sorted(x.numbers.tolist()) != sorted(y.numbers.tolist()):
        return False
    px = x.positions - np.r_[a.axis_xy, x.positions[:, 2].min()]
    py = y.positions - np.r_[b.axis_xy, y.positions[:, 2].min()]
    for z in np.unique(x.numbers):
        d = np.linalg.norm(
            px[x.numbers == z][:, None] - py[y.numbers == z][None], axis=2
        )
        if d.min(axis=1).max() > tolerance:
            return False
    return True


def assess_flake_shapes(
    flakes: Sequence[Flake],
    substrate: SlabUnit | Slab,
    *,
    placement: Placement | None = None,
    labels: Sequence[str] | None = None,
    slab_config: SlabBuildConfig | None = None,
    config: AssemblyConfig | None = None,
    flake_config: FlakeConfig | None = None,
) -> list[ShapeAssessment]:
    """Generate a geometric indicator table for flake candidates.

    Parameters
    ----------
    flakes
        List of :class:`Flake` objects to compare (typically identical SlabUnit, similar number
        of atoms).
    substrate
        Slab: :class:`SlabUnit` (computed up to the required slab size) or :class:`Slab`
    placement
        Actual placement to be used: :class:`Placement`. The rotation axis (for substrate
        symmetry determination) and rotation radius (for substrate size) are calculated
        according to the same rules as assembly. ``None`` indicates the default value.
    labels
        Candidate name. If None, use the shape name and index.
    slab_config, config, flake_config
        Set slab thickness and vacuum, assembly settings, coordination number and edge
        termination determination.

    Returns
    -------
    List of :class:`ShapeAssessment` objects, sorted first by symmetry match, then by total
    number of atoms.
    """

    cfg = config or AssemblyConfig.from_yaml()
    fcfg = flake_config or FlakeConfig.from_yaml()
    place = placement or Placement()
    names = (
        list(labels)
        if labels is not None
        else [
            f"{flake.metadata.get('shape', {}).get('shape', 'flake')}_{i}"
            for i, flake in enumerate(flakes)
        ]
    )
    if len(names) != len(flakes):
        raise ValueError("labels must match flakes")
    n_sub = substrate_rotational_order(substrate, placement=place, config=cfg)
    rows: list[ShapeAssessment] = []
    for position, (name, flake) in enumerate(zip(names, flakes, strict=True)):
        radius = overlayer_radius(flake, place, config=cfg)
        slab = (
            size_substrate(substrate, radius, slab_config=slab_config, config=cfg)
            if isinstance(substrate, SlabUnit)
            else substrate
        )
        outline = int(flake.metadata.get("outline_rotational_order", 1))
        isolated = flake.to_atoms()
        isolated.pbc = False
        duplicate = next(
            (
                names[j]
                for j in range(position)
                if _same_atoms(flakes[j], flake, cfg.symmetry_tolerance_A)
            ),
            None,
        )
        rows.append(
            ShapeAssessment(
                label=name,
                shape=str(flake.metadata.get("shape", {}).get("shape", "unknown")),
                outline_rotational_order=outline,
                atomic_rotational_order=int(
                    flake.metadata.get("atomic_rotational_order", 1)
                ),
                substrate_rotational_order=n_sub,
                symmetry_compatible=bool(outline == 0 or outline % n_sub == 0),
                scan_period_deg=360.0 / n_sub,
                flake_atoms=len(isolated),
                composition=flake.composition,
                circumradius_A=radius,
                edge_fraction=_edge_fraction(flake, fcfg.edge_neighbor_factor),
                min_coordination=int(
                    coordination_numbers(isolated, bond_scale=fcfg.bond_scale).min()
                ),
                substrate_repeat=tuple(int(v) for v in slab.repeat),
                total_atoms=len(isolated) + len(slab),
                duplicate_of=duplicate,
            )
        )
    return sorted(rows, key=lambda row: (not row.symmetry_compatible, row.total_atoms))
