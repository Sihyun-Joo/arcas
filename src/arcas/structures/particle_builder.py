"""Cuts particles (spheres, polyhedra, Wulff shapes) from bulk.

Procedure
---------
```text
Bulk → working conventional cell
  → Group by formula unit (units) or treat atoms individually (trim, none).
  → Select unit centers inside the shape.
       Sphere: centers within the specified radius of the cut center.
       Polyhedron: normal distance ≤ d for every face. Use the crystal point group to expand each family.
                   With snap_planes, move d midway between the nearest atomic planes to expose a complete layer.
  → Expand units, remove excess atoms (trim) and place the Particle in a vacuum box.
```

The symmetry that expands a face family is defined by ``Polyhedron.expand_symmetry``. When a
crystal's point group (primitive) and lattice symmetry (e.g., ARCAS Wulff definition)
differ—such as in pyrite's (210) and (120) facets—though they belong to the same family in
lattice terms, they are distinct in point group terms. A warning is issued if such a face is not
explicitly specified.

Notes
-----
- Atom plane alignment is performed per plane; if the site symmetry at the cut center is lower
  than the point group symmetry, planes from the same family may be shifted to different
  distances. Check this with ``metadata['family_distance_spread_A']`` and, if necessary,
  reposition the center using ``center_atom``/``center_offset_frac`` to a higher-symmetry site.
- There is no guarantee that the termination calculated from the Wulff shape γ matches the
  termination of the cut facet.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from typing import Any, Sequence

import numpy as np

from arcas.structures.base import composition_of
from arcas.structures.bulk import Bulk
from arcas.structures.formula_units import (
    STOICHIOMETRY_MODES,
    FormulaUnits,
    Stoichiometry,
    assign_formula_units,
    box_in_vacuum,
    carry_arrays,
    coordination_numbers,
    expand_units,
    pure_translations,
    reduced_composition,
    reference_symbol,
    trim_to_stoichiometry,
)
from arcas.structures.millers import equivalent_millers, miller_normal
from arcas.structures.particle import Particle
from arcas.structures.particle_shapes import Polyhedron, Sphere
from arcas.structures.structure_config import ParticleConfig

#: When the circumradius exceeds a multiple of the farthest face distance, it is effectively
#: considered an open region (for numerical judgment).
_UNBOUNDED_FACTOR = 100.0


def _halfspace_radius(normals: np.ndarray, distances: np.ndarray) -> float:
    """Return the circumradius of an octahedron (centered at 0). Raise a ValueError with a reason if
    the octahedron is not closed.
    """

    from scipy.spatial import HalfspaceIntersection

    message = (
        "the planes do not enclose a finite particle; in a polar point group (hkl) and (-h-k-l) are "
        "different families, so add the opposite families explicitly"
    )
    try:
        vertices = HalfspaceIntersection(
            np.c_[normals, -distances], np.zeros(3)
        ).intersections
    except Exception as exc:  # scipy QhullError: open region
        raise ValueError(message) from exc
    radius = float(np.linalg.norm(vertices, axis=1).max())
    if not np.isfinite(radius) or radius > _UNBOUNDED_FACTOR * float(distances.max()):
        raise ValueError(message)
    return radius


def _warn_split_families(bulk: Bulk, cut: list, requested) -> None:
    """Warn if the projected facet covers only a subset of the lattice family (without specifying the
    remaining parts).
    """

    cut = set(cut)
    for family in requested:
        lattice_members = set(equivalent_millers(bulk, family, symmetry="lattice"))
        missing = sorted(lattice_members - cut)
        if missing:
            warnings.warn(
                f"{tuple(family)} is lattice-equivalent to {missing} but not symmetry-equivalent in this crystal, "
                "so those planes are not cut; give them explicitly or use expand_symmetry='lattice' "
                "(the family definition of arcas.properties.wulff)",
                stacklevel=3,
            )


def _snap(projections: np.ndarray, requested: float, gap_tolerance: float) -> float:
    """Return the value closest to the center of the gap between atomic layer positions (projected
    values) at the requested location.
    """

    levels = np.sort(projections)
    gaps = np.diff(levels)
    usable = np.flatnonzero(gaps > gap_tolerance)
    if len(usable) == 0:
        return requested
    mids = (levels[usable] + levels[usable + 1]) / 2.0
    return float(mids[np.argmin(np.abs(mids - requested))])


def build_particle(
    bulk: Bulk,
    shape: Sphere | Polyhedron,
    *,
    stoichiometry: Stoichiometry = "units",
    unit_symbol: str | None = None,
    center_atom: int | None = None,
    center_offset_frac: Sequence[float] = (0.0, 0.0, 0.0),
    config: ParticleConfig | None = None,
) -> Particle:
    """Cut particles from bulk.

    Parameters
    ----------
    bulk
        :class:`Bulk`. Convert to conventional cell and truncate (Miller indices are based on
        this cell).
    shape
        Class output of :class:`~arcas.structures.particle_shapes.Sphere`, `Polyhedron`, or
        `wulff_polyhedron`.
    stoichiometry, unit_symbol
        Equivalent to :func:`arcas.structures.flake_builder.build_flake`
    center_atom, center_offset_frac
        Atomic index in the conventional cell and fractional coordinates relative to it (e.g.,
        empty position ``(0.5, 0.5, 0.5)``). If None, the atom closest to the cell center.
    config
        :class:`ParticleConfig`. If ``None``, defaults to ``configs/structures/particle.yaml``.

    Returns
    -------
    :class:`Particle`. exists in the bulk conventional coordinate system unchanged and is
    located at the center of the box.

    Raises
    ------
    Invalid arguments, non-closing facet combinations (polar point groups), chemical formula
    units with impossible compositions, or empty particles raise a ``ValueError``.
    """

    if not isinstance(bulk, Bulk):
        raise TypeError(f"bulk must be an ARCAS Bulk, got {type(bulk).__name__}")
    if not isinstance(shape, (Sphere, Polyhedron)):
        raise TypeError("shape must be a Sphere or a Polyhedron")
    if stoichiometry not in STOICHIOMETRY_MODES:
        raise ValueError(f"stoichiometry must be one of {STOICHIOMETRY_MODES}")
    offset_frac = np.asarray(center_offset_frac, dtype=float)
    if offset_frac.shape != (3,) or not np.all(np.isfinite(offset_frac)):
        raise ValueError("center_offset_frac needs three finite numbers")
    cfg = config or ParticleConfig.from_yaml()
    conventional = bulk.to_conventional().to_atoms()
    conventional.pbc = True
    cell = np.asarray(conventional.cell.array, dtype=float)
    symbols = np.asarray(conventional.get_chemical_symbols(), dtype=str)

    if stoichiometry == "units":
        units = assign_formula_units(
            conventional,
            unit_symbol=unit_symbol,
            max_unit_radius_A=cfg.max_unit_radius_A,
        )
    else:
        units = FormulaUnits.atomwise(
            conventional, reference_symbol(conventional, unit_symbol)
        )
    reference_atoms = np.flatnonzero(symbols == units.unit_symbol)

    # Slice-centered
    if center_atom is None:
        middle = cell.sum(axis=0) / 2.0
        center_atom = int(
            reference_atoms[
                np.argmin(
                    np.linalg.norm(
                        conventional.positions[reference_atoms] - middle, axis=1
                    )
                )
            ]
        )
    elif isinstance(center_atom, (bool, np.bool_)) or not 0 <= int(center_atom) < len(
        conventional
    ):
        raise ValueError(
            "center_atom must be an atom index within the conventional cell"
        )
    center = conventional.positions[int(center_atom)] + offset_frac @ cell
    # Centering alignment: used to define the contact surface primitive lattice
    # (Particle.frame_cell)
    centering = pure_translations(conventional, config=bulk.config) @ cell

    # Unfolding and circumradius
    planes: list[dict[str, Any]] = []
    if isinstance(shape, Polyhedron):
        symmetry = shape.expand_symmetry
        for family, distance in shape.distances.items():
            family = tuple(int(v) for v in family)
            members = (
                (family,)
                if symmetry == "none"
                else equivalent_millers(bulk, family, symmetry=symmetry)
            )
            for miller in members:
                planes.append(
                    {
                        "miller": miller,
                        "family": family,
                        "normal": miller_normal(miller, cell),
                        "requested_distance_A": float(distance),
                    }
                )
        if symmetry == "point_group":
            _warn_split_families(bulk, [p["miller"] for p in planes], shape.distances)
        reach = _halfspace_radius(
            np.array([p["normal"] for p in planes]),
            np.array([p["requested_distance_A"] for p in planes]),
        )
    else:
        reach = float(shape.radius_A)

    # Lattice points surrounding the center (unit-cell centered image)
    reach_total = reach + cfg.max_unit_radius_A + cfg.reach_margin_A
    spacing = 1.0 / np.linalg.norm(
        np.linalg.inv(cell), axis=0
    )  # Lattice plane spacing along the axis (Å)
    counts = np.ceil(reach_total / spacing).astype(int) + 1
    grid = (
        np.array(np.meshgrid(*(np.arange(-n, n + 1) for n in counts), indexing="ij"))
        .reshape(3, -1)
        .T
    )
    centers = units.centers
    points = (conventional.positions[centers][None] + (grid @ cell)[:, None]).reshape(
        -1, 3
    ) - center
    owners = np.tile(centers, len(grid))
    near = np.linalg.norm(points, axis=1) <= reach_total
    points, owners = points[near], owners[near]

    # Cut
    if isinstance(shape, Sphere):
        inside = np.linalg.norm(points, axis=1) <= shape.radius_A
    else:
        inside = np.ones(len(points), dtype=bool)
        for plane in planes:
            projection = points @ plane["normal"]
            distance = plane["requested_distance_A"]
            if cfg.snap_planes:
                distance = _snap(projection, distance, cfg.plane_gap_tolerance_A)
            plane["distance_A"] = float(distance)
            inside &= projection <= distance
    if not np.any(inside):
        raise ValueError("the shape contains no atoms; enlarge it")
    particle, source = expand_units(
        points[inside], owners[inside], units, conventional.numbers
    )
    carry_arrays(particle, conventional, source)

    removed: dict[str, int] = {}
    if stoichiometry == "trim":
        keep, removed = trim_to_stoichiometry(
            particle,
            reduced_composition(symbols),
            center=np.zeros(3),
            bond_scale=cfg.bond_scale,
        )
        particle = particle[keep]
    shift = box_in_vacuum(particle, cfg.box_vacuum_A)
    finite = particle.copy()
    finite.pbc = False
    coordination = coordination_numbers(finite, bond_scale=cfg.bond_scale)
    isolated = int(np.sum(coordination == 0)) if len(particle) > 1 else 0
    if isolated:
        warnings.warn(
            f"the particle has {isolated} atom(s) without any bond; enlarge it or change the cut",
            stacklevel=2,
        )

    spread: dict[str, float] = {}
    for family in {p["family"] for p in planes}:
        values = [p["distance_A"] for p in planes if p["family"] == family]
        spread[",".join(map(str, family))] = float(max(values) - min(values))
    metadata = {
        "builder": "build_particle",
        "shape": shape.describe(),
        "stoichiometry": stoichiometry,
        "unit_symbol": units.unit_symbol,
        "max_unit_radius_A": float(units.max_radius_A),
        "trimmed": removed,
        "min_coordination": int(coordination.min()),
        "isolated_atoms": isolated,
        "composition": composition_of(particle.get_chemical_symbols()),
        "planes": [
            {
                "miller": list(p["miller"]),
                "family": list(p["family"]),
                "requested_distance_A": p["requested_distance_A"],
                "distance_A": p["distance_A"],
            }
            for p in planes
        ],
        "family_distance_spread_A": spread,
        "center_atom": int(center_atom),
        "center_offset_frac": [float(v) for v in offset_frac],
        "particle_config": asdict(cfg),
    }
    options = {
        "conventional_cell": cell,
        "center": shift,
        "facet_tolerance_A": cfg.facet_tolerance_A,
        "planes": planes,
        "centering_vectors": centering,
        "bulk_id": bulk.bulk_id,
    }
    # Number of atoms on the outermost atomic layer per facet (signal to try different cutting
    # center or composition mode if different across facets)
    counts = Particle(particle, metadata=metadata, **options).facet_atom_counts()
    metadata["facet_atom_counts"] = {
        ",".join(map(str, m)): int(c) for m, c in counts.items()
    }
    uneven = {
        family: sorted({counts[p["miller"]] for p in planes if p["family"] == family})
        for family in {p["family"] for p in planes}
    }
    uneven = {family: values for family, values in uneven.items() if len(values) > 1}
    if uneven:
        warnings.warn(
            f"symmetry-equivalent facets hold different numbers of outermost atoms {uneven}; compare "
            "stoichiometry='trim' or 'none' and a higher-symmetry center (metadata['facet_atom_counts'])",
            stacklevel=2,
        )
    return Particle(particle, metadata=metadata, **options)
