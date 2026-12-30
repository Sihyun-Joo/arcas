"""3D particle shapes: sphere, Miller facet polyhedron, Wulff polyhedron.

Pairs with :mod:`arcas.structures.flake_shapes` (2D flake shapes). Miller indices are all
referenced to the conventional cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np

#: Expand the face family using symmetry (same value as ``symmetry`` in
#: :func:`arcas.structures.millers.equivalent_millers` + "none").
FamilySymmetry = Literal["point_group", "lattice", "none"]
FAMILY_SYMMETRIES = ("point_group", "lattice", "none")


def _finite_positive(value: float, name: str) -> None:
    if not np.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


@dataclass(frozen=True)
class Sphere:
    """Within a radius ``radius_A`` (Å) from the cutting center."""

    radius_A: float

    def __post_init__(self) -> None:
        _finite_positive(self.radius_A, "radius_A")

    def describe(self) -> dict[str, Any]:
        """Return a plain dict containing metadata."""

        return {"shape": "sphere", "radius_A": float(self.radius_A)}


@dataclass(frozen=True)
class Polyhedron:
    """Convex polyhedron defined by Miller-index-based center-face distances.

    Parameters
    ----------
    distances
        ``{(h, k, l): distance (Å)}``
    expand_symmetry
        Symmetry that unfolds a family. The unfolded planes are all cut at the same requested
        distance.

        - ``"point_group"`` (default): crystal point group. Only faces with the same orientation
          are grouped together. For polar point groups, both (hkl) and (−h−k−l) must be included
          to form a closed family.
        - ``"lattice"``: lattice (holohedry) symmetry. Similar to how ARCAS Wulff
          (:mod:`arcas.properties.wulff`) defines a family. For point groups with lower symmetry
          than the lattice (e.g., pyrite), different facets are cut at the same distance.
        - "none": Only facets are used.
    label
        Name of the shape to be stored in metadata (e.g., ``"wulff"``).
    """

    distances: Mapping[tuple[int, int, int], float]
    expand_symmetry: FamilySymmetry = "point_group"
    label: str = "polyhedron"

    def __post_init__(self) -> None:
        if not self.distances:
            raise ValueError("a polyhedron needs at least one plane")
        if self.expand_symmetry not in FAMILY_SYMMETRIES:
            raise ValueError(f"expand_symmetry must be one of {FAMILY_SYMMETRIES}")
        for miller, distance in self.distances.items():
            if len(tuple(miller)) != 3 or not any(int(v) for v in miller):
                raise ValueError(f"invalid Miller index {miller}")
            _finite_positive(distance, "plane distance")

    def describe(self) -> dict[str, Any]:
        """Return a plain dict containing metadata."""

        return {
            "shape": self.label,
            "distances_A": {
                ",".join(map(str, m)): float(d) for m, d in self.distances.items()
            },
            "expand_symmetry": self.expand_symmetry,
        }


def wulff_polyhedron(
    surface_energies: Mapping[tuple[int, int, int], float],
    *,
    inradius_A: float,
    expand_symmetry: FamilySymmetry = "lattice",
) -> Polyhedron:
    """Construct the Wulff polyhedron using surface energy: facet distance d_i = γ_i / γ_min ×
    ``inradius_A``.

    Parameters
    ----------
    surface_energies
        ``{(h, k, l): γ}`` (positive, unit-independent). Representative γ of the γ-family based
        on the conventional cell.
    inradius_A
        Distance from the facet to the face with the smallest γ (Å). Determines the particle
        size.
    expand_symmetry
        Symmetry (:class:`Polyhedron`) that expands a family. The default "lattice" uses a
        family definition like ARCAS properties.wulff (pymatgen WulffShape), and passing the
        same representative γ yields the same shape (R-trigonal is given in conventional
        indices). If γ is calculated separately for each facet, use "point_group".

    Returns
    -------
    A :class:`Polyhedron` with label="wulff".

    Raises
    ------
    Raises ValueError if ``inradius_A`` or γ is not a positive finite number or if γ is empty.
    """

    _finite_positive(inradius_A, "inradius_A")
    gammas = {tuple(int(v) for v in m): float(g) for m, g in surface_energies.items()}
    if not gammas:
        raise ValueError("surface energies must not be empty")
    for gamma in gammas.values():
        _finite_positive(gamma, "surface energy")
    lowest = min(gammas.values())
    return Polyhedron(
        {m: g / lowest * float(inradius_A) for m, g in gammas.items()},
        expand_symmetry=expand_symmetry,
        label="wulff",
    )
