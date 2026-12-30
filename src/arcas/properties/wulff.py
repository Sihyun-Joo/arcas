"""Computes the Wulff shape and hull energy for representative γ facets of Miller indices.

Choosing the same representative termination in L4 and L5
---------------------------------------------------------
Each Miller index can have multiple terminations, and one must be selected as its
"representative". This choice is required in two places.

```text
L4  surface_ranking  gamma_min_in_miller, is_best_termination
L5  bulk_wulff       One γ per orientation for the Wulff construction
```

If rules are defined in multiple places, the database will return two different answers to the
same query; thus, rules should be defined in only one place, such as
:func:`representative_order_key`, which directly uses the module's key, while L5 uses
:func:`select_representative`.

The rule is simple: **the termination with the smallest γ is representative, and negative γ
values are also representative.** We do not silently discard negative γ values because of the
following reasons.

Why a negative γ invalidates the entire Wulff construction
----------------------------------------------------------
γ < 0 means the slab has lower energy than the bulk with the same number of atoms, which cannot
hold in 3D equilibrium crystals; thus, no Wulff construction is performed. **The reason for this
is not determined by this module.**

This module separates two distinct components.

```text
Surface energy γ    →  Retain the calculated value, even when negative.
Wulff construction  →  Reject the shape if any γ < 0 (wulff_ok=False).
```

The facet with the lowest γ dominates the Wulff shape, so removing it and forming a new shape is
not a "slightly inaccurate Wulff" but rather a different problem with the most important input
removed. Therefore, we reject the deletion.

Whether or not a bulk is present is left to ``is_negative_gamma_in_bulk``, so the cause
investigation should be handled separately by that column.

Recording failures as result rows
---------------------------------
The inability to build a Wulff shape is an analytical result, not a program error. Thus,
:func:`build_wulff_result` returns a :class:`WulffResult` containing ``wulff_ok=False`` and
``fail_reason``, and the caller stores the row as is. An exception is only raised when the input
itself is invalid (empty facet list, cell not 3x3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from pymatgen.analysis.wulff import WulffShape
from pymatgen.core import Lattice

from arcas.properties.property_config import WulffConfig
from arcas.structures.millers import miller_normal, transform_miller_index
from arcas.structures.structure_identifiers import miller_text

#: No finite γ exists, so no representative can be chosen.
FAIL_NO_FINITE_GAMMA = "no_finite_gamma"
#: There exists a facet with γ < 0, which cannot hold in 3D equilibrium and thus does not yield
#: a Wulff construction.
FAIL_NEGATIVE_GAMMA = "negative_gamma"
#: There exists a facet with γ == 0; the crystal radius in that direction is 0, which causes
#: WulffShape to produce NaN.
FAIL_ZERO_GAMMA = "zero_gamma"
#: In the R-trigonal primitive transformation, different Miller indices coincided with the same
#: index.
FAIL_PRIM_HKL_COLLISION = "prim_hkl_collision"
#: WulffShape has been constructed but failed post-processing checks such as total area or
#: volume.
FAIL_POST_GUARD = "post_guard_failed"
#: If pymatgen raises an exception, it appends the exception name after this prefix.
FAIL_WULFF_ERROR_PREFIX = "wulff_error:"


@dataclass(frozen=True, slots=True)
class FacetEnergy:
    """Calculation of a termination's γ and structure provenance for Wulff input."""

    miller: tuple[int, int, int]
    t_idx: int
    shift: float
    surface_id: str
    gamma: float

    def __post_init__(self) -> None:
        if len(self.miller) != 3 or not any(self.miller):
            raise ValueError("FacetEnergy requires a non-zero Miller triple")
        if self.t_idx < 1:
            raise ValueError("ARCAS t_idx must start at 1")


@dataclass(frozen=True, slots=True)
class WulffResult:
    """Wulff scalar and stable/unstable Miller index raw values for a bulk."""

    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a standalone dictionary ready to be saved directly to Parquet or JSON."""

        return dict(self.values)

    @property
    def wulff_ok(self) -> bool:
        """Return True if the Wulff construction has been made."""

        return bool(self.values["wulff_ok"])

    @property
    def fail_reason(self) -> str | None:
        """Return the reason failure if any, otherwise None."""

        return self.values["fail_reason"]


def representative_order_key(
    *,
    gamma: float,
    t_idx: int,
    surface_id: str,
) -> tuple[float, int, str]:
    """Generate a sorting key for selecting a representative termination within the same Miller index.

    Parameters
    ----------
    gamma
        The surface energy of that termination. Negative values are kept as is.
    t_idx
        ARCAS termination number. When γ is identical, the side that appears first is
        designated.
    surface_id
        Last crystal component to account for potential overlap up to the same ``t_idx``.

    Behavior
    --------
    This key represents the termination with the smallest index in Miller notation. The sorting
    key is fixed as a function because the selection of representative is required in both
    `surface_ranking` (L4) and `bulk_wulff` (L5), and if the two choose slightly different
    terminations, the database would return different answers to the same query.

    Returns
    -------
    Tuple of (γ, t_idx, surface_id). Passed directly to min() or sorted().
    """

    return (float(gamma), int(t_idx), str(surface_id))


def select_representative(facets: Sequence["FacetEnergy"]) -> "FacetEnergy":
    """Select one representative termination from a list of Miller indices.

    Parameters
    ----------
    facets
        A list of :class:`FacetEnergy` objects belonging to the same Miller indices. Must not be
        empty.

    Returns
    -------
    The representative_order_key corresponds to the smallest :class:`FacetEnergy`.
    """

    if not facets:
        raise ValueError("select_representative requires at least one facet")
    return min(
        facets,
        key=lambda facet: representative_order_key(
            gamma=facet.gamma,
            t_idx=facet.t_idx,
            surface_id=facet.surface_id,
        ),
    )


def flatten_by_miller(wulff_values: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Expand the list columns of a ``bulk_wulff`` row into a mapping keyed by Miller indices.

    Parameters
    ----------
    wulff_values
        :meth:`WulffResult.to_dict` returns either a result or a single row read from the
        ``bulk_wulff`` stage.

    Behavior
    --------
    The Wulff result has one row per bulk and lists Miller indices in a list column; however,
    most users prefer to see one surface row at a time, so here we convert it into a flat format
    with Miller strings like "(1,0,0)" as keys.

    The ``stable`` group consists of Miller indices appearing on the Wulff surface, while
    ``unstable`` contains those not appearing. Area is non-zero only in the ``stable`` group and
    is zero in ``unstable``.

    Neighbor hull for ``unstable`` facets (equal to ``gamma_hull``)
    ---------------------------------------------------------------
    Faces that do not appear in the Wulff construction are those whose removal does not alter
    the polyhedron, as the convex hull is fully determined by neighboring faces. This is an
    exact identity, not an approximation (verified in legacy DB_v5 off-wulff data of 332,447
    entries with a maximum difference of 0.0). Thus, for unstable cases, the convex hull is not
    recomputed; instead, the gamma_hull is directly copied in—incurs zero cost.

    Previously, `unstable_gamma_hull_neighbors` was not stored at all and was created on the fly
    here. Then consumers reading the stage had to infer the identity of the column themselves
    because it appeared empty. **Pre-filling it allows reading just one column without
    distinguishing stable/unstable** (2026-08-10).

    Returns
    -------
    {miller: {is_miller_on_wulff, gamma_min_in_miller, gamma_hull_in_miller,
    gamma_hull_neighbors_in_miller, wulff_area_ratio_in_miller}}. If wulff_ok=False, an empty
    dictionary.
    """

    output: dict[str, dict[str, Any]] = {}
    for group in ("stable", "unstable"):
        millers = wulff_values.get(f"{group}_miller") or []
        gammas = wulff_values.get(f"{group}_gamma") or []
        hulls = wulff_values.get(f"{group}_gamma_hull") or []
        is_stable = group == "stable"
        areas = (wulff_values.get("stable_area") or []) if is_stable else []
        neighbors = wulff_values.get(f"{group}_gamma_hull_neighbors") or []
        for index, miller in enumerate(millers):
            hull = float(hulls[index])
            neighbor = neighbors[index] if index < len(neighbors) else None
            if neighbor is None and not is_stable:
                # Revert for old calculations without heat. Identity, so values are equal.
                neighbor = hull
            neighbor = None if neighbor is None else float(neighbor)
            output[str(miller)] = {
                "is_miller_on_wulff": is_stable,
                "gamma_min_in_miller": float(gammas[index]),
                "gamma_hull_in_miller": hull,
                "gamma_hull_neighbors_in_miller": neighbor,
                "wulff_area_ratio_in_miller": (
                    float(areas[index]) if index < len(areas) else 0.0
                ),
            }
    return output


def surface_hull_distances(
    *,
    gamma: Any,
    gamma_min_in_miller: Any,
    gamma_hull_neighbors: Any,
) -> tuple[Any, Any, Any]:
    """Compute the distance of γ from the Wulff hull by dividing it into two terms.

    Parameters
    ----------
    gamma
        The surface energy of this termination (J/m²). Accepts both scalar and array inputs.
    gamma_min_in_miller
        The smallest γ among the same Miller indices, i.e., the representative value of that
        Miller index.
    gamma_hull_neighbors
        When the Wulff construction is rebuilt using only the remaining faces excluding this
        Miller index, the distance by which the resulting polyhedron extends in this Miller
        direction; for Miller indices not present in the Wulff construction, the hull is
        complete, so `gamma_hull_in_miller` can be directly used.

    Behavior
    --------
    Divides the distance into two parts based on **where the loss occurred**. Both terms are
    non-negative, and their sum is zero only when both are zero.

    ```text
    gah_termination = gamma - gamma_min_in_miller
        Energy penalty relative to the best termination of this orientation.
        Zero for the best termination.

    gah_miller = max(0, gamma_min_in_miller - gamma_hull_neighbors)
        Reduction in γ needed for this orientation to appear on the Wulff shape.
        Zero if its plane already cuts into the polyhedron formed by its neighbors.

    gamma_above_hull = gah_termination + gah_miller
        Zero for the best termination of an orientation on the Wulff shape.
    ```

    The reason for using ``max(0, ·)`` in ``gah_miller`` is to avoid assigning adsorbates to
    already-present facets; penalties for absent facets are handled by this term, while
    termination-related penalties are managed by ``gah_termination``, ensuring no overlap.

    Miller indices that do not appear in the Wulff construction correspond to facets whose
    removal does not alter the polyhedron, as ``gamma_hull_neighbors`` remains equal to the full
    hull, which by definition is smaller than ``gamma_min_in_miller``; thus, ``gah_miller``
    automatically captures this difference. ``unstable_gamma_hull_neighbors`` therefore copies
    the convex hull without recomputing it (2026-08-10), being an identity rather than a
    computation with zero cost, and consumers reading the stage directly can view it as a single
    column without distinguishing stable from unstable.

    Returns
    -------
    (gah_termination, gah_miller, gamma_above_hull). If NaN is present in the input, it is
    propagated unchanged, so facets that cannot form a neighboring Wulff structure will have the
    latter two values set to NaN.

    Notes
    -----
    No tolerance is used here; exact values without rounding are returned, and tolerance is
    applied at judgment steps such as in :func:`is_surface_on_wulff`.
    """

    gamma_array = np.asarray(gamma, dtype=float)
    minimum = np.asarray(gamma_min_in_miller, dtype=float)
    neighbors = np.asarray(gamma_hull_neighbors, dtype=float)

    termination = gamma_array - minimum
    miller = np.maximum(0.0, minimum - neighbors)
    return termination, miller, termination + miller


def is_surface_on_wulff(gamma_above_hull: Any, *, tolerance: float) -> Any:
    """Determine if the surface lies on the Wulff construction when gamma_above_hull is within the
    tolerance.

    Parameters
    ----------
    gamma_above_hull
        The third returned value of :func:`surface_hull_distances`. Accepts both scalars and
        arrays.
    tolerance
        ``on_wulff_tolerance_J_m2``. Absorbs floating-point noise in convex hull calculations.

    Behavior
    --------
    ``gamma_above_hull`` is theoretically greater than or equal to zero, and zero corresponds to
    a Wulff shape. However, due to noise introduced when unfolding the Wulff polyhedron into a
    convex hull, the actual value is a very small positive number rather than exactly zero.
    Thus, we check whether it is within a tolerance rather than being exactly zero.

    Returns
    -------
    bool or boolean array. If gamma_above_hull is NaN, a decision cannot be made, so it returns
    None (for an array, NaN entries become None in an object array).
    """

    values = np.asarray(gamma_above_hull, dtype=float)
    decided = values <= float(tolerance)
    unknown = np.isnan(values)
    if not unknown.any():
        return bool(decided) if values.ndim == 0 else decided
    if values.ndim == 0:
        return None
    output = np.empty(values.shape, dtype=object)
    output[:] = decided
    output[unknown] = None
    return output


def _cartesian_normal(lattice_matrix: np.ndarray, miller) -> np.ndarray:
    # Uses normal calculations from a structure package (to point to the same face as particle
    # cutting and Wulff plot)
    return miller_normal(miller, lattice_matrix)


def _gamma_hull(points: np.ndarray, lattice_matrix: np.ndarray, miller) -> float:
    normal = _cartesian_normal(lattice_matrix, miller)
    return float(np.max(points @ normal))


def _uses_r_trigonal_basis(
    spacegroup: int,
    conventional_cell: np.ndarray,
    config: WulffConfig,
) -> bool:
    if int(spacegroup) not in config.r_trigonal_spacegroups:
        return False
    lengths = np.linalg.norm(conventional_cell, axis=1)
    return abs(float(lengths[0] - lengths[2])) >= config.rhombohedral_length_tolerance_A


def _representatives(
    facets: Sequence[FacetEnergy], config: WulffConfig
) -> tuple[list[tuple[tuple[int, int, int], FacetEnergy, list[FacetEnergy]]], int]:
    """Select a representative termination and equivalent list for each Miller index, and count finite
    Miller numbers without γ.

    Place :func:`build_wulff_result` and :func:`wulff_geometry` under the same representative.
    """
    by_miller: dict[tuple[int, int, int], list[FacetEnergy]] = {}
    for facet in facets:
        by_miller.setdefault(tuple(int(v) for v in facet.miller), []).append(facet)

    representatives: list[
        tuple[tuple[int, int, int], FacetEnergy, list[FacetEnergy]]
    ] = []
    invalid_millers = 0
    for miller in sorted(by_miller):
        # Infinite γ values are not "wrong" but "not yet computed," so they are excluded from
        # the representative candidates. Negative or zero values are actual computed results and
        # are not filtered out and can serve as representatives.
        finite = [facet for facet in by_miller[miller] if np.isfinite(facet.gamma)]
        if not finite:
            invalid_millers += 1
            continue
        best = select_representative(finite)
        ties = [
            facet
            for facet in finite
            if facet.gamma - best.gamma <= config.tie_tolerance_J_m2
        ]
        ties.sort(
            key=lambda facet: representative_order_key(
                gamma=facet.gamma,
                t_idx=facet.t_idx,
                surface_id=facet.surface_id,
            )
        )
        representatives.append((miller, best, ties))
    return representatives, invalid_millers


def _wulff_basis(
    spacegroup: int,
    cell: np.ndarray,
    millers_conventional: Sequence[tuple[int, int, int]],
    config: WulffConfig,
) -> tuple[np.ndarray, list[tuple[int, int, int]]] | None:
    """Return the Wulff grid and its corresponding Miller indices.

    The R-trigonal crystal is converted to a primitive lattice. After transformation, if
    different Miller indices overlap, return None.
    """
    if _uses_r_trigonal_basis(spacegroup, cell, config):
        lattice_matrix = config.transformation_matrix @ cell
        millers_wulff = [
            transform_miller_index(config.transformation_matrix, miller)
            for miller in millers_conventional
        ]
        if len(set(millers_wulff)) != len(millers_wulff):
            return None
        return lattice_matrix, millers_wulff
    return cell, list(millers_conventional)


def _failure_result(
    *,
    bulk_id: str,
    spacegroup: int,
    reason: str,
    n_millers: int,
    n_millers_invalid: int,
    gamma_min: float | None,
    is_negative_gamma_in_bulk: bool,
) -> WulffResult:
    """Create a row to store the fact that the Wulff construction failed.

    Parameters
    ----------
    reason
        One of the ``FAIL_*`` constants at the top of this module.
    n_millers
        The chosen Miller index.
    n_millers_invalid
        Finite γ with no Miller indices present.
    gamma_min
        The minimum value of representative γ. None if unknown. Leaving it unchanged allows
        checking how negative it is by inspecting the database upon failure.
    is_negative_gamma_in_bulk
        Whether this bulk has any facet with γ < 0, recording observational facts without
        judging causes.

    Behavior
    --------
    scalar is None, and lists for Miller indices are filled with empty lists; empty lists are
    used so consumers can directly read the length, such as len(row.stable_miller).
    """

    values: dict[str, Any] = {
        "bulk_id": bulk_id,
        "spacegroup": int(spacegroup),
        "wulff_ok": False,
        "fail_reason": reason,
        "is_negative_gamma_in_bulk": bool(is_negative_gamma_in_bulk),
        "n_millers": int(n_millers),
        "n_millers_invalid": int(n_millers_invalid),
        "n_stable": 0,
        "gamma_min": None if gamma_min is None else float(gamma_min),
        "gamma_cutoff": None,
        "weighted_gamma": None,
        "wulff_volume": None,
        "wulff_surface_area": None,
        "effective_radius": None,
        "shape_factor": None,
        "anisotropy": None,
        "wulff_metastable_volume_ratio": None,
    }
    for group in ("stable", "unstable"):
        for column in (
            "miller",
            "gamma",
            "gamma_hull",
            "term_idx",
            "shift",
            "surface_id",
        ):
            values[f"{group}_{column}"] = []
    values["stable_area"] = []
    values["stable_gamma_hull_neighbors"] = []
    values["unstable_gamma_hull_neighbors"] = []
    return WulffResult(values)


def build_wulff_result(
    *,
    bulk_id: str,
    spacegroup: int,
    conventional_cell: np.ndarray,
    facets: Sequence[FacetEnergy],
    config: WulffConfig,
) -> WulffResult:
    """Create Miller indices and Wulff raw columns for all terminations γ.

    Parameters
    ----------
    bulk_id / spacegroup / conventional_cell
        Construct a Wulff shape from the bulk identity and conventional cell matrix.
    facets
        All Miller × termination γ of the bulk.
    config
        Miller index transformation and numerical post-processing settings.

    Returns
    -------
    :class:`WulffResult` – If Wulff construction fails, returns a result containing
    ``wulff_ok=False`` and ``fail_reason`` instead of raising an exception; either outcome can
    be directly saved to the ``bulk_wulff`` stage.

    Raises
    ------
    Raises a ValueError if facets is empty or conventional_cell is not a finite 3x3, indicating
    a malformed call rather than analysis results.
    """

    cell = np.asarray(conventional_cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("conventional_cell must be a finite 3x3 matrix")
    if not facets:
        raise ValueError("at least one FacetEnergy is required")

    representatives, invalid_millers = _representatives(facets, config)

    if not representatives:
        return _failure_result(
            bulk_id=bulk_id,
            spacegroup=spacegroup,
            reason=FAIL_NO_FINITE_GAMMA,
            n_millers=0,
            n_millers_invalid=invalid_millers,
            gamma_min=None,
            is_negative_gamma_in_bulk=False,
        )

    gammas = np.asarray(
        [best.gamma for _miller, best, _ties in representatives], dtype=float
    )
    # The representative corresponds to the minimum of Miller indices, so checking only the
    # representative is equivalent to checking the entire γ.
    gamma_min = float(gammas.min())
    has_negative_gamma = gamma_min < 0.0

    def _fail(reason: str) -> WulffResult:
        return _failure_result(
            bulk_id=bulk_id,
            spacegroup=spacegroup,
            reason=reason,
            n_millers=len(representatives),
            n_millers_invalid=invalid_millers,
            gamma_min=gamma_min,
            is_negative_gamma_in_bulk=has_negative_gamma,
        )

    if has_negative_gamma:
        # γ < 0 is not possible in 3D equilibrium crystals. The reason is not discussed here.
        return _fail(FAIL_NEGATIVE_GAMMA)
    if gamma_min == 0.0:
        # If γ=0, the crystal radius in that direction becomes 0, causing the WulffShape to
        # generate a NaN vertex.
        return _fail(FAIL_ZERO_GAMMA)

    millers_conventional = [item[0] for item in representatives]
    basis = _wulff_basis(spacegroup, cell, millers_conventional, config)
    if basis is None:
        return _fail(FAIL_PRIM_HKL_COLLISION)
    lattice_matrix, millers_wulff = basis

    lattice = Lattice(lattice_matrix)
    try:
        shape = WulffShape(
            lattice,
            millers_wulff,
            gammas.tolist(),
            symprec=config.reciprocal_symmetry_symprec,
        )
        fractions = {
            tuple(miller): float(value)
            for miller, value in shape.area_fraction_dict.items()
        }
        points = np.asarray(shape.wulff_pt_list, dtype=float)
        volume = float(shape.volume)
        surface_area = float(shape.surface_area)
        weighted_gamma = float(shape.weighted_surface_energy)
        effective_radius = float(shape.effective_radius)
        shape_factor = float(shape.shape_factor)
        anisotropy = float(shape.anisotropy)
    except Exception as exc:
        return _fail(f"{FAIL_WULFF_ERROR_PREFIX}{type(exc).__name__}")

    areas = np.asarray(
        [fractions.get(tuple(miller), 0.0) for miller in millers_wulff], dtype=float
    )
    if (
        not config.area_fraction_sum_min
        <= float(areas.sum())
        <= config.area_fraction_sum_max
        or volume <= 0.0
        or weighted_gamma <= 0.0
    ):
        return _fail(FAIL_POST_GUARD)
    gamma_hulls = np.asarray(
        [_gamma_hull(points, lattice_matrix, miller) for miller in millers_wulff]
    )
    stable = areas > config.stable_area_fraction_tolerance
    if not np.any(stable):
        return _fail(FAIL_POST_GUARD)

    neighbor_hulls: dict[int, float] = {}
    for index in np.flatnonzero(stable):
        keep = [i for i in range(len(millers_wulff)) if i != index]
        try:
            neighbor_shape = WulffShape(
                lattice,
                [millers_wulff[i] for i in keep],
                [float(gammas[i]) for i in keep],
                symprec=config.reciprocal_symmetry_symprec,
            )
            neighbor_hulls[index] = _gamma_hull(
                np.asarray(neighbor_shape.wulff_pt_list, dtype=float),
                lattice_matrix,
                millers_wulff[index],
            )
        except Exception:
            # If the Wulff construction without this facet is impossible, the "distance to
            # neighbors" is undefined. Setting it to ``inf`` would corrupt downstream gah_miller
            # to -inf, so we set it to NaN (=parquet null) to avoid interpreting "unknown" as
            # "infinite stability".
            neighbor_hulls[index] = math.nan

    values: dict[str, Any] = {
        "bulk_id": bulk_id,
        "spacegroup": int(spacegroup),
        "wulff_ok": True,
        "fail_reason": None,
        # Success means γ < 0 is absent, hence always False. We still leave the column empty to
        # allow consumers to determine success/failure based on just this one column.
        "is_negative_gamma_in_bulk": False,
        "n_millers": len(representatives),
        "n_millers_invalid": invalid_millers,
        "n_stable": int(np.count_nonzero(stable)),
        "gamma_min": gamma_min,
        "gamma_cutoff": float(gammas[stable].max()),
        "weighted_gamma": weighted_gamma,
        "wulff_volume": volume,
        "wulff_surface_area": surface_area,
        "effective_radius": effective_radius,
        "shape_factor": shape_factor,
        "anisotropy": anisotropy,
        "wulff_metastable_volume_ratio": float(
            volume / (4.0 / 3.0 * np.pi * float(gammas[stable].max()) ** 3)
        ),
    }
    for group, mask in (("stable", stable), ("unstable", ~stable)):
        indices = np.flatnonzero(mask)
        indices = indices[np.argsort(gammas[indices], kind="stable")]
        values[f"{group}_miller"] = [
            miller_text(millers_conventional[i]) for i in indices
        ]
        values[f"{group}_gamma"] = [float(gammas[i]) for i in indices]
        values[f"{group}_gamma_hull"] = [float(gamma_hulls[i]) for i in indices]
        values[f"{group}_term_idx"] = [
            [facet.t_idx for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_shift"] = [
            [facet.shift for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_surface_id"] = [
            [facet.surface_id for facet in representatives[i][2]] for i in indices
        ]
        if group == "stable":
            values["stable_area"] = [float(areas[i]) for i in indices]
            values["stable_gamma_hull_neighbors"] = [
                float(neighbor_hulls[i]) for i in indices
            ]
        else:
            # Faces that do not appear do not change the polyhedron, so neighbor hull == full
            # hull; this is an identity, not a computation—`neighbor_hulls` is filled only for
            # stable indices, and computing unstable faces would require recomputing the Wulff
            # construction for each face, which is expensive.
            values["unstable_gamma_hull_neighbors"] = list(
                values["unstable_gamma_hull"]
            )
    return WulffResult(values)


@dataclass(frozen=True, slots=True)
class WulffFacet:
    """A Wulff facet, each symmetry-equivalent facet being a distinct face.

    Attributes
    ----------
    family_index
        The Miller family number that this facet belongs to in :attr:`WulffGeometry.families`.
    miller
        The Miller indices of this facet (based on the Wulff construction lattice, considering
        symmetry-equivalent facets).
    gamma
        This facet's γ (J/m²) is equivalent to the representative γ of the family.
    normal
        (3,) Outer unit normal vector (orthogonal coordinates).
    vertices
        A (k, 3) vertex; a convex polygon sorted counterclockwise when viewed from outside.
    """

    family_index: int
    miller: tuple[int, int, int]
    gamma: float
    normal: np.ndarray
    vertices: np.ndarray


@dataclass(frozen=True, slots=True)
class WulffGeometry:
    """A Wulff polyhedron geometry for drawing.

    The coordinates are proportional to γ (as in Wulff theorem: h_i ∝ γ_i) and do not represent
    actual particle sizes.

    Attributes
    ----------
    facets
        Facets with non-zero area.
    families
        Miller family (in order including representative γ) based on the conventional cell.
    family_gamma
        Representative γ (J/m²) for each family.
    area_fractions
        Area ratio per family (0 means not included in Wulff shape).
    conventional_cell
        (3, 3) conventional lattice rows (Å). Used to convert the viewing direction [uvw] to
        orthogonal coordinates.
    """

    facets: tuple[WulffFacet, ...]
    families: tuple[tuple[int, int, int], ...]
    family_gamma: tuple[float, ...]
    area_fractions: tuple[float, ...]
    conventional_cell: np.ndarray

    def direction(self, uvw) -> np.ndarray:
        """Return the orthogonal coordinate unit vectors in the conventional lattice direction [uvw]."""
        vector = np.asarray(uvw, dtype=float) @ np.asarray(self.conventional_cell)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("direction [uvw] must not be zero")
        return vector / norm


def _ordered_polygon(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Collect the points on the face without duplication and sort them counterclockwise based on the
    normal vector.

    pymatgen retrieves the triangle vertices of a facet directly from the same list of points
    (`wulff_pt_list`), so identical vertices are equivalent bit-wise; thus, it only combines
    values that are exactly the same with zero tolerance.
    """
    vertices = np.unique(points, axis=0)
    center = vertices.mean(axis=0)
    axis_u = vertices[0] - center
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    angles = np.arctan2((vertices - center) @ axis_v, (vertices - center) @ axis_u)
    return vertices[np.argsort(angles)]


def _equivalent_miller(
    normal: np.ndarray, lattice_matrix: np.ndarray, family: tuple[int, int, int]
) -> tuple[int, int, int]:
    """Return the lattice Miller indices corresponding to the face normal.

    The normal vector n ∝ (hkl)·B (where B is the reciprocal lattice vector) implies that (hkl)
    ∝ n·Aᵀ (where A is the direct lattice vector). For symmetric equivalent planes, which have
    at least a non-zero absolute value in the family, the value is scaled to integers. If the
    result does not become integer (due to numerical errors), the family indices are retained as
    is.
    """
    vector = np.asarray(normal, dtype=float) @ np.asarray(lattice_matrix, dtype=float).T
    nonzero = np.abs(vector[np.abs(vector) > 1e-8 * np.abs(vector).max()])
    scale = min(abs(v) for v in family if v) / float(nonzero.min())
    candidate = vector * scale
    rounded = np.rint(candidate)
    if np.allclose(candidate, rounded, atol=1e-6):
        return tuple(int(v) for v in rounded)
    return tuple(int(v) for v in family)


def wulff_geometry(
    *,
    spacegroup: int,
    conventional_cell,
    facets: Sequence[FacetEnergy] | Mapping[Any, float],
    config: WulffConfig,
) -> WulffGeometry:
    """Construct a Wulff polyhedron using representative γ values and return facet polygons.

    Parameters
    ----------
    spacegroup, conventional_cell
        Construct a Wulff shape given the space group number of the bulk and the conventional
        lattice (in Å).
    facets
        Either a list of :class:`FacetEnergy` objects (with representative terminations selected
        according to the same rule), or a ``{(h, k, l): γ}`` mapping (when representative γ
        values are provided directly).
    config
        Wulff construction (R-trigonal transformation, symmetry tolerance, equality
        determination).

    Returns
    -------
    :class:`WulffGeometry`. Families with zero area have no facet and remain zero in
    ``area_fractions``.

    Raises
    ------
    Inputs rejected by :func:`build_wulff_result` when ``wulff_ok=False`` (γ ≤ 0, no finite γ,
    R-trigonal Miller index conflict, pymatgen exception) cannot generate a plot and thus raise
    a ``ValueError``.
    """
    cell = np.asarray(conventional_cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("conventional_cell must be a finite 3x3 matrix")
    if isinstance(facets, Mapping):
        facets = [
            FacetEnergy(
                miller=tuple(int(v) for v in miller),
                t_idx=1,
                shift=0.0,
                surface_id=f"user:{miller}",
                gamma=float(gamma),
            )
            for miller, gamma in facets.items()
        ]
    representatives, _ = _representatives(facets, config)
    if not representatives:
        raise ValueError(FAIL_NO_FINITE_GAMMA)
    gammas = [float(best.gamma) for _miller, best, _ties in representatives]
    if min(gammas) <= 0.0:
        raise ValueError(FAIL_NEGATIVE_GAMMA if min(gammas) < 0 else FAIL_ZERO_GAMMA)
    families = [miller for miller, _best, _ties in representatives]
    basis = _wulff_basis(spacegroup, cell, families, config)
    if basis is None:
        raise ValueError(FAIL_PRIM_HKL_COLLISION)
    lattice_matrix, millers_wulff = basis
    try:
        shape = WulffShape(
            Lattice(lattice_matrix),
            millers_wulff,
            gammas,
            symprec=config.reciprocal_symmetry_symprec,
        )
    except Exception as exc:
        raise ValueError(f"{FAIL_WULFF_ERROR_PREFIX}{type(exc).__name__}") from exc
    fractions = {
        tuple(miller): float(value)
        for miller, value in shape.area_fraction_dict.items()
    }
    result = []
    for facet in shape.facets:
        points = [point for triangle in facet.points for point in triangle]
        if len(points) < 3:
            continue
        normal = np.asarray(facet.normal, dtype=float)
        normal /= np.linalg.norm(normal)
        vertices = _ordered_polygon(np.asarray(points, dtype=float), normal)
        if len(vertices) < 3:
            continue
        result.append(
            WulffFacet(
                family_index=int(facet.index),
                # pymatgen's facet.miller is the family representative index, so equivalent face
                # indices are derived from the normal vector.
                miller=_equivalent_miller(
                    normal, lattice_matrix, millers_wulff[int(facet.index)]
                ),
                gamma=float(facet.e_surf),
                normal=normal,
                vertices=vertices,
            )
        )
    return WulffGeometry(
        facets=tuple(result),
        families=tuple(families),
        family_gamma=tuple(gammas),
        area_fractions=tuple(fractions.get(tuple(m), 0.0) for m in millers_wulff),
        conventional_cell=cell,
    )
