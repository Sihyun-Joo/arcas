"""Calculates the minimum surface-normal displacement of adsorbates using covalent radius."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from scipy.optimize import fsolve

from arcas.adsorption.adsorption_config import PlacementConfig


class NoCollisionCandidateError(ValueError):
    """Raised when no adsorbate–slab pair can make contact by moving along the surface normal."""


class CollisionSolverError(RuntimeError):
    """Error when fsolve fails to stably solve for the contact height of candidate atom pairs."""


@dataclass(frozen=True, slots=True)
class CollisionResult:
    """Collision avoidance calculation results.

    ``scaled_normal_A`` is the distance to translate the adsorbate along the unit normal
    direction. ``had_no_candidate_pairs`` is always ``False`` in successful results. When no
    candidates are available, ARCAS returns a :class:`NoCollisionCandidateError` instead of zero
    as in the legacy version, allowing the upper sampling layer to mark that site as failed.
    """

    scaled_normal_A: float
    had_no_candidate_pairs: bool


@dataclass(frozen=True, slots=True)
class _CollisionPair:
    """Adsorbate/slab atomic indices and target interatomic distances verified by fsolve."""

    adsorbate_index: int
    slab_index: int
    target_distance_A: float


def _project_to_surface_plane(
    positions: np.ndarray,
    unit_normal: np.ndarray,
) -> np.ndarray:
    """Project Cartesian points orthogonally onto the surface plane passing through the origin."""

    normal_components = positions @ unit_normal
    return positions - normal_components[:, np.newaxis] * unit_normal


def _covalent_radius(atomic_number: int) -> float:
    """Return a valid covalent radius in Å for a given atomic number from ASE."""

    radius = float(covalent_radii[int(atomic_number)])
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"no positive ASE covalent radius for Z={atomic_number}")
    return radius


def _candidate_pairs(
    adsorbate: Atoms,
    slab: Atoms,
    unit_normal: np.ndarray,
    interstitial_gap_A: float,
) -> list[_CollisionPair]:
    """Use in-plane distances to select pairs that could touch during motion along the surface normal."""

    ads_projected = _project_to_surface_plane(adsorbate.positions, unit_normal)
    slab_projected = _project_to_surface_plane(slab.positions, unit_normal)
    pairs: list[_CollisionPair] = []
    for ads_index, slab_index in product(range(len(adsorbate)), range(len(slab))):
        radii_sum = _covalent_radius(
            int(adsorbate.numbers[ads_index])
        ) + _covalent_radius(int(slab.numbers[slab_index]))
        target = radii_sum + interstitial_gap_A
        lateral_distance = float(
            np.linalg.norm(ads_projected[ads_index] - slab_projected[slab_index])
        )
        if lateral_distance <= target:
            pairs.append(
                _CollisionPair(
                    adsorbate_index=ads_index,
                    slab_index=slab_index,
                    target_distance_A=target,
                )
            )
    return pairs


def solve_scaled_normal(
    adsorbate_at_site: Atoms,
    slab_atoms: Atoms,
    site_xyz: np.ndarray | tuple[float, float, float],
    unit_normal: np.ndarray | tuple[float, float, float],
    *,
    config: PlacementConfig | None = None,
) -> CollisionResult:
    """Compute the minimum normal displacement of the adsorbate from the slab using the legacy method.

    Parameters
    ----------
    adsorbate_at_site
        Adsorbate or COM atom is already placed at the ``site_xyz`` in the ASE structure of the
        slab.
    slab_atoms
        ASE structure of the parent slab. The tag and coordinates of the input are unchanged.
    site_xyz
        The Cartesian coordinates of the adsorption site.
    unit_normal
        A surface normal of unit length pointing towards the vacuum side.
    config
        Options for interstitial gap and fsolve numerical solver.

    Behavior
    --------
    Move sites to the center of the cell to reduce the xy periodic boundary condition issue, and
    disable z PBC during calculation. Select only atom pairs whose face-projected circles may
    overlap, and solve for each pair's target contact height using ``scipy.optimize.fsolve``.
    The largest solution among all pairs must be used to ensure all atom pairs are
    simultaneously safe.

    Returns
    -------
    A :class:`CollisionResult` containing displacement distances in Å and candidate pair states.

    Raises
    ------
    Raises a :exc:`NoCollisionCandidateError` if no candidate pair is found, or a
    :exc:`CollisionSolverError` if fsolve fails to converge or does not provide an upper
    solution.
    """

    if not isinstance(adsorbate_at_site, Atoms) or not isinstance(slab_atoms, Atoms):
        raise TypeError("adsorbate_at_site and slab_atoms must be ase.Atoms")
    cfg = config or PlacementConfig.from_yaml()
    site = np.asarray(site_xyz, dtype=float)
    normal = np.asarray(unit_normal, dtype=float)
    if site.shape != (3,) or not np.isfinite(site).all():
        raise ValueError("site_xyz must contain three finite values")
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise ValueError("unit_normal must contain three finite values")
    normal_length = float(np.linalg.norm(normal))
    if normal_length <= cfg.unit_vector_tolerance:
        raise ValueError("surface normal has zero length")
    normal = normal / normal_length

    # The centralization process does not modify the original. Z-PBC is disabled to prevent
    # wrapping adsorbates on the vacuum side to the opposite slab image.
    centered_slab = slab_atoms.copy()
    centered_slab.set_pbc([True, True, False])
    cell_center = np.dot(np.asarray([0.5, 0.5, 0.5]), centered_slab.cell.array)
    translation = cell_center - site
    centered_slab.translate(translation)
    centered_slab.wrap()

    centered_adsorbate = adsorbate_at_site.copy()
    centered_adsorbate.set_pbc([True, True, False])
    centered_adsorbate.translate(translation)

    pairs = _candidate_pairs(
        centered_adsorbate,
        centered_slab,
        normal,
        cfg.interstitial_gap_A,
    )
    if not pairs:
        raise NoCollisionCandidateError(
            "no adsorbate-slab atom pair can intersect during surface-normal "
            "translation; refusing the legacy scaled_normal=0 fallback"
        )

    solutions: list[float] = []
    for pair in pairs:
        ads_position = centered_adsorbate.positions[pair.adsorbate_index]
        slab_position = centered_slab.positions[pair.slab_index]

        def distance_residual(scale: np.ndarray) -> np.ndarray:
            """Return the difference between the current atomic pair distance squared and the target distance
            squared.
            """

            moved_adsorbate = ads_position + float(scale[0]) * normal
            value = float(
                np.dot(slab_position - moved_adsorbate, slab_position - moved_adsorbate)
                - pair.target_distance_A**2
            )
            return np.asarray([value], dtype=float)

        initial_guess = pair.target_distance_A * cfg.fsolve_initial_guess_multiplier
        root, _info, ier, message = fsolve(
            distance_residual,
            np.asarray([initial_guess], dtype=float),
            full_output=True,
            xtol=cfg.fsolve_xtol,
            maxfev=cfg.fsolve_max_evaluations,
        )
        solution = float(root[0])
        if ier != 1 or not np.isfinite(solution):
            raise CollisionSolverError(
                "fsolve did not converge for adsorbate/slab pair "
                f"({pair.adsorbate_index}, {pair.slab_index}): {message}"
            )
        # Atom pairs already below the target distance at x=0, like deep subsurface atoms, may
        # have negative contact points; this does not indicate solver failure but means the pair
        # does not require additional upward displacement. Apply a zero lower bound only at the
        # final maximum.
        solutions.append(solution)

    return CollisionResult(
        scaled_normal_A=max(0.0, max(solutions)),
        had_no_candidate_pairs=False,
    )
