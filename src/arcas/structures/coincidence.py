"""Search and deformation distribution of coincidence supercells in two-plane lattices.

For each sublattice of the lower lattice (listed exhaustively in Hermite normal form) at a fixed
relative rotation angle, find the closest integer combination in the upper lattice and evaluate
the transformation F such that F·L = T.

- Shear: F = R·U (extreme decomposition) of the U eigenvalue − 1.
- Additional rotation: R's angle. The actual relative rotation between two lattices = specified
  rotation + additional rotation.
- Smaller deformation for the same area, ordered by smaller area (smallest supercell).
- :func:`list_coincidence_cells` returns all area–deformation Pareto candidates (only those
  where larger area corresponds to smaller deformation), while :func:`find_coincidence_cell`
  returns the first candidate (the smallest coincidence cell).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arcas.structures.inplane_frames import NUMERIC_EPS, reduced_basis


@dataclass(frozen=True)
class CoincidenceCell:
    """Constrained supercell search results.

    Attributes
    ----------
    substrate_matrix, overlayer_matrix
        Integer matrix (rows = supercell vectors) of the supercell with respect to the lower and
        upper unit cell.
    deformation
        Transform the top supercell to exactly overlap with the bottom supercell via a 2×2
        transformation in the lattice vector convention F·L = T.
    principal_strains
        F's surrounding shape (dimensionless).
    extra_rotation_deg
        The rotational component of F in degrees.
    area_A2
        Area of the below lattice supercell (Å²).
    """

    substrate_matrix: np.ndarray
    overlayer_matrix: np.ndarray
    deformation: np.ndarray
    principal_strains: np.ndarray
    extra_rotation_deg: float
    area_A2: float

    @property
    def max_abs_strain(self) -> float:
        """Return the maximum of the absolute values of the surroundings."""

        return float(np.abs(self.principal_strains).max())


def hnf_matrices(determinant: int):
    """Return the basis matrix in Hermite normal form with respect to the row basis, given as [[a, 0],
    [b, c]] where a·c = det and 0 ≤ b < a, representing all sublattices of determinant det.
    """

    for a in range(1, determinant + 1):
        if determinant % a:
            continue
        c = determinant // a
        for b in range(a):
            yield np.array([[a, 0], [b, c]])


def polar_parts(deformation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply the 2×2 transformation F = R·U, where R is the rotation and U is the symmetry stretch."""

    w, s, vt = np.linalg.svd(deformation)
    rotation = w @ vt
    stretch = vt.T @ np.diag(s) @ vt
    return rotation, stretch


def matrix_sqrt_2x2(matrix: np.ndarray) -> np.ndarray:
    """Compute the square root of the Gram matrix G such that G·G = F using the closed-form expression
    G = (F + s·I) / t, where s = √det F and t = √(tr F + 2s).

    Exact when det F > 0 and tr F + 2√det F > 0 (always satisfied for small deformations).
    """

    det = float(np.linalg.det(matrix))
    if det <= 0.0:
        raise ValueError("deformation must have a positive determinant")
    s = np.sqrt(det)
    t2 = float(np.trace(matrix)) + 2.0 * s
    if t2 <= 0.0:
        raise ValueError("deformation has no real principal square root")
    return (matrix + s * np.eye(2)) / np.sqrt(t2)


def _scan_by_area(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
):
    """Increase the partial lattice index (area) from 1 onward and, for each index, return the
    candidate with the smallest deformation within the limit.

    yield value: ``(best candidate within the index limit or None, the candidate with the
    smallest distortion among all considered so far)``. Two public functions share the same
    search logic (differing only in when to stop at the first candidate).
    """

    unit_area = abs(float(np.linalg.det(substrate2d)))
    inverse_over = np.linalg.inv(overlayer2d_rotated)
    inverse_sub = np.linalg.inv(substrate2d)
    least = None
    for determinant in range(1, int(max_area_A2 // unit_area) + 1):
        best = None
        for hnf in hnf_matrices(determinant):
            raw = hnf @ substrate2d
            reduced = reduced_basis(raw)
            # Modify the cell only when shrinking actually shortens it (keep the original good
            # basis, such as HNF basis, if not).
            if (
                np.linalg.norm(reduced, axis=1).max()
                < np.linalg.norm(raw, axis=1).max() - NUMERIC_EPS
            ):
                target = reduced
            else:
                target = raw
            over_matrix = np.rint(target @ inverse_over).astype(int)
            if round(float(np.linalg.det(over_matrix))) == 0:
                continue
            lattice = over_matrix @ overlayer2d_rotated
            if np.linalg.det(lattice) * np.linalg.det(target) <= 0.0:
                continue
            deformation = target.T @ np.linalg.inv(lattice.T)
            rotation, stretch = polar_parts(deformation)
            candidate = CoincidenceCell(
                substrate_matrix=np.rint(target @ inverse_sub).astype(int),
                overlayer_matrix=over_matrix,
                deformation=deformation,
                principal_strains=np.linalg.eigvalsh(stretch) - 1.0,
                extra_rotation_deg=float(
                    np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
                ),
                area_A2=float(abs(np.linalg.det(target))),
            )
            if least is None or candidate.max_abs_strain < least.max_abs_strain:
                least = candidate
            within = (
                candidate.max_abs_strain <= max_strain
                and abs(candidate.extra_rotation_deg) <= max_rotation_deg
            )
            if within and (
                best is None or candidate.max_abs_strain < best.max_abs_strain
            ):
                best = candidate
        yield best, least


def _no_cell_error(least: CoincidenceCell | None) -> ValueError:
    message = "no coincidence supercell within the limits"
    if least is not None:
        message += (
            f"; the least-strained candidate has {100 * least.max_abs_strain:.2f}% strain, "
            f"{least.extra_rotation_deg:.2f}° extra rotation and {least.area_A2:.1f} Å² area"
        )
    return ValueError(message)


def find_coincidence_cell(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
) -> CoincidenceCell:
    """Find the smallest supercell where the two facet lattices match at a fixed rotation angle.

    Parameters
    ----------
    substrate2d
        The following unit cell ((2, 2)) (rows = in-plane vectors, Å).
    overlayer2d_rotated
        The unit cell ``(2, 2)`` (already rotated by the specified rotation angle).
    max_area_A2, max_strain, max_rotation_deg
        Upper bound for search area, allowed surrounding shape, allowed additional rotation.

    Returns
    -------
    :class:`CoincidenceCell` is equivalent to the first candidate returned by
    :func:`list_coincidence_cells`.

    Raises
    ------
    Raises a ``ValueError`` if no candidates are available within the limit, indicating the
    least relaxed candidate.
    """

    least = None
    for best, least in _scan_by_area(
        substrate2d,
        overlayer2d_rotated,
        max_area_A2=max_area_A2,
        max_strain=max_strain,
        max_rotation_deg=max_rotation_deg,
    ):
        if best is not None:
            return best
    raise _no_cell_error(least)


def list_coincidence_cells(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
) -> list[CoincidenceCell]:
    """Find all area–deformation Pareto optimal candidates at a fixed rotation angle.

    Increase the surface area (Miller indices) and report the best candidate within the limit
    for each index, retaining only those with the smallest surrounding fraction compared to the
    previous candidate. Example: b = 8a/7 hexagonal lattice, with 3% tolerance, yields [7×7 =
    6×6 (2.08%), 8×8 = 7×7 (0%)].

    The input values and limits are the same as those of :func:`find_coincidence_cell`.

    Returns
    -------
    List of :class:`CoincidenceCell` ordered by area ascending (thus strain descending). The
    first element is the result of :func:`find_coincidence_cell`.

    Raises
    ------
    If no candidates are found within the limit, a :func:`find_coincidence_cell`-like ValueError
    is raised.

    Notes
    -----
    Each exponent considers all HNFs, causing the cost to grow with the area upper bound (number
    of HNFs for exponent n equals the sum of divisors of n).
    """

    front: list[CoincidenceCell] = []
    least = None
    for best, least in _scan_by_area(
        substrate2d,
        overlayer2d_rotated,
        max_area_A2=max_area_A2,
        max_strain=max_strain,
        max_rotation_deg=max_rotation_deg,
    ):
        if best is not None and (
            not front or best.max_abs_strain < front[-1].max_abs_strain - NUMERIC_EPS
        ):
            front.append(best)
    if not front:
        raise _no_cell_error(least)
    return front
