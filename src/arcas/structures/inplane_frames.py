"""2D lattice reduction, direction interpretation, minimum image distance, and rotation functions
for in-plane (xy) geometric operations.

This module consolidates the standard orientation for flake shapes, axis alignment and distance
calculation for add-ons, and supercell search for compatible configurations, preventing
redundant implementation across different modules.

Specifying the orientation
--------------------------
| Value | Meaning |
| --- | --- |
| ``"a"``, ``"b"`` | xy component of vector a or b in ``frame_cell`` |
| ``"shortest"`` | Shortest in-plane lattice vector spanned by a and b of ``frame_cell``, favoring +x in a tie |
| Three integers ``(u, v, w)`` | xy projection of crystal direction ``[uvw]`` in the working conventional cell |
| Two real numbers ``(x, y)`` | Cartesian xy direction in the structure frame |
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from arcas.structures.equivalence import gauss_reduce_2d

DirectionSpec = Union[str, Sequence[float]]

#: Numerical zero check (Å or dimensionless). Not a physical tolerance but for floating-point
#: comparison.
NUMERIC_EPS = 1e-9


# 2D lattice
def reduced_basis(cell2d: np.ndarray) -> np.ndarray:
    """Return a right-handed basis ``(2, 2)`` obtained by Lagrange–Gauss reduction of the 2D lattice
    basis.

    Uses :func:`arcas.structures.equivalence.gauss_reduce_2d` (which always terminates due to a
    repetition limit) to align the direction with the original basis vectors.
    """

    basis = gauss_reduce_2d(np.asarray(cell2d, dtype=float)[:, :2])
    if basis[0, 0] * basis[1, 1] - basis[0, 1] * basis[1, 0] < 0.0:
        basis[1] = -basis[1]
    return basis


def pick_shortest(candidates: Sequence[np.ndarray]) -> np.ndarray:
    """Choose the shortest non-zero vector from the candidate vectors (and their opposite directions)
    according to a rule independent of the lattice orientation.

    Input: a list of xy or xyz vectors. The input must contain the shortest basis vectors of the
    lattice (e.g., b₀, b₁, and b₀ ± b₁ are sufficient). Output: a normalized vector. A non-zero
    candidate is not found then a ValueError is raised.

    Rules
    -----
    1. The shortest vectors S (including ±).
    2. The smallest angle to the next vector in counterclockwise direction within S; a rule
       independent of lattice orientation, selecting the corresponding vector (connected by
       lattice symmetry) regardless of how the 2D lattice is rotated, preventing the selection
       of mirror-side vectors in rhombic lattices (e.g., bcc(110), 70.5°) where two shortest
       vectors are not rotationally connected.
    3. Even so, among multiple ones (those connected by lattice symmetry), prioritize the one
       forming the smallest angle with +x (within 180° periodicity), then the one with the
       largest x, y values.

    Flake orientation, particle contact face frame, direction specification uses `"shortest"`
    rule together.
    """

    pool = [
        np.asarray(v, dtype=float)
        for v in candidates
        if np.linalg.norm(v) > NUMERIC_EPS
    ]
    if not pool:
        raise ValueError("no non-zero candidate vector")
    pool = pool + [-v for v in pool]
    lengths = np.array([np.linalg.norm(v) for v in pool])
    shortest = [
        v
        for v, length in zip(pool, lengths, strict=True)
        if length < lengths.min() + 1e-6
    ]
    angles = np.array([angle_deg(v) for v in shortest])
    gaps = []
    for angle in angles:
        turn = (angles - angle) % 360.0
        turn = turn[turn > 1e-6]
        gaps.append(float(turn.min()) if len(turn) else 360.0)
    gaps = np.array(gaps)
    chosen = [
        v for v, gap in zip(shortest, gaps, strict=True) if gap < gaps.min() + 1e-6
    ]
    return min(
        chosen,
        key=lambda v: (abs(((angle_deg(v) + 90.0) % 180.0) - 90.0), -v[0], -v[1]),
    )


def shortest_vector(cell2d: np.ndarray) -> np.ndarray:
    """Return the shortest non-zero vector of a 2D lattice according to the :func:`pick_shortest` rule."""

    basis = reduced_basis(cell2d)
    return pick_shortest([basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1]])


def minimum_image_xy(delta: np.ndarray, cell2d: np.ndarray) -> np.ndarray:
    """Reduce the in-plane displacement `delta(..., 2)` to the smallest image (shrunk basis +
    fractional wrap + neighbor 9-cell comparison).

    After folding fractional coordinates from the reduced basis into the range [−½, ½) and
    comparing with neighbors ±1 cell, the minimum image is guaranteed for any 2D lattice,
    including atoms in tilted cells or far outside the cell.
    """

    basis = reduced_basis(cell2d)
    inverse = np.linalg.inv(basis)
    delta = np.asarray(delta, dtype=float)
    frac = delta @ inverse
    frac = frac - np.round(frac)
    wrapped = frac @ basis
    best = wrapped.copy()
    best_norm = np.linalg.norm(best, axis=-1)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == j == 0:
                continue
            trial = wrapped + i * basis[0] + j * basis[1]
            norm = np.linalg.norm(trial, axis=-1)
            better = norm < best_norm
            best[better] = trial[better]
            best_norm = np.where(better, norm, best_norm)
    return best


# Direction
def check_direction_spec(spec: DirectionSpec) -> str | tuple[float, ...]:
    """Return the direction specification in string or tuple format for storage.

    The format follows the module docstring style.
    :class:`~arcas.structures.heterostructure.Placement` is constructed using
    :func:`resolve_inplane_direction`, which is the sole function used to validate it during
    interpretation.

    Error: unknown string, vector of length not 2 or 3, zero vector, finite value, or
    non-integer ``[u, v, w]`` raises ``ValueError``.
    """

    if isinstance(spec, str):
        if spec not in ("a", "b", "shortest"):
            raise ValueError(
                f"unknown direction {spec!r}; use 'a', 'b', 'shortest', [u, v, w] or (x, y)"
            )
        return spec
    values = np.asarray(spec, dtype=float)
    if (
        values.shape not in ((2,), (3,))
        or not np.all(np.isfinite(values))
        or not np.any(values)
    ):
        raise ValueError(
            "direction must be 'a', 'b', 'shortest', a non-zero finite (x, y) or [u, v, w]"
        )
    if values.shape == (3,) and not np.allclose(values, np.round(values)):
        raise ValueError("a [uvw] direction needs three integers")
    return tuple(spec)


def resolve_inplane_direction(
    spec: DirectionSpec,
    *,
    frame_cell: np.ndarray | None,
    conventional_cell: np.ndarray | None,
) -> np.ndarray:
    """Convert direction to xy unit vector.

    Parameters
    ----------
    spec
        Module docstring format.
    frame_cell
        Cell in structural coordinates with axes a, b (, …); requires "a", "b", "shortest".
    conventional_cell
        row = conventional a, b, c (structure coordinate system). Required for ``[uvw]``.

    Returns
    -------
    A length-1 (2,) vector.

    Raises
    ------
    Raises a ValueError if the cell is missing or if the xy projection is close to zero
    (indicating the facet normal is parallel to the projection).
    """

    check_direction_spec(spec)
    if isinstance(spec, str):
        if frame_cell is None:
            raise ValueError(f"direction {spec!r} needs the structure frame cell")
        cell = np.asarray(frame_cell, dtype=float)
        if spec == "shortest":
            vector = shortest_vector(cell[:2, :2])
        else:
            vector = cell[0 if spec == "a" else 1, :2]
    else:
        values = np.asarray(spec, dtype=float)
        if values.shape == (3,):
            if conventional_cell is None:
                raise ValueError(
                    "a [uvw] direction needs the conventional cell; pass the OrientedBulk "
                    "(oriented_bulk / substrate_oriented_bulk) or use an (x, y) vector"
                )
            vector = (values @ np.asarray(conventional_cell, dtype=float))[:2]
        else:
            vector = values
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        raise ValueError(f"direction {spec!r} has no in-plane component")
    return vector / norm


def angle_deg(vector: np.ndarray) -> float:
    """Return the counterclockwise angle (°) of the xy vector based on the +x axis."""

    return float(np.degrees(np.arctan2(vector[1], vector[0])))


def rotation_matrix_z(degrees: float) -> np.ndarray:
    """Rotate the z-axis circumference counterclockwise by the (3, 3) matrix."""

    t = np.radians(degrees)
    return np.array(
        [[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]]
    )


def rotation_matrix_2d(degrees: float) -> np.ndarray:
    """Return a 2D counterclockwise rotation matrix ((2, 2))."""

    return rotation_matrix_z(degrees)[:2, :2]


def rotational_order(
    positions: np.ndarray,
    numbers: np.ndarray,
    axis_xy: Sequence[float],
    *,
    tolerance_A: float,
    cell2d: np.ndarray | None = None,
    orders: Sequence[int] = (6, 4, 3, 2),
) -> int:
    """Return the highest rotational symmetry order of the atomic cluster around the z-axis passing
    through axis_xy (1 if no symmetry exists).

    Parameters
    ----------
    positions, numbers
        Atomic positions (Å) and atomic numbers. Only checks for overlap between atoms of the
        same element.
    axis_xy
        Rotation axis xy (Å). The atom position is not required (e.g., hollow site).
    tolerance_A
        A rotated atom is considered symmetric if it overlaps with an atom of the same element
        within a certain distance.
    cell2d
        Measures distance within the surface periodic structure (slab) using the minimum image
        convention. If None, it indicates a finite structure (flake).
    """

    positions = np.asarray(positions, dtype=float)
    numbers = np.asarray(numbers)
    pivot = np.r_[np.asarray(axis_xy, dtype=float), 0.0]
    for order in orders:
        rotated = (positions - pivot) @ rotation_matrix_z(360.0 / order).T + pivot
        symmetric = True
        for z in np.unique(numbers):
            mine = positions[numbers == z]
            for start in range(0, int(np.sum(numbers == z)), 512):
                moved = rotated[numbers == z][start : start + 512]
                delta = moved[:, None, :] - mine[None, :, :]
                if cell2d is not None:
                    delta[..., :2] = minimum_image_xy(delta[..., :2], cell2d)
                if np.any(np.linalg.norm(delta, axis=2).min(axis=1) > tolerance_A):
                    symmetric = False
                    break
            if not symmetric:
                break
        if symmetric:
            return int(order)
    return 1
