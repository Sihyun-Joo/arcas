"""Enumerates symmetrically inequivalent Miller indices in conventional standard bulk."""

from __future__ import annotations

import itertools
import math
from functools import reduce

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.structures.bulk import Bulk
from arcas.structures.symmetry import make_spacegroup_analyzer


def reduce_integer_vector(vector: tuple[int, ...]) -> tuple[int, ...]:
    """Return the shortest integer ratio of the integer vector divided by its greatest common divisor."""

    divisor = abs(reduce(math.gcd, vector))
    if divisor == 0:
        return vector
    return tuple(int(value // divisor) for value in vector)


def transform_miller_index(
    transformation: np.ndarray,
    miller: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Convert Miller indices to integer ratios according to the lattice transformation matrix.

    This function is defined in one place to share the same basis transformation between
    R-trigonal Miller enumeration and Wulff calculation.
    """

    matrix = np.asarray(transformation, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("Miller transformation must have shape (3, 3)")

    def least_common_multiple(first: int, second: int) -> int:
        return first * second // math.gcd(first, second)

    reciprocals = [
        int(round(1.0 / value))
        for value in matrix.ravel()
        if not np.isclose(value, 0.0, atol=np.finfo(float).eps, rtol=0.0)
    ]
    if not reciprocals:
        raise ValueError("Miller transformation cannot be the zero matrix")
    factor = reduce(least_common_multiple, (abs(value) for value in reciprocals))
    integer_matrix = np.rint(factor * matrix).astype(int)
    transformed = integer_matrix @ np.asarray(miller, dtype=int)
    reduced = np.asarray(reduce_integer_vector(tuple(int(v) for v in transformed)))
    if np.count_nonzero(reduced < 0) > 1:
        reduced *= -1
    return tuple(int(value) for value in reduced)


def _already_in_family(
    miller: tuple[int, int, int],
    representatives: list[tuple[int, int, int]],
    symmetry_operations,
    *,
    tolerance: float,
) -> bool:
    """Determine whether the existing representative overlaps with one of the reciprocal symmetry
    operations.
    """

    for operation in symmetry_operations:
        transformed = np.asarray(operation.operate(miller), dtype=float)
        if any(
            np.allclose(
                transformed,
                np.asarray(representative, dtype=float),
                atol=tolerance,
                rtol=0.0,
            )
            for representative in representatives
        ):
            return True
    return False


def enumerate_symmetrically_distinct_millers(
    bulk: Bulk,
    *,
    max_index: int,
    equivalence_tolerance: float,
) -> tuple[tuple[int, int, int], ...]:
    """Return the conventional standard working bulk non-equivalent Miller candidate.

    Parameters
    ----------
    bulk
        ARCAS ``Bulk`` accepts both primitive and conventional inputs.
    max_index
        The maximum absolute value for each h/k/l component. The Wulff default value of 2 is
        passed from YAML.
    equivalence_tolerance
        Numerical tolerance for reciprocal symmetry operations.

    Returns
    -------
    A conventional-basis Miller tuple preserving the legacy enumeration order. The original
    ``bulk`` is not modified.
    """

    if not isinstance(bulk, Bulk):
        raise TypeError("bulk must be an ARCAS Bulk")
    if not isinstance(max_index, int) or isinstance(max_index, bool) or max_index < 1:
        raise ValueError("max_index must be a positive integer")
    if equivalence_tolerance <= 0.0:
        raise ValueError("equivalence_tolerance must be positive")

    working_bulk = bulk.to_conventional()
    structure = AseAtomsAdaptor.get_structure(working_bulk.to_atoms(copy=False))
    analyzer = make_spacegroup_analyzer(structure, config=working_bulk.config)
    values = list(range(-max_index, max_index + 1))[::-1]
    conventional_candidates = sorted(
        (
            candidate
            for candidate in itertools.product(values, repeat=3)
            if any(value != 0 for value in candidate)
        ),
        key=lambda candidate: max(abs(value) for value in candidate),
    )

    is_trigonal = analyzer.get_crystal_system() == "trigonal"
    if is_trigonal:
        transformation = analyzer.get_conventional_to_primitive_transformation_matrix()
        candidates = [
            transform_miller_index(transformation, candidate)
            for candidate in conventional_candidates
        ]
        primitive = analyzer.get_primitive_standard_structure()
        symmetry_operations = primitive.lattice.get_recp_symmetry_operation()
    else:
        candidates = conventional_candidates
        symmetry_operations = structure.lattice.get_recp_symmetry_operation()

    representatives: list[tuple[int, int, int]] = []
    conventional_representatives: list[tuple[int, int, int]] = []
    for index, candidate in enumerate(candidates):
        reduced = reduce_integer_vector(tuple(int(value) for value in candidate))
        if _already_in_family(
            reduced,
            representatives,
            symmetry_operations,
            tolerance=equivalence_tolerance,
        ):
            continue
        representatives.append(reduced)
        if is_trigonal:
            conventional_representatives.append(
                reduce_integer_vector(conventional_candidates[index])
            )
        else:
            conventional_representatives.append(reduced)
    return tuple(conventional_representatives)


def miller_normal(miller, lattice_matrix) -> np.ndarray:
    """Return the orthogonal coordinate unit normal vector of Miller plane (hkl) with respect to the
    lattice matrix (rows = a, b, c).

    Normalizes the reciprocal lattice vector g = h·b₁ + k·b₂ + l·b₃ (as a matrix via ``(hkl) @
    inv(lattice).T``). Returns: a length-1 ``(3,)`` vector. Error: raises ``ValueError`` if
    (000).
    """

    reciprocal = np.linalg.inv(np.asarray(lattice_matrix, dtype=float)).T
    normal = np.asarray(miller, dtype=float) @ reciprocal
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        raise ValueError("Miller index must not be (0, 0, 0)")
    return normal / norm


def equivalent_millers(
    bulk: Bulk, miller, *, symmetry: str = "point_group"
) -> tuple[tuple[int, int, int], ...]:
    """Return a list of facet Miller indices (in conventional cell basis, aligned).

    Parameters
    ----------
    bulk
        ARCAS ``Bulk`` (primitive or conventional cell allowed).
    miller
        Works with the conventional cell basis ``(h, k, l)``.
    symmetry
        "point_group" (default): crystal point group (including atomic arrangement); groups only
        faces that are identical. In polar point groups (e.g., Pca2₁), (hkl) and (−h−k−l) do not
        belong to the same family. "lattice": lattice (holohedry) symmetry; defines families in
        the same way as ARCAS Wulff (:mod:`arcas.properties.wulff`, pymatgen ``WulffShape``) and
        :func:`enumerate_symmetrically_distinct_millers` (e.g., R-trigonal has primitive lattice
        symmetry); can be broader than point group (e.g., pyrite Pa-3's (210) and (120)).

    Returns
    -------
    Sorted Miller tuple.

    Raises
    ------
    Raises TypeError if bulk is not a bulk structure; if miller is not a tuple of three integers
    or is (0,0,0); or if symmetry is invalid.
    ``ValueError``.
    """

    if not isinstance(bulk, Bulk):
        raise TypeError("bulk must be an ARCAS Bulk")
    h = np.asarray(miller, dtype=int)
    if h.shape != (3,) or not np.any(h):
        raise ValueError(f"invalid Miller index {miller}")
    working_bulk = bulk.to_conventional()
    structure = AseAtomsAdaptor.get_structure(working_bulk.to_atoms(copy=False))
    analyzer = make_spacegroup_analyzer(structure, config=working_bulk.config)
    if symmetry == "point_group":
        found = {
            tuple(int(v) for v in np.rint(h @ operation.rotation_matrix))
            for operation in analyzer.get_symmetry_operations(cartesian=False)
        }
    elif symmetry == "lattice":
        # Like enumerate_symmetrically_distinct_millers: R-trigonal uses the primitive lattice
        # symmetry. Miller indices transform via a matrix (if P = T·C then h_p = T·h_c). Signs
        # must be preserved, so integer ratio normalization (transform_miller_index) is avoided;
        # instead, indices are transformed in real space and then rounded back.
        if analyzer.get_crystal_system() == "trigonal":
            to_primitive = np.asarray(
                analyzer.get_conventional_to_primitive_transformation_matrix(),
                dtype=float,
            )
            operations = analyzer.get_primitive_standard_structure().lattice.get_recp_symmetry_operation()
        else:
            to_primitive = np.eye(3)
            operations = structure.lattice.get_recp_symmetry_operation()
        back = np.linalg.inv(to_primitive)
        start = to_primitive @ h
        found = set()
        for operation in operations:
            image = back @ np.asarray(operation.operate(start), dtype=float)
            rounded = np.rint(image)
            if np.allclose(image, rounded, atol=1e-6):
                found.add(tuple(int(v) for v in rounded))
    else:
        raise ValueError("symmetry must be 'point_group' or 'lattice'")
    return tuple(sorted(found))
