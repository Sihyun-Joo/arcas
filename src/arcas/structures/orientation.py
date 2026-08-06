"""Bulk를 canonical OrientedBulk로 만드는 결정론적 변환."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.structures.builders import canonical_surface_frame_rotation, rotate_atoms
from arcas.structures.bulk import Bulk
from arcas.structures.identifiers import (
    make_oriented_bulk_id,
    normalize_miller,
    with_atom_uids,
)
from arcas.structures.oriented_bulk import OrientedBulk


@dataclass(frozen=True, slots=True)
class ReductionResult:
    """primitive reduction 결과와 provenance."""

    structure: Structure
    transform: np.ndarray
    was_reduced: bool
    reason: str


def build_oriented_bulk(
    bulk: Bulk,
    miller: tuple[int, int, int],
    *,
    canonicalize_c_origin: bool | None = None,
    max_normal_search: int | None = None,
    structure_config: "StructureConfig | None" = None,
) -> OrientedBulk:
    """Bulk에서 하나의 canonical OrientedBulk를 만든다.

    입력값
    ------
    bulk
        primitive 또는 conventional 입력 Bulk. 원본 객체는 바뀌지 않는다.
    miller
        conventional standard working Bulk 기준 Miller index.
    canonicalize_c_origin
        ``True``이면 c 방향 평행이동으로 같은 periodic 구조가 같은 원점을 갖게 한다.
    max_normal_search
        Miller 법선과 가까운 c lattice vector를 찾을 정수 검색 범위. 기본값 1.

    반환값
    ------
    Miller 배향, in-plane 최소단위 reduction, 좌표계와 c-origin canonicalization을
    마친 새 :class:`OrientedBulk`.
    """

    structure_cfg = structure_config or bulk.structure_config
    orientation_cfg = structure_cfg.orientation
    validation_cfg = structure_cfg.validation
    resolved_canonicalize_c_origin = (
        orientation_cfg.canonicalize_c_origin
        if canonicalize_c_origin is None
        else bool(canonicalize_c_origin)
    )
    resolved_max_normal_search = (
        orientation_cfg.max_normal_search
        if max_normal_search is None
        else int(max_normal_search)
    )
    if resolved_max_normal_search < 1:
        raise ValueError("max_normal_search must be at least 1")

    normalized_miller = normalize_miller(miller)
    working_bulk = bulk.to_conventional()
    working_atoms = working_bulk.to_atoms(copy=False)
    working_structure = AseAtomsAdaptor.get_structure(working_atoms)

    normal = _surface_normal(
        working_structure.lattice,
        normalized_miller,
        zero_length_A=validation_cfg.zero_length_A,
    )
    lattice_transform = _calculate_scaling_factor(
        working_structure.lattice,
        normalized_miller,
        normal,
        resolved_max_normal_search,
        determinant_tolerance=validation_cfg.lattice_determinant_tolerance,
    )

    supercell = working_structure.copy()
    supercell.make_supercell(lattice_transform)
    oriented = Structure.from_sites(supercell, to_unit_cell=True)
    reduction = _reduce_inplane(
        oriented,
        normal,
        config=orientation_cfg,
        determinant_tolerance=validation_cfg.lattice_determinant_tolerance,
    )

    reduced_atoms = AseAtomsAdaptor.get_atoms(reduction.structure)
    reduced_atoms.set_pbc(True)
    parent_uids = reduced_atoms.arrays.get("atom_uid")
    if parent_uids is not None:
        if "parent_atom_uid" in reduced_atoms.arrays:
            del reduced_atoms.arrays["parent_atom_uid"]
        reduced_atoms.new_array("parent_atom_uid", np.asarray(parent_uids).copy())

    rotation = canonical_surface_frame_rotation(
        reduced_atoms.cell.array,
        validation_config=validation_cfg,
    )
    canonical = rotate_atoms(reduced_atoms, rotation)
    c_basis_reversed = bool(float(canonical.cell.array[2, 2]) < 0.0)
    if c_basis_reversed:
        cell = canonical.cell.array.copy()
        cell[2] *= -1.0
        canonical.set_cell(cell, scale_atoms=False)
    canonical.set_pbc(True)
    canonical.wrap()

    if resolved_canonicalize_c_origin:
        canonical, c_origin_shift = canonicalize_periodic_c_origin(
            canonical,
            config=orientation_cfg,
        )
    else:
        c_origin_shift = 0.0

    oriented_bulk_id = (
        make_oriented_bulk_id(bulk.bulk_id, normalized_miller)
        if bulk.bulk_id is not None
        else None
    )
    if oriented_bulk_id is not None:
        canonical = with_atom_uids(
            canonical,
            oriented_bulk_id,
            config=structure_cfg.identity,
        )

    input_to_conventional = (
        working_atoms.cell.array @ np.linalg.inv(bulk.to_atoms(copy=False).cell.array)
    )
    metadata = {
        "miller_basis_cell_type": "conventional",
        "miller_basis_standardization": "spglib_conventional",
        "input_to_conventional_cell_transform": input_to_conventional.tolist(),
        "orientation_lattice_transform": lattice_transform.tolist(),
        "reduction_transform": reduction.transform.tolist(),
        "cartesian_rotation": rotation.tolist(),
        "canonical_c_basis_transform": np.diag(
            [1.0, 1.0, -1.0 if c_basis_reversed else 1.0]
        ).tolist(),
        "c_basis_reversed": c_basis_reversed,
        "reduction_was_applied": reduction.was_reduced,
        "reduction_reason": reduction.reason,
        "canonicalize_c_origin": resolved_canonicalize_c_origin,
        "builder_version": "oriented_bulk_v1",
    }
    return OrientedBulk(
        canonical,
        bulk_id=bulk.bulk_id,
        oriented_bulk_id=oriented_bulk_id,
        miller=normalized_miller,
        lattice_transform=lattice_transform,
        reduction_transform=reduction.transform,
        cartesian_rotation=rotation,
        c_origin_shift=c_origin_shift,
        working_bulk=working_bulk,
        metadata=metadata,
        structure_config=structure_cfg,
    )


def canonicalize_periodic_c_origin(
    atoms: Atoms,
    *,
    decimals: int | None = None,
    config: "OrientationConfig | None" = None,
) -> tuple[Atoms, float]:
    """c 평행이동으로 periodic 구조의 원점을 결정론적으로 선택한다.

    각 원자의 wrapped fractional c를 원점 후보로 사용한다. 후보마다 모든 원자의
    상대 fractional 좌표 signature를 만든 뒤 사전식으로 가장 작은 것을 선택한다.
    입력 원자 배열 순서는 바꾸지 않는다.
    """

    if config is None:
        from arcas.structures.settings import OrientationConfig

        config = OrientationConfig.from_yaml()
    resolved_decimals = config.c_origin_decimals if decimals is None else int(decimals)
    output = atoms.copy()
    fractional = output.get_scaled_positions(wrap=True)
    candidates = sorted(
        {round(float(value), resolved_decimals) for value in fractional[:, 2]}
    )
    if not candidates:
        raise ValueError("cannot canonicalize the origin of an empty structure")

    best_signature: tuple | None = None
    best_shift = 0.0
    numbers = output.numbers
    for shift in candidates:
        shifted_c = np.mod(fractional[:, 2] - shift, 1.0)
        endpoint_tolerance = 10 ** (-resolved_decimals)
        shifted_c[
            np.isclose(shifted_c, 1.0, atol=endpoint_tolerance, rtol=0.0)
        ] = 0.0
        signature = tuple(
            sorted(
                (
                    int(numbers[index]),
                    round(float(fractional[index, 0]), resolved_decimals),
                    round(float(fractional[index, 1]), resolved_decimals),
                    round(float(shifted_c[index]), resolved_decimals),
                )
                for index in range(len(output))
            )
        )
        if best_signature is None or signature < best_signature:
            best_signature = signature
            best_shift = float(shift)

    fractional[:, 2] = np.mod(fractional[:, 2] - best_shift, 1.0)
    fractional[
        np.isclose(fractional, 1.0, atol=endpoint_tolerance, rtol=0.0)
    ] = 0.0
    output.set_scaled_positions(fractional)
    output.wrap()
    return output, best_shift % 1.0


def _surface_normal(
    lattice: Lattice,
    miller: tuple[int, int, int],
    *,
    zero_length_A: float,
) -> np.ndarray:
    normal = lattice.reciprocal_lattice_crystallographic.get_cartesian_coords(miller)
    norm = float(np.linalg.norm(normal))
    if norm <= zero_length_A:
        raise ValueError("Miller index produced a degenerate surface normal")
    return np.asarray(normal, dtype=float) / norm


def _calculate_scaling_factor(
    lattice: Lattice,
    miller: tuple[int, int, int],
    normal: np.ndarray,
    max_normal_search: int,
    *,
    determinant_tolerance: float,
) -> np.ndarray:
    """legacy 계보와 같은 정수 Miller-oriented supercell 행렬을 계산한다."""

    rows: list[list[int]] = []
    non_orthogonal: list[tuple[int, float]] = []
    eye = np.eye(3, dtype=int)
    for index, value in enumerate(miller):
        if value == 0:
            rows.append(eye[index].tolist())
        else:
            projection = abs(float(np.dot(normal, lattice.matrix[index]))) / lattice.abc[index]
            non_orthogonal.append((index, projection))

    if len(non_orthogonal) > 1:
        lcm_miller = reduce(
            lambda first, second: math.lcm(first, second),
            (abs(miller[index]) for index, _ in non_orthogonal),
        )
        for (first, _), (second, _) in itertools.combinations(non_orthogonal, 2):
            row = [0, 0, 0]
            row[first] = -round(lcm_miller / miller[first])
            row[second] = round(lcm_miller / miller[second])
            rows.append(row)
            if len(rows) == 2:
                break

    search = sorted(
        range(-max_normal_search, max_normal_search + 1),
        key=lambda value: -abs(value),
    )
    candidates: list[tuple[tuple[int, int, int], float, float]] = []
    for vector in itertools.product(search, repeat=3):
        if not any(vector) or len(rows) != 2:
            continue
        if (
            abs(float(np.linalg.det(np.asarray([*rows, vector], dtype=float))))
            < determinant_tolerance
        ):
            continue
        cartesian = lattice.get_cartesian_coords(vector)
        length = float(np.linalg.norm(cartesian))
        cosine = abs(float(np.dot(cartesian, normal))) / length
        candidates.append((vector, cosine, length))
    if not candidates:
        raise ValueError("failed to find a non-degenerate c vector for the Miller plane")

    vector, _, _ = max(candidates, key=lambda item: (item[1], -item[2]))
    rows.append(list(vector))
    transform = np.asarray(rows, dtype=int)
    if float(np.linalg.det(transform)) < 0.0:
        transform *= -1
    transform = np.asarray([_reduce_integer_row(row) for row in transform], dtype=int)
    if abs(float(np.linalg.det(transform))) < determinant_tolerance:
        raise ValueError("Miller lattice transform is singular")
    return transform


def _reduce_integer_row(row: np.ndarray) -> np.ndarray:
    nonzero = [abs(int(value)) for value in row if value != 0]
    if not nonzero:
        return row
    divisor = reduce(math.gcd, nonzero)
    return np.asarray(row, dtype=int) // divisor


def _reduce_inplane(
    oriented: Structure,
    normal_hat: np.ndarray,
    *,
    config: "OrientationConfig",
    determinant_tolerance: float,
) -> ReductionResult:
    """surface a/b translation과 순수 c translation을 이용해 최소 cell을 찾는다."""

    base = oriented.copy()
    original_matrix = np.asarray(base.lattice.matrix, dtype=float)
    fractional = np.mod(base.frac_coords, 1.0)
    species = [site.species_string for site in base]
    by_species: dict[str, list[int]] = {}
    for index, symbol in enumerate(species):
        by_species.setdefault(symbol, []).append(index)

    fractional_candidates = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ]
    seen: set[tuple[float, float]] = set()
    for indices in by_species.values():
        coordinates = fractional[indices]
        for first in range(len(coordinates)):
            for second in range(first + 1, len(coordinates)):
                delta = coordinates[second] - coordinates[first]
                delta -= np.round(delta)
                if abs(float(delta[2])) > config.same_plane_tolerance_frac:
                    continue
                delta[2] = 0.0
                key = (
                    round(float(delta[0]), config.inplane_candidate_decimals),
                    round(float(delta[1]), config.inplane_candidate_decimals),
                )
                if key in seen or (-key[0], -key[1]) in seen:
                    continue
                seen.add(key)
                fractional_candidates.extend([delta.copy(), -delta.copy()])

    valid_cartesian: list[np.ndarray] = []
    for vector in fractional_candidates:
        cartesian = vector @ original_matrix
        if float(np.linalg.norm(cartesian)) <= config.zero_vector_tolerance_A:
            continue
        centered = vector - np.round(vector)
        if _is_translation_symmetry(
            base,
            centered,
            tolerance=config.translation_tolerance_frac,
        ):
            valid_cartesian.append(cartesian)
    valid_cartesian.sort(key=lambda vector: float(np.linalg.norm(vector)))
    if len(valid_cartesian) < 2:
        return ReductionResult(base, np.eye(3), False, "no_inplane_translation_pair")

    first_vector = valid_cartesian[0].copy()
    first_norm = float(np.linalg.norm(first_vector))
    second_vector = None
    for vector in valid_cartesian[1:]:
        vector_norm = float(np.linalg.norm(vector))
        if min(first_norm, vector_norm) <= config.zero_vector_tolerance_A:
            continue
        sine = float(np.linalg.norm(np.cross(first_vector, vector))) / (
            first_norm * vector_norm
        )
        if sine > config.independence_sine_tolerance:
            second_vector = vector.copy()
            break
    if second_vector is None:
        return ReductionResult(base, np.eye(3), False, "no_independent_inplane_vector")

    for _ in range(config.gauss_max_iterations):
        if np.linalg.norm(first_vector) > np.linalg.norm(second_vector):
            first_vector, second_vector = second_vector, first_vector
        coefficient = round(
            float(np.dot(first_vector, second_vector))
            / float(np.dot(first_vector, first_vector))
        )
        candidate = second_vector - coefficient * first_vector
        if (
            np.linalg.norm(candidate)
            >= np.linalg.norm(second_vector) - config.gauss_improvement_tolerance_A
        ):
            break
        second_vector = candidate

    # a × b는 반드시 원래 surface normal과 같은 방향이어야 한다.
    # 이후 cell determinant의 부호를 양수로 강제하면 안 된다. c가
    # normal과 반대 방향이면 올바른 최소 cell의 determinant는 음수일 수 있다.
    if np.dot(np.cross(first_vector, second_vector), normal_hat) < 0.0:
        first_vector *= -1.0

    c_vector = original_matrix[2].copy()
    c_candidates: set[float] = set()
    for indices in by_species.values():
        coordinates = fractional[indices]
        for first in range(len(coordinates)):
            for second in range(first + 1, len(coordinates)):
                delta = coordinates[second] - coordinates[first]
                delta -= np.round(delta)
                if (
                    abs(float(delta[0])) > config.c_alignment_tolerance_frac
                    or abs(float(delta[1])) > config.c_alignment_tolerance_frac
                ):
                    continue
                value = abs(float(delta[2]))
                if (
                    config.c_boundary_tolerance_frac
                    < value
                    < 1.0 - config.c_boundary_tolerance_frac
                ):
                    c_candidates.add(round(value, config.c_candidate_decimals))
    for value in sorted(c_candidates):
        if _is_translation_symmetry(
            base,
            np.array([0.0, 0.0, value]),
            tolerance=config.translation_tolerance_frac,
        ):
            c_vector = value * original_matrix[2]
            break

    new_matrix = np.vstack([first_vector, second_vector, c_vector])
    # 행렬식의 크기만 검사한다. 부호는 surface normal 보존을 위해 그대로 둔다.
    if abs(float(np.linalg.det(new_matrix))) < determinant_tolerance:
        return ReductionResult(base, np.eye(3), False, "singular_reduced_cell")
    transform = new_matrix @ np.linalg.inv(original_matrix)
    try:
        reduced = Structure(
            Lattice(new_matrix),
            base.species_and_occu,
            base.cart_coords,
            coords_are_cartesian=True,
            site_properties=dict(base.site_properties),
        )
        reduced = Structure.from_sites(reduced, to_unit_cell=True)
        reduced = _deduplicate_sites(
            reduced,
            tolerance=config.site_dedup_tolerance_frac,
        )
    except Exception as exc:
        return ReductionResult(base, np.eye(3), False, f"rebuild_failed:{type(exc).__name__}")

    if len(reduced) == 0 or len(reduced) > len(base):
        return ReductionResult(base, np.eye(3), False, "invalid_reduced_atom_count")
    if reduced.composition.reduced_formula != base.composition.reduced_formula:
        return ReductionResult(base, np.eye(3), False, "composition_changed")
    if not math.isclose(
        float(reduced.density),
        float(base.density),
        rel_tol=config.density_relative_tolerance,
        abs_tol=config.density_absolute_tolerance,
    ):
        return ReductionResult(base, np.eye(3), False, "density_changed")
    final_normal = np.cross(new_matrix[0], new_matrix[1])
    final_normal_norm = float(np.linalg.norm(final_normal))
    if final_normal_norm <= config.zero_vector_tolerance_A:
        return ReductionResult(base, np.eye(3), False, "degenerate_surface_normal")
    cosine = float(np.dot(final_normal, normal_hat)) / final_normal_norm
    if cosine < math.cos(math.radians(config.surface_normal_tolerance_deg)):
        return ReductionResult(base, np.eye(3), False, "surface_normal_changed")

    changed = len(reduced) < len(base) or not np.allclose(
        new_matrix,
        original_matrix,
        rtol=config.matrix_allclose_rtol,
        atol=config.matrix_allclose_atol_A,
    )
    reason = "reduced" if changed else "already_minimal"
    return ReductionResult(reduced, transform, changed, reason)


def _is_translation_symmetry(
    structure: Structure,
    shift: np.ndarray,
    *,
    tolerance: float,
) -> bool:
    shift = np.asarray(shift, dtype=float)
    shift -= np.round(shift)
    if float(np.linalg.norm(shift)) < tolerance:
        return True
    fractional = np.mod(structure.frac_coords, 1.0)
    species = [site.species_string for site in structure]
    by_species: dict[str, list[int]] = {}
    for index, symbol in enumerate(species):
        by_species.setdefault(symbol, []).append(index)
    for indices in by_species.values():
        reference = fractional[indices]
        shifted = np.mod(reference + shift, 1.0)
        used = np.zeros(len(reference), dtype=bool)
        for point in shifted:
            found = False
            for local_index, candidate in enumerate(reference):
                if used[local_index]:
                    continue
                delta = np.abs(candidate - point)
                delta = np.minimum(delta, 1.0 - delta)
                if np.all(delta < tolerance):
                    used[local_index] = True
                    found = True
                    break
            if not found:
                return False
    return True


def _deduplicate_sites(structure: Structure, *, tolerance: float) -> Structure:
    fractional = np.mod(structure.frac_coords, 1.0)
    species = list(structure.species_and_occu)
    species_keys = [site.species_string for site in structure]
    properties = {key: list(value) for key, value in structure.site_properties.items()}
    kept: list[int] = []
    for index, point in enumerate(fractional):
        duplicate = False
        for previous in kept:
            if species_keys[index] != species_keys[previous]:
                continue
            delta = np.abs(fractional[previous] - point)
            delta = np.minimum(delta, 1.0 - delta)
            if np.all(delta < tolerance):
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
    return Structure(
        structure.lattice,
        [species[index] for index in kept],
        [fractional[index] for index in kept],
        site_properties={
            key: [values[index] for index in kept] for key, values in properties.items()
        },
        to_unit_cell=True,
    )


if TYPE_CHECKING:
    from arcas.structures.settings import (
        OrientationConfig,
        StructureConfig,
    )
