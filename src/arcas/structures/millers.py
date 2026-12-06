"""Conventional standard Bulk에서 대칭 비동등 Miller index를 열거합니다."""

from __future__ import annotations

import itertools
import math
from functools import reduce

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.structures.bulk import Bulk
from arcas.structures.symmetry import make_spacegroup_analyzer


def reduce_integer_vector(vector: tuple[int, ...]) -> tuple[int, ...]:
    """정수 벡터를 최대공약수로 나눈 가장 짧은 정수비로 반환합니다."""

    divisor = abs(reduce(math.gcd, vector))
    if divisor == 0:
        return vector
    return tuple(int(value // divisor) for value in vector)


def transform_miller_index(
    transformation: np.ndarray,
    miller: tuple[int, int, int],
) -> tuple[int, int, int]:
    """격자 변환행렬에 맞춰 Miller index를 정수비로 변환합니다.

    이 함수는 R-trigonal Miller 열거와 Wulff 계산이 동일한 기저 변환을 공유하도록
    한 곳에만 정의합니다.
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
    """reciprocal symmetry operation 중 하나로 기존 대표와 겹치는지 판정합니다."""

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
    """conventional standard working Bulk의 비동등 Miller 후보를 반환합니다.

    입력값
    ------
    bulk
        primitive 또는 conventional 입력을 모두 허용하는 ARCAS ``Bulk``입니다.
    max_index
        각 h/k/l 성분의 최대 절댓값입니다. Wulff 기본값 2는 YAML에서 전달합니다.
    equivalence_tolerance
        reciprocal symmetry operation의 수치 오차 허용값입니다.

    반환값
    ------
    legacy 열거 순서를 보존한 conventional-basis Miller tuple입니다. 원래 ``bulk``는
    수정하지 않습니다.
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
        transformation = (
            analyzer.get_conventional_to_primitive_transformation_matrix()
        )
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
    """격자 행렬(행 = a, b, c) 기준 Miller 면 ``(hkl)``의 직교좌표 단위 법선.

    역격자 벡터 g = h·b₁ + k·b₂ + l·b₃(행렬로 ``(hkl) @ inv(lattice).T``)를 정규화한다. 반환값: 길이 1인
    ``(3,)`` 벡터. 오류: (000)이면 ``ValueError``.
    """

    reciprocal = np.linalg.inv(np.asarray(lattice_matrix, dtype=float)).T
    normal = np.asarray(miller, dtype=float) @ reciprocal
    norm = float(np.linalg.norm(normal))
    if norm == 0.0:
        raise ValueError("Miller index must not be (0, 0, 0)")
    return normal / norm


def equivalent_millers(bulk: Bulk, miller, *, symmetry: str = "point_group") -> tuple[tuple[int, int, int], ...]:
    """Miller family를 펼친 면 목록(작업 conventional cell 기준, 정렬).

    입력값
    ------
    bulk
        ARCAS ``Bulk``(primitive·conventional 모두 가능).
    miller
        작업 conventional cell 기준 ``(h, k, l)``.
    symmetry
        ``"point_group"``(기본): 결정 점군(원자 배치 포함). 실제로 같은 면만 모은다. 극성 점군(예: Pca2₁)에서는
        (hkl)과 (−h−k−l)이 같은 family가 아니다.
        ``"lattice"``: 격자(holohedry) 역격자 대칭. ARCAS Wulff(:mod:`arcas.properties.wulff`, pymatgen
        ``WulffShape``)와 :func:`enumerate_symmetrically_distinct_millers`가 family를 정하는 방식과 같다
        (R-trigonal은 primitive 격자 대칭). 점군보다 넓을 수 있다(예: pyrite Pa-3의 (210)과 (120)).

    반환값
    ------
    정렬한 Miller tuple.

    오류
    ----
    ``bulk``가 Bulk가 아니면 ``TypeError``. Miller가 정수 3개가 아니거나 (000)이거나 ``symmetry``가 잘못되면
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
        # enumerate_symmetrically_distinct_millers와 같은 기저: R-trigonal은 primitive 격자 대칭을 쓴다.
        # Miller는 격자 벡터와 같은 행렬로 변한다(P = T·C이면 h_p = T·h_c). 부호를 지켜야 하므로 정수비 정규화
        # (transform_miller_index)를 쓰지 않고 실수로 옮긴 뒤 되돌려 반올림한다.
        if analyzer.get_crystal_system() == "trigonal":
            to_primitive = np.asarray(analyzer.get_conventional_to_primitive_transformation_matrix(), dtype=float)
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
