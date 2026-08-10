"""모든 구조 단계에 공통으로 적용하는 계약 검사.

이 모듈은 구조 하나를 받아 "정해둔 불변조건을 만족하는가"만 판정한다. 구조를 고치거나
새로 만들지 않는다. 문제가 있으면 어떤 계약이 깨졌는지 설명하는 ``ValueError``를 낸다.

흡착 configuration 전용 검사(clearance, 흡착종 periodic image, provenance 재생성)는
:mod:`arcas.adsorption.adsorption_validation`에 따로 있다. 두 모듈은 이름과 적용 범위가
서로 다르며 기능이 겹치지 않는다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def assert_canonical_primitive_plane(
    atoms: Atoms,
    *,
    tolerance_A: float | None = None,
    validation_config: "StructureValidationConfig | None" = None,
) -> None:
    """ASE 구조가 PrimitivePlane 정준 규칙을 만족하는지 검사한다.

    입력값
    ------
    atoms
        검사할 ASE ``Atoms``.
    tolerance_A
        좌표와 cell 비교에서 허용할 작은 수치 오차. 단위는 Å이며 ``None``이면 YAML의
        ``canonical_frame_tolerance_A``를 사용한다. 이 값은 termination 원자를 합치는
        tolerance가 아니다.
    validation_config
        실행 시작 시 한 번 읽은 :class:`StructureValidationConfig`.

    검사 항목
    ---------
    - a가 +x 방향인지
    - b가 xy 평면에 있는지
    - ``a_x``, ``b_y``, ``c_z``가 양수인지
    - PBC가 ``[True, True, False]``인지
    - 최상단 원자가 천장 ``z=c_z`` **아래**에 있고, 그 위 빈 공간이 ``c_z``의
      ``max_top_gap_fraction`` 이내인지

    천장 조건이 왜 "정확히 ``z=c_z``"가 아닌가 (2026-08-08 변경)
    ----------------------------------------------------------
    예전 계약은 최상단 원자가 정확히 천장에 닿아 있을 것을 요구했다. 그것은 **원자층 위에서
    자른다**는 전제에서 나온 계약이다. 두 층 사이 한가운데서 자르는 ``mid_gap``
    (:mod:`arcas.structures.termination_strategies`) 은 맨 위 원자가 천장에서 "그 틈의
    절반"만큼 아래에 있으므로 통과할 수 없었다 — 최소 0.005 Å 인데 허용오차가 1e-8 Å 이다.

    중점에서 자르면 천장 위 빈 공간은 언제나 틈의 절반이고 틈은 최대 ``c_z`` 이므로,
    빈 공간이 ``c_z/2`` 를 넘을 수 없다. 그것이 새 상한의 근거다. 원자가 천장 **위로**
    삐져나오는 것은 여전히 계약 위반이다.

    반환값
    ------
    문제가 없으면 아무 값도 반환하지 않는다. 위반하면 ``ValueError``가 발생한다.
    """

    # 천장 여유 상한도 설정에서 읽으므로, tolerance_A 를 직접 넘겨도 config 는 필요하다.
    if validation_config is None:
        from arcas.structures.structure_config import StructureValidationConfig

        validation_config = StructureValidationConfig.from_yaml()
    if tolerance_A is None:
        tolerance_A = validation_config.canonical_frame_tolerance_A
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if abs(cell[0, 1]) > tolerance_A or abs(cell[0, 2]) > tolerance_A:
        raise ValueError("primitive-plane a vector must point along +x")
    if abs(cell[1, 2]) > tolerance_A:
        raise ValueError("primitive-plane b vector must lie in the xy plane")
    if cell[0, 0] <= 0.0 or cell[1, 1] <= 0.0 or cell[2, 2] <= 0.0:
        raise ValueError("canonical cell requires a_x > 0, b_y > 0, and c_z > 0")
    if not np.array_equal(np.asarray(atoms.pbc, dtype=bool), [True, True, False]):
        raise ValueError("a primitive plane must have PBC=[True, True, False]")
    top_gap = float(cell[2, 2]) - float(atoms.positions[:, 2].max())
    if top_gap < -tolerance_A:
        raise ValueError("no primitive-plane atom may sit above the ceiling z=c_z")
    if top_gap > validation_config.max_top_gap_fraction * float(cell[2, 2]) + tolerance_A:
        raise ValueError(
            "the empty space above the top primitive-plane atom exceeds "
            f"{validation_config.max_top_gap_fraction:.2f} x c_z"
        )


if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureValidationConfig
