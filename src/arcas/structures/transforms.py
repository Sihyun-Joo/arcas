"""구조 변환의 역방향과 왕복 검증.

:mod:`arcas.structures.builders`가 전진 변환(PrimitivePlane → Slab)을 담당하고, 이
모듈은 그 반대 방향과 "전진 후 역적용이 정확히 되돌아가는가"를 담당한다.

주의
----
ARCAS에서 부모 구조를 되찾는 **기본** 방법은 기하학적 역산이 아니라 provenance에 기록된
``parent_structure_id``로 저장소에서 원본을 조회하는 것이다(`PROJECT_GUIDE.md` §9).
이 모듈의 함수는 Slab 생성 수학이 정확히 가역인지 검증하기 위한 것이며, relaxation이나
reconstruction을 거친 좌표에는 적용할 수 없다.
"""

from __future__ import annotations

import math

from arcas.structures.builders import (
    adsorption_repeat,
    build_slab,
    gamma_repeat,
)
from arcas.structures.equivalence import SurfaceEquivalence, surfaces_equivalent
from arcas.structures.primitive_plane import PrimitivePlane
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.structure_config import SlabBuildConfig


def reduce_slab_to_primitive_plane(
    slab: Slab,
    parent: PrimitivePlane,
    *,
    config: SlabBuildConfig | None = None,
) -> PrimitivePlane:
    """Slab 생성 변환을 거꾸로 적용해 PrimitivePlane 좌표를 복원한다.

    입력값
    ------
    slab
        ``build_slab``으로 만든 adsorption 또는 gamma :class:`Slab`.
    parent
        원래 부모 :class:`PrimitivePlane`. 원자 수, primitive cell, metadata를
        확인하고 복원하는 기준으로 사용한다.
    config
        slab을 만들 때 사용한 것과 같은 설정. ``None``이면 부모의 설정을 사용한다.

    기능
    ----
    저장된 repeat가 설정에서 다시 계산한 값과 같은지 확인한 뒤, 반복된 Slab의 첫
    ``n_primitive``개 원자만 잘라내고 최상단을 ``z = c_z``로 되돌린다.

    반환값
    ------
    기하 변환을 역적용한 새 :class:`PrimitivePlane`.
    """

    structure_cfg = parent.structure_config
    cfg = config or structure_cfg.slab
    validation_cfg = structure_cfg.validation
    slab_atoms = slab.to_atoms(copy=False)
    parent_atoms = parent.to_atoms(copy=False)
    expected_repeat = (
        adsorption_repeat(parent_atoms, cfg, validation_config=validation_cfg)
        if slab.purpose is SlabPurpose.ADSORPTION
        else gamma_repeat(parent_atoms, cfg, validation_config=validation_cfg)
    )
    if slab.repeat != expected_repeat:
        raise ValueError(
            f"stored repeat {slab.repeat} does not match expected {expected_repeat}"
        )

    n_total = math.prod(expected_repeat)
    if len(slab_atoms) % n_total:
        raise ValueError(
            f"slab atom count {len(slab_atoms)} is not divisible by repeat product {n_total}"
        )
    n_primitive = len(slab_atoms) // n_total
    if n_primitive != len(parent_atoms):
        raise ValueError(
            f"recovered primitive atom count {n_primitive} does not match parent {len(parent_atoms)}"
        )

    positions = slab_atoms.positions[:n_primitive].copy()
    primitive_cell = parent_atoms.cell.array.copy()
    dz = float(positions[:, 2].max()) - float(primitive_cell[2, 2])
    positions[:, 2] -= dz

    recovered = parent_atoms.copy()
    recovered.set_cell(primitive_cell, scale_atoms=False)
    recovered.set_positions(positions)
    recovered.set_pbc([True, True, False])

    return PrimitivePlane(
        recovered,
        surface_id=parent.surface_id,
        bulk_id=parent.bulk_id,
        oriented_bulk_id=parent.oriented_bulk_id,
        miller=parent.miller,
        t_idx=parent.t_idx,
        shift=parent.shift,
        metadata=parent.metadata,
        structure_config=structure_cfg,
    )


def round_trip_equivalence(
    primitive_plane: PrimitivePlane,
    purpose: SlabPurpose | str = SlabPurpose.ADSORPTION,
    config: SlabBuildConfig | None = None,
) -> SurfaceEquivalence:
    """PrimitivePlane → Slab → PrimitivePlane 왕복이 원본을 되살리는지 판정한다.

    입력값
    ------
    primitive_plane
        왕복 검증할 :class:`PrimitivePlane`.
    purpose
        ``adsorption`` 또는 ``gamma``. 기본값은 ``adsorption``.
    config
        slab 생성 설정. ``None``이면 기본값을 사용한다.

    반환값
    ------
    :class:`~arcas.structures.equivalence.SurfaceEquivalence`. 왕복이 완벽하면
    ``identical``이 참이고, 실패하면 ``reason``이 어디서 어긋났는지 알려준다.

    판정을 :mod:`arcas.structures.equivalence`에 위임하는 이유
    -------------------------------------------------------
    예전에는 이 함수가 좌표 배열을 성분별로 빼서 ``max(abs(Δ))``를 돌려줬다. 두 가지 약점이
    있었다.

    1. 원자 순서가 하나라도 바뀌면 실제로는 완벽히 복원되었어도 큰 오차로 보고했다.
    2. 면내 주기성을 몰라서, cell 반대편으로 감긴 원자를 "cell 길이만큼 틀렸다"고 봤다.

    ``surfaces_equivalent``는 둘 다 처리하고, 나아가 **왜** 다른지도 알려준다.
    """

    slab = build_slab(
        primitive_plane,
        purpose=purpose,
        config=config,
        tag_surface=False,
    )
    recovered = reduce_slab_to_primitive_plane(slab, primitive_plane, config=config)
    return surfaces_equivalent(primitive_plane, recovered)


def round_trip_error(
    primitive_plane: PrimitivePlane,
    purpose: SlabPurpose | str = SlabPurpose.ADSORPTION,
    config: SlabBuildConfig | None = None,
) -> float:
    """왕복 오차를 하나의 숫자(Å)로 돌려준다. 자세한 진단은 :func:`round_trip_equivalence`.

    반환값
    ------
    원자 대응 오차와 cell 오차 중 큰 값. 0에 가까울수록 정확히 복원된 것이다.
    """

    result = round_trip_equivalence(primitive_plane, purpose, config)
    return max(result.mapping_error_A, result.full_cell_error_A)
