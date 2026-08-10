"""``PrimitivePlane``에서 ``Slab``으로 가는 결정론적 전진 변환.

이 모듈의 물리 규칙은 다음 최신 검증 코드를 기준으로 한다.

``17_DB_reconsturction/08_Codes_for_Junho/``
``Codes_for_generated_prim_plane_terminated/prim_plane_slab.py``

과거 파일의 byte 배열을 재현하기 위한 legacy 원자 block 순서 보정은 포함하지 않는다.
이 보정은 물리 구조가 아니라 역사적 파일 형식에 속한다.

같은 ``structures`` 패키지 안에서 책임을 다음과 같이 나눈다.

```text
canonicalize.py          좌표계 정준화 (회전, c 원점 선택)
structure_validation.py  구조 계약 검사
builders.py              이 파일. 반복 횟수 계산과 Slab 생성 (전진)
transforms.py            역변환과 왕복 검증
```
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.primitive_plane import PrimitivePlane
from arcas.structures.structure_config import (
    SlabBuildConfig,
    StructureValidationConfig,
    SurfaceTaggingConfig,
)
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.structure_validation import assert_canonical_primitive_plane
from arcas.structures.tagging import tag_surface_atoms


def adsorption_repeat(
    atoms: Atoms,
    config: SlabBuildConfig | None = None,
    *,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[int, int, int]:
    """adsorption slab에 필요한 반복 횟수 ``(nx, ny, nz)``를 계산한다.

    입력값
    ------
    atoms
        정준화된 PrimitivePlane의 ASE ``Atoms``.
    config
        최소 a/b 길이와 slab 두께. ``None``이면 기본 설정을 사용한다.

    계산 방법
    ---------
    - ``nx = ceil(min_ab_A / |a|)``
    - ``ny = ceil(min_ab_A / |b|)``
    - ``nz = ceil(min_thickness_A / c_z)``

    z 반복은 ``|c|``가 아니라 법선 방향 높이인 ``c_z``를 사용한다. c가 기울어진
    cell에서 이 차이가 중요하다.

    반환값
    ------
    세 양의 정수 ``(nx, ny, nz)``.
    """

    cfg = config or SlabBuildConfig.from_yaml()
    if validation_config is None:
        validation_config = StructureValidationConfig.from_yaml()
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    a_len = float(np.linalg.norm(cell[0]))
    b_len = float(np.linalg.norm(cell[1]))
    c_height = abs(float(cell[2, 2]))
    if min(a_len, b_len, c_height) <= validation_config.zero_length_A:
        raise ValueError("degenerate primitive-plane cell")

    return (
        max(1, int(math.ceil(cfg.min_ab_A / a_len))),
        max(1, int(math.ceil(cfg.min_ab_A / b_len))),
        max(1, int(math.ceil(cfg.min_thickness_A / c_height))),
    )


def gamma_repeat(
    atoms: Atoms,
    config: SlabBuildConfig | None = None,
    *,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[int, int, int]:
    """gamma slab에 필요한 반복 횟수 ``(1, 1, nz)``를 계산한다.

    입력값
    ------
    atoms
        정준화된 PrimitivePlane의 ASE ``Atoms``.
    config
        최소 slab 두께. ``None``이면 기본 설정을 사용한다.

    기능
    ----
    adsorption과 **같은** 기준인 surface-normal Cartesian 높이 ``c_z``로 두께를 계산한다.
    a/b 방향으로는 반복하지 않는 것만 다르다.

    ``|c|``에서 ``c_z``로 바꾼 이유 (2026-08-06 결정)
    ------------------------------------------------
    legacy ``slab_gamma_v4.db``는 primitive c vector의 길이 ``|c|``를 썼다. 그러나 slab의
    실제 두께는 표면 법선 방향 높이 ``c_z``이고, c가 기울어진 cell에서는 ``|c| > c_z``이므로
    ``|c|``로 반복 수를 정하면 목표 ``min_thickness_A``보다 **얇은** slab이 만들어진다.
    사용자가 물리적으로 옳은 ``c_z`` 기준을 채택하기로 결정했다.

    따라서 ARCAS gamma slab은 ``slab_gamma_v4.db``와 **의도적으로 다르다**. 과거 CPU audit에서
    3,000개 표본 중 376개(12.5%)가 ``|c|``와 ``c_z``에서 서로 다른 반복 수를 만들었으므로,
    그만큼의 구조는 원자 수와 gamma 값이 legacy와 달라진다. legacy 값과 비교할 때는 이 차이를
    먼저 고려해야 하며, byte 호환은 목표가 아니다.

    반환값
    ------
    ``(1, 1, nz)`` 형태의 세 정수.
    """

    cfg = config or SlabBuildConfig.from_yaml()
    if validation_config is None:
        validation_config = StructureValidationConfig.from_yaml()
    # legacy는 |c| = norm(cell[2]) 였다. 실제 두께인 법선 높이 c_z 로 바꿨다.
    c_height = abs(float(np.asarray(atoms.cell.array)[2, 2]))
    if c_height <= validation_config.zero_length_A:
        raise ValueError("degenerate primitive-plane c vector")
    nz = max(1, int(math.ceil(cfg.min_thickness_A / c_height)))
    return (1, 1, nz)


def build_slab(
    primitive_plane: PrimitivePlane,
    *,
    purpose: SlabPurpose | str,
    config: SlabBuildConfig | None = None,
    tagging_config: SurfaceTaggingConfig | None = None,
    tag_surface: bool = True,
    structure_config: "StructureConfig | None" = None,
) -> Slab:
    """정준 PrimitivePlane에서 최종 Slab을 만든다.

    입력값
    ------
    primitive_plane
        tiling과 vacuum을 적용할 :class:`PrimitivePlane`.
    purpose
        ``adsorption`` 또는 ``gamma``. ``SlabPurpose`` enum이나 문자열로 지정한다.
    config
        최소 xy 길이, 최소 두께, vacuum 설정. ``None``이면 기본값을 사용한다.
    tagging_config
        기존 DB의 높이 규칙과 purpose별 top/bottom tagging 설정.
    tag_surface
        ``True``이면 Slab 생성 직후 tag 0/1을 붙인다. 수학 왕복검증처럼 tag가
        불필요한 내부 용도에서만 ``False``를 사용한다.

    기능
    ----
    adsorption은 x/y/z를 반복하고 gamma는 z만 반복한다. 두 purpose 모두 반복이
    끝난 뒤 c 벡터를 순수 +z 방향으로 만들고 전체 z-vacuum을 양쪽에 절반씩
    추가한다.

    반환값
    ------
    새 :class:`Slab` 객체. 입력 PrimitivePlane은 바뀌지 않는다.
    """

    structure_cfg = structure_config or primitive_plane.structure_config
    cfg = config or structure_cfg.slab
    tagging_cfg = tagging_config or structure_cfg.surface_tagging
    validation_cfg = structure_cfg.validation
    slab_purpose = SlabPurpose(purpose)
    term = primitive_plane.to_atoms()
    assert_canonical_primitive_plane(term, validation_config=validation_cfg)

    if slab_purpose is SlabPurpose.ADSORPTION:
        repeat = adsorption_repeat(
            term,
            cfg,
            validation_config=validation_cfg,
        )
        # 최신 adsorption 계보의 atom block 순서를 보존하기 위해 xy와 z 반복을
        # 두 단계로 수행한다. 한 번에 repeat하면 기하는 같아도 atom index 계보가
        # 달라질 수 있다.
        output = term.repeat((repeat[0], repeat[1], 1))
        if repeat[2] > 1:
            output = output.repeat((1, 1, repeat[2]))
    else:
        repeat = gamma_repeat(
            term,
            cfg,
            validation_config=validation_cfg,
        )
        output = term.repeat(repeat)

    z = output.positions[:, 2]
    cell = output.cell.array.copy()
    cell[2] = [0.0, 0.0, float(z.max() - z.min()) + cfg.vacuum_A]
    output.set_cell(cell, scale_atoms=False)
    output.center(axis=2)

    output.set_pbc(True)
    tagging_metadata: dict[str, object]
    if tag_surface:
        output, tagging_metadata = tag_surface_atoms(
            output,
            purpose=slab_purpose.value,
            config=tagging_cfg,
        )
    else:
        tagging_metadata = {"surface_tagging_applied": "not_requested"}
    output.info.update(
        {
            "structure_type": "slab",
            "slab_purpose": slab_purpose.value,
            "parent_structure_id": primitive_plane.surface_id,
            "repeat": repeat,
            "vacuum_A": cfg.vacuum_A,
            **tagging_metadata,
        }
    )

    return Slab(
        output,
        purpose=slab_purpose,
        surface_id=primitive_plane.surface_id,
        parent_structure_id=primitive_plane.surface_id,
        repeat=repeat,
        vacuum_A=cfg.vacuum_A,
        metadata={
            "bulk_id": primitive_plane.bulk_id,
            "oriented_bulk_id": primitive_plane.oriented_bulk_id,
            "miller": primitive_plane.miller,
            "t_idx": primitive_plane.t_idx,
            "shift": primitive_plane.shift,
            **tagging_metadata,
        },
        structure_config=structure_cfg,
    )



if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureConfig
