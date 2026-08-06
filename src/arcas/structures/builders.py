"""``PrimitivePlane``과 ``Slab`` 사이의 결정론적 구조 변환.

이 모듈의 물리 규칙은 다음 최신 검증 코드를 기준으로 한다.

``17_DB_reconsturction/08_Codes_for_Junho/``
``Codes_for_generated_prim_plane_terminated/prim_plane_slab.py``

과거 파일의 byte 배열을 재현하기 위한 legacy 원자 block 순서 보정은 포함하지 않는다.
이 보정은 물리 구조가 아니라 역사적 파일 형식에 속한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.primitive_plane import PrimitivePlane
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.tagging import SurfaceTaggingConfig, tag_surface_atoms


@dataclass(frozen=True, slots=True)
class SlabBuildConfig:
    """PrimitivePlane을 Slab으로 만들 때 사용하는 길이 설정.

    입력값
    ------
    min_ab_A
        adsorption slab의 a와 b가 각각 가져야 하는 최소 길이. 단위는 Å.
        gamma slab에는 적용하지 않는다. 기본 YAML 값은 8 Å.
    min_thickness_A
        vacuum을 제외한 slab 원자층의 최소 두께. 단위는 Å. 기본 YAML 값은 10 Å.
    vacuum_A
        periodic image 사이에 확보할 전체 z-vacuum. 단위는 Å. 기본 YAML 값은 15 Å.

    이 객체는 한 번 생성한 뒤 값을 바꿀 수 없다.
    """

    min_ab_A: float
    min_thickness_A: float
    vacuum_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SlabBuildConfig":
        """YAML 파일에서 Slab 길이 설정을 읽어 객체를 만든다.

        입력값
        ------
        path
            사용자 YAML 파일 경로. ``None``이면
            ``configs/structures/slab.yaml``을 읽습니다.

        기능
        ----
        YAML의 ``slab`` 항목에서 ``min_ab_A``, ``min_thickness_A``, ``vacuum_A``를
        읽고 실수로 변환합니다. src 코드에는 이 세 기본 숫자를 중복 저장하지 않습니다.

        반환값
        ------
        YAML 값이 들어 있는 새 :class:`SlabBuildConfig`.

        오류
        ----
        파일이나 필수 key가 없거나 값이 숫자가 아니면 명확한 오류가 발생합니다.
        """

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/slab.yaml")
            if path is None
            else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("slab")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'slab' mapping: {source}")

        required = ("min_ab_A", "min_thickness_A", "vacuum_A")
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing slab config keys {missing}: {source}")

        try:
            return cls(**{key: float(values[key]) for key in required})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Slab length values must be numbers: {source}") from exc

    def __post_init__(self) -> None:
        """세 길이 옵션이 모두 양수인지 자동으로 검사한다.

        사용자가 직접 호출하는 메소드는 아니다. ``SlabBuildConfig(...)``가 만들어진
        직후 Python이 자동으로 호출한다.
        """

        if self.min_ab_A <= 0.0:
            raise ValueError("min_ab_A must be positive")
        if self.min_thickness_A <= 0.0:
            raise ValueError("min_thickness_A must be positive")
        if self.vacuum_A <= 0.0:
            raise ValueError("vacuum_A must be positive")


def canonical_surface_frame_rotation(
    cell: np.ndarray,
    *,
    validation_config: "ValidationConfig | None" = None,
) -> np.ndarray:
    """임의 방향의 surface cell을 ARCAS 정준 방향으로 보내는 회전행렬을 계산한다.

    입력값
    ------
    cell
        shape이 ``(3, 3)``인 cell 행렬. 각 행이 a, b, c 벡터다.

    기능
    ----
    a를 +x 방향으로, ``a × b``를 +z 방향으로 보낸다. 그 결과 b는 xy 평면에
    놓인다. 길이와 각도는 바꾸지 않는 순수 회전이다.

    반환값
    ------
    shape ``(3, 3)``인 회전행렬.

    오류
    ----
    cell shape이 잘못되었거나 a/b가 surface 평면을 만들 수 없으면 오류가 발생한다.
    """

    if validation_config is None:
        from arcas.structures.settings import ValidationConfig

        validation_config = ValidationConfig.from_yaml()
    matrix = np.asarray(cell, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {matrix.shape}")

    a = matrix[0]
    normal = np.cross(matrix[0], matrix[1])
    a_norm = float(np.linalg.norm(a))
    normal_norm = float(np.linalg.norm(normal))
    if (
        a_norm < validation_config.zero_length_A
        or normal_norm < validation_config.zero_length_A
    ):
        raise ValueError("degenerate surface cell")

    e_x = a / a_norm
    e_z = normal / normal_norm
    e_y = np.cross(e_z, e_x)
    e_y /= float(np.linalg.norm(e_y))
    return np.stack([e_x, e_y, e_z], axis=0)


def rotate_atoms(atoms: Atoms, rotation: np.ndarray) -> Atoms:
    """원자 좌표와 cell을 같은 회전행렬로 함께 회전한다.

    입력값
    ------
    atoms
        회전할 ASE ``Atoms``.
    rotation
        ``canonical_surface_frame_rotation`` 등에서 얻은 ``(3, 3)`` 회전행렬.

    반환값
    ------
    회전된 새 ASE ``Atoms``. 입력 ``atoms``는 바뀌지 않는다.
    """

    rotated = atoms.copy()
    rotated.set_cell((rotation @ rotated.cell.array.T).T)
    rotated.set_positions((rotation @ rotated.positions.T).T)
    return rotated


def canonicalize_primitive_plane(
    atoms: Atoms,
    *,
    align_top: bool = True,
    validation_config: "ValidationConfig | None" = None,
) -> Atoms:
    """임의 방향의 primitive plane을 ARCAS 정준 좌표계로 변환한다.

    입력값
    ------
    atoms
        방향이 아직 정준화되지 않은 ASE ``Atoms``.
    align_top
        ``True``이면 최상단 원자의 Cartesian z가 ``c_z``가 되도록 전체 구조를
        평행이동한다. 기본값은 ``True``다. ``False``이면 방향만 회전한다.

    기능
    ----
    a를 +x, b를 xy 평면, 표면 법선을 +z로 맞추고 ``c_z > 0``을 보장한다.
    마지막으로 PBC를 ``[True, True, False]``로 설정한다.

    반환값
    ------
    정준화된 새 ASE ``Atoms``. 입력 구조는 바뀌지 않는다.
    """

    output = rotate_atoms(
        atoms,
        canonical_surface_frame_rotation(
            atoms.cell.array,
            validation_config=validation_config,
        ),
    )
    if float(output.cell.array[2, 2]) < 0.0:
        cell = output.cell.array.copy()
        cell[2] *= -1.0
        output.set_cell(cell, scale_atoms=False)
    if align_top:
        z = output.positions[:, 2]
        output.positions[:, 2] += float(output.cell.array[2, 2]) - float(z.max())
    output.set_pbc([True, True, False])
    return output


def assert_canonical_primitive_plane(
    atoms: Atoms,
    *,
    tolerance_A: float | None = None,
    validation_config: "ValidationConfig | None" = None,
) -> None:
    """ASE 구조가 PrimitivePlane 정준 규칙을 만족하는지 검사한다.

    입력값
    ------
    atoms
        검사할 ASE ``Atoms``.
    tolerance_A
        좌표와 cell 비교에서 허용할 작은 수치 오차. 단위는 Å이며 기본값은
        ``1e-8``이다. 이 값은 termination 원자를 합치는 tolerance가 아니다.

    검사 항목
    ---------
    - a가 +x 방향인지
    - b가 xy 평면에 있는지
    - ``a_x``, ``b_y``, ``c_z``가 양수인지
    - PBC가 ``[True, True, False]``인지
    - 최상단 원자가 ``z=c_z``에 있는지

    반환값
    ------
    문제가 없으면 아무 값도 반환하지 않는다. 위반하면 ``ValueError``가 발생한다.
    """

    if tolerance_A is None:
        if validation_config is None:
            from arcas.structures.settings import ValidationConfig

            validation_config = ValidationConfig.from_yaml()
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
    if abs(float(atoms.positions[:, 2].max()) - float(cell[2, 2])) > tolerance_A:
        raise ValueError("the top primitive-plane atom must be aligned with z=c_z")


def adsorption_repeat(
    atoms: Atoms,
    config: SlabBuildConfig | None = None,
    *,
    validation_config: "ValidationConfig | None" = None,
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
        from arcas.structures.settings import ValidationConfig

        validation_config = ValidationConfig.from_yaml()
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
    validation_config: "ValidationConfig | None" = None,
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
    기존 gamma DB 계보와 동일하게 primitive c vector의 길이 ``|c|``로 두께를
    계산한다. adsorption과 달리 a/b 방향으로는 반복하지 않는다.

    반환값
    ------
    ``(1, 1, nz)`` 형태의 세 정수.
    """

    cfg = config or SlabBuildConfig.from_yaml()
    if validation_config is None:
        from arcas.structures.settings import ValidationConfig

        validation_config = ValidationConfig.from_yaml()
    c_length = float(np.linalg.norm(np.asarray(atoms.cell.array)[2]))
    if c_length <= validation_config.zero_length_A:
        raise ValueError("degenerate primitive-plane c vector")
    nz = max(1, int(math.ceil(cfg.min_thickness_A / c_length)))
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
        slab을 만들 때 사용한 것과 같은 설정. ``None``이면 기본값을 사용한다.

    반환값
    ------
    기하 변환을 역적용한 새 :class:`PrimitivePlane`.

    주의
    ----
    ARCAS의 일반적인 역방향 기능은 최종적으로 부모 ID를 이용해 저장된 원본을 조회할
    예정이다. 이 함수는 현재 slab 생성 수학이 정확히 되돌아가는지 검증하기 위한 기능이다.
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


def round_trip_error(
    primitive_plane: PrimitivePlane,
    purpose: SlabPurpose | str = SlabPurpose.ADSORPTION,
    config: SlabBuildConfig | None = None,
) -> float:
    """PrimitivePlane → Slab → PrimitivePlane 왕복 오차를 계산한다.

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
    원래 구조와 복원 구조의 좌표/cell 성분 중 가장 큰 절대 차이. 단위는 Å.
    값이 0에 가까울수록 정확히 복원된 것이다.
    """

    slab = build_slab(
        primitive_plane,
        purpose=purpose,
        config=config,
        tag_surface=False,
    )
    recovered = reduce_slab_to_primitive_plane(slab, primitive_plane, config=config)
    original_atoms = primitive_plane.to_atoms(copy=False)
    recovered_atoms = recovered.to_atoms(copy=False)
    return max(
        float(np.abs(recovered_atoms.positions - original_atoms.positions).max()),
        float(np.abs(recovered_atoms.cell.array - original_atoms.cell.array).max()),
    )


if TYPE_CHECKING:
    from arcas.structures.settings import StructureConfig, ValidationConfig
