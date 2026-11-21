"""구조를 ARCAS 정준 좌표계로 옮기는 순수 변환.

이 모듈은 "좌표계를 어떻게 고정할 것인가"만 담당한다. 반복 횟수 계산이나 Slab 생성 같은
전진 변환은 :mod:`arcas.structures.builders`, 계약 검사는
:mod:`arcas.structures.structure_validation`, 역변환과 왕복 검증은
:mod:`arcas.structures.transforms`에 있다.

ARCAS 정준 surface frame의 정의는 다음과 같다.

```text
a  → +x 방향
b  → xy 평면 (b_y > 0)
a×b → +z 방향 (표면 법선)
c_z > 0
```

이 모듈은 어떤 구조도 제자리에서 바꾸지 않고 항상 새 객체를 돌려준다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def canonical_surface_frame_rotation(
    cell: np.ndarray,
    *,
    validation_config: "StructureValidationConfig | None" = None,
) -> np.ndarray:
    """임의 방향의 surface cell을 ARCAS 정준 방향으로 보내는 회전행렬을 계산한다.

    입력값
    ------
    cell
        shape이 ``(3, 3)``인 cell 행렬. 각 행이 a, b, c 벡터다.
    validation_config
        길이가 사실상 0인 vector를 거부할 수치 기준. ``None``이면 기본 YAML을 읽는다.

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
        from arcas.structures.structure_config import StructureValidationConfig

        validation_config = StructureValidationConfig.from_yaml()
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


def canonicalize_slab_unit(
    atoms: Atoms,
    *,
    align_top: bool = True,
    validation_config: "StructureValidationConfig | None" = None,
) -> Atoms:
    """임의 방향의 slab unit을 ARCAS 정준 좌표계로 변환한다.

    입력값
    ------
    atoms
        방향이 아직 정준화되지 않은 ASE ``Atoms``.
    align_top
        ``True``이면 최상단 원자의 Cartesian z가 ``c_z``가 되도록 전체 구조를
        평행이동한다. 기본값은 ``True``다. ``False``이면 방향만 회전한다.
    validation_config
        ``canonical_surface_frame_rotation``에 그대로 전달하는 수치 기준.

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


def canonicalize_periodic_c_origin(
    atoms: Atoms,
    *,
    decimals: int | None = None,
    config: "OrientationConfig | None" = None,
) -> tuple[Atoms, float]:
    """c 평행이동으로 periodic 구조의 원점을 결정론적으로 선택한다.

    입력값
    ------
    atoms
        c 방향 주기성이 살아 있는 ASE ``Atoms``.
    decimals
        후보 fractional c를 반올림할 자릿수. ``None``이면 YAML의
        ``c_origin_decimals``를 사용한다.
    config
        실행 시작 시 한 번 읽은 :class:`OrientationConfig`.

    기능
    ----
    각 원자의 wrapped fractional c를 원점 후보로 사용한다. 후보마다 모든 원자의
    상대 fractional 좌표 signature를 만든 뒤 사전식으로 가장 작은 것을 선택한다.
    입력 원자 배열 순서는 바꾸지 않는다.

    반환값
    ------
    ``(정준화된 새 Atoms, 적용한 fractional c shift)`` 순서쌍.
    """

    if config is None:
        from arcas.structures.structure_config import OrientationConfig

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


if TYPE_CHECKING:
    from arcas.structures.structure_config import (
        OrientationConfig,
        StructureValidationConfig,
    )
