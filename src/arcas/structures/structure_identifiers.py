"""사람이 읽을 수 있는 구조 ID와 원자 UID를 만드는 규칙."""

from __future__ import annotations

import math
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def normalize_miller(miller: tuple[int, int, int]) -> tuple[int, int, int]:
    """Miller index를 가장 짧은 정수비와 대표 부호로 정규화한다.

    입력값
    ------
    miller
        ``(h, k, l)`` 형태의 정수 세 개.

    기능
    ----
    세 성분의 최대공약수로 나누고, 처음 등장하는 0이 아닌 성분을 양수로
    맞춘다. 예를 들어 ``(2, 2, 0)``은 ``(1, 1, 0)``, ``(-1, 0, 1)``은
    ``(1, 0, -1)``이 된다.

    반환값
    ------
    정규화된 Miller index tuple.

    오류
    ----
    ``(0, 0, 0)``은 면을 정의하지 못하므로 ``ValueError``가 발생한다.
    """

    if len(miller) != 3:
        raise ValueError("miller must contain exactly three integers")
    values = tuple(int(value) for value in miller)
    if not any(values):
        raise ValueError("miller=(0, 0, 0) does not define a surface")

    divisor = reduce(math.gcd, (abs(value) for value in values))
    reduced = tuple(value // divisor for value in values)
    first_nonzero = next(value for value in reduced if value != 0)
    if first_nonzero < 0:
        reduced = tuple(-value for value in reduced)
    return reduced


def miller_token(miller: tuple[int, int, int]) -> str:
    """정규화된 Miller index를 ``h1k0l-1`` 형태로 반환한다.

    ``surface_id``/``oriented_bulk_id``처럼 **ID 문자열**에 넣을 때 쓴다. 경로와 파일명에
    안전하도록 괄호와 쉼표를 쓰지 않는다.
    """

    h, k, l = normalize_miller(miller)
    return f"h{h}k{k}l{l}"


def miller_text(miller: tuple[int, int, int]) -> str:
    """정규화된 Miller index를 ``(1,0,-1)`` 형태로 반환한다.

    legacy ``gamma_all.parquet``/``bulk_wulff.parquet``의 ``miller`` 컬럼 형식이다.
    **저장 컬럼**에는 이 형식을, **ID 문자열**에는 :func:`miller_token`을 쓴다.
    """

    h, k, l = normalize_miller(miller)
    return f"({h},{k},{l})"


def make_oriented_bulk_id(
    bulk_id: str | None,
    miller: tuple[int, int, int],
) -> str:
    """``{bulk_id}_{hkl}`` 형태의 OrientedBulk ID를 만든다.

    ``bulk_id``가 없으면 출처를 특정할 수 없으므로 오류로 중단한다.
    """

    if not bulk_id:
        raise ValueError("bulk_id is required when assigning oriented_bulk_id")
    return f"{bulk_id}_{miller_token(miller)}"


def make_surface_id(
    bulk_id: str | None,
    miller: tuple[int, int, int],
    t_idx: int,
    *,
    token: str = "t",
) -> str:
    """``{bulk_id}_{hkl}_{token}{t_idx}`` surface ID를 만든다.

    ``token`` 이 왜 필요한가
    ----------------------
    legacy DB의 ``t1``/``t2`` 는 "그 면에서 우리가 고른 2개 중 몇 번째" 라는 뜻이고, 그
    surface_id 들이 이미 학습 데이터·라벨·문서 전반에 박혀 있다. 중점 cut 으로 새로 만드는
    termination 에 다시 ``t1`` 을 붙이면 **같은 문자열이 두 뜻을 갖게 된다.**

    그래서 새 계보는 ``c`` (center cut) 를 쓴다. ``m`` 은 miller 와 헷갈려 피한다.
    """

    if not bulk_id:
        raise ValueError("bulk_id is required when assigning surface_id")
    if t_idx < 1:
        raise ValueError("t_idx must start at 1")
    if not token or not token.isalpha():
        raise ValueError("surface_id token must be a non-empty alphabetic string")
    return f"{bulk_id}_{miller_token(miller)}_{token}{t_idx}"


def stable_atom_order(
    atoms: Atoms,
    *,
    config: "IdentityConfig | None" = None,
) -> tuple[int, ...]:
    """원소와 wrapped fractional 좌표로 결정론적인 원자 순서를 계산한다.

    이 함수는 실제 ``Atoms``를 재정렬하지 않는다. UID serial을 안정적으로 부여할
    때만 사용한다.
    """

    if config is None:
        from arcas.structures.structure_config import IdentityConfig

        config = IdentityConfig.from_yaml()
    fractional = atoms.get_scaled_positions(wrap=True)
    numbers = atoms.numbers
    return tuple(
        sorted(
            range(len(atoms)),
            key=lambda index: (
                int(numbers[index]),
                round(float(fractional[index, 0]), config.atom_order_decimals),
                round(float(fractional[index, 1]), config.atom_order_decimals),
                round(float(fractional[index, 2]), config.atom_order_decimals),
                index,
            ),
        )
    )


def with_atom_uids(
    atoms: Atoms,
    namespace: str,
    *,
    config: "IdentityConfig | None" = None,
) -> Atoms:
    """원자 순서를 바꾸지 않고 ``atom_uid`` ASE array를 붙인 복사본을 만든다.

    UID는 ``{namespace}:a000001`` 형태다. 번호는 :func:`stable_atom_order`로
    결정하지만 UID array는 원래 원자 index 위치에 저장한다.
    """

    if not namespace:
        raise ValueError("a non-empty namespace is required for persistent atom UIDs")
    if config is None:
        from arcas.structures.structure_config import IdentityConfig

        config = IdentityConfig.from_yaml()
    output = atoms.copy()
    serial_width = max(config.atom_uid_serial_width, len(str(len(output))))
    uid_width = len(namespace) + len(":a") + serial_width
    atom_uids = np.empty(len(output), dtype=f"U{uid_width}")
    for serial, atom_index in enumerate(
        stable_atom_order(output, config=config),
        start=1,
    ):
        serial_token = str(serial).zfill(config.atom_uid_serial_width)
        atom_uids[atom_index] = f"{namespace}:a{serial_token}"

    if "atom_uid" in output.arrays:
        del output.arrays["atom_uid"]
    output.new_array("atom_uid", atom_uids)
    return output


if TYPE_CHECKING:
    from arcas.structures.structure_config import IdentityConfig
