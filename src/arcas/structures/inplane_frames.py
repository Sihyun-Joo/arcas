"""면내(xy) 기하 공통 함수: 방향 지정 해석, 2차원 격자 축소, 최소 image 거리, 회전.

flake 모양의 기준 방향, 조립(add_on)의 축 정렬과 거리 계산, 정합 supercell 탐색이 모두 이 모듈을
쓴다. 같은 계산이 모듈마다 따로 구현되지 않게 한 곳에 둔다.

방향 지정 형식
-------------
| 값 | 뜻 |
| --- | --- |
| ``"a"``, ``"b"`` | 구조의 ``frame_cell`` a 또는 b 벡터의 xy 성분 |
| ``"shortest"`` | ``frame_cell`` a, b가 만드는 면내 격자의 가장 짧은 벡터(+x에 가까운 것) |
| ``(u, v, w)`` 정수 3개 | 작업 conventional cell 기준 결정 방향 ``[uvw]``의 xy 투영 |
| ``(x, y)`` 실수 2개 | 구조 좌표계의 직교좌표 xy 방향 |
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from arcas.structures.equivalence import gauss_reduce_2d

DirectionSpec = Union[str, Sequence[float]]

#: 수치 0 판정(Å 또는 무차원). 물리 허용오차가 아니라 부동소수 비교용이다.
NUMERIC_EPS = 1e-9


# --------------------------------------------------------------------------- 2차원 격자
def reduced_basis(cell2d: np.ndarray) -> np.ndarray:
    """2차원 격자 기저를 Lagrange–Gauss 축소한 오른손 기저 ``(2, 2)``.

    :func:`arcas.structures.equivalence.gauss_reduce_2d`(반복 상한이 있어 항상 끝난다)를 쓰고,
    방향만 원래 기저와 같은 손잡이로 맞춘다.
    """

    basis = gauss_reduce_2d(np.asarray(cell2d, dtype=float)[:, :2])
    if basis[0, 0] * basis[1, 1] - basis[0, 1] * basis[1, 0] < 0.0:
        basis[1] = -basis[1]
    return basis


def pick_shortest(candidates: Sequence[np.ndarray]) -> np.ndarray:
    """후보 벡터(와 그 반대 방향) 중 가장 짧은 0이 아닌 벡터 하나를 격자 방향과 무관한 규칙으로 고른다.

    입력값: xy 또는 xyz 벡터 목록. 격자의 최단 벡터가 모두 들어 있어야 한다(축소 기저 b₀, b₁, b₀ ± b₁이면
    충분하다). 반환값: 고른 벡터. 0이 아닌 후보가 없으면 ``ValueError``.

    규칙
    ----
    1. 길이가 가장 짧은 벡터들 S(± 포함).
    2. S 안에서 반시계로 가장 가까운 다음 벡터까지의 각이 가장 작은 것. 격자 방향에 의존하지 않는 규칙이라,
       같은 2차원 격자를 어떻게 돌려 놓아도 대응하는 벡터(격자 대칭으로 연결된 것)를 고른다. 최단 벡터 둘이
       회전으로 연결되지 않는 rhombic 격자(예: bcc(110), 70.5°)에서 거울상 쪽을 고르는 것을 막는다.
    3. 그래도 여럿이면(격자 대칭으로 연결된 것들) +x와 이루는 각이 가장 작은 것(180° 주기), 그다음 x, y가 큰 것.

    flake 모양 방향, 입자 접촉면 frame, 방향 지정 ``"shortest"``가 이 규칙을 함께 쓴다.
    """

    pool = [np.asarray(v, dtype=float) for v in candidates if np.linalg.norm(v) > NUMERIC_EPS]
    if not pool:
        raise ValueError("no non-zero candidate vector")
    pool = pool + [-v for v in pool]
    lengths = np.array([np.linalg.norm(v) for v in pool])
    shortest = [v for v, length in zip(pool, lengths, strict=True) if length < lengths.min() + 1e-6]
    angles = np.array([angle_deg(v) for v in shortest])
    gaps = []
    for angle in angles:
        turn = (angles - angle) % 360.0
        turn = turn[turn > 1e-6]
        gaps.append(float(turn.min()) if len(turn) else 360.0)
    gaps = np.array(gaps)
    chosen = [v for v, gap in zip(shortest, gaps, strict=True) if gap < gaps.min() + 1e-6]
    return min(chosen, key=lambda v: (abs(((angle_deg(v) + 90.0) % 180.0) - 90.0), -v[0], -v[1]))


def shortest_vector(cell2d: np.ndarray) -> np.ndarray:
    """2차원 격자의 가장 짧은 0이 아닌 벡터(:func:`pick_shortest` 규칙)."""

    basis = reduced_basis(cell2d)
    return pick_shortest([basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1]])


def minimum_image_xy(delta: np.ndarray, cell2d: np.ndarray) -> np.ndarray:
    """면내 변위 ``delta (..., 2)``를 최소 image로 바꾼다(축소 기저 + 분율 wrap + 주변 9칸 비교).

    축소 기저에서 분율 좌표를 [−½, ½)로 접은 뒤 ±1 칸을 비교하면 임의의 2차원 격자에서 최소 image가
    보장된다. 기울어진 cell이나 cell 밖 멀리 있는 원자에도 맞다.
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


# --------------------------------------------------------------------------- 방향
def check_direction_spec(spec: DirectionSpec) -> str | tuple[float, ...]:
    """방향 지정 형식을 검사하고 저장용 형태(문자열 또는 tuple)로 돌려준다.

    형식은 모듈 docstring 표와 같다. :class:`~arcas.structures.heterostructure.Placement`는 만들 때,
    :func:`resolve_inplane_direction`은 해석할 때 이 함수 하나로 검사한다.

    오류: 모르는 문자열, 길이가 2·3이 아닌 벡터, 0 벡터, 유한하지 않은 값, 정수가 아닌 ``[u, v, w]``는 ``ValueError``.
    """

    if isinstance(spec, str):
        if spec not in ("a", "b", "shortest"):
            raise ValueError(f"unknown direction {spec!r}; use 'a', 'b', 'shortest', [u, v, w] or (x, y)")
        return spec
    values = np.asarray(spec, dtype=float)
    if values.shape not in ((2,), (3,)) or not np.all(np.isfinite(values)) or not np.any(values):
        raise ValueError("direction must be 'a', 'b', 'shortest', a non-zero finite (x, y) or [u, v, w]")
    if values.shape == (3,) and not np.allclose(values, np.round(values)):
        raise ValueError("a [uvw] direction needs three integers")
    return tuple(spec)


def resolve_inplane_direction(
    spec: DirectionSpec,
    *,
    frame_cell: np.ndarray | None,
    conventional_cell: np.ndarray | None,
) -> np.ndarray:
    """방향 지정을 xy 단위 벡터로 바꾼다.

    입력값
    ------
    spec
        모듈 docstring 표의 형식.
    frame_cell
        행 = a, b(, …)인 구조 좌표계 cell. ``"a"``, ``"b"``, ``"shortest"``에 필요하다.
    conventional_cell
        행 = 작업 conventional a, b, c(구조 좌표계). ``[uvw]``에 필요하다.

    반환값
    ------
    길이 1인 ``(2,)`` 벡터.

    오류
    ----
    필요한 cell이 없거나, 방향의 xy 투영이 0에 가까우면(면 법선과 나란함) ``ValueError``.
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
    """xy 벡터의 +x 기준 반시계 각도(°)."""

    return float(np.degrees(np.arctan2(vector[1], vector[0])))


def rotation_matrix_z(degrees: float) -> np.ndarray:
    """z축 둘레 반시계 회전 ``(3, 3)`` 행렬."""

    t = np.radians(degrees)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


def rotation_matrix_2d(degrees: float) -> np.ndarray:
    """2차원 반시계 회전 ``(2, 2)`` 행렬."""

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
    """원자 집합이 ``axis_xy``를 지나는 z축 둘레로 갖는 가장 큰 회전 대칭 차수(없으면 1).

    입력값
    ------
    positions, numbers
        원자 위치(Å)와 원자번호. 같은 원소끼리만 겹침을 본다.
    axis_xy
        회전축 xy(Å). 원자 위가 아니어도 된다(예: hollow 자리).
    tolerance_A
        돌린 원자가 같은 원소 원자와 이 거리 안에서 겹쳐야 대칭으로 본다.
    cell2d
        주면 면내 주기 구조(기판)로 보고 최소 image로 거리를 잰다. ``None``이면 유한 구조(flake).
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
                moved = rotated[numbers == z][start:start + 512]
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
