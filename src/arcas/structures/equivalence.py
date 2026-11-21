"""두 표면 구조가 물리적으로 같은 표면인지 판정한다.

무엇을 묻는 함수인가
------------------
ARCAS에는 "같은가"를 묻는 도구가 세 개 있고 서로 다른 질문을 한다. 혼동하면 안 된다.

| 도구 | 묻는 질문 | 방법 |
|---|---|---|
| :func:`arcas.storage.atoms_fingerprint` | **바이트가 같은가** | SHA-256 checksum |
| :func:`surfaces_equivalent` (이 모듈) | **물리적으로 같은 표면인가** | 정준화 + 원자 대응 |
| :func:`arcas.adsorption.deduplicate...` | **흡착 배치가 비슷한가** | SOAP 유사도 |

이 모듈은 가운데 칸이다. 원자 순서, 면내 평행이동, 진공 속 위치처럼 물리에 영향을 주지 않는
표현 차이를 무시하고, 실제 표면 구성이 같은지만 본다.

세 칸짜리 사다리를 한 번에 돌려준다
--------------------------------
"같은가?"는 사실 질문이 하나가 아니다. 진공만 15 Å과 20 Å으로 다른 두 slab은 **같은 표면이지만
다른 계산 cell**이다. 그래서 판정을 한 번만 하고 세 칸을 모두 돌려준 뒤, 호출부가 자기에게 필요한
칸을 고르게 한다.

```text
identical             원자 순서까지 그대로다              ← 재현 계산 검증
    ↑
cell_equivalent       계산 cell(진공·PBC 포함)도 같다     ← 계산 결과를 재사용해도 되는가
    ↑
material_equivalent   물질부가 같다, 진공 표현은 무시     ← 같은 표면인가
```

위 칸이 참이면 아래 칸도 반드시 참이다(구조적으로 보장한다).

무엇을 무시하는가 — 등가군
------------------------
| 연산 | 물리적 의미 | 기본값 |
|---|---|---|
| 원자 순서 재배열 | 파일 저장 순서일 뿐 | 항상 무시 |
| 면내 평행이동 | a·b 방향은 주기적 | 항상 무시 |
| 법선 평행이동 | 진공 속 위치는 임의 | 항상 무시 |
| 법선축 C2 회전 (uv → −uv) | 시료를 z축으로 180° 돌림 | 무시 |
| **위아래 뒤집기** | 천장/바닥 교환 | **금지** (``allow_normal_reversal``) |
| **면내 거울** | 거울상(엔안티오머) | **금지** (``allow_inplane_mirror``) |

기본값이 뒤집기 금지인 이유는 "어느 면이 천장인가"가 곧 흡착 결과이기 때문이다. γ(표면
에너지)는 대칭 slab의 양면 평균이라 뒤집어도 같으므로, γ 라벨을 옮길 때만
``allow_normal_reversal=True``를 쓴다.

⚠️ 뒤집기는 면내 반사를 **동반한다** (2026-08-09 수정)
--------------------------------------------------
슬랩을 위아래로 뒤집는 것은 **면내 축 둘레의 180° 회전**, 즉 proper rotation이다. 그 회전은
``z → −z``만 하는 것이 아니라 면내 좌표계의 손방향까지 함께 뒤집는다.

```text
물리적 뒤집기 = (z → −z) 와 (면내 det = −1) 을 **함께**   → 전체 det = +1, proper
z 만 뒤집기   =  z → −z 만                                → 전체 det = −1, improper (수평 거울)
```

그래서 ``reversed_normal``일 때는 면내 정수 변환도 ``det = −1``인 것을 써야 한다. 이것을
빠뜨리면, 같은 면을 반대쪽에서 기술한 두 구조가 **격자가 같은데도** Gram 비대각 부호가 반대라
``reason='cell'``로 기각된다. legacy ``primplane_lemat`` 와 ARCAS ``OrientedBulk`` 를 맞대는
작업에서 실제로 면의 약 10%가 여기 걸렸고, |a|·|b|·넓이는 소수점까지 같은데 사잇각만 보각
(θ ↔ 180°−θ)인 것이 그 지문이었다.

``allow_inplane_mirror=True``는 이와 별개로 **진짜 거울상까지** 같게 볼 때 쓴다. 에너지는
반사에 불변이지만 구조는 다르므로 기본값은 금지다.

면내 basis 재선택 — 2026-08-08 추가
--------------------------------
같은 격자를 ``(a, b)``로도 ``(a, a+b)``로도 표현할 수 있다. 예전에는 이 둘을 다르다고 판정하고
``reason='cell'``로 돌려주면서 "실제로 걸리는 사례가 나오면 그때 붙이면 된다"고 적어 두었다.
그 사례가 나왔다 — legacy ``primplane_lemat.db``의 cell과 ARCAS ``OrientedBulk``의 cell을
맞대어 γ 라벨을 옮기는 작업이 그것이다.

그래서 Gram 행렬을 **원소별로 대는 대신** 정수 변환이 하나라도 있는지를 묻는다.

```text
N · G_a · Nᵀ = G_b  인 정수 N (det = ±1) 을 전부 찾는다.
  N 은 b 의 basis 를 a 의 basis 의 정수 조합으로 적은 계수행렬이고,  b_j = Σ_i N_ji a_i
  따라서 면내 좌표는  uv_in_a = uv_b @ N.
```

원소별 비교가 왜 안 되는지가 중요하다. Gauss 축약은 회전에 따라 ``b`` 대신 ``-b``를 고를 수
있고, 그러면 Gram의 비대각 부호가 뒤집힌다. 같은 격자인데 원소별 비교가 실패한다
(실측: 무작위 3D 회전 80건 중 9건).

이때 ``N = -I``는 예전의 면내 C2 회전과 같으므로, 이 확장은 기존 판정을 **더 거칠게 만들 뿐
(더 병합) 쪼개지 않는다**.

Bulk(TTT)는 "깊이" 개념이 없어 알고리즘이 통째로 다르므로 여기서 다루지 않는다. 필요하면
pymatgen ``StructureMatcher``를 쓴다.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.canonicalize import canonical_surface_frame_rotation
from arcas.structures.structure_config import (
    EquivalenceConfig,
    StructureValidationConfig,
)

#: 사다리의 어느 칸에서 처음 막혔는지 나타내는 ``reason`` 값.
REASONS = (
    "atom_count",  # 원자 수가 다르다
    "composition",  # 원소(또는 원소+tag) 구성이 다르다
    "cell",  # 면내 cell이 다르다 — basis 재선택도 여기로 온다
    "thickness",  # 물질부 두께가 다르다
    "positions",  # 원자를 서로 대응시킬 수 없다
    "periodic_cell",  # 물질부는 같으나 계산 cell(진공/PBC)이 다르다
    "atom_order",  # cell까지 같으나 원자 순서가 다르다
)


@dataclass(frozen=True, slots=True)
class SurfaceEquivalence:
    """두 표면 구조 비교 결과. 사다리 세 칸과 그 판정의 근거를 함께 담는다.

    사다리
    -----
    ``material_equivalent`` → ``cell_equivalent`` → ``identical`` 순으로 엄격해지며, 위 칸이
    참이면 아래 칸도 반드시 참이다. **어느 칸을 볼지는 호출부가 명시적으로 고른다.** 일부러
    ``__bool__``을 정의하지 않았다. ``if result:``로 쓰면 어느 칸인지 코드에 드러나지 않는다.

    항목
    ----
    material_equivalent
        진공 표현을 무시하고 물질부가 같은가. "같은 표면인가"에 해당한다.
    cell_equivalent
        계산 cell 전체(진공 두께와 PBC 포함)까지 같은가. 계산 결과를 재사용해도 되는지의 기준.
    identical
        원자 순서까지 그대로인가. 재현 계산 검증용.
    reason
        사다리에서 처음 막힌 지점(:data:`REASONS` 중 하나). 세 칸이 모두 참이면 ``None``.
    mapping_error_A
        대응된 원자 쌍 중 가장 먼 거리. 값이 클수록 다른 구조다. 대응 자체가 불가능하면 ``inf``.
    cell_gram_error_A2
        면내 cell을 Gram 행렬(``ab @ ab.T``)로 비교한 최대 오차. Gram은 회전에 불변이므로
        좌표계 선택과 무관하게 "면내 격자가 같은가"만 본다.
    full_cell_error_A
        정준 frame에서 두 cell의 성분별 최대 차이. **어느 변형이 원자를 맞췄는지와 무관하게
        주어진 그대로의 두 계산 cell을 비교한다.**
    vacuum_difference_A
        두 구조의 진공 두께 차이(``c_z - 물질부 두께``). ``material_equivalent``인데
        ``cell_equivalent``가 아닐 때 원인을 바로 보여준다.
    normal_reversed, inplane_c2_applied
        b를 a에 맞추기 위해 실제로 적용한 변형.
    permutation
        ``b``의 i번째 원자가 ``a``의 ``permutation[i]``번째 원자에 대응한다. 원자별 물성(force,
        tag, magmom)을 두 구조 사이에서 옮길 때 쓸 수 있다. 대응에 실패하면 ``None``.
    """

    material_equivalent: bool
    cell_equivalent: bool
    identical: bool

    reason: str | None
    mapping_error_A: float
    cell_gram_error_A2: float
    full_cell_error_A: float
    vacuum_difference_A: float

    normal_reversed: bool
    inplane_c2_applied: bool
    permutation: tuple[int, ...] | None

    #: b의 축약 basis를 a의 축약 basis로 옮긴 정수 변환 ``N``. 대응에 실패하면 ``None``.
    #: ``inplane_c2_applied``는 ``N == -I``인 경우이므로 이 값의 특수한 경우다.
    inplane_transform: tuple[tuple[int, int], tuple[int, int]] | None = None
    #: ``N``의 determinant가 -1이었는가 (면내 거울). ``allow_inplane_mirror=True``일 때만 True.
    inplane_mirrored: bool = False


def _as_atoms(structure: Any) -> Atoms:
    """ARCAS 구조 객체와 raw ``Atoms``를 모두 받아 ``Atoms``로 통일한다.

    legacy DB에서 읽은 구조는 ARCAS 객체가 아니라 raw ``Atoms``다. legacy 대조가 이 함수의
    주요 용도 중 하나이므로 둘 다 받는다.
    """

    if isinstance(structure, Atoms):
        return structure
    to_atoms = getattr(structure, "to_atoms", None)
    if callable(to_atoms):
        return to_atoms(copy=False)
    raise TypeError(
        "expected an ase.Atoms or an ARCAS structure with .to_atoms(), got "
        f"{type(structure).__name__}"
    )


def _label_codes(
    a_atoms: Atoms,
    b_atoms: Atoms,
    *,
    match_tags: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """두 구조의 원자를 비교 가능한 dense 정수 label로 바꾼다.

    ``match_tags=True``면 (원자번호, tag) 쌍을 하나의 label로 본다. 탄화물 표면 위의 CO처럼
    흡착종 C와 표면 C를 원소만으로는 구분할 수 없는 경우에 필요하다.

    두 구조를 합쳐서 한 번에 encoding하므로 같은 (원자번호, tag)에는 항상 같은 code가 붙는다.
    """

    def raw(atoms: Atoms) -> np.ndarray:
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        if not match_tags:
            return numbers[:, None]
        tags = np.asarray(atoms.get_tags(), dtype=np.int64)
        return np.stack([numbers, tags], axis=1)

    a_raw, b_raw = raw(a_atoms), raw(b_atoms)
    _, codes = np.unique(np.concatenate([a_raw, b_raw], axis=0), axis=0, return_inverse=True)
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    return codes[: len(a_raw)], codes[len(a_raw) :]


def gauss_reduce_2d(matrix: np.ndarray) -> np.ndarray:
    """2D basis를 Lagrange-Gauss 축약한다 (가장 짧은 두 벡터).

    같은 격자를 만드는 basis는 무한히 많지만, 축약 결과의 Gram 행렬은 (부호와 순서를 빼면)
    유일하다. 그래서 축약을 먼저 한 뒤 정수 변환을 찾으면 탐색 범위가 ±2로 충분해진다.
    """

    matrix = np.asarray(matrix, dtype=np.float64)
    u, v = matrix[0].copy(), matrix[1].copy()
    if u @ u > v @ v:
        u, v = v, u
    for _ in range(100):
        mu = round(float(u @ v) / float(u @ u))
        v = v - mu * u
        if u @ u <= v @ v:
            break
        u, v = v, u
    return np.array([u, v])


@functools.lru_cache(maxsize=8)
def _unimodular_candidates(transform_range: int) -> np.ndarray:
    """``det = ±1``인 2×2 정수 행렬 전부. gram과 무관하므로 한 번만 만들어 재사용한다."""

    span = range(-transform_range, transform_range + 1)
    matrices = [
        np.array(values, dtype=np.float64).reshape(2, 2)
        for values in itertools.product(span, repeat=4)
    ]
    return np.array([m for m in matrices if abs(round(float(np.linalg.det(m)))) == 1])


def inplane_isomorphisms(
    gram: np.ndarray,
    target: np.ndarray,
    *,
    config: EquivalenceConfig,
    allow_mirror: bool,
) -> tuple[list[np.ndarray], float]:
    """``N · gram · Nᵀ = target``인 정수 변환 ``N``들과, 가장 작은 잔차를 돌려준다.

    입력값
    ------
    gram
        **기준(a)** 축약 basis의 Gram 행렬.
    target
        **후보(b)** 축약 basis의 Gram 행렬.
    allow_mirror
        ``det(N) = -1``(면내 거울)을 허용할지. 면내 거울은 3D에서 improper 연산이라 카이랄
        표면에서는 거울상을 만든다. 그래서 기본은 금지이고, γ처럼 거울상과 값이 같은 물성에서만
        연다.

    반환값
    ------
    ``(N 목록, 최소 잔차 Å²)``. 목록이 비어 있으면 두 면내 격자는 다른 격자다. 잔차는 목록이
    비었을 때도 "얼마나 어긋났는지"를 보고하기 위해 함께 돌려준다.

    주의
    ----
    방향을 틀리기 쉽다. ``b_j = Σ_i N_ji a_i`` 규약이므로 면내 좌표 변환은 ``uv_in_a = uv_b @ N``
    이고, 길이 보존 조건의 좌변이 **a**의 Gram이다. 반대로 적으면 육방계처럼 대칭이 높은
    격자에서 같은 구조를 다르다고 판정한다.
    """

    candidates = _unimodular_candidates(config.inplane_transform_range)
    products = np.einsum("kij,jl,kml->kim", candidates, gram, candidates)
    residuals = np.abs(products - target).reshape(len(candidates), -1).max(axis=1)
    hits = np.flatnonzero(residuals <= config.inplane_gram_tolerance_A2)
    output = [candidates[index] for index in hits]
    if not allow_mirror:
        output = [m for m in output if round(float(np.linalg.det(m))) == 1]
    # 회전(det=+1)을 거울보다, 항등에 가까운 것을 먼저 시도한다. 판정은 순서와 무관하지만
    # 굳이 거울로 맞췄다고 보고하지 않기 위해서다.
    output.sort(
        key=lambda m: (
            -round(float(np.linalg.det(m))),
            float(np.abs(m - np.eye(2)).sum()),
        )
    )
    return output, float(residuals.min(initial=float("inf")))


def _canonical_frame(
    atoms: Atoms,
    *,
    validation_config: StructureValidationConfig,
    config: EquivalenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """구조를 ARCAS 정준 surface frame으로 회전시켜 (cell, positions)를 돌려준다.

    ⚠️ 핸들니스를 먼저 맞춘다. :func:`canonical_surface_frame_rotation` 은 ``a × b`` 를 +z 로
    보내므로, ``(a, b)`` 를 반대로 적어 둔 cell(즉 ``c·(a × b) < 0``)은 회전만으로 **위아래가
    뒤집힌다.** 원자는 하나도 안 움직였고 어느 vector 를 ``a`` 라 부를지만 다른데도 "다른
    표면"으로 판정되는 것이다.

    그래서 회전 전에 ``a`` 와 ``b`` 의 이름을 맞바꾼다. 순수한 라벨 교환이라 격자도 원자도
    바뀌지 않고, 남는 basis 자유도는 :func:`inplane_isomorphisms` 가 흡수한다.
    """

    matrix = np.asarray(atoms.cell.array, dtype=np.float64)
    if float(np.dot(matrix[2], np.cross(matrix[0], matrix[1]))) < 0.0:
        matrix = matrix[[1, 0, 2]]
    rotation = canonical_surface_frame_rotation(
        matrix,
        validation_config=validation_config,
    )
    cell = (rotation @ matrix.T).T
    positions = (rotation @ np.asarray(atoms.positions, dtype=np.float64).T).T
    if abs(float(np.linalg.det(cell[:2, :2]))) < config.degenerate_area_tolerance_A2:
        raise ValueError("degenerate in-plane surface cell: cannot compare surfaces")
    return cell, positions


@dataclass(frozen=True, slots=True)
class PreparedSurface:
    """비교 직전까지 끝내 둔 구조. **같은 구조를 여러 번 비교할 때** 재사용한다.

    왜 필요한가
    ----------
    :func:`surfaces_equivalent` 는 호출마다 두 구조를 정준 frame으로 회전시키고 basis를
    축약한다. N개를 서로 비교하면 같은 계산이 O(N^2)번 반복된다. termination 중복 제거처럼
    한 묶음 안에서 전부 비교하는 경우에는 구조당 한 번이면 충분하다.

    실측(면 40개, 절단 29.1개): 쌍 하나당 ``_canonical_frame`` 2회가 14%,
    ``inplane_isomorphisms`` 가 7%를 차지했다.
    """

    atoms: Atoms
    cell: np.ndarray
    positions: np.ndarray
    basis: np.ndarray
    gram: np.ndarray
    extents: "SurfaceExtents"
    #: 천장에서 아래로 잰 원자 깊이를 오름차순 정렬한 것. 정밀 비교 전 사전분류에 쓴다
    #: (:func:`profiles_may_match`).
    depth_profile: np.ndarray


def prepare_surface(
    structure: Any,
    *,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> PreparedSurface:
    """구조 하나를 :class:`PreparedSurface` 로 만든다 (정준 frame + 축약 basis)."""

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    atoms = _as_atoms(structure)
    cell, positions = _canonical_frame(atoms, validation_config=validation, config=cfg)
    basis = gauss_reduce_2d(cell[:2, :2])
    heights = positions[:, 2] if len(positions) else np.zeros(0)
    return PreparedSurface(
        atoms=atoms,
        cell=cell,
        positions=positions,
        basis=basis,
        gram=basis @ basis.T,
        extents=_extents(cell, positions),
        depth_profile=np.sort(heights.max() - heights) if len(heights) else heights,
    )


def profiles_may_match(
    left: PreparedSurface,
    right: PreparedSurface,
    *,
    config: EquivalenceConfig,
    allow_normal_reversal: bool,
) -> bool:
    """두 구조가 **같을 가능성이 있는가**를 원자 높이만으로 1000배 싸게 판정한다.

    왜 높이만 봐도 되는가
    -------------------
    비교자가 허용하는 연산 — 정준 frame 회전, 면내 정수 변환, 면내 평행이동 — 은 전부 법선
    방향 높이를 바꾸지 않는다. 그러므로 **높이 분포가 같은 것은 두 구조가 같기 위한
    필요조건**이다. 이것이 어긋나면 정밀 비교를 할 필요조차 없다.

    왜 반올림(해시 버킷)을 쓰지 않는가
    -------------------------------
    허용오차가 반올림 경계에 걸리기 때문이다. 같은 구조라도 높이가 미세하게 다를 수 있는데,
    하필 그 차이가 경계를 넘으면 서로 다른 버킷에 떨어져 **같은 구조를 다르다고 판정**한다
    (실측: 1,989 class 중 2건). 그래서 정렬한 배열을 허용오차 폭으로 직접 맞대 본다.

    왜 정렬한 배열을 원소별로 비교해도 되는가
    ------------------------------------
    두 구조의 원자가 1:1로 ``position_tolerance_A`` 안에서 대응된다면, 정렬한 높이 배열도
    원소별로 그 안에 든다(정렬은 L∞에서 1-Lipschitz). 깊이는 ``천장 - 높이`` 라 천장 쪽
    오차가 한 번 더 실리므로 폭을 두 배로 잡는다.

    입력값
    ------
    left, right
        비교할 두 :class:`PreparedSurface`.
    config
        ``position_tolerance_A`` 를 여기서 읽는다.
    allow_normal_reversal
        참이면 ``right`` 를 위아래 뒤집은 경우도 후보로 본다.

    반환값
    ------
    ``False`` 면 두 구조는 **확실히 다르다**. ``True`` 는 "정밀 비교를 해 볼 만하다" 일 뿐
    같다는 뜻이 아니다 — 면내 배치는 높이에 드러나지 않는다.
    """

    a, b = left.depth_profile, right.depth_profile
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    band = 2.0 * config.position_tolerance_A
    if float(np.abs(a - b).max()) <= band:
        return True
    if not allow_normal_reversal:
        return False
    # 뒤집으면 "천장에서 잰 깊이" 가 "바닥에서 잰 높이" 가 된다.
    flipped = right.extents.material_thickness_A - b[::-1]
    return float(np.abs(a - flipped).max()) <= band


@dataclass(frozen=True, slots=True)
class SurfaceExtents:
    """정준 frame에서 잰 표면 구조의 법선 방향 치수.

    material_thickness_A
        가장 아래 원자와 가장 위 원자의 법선 방향 거리. 실제 물질이 차지하는 두께다.
    cell_height_A
        cell c vector의 법선 성분 ``|c_z|``. 계산 cell 전체의 높이다.
    vacuum_A
        ``cell_height_A - material_thickness_A``. 물질 위아래에 남은 빈 공간이다.
    """

    material_thickness_A: float
    cell_height_A: float
    vacuum_A: float


def surface_extents(
    structure: Any,
    *,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> SurfaceExtents:
    """표면 구조의 물질부 두께와 진공 두께를 잰다.

    좌표계 선택과 무관한 값을 얻기 위해 먼저 ARCAS 정준 frame으로 회전시킨다. 기울어진 cell의
    ``|c|``와 실제 높이 ``c_z``가 다르다는 점이 여기서 중요하다 — 이 함수는 항상 **높이**를 잰다.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    atoms = _as_atoms(structure)
    cell, positions = _canonical_frame(atoms, validation_config=validation, config=cfg)
    return _extents(cell, positions)


def _extents(cell: np.ndarray, positions: np.ndarray) -> SurfaceExtents:
    """이미 정준 frame으로 옮긴 좌표에서 치수를 잰다(내부용, 재회전 없음)."""

    thickness = float(np.ptp(positions[:, 2])) if len(positions) else 0.0
    height = abs(float(cell[2, 2]))
    return SurfaceExtents(
        material_thickness_A=thickness,
        cell_height_A=height,
        vacuum_A=height - thickness,
    )


def _integer_determinant(matrix: np.ndarray | None) -> int:
    """2×2 정수 변환의 행렬식. 성분이 정수라 값은 정확히 ``+1`` 또는 ``-1`` 이다.

    ``None`` (변환 없음 = 항등) 은 ``+1`` 로 본다.
    """

    if matrix is None:
        return 1
    return int(round(float(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0])))


def _variant_coordinates(
    basis: np.ndarray,
    positions: np.ndarray,
    *,
    reversed_normal: bool,
    transform: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """정준 frame 좌표를 (면내 분수좌표 uv, 표면으로부터의 깊이 depth)로 바꾼다.

    - ``basis``는 그 구조의 **축약된** 면내 basis(2×2 Cartesian)다. 축약을 먼저 하므로
      basis 재선택이 uv 표현에 섞여 들어오지 않는다.
    - ``uv``는 ``[0, 1)``로 감아 면내 평행이동의 주기성을 반영한다.
    - ``transform``은 후보의 basis를 기준의 basis로 옮기는 정수 변환 ``N``이다
      (``uv_in_a = uv_b @ N``). 기준 쪽은 ``None``으로 둔다. 예전의 ``inplane_c2=True``는
      ``N = -I``에 해당한다.
    - ``depth``는 천장에서 아래로 잰 거리다. 진공 속 절대 위치가 아니라 표면 기준 상대
      위치이므로 법선 방향 평행이동이 자동으로 무시된다.
    - ``reversed_normal``이면 바닥에서 위로 재어 위아래를 뒤집는다.
    """

    uv = positions[:, :2] @ np.linalg.inv(basis)
    if transform is not None:
        uv = uv @ transform
    uv = uv - np.floor(uv)
    z = positions[:, 2]
    depth = (z - float(z.min())) if reversed_normal else (float(z.max()) - z)
    return uv, depth


def _pair_distances(
    cand_uv: np.ndarray,
    cand_depth: np.ndarray,
    ref_uv: np.ndarray,
    ref_depth: np.ndarray,
    translation: np.ndarray,
    ref_ab: np.ndarray,
) -> np.ndarray:
    """면내 주기성을 고려한 후보 × 기준 원자 거리 행렬을 만든다."""

    duv = cand_uv[:, None, :] + translation - ref_uv[None, :, :]
    duv -= np.round(duv)  # 가장 가까운 periodic image 를 고른다
    dxy = duv @ ref_ab
    dd = cand_depth[:, None] - ref_depth[None, :]
    return np.sqrt(np.sum(dxy * dxy, axis=2) + dd * dd)


def _mapping_error(
    ref_codes: np.ndarray,
    ref_uv: np.ndarray,
    ref_depth: np.ndarray,
    ref_ab: np.ndarray,
    cand_codes: np.ndarray,
    cand_uv: np.ndarray,
    cand_depth: np.ndarray,
    *,
    tolerance: float,
) -> tuple[float, np.ndarray | None]:
    """한 변형에 대해 두 구조의 원자를 대응시키고 (최악 거리, 대응표)를 돌려준다.

    두 단계로 나눠 값싼 쪽을 먼저 시도한다.

    1. **순서 유지 매칭** — 원자 순서가 이미 같다고 보고 첫 원자로 평행이동만 맞춘다. O(N).
       ARCAS 내부에서 만든 구조끼리는 대개 여기서 끝난다.
    2. **Hungarian 매칭** — 1이 실패하면 원소별로 최적 대응을 푼다. 이때 anchor는 **가장 희귀한
       원소**로 고른다. 시도할 평행이동 후보 수가 그 원소의 개수만큼으로 줄기 때문이다.
    """

    if len(ref_codes) == 0:
        return 0.0, np.empty(0, dtype=np.int64)

    if np.array_equal(ref_codes, cand_codes):
        translation = ref_uv[0] - cand_uv[0]
        distances = _pair_distances(
            cand_uv, cand_depth, ref_uv, ref_depth, translation, ref_ab
        )
        ordered = float(np.diagonal(distances).max(initial=0.0))
        if ordered <= tolerance:
            return ordered, np.arange(len(ref_codes), dtype=np.int64)
    else:
        ordered = float("inf")

    species = np.unique(ref_codes)
    anchor_code = min(species, key=lambda code: int(np.count_nonzero(ref_codes == code)))
    candidate_anchor = int(np.flatnonzero(cand_codes == anchor_code)[0])

    best = ordered
    best_permutation: np.ndarray | None = (
        np.arange(len(ref_codes), dtype=np.int64) if np.isfinite(ordered) else None
    )
    from scipy.optimize import linear_sum_assignment

    for reference_anchor in np.flatnonzero(ref_codes == anchor_code):
        translation = ref_uv[reference_anchor] - cand_uv[candidate_anchor]
        permutation = np.empty(len(ref_codes), dtype=np.int64)
        worst = 0.0
        complete = True
        for code in species:
            ref_indices = np.flatnonzero(ref_codes == code)
            cand_indices = np.flatnonzero(cand_codes == code)
            distances = _pair_distances(
                cand_uv[cand_indices],
                cand_depth[cand_indices],
                ref_uv[ref_indices],
                ref_depth[ref_indices],
                translation,
                ref_ab,
            )
            rows, columns = linear_sum_assignment(distances)
            permutation[cand_indices[rows]] = ref_indices[columns]
            worst = max(worst, float(distances[rows, columns].max(initial=0.0)))
            if worst >= best:
                # 이미 지금까지의 최선보다 나쁘다. 나머지 원소는 풀 필요가 없다.
                complete = False
                break
        if complete and worst < best:
            best, best_permutation = worst, permutation
        if best <= tolerance:
            break
    return best, best_permutation


def surfaces_equivalent(
    a: Any,
    b: Any,
    *,
    allow_normal_reversal: bool = False,
    allow_inplane_mirror: bool = False,
    match_tags: bool = False,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> SurfaceEquivalence:
    """두 표면 구조가 물리적으로 같은 표면인지 판정한다.

    입력값
    ------
    a, b
        비교할 두 구조. :class:`~arcas.structures.SlabUnit`,
        :class:`~arcas.structures.Slab`, ``AdsorbateSlab`` 같은 ARCAS 표면 구조 객체나 raw
        ``ase.Atoms``를 받는다. **a가 기준이고 b를 a에 맞춘다.**
    allow_normal_reversal
        위아래 뒤집기를 허용할지. γ 비교에서만 ``True``로 둔다. 기본값 ``False``는 천장을
        보존한다(모듈 docstring의 등가군 표 참고).
    allow_inplane_mirror
        면내 거울(``det(N) = -1``)을 같은 표면으로 볼지. 면내 거울도 3D에서는 improper라
        카이랄 표면에서 거울상을 만들므로 기본은 ``False``다. 면내 basis 재선택(a↔b 교환,
        shear)은 ``det = +1``이면 되므로 이 값과 무관하게 항상 허용된다.
    match_tags
        원소뿐 아니라 ASE tag까지 같아야 같은 원자로 볼지. AdsorbateSlab 비교에 필요하다.
    config, validation_config
        허용 오차 설정. ``None``이면 기본 YAML을 읽는다. 여러 쌍을 비교할 때는 한 번 만들어
        넘기는 편이 빠르다.

    반환값
    ------
    :class:`SurfaceEquivalence`. 사다리 세 칸과 판정 근거를 함께 담는다.

    오류
    ----
    면내 cell의 넓이가 사실상 0이면 분수좌표를 만들 수 없어 ``ValueError``를 낸다. 이는 "다른
    구조"가 아니라 "비교할 수 없는 입력"이므로 판정 결과로 감추지 않는다.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    return _compare(
        prepare_surface(a, config=cfg, validation_config=validation),
        prepare_surface(b, config=cfg, validation_config=validation),
        allow_normal_reversal=allow_normal_reversal,
        allow_inplane_mirror=allow_inplane_mirror,
        match_tags=match_tags,
        config=cfg,
    )


def _compare(
    a_prepared: PreparedSurface,
    b_prepared: PreparedSurface,
    *,
    allow_normal_reversal: bool,
    allow_inplane_mirror: bool,
    match_tags: bool,
    config: EquivalenceConfig,
    transforms: "list[np.ndarray] | None" = None,
    gram_residual: float | None = None,
) -> SurfaceEquivalence:
    """이미 준비된 두 구조를 비교한다 — :func:`surfaces_equivalent` 의 본체.

    ``transforms`` 를 넘기면 면내 정수 변환 탐색을 건너뛴다. 한 묶음 안의 구조들이 모두 같은
    cell 을 가질 때(예: 한 OrientedBulk 의 여러 절단) 그 탐색 결과가 매번 같기 때문이다.
    """

    cfg = config
    a_atoms, b_atoms = a_prepared.atoms, b_prepared.atoms

    def outcome(
        reason: str | None,
        *,
        material: bool = False,
        cell: bool = False,
        identical: bool = False,
        mapping_error: float = float("inf"),
        gram_error: float = float("inf"),
        cell_error: float = float("inf"),
        vacuum_difference: float = float("nan"),
        reversed_normal: bool = False,
        transform: np.ndarray | None = None,
        permutation: np.ndarray | None = None,
    ) -> SurfaceEquivalence:
        matrix = None if transform is None else np.asarray(transform, dtype=np.float64)
        return SurfaceEquivalence(
            material_equivalent=material,
            cell_equivalent=cell,
            identical=identical,
            reason=reason,
            mapping_error_A=mapping_error,
            cell_gram_error_A2=gram_error,
            full_cell_error_A=cell_error,
            vacuum_difference_A=vacuum_difference,
            normal_reversed=reversed_normal,
            # 예전 어휘 보존: 면내 C2 회전은 N = -I 인 경우다.
            inplane_c2_applied=bool(
                matrix is not None and np.array_equal(matrix, -np.eye(2))
            ),
            permutation=None if permutation is None else tuple(int(i) for i in permutation),
            inplane_transform=(
                None
                if matrix is None
                else tuple(tuple(int(v) for v in row) for row in matrix)
            ),
            # 전체 연산이 improper(거울상)인가. 뒤집기는 그 자체로 면내 det=-1 을 동반하므로
            # 변환의 det 만 보면 안 되고 뒤집기 부호와 곱해야 한다.
            #   안 뒤집음 + det=-1  → 거울상               뒤집음 + det=-1 → 물리적 뒤집기
            #   안 뒤집음 + det=+1  → 회전                 뒤집음 + det=+1 → 거울상
            inplane_mirrored=bool(
                matrix is not None
                and _integer_determinant(matrix) * (-1 if reversed_normal else 1) == -1
            ),
        )

    # ── 1. 값싼 관문: 원자 수와 구성 ──────────────────────────────────────────
    if len(a_atoms) != len(b_atoms):
        return outcome("atom_count")
    a_codes, b_codes = _label_codes(a_atoms, b_atoms, match_tags=match_tags)
    if not np.array_equal(np.sort(a_codes), np.sort(b_codes)):
        return outcome("composition")

    # ── 2. 정준 frame과 cell 비교 ────────────────────────────────────────────
    a_cell, a_positions = a_prepared.cell, a_prepared.positions
    b_cell, b_positions = b_prepared.cell, b_prepared.positions
    a_basis, b_basis = a_prepared.basis, b_prepared.basis
    # 면내 격자 비교. Gram은 회전에 불변이지만 **basis 선택에는 불변이 아니므로**
    # 축약을 먼저 하고, 그래도 남는 부호·순서 자유도는 정수 변환 탐색으로 흡수한다.
    if transforms is None:
        transforms, gram_error = inplane_isomorphisms(
            a_prepared.gram,
            b_prepared.gram,
            config=cfg,
            # 뒤집기를 허용하면 det=-1 변환도 **필요하다**. 물리적 뒤집기가 면내 반사를
            # 동반하기 때문이다 (모듈 docstring 참고). 거울 허용과는 별개의 이유다.
            allow_mirror=allow_inplane_mirror or allow_normal_reversal,
        )
    else:
        gram_error = 0.0 if gram_residual is None else gram_residual
    full_cell_error = float(np.max(np.abs(a_cell - b_cell)))
    same_pbc = bool(np.array_equal(np.asarray(a_atoms.pbc), np.asarray(b_atoms.pbc)))

    a_extents, b_extents = a_prepared.extents, b_prepared.extents
    vacuum_difference = abs(a_extents.vacuum_A - b_extents.vacuum_A)

    if not transforms:
        return outcome(
            "cell",
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
        )
    if (
        abs(a_extents.material_thickness_A - b_extents.material_thickness_A)
        > cfg.position_tolerance_A
    ):
        return outcome(
            "thickness",
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
        )

    # ── 3. 허용된 변형을 하나씩 시도해 원자를 대응시킨다 ────────────────────────
    # 변형은 (위아래 뒤집기) × (면내 정수 변환 N) 의 곱집합이다. N 에는 항등, 예전의 면내 C2
    # 회전(-I), 그리고 basis 재선택(a↔b 교환, shear)이 모두 들어 있다.
    a_uv, a_depth = _variant_coordinates(a_basis, a_positions, reversed_normal=False)
    reversals: Sequence[bool] = (False, True) if allow_normal_reversal else (False,)

    best_error = float("inf")
    best: tuple[bool, np.ndarray | None, np.ndarray | None] = (False, None, None)
    for reversed_normal in reversals:
        # 뒤집으면 면내 손방향도 함께 뒤집힌다. 그래야 전체가 proper rotation 이 된다.
        # 거울까지 허용한 경우에만 이 짝을 풀어 준다.
        required_determinant = -1 if reversed_normal else 1
        for transform in transforms:
            if (
                not allow_inplane_mirror
                and _integer_determinant(transform) != required_determinant
            ):
                continue
            b_uv, b_depth = _variant_coordinates(
                b_basis,
                b_positions,
                reversed_normal=reversed_normal,
                transform=transform,
            )
            error, permutation = _mapping_error(
                a_codes,
                a_uv,
                a_depth,
                a_basis,
                b_codes,
                b_uv,
                b_depth,
                tolerance=cfg.position_tolerance_A,
            )
            if error < best_error:
                best_error, best = error, (reversed_normal, transform, permutation)
            if best_error <= cfg.position_tolerance_A:
                break
        if best_error <= cfg.position_tolerance_A:
            break
    reversed_normal, transform, permutation = best

    material = best_error <= cfg.position_tolerance_A
    if not material:
        return outcome(
            "positions",
            mapping_error=best_error,
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
            reversed_normal=reversed_normal,
            transform=transform,
            permutation=permutation,
        )

    # ── 4. 사다리 윗칸: 계산 cell과 원자 순서 ─────────────────────────────────
    cell_equivalent = full_cell_error <= cfg.cell_tolerance_A and same_pbc
    identical = bool(
        cell_equivalent
        and permutation is not None
        and np.array_equal(permutation, np.arange(len(a_atoms)))
        and float(np.max(np.abs(a_positions - b_positions), initial=0.0))
        <= cfg.identical_tolerance_A
        and full_cell_error <= cfg.identical_tolerance_A
    )
    reason = None if identical else ("periodic_cell" if not cell_equivalent else "atom_order")
    return outcome(
        reason,
        material=True,
        cell=cell_equivalent,
        identical=identical,
        mapping_error=best_error,
        gram_error=gram_error,
        cell_error=full_cell_error,
        vacuum_difference=vacuum_difference,
        reversed_normal=reversed_normal,
        transform=transform,
        permutation=permutation,
    )


def deduplicate_surfaces(
    structures: "Sequence[Any]",
    *,
    allow_normal_reversal: bool = False,
    allow_inplane_mirror: bool = False,
    match_tags: bool = False,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[list[int], dict[int, int]]:
    """여러 구조에서 **물리적으로 다른 것만** 골라낸다.

    입력값
    ------
    structures
        같은 묶음에서 비교할 구조들. ``Atoms`` 든 ARCAS 구조 객체든 된다.

    기능
    ----
    구조를 앞에서부터 훑으며 이미 남긴 대표와 하나씩 비교한다. 같은 것을 만나면 그 대표에
    소속시키고, 아니면 새 대표가 된다. 판정은 :func:`surfaces_equivalent` 와 **완전히 같다** —
    같은 ``_compare`` 를 부른다.

    한 번씩만 하는 일
    ---------------
    - 정준화와 basis 축약: 구조당 1회 (:class:`PreparedSurface`)
    - 면내 정수 변환 탐색: **Gram 쌍마다 1회**. 한 OrientedBulk 의 절단들은 cell 이 전부 같아
      실제로는 묶음당 1회로 끝난다.

    비교를 건너뛰는 일
    ---------------
    쌍마다 :func:`profiles_may_match` 로 원자 높이를 먼저 맞대 본다. 높이가 다르면 같은
    구조일 수 없으므로 정밀 비교를 생략한다. **판정 결과는 바뀌지 않고** 횟수만 준다
    (실측: 면당 정밀 비교 22.7 → 6.3회).

    반환값
    ------
    ``(대표 index 목록, {index: 대표 index})``. 대표 자신도 자기 자신에 소속된다.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    prepared = [
        prepare_surface(structure, config=cfg, validation_config=validation)
        for structure in structures
    ]

    cache: dict[tuple, tuple[list[np.ndarray], float]] = {}

    def transforms_for(left: PreparedSurface, right: PreparedSurface):
        # Gram 을 반올림해 키로 쓴다. 키가 어긋나면 탐색을 한 번 더 할 뿐이라 안전하다
        # (판정 자체는 언제나 실제 Gram 으로 한다).
        key = (
            tuple(np.round(left.gram, 9).ravel()),
            tuple(np.round(right.gram, 9).ravel()),
        )
        if key not in cache:
            cache[key] = inplane_isomorphisms(
                left.gram, right.gram, config=cfg,
                # 뒤집기가 면내 반사를 동반하므로 det=-1 변환도 후보에 넣어야 한다.
                # 실제로 어느 det 을 쓸지는 `_compare` 가 뒤집기 여부에 맞춰 고른다.
                allow_mirror=allow_inplane_mirror or allow_normal_reversal,
            )
        return cache[key]

    representatives: list[int] = []
    owner: dict[int, int] = {}
    for index, candidate in enumerate(prepared):
        for kept in representatives:
            # 정밀 비교는 밀리초, 높이 사전분류는 마이크로초다. 확실히 다른 쌍을 먼저
            # 걷어내면 판정은 그대로인 채 묶음당 비교 횟수만 줄어든다.
            if not profiles_may_match(
                prepared[kept], candidate,
                config=cfg, allow_normal_reversal=allow_normal_reversal,
            ):
                continue
            transforms, residual = transforms_for(prepared[kept], candidate)
            if _compare(
                prepared[kept],
                candidate,
                allow_normal_reversal=allow_normal_reversal,
                allow_inplane_mirror=allow_inplane_mirror,
                match_tags=match_tags,
                config=cfg,
                transforms=transforms,
                gram_residual=residual,
            ).material_equivalent:
                owner[index] = kept
                break
        else:
            representatives.append(index)
            owner[index] = index
    return representatives, owner
