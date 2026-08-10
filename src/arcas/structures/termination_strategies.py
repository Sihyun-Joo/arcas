"""termination 을 **어디서 자를지** 정하는 규칙들.

왜 규칙이 여러 개인가
-------------------
같은 OrientedBulk 라도 자르는 위치를 어디로 잡느냐에 따라 나오는 표면이 달라진다. 두 계보가 있다.

```text
layer_top   자르는 면을 원자층 **위에** 둔다.  legacy 와 2026-08 이전 ARCAS 의 방식
mid_gap     자르는 면을 두 층 **사이 한가운데** 둔다.  2026-08-08 채택
```

``mid_gap`` 을 택한 이유는 γ 품질이 아니라 **결정론과 안정성**이다. 실측 근거:

```text                                     layer_top      mid_gap
shift + 1e-13 로 구조가 바뀌는가 (면 50)   40~44/50 불안정   0/50
재scan 결정론                               76~81%          100%
bulk 역변환 후 절단 수가 바뀌는 면 (면 200)   11.0%           2.0%
bulk 역변환 후 γ_min 유지 (≤1e-3)           92.0%           97.5%
```

원인은 이렇다. 같은 물리 층에 있는 원자들의 ``frac_c`` 가 부동소수점 잡음만큼(실측
1e-16 ~ 1e-32) 어긋나 있는데, **층 위에서 자르면 그 지점이 곧 주기 경계**가 되어 ``mod`` 가
일부 원자를 바닥으로 일부를 천장으로 보낸다. 층이 반으로 갈라진다. ``mid_gap`` 은 경계를
원자에서 가장 먼 곳에 놓으므로 그 잡음이 도달하지 못한다.

tolerance 의 뜻이 서로 다르다
--------------------------
**두 규칙의 tolerance 를 하나로 합치면 안 된다.** 뜻이 다르다.

```text
layer_top   "이만큼 안에 있는 높이들을 한 층으로 본다"   → 수치 오차 흡수용에 가깝다
mid_gap     "이보다 넓은 틈만 자를 만한 틈으로 본다"     → 물리적 판단이다
```

그래서 ``configs/structures/termination.yaml`` 에서 규칙별로 따로 둔다.

공통 계약
--------
모든 규칙이 같은 서명을 따른다.

```text
(원자 높이 heights[Å], 셀의 법선 방향 높이 c_z[Å], tolerance[Å])  ->  shift 목록 (fractional c)
```

``shift`` 는 ARCAS 전체와 같은 뜻이다 — ``mod(frac_c - shift, 1)`` 로 감았을 때 그 지점이 셀
바닥이 되고, 바로 아래에 있던 층이 맨 위 표면이 된다.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

#: 규칙 하나의 서명. ``(heights, c_z, tolerance_A) -> shift 목록``.
TerminationScan = Callable[[np.ndarray, float, float], list[float]]


def unique_heights(heights: np.ndarray, *, decimals: int) -> np.ndarray:
    """서로 다른 원자 높이를 오름차순으로. 잡음 수준 차이는 하나로 본다.

    같은 물리 층 안의 높이 차이가 실측 1e-16 ~ 1e-32 Å 이므로, 그 아래는 물리적인 층
    분리가 아니라 부동소수점 잡음이다. ``decimals`` 가 그 경계를 정한다.
    """

    return np.unique(np.round(np.asarray(heights, dtype=np.float64), decimals))


def layer_top(heights: np.ndarray, c_z: float, tolerance_A: float, *,
              decimals: int) -> list[float]:
    """legacy 계보: 위에서부터 훑어 ``tolerance_A`` 안이면 한 층, 그 층 **위에서** 자른다.

    ⚠️ 이 그리디 병합은 **시작점(가장 높은 원자)에 의존**한다. cell 의 c-origin 이 달라지면
    병합 경계가 따라 움직여 같은 결정에서도 다른 절단 목록이 나온다. 그것이 위 표의
    "재scan 결정론 76~81%" 의 실체다. 재현이 필요한 legacy 대조에만 쓴다.
    """

    values = unique_heights(heights, decimals=decimals)[::-1]
    representatives = [values[0]]
    current = values[0]
    for value in values[1:]:
        if current - value > tolerance_A:
            representatives.append(value)
            current = value
    return sorted(float(value) / c_z for value in representatives)


def mid_gap(heights: np.ndarray, c_z: float, tolerance_A: float, *,
            decimals: int) -> list[float]:
    """채택된 규칙: 원자 높이 사이의 간격 중 ``tolerance_A`` 보다 넓은 것의 **중점**에서 자른다.

    간격이 ``tolerance_A`` 이하이면 그 사이는 자르지 않는다 — 즉 tolerance 는 "이만큼보다
    가까운 두 층은 하나의 표면으로 본다" 는 **물리적 판단**이지 수치 오차 흡수용이 아니다.

    주기 경계를 넘는 간격(맨 위 층 ~ 맨 아래 층)도 후보에 포함되므로, cell 의 c-origin 을
    어디에 두든 같은 절단 목록이 나온다.
    """

    values = unique_heights(heights, decimals=decimals)
    gaps = np.diff(values, append=values[0] + c_z)
    return sorted(
        float((values[index] + gap / 2.0) % c_z) / c_z
        for index, gap in enumerate(gaps)
        if gap > tolerance_A
    )


#: 이름 → 규칙. ``configs/structures/termination.yaml`` 의 ``scan`` 이 이 이름을 고른다.
TERMINATION_SCANS: dict[str, TerminationScan] = {
    "layer_top": layer_top,
    "mid_gap": mid_gap,
}


def resolve_scan(name: str) -> TerminationScan:
    """이름으로 규칙을 찾는다. 없으면 고를 수 있는 이름을 함께 알려 준다."""

    try:
        return TERMINATION_SCANS[name]
    except KeyError:
        raise ValueError(
            f"unknown termination scan {name!r}; "
            f"choose from {sorted(TERMINATION_SCANS)}"
        ) from None
