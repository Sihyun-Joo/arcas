"""입자의 3차원 모양: 구, Miller 면 다면체, Wulff 다면체.

:mod:`arcas.structures.flake_shapes`(2차원 flake 모양)와 짝을 이룬다. Miller 지수는 모두 작업
conventional cell 기준이다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np

#: 면 family를 펼치는 대칭(:func:`arcas.structures.millers.equivalent_millers`의 ``symmetry``와 같은 값 + "none").
FamilySymmetry = Literal["point_group", "lattice", "none"]
FAMILY_SYMMETRIES = ("point_group", "lattice", "none")


def _finite_positive(value: float, name: str) -> None:
    if not np.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


@dataclass(frozen=True)
class Sphere:
    """자르기 중심에서 반지름 ``radius_A``(Å) 안."""

    radius_A: float

    def __post_init__(self) -> None:
        _finite_positive(self.radius_A, "radius_A")

    def describe(self) -> dict[str, Any]:
        """metadata용 plain dict."""

        return {"shape": "sphere", "radius_A": float(self.radius_A)}


@dataclass(frozen=True)
class Polyhedron:
    """Miller family별 중심-면 거리로 정한 볼록 다면체.

    입력값
    ------
    distances
        ``{(h, k, l): 거리(Å)}``.
    expand_symmetry
        family를 펼치는 대칭. 펼친 면은 모두 같은 요청 거리로 자른다.

        - ``"point_group"``(기본): 결정 점군. 실제로 같은 면만 모은다. 극성 점군에서는 (hkl)과 (−h−k−l)이
          다른 family라 둘 다 주어야 닫힌다.
        - ``"lattice"``: 격자(holohedry) 대칭. ARCAS Wulff(:mod:`arcas.properties.wulff`)가 family를 정하는
          방식과 같다. 점군이 격자보다 낮은 결정(예: pyrite)에서는 서로 다른 면을 같은 거리로 자른다.
        - ``"none"``: 준 면만 쓴다.
    label
        metadata에 남길 모양 이름(예: ``"wulff"``).
    """

    distances: Mapping[tuple[int, int, int], float]
    expand_symmetry: FamilySymmetry = "point_group"
    label: str = "polyhedron"

    def __post_init__(self) -> None:
        if not self.distances:
            raise ValueError("a polyhedron needs at least one plane")
        if self.expand_symmetry not in FAMILY_SYMMETRIES:
            raise ValueError(f"expand_symmetry must be one of {FAMILY_SYMMETRIES}")
        for miller, distance in self.distances.items():
            if len(tuple(miller)) != 3 or not any(int(v) for v in miller):
                raise ValueError(f"invalid Miller index {miller}")
            _finite_positive(distance, "plane distance")

    def describe(self) -> dict[str, Any]:
        """metadata용 plain dict."""

        return {
            "shape": self.label,
            "distances_A": {",".join(map(str, m)): float(d) for m, d in self.distances.items()},
            "expand_symmetry": self.expand_symmetry,
        }


def wulff_polyhedron(
    surface_energies: Mapping[tuple[int, int, int], float],
    *,
    inradius_A: float,
    expand_symmetry: FamilySymmetry = "lattice",
) -> Polyhedron:
    """표면에너지로 Wulff 다면체를 만든다: 면 거리 d_i = γ_i / γ_min × ``inradius_A``.

    입력값
    ------
    surface_energies
        ``{(h, k, l): γ}``(양수, 단위 무관). 작업 conventional cell 기준 family의 대표 γ.
    inradius_A
        γ가 가장 작은 면까지의 거리(Å). 입자 크기를 정한다.
    expand_symmetry
        family를 펼치는 대칭(:class:`Polyhedron`). 기본 ``"lattice"``는 ARCAS ``properties.wulff``(pymatgen
        ``WulffShape``)와 같은 family 정의라, 그 대표 γ를 그대로 넘기면 같은 모양이 나온다(R-trigonal은
        conventional 지수로 넘긴다). 면마다 γ를 따로 계산했다면 ``"point_group"``.

    반환값
    ------
    ``label="wulff"``인 :class:`Polyhedron`.

    오류
    ----
    ``inradius_A``나 γ가 양의 유한수가 아니거나 γ가 비어 있으면 ``ValueError``.
    """

    _finite_positive(inradius_A, "inradius_A")
    gammas = {tuple(int(v) for v in m): float(g) for m, g in surface_energies.items()}
    if not gammas:
        raise ValueError("surface energies must not be empty")
    for gamma in gammas.values():
        _finite_positive(gamma, "surface energy")
    lowest = min(gammas.values())
    return Polyhedron(
        {m: g / lowest * float(inradius_A) for m, g in gammas.items()},
        expand_symmetry=expand_symmetry,
        label="wulff",
    )
