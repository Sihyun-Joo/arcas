"""Miller별 대표 γ에서 Wulff shape와 hull energy를 계산합니다.

대표 termination 선택 — L4와 L5가 반드시 같은 답을 낸다
------------------------------------------------------
한 Miller에는 termination이 여러 개 있고, 그중 하나를 "이 Miller의 대표"로 골라야 한다.
이 선택은 두 곳에서 필요하다.

```text
L4  surface_ranking  gamma_min_in_miller, is_best_termination
L5  bulk_wulff       Wulff 에 넣을 면당 γ
```

두 곳이 다른 규칙을 쓰면 DB가 같은 질문에 두 가지로 답하게 되므로, 규칙은
:func:`representative_order_key` **한 곳에만** 둔다. L4는 이 모듈의 키를 직접 쓰고,
L5는 :func:`select_representative`를 쓴다.

규칙은 단순하다: **γ가 가장 작은 termination이 대표이며, 음수도 그대로 대표가 된다.**
음수 γ를 몰래 버리지 않는 이유는 아래와 같다.

γ < 0을 삭제하지 않고 Wulff 전체를 거부하는 이유
-----------------------------------------------
γ < 0은 slab이 같은 원자 수의 bulk보다 낮은 에너지라는 뜻이므로, 3D 평형 결정에서는 성립할
수 없다. 그래서 Wulff를 만들지 않는다. **원인이 무엇인지는 이 모듈이 판단하지 않는다.**

이 모듈은 두 가지를 분리한다.

```text
γ 값 자체       →  버리지 않는다. 실제로 계산된 값이므로 그대로 남긴다.
Wulff 구성      →  γ < 0 이 하나라도 있으면 만들지 않는다 (wulff_ok=False).
```

γ가 가장 낮은 면이 곧 Wulff shape를 지배하는 면이므로, 그 면을 지우고 만든 shape는 "조금
부정확한 Wulff"가 아니라 **가장 중요한 입력을 빼고 푼 다른 문제**다. 그래서 삭제 대신 거부한다.

어떤 bulk가 여기에 걸렸는지는 ``is_negative_gamma_in_bulk``로 남기므로, 원인 조사는 그
컬럼으로 따로 하면 된다.

실패는 예외가 아니라 row로 남긴다
--------------------------------
Wulff를 만들 수 없다는 사실은 그 bulk에 대한 **분석 결과**이지 프로그램 오류가 아니다.
그래서 :func:`build_wulff_result`는 ``wulff_ok=False``와 ``fail_reason``을 담은
:class:`WulffResult`를 돌려주고, 호출자는 그 row를 그대로 저장한다. 입력 자체가 잘못된
경우(빈 facet 목록, 3x3이 아닌 cell)에만 예외를 던진다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from pymatgen.analysis.wulff import WulffShape
from pymatgen.core import Lattice

from arcas.properties.property_config import WulffConfig
from arcas.structures.millers import transform_miller_index
from arcas.structures.structure_identifiers import miller_text

#: 유한한 γ가 하나도 없어 대표를 고를 수 없다.
FAIL_NO_FINITE_GAMMA = "no_finite_gamma"
#: γ < 0인 면이 있다. 3D 평형 결정에서 성립할 수 없으므로 Wulff를 만들지 않는다.
FAIL_NEGATIVE_GAMMA = "negative_gamma"
#: γ == 0인 면이 있다. 그 방향의 결정 반경이 0이라 WulffShape가 NaN을 만든다.
FAIL_ZERO_GAMMA = "zero_gamma"
#: R-trigonal primitive 변환에서 서로 다른 Miller가 같은 지수로 겹쳤다.
FAIL_PRIM_HKL_COLLISION = "prim_hkl_collision"
#: WulffShape는 만들어졌지만 면적합·부피 같은 사후 검사를 통과하지 못했다.
FAIL_POST_GUARD = "post_guard_failed"
#: pymatgen이 예외를 던진 경우 이 접두사 뒤에 예외 이름을 붙인다.
FAIL_WULFF_ERROR_PREFIX = "wulff_error:"


@dataclass(frozen=True, slots=True)
class FacetEnergy:
    """Wulff 입력이 되는 한 termination의 계산 γ와 구조 provenance."""

    miller: tuple[int, int, int]
    t_idx: int
    shift: float
    surface_id: str
    gamma: float

    def __post_init__(self) -> None:
        if len(self.miller) != 3 or not any(self.miller):
            raise ValueError("FacetEnergy requires a non-zero Miller triple")
        if self.t_idx < 1:
            raise ValueError("ARCAS t_idx must start at 1")


@dataclass(frozen=True, slots=True)
class WulffResult:
    """한 Bulk의 Wulff scalar와 stable/unstable Miller별 raw 값."""

    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Parquet/JSON에 바로 저장할 독립적인 dictionary를 반환합니다."""

        return dict(self.values)

    @property
    def wulff_ok(self) -> bool:
        """Wulff 구성이 만들어졌으면 ``True``."""

        return bool(self.values["wulff_ok"])

    @property
    def fail_reason(self) -> str | None:
        """만들지 못한 이유. 성공했으면 ``None``."""

        return self.values["fail_reason"]


def representative_order_key(
    *,
    gamma: float,
    t_idx: int,
    surface_id: str,
) -> tuple[float, int, str]:
    """같은 Miller 안에서 대표 termination을 고르는 정렬 키를 만듭니다.

    입력값
    ------
    gamma
        그 termination의 표면에너지. **음수도 그대로 쓴다.**
    t_idx
        ARCAS termination 번호. γ가 완전히 같을 때 먼저 오는 쪽을 정한다.
    surface_id
        같은 ``t_idx``까지 겹칠 때를 대비한 마지막 결정 요소.

    기능
    ----
    이 키가 가장 작은 termination이 그 Miller의 대표다. 정렬 키를 함수 하나로 고정해 두는
    이유는, 대표 선택이 ``surface_ranking``(L4)과 ``bulk_wulff``(L5) 두 곳에서 필요하고
    두 곳이 조금이라도 다르게 고르면 DB가 같은 질문에 다른 답을 갖게 되기 때문이다.

    반환값
    ------
    ``(γ, t_idx, surface_id)`` tuple. ``min()``/``sorted()``에 그대로 넘긴다.
    """

    return (float(gamma), int(t_idx), str(surface_id))


def select_representative(facets: Sequence["FacetEnergy"]) -> "FacetEnergy":
    """한 Miller의 termination 목록에서 대표 하나를 고릅니다.

    입력값
    ------
    facets
        같은 Miller에 속하는 :class:`FacetEnergy` 목록. 비어 있으면 안 된다.

    반환값
    ------
    :func:`representative_order_key`가 가장 작은 :class:`FacetEnergy`.
    """

    if not facets:
        raise ValueError("select_representative requires at least one facet")
    return min(
        facets,
        key=lambda facet: representative_order_key(
            gamma=facet.gamma,
            t_idx=facet.t_idx,
            surface_id=facet.surface_id,
        ),
    )


def flatten_by_miller(wulff_values: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """``bulk_wulff`` 한 행의 list 컬럼을 Miller별 값으로 폅니다.

    입력값
    ------
    wulff_values
        :meth:`WulffResult.to_dict` 결과이거나, ``bulk_wulff`` stage에서 읽은 한 행.

    기능
    ----
    Wulff 결과는 Bulk 하나당 한 행이고 Miller 목록을 list 컬럼으로 갖는다. 그런데 소비자
    대부분은 surface 한 줄씩 보고 싶어 하므로, 여기서 ``"(1,0,0)"`` 같은 Miller 문자열을
    key로 하는 평평한 형태로 바꾼다.

    ``stable`` 그룹은 Wulff 표면에 나타난 Miller, ``unstable``은 나타나지 않은 Miller다.
    면적은 ``stable``에만 있으므로 ``unstable``에서는 0.0이 된다.

    ``unstable``의 이웃 hull도 저장한다 — 값은 ``gamma_hull``과 같다
    ------------------------------------------------------------
    Wulff에 **나타나지 않는** 면은 그 면을 빼도 다면체가 전혀 변하지 않으므로, 이웃만으로
    만든 hull이 전체 hull과 같다. 계산으로 확인한 **항등식**이라 근사가 아니다(legacy DB_v5
    off-wulff 332,447건에서 두 값의 최대 차이 0.0). 그래서 ``unstable``에서는 볼록껍질을 다시
    풀지 않고 ``gamma_hull``을 복사해 넣는다 — 비용은 0이다.

    예전에는 ``unstable_gamma_hull_neighbors``를 아예 저장하지 않고 여기서 그때그때
    만들어 썼다. 그러면 stage를 직접 읽는 소비자는 그 열이 비어 보여 스스로 항등식을 알아야
    한다. **채워 두면 stable/unstable을 나누지 않고 한 열만 읽으면 된다** (2026-08-10).

    반환값
    ------
    ``{miller: {is_miller_on_wulff, gamma_min_in_miller, gamma_hull_in_miller,
    gamma_hull_neighbors_in_miller, wulff_area_ratio_in_miller}}``.
    ``wulff_ok=False``인 행이면 빈 dictionary.
    """

    output: dict[str, dict[str, Any]] = {}
    for group in ("stable", "unstable"):
        millers = wulff_values.get(f"{group}_miller") or []
        gammas = wulff_values.get(f"{group}_gamma") or []
        hulls = wulff_values.get(f"{group}_gamma_hull") or []
        is_stable = group == "stable"
        areas = (wulff_values.get("stable_area") or []) if is_stable else []
        neighbors = wulff_values.get(f"{group}_gamma_hull_neighbors") or []
        for index, miller in enumerate(millers):
            hull = float(hulls[index])
            neighbor = neighbors[index] if index < len(neighbors) else None
            if neighbor is None and not is_stable:
                # 열이 없는 옛 산출물을 위한 되돌림. 항등식이므로 값은 같다.
                neighbor = hull
            neighbor = None if neighbor is None else float(neighbor)
            output[str(miller)] = {
                "is_miller_on_wulff": is_stable,
                "gamma_min_in_miller": float(gammas[index]),
                "gamma_hull_in_miller": hull,
                "gamma_hull_neighbors_in_miller": neighbor,
                "wulff_area_ratio_in_miller": (
                    float(areas[index]) if index < len(areas) else 0.0
                ),
            }
    return output


def surface_hull_distances(
    *,
    gamma: Any,
    gamma_min_in_miller: Any,
    gamma_hull_neighbors: Any,
) -> tuple[Any, Any, Any]:
    """γ가 Wulff hull에서 얼마나 떨어져 있는지를 두 항으로 나눠 계산합니다.

    입력값
    ------
    gamma
        이 termination의 표면에너지 (J/m²). 스칼라와 배열 모두 받는다.
    gamma_min_in_miller
        같은 Miller에서 가장 작은 γ, 즉 그 Miller의 대표값.
    gamma_hull_neighbors
        **이 Miller를 빼고** 나머지 면들만으로 Wulff를 다시 지었을 때, 그 다면체가 이 Miller
        방향으로 뻗은 거리. Wulff에 나타나지 않는 Miller에서는 전체 hull과 같으므로
        ``gamma_hull_in_miller``를 그대로 넣어도 된다.

    기능
    ----
    거리를 **어디서 손해가 났는지**에 따라 둘로 나눈다. 두 항 모두 0 이상이고, 둘 다 0일
    때에만 합이 0이 된다.

    ```text
    gah_termination = gamma - gamma_min_in_miller
        같은 Miller 안에서 최선 termination 보다 얼마나 손해인가.
        best termination 이면 0.

    gah_miller = max(0, gamma_min_in_miller - gamma_hull_neighbors)
        이 Miller 가 Wulff 에 나타나려면 γ 가 얼마나 더 내려가야 하는가.
        이미 나타나고 있으면(= 내 평면이 이웃 다면체를 파고들면) 0.

    gamma_above_hull = gah_termination + gah_miller
        0 이면 "이 Miller 가 Wulff 에 있고, 그 안에서 최선 termination" 이라는 뜻.
    ```

    ``gah_miller``에 ``max(0, ·)``를 쓰는 이유는, 이미 나타나고 있는 면에 상을 주지 않기
    위해서다. 나타나지 않는 면에 대한 벌점은 이 항이 담당하고, termination 선택에 대한 벌점은
    ``gah_termination``이 담당해 서로 겹치지 않는다.

    Wulff에 **나타나지 않는** Miller는 그 면을 빼도 다면체가 변하지 않아
    ``gamma_hull_neighbors``가 전체 hull과 같고, 전체 hull은 정의상 ``gamma_min_in_miller``
    보다 작다. 따라서 ``gah_miller``가 자동으로 그 차이가 된다.
    ``unstable_gamma_hull_neighbors``는 그래서 **볼록껍질을 다시 풀지 않고 복사로 채운다**
    (2026-08-10). 계산이 아니라 항등식이므로 비용이 0이고, stage를 직접 읽는 소비자가
    stable/unstable을 나누지 않고 한 열만 보면 된다.

    반환값
    ------
    ``(gah_termination, gah_miller, gamma_above_hull)``. 입력에 NaN이 있으면 그대로
    전파되므로, 이웃 Wulff를 만들지 못한 면은 뒤의 두 값이 NaN이 된다.

    주의
    ----
    여기서는 **허용오차를 쓰지 않는다.** 반올림하지 않은 원값을 돌려주고, 판정이 필요하면
    :func:`is_surface_on_wulff`처럼 판정하는 쪽에서 허용오차를 적용한다.
    """

    gamma_array = np.asarray(gamma, dtype=float)
    minimum = np.asarray(gamma_min_in_miller, dtype=float)
    neighbors = np.asarray(gamma_hull_neighbors, dtype=float)

    termination = gamma_array - minimum
    miller = np.maximum(0.0, minimum - neighbors)
    return termination, miller, termination + miller


def is_surface_on_wulff(gamma_above_hull: Any, *, tolerance: float) -> Any:
    """``gamma_above_hull``이 허용오차 안이면 이 표면이 Wulff 위에 있다고 판정합니다.

    입력값
    ------
    gamma_above_hull
        :func:`surface_hull_distances`가 돌려준 세 번째 값. 스칼라와 배열 모두 받는다.
    tolerance
        ``on_wulff_tolerance_J_m2``. 볼록껍질 계산의 부동소수점 잡음을 흡수한다.

    기능
    ----
    ``gamma_above_hull``은 이론상 0 이상이고 0이면 Wulff 위다. 그런데 Wulff 다면체를 볼록껍질로
    풀 때 생기는 잡음 때문에 실제 값은 0이 아니라 아주 작은 양수가 된다. 그래서 정확히 0인지가
    아니라 허용오차 안인지를 본다.

    반환값
    ------
    ``bool`` 또는 boolean 배열. ``gamma_above_hull``이 NaN이면 판정할 수 없으므로 ``None``
    (배열이면 NaN 자리가 ``None``인 object 배열)을 돌려준다.
    """

    values = np.asarray(gamma_above_hull, dtype=float)
    decided = values <= float(tolerance)
    unknown = np.isnan(values)
    if not unknown.any():
        return bool(decided) if values.ndim == 0 else decided
    if values.ndim == 0:
        return None
    output = np.empty(values.shape, dtype=object)
    output[:] = decided
    output[unknown] = None
    return output


def _cartesian_normal(lattice_matrix: np.ndarray, miller) -> np.ndarray:
    reciprocal = np.linalg.inv(lattice_matrix).T
    normal = np.asarray(miller, dtype=float) @ reciprocal
    return normal / float(np.linalg.norm(normal))


def _gamma_hull(points: np.ndarray, lattice_matrix: np.ndarray, miller) -> float:
    normal = _cartesian_normal(lattice_matrix, miller)
    return float(np.max(points @ normal))


def _uses_r_trigonal_basis(
    spacegroup: int,
    conventional_cell: np.ndarray,
    config: WulffConfig,
) -> bool:
    if int(spacegroup) not in config.r_trigonal_spacegroups:
        return False
    lengths = np.linalg.norm(conventional_cell, axis=1)
    return (
        abs(float(lengths[0] - lengths[2]))
        >= config.rhombohedral_length_tolerance_A
    )


def _representatives(
    facets: Sequence[FacetEnergy], config: WulffConfig
) -> tuple[list[tuple[tuple[int, int, int], FacetEnergy, list[FacetEnergy]]], int]:
    """Miller마다 대표 termination과 동률 목록을 고르고, 유한한 γ가 없는 Miller 수를 센다.

    :func:`build_wulff_result`와 :func:`wulff_geometry`가 같은 대표를 쓰도록 한 곳에 둔다.
    """
    by_miller: dict[tuple[int, int, int], list[FacetEnergy]] = {}
    for facet in facets:
        by_miller.setdefault(tuple(int(v) for v in facet.miller), []).append(facet)

    representatives: list[tuple[tuple[int, int, int], FacetEnergy, list[FacetEnergy]]] = []
    invalid_millers = 0
    for miller in sorted(by_miller):
        # 유한하지 않은 γ 는 "값이 틀렸다" 가 아니라 "아직 없다" 이므로 대표 후보에서 뺀다.
        # 음수·0 은 실제로 계산된 값이므로 여기서 거르지 않고 대표가 될 수 있다.
        finite = [facet for facet in by_miller[miller] if np.isfinite(facet.gamma)]
        if not finite:
            invalid_millers += 1
            continue
        best = select_representative(finite)
        ties = [
            facet
            for facet in finite
            if facet.gamma - best.gamma <= config.tie_tolerance_J_m2
        ]
        ties.sort(
            key=lambda facet: representative_order_key(
                gamma=facet.gamma,
                t_idx=facet.t_idx,
                surface_id=facet.surface_id,
            )
        )
        representatives.append((miller, best, ties))
    return representatives, invalid_millers


def _wulff_basis(
    spacegroup: int,
    cell: np.ndarray,
    millers_conventional: Sequence[tuple[int, int, int]],
    config: WulffConfig,
) -> tuple[np.ndarray, list[tuple[int, int, int]]] | None:
    """Wulff를 만들 격자와 그 격자의 Miller를 돌려준다.

    R-trigonal 결정은 primitive 격자로 바꾼다. 변환 뒤 서로 다른 Miller가 겹치면 ``None``.
    """
    if _uses_r_trigonal_basis(spacegroup, cell, config):
        lattice_matrix = config.transformation_matrix @ cell
        millers_wulff = [
            transform_miller_index(config.transformation_matrix, miller)
            for miller in millers_conventional
        ]
        if len(set(millers_wulff)) != len(millers_wulff):
            return None
        return lattice_matrix, millers_wulff
    return cell, list(millers_conventional)


def _failure_result(
    *,
    bulk_id: str,
    spacegroup: int,
    reason: str,
    n_millers: int,
    n_millers_invalid: int,
    gamma_min: float | None,
    is_negative_gamma_in_bulk: bool,
) -> WulffResult:
    """Wulff를 만들지 못했다는 사실을 그대로 저장할 수 있는 row를 만듭니다.

    입력값
    ------
    reason
        이 모듈 상단의 ``FAIL_*`` 상수 중 하나.
    n_millers
        대표를 고를 수 있었던 Miller 수.
    n_millers_invalid
        유한한 γ가 하나도 없어 통째로 빠진 Miller 수.
    gamma_min
        대표 γ의 최솟값. 알 수 없으면 ``None``. 실패한 경우에도 남겨 두면 얼마나 음수인지
        DB만 보고 확인할 수 있다.
    is_negative_gamma_in_bulk
        이 Bulk에 γ<0인 면이 하나라도 있었는지. 관측 사실만 기록하며 원인은 판단하지 않는다.

    기능
    ----
    scalar는 ``None``, Miller별 목록은 빈 list로 채운다. 빈 list를 쓰는 이유는 소비자가
    ``len(row.stable_miller)``처럼 길이를 바로 읽을 수 있게 하기 위해서다.
    """

    values: dict[str, Any] = {
        "bulk_id": bulk_id,
        "spacegroup": int(spacegroup),
        "wulff_ok": False,
        "fail_reason": reason,
        "is_negative_gamma_in_bulk": bool(is_negative_gamma_in_bulk),
        "n_millers": int(n_millers),
        "n_millers_invalid": int(n_millers_invalid),
        "n_stable": 0,
        "gamma_min": None if gamma_min is None else float(gamma_min),
        "gamma_cutoff": None,
        "weighted_gamma": None,
        "wulff_volume": None,
        "wulff_surface_area": None,
        "effective_radius": None,
        "shape_factor": None,
        "anisotropy": None,
        "wulff_metastable_volume_ratio": None,
    }
    for group in ("stable", "unstable"):
        for column in ("miller", "gamma", "gamma_hull", "term_idx", "shift", "surface_id"):
            values[f"{group}_{column}"] = []
    values["stable_area"] = []
    values["stable_gamma_hull_neighbors"] = []
    values["unstable_gamma_hull_neighbors"] = []
    return WulffResult(values)


def build_wulff_result(
    *,
    bulk_id: str,
    spacegroup: int,
    conventional_cell: np.ndarray,
    facets: Sequence[FacetEnergy],
    config: WulffConfig,
) -> WulffResult:
    """모든 termination γ에서 Miller 대표값과 Wulff raw column을 만듭니다.

    입력값
    ------
    bulk_id / spacegroup / conventional_cell
        Wulff를 만들 Bulk의 신원과 conventional cell 행렬.
    facets
        그 Bulk의 모든 Miller × termination γ.
    config
        Miller 변환과 수치 사후검사 설정.

    반환값
    ------
    :class:`WulffResult`. Wulff를 만들 수 없으면 예외 대신 ``wulff_ok=False``와
    ``fail_reason``을 담은 결과를 돌려준다. 어느 쪽이든 그대로 ``bulk_wulff`` stage에
    저장할 수 있다.

    오류
    ----
    ``facets``가 비었거나 ``conventional_cell``이 유한한 3x3이 아니면 ``ValueError``.
    이는 분석 결과가 아니라 호출 자체가 잘못된 경우다.
    """

    cell = np.asarray(conventional_cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("conventional_cell must be a finite 3x3 matrix")
    if not facets:
        raise ValueError("at least one FacetEnergy is required")

    representatives, invalid_millers = _representatives(facets, config)

    if not representatives:
        return _failure_result(
            bulk_id=bulk_id,
            spacegroup=spacegroup,
            reason=FAIL_NO_FINITE_GAMMA,
            n_millers=0,
            n_millers_invalid=invalid_millers,
            gamma_min=None,
            is_negative_gamma_in_bulk=False,
        )

    gammas = np.asarray(
        [best.gamma for _miller, best, _ties in representatives], dtype=float
    )
    # 대표는 그 Miller 의 최솟값이므로, 대표만 검사해도 전체 γ 를 검사한 것과 같다.
    gamma_min = float(gammas.min())
    has_negative_gamma = gamma_min < 0.0

    def _fail(reason: str) -> WulffResult:
        return _failure_result(
            bulk_id=bulk_id,
            spacegroup=spacegroup,
            reason=reason,
            n_millers=len(representatives),
            n_millers_invalid=invalid_millers,
            gamma_min=gamma_min,
            is_negative_gamma_in_bulk=has_negative_gamma,
        )

    if has_negative_gamma:
        # γ<0 은 3D 평형 결정에서 성립할 수 없다. 원인은 여기서 판단하지 않는다.
        return _fail(FAIL_NEGATIVE_GAMMA)
    if gamma_min == 0.0:
        # γ=0 이면 그 방향의 결정 반경이 0 이라 WulffShape 가 NaN 정점을 만든다.
        return _fail(FAIL_ZERO_GAMMA)

    millers_conventional = [item[0] for item in representatives]
    basis = _wulff_basis(spacegroup, cell, millers_conventional, config)
    if basis is None:
        return _fail(FAIL_PRIM_HKL_COLLISION)
    lattice_matrix, millers_wulff = basis

    lattice = Lattice(lattice_matrix)
    try:
        shape = WulffShape(
            lattice,
            millers_wulff,
            gammas.tolist(),
            symprec=config.reciprocal_symmetry_symprec,
        )
        fractions = {
            tuple(miller): float(value)
            for miller, value in shape.area_fraction_dict.items()
        }
        points = np.asarray(shape.wulff_pt_list, dtype=float)
        volume = float(shape.volume)
        surface_area = float(shape.surface_area)
        weighted_gamma = float(shape.weighted_surface_energy)
        effective_radius = float(shape.effective_radius)
        shape_factor = float(shape.shape_factor)
        anisotropy = float(shape.anisotropy)
    except Exception as exc:
        return _fail(f"{FAIL_WULFF_ERROR_PREFIX}{type(exc).__name__}")

    areas = np.asarray(
        [fractions.get(tuple(miller), 0.0) for miller in millers_wulff], dtype=float
    )
    if (
        not config.area_fraction_sum_min <= float(areas.sum()) <= config.area_fraction_sum_max
        or volume <= 0.0
        or weighted_gamma <= 0.0
    ):
        return _fail(FAIL_POST_GUARD)
    gamma_hulls = np.asarray(
        [_gamma_hull(points, lattice_matrix, miller) for miller in millers_wulff]
    )
    stable = areas > config.stable_area_fraction_tolerance
    if not np.any(stable):
        return _fail(FAIL_POST_GUARD)

    neighbor_hulls: dict[int, float] = {}
    for index in np.flatnonzero(stable):
        keep = [i for i in range(len(millers_wulff)) if i != index]
        try:
            neighbor_shape = WulffShape(
                lattice,
                [millers_wulff[i] for i in keep],
                [float(gammas[i]) for i in keep],
                symprec=config.reciprocal_symmetry_symprec,
            )
            neighbor_hulls[index] = _gamma_hull(
                np.asarray(neighbor_shape.wulff_pt_list, dtype=float),
                lattice_matrix,
                millers_wulff[index],
            )
        except Exception:
            # 이 면을 뺀 Wulff 를 만들 수 없으면 "이웃까지의 거리"가 정의되지 않는다.
            # ``inf`` 를 넣으면 하류의 gah_miller 가 -inf 로 오염되므로 NaN(=parquet null)
            # 으로 둔다. "모른다" 를 "무한히 안정" 으로 읽히게 하지 않기 위해서다.
            neighbor_hulls[index] = math.nan

    values: dict[str, Any] = {
        "bulk_id": bulk_id,
        "spacegroup": int(spacegroup),
        "wulff_ok": True,
        "fail_reason": None,
        # 성공했다는 것은 γ<0 이 없었다는 뜻이므로 언제나 False 다. 그래도 컬럼을 비우지
        # 않는 이유는, 소비자가 성공/실패를 나누지 않고 이 한 컬럼만 봐도 되게 하기 위해서다.
        "is_negative_gamma_in_bulk": False,
        "n_millers": len(representatives),
        "n_millers_invalid": invalid_millers,
        "n_stable": int(np.count_nonzero(stable)),
        "gamma_min": gamma_min,
        "gamma_cutoff": float(gammas[stable].max()),
        "weighted_gamma": weighted_gamma,
        "wulff_volume": volume,
        "wulff_surface_area": surface_area,
        "effective_radius": effective_radius,
        "shape_factor": shape_factor,
        "anisotropy": anisotropy,
        "wulff_metastable_volume_ratio": float(
            volume / (4.0 / 3.0 * np.pi * float(gammas[stable].max()) ** 3)
        ),
    }
    for group, mask in (("stable", stable), ("unstable", ~stable)):
        indices = np.flatnonzero(mask)
        indices = indices[np.argsort(gammas[indices], kind="stable")]
        values[f"{group}_miller"] = [
            miller_text(millers_conventional[i]) for i in indices
        ]
        values[f"{group}_gamma"] = [float(gammas[i]) for i in indices]
        values[f"{group}_gamma_hull"] = [float(gamma_hulls[i]) for i in indices]
        values[f"{group}_term_idx"] = [
            [facet.t_idx for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_shift"] = [
            [facet.shift for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_surface_id"] = [
            [facet.surface_id for facet in representatives[i][2]] for i in indices
        ]
        if group == "stable":
            values["stable_area"] = [float(areas[i]) for i in indices]
            values["stable_gamma_hull_neighbors"] = [
                float(neighbor_hulls[i]) for i in indices
            ]
        else:
            # 나타나지 않는 면은 빼도 다면체가 변하지 않으므로 이웃 hull == 전체 hull 이다.
            # 계산이 아니라 항등식이라 복사한다 — `neighbor_hulls` 는 stable 인덱스에만
            # 채워져 있고, unstable 까지 구하려면 면마다 Wulff 를 다시 지어야 해서 비싸다.
            values["unstable_gamma_hull_neighbors"] = list(
                values["unstable_gamma_hull"]
            )
    return WulffResult(values)


@dataclass(frozen=True, slots=True)
class WulffFacet:
    """Wulff 다면체의 면 하나(대칭 등가면 하나하나가 별도 면이다).

    Attributes
    ----------
    family_index
        :attr:`WulffGeometry.families`에서 이 면이 속한 Miller family 번호.
    miller
        이 면 자체의 Miller 지수(Wulff를 만든 격자 기준, 대칭 등가면).
    gamma
        이 면의 γ (J/m²). family 대표 γ와 같다.
    normal
        (3,) 바깥쪽 단위 법선(직교좌표).
    vertices
        (k, 3) 면 꼭짓점. 바깥에서 볼 때 반시계 방향으로 정렬한 볼록 다각형이다.
    """

    family_index: int
    miller: tuple[int, int, int]
    gamma: float
    normal: np.ndarray
    vertices: np.ndarray


@dataclass(frozen=True, slots=True)
class WulffGeometry:
    """그림을 그릴 수 있는 Wulff 다면체 기하.

    좌표 단위는 γ 비례 길이(Wulff 정리의 h_i ∝ γ_i)이며 실제 입자 크기가 아니다.

    Attributes
    ----------
    facets
        넓이가 0이 아닌 면들.
    families
        conventional cell 기준 Miller family(대표 γ를 넣은 순서).
    family_gamma
        family별 대표 γ (J/m²).
    area_fractions
        family별 넓이 비율(0이면 Wulff 형태에 나타나지 않음).
    conventional_cell
        (3, 3) conventional 격자 행(Å). 시점 방향 ``[uvw]``을 직교좌표로 바꿀 때 쓴다.
    """

    facets: tuple[WulffFacet, ...]
    families: tuple[tuple[int, int, int], ...]
    family_gamma: tuple[float, ...]
    area_fractions: tuple[float, ...]
    conventional_cell: np.ndarray

    def direction(self, uvw) -> np.ndarray:
        """conventional 격자 방향 ``[uvw]``의 직교좌표 단위 벡터."""
        vector = np.asarray(uvw, dtype=float) @ np.asarray(self.conventional_cell)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("direction [uvw] must not be zero")
        return vector / norm


def _ordered_polygon(points: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """면 위의 점들을 중복 없이 모아 법선 기준 반시계 방향으로 정렬한다.

    pymatgen은 면의 삼각형 꼭짓점을 같은 점 목록(``wulff_pt_list``)에서 그대로 가져오므로
    같은 꼭짓점은 bit 단위로 같다. 그래서 허용오차 없이 정확히 같은 값만 합친다.
    """
    vertices = np.unique(points, axis=0)
    center = vertices.mean(axis=0)
    axis_u = vertices[0] - center
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    angles = np.arctan2((vertices - center) @ axis_v, (vertices - center) @ axis_u)
    return vertices[np.argsort(angles)]


def _equivalent_miller(
    normal: np.ndarray, lattice_matrix: np.ndarray, family: tuple[int, int, int]
) -> tuple[int, int, int]:
    """면 법선을 그 격자의 Miller 지수로 되돌린다.

    법선 n ∝ (hkl)·B (B는 역격자 행)이므로 (hkl) ∝ n·Aᵀ (A는 직접 격자 행)다. 대칭 등가면은
    family와 같은 최소 0 아닌 절댓값을 가지므로 그 값으로 눈금을 맞춰 정수로 만든다. 정수로
    떨어지지 않으면(수치 오차가 큰 경우) family 지수를 그대로 쓴다.
    """
    vector = np.asarray(normal, dtype=float) @ np.asarray(lattice_matrix, dtype=float).T
    nonzero = np.abs(vector[np.abs(vector) > 1e-8 * np.abs(vector).max()])
    scale = min(abs(v) for v in family if v) / float(nonzero.min())
    candidate = vector * scale
    rounded = np.rint(candidate)
    if np.allclose(candidate, rounded, atol=1e-6):
        return tuple(int(v) for v in rounded)
    return tuple(int(v) for v in family)


def wulff_geometry(
    *,
    spacegroup: int,
    conventional_cell,
    facets: Sequence[FacetEnergy] | Mapping[Any, float],
    config: WulffConfig,
) -> WulffGeometry:
    """대표 γ로 Wulff 다면체를 만들고 면별 다각형을 돌려준다.

    입력값
    ------
    spacegroup, conventional_cell
        Wulff를 만들 Bulk의 공간군 번호와 conventional 격자(Å).
    facets
        :func:`build_wulff_result`와 같은 :class:`FacetEnergy` 목록(대표 termination을 같은
        규칙으로 고른다), 또는 ``{(h, k, l): γ}`` mapping(대표 γ를 직접 줄 때).
    config
        Wulff 설정(R-trigonal 변환, 대칭 허용오차, 동률 판정).

    반환값
    ------
    :class:`WulffGeometry`. 넓이가 0인 family는 면 없이 ``area_fractions``에 0으로 남는다.

    오류
    ----
    :func:`build_wulff_result`가 ``wulff_ok=False``로 거부하는 입력(γ ≤ 0, 유한한 γ 없음,
    R-trigonal Miller 충돌, pymatgen 예외)은 그림을 만들 수 없으므로 ``ValueError``.
    """
    cell = np.asarray(conventional_cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("conventional_cell must be a finite 3x3 matrix")
    if isinstance(facets, Mapping):
        facets = [
            FacetEnergy(
                miller=tuple(int(v) for v in miller),
                t_idx=1,
                shift=0.0,
                surface_id=f"user:{miller}",
                gamma=float(gamma),
            )
            for miller, gamma in facets.items()
        ]
    representatives, _ = _representatives(facets, config)
    if not representatives:
        raise ValueError(FAIL_NO_FINITE_GAMMA)
    gammas = [float(best.gamma) for _miller, best, _ties in representatives]
    if min(gammas) <= 0.0:
        raise ValueError(FAIL_NEGATIVE_GAMMA if min(gammas) < 0 else FAIL_ZERO_GAMMA)
    families = [miller for miller, _best, _ties in representatives]
    basis = _wulff_basis(spacegroup, cell, families, config)
    if basis is None:
        raise ValueError(FAIL_PRIM_HKL_COLLISION)
    lattice_matrix, millers_wulff = basis
    try:
        shape = WulffShape(
            Lattice(lattice_matrix),
            millers_wulff,
            gammas,
            symprec=config.reciprocal_symmetry_symprec,
        )
    except Exception as exc:
        raise ValueError(f"{FAIL_WULFF_ERROR_PREFIX}{type(exc).__name__}") from exc
    fractions = {
        tuple(miller): float(value)
        for miller, value in shape.area_fraction_dict.items()
    }
    result = []
    for facet in shape.facets:
        points = [point for triangle in facet.points for point in triangle]
        if len(points) < 3:
            continue
        normal = np.asarray(facet.normal, dtype=float)
        normal /= np.linalg.norm(normal)
        vertices = _ordered_polygon(np.asarray(points, dtype=float), normal)
        if len(vertices) < 3:
            continue
        result.append(
            WulffFacet(
                family_index=int(facet.index),
                # pymatgen의 facet.miller는 family 대표 지수이므로 등가면 지수를 법선에서 구한다.
                miller=_equivalent_miller(
                    normal, lattice_matrix, millers_wulff[int(facet.index)]
                ),
                gamma=float(facet.e_surf),
                normal=normal,
                vertices=vertices,
            )
        )
    return WulffGeometry(
        facets=tuple(result),
        families=tuple(families),
        family_gamma=tuple(gammas),
        area_fractions=tuple(fractions.get(tuple(m), 0.0) for m in millers_wulff),
        conventional_cell=cell,
    )
