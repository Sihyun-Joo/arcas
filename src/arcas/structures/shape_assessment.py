"""기판 위 회전각 scan에 쓸 flake 모양 후보를 기하 지표로 비교한다.

이 모듈은 **판정하지 않는다.** 계산 없이 얻을 수 있는 지표만 표로 만든다. 모양 효과가 E(θ)에 섞이는지는
같은 크기의 다른 모양(예: 육각과 원)으로 E(θ)를 계산해 비교하는 수렴 검사로 판단한다.

지표
----
| 이름 | 뜻 |
| --- | --- |
| ``substrate_rotational_order`` | 기판 전체(윗면만이 아님)가 회전축(배치 기준점 + offset) 둘레로 갖는 회전 대칭 차수 n |
| ``scan_period_deg`` | 360°/n. 회전각 scan 범위 |
| ``outline_rotational_order`` | flake 윤곽의 회전 대칭 차수 m(원은 0) |
| ``atomic_rotational_order`` | flake 원자 배치의 실제 회전 대칭 차수(축 둘레) |
| ``symmetry_compatible`` | m이 n의 배수(또는 원)인가. 아니면 윤곽이 기판에 없는 각도 주기를 E(θ)에 더한다 |
| ``edge_fraction`` | 같은 slice 단위 중심 이웃이 최대보다 적은 단위 중심 비율 |
| ``min_coordination`` | 가장 낮은 원자 배위수 |
| ``total_atoms`` | 모든 회전각에서 image 간격을 지키는 기판까지 포함한 원자 수 |
| ``duplicate_of`` | 원자 배치가 같은 앞선 후보(이산 격자에서는 다른 모양이 같은 원자 집합이 될 수 있다) |
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from arcas.structures.assembly import (
    overlayer_radius,
    size_substrate,
    slab_frame,
    substrate_anchor,
)
from arcas.structures.flake import SLICE_ARRAY, Flake
from arcas.structures.formula_units import UNIT_CENTER_ARRAY, coordination_numbers
from arcas.structures.heterostructure import Placement
from arcas.structures.inplane_frames import rotational_order
from arcas.structures.slab import Slab
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import (
    AssemblyConfig,
    FlakeConfig,
    SlabBuildConfig,
)


@dataclass(frozen=True)
class ShapeAssessment:
    """flake 후보 하나의 기하 지표(모듈 docstring 표).

    ``circumradius_A``는 모양 외접원(:attr:`FlakeShape.circumradius`)이 아니라, 배치 기준점(회전축)에서 가장 먼
    원자까지의 xy 거리다(:func:`~arcas.structures.assembly.overlayer_radius`). 기판 크기를 정하는 값이다.
    """

    label: str
    shape: str
    outline_rotational_order: int
    atomic_rotational_order: int
    substrate_rotational_order: int
    symmetry_compatible: bool
    scan_period_deg: float
    flake_atoms: int
    composition: dict
    circumradius_A: float
    edge_fraction: float
    min_coordination: int
    substrate_repeat: tuple[int, int, int]
    total_atoms: int
    duplicate_of: str | None


def substrate_rotational_order(
    substrate: Slab | SlabUnit,
    *,
    placement: Placement | None = None,
    config: AssemblyConfig | None = None,
) -> int:
    """기판 전체가 배치 회전축(``placement``의 기판 기준점 + offset) 둘레로 갖는 최대 회전 대칭 차수.

    아래층까지 모두 보므로 MoS₂처럼 윗면 S만 6회 대칭이고 전체는 3회인 경우를 구분한다. 축이 bridge 자리처럼
    대칭이 낮은 곳이면 그 자리의 차수가 나온다.

    입력값: 기판 Slab/SlabUnit, 축을 정하는 ``placement``(``None``이면 기본 Placement), ``config``(기준점 계면
    허용오차와 ``symmetry_tolerance_A``). 반환값: 6, 4, 3, 2 중 가장 큰 차수, 없으면 1. 오류: 기준점 index가
    범위 밖이면 ``ValueError``.
    """

    cfg = config or AssemblyConfig.from_yaml()
    place = placement or Placement()
    atoms = substrate.to_atoms()
    cell2d = np.asarray(atoms.cell.array, dtype=float)[:2, :2]
    anchor = substrate_anchor(atoms, place.anchor_substrate, tolerance_A=cfg.interface_tolerance_A)
    axis = (
        atoms.positions[anchor, :2]
        + np.asarray(place.offset_frac, dtype=float) @ slab_frame(substrate)[:2, :2]
        + np.asarray(place.offset_xy_A, dtype=float)
    )
    return rotational_order(
        atoms.positions, atoms.numbers, axis, tolerance_A=cfg.symmetry_tolerance_A, cell2d=cell2d
    )


def _edge_fraction(flake: Flake, factor: float) -> float:
    atoms = flake.to_atoms()
    centers = np.flatnonzero(atoms.arrays[UNIT_CENTER_ARRAY])
    edge = 0
    for k in np.unique(atoms.arrays[SLICE_ARRAY][centers]):
        layer = centers[atoms.arrays[SLICE_ARRAY][centers] == k]
        if len(layer) < 2:
            edge += len(layer)
            continue
        xyz = atoms.positions[layer]
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        np.fill_diagonal(d, np.inf)
        neighbors = (d < factor * d.min()).sum(axis=1)
        edge += int(np.sum(neighbors < neighbors.max()))
    return edge / len(centers)


def _same_atoms(a: Flake, b: Flake, tolerance: float) -> bool:
    """두 flake가 축 기준으로 같은 원자 배치인가(원소별, 위치 허용오차 안)."""

    x, y = a.to_atoms(), b.to_atoms()
    if len(x) != len(y) or sorted(x.numbers.tolist()) != sorted(y.numbers.tolist()):
        return False
    px = x.positions - np.r_[a.axis_xy, x.positions[:, 2].min()]
    py = y.positions - np.r_[b.axis_xy, y.positions[:, 2].min()]
    for z in np.unique(x.numbers):
        d = np.linalg.norm(px[x.numbers == z][:, None] - py[y.numbers == z][None], axis=2)
        if d.min(axis=1).max() > tolerance:
            return False
    return True


def assess_flake_shapes(
    flakes: Sequence[Flake],
    substrate: SlabUnit | Slab,
    *,
    placement: Placement | None = None,
    labels: Sequence[str] | None = None,
    slab_config: SlabBuildConfig | None = None,
    config: AssemblyConfig | None = None,
    flake_config: FlakeConfig | None = None,
) -> list[ShapeAssessment]:
    """flake 후보들의 기하 지표 표를 만든다.

    입력값
    ------
    flakes
        비교할 :class:`Flake` 목록(보통 같은 SlabUnit, 비슷한 원자 수).
    substrate
        기판 :class:`SlabUnit`(필요한 기판 크기까지 계산) 또는 :class:`Slab`.
    placement
        실제 조립에 쓸 :class:`Placement`. 회전축(기판 대칭 판정)과 회전 반지름(기판 크기)을 조립과 같은
        규칙으로 계산한다. ``None``이면 기본값.
    labels
        후보 이름. ``None``이면 모양 이름과 순번.
    slab_config, config, flake_config
        기판 두께·vacuum, 조립 설정, 배위수·가장자리 판정 설정.

    반환값
    ------
    :class:`ShapeAssessment` 목록. 대칭이 맞는 후보 먼저, 그다음 총 원자 수가 적은 순.
    """

    cfg = config or AssemblyConfig.from_yaml()
    fcfg = flake_config or FlakeConfig.from_yaml()
    place = placement or Placement()
    names = list(labels) if labels is not None else [
        f"{flake.metadata.get('shape', {}).get('shape', 'flake')}_{i}" for i, flake in enumerate(flakes)
    ]
    if len(names) != len(flakes):
        raise ValueError("labels must match flakes")
    n_sub = substrate_rotational_order(substrate, placement=place, config=cfg)
    rows: list[ShapeAssessment] = []
    for position, (name, flake) in enumerate(zip(names, flakes, strict=True)):
        radius = overlayer_radius(flake, place, config=cfg)
        slab = (
            size_substrate(substrate, radius, slab_config=slab_config, config=cfg)
            if isinstance(substrate, SlabUnit)
            else substrate
        )
        outline = int(flake.metadata.get("outline_rotational_order", 1))
        isolated = flake.to_atoms()
        isolated.pbc = False
        duplicate = next(
            (names[j] for j in range(position) if _same_atoms(flakes[j], flake, cfg.symmetry_tolerance_A)), None
        )
        rows.append(
            ShapeAssessment(
                label=name,
                shape=str(flake.metadata.get("shape", {}).get("shape", "unknown")),
                outline_rotational_order=outline,
                atomic_rotational_order=int(flake.metadata.get("atomic_rotational_order", 1)),
                substrate_rotational_order=n_sub,
                symmetry_compatible=bool(outline == 0 or outline % n_sub == 0),
                scan_period_deg=360.0 / n_sub,
                flake_atoms=len(isolated),
                composition=flake.composition,
                circumradius_A=radius,
                edge_fraction=_edge_fraction(flake, fcfg.edge_neighbor_factor),
                min_coordination=int(coordination_numbers(isolated, bond_scale=fcfg.bond_scale).min()),
                substrate_repeat=tuple(int(v) for v in slab.repeat),
                total_atoms=len(isolated) + len(slab),
                duplicate_of=duplicate,
            )
        )
    return sorted(rows, key=lambda row: (not row.symmetry_compatible, row.total_atoms))
