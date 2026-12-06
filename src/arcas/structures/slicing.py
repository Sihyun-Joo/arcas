"""SlabUnit을 "주기 slice" 단위로 나누는 함수.

ARCAS OrientedBulk의 c는 면 법선에 가까운 격자 벡터라 SlabUnit 하나에 원자층이 여럿 들어갈 수 있다
(fcc(111) 3층, 3R-MoS₂ 3층, o-HfO₂(111) trilayer 3개). 주기 slice는 SlabUnit 안의 순수 병진(centering
포함) 중 면 밖 성분이 가장 작은 t 한 칸이다. slice 경계는 SlabUnit 절단면의 격자 병진이므로 slice
개수를 바꿔도 termination과 화학량론이 그대로다.

slice k = 높이 (k·t_z, (k+1)·t_z]. 절단면 위에 놓인 원자(``layer_top`` 절단)는 아래 slice에 속한다.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.formula_units import (
    PARENT_UID_ARRAY,
    bonded_components,
    pure_translations,
)
from arcas.structures.inplane_frames import pick_shortest, reduced_basis
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import FlakeConfig

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk

#: slice 경계 판정의 수치 여유(분율). 절단면 위 원자가 위 slice로 넘어가지 않게 한다.
_SLICE_EPS = 1e-6


def conventional_cell_in_frame(oriented_bulk: "OrientedBulk") -> np.ndarray:
    """작업 conventional bulk의 a, b, c를 OrientedBulk(=SlabUnit) 좌표계로 옮긴 ``(3, 3)`` 행렬.

    OrientedBulk는 작업 bulk 좌표를 ``cartesian_rotation``으로 돌려 만든다. 같은 회전을 conventional
    cell에 적용한다. ``[uvw]`` 방향 지정에 쓴다.
    """

    working = oriented_bulk.working_bulk
    if working is None:
        raise ValueError("this OrientedBulk does not keep its working bulk")
    cell = np.asarray(working.to_atoms().cell.array, dtype=float)
    return (np.asarray(oriented_bulk.cartesian_rotation, dtype=float) @ cell.T).T


def _translations(slab_unit: SlabUnit, symprec_A: float) -> np.ndarray:
    """SlabUnit의 순수 병진. 공간군 설정은 SlabUnit의 bulk 설정에서 길이 허용오차만 바꾼다."""

    config = replace(slab_unit.structure_config.bulk, symprec_A=float(symprec_A))
    return pure_translations(slab_unit.to_atoms(), config=config)


def periodic_slice_translation(slab_unit: SlabUnit, *, symprec_A: float) -> tuple[np.ndarray, int]:
    """주기 slice 병진 t(Å, 직교좌표)와 SlabUnit 하나에 든 slice 수.

    입력값: ``slab_unit``, 순수 병진 길이 허용오차 ``symprec_A``(Å, :attr:`FlakeConfig.translation_symprec_A`).
    반환값: ``(t (3,), slice 수)``. 순수 병진이 없으면 t = SlabUnit c, slice 수 1.
    오류: SlabUnit 높이가 t 높이의 정수배가 아니면 ``ValueError``.
    """

    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    best = np.array([0.0, 0.0, 1.0])
    for translation in _translations(slab_unit, symprec_A):
        if _SLICE_EPS < translation[2] < best[2] - _SLICE_EPS:
            best = translation.copy()
    count = int(round(1.0 / best[2]))
    if not np.isclose(count * best[2], 1.0, atol=1e-4):
        raise ValueError(f"slab unit height is not an integer number of slices ({1.0 / best[2]:.4f})")
    return best @ cell, count


def shortest_inplane_translation(slab_unit: SlabUnit, *, symprec_A: float) -> np.ndarray:
    """면내 격자(centering 포함)의 가장 짧은 병진 xy(Å). 길이가 같으면 +x에 가까운 것(180° 주기).

    찌그러진 구조에서도 원자 쌍이 아니라 격자 방향을 주므로 flake 모양 기준 방향으로 쓴다.
    """

    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    basis = reduced_basis(cell[:2, :2])
    centering = [
        (translation @ cell)[:2]
        for translation in _translations(slab_unit, symprec_A)
        if abs(translation[2]) < _SLICE_EPS
    ]
    # 축소 기저의 작은 정수 조합(+ 면내 centering)만 보면 최단 벡터가 반드시 들어 있다
    return pick_shortest(
        [
            i * basis[0] + j * basis[1] + extra
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for extra in [np.zeros(2), *centering]
        ]
    )


def lowest_slice(slab_unit: SlabUnit, *, symprec_A: float) -> tuple[np.ndarray, int, np.ndarray]:
    """가장 아래 주기 slice.

    반환값
    ------
    ``(t, SlabUnit 하나의 slice 수, 가장 아래 slice 원자의 SlabUnit index)``.

    오류
    ----
    원자가 SlabUnit 높이 밖에 있거나(정규화되지 않은 SlabUnit) slice마다 원자 수가 다르면 ``ValueError``.
    """

    translation, per_unit = periodic_slice_translation(slab_unit, symprec_A=symprec_A)
    z = slab_unit.to_atoms().positions[:, 2]
    index = slice_index(z, float(translation[2]))
    if index.min() < 0 or index.max() >= per_unit:
        raise ValueError("atoms lie outside the slab unit height; the slab unit is not canonical")
    base = np.flatnonzero(index == 0)
    if len(z) != per_unit * len(base):
        raise ValueError("periodic slices do not contain equal atom counts")
    return translation, per_unit, base


def slice_index(z: np.ndarray, t_z: float) -> np.ndarray:
    """높이 z(Å)가 속한 slice 번호(0부터)."""

    return np.ceil(np.asarray(z, dtype=float) / float(t_z) - _SLICE_EPS).astype(int) - 1


def _stack_components(unit: Atoms, copies: int, bond_scale: float) -> int:
    """SlabUnit을 c 방향으로 ``copies``번 쌓은 slab(z 비주기)의 결합 덩어리 수."""

    stack = unit.copy()
    stack.pbc = (True, True, False)
    return int(bonded_components(stack.repeat((1, 1, copies)), bond_scale=bond_scale).max()) + 1


def _reject_cut_layers(unit: Atoms, thin: Atoms, *, n_slices: int, per_unit: int, bond_scale: float) -> None:
    """층이 표면과 나란한 층상 물질에서 절단면이 결합으로 이어진 층을 끊으면 ``ValueError``.

    판정
    ----
    SlabUnit을 1, 2, 3번 쌓은 slab의 결합 덩어리 수를 센다.

    - 쌓을수록 덩어리가 늘면(3번 > 1번) 층이 표면과 나란하다. 한 단위가 더하는 층 수 = (3번 − 2번)이다.
    - 늘지 않으면 3차원 결합 결정이거나 층이 표면에 수직·비스듬하다. 이때는 어떤 절단도 결합을 끊으므로
      검사하지 않는다(일반 결정과 같다).

    층이 나란하면 slice 하나에 (층 수 / slice 수)개가 있어야 한다. 새 slab의 덩어리가 그보다 많으면 절단면이
    층을 자른 것이다(잘린 층이 두 조각으로 남는다).
    """

    one = _stack_components(unit, 1, bond_scale)
    two = _stack_components(unit, 2, bond_scale)
    three = _stack_components(unit, 3, bond_scale)
    layers_per_unit = three - two
    if three <= one or layers_per_unit <= 0 or layers_per_unit % per_unit:
        return
    expected = n_slices * (layers_per_unit // per_unit)
    found = int(bonded_components(thin, bond_scale=bond_scale).max()) + 1
    if found > expected:
        raise ValueError(
            f"the termination cuts through a bonded layer ({found} bonded pieces, expected {expected} whole layers); "
            "choose the termination that cuts in the vdW gap"
        )


def slice_slab_unit(slab_unit: SlabUnit, n_slices: int, *, config: FlakeConfig | None = None) -> SlabUnit:
    """주기 slice ``n_slices``개 두께의 새 SlabUnit(같은 termination).

    단층 기판·얇은 slab에 쓴다. 새 c = ``n_slices × t``(격자 병진)라 ``build_slab``의 z 반복도 올바른
    적층을 만든다.

    입력값
    ------
    slab_unit
        termination이 정해진 SlabUnit.
    n_slices
        주기 slice 수(1 이상).
    config
        :class:`FlakeConfig`(병진 허용오차, 결합 판정 배율). ``None``이면 ``configs/structures/flake.yaml``.

    반환값
    ------
    새 :class:`SlabUnit`(``surface_id`` 없음, 아래 주의).

    오류
    ----
    ``n_slices < 1``. 절단면이 결합으로 이어진 층을 끊으면(예: 3R-MoS₂에서 S–Mo 사이를 자른 termination)
    ``ValueError``.
    층이 표면과 나란한 층상 물질에서만 검사한다. 3차원 결합 결정과 층이 기운 면은 검사하지 않는다
    (:func:`_reject_cut_layers`).

    주의
    ----
    - 2H처럼 slice 하나에 층이 둘인 물질의 단층은 만들 수 없다(단층 cell을 bulk로 쓰거나 flake의
      ``thickness_unit="layer"``를 쓴다).
    - 원자 UID 계보가 바뀌므로 새 SlabUnit에는 surface_id를 붙이지 않는다. 부모는
      ``metadata['parent_surface_id']``와 원자 배열 ``parent_atom_uid``에 남긴다.
    """

    if n_slices < 1:
        raise ValueError("n_slices must be at least 1")
    cfg = config or FlakeConfig.from_yaml()
    translation, per_unit, base = lowest_slice(slab_unit, symprec_A=cfg.translation_symprec_A)
    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    thin = Atoms(
        numbers=np.tile(atoms.numbers[base], n_slices),
        positions=np.vstack([atoms.positions[base] + k * translation for k in range(n_slices)]),
        cell=[cell[0], cell[1], n_slices * translation],
        pbc=(True, True, False),
    )
    thin.set_tags(np.zeros(len(thin), dtype=int))
    _reject_cut_layers(atoms, thin, n_slices=n_slices, per_unit=per_unit, bond_scale=cfg.bond_scale)
    uids = atoms.arrays.get("atom_uid")
    if uids is not None:
        thin.new_array(PARENT_UID_ARRAY, np.tile(np.asarray(uids)[base], n_slices))
    metadata = dict(slab_unit.metadata)
    metadata.update(
        {
            "parent_surface_id": slab_unit.surface_id or slab_unit.metadata.get("parent_surface_id"),
            "n_slices": int(n_slices),
            "slices_per_unit": int(per_unit),
            "slice_translation_A": translation.tolist(),
        }
    )
    return SlabUnit(
        thin,
        surface_id=None,
        bulk_id=slab_unit.bulk_id,
        oriented_bulk_id=slab_unit.oriented_bulk_id,
        miller=slab_unit.miller,
        t_idx=slab_unit.t_idx,
        shift=slab_unit.shift,
        metadata=metadata,
        structure_config=slab_unit.structure_config,
    )
