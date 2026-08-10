"""표면 구조 동등성 판정의 계약을 고정한다.

각 테스트는 등가군의 항목 하나씩을 검증한다. "무엇을 무시하고 무엇을 무시하지 않는가"가
이 함수의 전부이므로, 항목마다 무시해야 할 것과 무시하면 안 될 것을 짝지어 검사한다.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arcas.structures import EquivalenceConfig, surfaces_equivalent


@pytest.fixture(scope="module")
def config() -> EquivalenceConfig:
    return EquivalenceConfig.from_yaml()


def _slab() -> Atoms:
    """진공을 가진 작은 2원소 TTF slab. 위아래가 다른 원소라 비대칭이다."""

    return Atoms(
        symbols="CuCuAgAg",
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 2.0],
            [1.5, 1.5, 2.0],
        ],
        cell=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 17.0]],
        pbc=[True, True, False],
    )


# ── 사다리 ──────────────────────────────────────────────────────────────────


def test_same_object_is_identical(config) -> None:
    """자기 자신과 비교하면 사다리 세 칸이 모두 참이고 reason 이 없다."""

    result = surfaces_equivalent(_slab(), _slab(), config=config)
    assert (result.material_equivalent, result.cell_equivalent, result.identical) == (
        True,
        True,
        True,
    )
    assert result.reason is None
    assert result.permutation == (0, 1, 2, 3)


def test_vacuum_difference_separates_material_from_cell(config) -> None:
    """진공만 다르면 같은 표면이지만 같은 계산 cell 은 아니다."""

    other = _slab()
    cell = other.cell.array.copy()
    cell[2, 2] = 22.0
    other.set_cell(cell, scale_atoms=False)

    result = surfaces_equivalent(_slab(), other, config=config)
    assert result.material_equivalent is True  # 같은 표면
    assert result.cell_equivalent is False  # 다른 계산 cell
    assert result.identical is False
    assert result.reason == "periodic_cell"
    assert result.vacuum_difference_A == pytest.approx(5.0)


def test_atom_reordering_is_material_but_not_identical(config) -> None:
    """원자 순서만 바뀌면 물리적으로는 같지만 identical 은 아니다."""

    reordered = _slab()[[2, 0, 3, 1]]

    result = surfaces_equivalent(_slab(), reordered, config=config)
    assert result.cell_equivalent is True
    assert result.identical is False
    assert result.reason == "atom_order"
    # permutation 으로 원자별 물성을 옮길 수 있어야 한다.
    assert result.permutation == (2, 0, 3, 1)


def test_ladder_is_monotonic(config) -> None:
    """위 칸이 참이면 아래 칸도 반드시 참이다 — 사다리 구조 자체를 고정한다."""

    for other in (_slab(), _slab()[[3, 2, 1, 0]]):
        result = surfaces_equivalent(_slab(), other, config=config)
        assert not (result.identical and not result.cell_equivalent)
        assert not (result.cell_equivalent and not result.material_equivalent)


# ── 무시해야 하는 것 ─────────────────────────────────────────────────────────


def test_inplane_translation_is_ignored(config) -> None:
    """면내 평행이동은 주기적이므로 같은 표면이다 (cell 밖으로 감겨도 마찬가지)."""

    shifted = _slab()
    shifted.positions[:, :2] += np.array([2.4, 1.1])

    assert surfaces_equivalent(_slab(), shifted, config=config).material_equivalent


def test_normal_translation_is_ignored(config) -> None:
    """진공 속 절대 위치는 물리에 영향이 없다."""

    lifted = _slab()
    lifted.positions[:, 2] += 6.0

    assert surfaces_equivalent(_slab(), lifted, config=config).material_equivalent


def test_rigid_rotation_of_the_whole_cell_is_ignored(config) -> None:
    """cell 과 좌표를 함께 회전한 것은 좌표계만 바꾼 것이다."""

    angle = np.deg2rad(37.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = _slab()
    rotated.set_cell((rotation @ rotated.cell.array.T).T, scale_atoms=False)
    rotated.set_positions((rotation @ rotated.positions.T).T)

    result = surfaces_equivalent(_slab(), rotated, config=config)
    assert result.cell_equivalent is True


def _asymmetric_slab() -> Atoms:
    """면내 배치가 중심대칭이 아닌 slab.

    주기 cell 안의 점 **두 개**는 언제나 중간점에 대해 중심대칭이므로, C2 회전이 실제로
    필요한지 보려면 같은 원소가 셋 이상 비대칭으로 놓여야 한다.
    """

    return Atoms(
        symbols="CuCuCuAg",
        positions=np.array(
            [[0.0, 0.0, 0.0], [2.4, 0.6, 0.0], [0.6, 3.0, 0.0], [1.8, 4.2, 2.0]]
        ),
        cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 17.0]],
        pbc=[True, True, False],
    )


def test_inplane_c2_rotation_is_ignored(config) -> None:
    """법선축 180° 회전은 proper 연산이므로 기본값에서도 같은 표면이다.

    이 배치는 C2 없이는 3.39 Å 어긋난다. 즉 판정이 C2 를 실제로 적용해서 맞춘 것이지,
    우연히 대칭이라 맞은 것이 아니다.
    """

    turned = _asymmetric_slab()
    turned.positions[:, :2] *= -1.0

    result = surfaces_equivalent(_asymmetric_slab(), turned, config=config)
    assert result.material_equivalent is True
    assert result.inplane_c2_applied is True
    assert result.normal_reversed is False


# ── 무시하면 안 되는 것 ──────────────────────────────────────────────────────


def test_flipping_top_and_bottom_is_rejected_by_default(config) -> None:
    """⭐ 천장/바닥 교환은 기본적으로 다른 표면이다 — 흡착에서 결정적."""

    flipped = _slab()
    flipped.positions[:, 2] *= -1.0

    assert surfaces_equivalent(_slab(), flipped, config=config).material_equivalent is False


def test_flipping_is_accepted_only_when_explicitly_allowed(config) -> None:
    """γ 비교에서만 뒤집기를 허용한다."""

    flipped = _slab()
    flipped.positions[:, 2] *= -1.0

    result = surfaces_equivalent(
        _slab(), flipped, allow_normal_reversal=True, config=config
    )
    assert result.material_equivalent is True
    assert result.normal_reversed is True


def test_moving_one_atom_is_rejected(config) -> None:
    """원자 하나를 옮기면 다른 표면이고, 얼마나 옮겼는지 보고한다."""

    moved = _slab()
    moved.positions[0, 0] += 0.4

    result = surfaces_equivalent(_slab(), moved, config=config)
    assert result.material_equivalent is False
    assert result.reason == "positions"
    assert result.mapping_error_A == pytest.approx(0.4, abs=1.0e-9)


def test_different_composition_stops_early(config) -> None:
    """조성이 다르면 값비싼 매칭을 하지 않고 즉시 이유를 알려준다."""

    other = _slab()
    other.numbers[0] = 79  # Cu -> Au

    result = surfaces_equivalent(_slab(), other, config=config)
    assert (result.material_equivalent, result.reason) == (False, "composition")
    assert result.mapping_error_A == float("inf")


def test_different_atom_count_stops_early(config) -> None:
    assert surfaces_equivalent(_slab(), _slab()[:3], config=config).reason == "atom_count"


def test_basis_reselection_is_the_same_surface(config) -> None:
    """같은 격자를 (a, a+b) 로 적은 것은 **같은 표면**이다 (2026-08-08 확장).

    예전에는 ``reason='cell'`` 로 기각했다. legacy ``primplane_lemat`` 의 cell 과 ARCAS
    ``OrientedBulk`` 의 cell 을 맞대어 γ 라벨을 옮기려면 이 둘을 같다고 봐야 한다.
    원자는 하나도 움직이지 않았고 cell 을 적는 방법만 바뀌었다.
    """

    other = _slab()
    cell = other.cell.array.copy()
    cell[1] = cell[0] + cell[1]
    other.set_cell(cell, scale_atoms=False)

    result = surfaces_equivalent(_slab(), other, config=config)
    assert result.material_equivalent is True
    assert result.inplane_transform is not None
    # basis 재선택은 proper 변환이므로 거울이 필요 없다.
    assert result.inplane_mirrored is False


def test_basis_swap_is_the_same_surface(config) -> None:
    """a 와 b 를 맞바꿔 적어도 같은 표면이다."""

    other = _slab()
    cell = other.cell.array.copy()
    cell[[0, 1]] = cell[[1, 0]]
    other.set_cell(cell, scale_atoms=False)

    assert surfaces_equivalent(_slab(), other, config=config).material_equivalent is True


def test_inplane_mirror_needs_explicit_permission(config) -> None:
    """면내 거울은 3D 에서 improper 이므로 기본은 금지, 명시할 때만 허용한다."""

    mirrored = _slab()
    positions = mirrored.positions.copy()
    positions[:, 0] = -positions[:, 0]
    mirrored.set_positions(positions)

    assert (
        surfaces_equivalent(_slab(), mirrored, config=config).inplane_mirrored is False
    )
    allowed = surfaces_equivalent(
        _slab(), mirrored, allow_inplane_mirror=True, config=config
    )
    assert allowed.material_equivalent is True


def test_mixed_pbc_is_the_same_material_but_a_different_cell(config) -> None:
    """legacy TTT/TTF 혼재를 '같은 물질, 다른 계산 cell'로 정확히 구분한다."""

    periodic = _slab()
    periodic.set_pbc([True, True, True])

    result = surfaces_equivalent(_slab(), periodic, config=config)
    assert result.material_equivalent is True
    assert result.cell_equivalent is False
    assert result.reason == "periodic_cell"


# ── tag ─────────────────────────────────────────────────────────────────────


def test_tags_are_ignored_unless_requested(config) -> None:
    """tag 는 기본적으로 기하가 아니므로 무시하지만, 요청하면 구분한다.

    탄화물 표면 위의 CO 처럼 흡착종 C 와 표면 C 를 원소만으로 못 가르는 경우를 위한 것이다.
    """

    tagged = _slab()
    tagged.set_tags([0, 0, 2, 2])

    assert surfaces_equivalent(_slab(), tagged, config=config).cell_equivalent is True
    assert (
        surfaces_equivalent(_slab(), tagged, match_tags=True, config=config).reason
        == "composition"
    )


# ── 입력 계약 ────────────────────────────────────────────────────────────────


def test_degenerate_cell_is_an_error_not_a_verdict(config) -> None:
    """비교할 수 없는 입력은 '다르다'로 감추지 않고 오류를 낸다."""

    degenerate = _slab()
    degenerate.set_cell(
        [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 17.0]], scale_atoms=False
    )
    with pytest.raises(ValueError):
        surfaces_equivalent(_slab(), degenerate, config=config)


def test_unsupported_input_type_is_rejected(config) -> None:
    with pytest.raises(TypeError, match="ase.Atoms"):
        surfaces_equivalent(_slab(), "not a structure", config=config)


def test_config_rejects_inverted_tolerance_ladder() -> None:
    """identical 이 material 보다 느슨하면 사다리가 뒤집히므로 설정 단계에서 막는다."""

    with pytest.raises(ValueError, match="identical_tolerance_A"):
        EquivalenceConfig(
            position_tolerance_A=1.0e-10,
            cell_tolerance_A=1.0e-7,
            identical_tolerance_A=1.0e-7,
            degenerate_area_tolerance_A2=1.0e-12,
            inplane_gram_tolerance_A2=1.0e-6,
            inplane_transform_range=2,
        )
