"""convex hull 대비 안정성 계산과 눈금 보호 장치를 고정한다."""

from __future__ import annotations

import pytest

from arcas.properties import PropertyConfig, calculate_energy_above_hull
from arcas.storage import HullReferenceEntry, hull_system_name, subsystem_names


@pytest.fixture
def config():
    return PropertyConfig.from_yaml().stability


def _entry(entry_id: str, composition: str, elements, energy_per_atom: float):
    return HullReferenceEntry(
        entry_id=entry_id,
        composition=composition,
        elements=tuple(elements),
        energy_per_atom_eV=energy_per_atom,
        e_above_hull_eVA=None,
    )


def test_subsystem_names_cover_every_sub_chemistry() -> None:
    """A-B-C 의 hull 을 만들려면 부분계 7개가 모두 필요하다."""

    assert subsystem_names(["Y", "Ir", "Os"]) == (
        "Ir",
        "Os",
        "Y",
        "Ir-Os",
        "Ir-Y",
        "Os-Y",
        "Ir-Os-Y",
    )
    assert subsystem_names(["Cu"]) == ("Cu",)
    assert hull_system_name(["Os", "Ir"]) == "Ir-Os"
    with pytest.raises(ValueError):
        subsystem_names([])


def test_energy_above_hull_is_zero_on_the_hull(config) -> None:
    """hull 위에 정확히 놓인 조성의 EAH 는 0 이고 안정으로 판정된다."""

    entries = [
        _entry("A", "A", ["A"], -1.0),
        _entry("B", "B", ["B"], -2.0),
        _entry("AB", "AB", ["A", "B"], -3.0),  # 형성 에너지 -1.5 eV/atom
    ]
    result = calculate_energy_above_hull(
        composition="AB",
        energy_per_atom_eV=-3.0,
        reference_entries=entries,
        config=config,
    )
    assert result.e_above_hull_eV_atom == pytest.approx(0.0, abs=1e-9)
    assert result.reference_hull_delta_eV_atom == pytest.approx(0.0, abs=1e-9)
    assert result.is_new_stable_phase is False
    assert result.is_stable is True
    assert result.is_metastable is True
    assert result.n_reference_entries == 3


def test_energy_above_hull_measures_distance_from_the_hull(config) -> None:
    """hull 보다 0.2 eV/atom 높으면 EAH 도 0.2 여야 한다."""

    entries = [
        _entry("A", "A", ["A"], -1.0),
        _entry("B", "B", ["B"], -2.0),
        _entry("AB", "AB", ["A", "B"], -3.0),
    ]
    result = calculate_energy_above_hull(
        composition="AB",
        energy_per_atom_eV=-2.8,
        reference_entries=entries,
        config=config,
    )
    assert result.e_above_hull_eV_atom == pytest.approx(0.2, abs=1e-9)
    assert result.reference_hull_delta_eV_atom == pytest.approx(0.2, abs=1e-9)
    assert result.is_new_stable_phase is False
    assert result.is_stable is False
    assert result.is_metastable is False  # 기본 문턱값 0.1 eV/atom 초과
    assert result.hull_energy_per_atom_eV == pytest.approx(-3.0, abs=1e-9)


def test_structure_below_reference_hull_becomes_a_new_stable_phase(config) -> None:
    """기존 reference hull보다 낮은 구조는 예외가 아니라 EAH=0인 새 안정상이다."""

    entries = [
        _entry("A", "A", ["A"], -1.0),
        _entry("B", "B", ["B"], -2.0),
        _entry("AB", "AB", ["A", "B"], -3.0),
    ]
    result = calculate_energy_above_hull(
        composition="AB",
        energy_per_atom_eV=-3.2,
        reference_entries=entries,
        config=config,
    )

    assert result.reference_hull_delta_eV_atom == pytest.approx(-0.2, abs=1e-9)
    assert result.e_above_hull_eV_atom == pytest.approx(0.0, abs=1e-9)
    assert result.hull_energy_per_atom_eV == pytest.approx(-3.2, abs=1e-9)
    assert result.is_new_stable_phase is True
    assert result.is_stable is True
    assert result.is_metastable is True


def test_missing_reference_entries_are_an_error_not_a_guess(config) -> None:
    """기준 상이 없으면 다른 값으로 대체하지 않고 오류를 낸다."""

    with pytest.raises(ValueError, match="no hull reference entry"):
        calculate_energy_above_hull(
            composition="AB",
            energy_per_atom_eV=-1.0,
            reference_entries=[],
            config=config,
        )
