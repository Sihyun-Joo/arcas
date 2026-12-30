"""Computes stability relative to the convex hull and enforces miller index protection."""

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
    """To construct the A-B-C hull, seven subsystems are required."""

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
    """Determine that an EAH with exactly the composition lying on the hull has zero energy and is
    classified as stable.
    """

    entries = [
        _entry("A", "A", ["A"], -1.0),
        _entry("B", "B", ["B"], -2.0),
        _entry("AB", "AB", ["A", "B"], -3.0),  # Formation energy: -1.5 eV/atom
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
    """If the energy is higher than the hull by 0.2 eV/atom, the EAH must also be 0.2."""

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
    assert result.is_metastable is False  # Base threshold value exceeding 0.1 eV/atom
    assert result.hull_energy_per_atom_eV == pytest.approx(-3.0, abs=1e-9)


def test_structure_below_reference_hull_becomes_a_new_stable_phase(config) -> None:
    """Return a new stable phase with EAH=0 instead of treating it as an exception to the reference
    hull.
    """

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
    """Return an error if no reference energy is provided, without substituting with another value."""

    with pytest.raises(ValueError, match="no hull reference entry"):
        calculate_energy_above_hull(
            composition="AB",
            energy_per_atom_eV=-1.0,
            reference_entries=[],
            config=config,
        )
