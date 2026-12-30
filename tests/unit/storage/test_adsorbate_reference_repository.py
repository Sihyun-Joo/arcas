from __future__ import annotations

from dataclasses import replace

import pytest
from ase import Atoms

from arcas.adsorption import Adsorbate
from arcas.calculations import CalculationMethodRegistry
from arcas.storage import AdsorbateReferenceEnergyRepository


def _adsorbate(formula: str) -> Adsorbate:
    """Create a small adsorbate for elemental composition summation test."""

    return Adsorbate(Atoms(formula), binding_indices=(0,))


def test_d3_reference_uses_element_composition_without_duplicate_species_values() -> (
    None
):
    methods = CalculationMethodRegistry.from_yaml()
    references = AdsorbateReferenceEnergyRepository()
    method = methods.get("oc20-d3")

    hydrogen = references.get_for_method(method, _adsorbate("H"))
    oxygen = references.get_for_method(method, _adsorbate("O"))
    hydroxyl = references.get_for_method(method, _adsorbate("OH"))
    hydroperoxyl = references.get_for_method(method, _adsorbate("OOH"))

    assert hydroxyl.total_energy_eV == pytest.approx(
        hydrogen.total_energy_eV + oxygen.total_energy_eV
    )
    assert hydroperoxyl.total_energy_eV == pytest.approx(
        hydrogen.total_energy_eV + 2 * oxygen.total_energy_eV
    )
    assert hydroperoxyl.element_counts == (("H", 1), ("O", 2))
    assert hydroperoxyl.reference_set_id == "rpbe_d3bj_rhe_refs_v1"
    assert len(hydroperoxyl.lookup_sha256) == 64
    assert hydroperoxyl.to_dict()["elements"][1]["count"] == 2


def test_d3_missing_carbon_reference_raises_without_fallback() -> None:
    methods = CalculationMethodRegistry.from_yaml()
    references = AdsorbateReferenceEnergyRepository()

    with pytest.raises(ValueError, match="no values for elements.*C"):
        references.get_for_method(methods.get("oc20-d3"), _adsorbate("CO"))


def test_no_d3_reference_supports_registered_carbon_and_nitrogen() -> None:
    methods = CalculationMethodRegistry.from_yaml()
    references = AdsorbateReferenceEnergyRepository()

    result = references.get_for_method(methods.get("oc20"), _adsorbate("CN"))

    assert result.element_counts == (("C", 1), ("N", 1))
    assert len(result.element_reference_energies_eV) == 2


def test_method_and_reference_d3_conditions_must_match() -> None:
    methods = CalculationMethodRegistry.from_yaml()
    references = AdsorbateReferenceEnergyRepository()
    changed_method = replace(methods.get("oc20-d3"), d3_damping="zero")

    with pytest.raises(ValueError, match="incompatible"):
        references.get_for_method(changed_method, _adsorbate("O"))


def test_reference_yaml_rejects_contradictory_dispersion_fields(tmp_path) -> None:
    """Abort if D3 detailed values remain in the D3 set when loading."""

    path = tmp_path / "references.yaml"
    path.write_text(
        """\
schema_version: 3
units: eV
reference_sets:
  broken_v1:
    energy_model: element_sum
    functional: rpbe
    dispersion: null
    d3_damping: bj
    d3_xc: null
    d3_three_body: null
    missing_element_policy: raise
    element_energies_eV:
      H: -1.0
    provenance: {}
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="null D3 fields"):
        AdsorbateReferenceEnergyRepository(path)
