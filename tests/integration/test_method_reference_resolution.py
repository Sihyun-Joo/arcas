from __future__ import annotations

import pytest

from arcas.calculations import CalculationMethodRegistry
from arcas.storage import AdsorbateReferenceEnergyRepository, AdsorbateRepository


def test_real_adsorbate_asset_uses_method_selected_reference_set() -> None:
    """Connect the actual 4-tuple asset's OOH to the oc20-d3(RPBE-D3) energy."""

    adsorbate = AdsorbateRepository().get_by_smiles("*OOH")
    method = CalculationMethodRegistry.from_yaml().get("oc20-d3")
    reference = AdsorbateReferenceEnergyRepository().get_for_method(
        method,
        adsorbate,
    )

    assert reference.reference_set_id == method.adsorbate_reference_set_id
    assert reference.element_counts == (("H", 1), ("O", 2))
    assert reference.total_energy_eV == pytest.approx(-17.93461)
