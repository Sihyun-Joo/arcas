from __future__ import annotations

import pytest

from arcas.adsorbates import (
    AdsorbateReferenceEnergyRepository,
    AdsorbateRepository,
)
from arcas.calculators import CalculationMethodRegistry


def test_real_adsorbate_asset_uses_method_selected_reference_set() -> None:
    """실제 4-tuple asset의 OOH를 rpbe-d3 기준 에너지와 연결한다."""

    adsorbate = AdsorbateRepository().get_by_smiles("*OOH")
    method = CalculationMethodRegistry.from_yaml().get("rpbe-d3")
    reference = AdsorbateReferenceEnergyRepository().get_for_method(
        method,
        adsorbate,
    )

    assert reference.reference_set_id == method.adsorbate_reference_set_id
    assert reference.element_counts == (("H", 1), ("O", 2))
    assert reference.total_energy_eV == pytest.approx(-17.93461)
