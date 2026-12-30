from __future__ import annotations

import pytest

from arcas.structures import StructureConfig


def test_structure_config_round_trip_and_nested_immutability() -> None:
    config = StructureConfig.from_yaml()
    restored = StructureConfig.from_dict(config.to_dict())

    assert restored.to_dict() == config.to_dict()
    assert restored.bulk.symprec_A == 0.1
    assert restored.bulk.angle_tolerance_deg == 0.1
    assert restored.surface_tagging.surface_height_A == 2.5
    with pytest.raises(TypeError):
        restored.surface_tagging.purposes["adsorption"] = (
            restored.surface_tagging.purposes["gamma"]
        )
