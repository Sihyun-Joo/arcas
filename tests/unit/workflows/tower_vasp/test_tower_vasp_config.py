from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig


def test_root_config_loads_once_as_nested_immutable_contract() -> None:
    """세 새 YAML과 기존 네 설정 source가 서로 맞는 immutable root가 된다."""

    config = TowerVaspConfig.from_yaml_paths()

    assert config.energy_force.adsorbates == ("H", "O", "OH", "OOH")
    assert dict(config.energy_force.datapoints_per_adsorbate) == {
        "H": 50,
        "O": 50,
        "OH": 50,
        "OOH": 50,
    }
    assert config.energy_force.source_pbc == (True, True, False)
    assert config.energy_force.comparison_pbc == (True, True, True)
    assert config.vasp_protocol.method_id == "rpbe-d3"
    assert config.nurion.queues["normal"]["select"] == 2
    with pytest.raises(TypeError):
        config.nurion.queues["normal"]["select"] = 1  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        config.energy_force.base_seed = 1  # type: ignore[misc]


def test_config_snapshots_are_plain_independent_copies() -> None:
    """manifest용 dictionary를 바꿔도 실행 중 root config는 바뀌지 않는다."""

    config = TowerVaspConfig.from_yaml_paths()
    snapshot = config.nurion.to_dict()
    snapshot["queues"]["normal"]["select"] = 99

    assert config.nurion.queues["normal"]["select"] == 2
