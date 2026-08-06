from __future__ import annotations

from arcas.structures import TerminationConfig


def test_default_termination_config_uses_sparse_legacy_height_policy() -> None:
    config = TerminationConfig.from_yaml()
    assert config.height_tolerance_A == 0.2
    assert config.grouping == "greedy_from_top_representative"
