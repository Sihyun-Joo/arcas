from __future__ import annotations

from arcas.config import default_config_path, load_yaml_mapping
from arcas.structures import SurfaceTaggingConfig


def test_surface_tagging_policies_are_separate_by_slab_purpose() -> None:
    document = load_yaml_mapping(
        default_config_path("structures/surface_tagging.yaml")
    )
    tagging = document["surface_tagging"]
    purposes = tagging["purposes"]

    assert tagging["strategy"] == "top_height"
    assert tagging["surface_height_A"] == 2.5

    assert set(purposes) == {"adsorption", "gamma"}
    assert purposes["adsorption"] is not purposes["gamma"]

    for purpose in ("adsorption", "gamma"):
        assert set(purposes[purpose]) == {"enabled", "tag_top", "tag_bottom"}
        assert purposes[purpose]["enabled"] is True
        assert purposes[purpose]["tag_top"] is True
        assert purposes[purpose]["tag_bottom"] is False


def test_surface_tagging_yaml_loads_as_typed_config() -> None:
    config = SurfaceTaggingConfig.from_yaml()
    assert config.strategy == "top_height"
    assert config.surface_height_A == 2.5
    assert config.policy_for("adsorption").tag_top is True
    assert config.policy_for("gamma").tag_bottom is False
