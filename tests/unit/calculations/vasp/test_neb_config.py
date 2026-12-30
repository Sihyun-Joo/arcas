"""Native setup and accumulated budget/static regression agreements."""

from dataclasses import replace

import pytest

from arcas.calculations.vasp.neb_config import StageConfig, rank_layout
from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
from arcas.config.loader import default_config_path


def test_one_stage_budget_is_not_reset_on_warm_restart():
    stage = StageConfig(True, 0.05, 500, "quick_min", 0.1, 0.2)
    tags = stage.incar(n_images_total=10, spring=5, climbing=True, consumed_steps=317)
    assert tags["NSW"] == 183 and tags["IMAGES"] == 8
    assert tags["LCLIMB"] is True and tags["IOPT"] == 3
    assert tags["EDIFFG"] == -0.05 and tags["SPRING"] == -5
    with pytest.raises(ValueError, match="exhausted"):
        stage.incar(n_images_total=10, spring=5, climbing=True, consumed_steps=500)
    assert (
        stage.incar(n_images_total=10, spring=5, climbing=False, consumed_steps=0)[
            "LCLIMB"
        ]
        is False
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("fmax", float("nan")),
        ("timestep", float("inf")),
        ("max_steps", True),
        ("maxmove", -1),
    ],
)
def test_bad_stage_values_rejected(key, value):
    stage = StageConfig(True, 0.05, 500, "quick_min", 0.1, 0.2)
    with pytest.raises((ValueError, TypeError)):
        replace(stage, **{key: value})


def test_rank_layout_uses_moving_image_count():
    assert rank_layout(40, 10, {"NCORE": 1}) == {"NCORE": 1}
    assert rank_layout(64, 10, {"NCORE": 4}) == {"NCORE": 4}
    with pytest.raises(ValueError, match="NCORE"):
        rank_layout(40, 10, {"NCORE": 4})
    with pytest.raises(ValueError, match="divisible"):
        rank_layout(40, 9, {"NCORE": 1})
    with pytest.raises(ValueError, match="both"):
        rank_layout(64, 10, {"NCORE": 4, "NPAR": 2})


def test_native_protocol_has_only_electronic_tags_and_static_stays_strict():
    protocol = VaspProtocolConfig.from_yaml(
        default_config_path("calculations/vasp/oc20_rpbe_d3_neb.yaml")
    )
    assert protocol.incar["EDIFF"] == 1e-6
    assert not {"NSW", "IMAGES", "NCORE", "LCLIMB"} & set(protocol.incar)
    with pytest.raises(ValueError, match="unsupported INCAR"):
        replace(protocol, incar={**protocol.incar, "LCLIMB": True})
    old = VaspProtocolConfig.from_yaml()
    with pytest.raises(ValueError, match="static"):
        replace(old, incar={**old.incar, "NSW": 10})


def test_default_native_force_targets_and_step_budgets_match_approved_values():
    """Use the same threshold but do not mix with IDPP artificial residuals."""
    from arcas.calculations.vasp.neb_config import BandConfig
    from arcas.config.loader import load_yaml_mapping

    path = default_config_path("calculations/vasp/band.yaml")
    band = BandConfig.from_yaml(path)
    assert band.endpoint_fmax == 0.03
    assert band.endpoint_max_steps == 500
    for stage in (band.ordinary, band.climbing):
        assert stage.fmax == 0.03
        assert stage.max_steps == 500
    interpolation = load_yaml_mapping(path)["calculation"]["neb"]["interpolation"]
    assert interpolation["fmax_eV_A"] == 0.10
    assert interpolation["max_steps"] == 500
