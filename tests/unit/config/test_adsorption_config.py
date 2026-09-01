from __future__ import annotations

import pytest

from arcas.adsorption import AdsorptionConfig, PlacementConfig


def test_adsorption_config_loads_once_as_frozen_nested_dataclasses() -> None:
    config = AdsorptionConfig.from_yaml()

    assert config.sites.random_oversampling_factor == 2.0
    assert config.placement.interstitial_gap_A == 0.1
    assert config.placement.min_vacuum_after_adsorption_A == 10.0
    assert config.sampling.num_random_sites == 100
    assert config.sampling.num_augmentations_per_site == 1
    assert config.sampling.soap_cutoff_A == 4.0
    assert config.sampling.soap_allow_count_fallback is True
    assert config.validation.verify_exact_rebuild_before_persist is True
    assert config.anomalies.dissociation_break_multiplier == 1.5
    assert AdsorptionConfig.from_dict(config.to_dict()) == config
    with pytest.raises((AttributeError, TypeError)):
        config.placement.interstitial_gap_A = 0.2


def test_invalid_placement_config_is_rejected() -> None:
    config = PlacementConfig.from_yaml()
    with pytest.raises(ValueError, match="cannot be negative"):
        PlacementConfig(
            interstitial_gap_A=-0.1,
            min_vacuum_after_adsorption_A=config.min_vacuum_after_adsorption_A,
            heuristic_tilt_cone_deg=config.heuristic_tilt_cone_deg,
            normal_magnitude_tolerance_A2=config.normal_magnitude_tolerance_A2,
            unit_vector_tolerance=config.unit_vector_tolerance,
            fsolve_initial_guess_multiplier=config.fsolve_initial_guess_multiplier,
            fsolve_xtol=config.fsolve_xtol,
            fsolve_max_evaluations=config.fsolve_max_evaluations,
            geometry_tolerance_A=config.geometry_tolerance_A,
        )
