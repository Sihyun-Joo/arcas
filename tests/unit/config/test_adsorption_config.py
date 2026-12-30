from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml
from ase import Atoms

from arcas.adsorption import AdsorptionConfig, PlacementConfig
from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig, SamplingConfig
from arcas.adsorption.anomalies import AdsorptionAnomalyCode, assess_adsorption_anomaly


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


def test_yaml_threshold_controls_actual_evaluation_and_is_frozen(tmp_path) -> None:
    """Verify and validate actual code 2 changes, not just the confirmation of value reading."""

    path = tmp_path / "anomalies.yaml"
    settings = AdsorptionAnomalyConfig.from_yaml().to_dict()
    path.write_text(yaml.safe_dump({"anomalies": settings}), encoding="utf-8")
    first = AdsorptionAnomalyConfig.from_yaml(path)
    atoms = Atoms(
        "CuO", positions=[[0, 0, 0], [0, 0, 3.069]], cell=[15, 15, 20], tags=[1, 2]
    )
    settings["desorption_contact_multiplier"] = 1.6
    path.write_text(yaml.safe_dump({"anomalies": settings}), encoding="utf-8")
    second = AdsorptionAnomalyConfig.from_yaml(path)
    assert first.desorption_contact_multiplier == 1.5
    assert (
        assess_adsorption_anomaly(atoms, atoms.copy(), config=first).primary_code
        is AdsorptionAnomalyCode.DESORBED
    )
    assert (
        assess_adsorption_anomaly(atoms, atoms.copy(), config=second).primary_code
        is AdsorptionAnomalyCode.NORMAL
    )


@pytest.mark.parametrize(
    "value", [None, True, False, 0, -1, float("nan"), float("inf"), "bad"]
)
def test_invalid_contact_setting_rejected_in_yaml_and_constructor(
    tmp_path, value
) -> None:
    config = AdsorptionAnomalyConfig.from_yaml()
    settings = config.to_dict()
    settings["desorption_contact_multiplier"] = value
    path = tmp_path / "anomalies.yaml"
    path.write_text(yaml.safe_dump({"anomalies": settings}), encoding="utf-8")
    with pytest.raises(ValueError, match="desorption_contact_multiplier"):
        AdsorptionAnomalyConfig.from_yaml(path)
    with pytest.raises(ValueError, match="desorption_contact_multiplier"):
        replace(config, desorption_contact_multiplier=value)


def test_missing_or_mixed_desorption_keys_are_not_guessed() -> None:
    settings = AdsorptionAnomalyConfig.from_yaml().to_dict()
    mixed = {**settings, "desorption_height_A": 1.5}
    settings.pop("desorption_contact_multiplier")
    for document in (settings, mixed):
        with pytest.raises(ValueError, match="desorption_contact_multiplier"):
            AdsorptionAnomalyConfig.from_dict(document)


def test_complete_snapshot_never_reads_current_yaml(monkeypatch) -> None:
    config = AdsorptionConfig.from_yaml()
    snapshot = config.to_dict()

    def forbidden(*args, **kwargs):
        pytest.fail("complete snapshot must not read current YAML")

    for cls in (AdsorptionConfig, AdsorptionAnomalyConfig, SamplingConfig):
        monkeypatch.setattr(cls, "from_yaml", forbidden)
    assert AdsorptionConfig.from_dict(snapshot) == config


def test_archival_height_is_preserved_but_cannot_evaluate() -> None:
    snapshot = AdsorptionConfig.from_yaml().to_dict()
    settings = snapshot["anomalies"]
    settings.pop("desorption_contact_multiplier")
    settings["desorption_height_A"] = 1.7
    restored = AdsorptionConfig.from_dict(snapshot)
    assert restored.to_dict() == snapshot
    assert restored.anomalies.desorption_height_A == 1.7
    with pytest.raises(ValueError, match="archival only"):
        restored.anomalies.require_contact_multiplier()
    atoms = Atoms(
        "CuO", positions=[[0, 0, 0], [0, 0, 1]], cell=[15, 15, 20], tags=[1, 2]
    )
    with pytest.raises(ValueError, match="archival only"):
        assess_adsorption_anomaly(atoms, atoms.copy(), config=restored.anomalies)


def test_numpy_multiplier_serializes_as_plain_yaml_number() -> None:
    config = replace(
        AdsorptionAnomalyConfig.from_yaml(),
        desorption_contact_multiplier=np.float64(1.6),
    )
    snapshot = yaml.safe_load(yaml.safe_dump(config.to_dict()))
    assert AdsorptionAnomalyConfig.from_dict(snapshot) == config


def test_absent_legacy_anomaly_is_not_filled_with_new_defaults() -> None:
    snapshot = AdsorptionConfig.from_yaml().to_dict()
    snapshot.pop("anomalies")
    restored = AdsorptionConfig.from_dict(snapshot)
    assert restored.anomalies is None
    assert restored.to_dict() == snapshot
