from __future__ import annotations

from dataclasses import replace

import numpy as np
from ase import Atoms

from arcas.adsorption import AdsorptionAnomalyCode, AdsorptionAnomalyConfig, AdsorptionConfigurationResult, assess_adsorption_anomaly, evaluate_relaxed_adsorption_configuration, select_best_adsorption_configuration


def _adslab(adsorbate: str = "OH") -> Atoms:
    """외부 DB 없이 anomaly test에 쓸 tag 0/1/2 구조를 만든다."""

    symbols = "CuCu" + adsorbate
    positions = [[0.0, 0.0, 2.5], [0.0, 0.0, 5.0]]
    tags = [0, 1]
    if adsorbate == "O":
        positions.append([0.0, 0.0, 6.0])
        tags.append(2)
    else:
        positions.extend([[0.0, 0.0, 6.0], [0.0, 0.0, 6.97]])
        tags.extend([2, 2])
    return Atoms(
        symbols,
        positions=positions,
        cell=[15.0, 15.0, 20.0],
        pbc=True,
        tags=tags,
    )


def test_default_config_matches_property_adsorption_values() -> None:
    config = AdsorptionAnomalyConfig.from_yaml()

    assert config.initial_bond_cutoff_multiplier == 1.25
    assert config.dissociation_break_multiplier == 1.5
    assert config.desorption_height_A == 1.5
    assert config.intercalation_depth_A == 0.8
    assert config.surface_reconstruction_cutoff_multiplier == 1.5


def test_default_break_threshold_detects_dissociation_below_legacy_1_6() -> None:
    initial = _adslab("OH")
    final = initial.copy()
    initial_bond_length = float(
        np.linalg.norm(initial.positions[-1] - initial.positions[-2])
    )
    final.positions[-1, 2] = final.positions[-2, 2] + 1.55 * initial_bond_length

    result = assess_adsorption_anomaly(initial, final)

    assert result.primary_code is AdsorptionAnomalyCode.DISSOCIATED


def test_dissociation_is_code_1_and_has_priority() -> None:
    initial = _adslab("OH")
    final = initial.copy()
    final.positions[-2, 2] = 7.0
    final.positions[-1, 2] = 10.0

    result = assess_adsorption_anomaly(initial, final)

    assert result.primary_code is AdsorptionAnomalyCode.DISSOCIATED
    assert AdsorptionAnomalyCode.DESORBED in result.detected_codes
    assert result.initial_adsorbate_bond_count == 1
    assert result.broken_adsorbate_bond_count == 1


def test_legacy_height_desorption_and_intercalation_are_reproduced() -> None:
    initial = _adslab("O")
    desorbed = initial.copy()
    desorbed.positions[-1, 2] = 6.6
    intercalated = initial.copy()
    intercalated.positions[-1, 2] = 3.5

    desorption = assess_adsorption_anomaly(initial, desorbed)
    insertion = assess_adsorption_anomaly(initial, intercalated)

    assert desorption.primary_code is AdsorptionAnomalyCode.DESORBED
    assert insertion.primary_code is AdsorptionAnomalyCode.INTERCALATED


def test_surface_reconstruction_is_code_4() -> None:
    initial = _adslab("O")
    # code 1–3을 피하면서 tag=0 Cu를 멀리 옮겨 slab 내부 bond를 끊습니다.
    final = initial.copy()
    final.positions[0, 0] = 7.0

    result = assess_adsorption_anomaly(initial, final)

    assert result.primary_code is AdsorptionAnomalyCode.SURFACE_RECONSTRUCTED
    assert result.surface_lost_bond_count > 0


def test_separate_relaxed_slab_can_be_surface_reference() -> None:
    initial = _adslab("O")
    reference = initial[np.asarray(initial.get_tags()) != 2]

    result = assess_adsorption_anomaly(
        initial,
        initial.copy(),
        reference_slab_atoms=reference,
    )

    assert result.primary_code is AdsorptionAnomalyCode.NORMAL
    assert result.surface_reference == "separate_relaxed_slab"


def test_best_selection_excludes_anomaly_and_unconverged() -> None:
    initial = _adslab("O")
    normal = assess_adsorption_anomaly(initial, initial.copy())
    high = initial.copy()
    high.positions[-1, 2] = 6.6
    anomalous = assess_adsorption_anomaly(initial, high)
    candidates = [
        AdsorptionConfigurationResult("anomaly-low", -2.0, True, anomalous),
        AdsorptionConfigurationResult("unconverged", -1.0, False, normal),
        AdsorptionConfigurationResult("clean", 0.2, True, normal),
    ]

    permissive = select_best_adsorption_configuration(candidates)
    strict = select_best_adsorption_configuration(
        candidates,
        require_converged=True,
    )

    assert strict is not None and strict.configuration_id == "clean"
    assert permissive is not None and permissive.configuration_id == "unconverged"


def test_relaxed_configuration_evaluation_combines_energy_and_anomaly() -> None:
    initial = _adslab("O")
    final = initial.copy()

    result = evaluate_relaxed_adsorption_configuration(
        "config-1",
        initial,
        final,
        adslab_energy_eV=-20.0,
        slab_energy_eV=-10.0,
        adsorbate_reference_energy_eV=-7.0,
        converged=False,
    )

    assert result.adsorption_energy_eV == -3.0
    assert result.converged is False
    assert result.anomaly.primary_code is AdsorptionAnomalyCode.NORMAL


def test_surface_reconstruction_tolerance_is_configurable() -> None:
    initial = _adslab("O")
    final = initial.copy()
    final.positions[0, 0] = 4.8
    config = AdsorptionAnomalyConfig.from_yaml()
    loose = replace(config, surface_reconstruction_cutoff_multiplier=3.0)

    default_result = assess_adsorption_anomaly(initial, final, config=config)
    loose_result = assess_adsorption_anomaly(initial, final, config=loose)

    assert default_result.primary_code is AdsorptionAnomalyCode.SURFACE_RECONSTRUCTED
    assert loose_result.primary_code is AdsorptionAnomalyCode.NORMAL
