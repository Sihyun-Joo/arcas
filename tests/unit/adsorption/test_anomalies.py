from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.data import covalent_radii

from arcas.adsorption import (
    AdsorptionAnomalyCode,
    AdsorptionAnomalyConfig,
    AdsorptionConfigurationResult,
    assess_adsorption_anomaly,
    evaluate_relaxed_adsorption_configuration,
    select_best_adsorption_configuration,
)


def _adslab(adsorbate: str = "OH") -> Atoms:
    """Create tag 0/1/2 structural configurations for anomaly testing without an external database."""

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
    assert config.desorption_contact_multiplier == 1.5
    assert config.desorption_height_A is None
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
    final.positions[-2, 2] = 9.0
    final.positions[-1, 2] = 12.0

    result = assess_adsorption_anomaly(initial, final)

    assert result.primary_code is AdsorptionAnomalyCode.DISSOCIATED
    assert AdsorptionAnomalyCode.DESORBED in result.detected_codes
    assert result.initial_adsorbate_bond_count == 1
    assert result.broken_adsorbate_bond_count == 1


def test_contact_desorption_and_legacy_intercalation() -> None:
    initial = _adslab("O")
    desorbed = initial.copy()
    desorbed.positions[-1, 2] = 8.0
    intercalated = initial.copy()
    intercalated.positions[-1, 2] = 3.5

    desorption = assess_adsorption_anomaly(initial, desorbed)
    insertion = assess_adsorption_anomaly(initial, intercalated)

    assert desorption.primary_code is AdsorptionAnomalyCode.DESORBED
    assert insertion.primary_code is AdsorptionAnomalyCode.INTERCALATED


def test_surface_reconstruction_is_code_4() -> None:
    initial = _adslab("O")
    # Move the tag=0 Cu far away from code 1–3 to break the internal bonds within the slab.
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
    high.positions[-1, 2] = 8.0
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


def test_height_false_positive_and_lateral_desorption() -> None:
    """Determine code 2 based on actual contact rather than height."""

    initial = _adslab("O")
    touching = initial.copy()
    touching.positions[-1, 2] = 6.6
    detached = initial.copy()
    detached.positions[-1, 0] = 5.0
    assert (
        assess_adsorption_anomaly(initial, touching).primary_code
        is AdsorptionAnomalyCode.NORMAL
    )
    assert (
        assess_adsorption_anomaly(initial, detached).primary_code
        is AdsorptionAnomalyCode.DESORBED
    )


@pytest.mark.parametrize("offset,desorbed", [(-1, False), (0, True), (1, True)])
def test_contact_boundary_has_no_added_margin(offset, desorbed) -> None:
    """Verify strictly the boundary using the computed q and identical neighboring float cell scales."""

    atoms = Atoms(
        "CuO", positions=[[0, 0, 0], [0, 0, 3]], cell=[15, 15, 20], tags=[1, 2]
    )
    boundary = 3.0 / (covalent_radii[29] + covalent_radii[8])
    # Avoid confusing arithmetic rounding of distance with comparison inequalities by adjusting
    # the scale by one ULP.
    multiplier = (
        boundary
        if offset == 0
        else np.nextafter(boundary, np.inf if offset < 0 else -np.inf)
    )
    cfg = replace(
        AdsorptionAnomalyConfig.from_yaml(), desorption_contact_multiplier=multiplier
    )
    result = assess_adsorption_anomaly(atoms, atoms.copy(), config=cfg)
    assert (AdsorptionAnomalyCode.DESORBED in result.detected_codes) == desorbed


def test_tag_zero_contact_and_minimum_ratio_not_minimum_distance() -> None:
    """Cs may come into contact with a tag 0 atom despite not being in close proximity to it, due to
    its large radius.
    """

    atoms = Atoms(
        "CsOH",
        positions=[[3, 0, 0], [0, 0, -1.8], [0, 0, 0]],
        cell=[20, 20, 25],
        tags=[0, 1, 2],
        pbc=True,
    )
    result = assess_adsorption_anomaly(atoms, atoms.copy())
    assert AdsorptionAnomalyCode.DESORBED not in result.detected_codes


@pytest.mark.parametrize("adsorbate", ["H", "O", "OH", "OOH"])
def test_all_adsorbate_species_and_partial_contact(adsorbate) -> None:
    """Determine whether a multialkali adsorption species is terminally adsorbed when it contacts only
    one H atom, independently of the Hali test.
    """

    ads = {
        "H": [[0, 0, 2]],
        "O": [[0, 0, 2]],
        "OH": [[0, 0, 3], [0, 0, 2]],
        "OOH": [[0, 0, 4], [0, 0, 3], [0, 0, 2]],
    }[adsorbate]
    atoms = Atoms(
        "Cu" + adsorbate,
        positions=[[0, 0, 0], *ads],
        cell=[15, 15, 25],
        tags=[1] + [2] * len(ads),
        pbc=True,
    )
    assert (
        AdsorptionAnomalyCode.DESORBED
        not in assess_adsorption_anomaly(atoms, atoms.copy()).detected_codes
    )
    detached = atoms.copy()
    detached.positions[1:, 2] += 5
    assert (
        AdsorptionAnomalyCode.DESORBED
        in assess_adsorption_anomaly(atoms, detached).detected_codes
    )


@pytest.mark.parametrize("translation", [(1, 0), (0, 1), (4, -3)])
def test_inplane_mic_in_skewed_tilted_cell_preserves_inputs(translation) -> None:
    """Modify the lattice a/b without changing code 2 or altering the input structure."""

    cell = np.array([[6, 0, 1], [5, 3, 0.5], [0, 0, 20.0]])
    atoms = Atoms(
        "CuO", positions=[[0, 0, 0], [0, 0, 1]], cell=cell, tags=[1, 2], pbc=True
    )
    final = atoms.copy()
    final.positions[1] += translation[0] * cell[0] + translation[1] * cell[1]
    before = final.copy()
    result = assess_adsorption_anomaly(atoms, final)
    assert AdsorptionAnomalyCode.DESORBED not in result.detected_codes
    assert np.array_equal(final.positions, before.positions)
    assert np.array_equal(final.cell, before.cell)
    assert np.array_equal(final.pbc, before.pbc)
    assert np.array_equal(final.get_tags(), before.get_tags())


def test_c_image_is_not_contact_even_for_ttt_input() -> None:
    atoms = Atoms(
        "CuO",
        positions=[[0, 0, 0], [0, 0, 1]],
        cell=[10, 10, 20],
        tags=[1, 2],
        pbc=True,
    )
    final = atoms.copy()
    final.positions[1, 2] = 19
    assert (
        assess_adsorption_anomaly(atoms, final).primary_code
        is AdsorptionAnomalyCode.DESORBED
    )


@pytest.mark.parametrize(
    "bad", ["positions", "cell_nan", "singular", "atomic_number", "initial_positions"]
)
def test_invalid_contact_geometry_is_rejected(bad) -> None:
    initial = _adslab("O")
    final = initial.copy()
    if bad == "positions":
        final.positions[-1, 2] = np.nan
    elif bad == "cell_nan":
        final.cell[0, 0] = np.inf
    elif bad == "singular":
        final.cell[1] = final.cell[0]
    elif bad == "initial_positions":
        initial.positions[-1, 2] = np.nan
    else:
        initial.numbers[-1] = final.numbers[-1] = 0
    with pytest.raises(ValueError):
        assess_adsorption_anomaly(initial, final)


def test_surface_skin_does_not_affect_desorption() -> None:
    initial = _adslab("O")
    final = initial.copy()
    final.positions[-1, 2] = 8
    for skin in (0.0, 0.3, 2.0):
        config = replace(AdsorptionAnomalyConfig.from_yaml(), neighborlist_skin_A=skin)
        assert (
            AdsorptionAnomalyCode.DESORBED
            in assess_adsorption_anomaly(initial, final, config=config).detected_codes
        )


def _reaction_fixture():
    from arcas.adsorption.adsorption_config import BondPolicy

    atoms = Atoms(
        "CuCuOOH",
        positions=[[0, 0, 5], [3, 0, 5], [0, 0, 6], [1.3, 0, 6], [1.3, 0, 6.97]],
        cell=[15, 15, 20],
        pbc=[True, True, False],
        tags=[1, 1, 2, 2, 2],
    )
    atoms.set_array("atom_uid", np.array(["Cu0", "Cu1", "Oa", "Ob", "H"]))
    final = atoms.copy()
    final.positions[3:, 0] += 1.7
    policy = BondPolicy.from_mapping(
        {
            "allowed_breaks": [["Oa", "Ob"]],
            "required_bonds": [["Ob", "H"]],
            "fragments": [["Oa"], ["Ob", "H"]],
        }
    )
    return atoms, final, policy


def test_reaction_allows_only_declared_cleavage_and_preserves_raw_code():
    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    is_check = check_reaction(initial, initial, policy=policy, state="is")
    result = check_reaction(initial, final, policy=policy, state="fs")
    assert is_check.valid
    assert result.valid, result.violations
    assert result.raw.primary_code is AdsorptionAnomalyCode.DISSOCIATED
    assert result.broken_bonds == (("Oa", "Ob"),)
    assert all(row["attached"] for row in result.fragment_contacts)
    assert result.to_dict()["raw"]["primary_code"] == 1
    assert not check_reaction(initial, final, policy=policy, state="is").valid
    assert not check_reaction(initial, initial, policy=policy, state="fs").valid


def test_reaction_rejects_oh_break_recombination_and_one_detached_fragment():
    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    oh_break = final.copy()
    oh_break.positions[-1, 2] += 2
    detached = final.copy()
    detached.positions[3:, 2] += 5
    assert not check_reaction(initial, oh_break, policy=policy, state="fs").valid
    assert not check_reaction(initial, initial, policy=policy, state="fs").valid
    result = check_reaction(initial, detached, policy=policy, state="fs")
    assert not result.valid and any(
        x.startswith("fragment_desorbed") for x in result.violations
    )
    # Legacy minimum contact can only be considered normal attachment for Oa, but fragment
    # inspection does not miss it.
    assert AdsorptionAnomalyCode.DESORBED not in result.raw.detected_codes


def test_ts_does_not_require_full_fs_cleavage():
    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    ts = initial.copy()
    ts.positions[3:, 0] += 0.3
    assert check_reaction(initial, ts, policy=policy, state="ts").valid
    assert not check_reaction(initial, ts, policy=policy, state="fs").valid


def test_reaction_policy_and_uid_contract_are_strict():
    from arcas.adsorption.adsorption_config import BondPolicy
    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    assert BondPolicy.from_mapping(policy.to_dict()) == policy
    with pytest.raises(TypeError):
        BondPolicy.from_mapping({"unknown": []})
    with pytest.raises(ValueError):
        BondPolicy(allowed_breaks=(("Oa", "Oa"),))
    final.arrays["atom_uid"][-1] = "Ob"
    with pytest.raises(ValueError, match="unique"):
        check_reaction(initial, final, policy=policy, state="fs")


def test_explicit_mobile_surface_keeps_raw_reconstruction_but_fixed_change_fails():
    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    # When a new bond is formed between two metal atoms, the adsorbate comes into contact with
    # its original position.
    initial.positions[1, 0] = 5
    final = initial.copy()
    final.positions[1, 0] = 2
    mask = np.array([False, True, True, True, True])
    strict = check_reaction(initial, final, policy=policy, state="is")
    mobile = check_reaction(
        initial,
        final,
        policy=policy,
        state="is",
        mobility_mask=mask,
        position_tolerance_A=1e-8,
    )
    assert not strict.valid
    assert mobile.valid, mobile.violations
    assert AdsorptionAnomalyCode.SURFACE_RECONSTRUCTED in mobile.raw.detected_codes
    final.positions[0, 0] += 0.1
    fixed = check_reaction(
        initial,
        final,
        policy=policy,
        state="is",
        mobility_mask=mask,
        position_tolerance_A=1e-8,
    )
    assert not fixed.valid and "fixed_coordinates_changed" in fixed.violations
    with pytest.raises(ValueError, match="position_tolerance"):
        check_reaction(initial, final, policy=policy, state="is", mobility_mask=mask)


def test_reaction_policy_rejects_contradictory_all_state_bonds():
    from arcas.adsorption.adsorption_config import BondPolicy

    with pytest.raises(ValueError, match="forbidden"):
        BondPolicy(allowed_breaks=(("Oa", "Ob"),), forbidden_bonds=(("Oa", "Ob"),))
    with pytest.raises(ValueError, match="all states"):
        BondPolicy(allowed_forms=(("Oa", "Ob"),), required_bonds=(("Oa", "Ob"),))


def test_reaction_check_dictionary_is_plain_yaml_without_erasing_raw_codes():
    import yaml

    from arcas.adsorption.anomalies import check_reaction

    initial, final, policy = _reaction_fixture()
    result = check_reaction(initial, final, policy=policy, state="fs")
    stored = yaml.safe_load(yaml.safe_dump(result.to_dict()))
    assert stored["raw"]["primary_code"] == 1
    assert stored["raw"]["detected_codes"] == [1]
    assert stored["valid"] is True
