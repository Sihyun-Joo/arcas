"""Verifies the atomic/periodic/configuration agreement for the actual NEB input API on CPU."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLength

from arcas.calculations.neb.configuration import NEBConfig
from arcas.calculations.neb.validation import (
    physics_signature,
    prepare_neb_inputs,
    validate_band,
)


@pytest.fixture
def config():
    return replace(NEBConfig.from_yaml(), n_images_total=5, idpp_enabled=False)


@pytest.fixture
def endpoints():
    a = Atoms("HO", positions=[[0, 0, 0], [3, 2, 1]], cell=[10, 10, 10])
    b = a.copy()
    b.positions[0, 0] = 1
    return a, b


def prepare(a, b, config, **kwargs):
    return prepare_neb_inputs(
        a, b, config=config, mobility_mask=np.array([True, False]), **kwargs
    )


def test_mapping_preserves_uid_tags_constraints_and_inputs(config, endpoints):
    a, b = endpoints
    a.set_array("atom_uid", np.array([14, 8]))
    b.set_array("atom_uid", np.array([14, 8]))
    a.set_tags([2, 0])
    b.set_tags([2, 0])
    a.set_constraint(FixAtoms(indices=[1]))
    b.set_constraint(FixAtoms(indices=[1]))
    reordered = b[[1, 0]]
    images, metadata = prepare(a, reordered, config, atom_mapping=[1, 0])
    assert images[-1].get_chemical_symbols() == ["H", "O"]
    assert images[-1].arrays["atom_uid"].tolist() == [14, 8]
    assert metadata["atom_mapping"] == [1, 0]
    assert np.array_equal(a.positions, [[0, 0, 0], [3, 2, 1]])
    assert reordered.get_chemical_symbols() == ["O", "H"]
    assert len({id(i) for i in images}) == len(images)


@pytest.mark.parametrize("mapping", [[0, 0], [1, 2], [True, False], [0.0, 1.0]])
def test_bad_mapping_rejected(config, endpoints, mapping):
    with pytest.raises(ValueError, match="atom_mapping"):
        prepare(*endpoints, config, atom_mapping=mapping)


def test_mismatched_uid_rejected(config, endpoints):
    a, b = endpoints
    a.set_array("atom_uid", np.array([0, 1]))
    b.set_array("atom_uid", np.array([1, 0]))
    with pytest.raises(ValueError, match="atom_uid"):
        prepare(a, b, config)


@pytest.mark.parametrize(
    "change, message",
    [
        ("cell", "cells differ"),
        ("pbc", "PBC"),
        ("fixed", "fixed atoms"),
        ("rank", "rank-three"),
        ("constraint", "FixAtoms"),
        ("charge", "electronic"),
        ("magmom", "electronic"),
        ("potential", "electronic"),
        ("duplicate", "duplicate"),
    ],
)
def test_invalid_endpoint_contract(config, endpoints, change, message):
    a, b = endpoints
    if change == "cell":
        b.cell[0, 0] += 1
    elif change == "pbc":
        b.pbc[0] = True
    elif change == "fixed":
        b.positions[1, 0] += 1
    elif change == "rank":
        b.cell[2] = 0
    elif change == "constraint":
        b.set_constraint(FixBondLength(0, 1))
    elif change == "charge":
        b.set_initial_charges([1, 0])
    elif change == "magmom":
        b.set_initial_magnetic_moments([1, 0])
    elif change == "potential":
        b.info["electrode_potential_V"] = 1.23
    elif change == "duplicate":
        b.positions[1] = b.positions[0]
    with pytest.raises(ValueError, match=message):
        prepare(a, b, config)


def test_fixatoms_mask_conflict_and_no_mobile(config, endpoints):
    a, b = endpoints
    a.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="conflict"):
        prepare(a, b, config)
    with pytest.raises(ValueError, match="mobile"):
        prepare_neb_inputs(b, b, config=config, mobility_mask=np.array([False, False]))


def test_seed_not_overwritten_and_endpoint_mismatch_rejected(config, endpoints):
    images, _ = prepare(*endpoints, config)
    images[2].positions[0, 1] += 0.5
    prepared, _ = prepare(*endpoints, config, initial_images=images)
    assert prepared[2].positions[0, 1] == 0.5
    images[-1].positions[0, 0] += 0.5
    with pytest.raises(ValueError, match="seed endpoints"):
        prepare(*endpoints, config, initial_images=images)


def test_periodic_winding_and_optimizer_branch_guard():
    cfg = replace(NEBConfig.from_yaml(), n_images_total=10, idpp_enabled=False)
    a = Atoms("H", positions=[[0, 0, 0]], cell=[4, 8, 8], pbc=[True, False, False])
    b = a.copy()
    b.positions[0, 0] = 1
    images, meta = prepare_neb_inputs(
        a, b, config=cfg, mobility_mask=np.array([True]), final_image_shifts=[[2, 0, 0]]
    )
    assert images[-1].positions[0, 0] == 9
    assert meta["final_image_shifts"] == [[2, 0, 0]]
    images[2].positions[0, 0] += 3
    with pytest.raises(ValueError, match="periodic tangent"):
        validate_band(
            images,
            reference=images[0],
            final_reference=images[-1],
            mobility_mask=np.array([True]),
            config=cfg,
        )


def test_dense_seed_required_for_explicit_long_branch():
    cfg = replace(NEBConfig.from_yaml(), n_images_total=3)
    a = Atoms("H", positions=[[0, 0, 0]], cell=[4, 8, 8], pbc=[True, False, False])
    b = a.copy()
    b.positions[0, 0] = 1
    with pytest.raises(ValueError, match="periodic tangent"):
        prepare_neb_inputs(
            a,
            b,
            config=cfg,
            mobility_mask=np.array([True]),
            final_image_shifts=[[1, 0, 0]],
        )


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_invalid_history_interval_rejected(value):
    with pytest.raises(ValueError):
        replace(NEBConfig.from_yaml(), trajectory_interval_steps=value)


def test_default_every_step_and_source_hash_roundtrip():
    cfg = NEBConfig.from_yaml()
    assert cfg.trajectory_interval_steps == 1
    assert cfg.source_path and len(cfg.source_sha256) == 64
    assert NEBConfig.from_dict(cfg.to_dict()) == cfg
    data = cfg.to_dict()
    data["schema_version"] = True
    with pytest.raises(ValueError):
        NEBConfig.from_dict(data)


def test_physics_signature_excludes_runtime_and_cadence(config, endpoints):
    images, meta = prepare(*endpoints, config)

    def sig(c, p):
        return physics_signature(
            images,
            config=c,
            mobility_mask=[True, False],
            provenance=p,
            input_metadata=meta,
        )

    a = sig(config, {"physics": {"model": "x"}, "runtime": {"batch": 1}})
    b = sig(
        replace(config, trajectory_interval_steps=5),
        {"physics": {"model": "x"}, "runtime": {"batch": 9}},
    )
    assert a == b
    assert a != sig(config, {"physics": {"model": "y"}})
    assert a != sig(replace(config, spring_eV_A2=0.2), {"physics": {"model": "x"}})


def test_prepared_final_retains_its_per_atom_arrays(config, endpoints):
    a, b = endpoints
    b.set_array("source_marker", np.array([31, 47]))
    images, _ = prepare(a, b, config)
    assert images[-1].arrays["source_marker"].tolist() == [31, 47]
    assert "source_marker" not in a.arrays


def test_default_protocol_matches_approved_yaml():
    """Do not automatically update the regression benchmark when changing the execution setup against
    an independent YAML standard.
    """
    cfg = NEBConfig.from_yaml()
    expected = NEBConfig.from_yaml(
        Path(__file__).resolve().parents[2] / "fixtures/neb/default_v3.yaml"
    )
    actual_values, expected_values = cfg.to_dict(), expected.to_dict()
    for values in (actual_values, expected_values):
        values.pop("source_path")
        values.pop("source_sha256")
    assert actual_values == expected_values
    assert [stage.stage_type for stage in cfg.stages] == ["ordinary", "climbing"]


def test_explicit_historical_two_ci_protocol_remains_readable():
    """Read past original YAML to avoid manually mixing past values with current settings."""
    current = NEBConfig.from_yaml()
    historical = NEBConfig.from_yaml(
        Path(__file__).resolve().parents[2] / "fixtures/neb/historical_two_ci.yaml"
    )
    restored = NEBConfig.from_dict(historical.to_dict())
    assert [stage.stage_id for stage in restored.stages] == [
        "ordinary",
        "climbing_1",
        "climbing_2",
    ]
    assert restored == historical
    assert restored.protocol_id != current.protocol_id


def test_native_geometry_retains_electronic_metadata_without_sevennet_guard(
    config, endpoints
):
    from arcas.calculations.neb.configuration import BandConfig
    from arcas.calculations.neb.validation import prepare_band

    initial, final = endpoints
    initial.set_initial_magnetic_moments([1, 0])
    final.set_initial_magnetic_moments([1, 0])
    initial.set_initial_charges([1, 0])
    final.set_initial_charges([1, 0])
    images, metadata = prepare_band(
        initial,
        final,
        config=BandConfig.from_neb(config),
        mobility_mask=np.array([True, False]),
    )
    assert images[0].get_initial_magnetic_moments().tolist() == [1, 0]
    assert metadata["electronic_state_conditioning"] == "backend_owned"
    with pytest.raises(ValueError, match="SevenNet"):
        prepare(initial, final, config)


def test_neutral_configs_reject_bool_nan_and_bad_periodic_policy(config):
    from arcas.calculations.neb.configuration import BandConfig, IDPPConfig

    band = BandConfig.from_neb(config)
    idpp = IDPPConfig.from_neb(config)
    for field, value in [
        ("n_images_total", True),
        ("cell_tolerance_A", np.nan),
        ("periodic_policy", "automatic"),
    ]:
        with pytest.raises(ValueError):
            replace(band, **{field: value})
    with pytest.raises(ValueError):
        replace(idpp, max_steps=True)


def test_missing_tags_cannot_hide_changed_adsorbate_identity(config, endpoints):
    initial, final = endpoints
    initial.set_tags([2, 0])
    with pytest.raises(ValueError, match="tags"):
        prepare(initial, final, config)


def test_historical_default_v2_remains_readable():
    """Read past settings explicitly without modifying values to preserve the history."""
    current = NEBConfig.from_yaml()
    historical = NEBConfig.from_yaml(
        Path(__file__).resolve().parents[2] / "fixtures/neb/single_ci_default.yaml"
    )
    assert NEBConfig.from_dict(historical.to_dict()) == historical
    assert historical.protocol_id != current.protocol_id
