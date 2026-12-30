"""Regression test that restores only the fixed-layer periodic representation while preserving the
selected mobile path.
"""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from arcas.calculations.neb.configuration import BandConfig, NEBConfig
from arcas.calculations.neb.validation import (
    _mic_displacement,
    _validate_retry_candidate,
    prepare_band,
    validate_band,
)


def _inputs(cell):
    first = Atoms(
        "PtPtH",
        positions=[[0.2, 0.4, 0.8], [2.0, 3.0, 1.0], [1.0, 1.0, 2.0]],
        cell=cell,
        pbc=[True, True, False],
    )
    first.set_constraint(FixAtoms(indices=[0, 1]))
    first.set_array("atom_uid", np.array(["slab-a", "slab-b", "transfer-H"]))
    final = first.copy()
    final.positions[2, 0] += 0.5
    config = replace(BandConfig.from_neb(NEBConfig.from_yaml()), n_images_total=5)
    return first, final, config, np.array([False, False, True])


@pytest.mark.parametrize(
    "cell",
    [
        np.diag([4.0, 5.0, 7.0]),
        np.array([[4.0, 0.0, 0.0], [1.3, 5.0, 0.0], [0.2, 0.4, 7.0]]),
    ],
)
def test_partial_fixed_wrap_is_normalized_and_original_inputs_are_preserved(cell):
    first, final, config, mask = _inputs(cell)
    final.positions[0] += np.array([1, -2, 0]) @ cell
    original_i, original_f = first.positions.copy(), final.positions.copy()
    images, metadata = prepare_band(first, final, config=config, mobility_mask=mask)
    np.testing.assert_array_equal(first.positions, original_i)
    np.testing.assert_array_equal(final.positions, original_f)
    np.testing.assert_array_equal(images[-1].positions[~mask], first.positions[~mask])
    np.testing.assert_array_equal(images[-1].positions[mask], final.positions[mask])
    normalization = metadata["fixed_coordinate_normalization"]
    assert normalization["atom_indices"] == [0, 1]
    assert normalization["lattice_corrections"] == [[-1, 2, 0], [0, 0, 0]]
    np.testing.assert_allclose(
        normalization["mic_displacements_A"],
        np.zeros((2, 3)),
        rtol=0,
        atol=config.position_tolerance_A,
    )
    assert normalization["normalized"] is True
    assert metadata["fixed_coordinates_normalized"] is True
    assert images[-1].arrays["atom_uid"].tolist() == first.arrays["atom_uid"].tolist()
    assert images[-1].constraints[0].get_indices().tolist() == [0, 1]


def test_per_atom_mic_retains_original_fixed_wrap_evidence():
    first, final, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    final.positions[1] -= first.cell.array[1]
    config = replace(config, periodic_policy="per_atom_mic")
    _, metadata = prepare_band(first, final, config=config, mobility_mask=mask)
    assert metadata["fixed_coordinate_normalization"]["lattice_corrections"] == [
        [0, 0, 0],
        [0, 1, 0],
    ]


@pytest.mark.parametrize("kind", ["actual", "nonperiodic"])
def test_fixed_true_displacement_and_nonperiodic_wrap_still_fail(kind):
    first, final, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    if kind == "actual":
        final.positions[0, 0] += 10 * config.position_tolerance_A
    else:
        final.positions[0] += first.cell.array[2]
    with pytest.raises(ValueError, match="fixed atoms"):
        prepare_band(first, final, config=config, mobility_mask=mask)


def test_runtime_fixed_wrap_is_not_silently_normalized():
    first, final, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    images, _ = prepare_band(first, final, config=config, mobility_mask=mask)
    images[2].positions[0] += first.cell.array[0]
    with pytest.raises(ValueError, match="fixed coordinates changed"):
        validate_band(
            images,
            reference=images[0],
            final_reference=images[-1],
            mobility_mask=mask,
            config=config,
        )


def test_explicit_mobile_winding_is_preserved_and_branch_guard_remains():
    config = replace(BandConfig.from_neb(NEBConfig.from_yaml()), n_images_total=10)
    first = Atoms(
        "H", positions=[[0.0, 0.0, 0.0]], cell=[4, 8, 8], pbc=[True, False, False]
    )
    final = first.copy()
    final.positions[0, 0] = 1.0
    images, metadata = prepare_band(
        first,
        final,
        config=config,
        mobility_mask=np.array([True]),
        final_image_shifts=[[2, 0, 0]],
    )
    assert images[-1].positions[0, 0] == 9.0
    assert metadata["final_image_shifts"] == [[2, 0, 0]]
    images[2].positions[0, 0] += 3.0
    with pytest.raises(ValueError, match="periodic tangent"):
        validate_band(
            images,
            reference=images[0],
            final_reference=images[-1],
            mobility_mask=np.array([True]),
            config=config,
        )


def test_supplied_seed_fixed_wrap_is_not_automatically_rewritten():
    first, final, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    images, _ = prepare_band(first, final, config=config, mobility_mask=mask)
    images[-1].positions[0] += first.cell.array[0]
    with pytest.raises(ValueError, match="seed endpoints"):
        prepare_band(
            first, final, config=config, mobility_mask=mask, initial_images=images
        )


def test_retry_candidate_uses_same_fixed_rule_without_changing_mobile_coordinates():
    first, candidate, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    candidate.positions[0] -= first.cell.array[0]
    mobile = candidate.positions[mask].copy()
    normalization = _validate_retry_candidate(
        candidate, first, mobility_mask=mask, config=config
    )
    np.testing.assert_array_equal(candidate.positions[~mask], first.positions[~mask])
    np.testing.assert_array_equal(candidate.positions[mask], mobile)
    assert normalization["lattice_corrections"][0] == [1, 0, 0]
    candidate.positions[0, 0] += 10 * config.position_tolerance_A
    with pytest.raises(ValueError, match="moved fixed atoms"):
        _validate_retry_candidate(candidate, first, mobility_mask=mask, config=config)


@pytest.mark.parametrize(
    "change, message",
    [
        ("cell", "cell changed"),
        ("pbc", "PBC changed"),
        ("uid", "atom_uid"),
    ],
)
def test_retry_real_identity_cell_and_pbc_changes_remain_rejected(change, message):
    first, candidate, config, mask = _inputs(np.diag([4.0, 5.0, 7.0]))
    if change == "cell":
        candidate.cell[0, 0] += 0.5
    elif change == "pbc":
        candidate.pbc[2] = True
    else:
        candidate.arrays["atom_uid"][[0, 1]] = candidate.arrays["atom_uid"][[1, 0]]
    with pytest.raises(ValueError, match=message):
        _validate_retry_candidate(candidate, first, mobility_mask=mask, config=config)


def test_mic_helper_handles_triclinic_mixed_pbc_and_does_not_mutate_inputs():
    cell = np.array([[4.0, 0.0, 0.0], [1.3, 5.0, 0.0], [0.2, 0.4, 7.0]])
    reference = np.array([[0.1, 0.3, 0.5], [1.0, 2.0, 3.0]])
    residual = np.array([[0.02, -0.03, 0.04], [0.0, 0.0, 0.0]])
    actual = reference + np.array([[2, -3, 0], [-1, 1, 0]]) @ cell + residual
    original = actual.copy()
    displacement = _mic_displacement(
        actual, reference, cell=cell, pbc=[True, True, False]
    )
    np.testing.assert_allclose(
        displacement, residual, rtol=0, atol=NEBConfig.from_yaml().position_tolerance_A
    )
    np.testing.assert_array_equal(actual, original)
    assert _mic_displacement(
        np.empty((0, 3)), np.empty((0, 3)), cell=cell, pbc=[True, True, False]
    ).shape == (0, 3)


@pytest.mark.parametrize(
    "change", ["shape", "nan", "cell_shape", "singular", "pbc_shape", "pbc_type"]
)
def test_mic_helper_rejects_invalid_coordinate_contract(change):
    positions = np.zeros((1, 3))
    reference = positions.copy()
    cell = np.eye(3)
    pbc = np.array([True, True, False])
    if change == "shape":
        reference = np.zeros((2, 3))
    elif change == "nan":
        positions[0, 0] = np.nan
    elif change == "cell_shape":
        cell = np.ones((2, 3))
    elif change == "singular":
        cell[2] = 0
    elif change == "pbc_shape":
        pbc = np.array([True, False])
    else:
        pbc = np.array([1, 1, 0])
    with pytest.raises(ValueError, match="MIC"):
        _mic_displacement(positions, reference, cell=cell, pbc=pbc)
