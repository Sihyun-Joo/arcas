"""Native determination distinguishes between convergence and raw forces but does not compute
barriers.
"""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from arcas.calculations.neb.configuration import BandConfig as GeometryConfig
from arcas.calculations.vasp.neb_config import BandConfig, StageConfig
from arcas.calculations.vasp.neb_results import BandFrame, StageResult
from arcas.calculations.vasp.neb_validation import check_band
from arcas.calculations.vasp.vasp_results import IonicFrame


def _data():
    images = [
        Atoms("H", positions=[[x, 1, 1]], cell=[10, 10, 10], pbc=True)
        for x in [1.0, 1.5, 2.0]
    ]
    frames = tuple(
        IonicFrame(
            5,
            energy,
            energy + 0.01,
            tuple(map(tuple, image.positions)),
            ((0.01, 0, 0),),
            True,
            "raw",
            "a" * 64,
            tuple(map(tuple, image.cell.array)),
        )
        for image, energy in zip(images, [0.0, 1.0, 0.2])
    )
    result = StageResult(
        BandFrame(5, frames, ("is", "fs")),
        True,
        True,
        False,
        5,
        0.03,
        1,
        ("inferred_energy_rule",),
        (),
    )
    stage = StageConfig(True, 0.05, 20, "quick_min", 0.1, 0.2)
    config = BandConfig(
        3,
        5,
        stage,
        stage,
        0.03,
        30,
        0.5,
        1e-8,
        1e-8,
        0.5,
        2.0,
        1e-5,
        "raw_or_matched_static",
        1e-4,
        1e-5,
        3.0,
        2.5,
    )
    geometry = GeometryConfig(3, 1e-8, 1e-8, 1e-8, 1e-8, "explicit")
    kwargs = dict(
        mobile_indices=[0],
        geometry=geometry,
        covalent_radii={1: 0.31},
        poscar_to_arcas=[0],
    )
    return images, result, config, kwargs


def test_true_ci_with_raw_force_passes():
    images, result, config, kwargs = _data()
    check = check_band(result, images, config, "climbing", **kwargs)
    assert check.valid and not check.needs_force_validation
    assert check.raw_peak_force_eV_A == 0.01


def test_projected_force_is_never_assumed_raw():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], force_source="unknown")
    unknown = replace(result, frame=replace(result.frame, images=tuple(values)))
    check = check_band(unknown, images, config, "climbing", **kwargs)
    assert not check.valid and check.needs_force_validation
    check = check_band(
        unknown,
        images,
        config,
        "climbing",
        matched_forces={1: result.frame.images[1]},
        **kwargs,
    )
    assert check.valid
    wrong = replace(result.frame.images[1], positions=((8, 1, 1),))
    check = check_band(
        unknown, images, config, "climbing", matched_forces={1: wrong}, **kwargs
    )
    assert "matched_force_geometry_or_scf_mismatch" in check.reasons


def test_ordinary_does_not_require_ci_peak_or_raw_ts():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], force_source="unknown")
    result = replace(
        result, climber_index=None, frame=replace(result.frame, images=tuple(values))
    )
    check = check_band(result, images, config, "ordinary", **kwargs)
    assert check.valid and check.raw_peak_force_eV_A is None


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"climber_index": None}, "native_climber"),
        ({"numerical_converged": False}, "not_converged"),
        ({"residual_eV_A": 0.2}, "residual"),
        ({"residual_eV_A": None}, "neb_residual_not_converged"),
    ],
)
def test_ci_numerical_or_climber_failure_is_rejected(changes, reason):
    images, result, config, kwargs = _data()
    check = check_band(replace(result, **changes), images, config, "climbing", **kwargs)
    assert not check.valid and any(reason in value for value in check.reasons)


@pytest.mark.parametrize("endpoint_index", [0, -1])
def test_climber_rejected_when_endpoint_is_highest(endpoint_index):
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[endpoint_index] = replace(values[endpoint_index], free_energy_eV=2.0)
    result = replace(result, frame=replace(result.frame, images=tuple(values)))
    check = check_band(result, images, config, "climbing", **kwargs)
    assert not check.valid
    assert check.reasons == ("internal_maximum_is_not_native_climber",)


def test_raw_ts_force_threshold_is_a_separate_gate():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], forces=((0.2, 0, 0),))
    result = replace(result, frame=replace(result.frame, images=tuple(values)))
    check = check_band(result, images, config, "climbing", **kwargs)
    assert "ts_raw_force_exceeds_fmax" in check.reasons


def test_surface_mobile_atoms_count_toward_physical_ts_force():
    from ase.constraints import FixAtoms

    images = []
    for x in [0.0, 0.5, 1.0]:
        atoms = Atoms(
            "HPtPt",
            positions=[[1 + x, 1, 3], [1 + 0.1 * x, 1, 1], [5, 5, 1]],
            cell=[10, 10, 10],
            pbc=True,
        )
        atoms.set_constraint(FixAtoms(indices=[2]))
        images.append(atoms)
    frames = tuple(
        IonicFrame(
            5,
            energy,
            energy,
            tuple(map(tuple, image.positions)),
            ((0.01, 0, 0), (0.2 if i == 1 else 0.01, 0, 0), (5.0, 0, 0)),
            True,
            "raw",
            "b" * 64,
            tuple(map(tuple, image.cell.array)),
        )
        for i, (image, energy) in enumerate(zip(images, [0.0, 1.0, 0.2]))
    )
    result = StageResult(
        BandFrame(5, frames, ("is", "fs")), True, True, False, 5, 0.03, 1, (), ()
    )
    _, _, config, _ = _data()
    kwargs = dict(
        mobile_indices=[0, 1],
        geometry=GeometryConfig(3, 1e-8, 1e-8, 1e-8, 1e-8, "explicit"),
        covalent_radii={1: 0.31, 78: 1.36},
        poscar_to_arcas=[0, 1, 2],
    )
    check = check_band(result, images, config, "climbing", **kwargs)
    assert check.raw_peak_force_eV_A == 0.2
    assert "ts_raw_force_exceeds_fmax" in check.reasons
    relaxed = list(frames)
    relaxed[1] = replace(relaxed[1], forces=((0.01, 0, 0), (0.02, 0, 0), (5.0, 0, 0)))
    passed = check_band(
        replace(result, frame=replace(result.frame, images=tuple(relaxed))),
        images,
        config,
        "climbing",
        **kwargs,
    )
    assert (
        passed.valid
    )  # Excludes fixed bottom layer and includes forces on mobile surface.


def test_native_cell_change_and_missing_evidence_are_rejected():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], cell=((11.0, 0, 0), (0, 10.0, 0), (0, 0, 10.0)))
    check = check_band(
        replace(result, frame=replace(result.frame, images=tuple(values))),
        images,
        config,
        "climbing",
        **kwargs,
    )
    assert not check.valid and any("cell changed" in reason for reason in check.reasons)
    values[1] = replace(values[1], cell=None)
    check = check_band(
        replace(result, frame=replace(result.frame, images=tuple(values))),
        images,
        config,
        "climbing",
        **kwargs,
    )
    assert "native_cell_evidence_missing" in check.reasons


def test_matched_static_requires_same_native_cell():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], force_source="unknown")
    result = replace(result, frame=replace(result.frame, images=tuple(values)))
    proof = replace(values[1], force_source="raw", cell=None)
    check = check_band(
        result, images, config, "climbing", matched_forces={1: proof}, **kwargs
    )
    assert not check.valid and "matched_force_geometry_or_scf_mismatch" in check.reasons


def test_fixed_lower_layer_displacement_is_rejected():
    from ase.constraints import FixAtoms

    images = []
    for x in [0.0, 0.5, 1.0]:
        atoms = Atoms(
            "HPtPt",
            positions=[[1 + x, 1, 3], [1 + 0.1 * x, 1, 1], [5, 5, 1]],
            cell=[10, 10, 10],
            pbc=True,
        )
        atoms.set_constraint(FixAtoms(indices=[2]))
        images.append(atoms)
    frames = tuple(
        IonicFrame(
            5,
            energy,
            energy,
            tuple(map(tuple, image.positions)),
            ((0.01, 0, 0), (0.01, 0, 0), (5.0, 0, 0)),
            True,
            "raw",
            "b" * 64,
            tuple(map(tuple, image.cell.array)),
        )
        for image, energy in zip(images, [0.0, 1.0, 0.2])
    )
    moved = list(frames)
    positions = np.asarray(moved[1].positions).copy()
    positions[2, 0] += 0.1
    moved[1] = replace(moved[1], positions=tuple(map(tuple, positions)))
    result = StageResult(
        BandFrame(5, tuple(moved), ("is", "fs")), True, True, False, 5, 0.03, 1, (), ()
    )
    _, _, config, _ = _data()
    check = check_band(
        result,
        images,
        config,
        "climbing",
        mobile_indices=[0, 1],
        geometry=GeometryConfig(3, 1e-8, 1e-8, 1e-8, 1e-8, "explicit"),
        covalent_radii={1: 0.31, 78: 1.36},
        poscar_to_arcas=[0, 1, 2],
    )
    assert not check.valid and any(
        "fixed coordinates" in reason for reason in check.reasons
    )


@pytest.mark.parametrize("energy_field", ["free_energy_eV", "e0_energy_eV"])
def test_matched_static_rejects_different_electronic_energy(energy_field):
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], force_source="unknown")
    result = replace(result, frame=replace(result.frame, images=tuple(values)))
    proof = replace(values[1], force_source="raw", **{energy_field: -99.0})
    check = check_band(
        result, images, config, "climbing", matched_forces={1: proof}, **kwargs
    )
    assert not check.valid and "matched_force_energy_mismatch" in check.reasons


def test_matched_static_energy_tolerance_is_explicit_and_applies_to_both_conventions():
    images, result, config, kwargs = _data()
    values = list(result.frame.images)
    values[1] = replace(values[1], force_source="unknown")
    result = replace(result, frame=replace(result.frame, images=tuple(values)))
    proof = replace(
        values[1],
        force_source="raw",
        free_energy_eV=values[1].free_energy_eV + 5e-5,
        e0_energy_eV=values[1].e0_energy_eV + 5e-5,
    )
    assert check_band(
        result, images, config, "climbing", matched_forces={1: proof}, **kwargs
    ).valid
    strict = replace(config, matched_energy_tolerance_eV=1e-5)
    assert (
        "matched_force_energy_mismatch"
        in check_band(
            result, images, strict, "climbing", matched_forces={1: proof}, **kwargs
        ).reasons
    )


@pytest.mark.parametrize(
    "printed_fixed_delta,expected_valid", [(2e-6, True), (2e-5, False)]
)
def test_native_print_precision_is_separate_from_actual_fixed_atom_motion(
    printed_fixed_delta, expected_valid
):
    from ase.constraints import FixAtoms

    images = []
    for x in [0.0, 0.5, 1.0]:
        atoms = Atoms(
            "HPt",
            positions=[[1 + x, 1, 3], [5.1234567, 5, 1]],
            cell=[10, 10, 10],
            pbc=True,
        )
        atoms.set_constraint(FixAtoms(indices=[1]))
        images.append(atoms)
    frames = []
    for image, energy in zip(images, [0.0, 1.0, 0.2]):
        positions = image.positions.copy()
        positions[1, 0] += printed_fixed_delta
        frames.append(
            IonicFrame(
                5,
                energy,
                energy,
                tuple(map(tuple, positions)),
                ((0.01, 0, 0), (9.0, 0, 0)),
                True,
                "raw",
                "b" * 64,
                tuple(map(tuple, image.cell.array)),
            )
        )
    result = StageResult(
        BandFrame(5, tuple(frames), ("is", "fs")), True, True, False, 5, 0.03, 1, (), ()
    )
    _, _, config, _ = _data()
    check = check_band(
        result,
        images,
        config,
        "climbing",
        mobile_indices=[0],
        geometry=GeometryConfig(3, 1e-8, 1e-8, 1e-8, 1e-8, "explicit"),
        covalent_radii={1: 0.31, 78: 1.36},
        poscar_to_arcas=[0, 1],
    )
    assert check.valid is expected_valid
    assert frames[1].positions[1][0] == pytest.approx(5.1234567 + printed_fixed_delta)
    if not expected_valid:
        assert "fixed_native_coordinates_changed" in check.reasons
