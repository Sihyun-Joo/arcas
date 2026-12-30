"""Distinguishes between periodic representation differences of native results and actual
path/geometry differences.
"""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from arcas.calculations.vasp.neb_validation import check_band
from tests.unit.calculations.vasp.test_neb_validation import _data


def _fixed_band(*, skew=False):
    """Add Pt only to the existing convergence fixture without copying the force/convergence equation."""
    original_images, original, config, kwargs = _data()
    cell = (
        np.array([[10.0, 0.0, 0.0], [2.0, 9.0, 0.0], [0.0, 0.0, 12.0]])
        if skew
        else np.diag([10.0, 10.0, 12.0])
    )
    images = []
    frames = []
    for image, frame in zip(original_images, original.frame.images):
        value = image.copy()
        value.set_cell(cell, scale_atoms=False)
        value.pbc = [True, True, False]
        value += Atoms("Pt", positions=[[5.1234567, 5.0, 3.0]])
        value.set_constraint(FixAtoms(indices=[1]))
        images.append(value)
        frames.append(
            replace(
                frame,
                positions=tuple(map(tuple, value.positions)),
                forces=((0.01, 0.0, 0.0), (9.0, 0.0, 0.0)),
                cell=tuple(map(tuple, cell)),
            )
        )
    result = replace(original, frame=replace(original.frame, images=tuple(frames)))
    kwargs = dict(
        kwargs,
        mobile_indices=[0],
        covalent_radii={1: 0.31, 78: 1.36},
        poscar_to_arcas=[0, 1],
    )
    return images, result, config, kwargs


@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("shift", [(2, -1, 0), (-1, 2, 0)])
def test_wrapped_fixed_native_coordinates_pass_without_changing_raw_records(
    skew, shift
):
    images, result, config, kwargs = _fixed_band(skew=skew)
    frames = []
    for frame in result.frame.images:
        raw = np.array(frame.positions)
        raw[1] += np.asarray(shift) @ images[0].cell.array
        raw[1, 0] += config.native_output_position_tolerance_A / 5
        frames.append(replace(frame, positions=tuple(map(tuple, raw))))
    wrapped = replace(result, frame=replace(result.frame, images=tuple(frames)))
    before = tuple(frame.positions for frame in wrapped.frame.images)
    original_positions = tuple(image.positions.copy() for image in images)
    check = check_band(wrapped, images, config, "climbing", **kwargs)
    assert check.valid, check.reasons
    assert check.raw_peak_force_eV_A == 0.01
    assert tuple(frame.positions for frame in wrapped.frame.images) == before
    assert all(
        np.array_equal(image.positions, saved)
        for image, saved in zip(images, original_positions)
    )
    assert [frame.free_energy_eV for frame in wrapped.frame.images] == [
        frame.free_energy_eV for frame in result.frame.images
    ]
    assert all(frame.forces[1] == (9.0, 0.0, 0.0) for frame in wrapped.frame.images)


@pytest.mark.parametrize("kind", ["real_motion", "nonperiodic_shift"])
def test_periodic_alias_does_not_hide_actual_fixed_atom_motion(kind):
    images, result, config, kwargs = _fixed_band(skew=True)
    values = list(result.frame.images)
    raw = np.array(values[1].positions)
    raw[1] += images[0].cell[0]
    raw[1] += [0.1, 0.0, 0.0] if kind == "real_motion" else images[0].cell[2]
    values[1] = replace(values[1], positions=tuple(map(tuple, raw)))
    check = check_band(
        replace(result, frame=replace(result.frame, images=tuple(values))),
        images,
        config,
        "climbing",
        **kwargs,
    )
    assert not check.valid
    assert any("fixed" in reason for reason in check.reasons)


def test_changed_native_cell_cannot_make_wrapped_fixed_coordinates_valid():
    images, result, config, kwargs = _fixed_band()
    values = list(result.frame.images)
    raw = np.array(values[1].positions)
    raw[1] += images[0].cell[0]
    cell = images[0].cell.array.copy()
    cell[0, 0] += 1.0
    values[1] = replace(
        values[1], positions=tuple(map(tuple, raw)), cell=tuple(map(tuple, cell))
    )
    check = check_band(
        replace(result, frame=replace(result.frame, images=tuple(values))),
        images,
        config,
        "climbing",
        **kwargs,
    )
    assert not check.valid
    assert any("cell" in reason for reason in check.reasons)


def test_periodic_fixed_equivalence_is_applied_after_poscar_mapping():
    images, result, config, kwargs = _fixed_band(skew=True)
    order = [1, 0]
    frames = []
    for frame in result.frame.images:
        positions = np.array(frame.positions)[order]
        positions[0] += images[0].cell[1]
        forces = np.array(frame.forces)[order]
        frames.append(
            replace(
                frame,
                positions=tuple(map(tuple, positions)),
                forces=tuple(map(tuple, forces)),
            )
        )
    native = replace(result, frame=replace(result.frame, images=tuple(frames)))
    kwargs["poscar_to_arcas"] = order
    check = check_band(native, images, config, "climbing", **kwargs)
    assert check.valid, check.reasons
    assert check.raw_peak_force_eV_A == 0.01


@pytest.mark.parametrize("skew", [False, True])
def test_matched_static_may_use_equivalent_periodic_coordinates(skew):
    images, result, config, kwargs = _fixed_band(skew=skew)
    frames = list(result.frame.images)
    frames[1] = replace(frames[1], force_source="unknown")
    unknown = replace(result, frame=replace(result.frame, images=tuple(frames)))
    positions = np.array(result.frame.images[1].positions)
    positions += images[0].cell[0]
    positions[1] -= 2 * images[0].cell[1]
    proof = replace(
        result.frame.images[1],
        positions=tuple(map(tuple, positions)),
        force_source="raw",
    )
    before = proof.positions
    check = check_band(
        unknown, images, config, "climbing", matched_forces={1: proof}, **kwargs
    )
    assert check.valid, check.reasons
    assert not check.needs_force_validation
    assert proof.positions == before


@pytest.mark.parametrize(
    "kind", ["real_motion", "nonperiodic_shift", "cell", "scf", "energy"]
)
def test_periodic_matched_static_still_rejects_inconsistent_proof(kind):
    images, result, config, kwargs = _fixed_band(skew=True)
    frames = list(result.frame.images)
    frames[1] = replace(frames[1], force_source="unknown")
    unknown = replace(result, frame=replace(result.frame, images=tuple(frames)))
    positions = np.array(result.frame.images[1].positions)
    positions += images[0].cell[0]
    changes = {"positions": tuple(map(tuple, positions)), "force_source": "raw"}
    if kind == "real_motion":
        positions[0, 0] += 0.1
        changes["positions"] = tuple(map(tuple, positions))
    elif kind == "nonperiodic_shift":
        positions[0] += images[0].cell[2]
        changes["positions"] = tuple(map(tuple, positions))
    elif kind == "cell":
        cell = images[0].cell.array.copy()
        cell[0, 0] += 1.0
        changes["cell"] = tuple(map(tuple, cell))
    elif kind == "scf":
        changes["electronic_converged"] = False
    elif kind == "energy":
        changes["free_energy_eV"] = result.frame.images[1].free_energy_eV + 0.1
    proof = replace(result.frame.images[1], **changes)
    check = check_band(
        unknown, images, config, "climbing", matched_forces={1: proof}, **kwargs
    )
    assert not check.valid
    expected = (
        "matched_force_energy_mismatch"
        if kind == "energy"
        else "matched_force_geometry_or_scf_mismatch"
    )
    assert expected in check.reasons


def test_independently_wrapped_mobile_image_is_not_silently_unwrapped():
    images, result, config, kwargs = _fixed_band()
    frames = list(result.frame.images)
    positions = np.array(frames[1].positions)
    positions[0] += images[0].cell[0]
    frames[1] = replace(frames[1], positions=tuple(map(tuple, positions)))
    changed = replace(result, frame=replace(result.frame, images=tuple(frames)))
    check = check_band(changed, images, config, "climbing", **kwargs)
    assert not check.valid
    assert any("periodic tangent branch" in reason for reason in check.reasons)


@pytest.mark.parametrize("mapping", [[0, 0], [0]])
def test_periodic_equivalence_does_not_repair_invalid_atom_mapping(mapping):
    images, result, config, kwargs = _fixed_band()
    kwargs["poscar_to_arcas"] = mapping
    with pytest.raises(ValueError, match="POSCAR mapping"):
        check_band(result, images, config, "climbing", **kwargs)
