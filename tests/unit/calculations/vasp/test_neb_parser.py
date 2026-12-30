"""CPU parser for checking the motive frame, SCF convergence criteria, and partial output."""

from dataclasses import replace
from pathlib import Path

import pytest

from arcas.calculations.vasp.neb_parser import read_band
from arcas.calculations.vasp.vasp_parser import read_endpoint, read_frames
from arcas.calculations.vasp.vasp_results import IonicFrame


def _step(index, energy, *, scf=True, complete=True):
    text = " direct lattice vectors reciprocal lattice vectors\n10 0 0 .1 0 0\n0 10 0 0 .1 0\n0 0 10 0 0 .1\n"
    text += f" Iteration {index}( 1)\n"
    text += (
        "aborting loop because EDIFF is reached\n"
        if scf
        else "aborting loop: EDIFF was not reached\n"
    )
    text += " POSITION TOTAL-FORCE (eV/Angst)\n -----\n0 0 0 0.01 0 0\n"
    if complete:
        text += f" free energy TOTEN = {energy} eV\n energy without entropy= {energy + 0.1} energy(sigma->0) = {energy + 0.02}\n"
        text += " FORCES: max atom, RMS     0.030000    0.020000\n"
    return text


def _band(tmp_path, *, partial=False):
    for index in [1, 2]:
        sub = tmp_path / f"{index:02d}"
        sub.mkdir()
        text = _step(1, index * 0.1) + _step(2, index * 0.2)
        if partial and index == 2:
            text += _step(3, 9, complete=False)
        else:
            text += (
                " reached required accuracy - stopping structural energy minimisation\n"
            )
        text += " General timing and accounting informations for this job:\n"
        (sub / "OUTCAR").write_text(text)
    endpoint = IonicFrame(
        8,
        0,
        0.01,
        ((0, 0, 0),),
        ((0.01, 0, 0),),
        True,
        "raw",
        "a" * 64,
        ((10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)),
    )
    return dict(
        n_images_total=4,
        expected_natoms=1,
        endpoint_frames=(endpoint, endpoint),
        endpoint_refs=("is-commit", "fs-commit"),
    )


def test_common_frames_and_separate_endpoint_provenance(tmp_path):
    args = _band(tmp_path)
    result = read_band(tmp_path, **args, max_steps=20)
    assert [frame.step for frame in result.frames] == [1, 2]
    assert result.frame.images[0].step == 8
    assert result.frame.endpoint_refs == ("is-commit", "fs-commit")
    assert result.numerical_converged and result.consumed_steps == 2
    assert result.climber_index is None and result.residual_eV_A == 0.03
    assert result.residual_history == ((1, 0.03), (2, 0.03))
    assert result.frame.images[1].force_source == "unknown"
    assert result.frame.images[1].positions == ((0.0, 0.0, 0.0),)
    assert result.frame.images[1].cell == (
        (10.0, 0.0, 0.0),
        (0.0, 10.0, 0.0),
        (0.0, 0.0, 10.0),
    )
    assert result.frame.images[1].e0_energy_eV == pytest.approx(0.22)


def test_au_outcar_final_step(tmp_path):
    """Read the final evaluation for the first moving image of an Au band.

    Inputs, behavior and results
    ----------------------------
    Extracted lines 313–322, 466421, 471303, 471348–351, 471421–480, 471488–492, 471571–589,
    471605–618 from user-provided OUTCAR and removed only trailing whitespaces. Original
    SHA-256: 631423fdd52bc593414c37ec6cac6e7a131ab7820d9577af3f3d6c897aa94378.
    Errors and notes
    ----------------
    Only one actual moving image is provided; the endpoint is intended for parser invocation.
    This does not verify the band convergence across all 8 images or the raw forces.
    """
    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "au_outcar_step86.txt"
    image = tmp_path / "01"
    image.mkdir()
    (image / "OUTCAR").write_bytes(fixture.read_bytes())
    (frame,) = read_frames(image, expected_natoms=57)
    result = read_band(
        tmp_path,
        n_images_total=3,
        expected_natoms=57,
        endpoint_frames=(frame, frame),
        endpoint_refs=("fixture-only-is", "fixture-only-fs"),
        stage="ordinary",
    )
    assert result.frame.step == result.consumed_steps == 86
    assert result.normal_termination and result.numerical_converged
    assert result.residual_eV_A == 0.054868
    assert result.residual_history == ((86, 0.054868),)
    assert result.climber_index is None
    moving = result.frame.images[1]
    assert moving.free_energy_eV == -314.32578773
    assert moving.e0_energy_eV == -314.28433715
    assert moving.electronic_converged and moving.cell is not None
    assert moving.force_source == "unknown"


def test_band_residual_is_max_atom_not_rms(tmp_path):
    args = _band(tmp_path)
    path = tmp_path / "02" / "OUTCAR"
    path.write_text(
        path.read_text().replace(
            "0.030000    0.020000",
            "0.010000    0.009000\n"
            " FORCES: max atom, RMS     9.3D-2    0.008851\n"
            " ML-PyAMFF: ML-Forces: max atom, RMS     9.9    8.8\n"
            " NEB: forces: par spring, perp REAL, dneb     8.8    7.7    0.0",
        )
    )
    result = read_band(tmp_path, **args)
    assert result.residual_eV_A == 0.093
    assert result.residual_history == ((1, 0.093), (2, 0.093))


@pytest.mark.parametrize("steps", [0, 1])
def test_missing_image_residual_cannot_be_filled_by_other_steps_or_stdout(
    tmp_path, steps
):
    args = _band(tmp_path)
    path = tmp_path / "02" / "OUTCAR"
    line = " FORCES: max atom, RMS     0.030000    0.020000\n"
    text = path.read_text()
    if steps:
        before, _, after = text.rpartition(line)
        text = before + after
    else:
        text = text.replace(line, "")
    path.write_text(text)
    (tmp_path / "vasp.stdout").write_text("Iteration 2( 1)\n" + line)
    result = read_band(tmp_path, **args)
    assert result.numerical_converged
    assert result.residual_eV_A is None
    assert result.residual_history == (((1, 0.03),) if steps else ())


@pytest.mark.parametrize("no_climber_step", [None, 1, 2])
def test_climber_inferred_from_common_moving_toten(tmp_path, no_climber_step):
    args = _band(tmp_path)
    # Do not include independent endpoints that are higher in the internal candidate inference
    # of VTST.
    first, last = args["endpoint_frames"]
    args["endpoint_frames"] = (replace(first, free_energy_eV=1.0), last)
    path = tmp_path / "01" / "OUTCAR"
    if no_climber_step is not None:
        iteration = f" Iteration {no_climber_step}( 1)\n"
        path.write_text(
            path.read_text().replace(
                iteration, iteration + " NEB: no climbing image found\n"
            )
        )
    result = read_band(tmp_path, **args, stage="climbing")
    if no_climber_step == 2:
        assert result.climber_index is None
        assert "no_climbing_image_found" in result.evidence
    else:
        assert result.climber_index == 2
        assert "inferred_energy_rule" in result.evidence


def test_climber_tie_uses_first_moving_image_in_common_frame(tmp_path):
    args = _band(tmp_path, partial=True)
    path = tmp_path / "01" / "OUTCAR"
    text = path.read_text().replace("TOTEN = 0.2 eV", "TOTEN = 0.4 eV")
    path.write_text(text)
    result = read_band(tmp_path, **args, stage="climbing")
    assert result.frame.step == 2 and result.consumed_steps == 3
    assert result.climber_index == 1


def test_partial_progress_charged_without_mixing_frame(tmp_path):
    args = _band(tmp_path, partial=True)
    result = read_band(tmp_path, **args, max_steps=3)
    assert result.frame.step == 2
    assert result.consumed_steps == 3
    assert not result.numerical_converged and result.step_limit_reached


def test_last_scf_failure_is_not_hidden(tmp_path):
    (tmp_path / "OUTCAR").write_text(_step(1, 0) + _step(2, 1, scf=False))
    result = read_frames(tmp_path, expected_natoms=1)
    assert result[0].electronic_converged and not result[1].electronic_converged


def test_endpoint_requires_final_ionic_convergence_and_mobile_force(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        _step(1, 0)
        + "reached required accuracy\n"
        + _step(2, 1)
        + "General timing and accounting informations for this job:\n"
    )
    with pytest.raises(ValueError, match="final frame"):
        read_endpoint(tmp_path, expected_natoms=1, mobile_indices=[0], fmax=0.03)
    path.write_text(
        _step(1, 0)
        + "reached required accuracy\nGeneral timing and accounting informations for this job:\n"
    )
    assert (
        read_endpoint(
            tmp_path, expected_natoms=1, mobile_indices=[0], fmax=0.03
        ).force_source
        == "raw"
    )
    with pytest.raises(ValueError, match="force"):
        read_endpoint(tmp_path, expected_natoms=1, mobile_indices=[0], fmax=0.005)


def test_duplicate_attempt_indices_are_rejected(tmp_path):
    (tmp_path / "OUTCAR").write_text(_step(1, 0) + _step(1, 1))
    with pytest.raises(ValueError, match="repeats"):
        read_frames(tmp_path, expected_natoms=1)


@pytest.mark.parametrize("require_ionic", [True, False])
def test_endpoint_does_not_promote_complete_frame_before_later_partial_iteration(
    tmp_path, require_ionic
):
    text = _step(1, 0) + "reached required accuracy\n" + _step(2, 1, complete=False)
    text += "General timing and accounting informations for this job:\n"
    (tmp_path / "OUTCAR").write_text(text)
    with pytest.raises(ValueError, match="final native iteration"):
        read_endpoint(
            tmp_path,
            expected_natoms=1,
            mobile_indices=[0],
            fmax=0.03,
            require_ionic_converged=require_ionic,
        )
