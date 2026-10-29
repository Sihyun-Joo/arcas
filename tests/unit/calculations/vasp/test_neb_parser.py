"""동기 frame, SCF·수렴 근거 및 부분 출력에 대한 CPU parser 검사."""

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
        text += "NEB: forces: max, RMS 0.03 0.02\n"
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
    (tmp_path / "vasp.stdout").write_text("Iteration 2( 1)\nNEB: climbing image = 2\n")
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
    assert result.climber_index == 2 and result.residual_eV_A == 0.03
    assert result.frame.images[1].force_source == "unknown"
    assert result.frame.images[1].positions == ((0.0, 0.0, 0.0),)
    assert result.frame.images[1].cell == (
        (10.0, 0.0, 0.0),
        (0.0, 10.0, 0.0),
        (0.0, 0.0, 10.0),
    )
    assert result.frame.images[1].e0_energy_eV == pytest.approx(0.22)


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
