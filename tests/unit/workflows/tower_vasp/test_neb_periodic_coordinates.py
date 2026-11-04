"""Tower native 좌표 정규화가 물리 E/F와 주기 경로를 보존하는지 확인한다."""

from dataclasses import replace

import numpy as np
import pytest
from ase.io import read

import arcas.workflows.tower_vasp.neb as neb
from arcas.calculations.vasp.neb_results import BandFrame, StageResult
from arcas.calculations.vasp.vasp_results import IonicFrame
from tests.unit.workflows.tower_vasp.test_neb import _setup


def _native(tmp_path, monkeypatch, *, skew=False):
    root, config = _setup(tmp_path, monkeypatch)
    case = dict(neb._cases(root)[0])
    reference = read(root / case["initial"])
    if skew:
        reference.set_cell(
            [[8.0, 0.0, 0.0], [1.5, 8.0, 0.0], [0.0, 0.0, 12.0]], scale_atoms=False
        )
    reference.pbc = [True, True, False]
    case["cell"] = reference.cell.array.tolist()
    case["pbc"] = reference.pbc.tolist()
    forces = np.arange(len(reference) * 3, dtype=float).reshape((-1, 3))
    frame = IonicFrame(
        1,
        -10.0,
        -9.99,
        tuple(map(tuple, reference.positions)),
        tuple(map(tuple, forces)),
        True,
        "raw",
        "a" * 64,
        tuple(map(tuple, reference.cell.array)),
    )
    return case, reference, frame, config


@pytest.mark.parametrize("skew", [False, True])
def test_native_fixed_wrap_is_normalized_but_raw_mobile_and_ef_are_unchanged(
    tmp_path, monkeypatch, skew
):
    case, reference, frame, config = _native(tmp_path, monkeypatch, skew=skew)
    fixed = ~np.asarray(case["mobility_mask"], dtype=bool)
    raw = np.array(frame.positions)
    raw[fixed] += 2 * reference.cell[0] - reference.cell[1]
    raw[fixed, 0] += config.neb.band.native_output_position_tolerance_A / 5
    raw[~fixed, 0] += 0.012345
    source = replace(frame, positions=tuple(map(tuple, raw)))
    saved_reference = reference.positions.copy()
    restored = neb._native_frame(source, case, reference, config)
    assert np.array_equal(
        np.asarray(restored.positions)[fixed], reference.positions[fixed]
    )
    assert np.array_equal(np.asarray(restored.positions)[~fixed], raw[~fixed])
    assert np.array_equal(restored.native_positions, raw)
    assert source.native_positions is None
    assert np.array_equal(source.positions, raw)
    assert np.array_equal(reference.positions, saved_reference)
    assert restored.forces == frame.forces
    assert restored.free_energy_eV == frame.free_energy_eV
    assert restored.e0_energy_eV == frame.e0_energy_eV


@pytest.mark.parametrize("skew", [False, True])
def test_native_mobile_wrap_is_unwrapped_to_the_reference_branch(
    tmp_path, monkeypatch, skew
):
    """VASP가 wrap한 mobile 표면 원자는 기준 구조의 주기 표현으로 되돌리되 실제 변위는 남긴다."""
    case, reference, frame, config = _native(tmp_path, monkeypatch, skew=skew)
    mobile = np.flatnonzero(np.asarray(case["mobility_mask"], dtype=bool))
    raw = np.array(frame.positions)
    moved = raw.copy()
    moved[mobile[0]] += [0.3, -0.2, 0.1]
    raw[mobile[0]] = moved[mobile[0]] + reference.cell[0] - 2 * reference.cell[1]
    source = replace(frame, positions=tuple(map(tuple, raw)))
    restored = neb._native_frame(source, case, reference, config)
    assert np.allclose(np.asarray(restored.positions), moved, atol=1e-9)
    assert np.array_equal(restored.native_positions, raw)


def test_native_mobile_motion_beyond_unwrap_limit_is_rejected(tmp_path, monkeypatch):
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    mobile = np.flatnonzero(np.asarray(case["mobility_mask"], dtype=bool))
    raw = np.array(frame.positions)
    raw[mobile[0], 2] += config.neb.band.native_unwrap_maximum_displacement_A + 0.1
    with pytest.raises(ValueError, match="native_unwrap_maximum_displacement_A"):
        neb._native_frame(
            replace(frame, positions=tuple(map(tuple, raw))), case, reference, config
        )


def test_native_unwrap_limit_must_be_unambiguous_for_the_cell(tmp_path, monkeypatch):
    """허용 변위가 반셀 이상이면 최소 이미지가 모호하므로 좌표를 해석하지 않는다."""
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    small = 2 * config.neb.band.native_unwrap_maximum_displacement_A - 0.5
    reference.set_cell([[small, 0, 0], [0, small, 0], [0, 0, 12.0]], scale_atoms=False)
    case["cell"] = reference.cell.array.tolist()
    frame = replace(frame, cell=tuple(map(tuple, reference.cell.array)))
    with pytest.raises(ValueError, match="half the shortest"):
        neb._native_frame(frame, case, reference, config)


@pytest.mark.parametrize("kind", ["real_motion", "nonperiodic_shift"])
def test_native_fixed_alias_does_not_hide_invalid_motion(tmp_path, monkeypatch, kind):
    case, reference, frame, config = _native(tmp_path, monkeypatch, skew=True)
    fixed = np.flatnonzero(~np.asarray(case["mobility_mask"], dtype=bool))
    raw = np.array(frame.positions)
    raw[fixed] += reference.cell[0]
    raw[fixed[0]] += [0.1, 0.0, 0.0] if kind == "real_motion" else reference.cell[2]
    with pytest.raises(ValueError):
        neb._native_frame(
            replace(frame, positions=tuple(map(tuple, raw))), case, reference, config
        )


@pytest.mark.parametrize("kind", ["missing", "changed"])
def test_native_cell_evidence_is_checked_before_periodic_equivalence(
    tmp_path, monkeypatch, kind
):
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    raw = np.array(frame.positions)
    fixed = ~np.asarray(case["mobility_mask"], dtype=bool)
    raw[fixed] += reference.cell[0]
    cell = None
    if kind == "changed":
        cell = reference.cell.array.copy()
        cell[0, 0] += 1.0
        cell = tuple(map(tuple, cell))
    with pytest.raises(ValueError):
        neb._native_frame(
            replace(frame, positions=tuple(map(tuple, raw)), cell=cell),
            case,
            reference,
            config,
        )


def test_existing_native_positions_are_the_immutable_source_of_truth(
    tmp_path, monkeypatch
):
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    raw = np.array(frame.positions)
    fixed = ~np.asarray(case["mobility_mask"], dtype=bool)
    raw[fixed] -= reference.cell[1]
    source = replace(frame, native_positions=tuple(map(tuple, raw)))
    restored = neb._native_frame(source, case, reference, config)
    assert restored.native_positions == source.native_positions
    assert np.array_equal(
        np.asarray(restored.positions)[fixed], reference.positions[fixed]
    )
    order = list(reversed(range(len(reference))))
    roundtrip = neb._restore(neb._sorted(restored, order), order)
    assert roundtrip.positions == restored.positions
    assert roundtrip.native_positions == restored.native_positions
    assert roundtrip.forces == restored.forces


def test_native_case_pbc_mismatch_is_rejected_before_coordinate_equivalence(
    tmp_path, monkeypatch
):
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    case["pbc"] = [False, True, False]
    with pytest.raises(ValueError, match="PBC"):
        neb._native_frame(frame, case, reference, config)


def test_native_result_unwraps_each_image_from_its_input_and_previous_step(
    tmp_path, monkeypatch
):
    """경로를 따라 IS에서 한도 넘게 떨어진 이미지도, 자기 입력 구조와 직전 step 기준으로는 작은 변위다."""
    case, reference, frame, config = _native(tmp_path, monkeypatch)
    mobile = np.flatnonzero(np.asarray(case["mobility_mask"], dtype=bool))
    limit = config.neb.band.native_unwrap_maximum_displacement_A
    references = []
    for k in range(4):
        atoms = reference.copy()
        positions = atoms.positions.copy()
        positions[mobile[0], 0] += k * 0.6 * limit  # 마지막 이미지는 IS에서 1.8×한도
        atoms.set_positions(positions, apply_constraint=False)
        references.append(atoms)

    def band_frame(step):
        images = []
        for atoms in references:
            raw = atoms.positions.copy()
            raw[mobile[0], 1] += (
                step * 0.4 * limit
            )  # 입력 대비 누적 1.2×한도, step당 0.4×한도
            raw[mobile[1]] += reference.cell[0]  # VASP wrap
            images.append(replace(frame, step=step, positions=tuple(map(tuple, raw))))
        return BandFrame(step, tuple(images), ("a" * 64, "b" * 64))

    frames = tuple(band_frame(step) for step in (1, 2, 3))
    result = StageResult(frames[-1], True, True, False, 3, None, None, (), (), frames)
    value = neb._native_result(result, case, references, config)
    for step, out in zip((1, 2, 3), value.frames, strict=True):
        for atoms, image in zip(references, out.images, strict=True):
            expected = atoms.positions.copy()
            expected[mobile[0], 1] += step * 0.4 * limit
            assert np.allclose(np.asarray(image.positions), expected, atol=1e-9)
    assert value.frame == value.frames[-1]
    with pytest.raises(ValueError, match="reference count"):
        neb._native_result(result, case, references[:-1], config)
