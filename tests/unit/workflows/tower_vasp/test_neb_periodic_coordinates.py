"""Tower native 좌표 정규화가 물리 E/F와 주기 경로를 보존하는지 확인한다."""

from dataclasses import replace

import numpy as np
import pytest
from ase.io import read

import arcas.workflows.tower_vasp.neb as neb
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
