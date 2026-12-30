from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk as ase_bulk

from arcas.structures import Bulk, CellType


def test_bulk_preserves_input_and_assigns_stable_atom_uids() -> None:
    atoms = ase_bulk("Cu", "fcc", a=3.6, cubic=True)
    original_positions = atoms.positions.copy()
    structure = Bulk(atoms, bulk_id="cu", cell_type=CellType.CONVENTIONAL)

    assert np.array_equal(atoms.positions, original_positions)
    assert "atom_uid" not in atoms.arrays
    assert len(set(structure.to_atoms(copy=False).arrays["atom_uid"])) == len(atoms)
    assert structure.metadata["symprec_A"] == 0.1
    assert structure.metadata["angle_tolerance_deg"] == 0.1


def test_bulk_id_can_be_missing_in_memory_but_is_required_for_persistence() -> None:
    structure = Bulk(ase_bulk("Cu", "fcc", a=3.6), cell_type="primitive")
    with pytest.raises(ValueError, match="bulk_id is required"):
        structure.require_persistent_identity()

    identified = structure.with_bulk_id("cu")
    identified.require_persistent_identity()
    assert identified.bulk_id == "cu"


def test_invalid_bulk_pbc_and_periodic_duplicates_raise() -> None:
    not_periodic = ase_bulk("Cu", "fcc", a=3.6)
    not_periodic.set_pbc([True, True, False])
    with pytest.raises(ValueError, match="PBC"):
        Bulk(not_periodic)

    duplicate = Atoms(
        "Cu2",
        scaled_positions=[[0, 0, 0], [1, 0, 0]],
        cell=np.eye(3) * 3.6,
        pbc=True,
    )
    with pytest.raises(ValueError, match="duplicate atoms"):
        Bulk(duplicate)


def test_explicit_standardization_returns_new_bulk() -> None:
    primitive = Bulk(
        ase_bulk("Cu", "fcc", a=3.6),
        bulk_id="cu",
        cell_type="primitive",
    )
    conventional = primitive.to_conventional()

    assert len(primitive) == 1
    assert len(conventional) == 4
    assert conventional.cell_type is CellType.CONVENTIONAL
    assert conventional.standardization.value == "spglib_conventional"
