from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk as ase_bulk
from ase.db import connect

from arcas.storage import AseStructureRepository
from arcas.structures import Bulk, SlabPurpose, SlabUnit


def test_structure_repository_round_trip_and_parent_recovery(tmp_path) -> None:
    path = tmp_path / "structures.db"
    repository = AseStructureRepository(path, create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu",
        cell_type="conventional",
    )
    oriented = bulk.orient((1, 1, 1))
    slab_unit = oriented.build_terminations().slab_units[0]
    slab = slab_unit.build_slab(SlabPurpose.GAMMA, tag_surface=False)

    assert repository.add(bulk) == 1
    assert repository.add(oriented) == 2
    assert repository.add(slab_unit) == 3
    assert repository.add(slab) == 4

    restored = repository.get_slab(slab_unit.surface_id, SlabPurpose.GAMMA)
    assert restored.to_atoms(copy=False).cell.array == pytest.approx(
        slab.to_atoms(copy=False).cell.array
    )
    assert restored.to_atoms(copy=False).positions == pytest.approx(
        slab.to_atoms(copy=False).positions
    )
    assert (
        restored.to_atoms(copy=False).arrays.keys()
        == slab.to_atoms(copy=False).arrays.keys()
    )
    for name in restored.to_atoms(copy=False).arrays:
        assert np.array_equal(
            restored.to_atoms(copy=False).arrays[name],
            slab.to_atoms(copy=False).arrays[name],
        )
    assert restored.structure_config.to_dict() == slab.structure_config.to_dict()

    parent = repository.get_parent(restored)
    assert parent.surface_id == slab_unit.surface_id
    grandparent = repository.get_parent(parent)
    assert grandparent.oriented_bulk_id == oriented.oriented_bulk_id
    root = repository.get_root_bulk(restored)
    assert root.bulk_id == bulk.bulk_id
    assert root.to_atoms(copy=False).positions == pytest.approx(
        bulk.to_atoms(copy=False).positions
    )

    with pytest.raises(ValueError, match="already exists"):
        repository.add(slab)


def test_structure_repository_requires_parent_first(tmp_path) -> None:
    repository = AseStructureRepository(tmp_path / "structures.db", create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu",
        cell_type="conventional",
    )
    oriented = bulk.orient((1, 0, 0))

    with pytest.raises(ValueError, match="parent structure must be stored first"):
        repository.add(oriented)


def test_new_structure_records_use_canonical_versioned_contract(tmp_path) -> None:
    repository = AseStructureRepository(tmp_path / "canonical.db", create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True), bulk_id="cu", cell_type="conventional"
    )
    oriented = bulk.orient((1, 1, 1))
    slab_unit = oriented.build_terminations().slab_units[0]
    slab = slab_unit.build_slab("gamma", tag_surface=False)
    for structure in (bulk, oriented, slab_unit, slab):
        repository.add(structure)
    database = connect(repository.path)
    row = database.get(storage_id=f"slab_unit:{slab_unit.surface_id}")
    assert row.structure_type == "slab_unit"
    assert row.data["arcas"]["schema_version"] == 2
    assert (
        database.get(storage_id=f"slab:gamma:{slab_unit.surface_id}").parent_storage_id
        == row.storage_id
    )
    restored = repository.get_slab_unit(slab_unit.surface_id)
    assert isinstance(restored, SlabUnit)
    assert restored.surface_id == slab_unit.surface_id
    assert np.array_equal(restored.to_atoms().pbc, [True, True, False])
    assert restored.to_atoms().positions == pytest.approx(
        slab_unit.to_atoms().positions
    )


def test_legacy_serialized_names_read_without_rewriting_and_can_extend_lineage(
    tmp_path,
) -> None:
    import hashlib

    repository = AseStructureRepository(tmp_path / "legacy.db", create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True), bulk_id="cu", cell_type="conventional"
    )
    oriented = bulk.orient((1, 1, 1))
    slab_unit = oriented.build_terminations().slab_units[0]
    gamma = slab_unit.build_slab("gamma", tag_surface=False)
    for structure in (bulk, oriented, slab_unit, gamma):
        repository.add(structure)
    database = connect(repository.path)
    legacy_id = f"primitive_plane:{slab_unit.surface_id}"
    for row in list(database.select()):
        payload = dict(row.data["arcas"])
        payload.pop("schema_version")
        updates = {}
        if row.structure_type == "slab_unit":
            updates = {"storage_id": legacy_id, "structure_type": "primitive_plane"}
        elif row.structure_type == "slab":
            updates = {"parent_storage_id": legacy_id}
        database.update(row.id, data={"arcas": payload}, **updates)
    before = hashlib.sha256(repository.path.read_bytes()).hexdigest()

    restored_unit = repository.get_slab_unit(slab_unit.surface_id)
    assert isinstance(restored_unit, SlabUnit)
    assert restored_unit.structure_type == "slab_unit"
    assert repository.get(legacy_id).surface_id == slab_unit.surface_id
    restored_gamma = repository.get_slab(slab_unit.surface_id, "gamma")
    assert repository.get_parent(restored_gamma).surface_id == slab_unit.surface_id
    assert (
        repository.get_parent(restored_unit).oriented_bulk_id
        == oriented.oriented_bulk_id
    )
    assert repository.get_root_bulk(restored_gamma).bulk_id == "cu"
    assert restored_unit.to_atoms().positions == pytest.approx(
        slab_unit.to_atoms().positions
    )
    assert restored_unit.to_atoms().cell.array == pytest.approx(
        slab_unit.to_atoms().cell.array
    )
    assert hashlib.sha256(repository.path.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="already exists"):
        repository.add(restored_unit)

    adsorption = restored_unit.build_slab("adsorption", tag_surface=False)
    repository.add(adsorption)
    new_row = database.get(storage_id=f"slab:adsorption:{slab_unit.surface_id}")
    assert new_row.parent_storage_id == f"slab_unit:{slab_unit.surface_id}"
    assert new_row.data["arcas"]["schema_version"] == 2
    assert (
        repository.get_root_bulk(
            repository.get_slab(slab_unit.surface_id, "adsorption")
        ).bulk_id
        == "cu"
    )
    assert database.get(storage_id=legacy_id).structure_type == "primitive_plane"


def test_ambiguous_legacy_and_canonical_ids_are_rejected(tmp_path) -> None:
    repository = AseStructureRepository(tmp_path / "ambiguous.db", create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True), bulk_id="cu", cell_type="conventional"
    )
    oriented = bulk.orient((1, 1, 1))
    slab_unit = oriented.build_terminations().slab_units[0]
    for structure in (bulk, oriented, slab_unit):
        repository.add(structure)
    database = connect(repository.path)
    row = database.get(storage_id=f"slab_unit:{slab_unit.surface_id}")
    database.write(
        row.toatoms(),
        data=dict(row.data),
        storage_id=f"primitive_plane:{slab_unit.surface_id}",
        structure_type="primitive_plane",
        parent_storage_id=row.parent_storage_id,
    )
    with pytest.raises(ValueError, match="ambiguous"):
        repository.get_slab_unit(slab_unit.surface_id)
    before = database.count()
    with pytest.raises(ValueError, match="ambiguous"):
        repository.add(slab_unit.build_slab("gamma", tag_surface=False))
    assert database.count() == before
