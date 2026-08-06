from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk as ase_bulk

from arcas.storage import AseStructureRepository
from arcas.structures import Bulk, SlabPurpose


def test_structure_repository_round_trip_and_parent_recovery(tmp_path) -> None:
    path = tmp_path / "structures.db"
    repository = AseStructureRepository(path, create=True)
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu",
        cell_type="conventional",
    )
    oriented = bulk.orient((1, 1, 1))
    primitive = oriented.build_terminations().primitive_planes[0]
    slab = primitive.build_slab(SlabPurpose.GAMMA, tag_surface=False)

    assert repository.add(bulk) == 1
    assert repository.add(oriented) == 2
    assert repository.add(primitive) == 3
    assert repository.add(slab) == 4

    restored = repository.get_slab(primitive.surface_id, SlabPurpose.GAMMA)
    assert restored.to_atoms(copy=False).cell.array == pytest.approx(
        slab.to_atoms(copy=False).cell.array
    )
    assert restored.to_atoms(copy=False).positions == pytest.approx(
        slab.to_atoms(copy=False).positions
    )
    assert restored.to_atoms(copy=False).arrays.keys() == slab.to_atoms(
        copy=False
    ).arrays.keys()
    for name in restored.to_atoms(copy=False).arrays:
        assert np.array_equal(
            restored.to_atoms(copy=False).arrays[name],
            slab.to_atoms(copy=False).arrays[name],
        )
    assert restored.structure_config.to_dict() == slab.structure_config.to_dict()

    parent = repository.get_parent(restored)
    assert parent.surface_id == primitive.surface_id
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
