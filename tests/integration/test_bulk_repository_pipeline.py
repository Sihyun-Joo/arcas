from __future__ import annotations

import numpy as np
from ase.build import bulk as ase_bulk
from ase.db import connect

from arcas.storage import AseBulkRepository


def test_ase_repository_to_tagged_slabs(tmp_path) -> None:
    database_path = tmp_path / "bulk.db"
    database = connect(database_path)
    database.write(ase_bulk("Cu", "fcc", a=3.6, cubic=True), bulk_id="cu")

    repository = AseBulkRepository(
        database_path,
        default_cell_type="conventional",
    )
    bulk = repository.get(bulk_id="cu")
    oriented = bulk.orient((1, 1, 1))
    terminations = oriented.build_terminations()
    primitive_plane = terminations.primitive_planes[0]

    adsorption = primitive_plane.build_slab("adsorption")
    gamma = primitive_plane.build_slab("gamma")

    assert bulk.metadata["source_row_id"] == 1
    assert primitive_plane.surface_id == "cu_h1k1l1_t1"
    for slab in (adsorption, gamma):
        tags = slab.to_atoms(copy=False).get_tags()
        positions_z = slab.to_atoms(copy=False).positions[:, 2]
        assert set(tags) == {0, 1}
        assert np.all(positions_z[tags == 1] > float(np.mean(positions_z)))
        assert slab.metadata["surface_tagging_applied"] == "top_height"
        assert slab.metadata["surface_tagging_surface_height_A"] == 2.5
        assert slab.metadata["surface_tagging_tag_top"] is True
        assert slab.metadata["surface_tagging_tag_bottom"] is False
