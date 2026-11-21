from __future__ import annotations

import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ase import Atoms
from ase.db import connect

from arcas.storage.legacy_structure_metadata import (
    canonicalize_reference_metadata,
    canonicalize_reference_table,
)


def test_initial_and_terminated_fields_are_unambiguous_and_leave_input_untouched():
    old = {
        "prim_plane_natoms": 4,
        "natoms_prim_plane_terminated": 8,
        "source_prim_plane_row_id": 7,
        "source_prim_plane_terminated_row_id": 9,
        "primitive_natoms": 2,
        "built_from": "prim_plane_terminated_v4",
        "surface_id": "cu_h1k1l1_t2",
    }
    snapshot = dict(old)
    result = canonicalize_reference_metadata(old)
    assert result == {
        "oriented_bulk_natoms": 4,
        "slab_unit_natoms": 8,
        "source_oriented_bulk_row_id": 7,
        "source_slab_unit_row_id": 9,
        "primitive_natoms": 2,
        "built_from": "prim_plane_terminated_v4",
        "surface_id": "cu_h1k1l1_t2",
    }
    assert old == snapshot
    assert canonicalize_reference_metadata(result) == result
    for old_type, new_type in [("prim_plane", "oriented_bulk"), ("prim_plane_terminated", "slab_unit"), ("primitive_plane", "slab_unit")]:
        assert canonicalize_reference_metadata({"structure_type": old_type}) == {"structure_type": new_type}
    with pytest.raises(ValueError, match="conflicting"):
        canonicalize_reference_metadata({"prim_plane_natoms": 4, "oriented_bulk_natoms": 8})


def test_arrow_renames_preserve_types_values_and_neutral_fields():
    schema = pa.schema([
        pa.field("natoms_prim_plane", pa.int32()),
        pa.field("primitive_plane_natoms", pa.int64()),
        pa.field("natoms", pa.int32(), metadata={b"description": b"PrimitivePlane atom count"}),
        pa.field("positions", pa.list_(pa.float64())),
        pa.field("surface_id", pa.string()),
    ])
    old = pa.Table.from_pylist([
        {"natoms_prim_plane": 4, "primitive_plane_natoms": 8, "natoms": 8, "positions": [0., 1.], "surface_id": "cu"},
        {"natoms_prim_plane": None, "primitive_plane_natoms": None, "natoms": None, "positions": None, "surface_id": "au"},
    ], schema=schema)
    new = canonicalize_reference_table(old)
    assert new.column_names == ["oriented_bulk_natoms", "slab_unit_natoms", "natoms", "positions", "surface_id"]
    for i in range(old.num_columns):
        assert new.column(i).equals(old.column(i))
        assert new.schema.field(i).type == old.schema.field(i).type
    assert new.schema.field("natoms").metadata[b"description"] == b"SlabUnit atom count"
    assert old.schema.field("natoms").metadata[b"description"] == b"PrimitivePlane atom count"


def _migration_module():
    path = Path(__file__).resolve().parents[3] / "scripts/data/rename_reference_metadata.py"
    spec = importlib.util.spec_from_file_location("rename_reference_metadata", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metadata_migration_creates_new_version_and_preserves_original_bytes(tmp_path):
    import hashlib

    source = tmp_path / "source"
    source.mkdir()
    names = ["bulk_lemat.db", "oriented_bulk_lemat.db", "primitive_plane_v4.db", "slab_adsorption_v6.db", "slab_gamma_v4.db"]
    for name in names:
        database = connect(source / name)
        database.write(
            Atoms("Cu", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=[True, True, False]),
            surface_id="cu_h1k1l1_t1", t_idx=1, prim_terminated_natoms=1,
            built_from="prim_plane_terminated_v4",
        )
    pq.write_table(pa.table({"source_prim_plane_row_id": [1], "source_prim_plane_terminated_row_id": [2], "surface_id": ["cu_h1k1l1_t1"]}), source / "structure_metadata.parquet")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    migration = _migration_module()
    with pytest.raises(ValueError, match="output is required"):
        migration.migrate_reference_metadata(source, None)
    assert migration.migrate_reference_metadata(source, None, dry_run=True)["dry_run"]
    with pytest.raises(ValueError, match="separate"):
        migration.migrate_reference_metadata(source, source / "new")
    output = tmp_path / "new_version"
    audit = migration.migrate_reference_metadata(source, output)
    assert audit["schema_version"] == 2
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()} == before
    assert (output / "slab_unit_v4.db").is_file()
    assert not (output / "primitive_plane_v4.db").exists()
    row = connect(output / "slab_unit_v4.db").get(id=1)
    assert row.slab_unit_natoms == 1
    assert row.built_from == "prim_plane_terminated_v4"
    assert row.surface_id == "cu_h1k1l1_t1"
    assert row.toatoms().positions.tolist() == [[0, 0, 0]]
    assert row.toatoms().pbc.tolist() == [True, True, False]
    assert pq.read_table(output / "structure_metadata.parquet").column_names == ["source_oriented_bulk_row_id", "source_slab_unit_row_id", "surface_id"]
    with pytest.raises(FileExistsError):
        migration.migrate_reference_metadata(source, output)


def test_descriptions_accept_uppercase_and_keep_source_provenance_metadata():
    metadata = {
        b"description": b"PRIMITIVE PLANE in primitive_plane.db",
        b"source": b"primitive_plane.db",
        b"provenance": b"prim_plane_terminated_v4",
    }
    schema = pa.schema([
        pa.field("natoms", pa.int32(), metadata=metadata),
    ], metadata=metadata)
    old = pa.Table.from_pylist([{"natoms": 1}], schema=schema)
    new = canonicalize_reference_table(old)
    for descriptions in (new.schema.metadata, new.schema.field("natoms").metadata):
        assert descriptions[b"description"] == b"slab unit in slab_unit.db"
        assert descriptions[b"source"] == metadata[b"source"]
        assert descriptions[b"provenance"] == metadata[b"provenance"]
    assert old.schema.metadata == metadata


@pytest.mark.parametrize("legacy", [True, False])
def test_reference_subset_reader_accepts_both_generations_and_writes_canonical(tmp_path, legacy):
    import hashlib

    source = tmp_path / "source"
    source.mkdir()
    unit_filename = "primitive_plane_v4.db" if legacy else "slab_unit_v4.db"
    for name in ["bulk_lemat.db", "oriented_bulk_lemat.db", unit_filename, "slab_adsorption_v6.db", "slab_gamma_v4.db"]:
        connect(source / name).write(
            Atoms("Cu", positions=[[0, 0, 0]], cell=[3, 3, 3], pbc=[True, True, False]),
            bulk_id="cu", surface_id="cu_h1k1l1_t1", miller="1,1,1", t_idx=1,
        )
    metadata = {
        "surface_id": "cu_h1k1l1_t1", "shift": 0.25,
        "source_prim_plane_row_id": 1,
        "source_prim_plane_terminated_row_id": 1,
        "source_slab_ads_row_id": 1,
        "source_slab_gamma_row_id": 1,
    }
    if not legacy:
        metadata = canonicalize_reference_metadata(metadata)
    pq.write_table(pa.Table.from_pylist([metadata]), source / "structure_metadata.parquet")
    for name in ["property_adsorption.parquet", "property_stability.parquet"]:
        pq.write_table(pa.table({"surface_id": ["cu_h1k1l1_t1"]}), source / name)
    original = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source.iterdir()}
    path = Path(__file__).resolve().parents[3] / "scripts/data/build_reference_test_db.py"
    spec = importlib.util.spec_from_file_location("build_reference_test_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "subset"
    selected = module.build_reference_test_db(source, output, count=1, seed=0)
    assert selected[0]["slab_unit_source_row_id"] == 1
    assert "primitive_plane_source_row_id" not in selected[0]
    assert (output / "slab_unit_v4.db").is_file()
    assert pq.read_table(output / "structure_metadata.parquet").column("source_slab_unit_row_id").to_pylist() == [1]
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source.iterdir()} == original


@pytest.mark.parametrize("dtype", [pa.string(), pa.large_string(), pa.dictionary(pa.int8(), pa.string())])
def test_arrow_structure_types_are_canonical_and_keep_dtype(dtype):
    values = ["prim_plane", "prim_plane_terminated", "primitive_plane", "bulk", None]
    old = pa.table({"structure_type": pa.array(values, type=dtype), "energy": [1., 2., 3., 4., None]})
    new = canonicalize_reference_table(old)
    assert new.column("structure_type").to_pylist() == ["oriented_bulk", "slab_unit", "slab_unit", "bulk", None]
    assert new.schema.field("structure_type").type == dtype
    assert new.column("energy").equals(old.column("energy"))
    assert old.column("structure_type").to_pylist() == values


def test_arrow_structure_type_rejects_non_string_dtype():
    with pytest.raises(TypeError, match="unsupported.*structure_type dtype"):
        canonicalize_reference_table(pa.table({"structure_type": [1, 2]}))
