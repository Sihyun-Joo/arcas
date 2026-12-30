from __future__ import annotations

import pyarrow as pa
import pytest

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
    for old_type, new_type in [
        ("prim_plane", "oriented_bulk"),
        ("prim_plane_terminated", "slab_unit"),
        ("primitive_plane", "slab_unit"),
    ]:
        assert canonicalize_reference_metadata({"structure_type": old_type}) == {
            "structure_type": new_type
        }
    with pytest.raises(ValueError, match="conflicting"):
        canonicalize_reference_metadata(
            {"prim_plane_natoms": 4, "oriented_bulk_natoms": 8}
        )


def test_arrow_renames_preserve_types_values_and_neutral_fields():
    schema = pa.schema(
        [
            pa.field("natoms_prim_plane", pa.int32()),
            pa.field("primitive_plane_natoms", pa.int64()),
            pa.field(
                "natoms",
                pa.int32(),
                metadata={b"description": b"PrimitivePlane atom count"},
            ),
            pa.field("positions", pa.list_(pa.float64())),
            pa.field("surface_id", pa.string()),
        ]
    )
    old = pa.Table.from_pylist(
        [
            {
                "natoms_prim_plane": 4,
                "primitive_plane_natoms": 8,
                "natoms": 8,
                "positions": [0.0, 1.0],
                "surface_id": "cu",
            },
            {
                "natoms_prim_plane": None,
                "primitive_plane_natoms": None,
                "natoms": None,
                "positions": None,
                "surface_id": "au",
            },
        ],
        schema=schema,
    )
    new = canonicalize_reference_table(old)
    assert new.column_names == [
        "oriented_bulk_natoms",
        "slab_unit_natoms",
        "natoms",
        "positions",
        "surface_id",
    ]
    for i in range(old.num_columns):
        assert new.column(i).equals(old.column(i))
        assert new.schema.field(i).type == old.schema.field(i).type
    assert new.schema.field("natoms").metadata[b"description"] == b"SlabUnit atom count"
    assert (
        old.schema.field("natoms").metadata[b"description"]
        == b"PrimitivePlane atom count"
    )


def test_descriptions_accept_uppercase_and_keep_source_provenance_metadata():
    metadata = {
        b"description": b"PRIMITIVE PLANE in primitive_plane.db",
        b"source": b"primitive_plane.db",
        b"provenance": b"prim_plane_terminated_v4",
    }
    schema = pa.schema(
        [
            pa.field("natoms", pa.int32(), metadata=metadata),
        ],
        metadata=metadata,
    )
    old = pa.Table.from_pylist([{"natoms": 1}], schema=schema)
    new = canonicalize_reference_table(old)
    for descriptions in (new.schema.metadata, new.schema.field("natoms").metadata):
        assert descriptions[b"description"] == b"slab unit in slab_unit.db"
        assert descriptions[b"source"] == metadata[b"source"]
        assert descriptions[b"provenance"] == metadata[b"provenance"]
    assert old.schema.metadata == metadata


@pytest.mark.parametrize(
    "dtype", [pa.string(), pa.large_string(), pa.dictionary(pa.int8(), pa.string())]
)
def test_arrow_structure_types_are_canonical_and_keep_dtype(dtype):
    values = ["prim_plane", "prim_plane_terminated", "primitive_plane", "bulk", None]
    old = pa.table(
        {
            "structure_type": pa.array(values, type=dtype),
            "energy": [1.0, 2.0, 3.0, 4.0, None],
        }
    )
    new = canonicalize_reference_table(old)
    assert new.column("structure_type").to_pylist() == [
        "oriented_bulk",
        "slab_unit",
        "slab_unit",
        "bulk",
        None,
    ]
    assert new.schema.field("structure_type").type == dtype
    assert new.column("energy").equals(old.column("energy"))
    assert old.column("structure_type").to_pylist() == values


def test_arrow_structure_type_rejects_non_string_dtype():
    with pytest.raises(TypeError, match="unsupported.*structure_type dtype"):
        canonicalize_reference_table(pa.table({"structure_type": [1, 2]}))
