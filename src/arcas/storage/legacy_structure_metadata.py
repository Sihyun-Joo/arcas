"""Interprets only the old field of the respect_DB as formal structure step names at the input
boundary.

The initial ``prim_plane`` is OrientedBulk, while ``prim_plane_terminated`` and subsequent
``primitive_plane`` are SlabUnit. This table applies only to this dataset and does not modify
fields such as ``primitive_natoms`` that refer to 3D primitive bulk. The original metadata and
historical ``built_from`` values are left unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

# This describes the meaning of each file in the reference database pedigree, and the original
# path is read without changing the name.
REFERENCE_DATABASE_INPUT_NAMES = {
    "bulk_lemat.db": ("bulk_lemat.db",),
    "oriented_bulk_lemat.db": ("oriented_bulk_lemat.db", "prim_plane_v4.db"),
    "slab_unit_v4.db": (
        "slab_unit_v4.db",
        "primitive_plane_v4.db",
        "prim_plane_terminated_v4.db",
    ),
    "slab_adsorption_v6.db": ("slab_adsorption_v6.db",),
    "slab_gamma_v4.db": ("slab_gamma_v4.db",),
}


def resolve_reference_database_path(root: Path, canonical_filename: str) -> Path:
    """When both a new name and a historical original are provided, randomly select neither and reject
    duplicate inputs.
    """

    candidates = REFERENCE_DATABASE_INPUT_NAMES[canonical_filename]
    available = [root / name for name in candidates if (root / name).is_file()]
    if not available:
        raise FileNotFoundError(
            f"missing {canonical_filename}; accepted source files: {candidates}"
        )
    if len(available) != 1:
        raise ValueError(
            f"ambiguous reference source for {canonical_filename}: {available}"
        )
    return available[0]


REFERENCE_METADATA_ALIASES = {
    "plane_id": "oriented_bulk_id",
    "prim_plane_natoms": "oriented_bulk_natoms",
    "natoms_prim_plane": "oriented_bulk_natoms",
    "prim_terminated_natoms": "slab_unit_natoms",
    "natoms_prim_plane_terminated": "slab_unit_natoms",
    "primitive_plane_natoms": "slab_unit_natoms",
    "source_prim_plane_row_id": "source_oriented_bulk_row_id",
    "source_prim_plane_terminated_row_id": "source_slab_unit_row_id",
    "source_primitive_plane_row_id": "source_slab_unit_row_id",
    "primitive_plane_source_row_id": "slab_unit_source_row_id",
    "legacy_primitive_plane_source_row_id": "legacy_slab_unit_source_row_id",
    # Original row of the terminated structure used only in slab_adsorption_v6 of respect_DB.
    "primplane_db_id": "legacy_slab_unit_source_row_id",
    "natoms_slab_gamma": "gamma_slab_natoms",
    "natoms_slab_ads": "adsorption_slab_natoms",
    "slab_natoms_ads": "adsorption_slab_natoms",
    "source_slab_gamma_row_id": "source_gamma_slab_row_id",
    "source_slab_ads_row_id": "source_adsorption_slab_row_id",
    "slab_ads_fingerprint": "slab_adsorption_fingerprint",
}


_LEGACY_REFERENCE_STRUCTURE_TYPES = {
    "prim_plane": "oriented_bulk",
    "prim_plane_terminated": "slab_unit",
    "primitive_plane": "slab_unit",
}


def canonicalize_reference_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Reject if conflicting fields from different generations are detected."""

    result = dict(metadata)
    for old_name, canonical_name in REFERENCE_METADATA_ALIASES.items():
        if old_name not in result:
            continue
        value = result.pop(old_name)
        if canonical_name in result and result[canonical_name] != value:
            raise ValueError(
                f"conflicting reference metadata: {old_name} and {canonical_name}"
            )
        result[canonical_name] = value
    if "structure_type" in result:
        value = result["structure_type"]
        result["structure_type"] = _LEGACY_REFERENCE_STRUCTURE_TYPES.get(value, value)
    return result


def _canonical_description(metadata):
    """Normalize only the current description and preserve the source/provenance metadata verbatim."""

    result = dict(metadata or {})
    if b"description" in result:
        text = result[b"description"].decode("utf-8")
        text = re.sub(
            r"\bprimitiveplanes?\b",
            lambda m: "SlabUnits" if m[0].lower().endswith("s") else "SlabUnit",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"primitive_planes?",
            lambda m: "slab_units" if m[0].lower().endswith("s") else "slab_unit",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"primitive[ -]+planes?", "slab unit", text, flags=re.IGNORECASE)
        result[b"description"] = text.encode("utf-8")
    return result


def _canonical_structure_type_column(column):
    """Normalize only the string representation of the type column while preserving the dictionary
    index and dtype.
    """

    import pyarrow as pa

    def normalize(array):
        if pa.types.is_dictionary(array.type):
            return pa.DictionaryArray.from_arrays(
                array.indices,
                normalize(array.dictionary),
                ordered=array.type.ordered,
            )
        if pa.types.is_null(array.type):
            return array
        if not (pa.types.is_string(array.type) or pa.types.is_large_string(array.type)):
            raise TypeError(f"unsupported reference structure_type dtype: {array.type}")
        return pa.array(
            [
                _LEGACY_REFERENCE_STRUCTURE_TYPES.get(value, value)
                for value in array.to_pylist()
            ],
            type=array.type,
        )

    return pa.chunked_array(
        [normalize(chunk) for chunk in column.chunks], type=column.type
    )


def canonicalize_reference_table(table):
    """Normalize field and structure step names and descriptions while preserving the dtype and
    physical values of derived Parquet data.
    """

    import json

    import pyarrow as pa

    fields = []
    arrays = []
    by_name = {}
    for index, field in enumerate(table.schema):
        name = REFERENCE_METADATA_ALIASES.get(field.name, field.name)
        column = table.column(index)
        if name == "structure_type":
            column = _canonical_structure_type_column(column)
        if name in by_name:
            if not column.equals(by_name[name]):
                raise ValueError(f"conflicting reference columns for {name}")
            continue
        by_name[name] = column
        metadata = _canonical_description(field.metadata)
        fields.append(pa.field(name, field.type, field.nullable, metadata or None))
        arrays.append(column)
    metadata = _canonical_description(table.schema.metadata)
    # Pandas metadata should include logical column names to avoid reading new columns back into
    # their old names.
    if b"pandas" in metadata:
        pandas = json.loads(metadata[b"pandas"])
        for column in pandas.get("columns", []):
            for key in ("name", "field_name"):
                value = column.get(key)
                column[key] = REFERENCE_METADATA_ALIASES.get(value, value)
        seen_columns = set()
        columns = []
        for column in pandas.get("columns", []):
            identity = (column.get("name"), column.get("field_name"))
            if identity not in seen_columns:
                seen_columns.add(identity)
                columns.append(column)
        pandas["columns"] = columns
        pandas["index_columns"] = [
            REFERENCE_METADATA_ALIASES.get(value, value)
            if isinstance(value, str)
            else value
            for value in pandas.get("index_columns", [])
        ]
        metadata[b"pandas"] = json.dumps(pandas).encode("utf-8")
    metadata[b"arcas_structure_metadata_schema_version"] = b"2"
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=metadata))
