"""respect_DB의 legacy 구조 단계 명칭만 ARCAS 용어로 변경한다.

원자, cell, PBC, tag, row ID, surface_id와 termination index는 변경하지
않는다. SQLite 변경은 DB 하나당 하나의 transaction으로 처리한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any


SQLITE_KEY_RENAMES: dict[str, dict[str, str]] = {
    "oriented_bulk_lemat.db": {
        "prim_plane_natoms": "oriented_bulk_natoms",
    },
    "primitive_plane_v4.db": {
        "plane_id": "oriented_bulk_id",
        "slab_ads_fingerprint": "slab_adsorption_fingerprint",
    },
    "slab_gamma_v4.db": {
        "plane_id": "oriented_bulk_id",
        "slab_ads_fingerprint": "slab_adsorption_fingerprint",
    },
    "slab_adsorption_v6.db": {
        "prim_terminated_natoms": "primitive_plane_natoms",
        "primplane_db_id": "legacy_primitive_plane_source_row_id",
        "slab_natoms_ads": "adsorption_slab_natoms",
    },
}

SQLITE_VALUE_RENAMES: dict[str, dict[tuple[str, str], str]] = {
    "slab_adsorption_v6.db": {
        ("built_from", "prim_plane_terminated_v4"): "legacy_primitive_plane_v4",
    },
}

PARQUET_KEY_RENAMES = {
    "plane_id": "oriented_bulk_id",
    "slab_ads_fingerprint": "slab_adsorption_fingerprint",
    "natoms_prim_plane": "oriented_bulk_natoms",
    "natoms_prim_plane_terminated": "primitive_plane_natoms",
    "natoms_slab_gamma": "gamma_slab_natoms",
    "natoms_slab_ads": "adsorption_slab_natoms",
    "source_prim_plane_row_id": "source_oriented_bulk_row_id",
    "source_prim_plane_terminated_row_id": "source_primitive_plane_row_id",
    "source_slab_gamma_row_id": "source_gamma_slab_row_id",
    "source_slab_ads_row_id": "source_adsorption_slab_row_id",
}

PROTECTED_JSON_KEYS = ("surface_id", "t_idx", "term_idx")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=300.0)
    connection.execute("PRAGMA busy_timeout=300000")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def _row_stats(connection: sqlite3.Connection) -> dict[str, int]:
    row = connection.execute(
        "SELECT count(*), min(id), max(id) FROM systems"
    ).fetchone()
    assert row is not None
    return {
        "rows": int(row[0]),
        "min_id": int(row[1]),
        "max_id": int(row[2]),
    }


def _sample_ids(stats: dict[str, int]) -> list[int]:
    candidates = {
        stats["min_id"],
        stats["max_id"],
        stats["min_id"] + (stats["max_id"] - stats["min_id"]) // 2,
    }
    return sorted(candidates)


def _sample_snapshot(
    connection: sqlite3.Connection,
    sample_ids: list[int],
) -> dict[int, dict[str, Any]]:
    placeholders = ",".join("?" for _ in sample_ids)
    rows = connection.execute(
        f"""
        SELECT id, unique_id, numbers, positions, cell, pbc, tags, data,
               key_value_pairs
        FROM systems
        WHERE id IN ({placeholders})
        ORDER BY id
        """,
        sample_ids,
    ).fetchall()
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        digest = hashlib.sha256()
        for value in row[1:8]:
            if value is None:
                digest.update(b"<NULL>")
            elif isinstance(value, bytes):
                digest.update(value)
            else:
                digest.update(str(value).encode("utf-8"))
            digest.update(b"\0")
        metadata = json.loads(row[8])
        result[int(row[0])] = {
            "physical_sha256": digest.hexdigest(),
            "protected": {key: metadata.get(key) for key in PROTECTED_JSON_KEYS},
        }
    return result


def _json_rename_expression(mapping: dict[str, str]) -> str:
    expression = "key_value_pairs"
    for old_name in mapping:
        expression = f"json_remove({expression}, '$.{old_name}')"
    for old_name, new_name in mapping.items():
        expression = (
            f"json_set({expression}, '$.{new_name}', "
            f"json_extract(key_value_pairs, '$.{old_name}'))"
        )
    return expression


def _install_identity_guard(connection: sqlite3.Connection) -> None:
    comparisons = " OR ".join(
        "NOT (json_extract(OLD.key_value_pairs, '$.{0}') "
        "IS json_extract(NEW.key_value_pairs, '$.{0}'))".format(key)
        for key in PROTECTED_JSON_KEYS
    )
    connection.execute(
        f"""
        CREATE TEMP TRIGGER protect_surface_identity
        BEFORE UPDATE OF key_value_pairs ON systems
        WHEN {comparisons}
        BEGIN
            SELECT RAISE(ABORT, 'surface_id/t_idx/term_idx must not change');
        END
        """
    )


def _count_json_key(connection: sqlite3.Connection, key: str) -> int:
    row = connection.execute(
        "SELECT count(*) FROM systems "
        "WHERE json_type(key_value_pairs, ?) IS NOT NULL",
        (f"$.{key}",),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _rename_sqlite(
    path: Path,
    mapping: dict[str, str],
    value_mapping: dict[tuple[str, str], str],
    *,
    dry_run: bool,
) -> dict[str, Any]:
    print(f"[sqlite] inspect {path.name}", flush=True)
    connection = _connect(path)
    try:
        stats_before = _row_stats(connection)
        sample_ids = _sample_ids(stats_before)
        snapshot_before = _sample_snapshot(connection, sample_ids)
        old_counts = {key: _count_json_key(connection, key) for key in mapping}
        new_counts_before = {
            key: _count_json_key(connection, key) for key in mapping.values()
        }
        already_completed = all(count == 0 for count in old_counts.values()) and all(
            count == stats_before["rows"] for count in new_counts_before.values()
        )
        if already_completed:
            return {
                "rows": stats_before["rows"],
                "renames": mapping,
                "status": "already_completed",
                "dry_run": bool(dry_run),
            }
        missing = {key: count for key, count in old_counts.items() if count == 0}
        collisions = {
            key: count for key, count in new_counts_before.items() if count != 0
        }
        if missing or collisions:
            raise RuntimeError(
                f"unsafe rename precondition for {path.name}: "
                f"missing={missing}, collisions={collisions}"
            )
        if dry_run:
            return {
                "rows": stats_before["rows"],
                "renames": mapping,
                "old_counts": old_counts,
                "dry_run": True,
            }

        print(f"[sqlite] update {path.name}", flush=True)
        connection.execute("BEGIN IMMEDIATE")
        _install_identity_guard(connection)
        expression = _json_rename_expression(mapping)
        where = " OR ".join(
            f"json_type(key_value_pairs, '$.{key}') IS NOT NULL" for key in mapping
        )
        connection.execute(
            f"UPDATE systems SET key_value_pairs={expression} WHERE {where}"
        )
        for old_name, new_name in mapping.items():
            for table in ("number_key_values", "text_key_values", "keys"):
                connection.execute(
                    f"UPDATE {table} SET key=? WHERE key=?",
                    (new_name, old_name),
                )
        for (key, old_value), new_value in value_mapping.items():
            connection.execute(
                """
                UPDATE systems
                SET key_value_pairs=json_set(key_value_pairs, ?, ?)
                WHERE json_extract(key_value_pairs, ?) IS ?
                """,
                (f"$.{key}", new_value, f"$.{key}", old_value),
            )
            connection.execute(
                "UPDATE text_key_values SET value=? WHERE key=? AND value=?",
                (new_value, key, old_value),
            )
        connection.execute("DROP TRIGGER protect_surface_identity")
        connection.commit()

        stats_after = _row_stats(connection)
        snapshot_after = _sample_snapshot(connection, sample_ids)
        if stats_after != stats_before:
            raise RuntimeError(f"row identity changed in {path.name}")
        if snapshot_after != snapshot_before:
            raise RuntimeError(f"physical data or protected identity changed in {path.name}")
        old_counts_after = {
            key: _count_json_key(connection, key) for key in mapping
        }
        new_counts_after = {
            key: _count_json_key(connection, key) for key in mapping.values()
        }
        if any(old_counts_after.values()) or new_counts_after != {
            new: old_counts[old] for old, new in mapping.items()
        }:
            raise RuntimeError(f"metadata count mismatch after renaming {path.name}")
        quick_check = connection.execute("PRAGMA quick_check").fetchone()
        if quick_check != ("ok",):
            raise RuntimeError(f"SQLite quick_check failed for {path.name}: {quick_check}")
        return {
            "rows": stats_after["rows"],
            "renames": mapping,
            "old_counts_before": old_counts,
            "old_counts_after": old_counts_after,
            "new_counts_after": new_counts_after,
            "sample_identity_verified": sorted(snapshot_after),
            "quick_check": "ok",
        }
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()


def _hash_parquet_column(path: Path, column: str) -> str:
    import pyarrow.parquet as pq

    digest = hashlib.sha256()
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=[column], batch_size=65_536):
        for value in batch.column(0).to_pylist():
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return digest.hexdigest()


def _rename_structure_parquet(path: Path, *, dry_run: bool) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"[parquet] inspect {path.name}", flush=True)
    source = pq.ParquetFile(path)
    old_names = source.schema_arrow.names
    missing = sorted(set(PARQUET_KEY_RENAMES).difference(old_names))
    collisions = sorted(set(PARQUET_KEY_RENAMES.values()).intersection(old_names))
    if missing or collisions:
        raise RuntimeError(
            f"unsafe Parquet rename precondition: missing={missing}, "
            f"collisions={collisions}"
        )
    if dry_run:
        return {
            "rows": source.metadata.num_rows,
            "renames": PARQUET_KEY_RENAMES,
            "dry_run": True,
        }

    protected_hash_before = _hash_parquet_column(path, "surface_id")
    new_fields = [
        pa.field(
            PARQUET_KEY_RENAMES.get(field.name, field.name),
            field.type,
            nullable=field.nullable,
            metadata=field.metadata,
        )
        for field in source.schema_arrow
    ]
    new_schema = pa.schema(new_fields, metadata=source.schema_arrow.metadata)
    temporary = path.with_name(f".{path.name}.arcas_names.tmp")
    if temporary.exists():
        raise FileExistsError(temporary)

    print(f"[parquet] rewrite {path.name}", flush=True)
    writer = pq.ParquetWriter(temporary, new_schema, compression="zstd")
    try:
        for row_group in range(source.metadata.num_row_groups):
            table = source.read_row_group(row_group)
            table = table.rename_columns(
                [PARQUET_KEY_RENAMES.get(name, name) for name in table.column_names]
            )
            writer.write_table(table)
    finally:
        writer.close()

    rewritten = pq.ParquetFile(temporary)
    if rewritten.metadata.num_rows != source.metadata.num_rows:
        temporary.unlink()
        raise RuntimeError("Parquet row count changed")
    if rewritten.schema_arrow.names != new_schema.names:
        temporary.unlink()
        raise RuntimeError("Parquet schema rename mismatch")
    protected_hash_after = _hash_parquet_column(temporary, "surface_id")
    if protected_hash_after != protected_hash_before:
        temporary.unlink()
        raise RuntimeError("surface_id changed while rewriting Parquet")
    os.replace(temporary, path)
    return {
        "rows": rewritten.metadata.num_rows,
        "renames": PARQUET_KEY_RENAMES,
        "surface_id_sha256": protected_hash_after,
    }


def main() -> None:
    args = _arguments()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    audit: dict[str, Any] = {
        "surface_id_unchanged": True,
        "t_idx_unchanged": True,
        "term_idx_unchanged": True,
        "physical_structures_unchanged": True,
        "sqlite": {},
        "parquet": {},
        "dry_run": bool(args.dry_run),
    }
    for filename, mapping in SQLITE_KEY_RENAMES.items():
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        audit["sqlite"][filename] = _rename_sqlite(
            path,
            mapping,
            SQLITE_VALUE_RENAMES.get(filename, {}),
            dry_run=args.dry_run,
        )

    structure_metadata = root / "structure_metadata.parquet"
    audit["parquet"][structure_metadata.name] = _rename_structure_parquet(
        structure_metadata,
        dry_run=args.dry_run,
    )
    output = root / (
        "metadata_rename_dry_run.json" if args.dry_run else "metadata_rename_audit.json"
    )
    output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
