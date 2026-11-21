"""원본 reference DB를 보존하고 정식 구조 용어를 쓰는 새 버전을 만든다.

입력은 읽기 전용이며 ``--output``의 새 디렉터리에만 쓴다. 원자·cell·PBC·tag·
row ID·surface_id·termination 번호·물성 값과 역사적 provenance 값은 보존한다.
``--dry-run``은 파일을 만들지 않고 계획만 출력한다.
"""

from __future__ import annotations

import argparse
import json
import numbers
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from arcas.storage.legacy_structure_metadata import (
    REFERENCE_DATABASE_INPUT_NAMES,
    canonicalize_reference_metadata,
    canonicalize_reference_table,
    resolve_reference_database_path,
)

PROTECTED_KEYS = ("surface_id", "t_idx", "term_idx")


def _read_only(path: Path):
    """원본을 수정할 수 없는 연결만 허용한다."""

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _copy_sqlite(source: Path, target: Path) -> dict:
    """물리 BLOB을 SQLite backup으로 보존하고 파생본 metadata와 조회 index만 바꾼다."""

    original = _read_only(source)
    derived = sqlite3.connect(target)
    changed = 0
    try:
        original.backup(derived)
        before = derived.execute("SELECT count(*), min(id), max(id) FROM systems").fetchone()
        with derived:
            cursor = derived.execute("SELECT id, key_value_pairs FROM systems ORDER BY id")
            for row_id, encoded in cursor:
                old = json.loads(encoded)
                new = canonicalize_reference_metadata(old)
                if new == old:
                    continue
                if any(new.get(key) != old.get(key) for key in PROTECTED_KEYS):
                    raise RuntimeError(f"protected identity changed in row {row_id}")
                derived.execute(
                    "UPDATE systems SET key_value_pairs=? WHERE id=?",
                    (json.dumps(new), row_id),
                )
                for table in ("keys", "text_key_values", "number_key_values"):
                    derived.execute(f"DELETE FROM {table} WHERE id=?", (row_id,))
                for key, value in new.items():
                    derived.execute("INSERT INTO keys (key, id) VALUES (?, ?)", (key, row_id))
                    if isinstance(value, numbers.Real):
                        derived.execute(
                            "INSERT INTO number_key_values (key, value, id) VALUES (?, ?, ?)",
                            (key, float(value), row_id),
                        )
                    elif isinstance(value, str):
                        derived.execute(
                            "INSERT INTO text_key_values (key, value, id) VALUES (?, ?, ?)",
                            (key, value, row_id),
                        )
                    else:
                        raise TypeError(f"unsupported ASE key value: {key}={type(value).__name__}")
                changed += 1
        after = derived.execute("SELECT count(*), min(id), max(id) FROM systems").fetchone()
        if after != before or derived.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise RuntimeError(f"derived SQLite validation failed: {target.name}")
        return {"rows": after[0], "metadata_rows_changed": changed, "source": str(source)}
    finally:
        original.close()
        derived.close()


def _copy_parquet(source: Path, target: Path) -> dict:
    """일정 크기 batch로 이름만 바꾸어 새 Parquet을 쓰고 행 수를 검증한다."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    original = pq.ParquetFile(source)
    empty = pa.Table.from_batches([], schema=original.schema_arrow)
    canonical_schema = canonicalize_reference_table(empty).schema
    with pq.ParquetWriter(target, canonical_schema, compression="zstd") as writer:
        for batch in original.iter_batches():
            table = pa.Table.from_batches([batch], schema=original.schema_arrow)
            writer.write_table(canonicalize_reference_table(table))
    derived = pq.ParquetFile(target)
    if derived.metadata.num_rows != original.metadata.num_rows:
        raise RuntimeError(f"Parquet row count changed: {target.name}")
    return {"rows": derived.metadata.num_rows, "source": str(source)}


def migrate_reference_metadata(root: Path, output: Path | None, *, dry_run: bool = False) -> dict:
    """기존 경로를 덮어쓰지 않고 완성된 새 스키마 버전을 한 번에 공개한다."""

    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if output is None and not dry_run:
        raise ValueError("--output is required: original reference data must remain unchanged")
    if output is not None:
        output = output.expanduser().resolve()
        if output == root or root in output.parents or output in root.parents:
            raise ValueError("output must be separate from the original reference directory")
        if output.exists():
            raise FileExistsError(output)
        if not output.parent.is_dir():
            raise FileNotFoundError(output.parent)
    inputs = {
        name: resolve_reference_database_path(root, name)
        for name in REFERENCE_DATABASE_INPUT_NAMES
    }
    metadata = root / "structure_metadata.parquet"
    if not metadata.is_file():
        raise FileNotFoundError(metadata)
    audit = {
        "schema_version": 2,
        "source": str(root),
        "output": None if output is None else str(output),
        "original_data_preserved": True,
        "dry_run": dry_run,
        "database_inputs": {name: str(path) for name, path in inputs.items()},
        "sqlite": {},
        "parquet": {},
    }
    if dry_run:
        return audit
    assert output is not None
    staging = Path(tempfile.mkdtemp(prefix=".slab_unit_metadata.", dir=output.parent))
    try:
        for name, source in inputs.items():
            audit["sqlite"][name] = _copy_sqlite(source, staging / name)
        audit["parquet"][metadata.name] = _copy_parquet(metadata, staging / metadata.name)
        for name in ("property_adsorption.parquet", "property_stability.parquet"):
            if (root / name).is_file():
                shutil.copy2(root / name, staging / name)
        (staging / "metadata_migration_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(
        migrate_reference_metadata(args.root, args.output, dry_run=args.dry_run),
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
