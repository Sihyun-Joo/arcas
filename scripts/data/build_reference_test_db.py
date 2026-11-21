"""respect_DB에서 부모 계보가 보존된 소형 test_DB를 만듭니다.

이 스크립트는 SlabUnit 후보를 무작위로 고르되 서로 다른 ``bulk_id``만
허용합니다. 따라서 Bulk, OrientedBulk, SlabUnit, adsorption Slab,
gamma Slab이 모두 정확히 같은 개수이고, SlabUnit부터 두 Slab까지는
동일한 ``surface_id``를 유지합니다.

SQLite 구조는 ASE로 다시 직렬화하지 않고 원본 물리 BLOB을 그대로 복사합니다.
파생 표본의 metadata 필드 이름만 정규화하며 원본 파일은 읽기 전용입니다.
따라서 원자 순서, cell, PBC, tag, 계산 결과와 원본 row ID가 바뀌지 않습니다.
Parquet property도 선택된 동일 surface 50개만 복사합니다.
"""

from __future__ import annotations

import argparse
import json
import numbers as real_numbers
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from arcas.storage.legacy_structure_metadata import (
    REFERENCE_DATABASE_INPUT_NAMES,
    canonicalize_reference_metadata,
    canonicalize_reference_table,
    resolve_reference_database_path,
)

DEFAULT_SOURCE = Path(
    "/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/respect_DB"
)
DEFAULT_OUTPUT = Path(
    "/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/test_DB"
)
DEFAULT_SEED = 20260806
DEFAULT_COUNT = 50

DATABASE_FILES = tuple(REFERENCE_DATABASE_INPUT_NAMES)

PARQUET_FILES = (
    "structure_metadata.parquet",
    "property_adsorption.parquet",
    "property_stability.parquet",
)


def _arguments() -> argparse.Namespace:
    """명령행의 원본·출력·표본 수·난수 seed를 읽습니다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """수정 가능성이 없는 SQLite read-only 연결을 엽니다."""

    uri = f"file:{path.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=300.0)
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA busy_timeout=300000")
    return connection


def _system_metadata(connection: sqlite3.Connection, row_id: int) -> dict[str, Any]:
    """ASE DB row 하나의 JSON metadata를 dict로 읽습니다."""

    row = connection.execute(
        "SELECT key_value_pairs FROM systems WHERE id=?", (int(row_id),)
    ).fetchone()
    if row is None:
        raise KeyError(f"systems row {row_id} does not exist")
    return canonicalize_reference_metadata(json.loads(row[0]))


def _choose_surface_rows(
    source: Path,
    *,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """서로 다른 bulk에서 무작위 SlabUnit row를 하나씩 고릅니다.

    입력
    ----
    source
        respect_DB 디렉터리입니다.
    count
        필요한 완전한 부모-자식 계보 수입니다.
    seed
        같은 표본을 다시 만들기 위한 NumPy 난수 seed입니다.

    출력
    ----
    선택 순서대로 ``row_id``, ``surface_id``, ``bulk_id``, ``miller``를 담은
    dict 목록입니다. 같은 bulk가 두 번 들어가지 않습니다.
    """

    if count < 1:
        raise ValueError("count must be positive")
    slab_unit = _connect_read_only(resolve_reference_database_path(source, "slab_unit_v4.db"))
    adsorption = _connect_read_only(source / "slab_adsorption_v6.db")
    gamma = _connect_read_only(source / "slab_gamma_v4.db")
    try:
        min_id, max_id, n_rows = slab_unit.execute(
            "SELECT min(id), max(id), count(*) FROM systems"
        ).fetchone()
        if n_rows < count:
            raise ValueError(f"requested {count} rows from only {n_rows} rows")

        rng = np.random.default_rng(seed)
        seen_row_ids: set[int] = set()
        seen_bulk_ids: set[str] = set()
        selected: list[dict[str, Any]] = []
        max_attempts = max(10_000, count * 1_000)

        for _ in range(max_attempts):
            if len(selected) == count:
                break
            row_id = int(rng.integers(int(min_id), int(max_id) + 1))
            if row_id in seen_row_ids:
                continue
            seen_row_ids.add(row_id)
            try:
                slab_unit_metadata = _system_metadata(slab_unit, row_id)
                adsorption_metadata = _system_metadata(adsorption, row_id)
                gamma_metadata = _system_metadata(gamma, row_id)
            except KeyError:
                # 현재 reference DB는 연속 row ID지만, 향후 빈 ID가 생겨도 안전하게
                # 다음 후보를 고를 수 있도록 처리합니다.
                continue

            bulk_id = str(slab_unit_metadata["bulk_id"])
            surface_id = str(slab_unit_metadata["surface_id"])
            miller = str(slab_unit_metadata["miller"])
            if bulk_id in seen_bulk_ids:
                continue
            if str(adsorption_metadata.get("surface_id")) != surface_id:
                raise RuntimeError(
                    f"adsorption surface_id mismatch at source row {row_id}"
                )
            if str(gamma_metadata.get("surface_id")) != surface_id:
                raise RuntimeError(f"gamma surface_id mismatch at source row {row_id}")

            selected.append(
                {
                    "sample_rank": len(selected) + 1,
                    "surface_id": surface_id,
                    "bulk_id": bulk_id,
                    "miller": miller,
                    "slab_unit_source_row_id": row_id,
                    "slab_adsorption_source_row_id": row_id,
                    "slab_gamma_source_row_id": row_id,
                }
            )
            seen_bulk_ids.add(bulk_id)
        else:
            raise RuntimeError(
                f"could not find {count} distinct bulk lineages in {max_attempts} attempts"
            )
        return selected
    finally:
        slab_unit.close()
        adsorption.close()
        gamma.close()


def _filtered_parquet_table(path: Path, surface_ids: list[str]):
    """surface_id 집합에 해당하는 Parquet row만 읽고 선택 순서로 정렬합니다."""

    import pyarrow as pa
    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet")
    table = dataset.to_table(filter=ds.field("surface_id").isin(surface_ids))
    observed = table.column("surface_id").to_pylist()
    if len(observed) != len(surface_ids) or set(observed) != set(surface_ids):
        missing = sorted(set(surface_ids).difference(observed))
        extra = sorted(set(observed).difference(surface_ids))
        raise RuntimeError(
            f"{path.name} lineage mismatch: rows={len(observed)}, "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )
    by_surface = {surface_id: index for index, surface_id in enumerate(observed)}
    indices = pa.array([by_surface[surface_id] for surface_id in surface_ids])
    return canonicalize_reference_table(table.take(indices))


def _add_parent_row_ids(
    source: Path,
    selected: list[dict[str, Any]],
) -> None:
    """structure_metadata와 Bulk DB에서 나머지 부모 원본 row ID를 찾습니다."""

    surface_ids = [row["surface_id"] for row in selected]
    metadata = _filtered_parquet_table(
        source / "structure_metadata.parquet", surface_ids
    ).to_pylist()
    by_surface = {
        row["surface_id"]: canonicalize_reference_metadata(row) for row in metadata
    }

    bulk_connection = _connect_read_only(resolve_reference_database_path(source, "bulk_lemat.db"))
    oriented_connection = _connect_read_only(resolve_reference_database_path(source, "oriented_bulk_lemat.db"))
    try:
        placeholders = ",".join("?" for _ in selected)
        bulk_ids = [row["bulk_id"] for row in selected]
        bulk_matches = bulk_connection.execute(
            f"""
            SELECT id, value
            FROM text_key_values
            WHERE key='bulk_id' AND value IN ({placeholders})
            """,
            bulk_ids,
        ).fetchall()
        bulk_row_by_id: dict[str, int] = {}
        for row_id, bulk_id in bulk_matches:
            if bulk_id in bulk_row_by_id:
                raise RuntimeError(f"duplicate Bulk rows for bulk_id={bulk_id}")
            bulk_row_by_id[str(bulk_id)] = int(row_id)

        for row in selected:
            surface_metadata = by_surface[row["surface_id"]]
            oriented_row_id = int(surface_metadata["source_oriented_bulk_row_id"])
            slab_unit_row_id = int(
                surface_metadata["source_slab_unit_row_id"]
            )
            adsorption_row_id = int(surface_metadata["source_adsorption_slab_row_id"])
            gamma_row_id = int(surface_metadata["source_gamma_slab_row_id"])
            if slab_unit_row_id != row["slab_unit_source_row_id"]:
                raise RuntimeError(
                    f"SlabUnit source row mismatch for {row['surface_id']}"
                )
            if adsorption_row_id != row["slab_adsorption_source_row_id"]:
                raise RuntimeError(
                    f"adsorption Slab source row mismatch for {row['surface_id']}"
                )
            if gamma_row_id != row["slab_gamma_source_row_id"]:
                raise RuntimeError(
                    f"gamma Slab source row mismatch for {row['surface_id']}"
                )

            oriented_metadata = _system_metadata(oriented_connection, oriented_row_id)
            if str(oriented_metadata.get("bulk_id")) != row["bulk_id"]:
                raise RuntimeError(
                    f"OrientedBulk bulk_id mismatch for {row['surface_id']}"
                )
            if str(oriented_metadata.get("miller")) != row["miller"]:
                raise RuntimeError(
                    f"OrientedBulk miller mismatch for {row['surface_id']}"
                )
            try:
                bulk_row_id = bulk_row_by_id[row["bulk_id"]]
            except KeyError as exc:
                raise RuntimeError(f"missing Bulk row for {row['bulk_id']}") from exc

            row["bulk_source_row_id"] = bulk_row_id
            row["oriented_bulk_source_row_id"] = oriented_row_id
            row["shift"] = float(surface_metadata["shift"])
    finally:
        bulk_connection.close()
        oriented_connection.close()


def _copy_sqlite_rows(source: Path, target: Path, row_ids: list[int]) -> None:
    """선택한 SQLite system row를 그대로 복사하고 ASE 조회 index를 재구성합니다.

    ``systems``의 원자·cell·tag·계산 결과 BLOB은 byte 단위로 그대로
    복사하고 JSON 필드 이름만 정규화합니다. 수백만 행인 원본 보조 테이블을 매번 전수 스캔하지 않도록
    ``species``와 key-value 조회 index만 복사된 canonical row에서 재생성합니다.
    """

    if len(set(row_ids)) != len(row_ids):
        raise ValueError(f"duplicate source row IDs requested for {source.name}")
    source_connection = _connect_read_only(source)
    target_connection = sqlite3.connect(target)
    try:
        target_connection.execute("PRAGMA foreign_keys=OFF")
        schema_rows = source_connection.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'
            ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'index' THEN 1 ELSE 2 END,
                     name
            """
        ).fetchall()
        table_sql = [sql for kind, _name, sql in schema_rows if kind == "table"]
        index_sql = [sql for kind, _name, sql in schema_rows if kind == "index"]
        for statement in table_sql:
            target_connection.execute(statement)

        placeholders = ",".join("?" for _ in row_ids)
        system_columns = [
            row[1]
            for row in source_connection.execute("PRAGMA table_info(systems)")
        ]
        system_rows = source_connection.execute(
            f"SELECT * FROM systems WHERE id IN ({placeholders}) ORDER BY id", row_ids
        ).fetchall()
        if len(system_rows) != len(row_ids):
            raise RuntimeError(
                f"{source.name} contains {len(system_rows)} of {len(row_ids)} requested rows"
            )
        metadata_index = system_columns.index("key_value_pairs")
        canonical_rows = []
        for system_row in system_rows:
            values = list(system_row)
            values[metadata_index] = json.dumps(
                canonicalize_reference_metadata(json.loads(values[metadata_index]))
            )
            canonical_rows.append(tuple(values))
        system_rows = canonical_rows
        target_connection.executemany(
            f"INSERT INTO systems ({','.join(system_columns)}) "
            f"VALUES ({','.join('?' for _ in system_columns)})",
            system_rows,
        )

        id_index = system_columns.index("id")
        numbers_index = system_columns.index("numbers")
        metadata_index = system_columns.index("key_value_pairs")
        species_rows: list[tuple[int, int, int]] = []
        key_rows: list[tuple[str, int]] = []
        text_rows: list[tuple[str, str, int]] = []
        number_rows: list[tuple[str, float, int]] = []
        for system_row in system_rows:
            row_id = int(system_row[id_index])
            atomic_numbers = np.frombuffer(system_row[numbers_index], dtype=np.int32)
            species_rows.extend(
                (int(atomic_number), int(n_atoms), row_id)
                for atomic_number, n_atoms in Counter(atomic_numbers.tolist()).items()
            )
            metadata = json.loads(system_row[metadata_index])
            for key, value in metadata.items():
                key_rows.append((str(key), row_id))
                if isinstance(value, real_numbers.Real):
                    number_rows.append((str(key), float(value), row_id))
                elif isinstance(value, str):
                    text_rows.append((str(key), value, row_id))
                else:
                    raise TypeError(
                        f"unsupported ASE key-value type in {source.name} row {row_id}: "
                        f"{key}={type(value).__name__}"
                    )
        target_connection.executemany(
            "INSERT INTO species (Z, n, id) VALUES (?, ?, ?)", species_rows
        )
        target_connection.executemany(
            "INSERT INTO keys (key, id) VALUES (?, ?)", key_rows
        )
        target_connection.executemany(
            "INSERT INTO text_key_values (key, value, id) VALUES (?, ?, ?)", text_rows
        )
        target_connection.executemany(
            "INSERT INTO number_key_values (key, value, id) VALUES (?, ?, ?)",
            number_rows,
        )
        information_rows = source_connection.execute(
            "SELECT name, value FROM information"
        ).fetchall()
        target_connection.executemany(
            "INSERT INTO information (name, value) VALUES (?, ?)", information_rows
        )
        for statement in index_sql:
            target_connection.execute(statement)
        target_connection.execute(
            "INSERT OR REPLACE INTO sqlite_sequence(name, seq) VALUES('systems', ?)",
            (max(row_ids),),
        )
        target_connection.commit()

        observed_ids = [
            int(row[0])
            for row in target_connection.execute("SELECT id FROM systems ORDER BY id")
        ]
        if observed_ids != sorted(row_ids):
            raise RuntimeError(f"copied row IDs differ in {target.name}")
        quick_check = target_connection.execute("PRAGMA quick_check").fetchone()
        if quick_check != ("ok",):
            raise RuntimeError(f"SQLite quick_check failed for {target.name}")
    finally:
        source_connection.close()
        target_connection.close()


def _readme_text(seed: int, count: int) -> str:
    """처음 보는 사람도 표본의 의미를 알 수 있는 짧은 설명을 만듭니다."""

    return f"""# ARCAS reference test DB

`respect_DB`의 전체 계보에서 통합 검증용으로 추출한 소형 표본입니다.

- 표본 수: 각 구조 계층과 각 property 파일당 **{count}개**
- 난수 seed: `{seed}`
- 추출 단위: 서로 다른 `bulk_id` {count}개에서 surface 하나씩
- 계보: `Bulk → OrientedBulk → SlabUnit → adsorption/gamma Slab`
- `SlabUnit`, `slab_adsorption`, `slab_gamma`는 행마다 같은 `surface_id`
- SQLite 물리 BLOB은 재직렬화하지 않았으므로 원본 row ID, 원자 순서, cell, PBC,
  tag, energy가 그대로 보존됨; metadata 필드 이름은 정식 용어로 정규화함
- `sample_manifest.parquet`와 `sample_manifest.json`에 원본 row ID와 선택 순서 기록

주의: `oriented_bulk_lemat.db`는 legacy `prim_plane`을 ARCAS 용어에 대응시킨
참고 DB이며, 현재 ARCAS canonicalization 결과와 완전히 같다는 뜻은 아닙니다.
"""


def build_reference_test_db(
    source: Path = DEFAULT_SOURCE,
    output: Path = DEFAULT_OUTPUT,
    *,
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """계보가 연결된 test DB 전체를 만들고 선택 manifest를 반환합니다."""

    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    required = [resolve_reference_database_path(source, name) for name in DATABASE_FILES]
    required.extend(source / name for name in PARQUET_FILES)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing reference files: {missing}")
    output.mkdir(parents=True, exist_ok=True)
    planned_names = set(DATABASE_FILES + PARQUET_FILES) | {
        "sample_manifest.parquet",
        "sample_manifest.json",
        "selection.json",
        "README.md",
    }
    collisions = sorted(name for name in planned_names if (output / name).exists())
    if collisions:
        raise FileExistsError(
            f"output already contains managed files; refusing to overwrite: {collisions}"
        )

    selected = _choose_surface_rows(source, count=count, seed=seed)
    _add_parent_row_ids(source, selected)
    surface_ids = [row["surface_id"] for row in selected]

    database_row_ids = {
        "bulk_lemat.db": [row["bulk_source_row_id"] for row in selected],
        "oriented_bulk_lemat.db": [
            row["oriented_bulk_source_row_id"] for row in selected
        ],
        "slab_unit_v4.db": [
            row["slab_unit_source_row_id"] for row in selected
        ],
        "slab_adsorption_v6.db": [
            row["slab_adsorption_source_row_id"] for row in selected
        ],
        "slab_gamma_v4.db": [row["slab_gamma_source_row_id"] for row in selected],
    }

    staging = Path(tempfile.mkdtemp(dir=output, prefix=".build_reference_test_db."))
    try:
        for filename, row_ids in database_row_ids.items():
            print(f"[sqlite] {filename}: {len(row_ids)} rows", flush=True)
            _copy_sqlite_rows(
                resolve_reference_database_path(source, filename),
                staging / filename,
                row_ids,
            )

        parquet_tables = {}
        for filename in PARQUET_FILES:
            print(f"[parquet] {filename}: filter {len(surface_ids)} surfaces", flush=True)
            parquet_tables[filename] = _filtered_parquet_table(
                source / filename, surface_ids
            )

        import pyarrow as pa
        import pyarrow.parquet as pq

        manifest_table = pa.Table.from_pylist(selected)
        pq.write_table(manifest_table, staging / "sample_manifest.parquet", compression="zstd")
        (staging / "sample_manifest.json").write_text(
            json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        selection = {
            "source": str(source),
            "count_per_layer": count,
            "seed": seed,
            "schema_version": 2,
            "strategy": "uniform random SlabUnit rows; one surface per distinct bulk_id",
            "surface_ids": surface_ids,
            "files": {
                **{name: count for name in DATABASE_FILES},
                **{name: count for name in PARQUET_FILES},
            },
        }
        (staging / "selection.json").write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (staging / "README.md").write_text(
            _readme_text(seed, count), encoding="utf-8"
        )

        for filename, table in parquet_tables.items():
            pq.write_table(table, staging / filename, compression="zstd")

        # 모든 산출물이 staging에서 완성되고 검증된 뒤에만 최종 이름으로 이동합니다.
        for filename in sorted(planned_names):
            staged = staging / filename
            if not staged.is_file():
                raise RuntimeError(f"staging output is missing {filename}")
            os.replace(staged, output / filename)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    print(f"[done] {count} complete lineages -> {output}", flush=True)
    return selected


def main() -> None:
    """명령행 옵션으로 reproducible reference test DB를 생성합니다."""

    options = _arguments()
    build_reference_test_db(
        options.source,
        options.output,
        count=options.count,
        seed=options.seed,
    )


if __name__ == "__main__":
    main()
