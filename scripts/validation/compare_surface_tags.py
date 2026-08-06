"""ARCAS top-height tagging을 기존 adsorption ASE DB tag와 대조한다."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.db import connect

from arcas.structures.tagging import SurfaceTaggingConfig, tag_surface_atoms


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260805)
    return parser.parse_args()


def _row_ids(database_path: Path) -> list[int]:
    """SQLite 원본을 read-only mode로 열어 실제 row ID를 읽는다."""

    uri = f"file:{database_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        return [int(row[0]) for row in connection.execute("SELECT id FROM systems")]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """500개 결정론적 sample을 대조하고 CSV/JSON/Markdown를 저장한다."""

    args = _arguments()
    source = args.database.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.sample_size < 1:
        raise ValueError("sample-size must be positive")

    all_ids = _row_ids(source)
    if args.sample_size > len(all_ids):
        raise ValueError(
            f"sample-size {args.sample_size} exceeds row count {len(all_ids)}"
        )
    sampled_ids = sorted(random.Random(args.seed).sample(all_ids, args.sample_size))

    output.mkdir(parents=True, exist_ok=False)
    config = SurfaceTaggingConfig.from_yaml()
    database = connect(source)
    records: list[dict[str, object]] = []
    for row_id in sampled_ids:
        row = database.get(id=row_id)
        atoms = row.toatoms()
        stored = np.asarray(atoms.get_tags(), dtype=int)
        generated_atoms, _ = tag_surface_atoms(
            atoms,
            purpose="adsorption",
            config=config,
        )
        generated = np.asarray(generated_atoms.get_tags(), dtype=int)
        differences = np.flatnonzero(stored != generated)
        z = np.asarray(atoms.positions[:, 2], dtype=float)
        records.append(
            {
                "row_id": row_id,
                "natoms": len(atoms),
                "stored_surface_atoms": int(np.count_nonzero(stored == 1)),
                "generated_surface_atoms": int(np.count_nonzero(generated == 1)),
                "different_atoms": int(len(differences)),
                "exact_match": bool(len(differences) == 0),
                "z_min_A": float(z.min()),
                "z_max_A": float(z.max()),
            }
        )

    exact = sum(bool(record["exact_match"]) for record in records)
    stored_zero = sum(int(record["stored_surface_atoms"]) == 0 for record in records)
    generated_zero = sum(
        int(record["generated_surface_atoms"]) == 0 for record in records
    )
    summary = {
        "source_database": str(source),
        "source_sha256": _sha256(source),
        "source_row_count": len(all_ids),
        "sample_size": args.sample_size,
        "sample_seed": args.seed,
        "sample_method": "sorted random sample without replacement from actual SQLite row IDs",
        "purpose": "adsorption",
        "strategy": config.strategy,
        "surface_height_A": config.surface_height_A,
        "tag_top": config.policy_for("adsorption").tag_top,
        "tag_bottom": config.policy_for("adsorption").tag_bottom,
        "exact_match_rows": exact,
        "mismatch_rows": args.sample_size - exact,
        "stored_all_zero_rows": stored_zero,
        "generated_all_zero_rows": generated_zero,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with (output / "sample_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    result = "PASS" if summary["mismatch_rows"] == 0 else "FAIL"
    report = f"""# Surface tagging DB regression

## Result: {result}

- Source: `{summary['source_database']}`
- Source SHA-256: `{summary['source_sha256']}`
- Source rows: {summary['source_row_count']}
- Sample: {summary['sample_size']} rows, seed {summary['sample_seed']}
- ARCAS rule: Cartesian top {summary['surface_height_A']} Å, top={summary['tag_top']}, bottom={summary['tag_bottom']}
- Exact matches: {summary['exact_match_rows']} / {summary['sample_size']}
- Mismatched rows: {summary['mismatch_rows']}
- Stored all-zero rows in sample: {summary['stored_all_zero_rows']}
- Generated all-zero rows in sample: {summary['generated_all_zero_rows']}

`sample_comparison.csv`에 500개 row의 원자 수, 기존/재생성 surface 원자 수와
원자 단위 불일치 수를 기록했다. 원본 DB는 read-only SQLite connection으로 row ID만
조회했고 변경하지 않았다.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
