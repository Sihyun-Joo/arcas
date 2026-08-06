#!/usr/bin/env python3
"""DB_v5 PrimitivePlane에서 만든 slab과 현재 ARCAS 결과를 표본 비교한다.

이 검증은 energy 계산을 하지 않는 CPU-only 구조 검증이다. ``tag``는 원자 기하에
영향을 주지 않으므로 계산하지 않는다.

비교 단계
---------
1. exact: 원자 순서까지 포함한 cell/원소/좌표가 tolerance 안에서 같은가.
2. material: vacuum c-vector 표현은 무시하고, 면내 PBC·전역 평행이동·원자 순서
   차이를 허용했을 때 유한 slab의 모든 원자가 같은가.
3. periodic cell: material 비교에 더해 전체 periodic cell도 같은가.

gamma는 DB_v5가 ``ceil(10 / |c|)``, 현재 ARCAS가 ``ceil(10 / c_z)``를
사용한다. 따라서 repeat가 달라진 사례는 구현 오류가 아니라 규칙 변경의 실제
영향으로 별도 분류한다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import ase
import numpy as np
import scipy
from ase import Atoms
from scipy.optimize import linear_sum_assignment

from arcas.structures.builders import (
    SlabBuildConfig,
    canonical_surface_frame_rotation,
)
from arcas.structures.primitive_plane import PrimitivePlane


DB_ROOT = Path(
    "/home/users/sihyun/03_GEN/17_DB_reconsturction/07_DB_v5/01_structure"
)
PACKAGE_ROOT = Path("/home/users/sihyun/03_GEN/18_ARCAS_package")
TERM_DB = DB_ROOT / "prim_plane_terminated_v4.db"
ADS_DB = DB_ROOT / "slab_adsorption_v6.db"
GAMMA_DB = DB_ROOT / "slab_gamma_v4.db"

EXACT_TOL_A = 1.0e-10
CELL_TOL_A = 1.0e-7
POSITION_TOL_A = 1.0e-7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--db-root", type=Path, default=DB_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def connect_readonly(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def pbc_from_mask(mask: int) -> list[bool]:
    return [bool(mask & 1), bool(mask & 2), bool(mask & 4)]


def read_atoms(connection: sqlite3.Connection, row_id: int) -> tuple[Atoms, dict[str, Any]]:
    row = connection.execute(
        "SELECT numbers, positions, cell, pbc, key_value_pairs "
        "FROM systems WHERE id=?",
        (int(row_id),),
    ).fetchone()
    if row is None:
        raise KeyError(f"systems.id={row_id} does not exist")
    numbers_blob, positions_blob, cell_blob, pbc_mask, key_value_pairs = row
    numbers = np.frombuffer(numbers_blob, dtype=np.int32).copy()
    positions = np.frombuffer(positions_blob, dtype=np.float64).reshape(-1, 3).copy()
    cell = np.frombuffer(cell_blob, dtype=np.float64).reshape(3, 3).copy()
    atoms = Atoms(
        numbers=numbers,
        positions=positions,
        cell=cell,
        pbc=pbc_from_mask(int(pbc_mask)),
    )
    return atoms, json.loads(key_value_pairs or "{}")


def canonical_material(atoms: Atoms):
    rotation = canonical_surface_frame_rotation(atoms.cell.array)
    cell = (rotation @ atoms.cell.array.T).T
    positions = (rotation @ atoms.positions.T).T
    ab = cell[:2, :2]
    if abs(float(np.linalg.det(ab))) < 1.0e-12:
        raise ValueError("degenerate in-plane surface cell")
    uv = positions[:, :2] @ np.linalg.inv(ab)
    uv -= np.floor(uv)
    z = positions[:, 2]
    depth = float(z.max()) - z
    return atoms.numbers.copy(), uv, depth, cell


def ordered_mapping_residual(
    reference: Atoms,
    candidate: Atoms,
) -> float:
    ref_n, ref_uv, ref_depth, ref_cell = canonical_material(reference)
    cand_n, cand_uv, cand_depth, _ = canonical_material(candidate)
    if not np.array_equal(ref_n, cand_n):
        return float("inf")
    translation = ref_uv[0] - cand_uv[0]
    duv = cand_uv + translation - ref_uv
    duv -= np.round(duv)
    dxy = duv @ ref_cell[:2, :2]
    dd = cand_depth - ref_depth
    return float(np.sqrt(np.sum(dxy * dxy, axis=1) + dd * dd).max(initial=0.0))


def permutation_mapping_residual(
    reference: Atoms,
    candidate: Atoms,
) -> float:
    ref_n, ref_uv, ref_depth, ref_cell = canonical_material(reference)
    cand_n, cand_uv, cand_depth, _ = canonical_material(candidate)
    if len(ref_n) != len(cand_n) or not np.array_equal(
        np.sort(ref_n), np.sort(cand_n)
    ):
        return float("inf")

    species = np.unique(ref_n)
    anchor_number = min(species, key=lambda number: int(np.sum(ref_n == number)))
    candidate_anchor = int(np.flatnonzero(cand_n == anchor_number)[0])
    best = float("inf")
    for reference_anchor in np.flatnonzero(ref_n == anchor_number):
        translation = ref_uv[reference_anchor] - cand_uv[candidate_anchor]
        worst = 0.0
        for number in species:
            ref_indices = np.flatnonzero(ref_n == number)
            cand_indices = np.flatnonzero(cand_n == number)
            duv = (
                cand_uv[cand_indices, None, :]
                + translation
                - ref_uv[None, ref_indices, :]
            )
            duv -= np.round(duv)
            dxy = duv @ ref_cell[:2, :2]
            dd = (
                cand_depth[cand_indices, None]
                - ref_depth[None, ref_indices]
            )
            distances = np.sqrt(np.sum(dxy * dxy, axis=2) + dd * dd)
            rows, columns = linear_sum_assignment(distances)
            worst = max(
                worst,
                float(distances[rows, columns].max(initial=0.0)),
            )
            if worst >= best:
                break
        best = min(best, worst)
        if best <= POSITION_TOL_A:
            break
    return best


def physical_comparison(
    reference: Atoms,
    candidate: Atoms,
) -> dict[str, Any]:
    same_count = len(reference) == len(candidate)
    same_composition = same_count and np.array_equal(
        np.sort(reference.numbers), np.sort(candidate.numbers)
    )

    _, _, _, ref_cell = canonical_material(reference)
    _, _, _, cand_cell = canonical_material(candidate)
    ref_gram = ref_cell[:2] @ ref_cell[:2].T
    cand_gram = cand_cell[:2] @ cand_cell[:2].T
    surface_cell_error = float(np.max(np.abs(ref_gram - cand_gram)))
    full_cell_error = float(np.max(np.abs(ref_cell - cand_cell)))

    same_order = same_count and np.array_equal(reference.numbers, candidate.numbers)
    direct_position_error = (
        float(np.max(np.abs(reference.positions - candidate.positions)))
        if same_order
        else float("inf")
    )
    exact = bool(
        same_order
        and full_cell_error <= EXACT_TOL_A
        and direct_position_error <= EXACT_TOL_A
        and np.array_equal(reference.pbc, candidate.pbc)
    )

    mapping_error = float("inf")
    if same_composition and surface_cell_error <= CELL_TOL_A:
        mapping_error = ordered_mapping_residual(reference, candidate)
        if mapping_error > POSITION_TOL_A:
            mapping_error = permutation_mapping_residual(reference, candidate)

    material_equivalent = bool(
        same_composition
        and surface_cell_error <= CELL_TOL_A
        and mapping_error <= POSITION_TOL_A
    )
    periodic_cell_equivalent = bool(
        material_equivalent and full_cell_error <= CELL_TOL_A
    )

    ref_normal_height = float(ref_cell[2, 2])
    cand_normal_height = float(cand_cell[2, 2])
    ref_z = canonical_material(reference)[2]
    cand_z = canonical_material(candidate)[2]
    ref_thickness = float(ref_z.max(initial=0.0))
    cand_thickness = float(cand_z.max(initial=0.0))

    return {
        "same_atom_count": same_count,
        "same_composition": same_composition,
        "exact": exact,
        "material_equivalent": material_equivalent,
        "periodic_cell_equivalent": periodic_cell_equivalent,
        "direct_position_error_A": direct_position_error,
        "mapping_error_A": mapping_error,
        "surface_cell_gram_error_A2": surface_cell_error,
        "full_cell_error_A": full_cell_error,
        "reference_material_thickness_A": ref_thickness,
        "current_material_thickness_A": cand_thickness,
        "reference_normal_cell_height_A": ref_normal_height,
        "current_normal_cell_height_A": cand_normal_height,
        "reference_vacuum_normal_A": ref_normal_height - ref_thickness,
        "current_vacuum_normal_A": cand_normal_height - cand_thickness,
    }


def prefixed(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write an empty result table")
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def count_true(rows: list[dict[str, Any]], key: str) -> int:
    return sum(bool(row.get(key, False)) for row in rows)


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace, elapsed_s: float):
    successful = [row for row in rows if not row["error"]]
    gamma_same_repeat = [
        row for row in successful if row["gamma_repeat_same"]
    ]
    gamma_changed_repeat = [
        row for row in successful if not row["gamma_repeat_same"]
    ]
    return {
        "status": "completed" if len(successful) == len(rows) else "completed_with_errors",
        "sample": {
            "requested": args.n_samples,
            "completed": len(rows),
            "successful": len(successful),
            "seed": args.seed,
            "method": "numpy.default_rng(seed).choice(all DB row IDs, replace=False), then sort",
            "population": rows[0]["population"] if rows else None,
        },
        "tolerances": {
            "exact_A": EXACT_TOL_A,
            "cell_A": CELL_TOL_A,
            "position_A": POSITION_TOL_A,
        },
        "adsorption": {
            "exact": count_true(successful, "ads_exact"),
            "material_equivalent": count_true(successful, "ads_material_equivalent"),
            "periodic_cell_equivalent": count_true(
                successful, "ads_periodic_cell_equivalent"
            ),
            "repeat_same": count_true(successful, "ads_repeat_same"),
        },
        "gamma": {
            "exact": count_true(successful, "gamma_exact"),
            "material_equivalent": count_true(
                successful, "gamma_material_equivalent"
            ),
            "periodic_cell_equivalent": count_true(
                successful, "gamma_periodic_cell_equivalent"
            ),
            "repeat_same": len(gamma_same_repeat),
            "repeat_changed": len(gamma_changed_repeat),
            "same_repeat_material_equivalent": count_true(
                gamma_same_repeat, "gamma_material_equivalent"
            ),
            "changed_repeat_material_equivalent": count_true(
                gamma_changed_repeat, "gamma_material_equivalent"
            ),
            "legacy_norm_rule_reproduced": count_true(
                successful, "gamma_db_matches_legacy_norm_rule"
            ),
            "current_cz_rule_reproduced": count_true(
                successful, "gamma_current_matches_cz_rule"
            ),
        },
        "identity": {
            "surface_id_match_all_three_dbs": count_true(
                successful, "surface_id_match_all_three_dbs"
            )
        },
        "errors": len(rows) - len(successful),
        "elapsed_seconds": elapsed_s,
    }


def render_readme(summary: dict[str, Any]) -> str:
    sample = summary["sample"]
    ads = summary["adsorption"]
    gamma = summary["gamma"]
    successful = sample["successful"]
    return f"""# DB_v5 PrimitivePlane → Slab 1,000-sample 비교

## 결론

- 실행 상태: **{summary['status']}** (성공 {successful:,}/{sample['completed']:,}, 오류 {summary['errors']:,})
- adsorption: 유한 slab 물질 구조 {ads['material_equivalent']:,}/{successful:,}, 전체 periodic cell {ads['periodic_cell_equivalent']:,}/{successful:,}, 원자 순서까지 exact {ads['exact']:,}/{successful:,} 일치.
- gamma: 유한 slab 물질 구조 {gamma['material_equivalent']:,}/{successful:,}, 전체 periodic cell {gamma['periodic_cell_equivalent']:,}/{successful:,}, 원자 순서까지 exact {gamma['exact']:,}/{successful:,} 일치.
- gamma repeat가 같은 사례: {gamma['repeat_same']:,}/{successful:,}; 이 중 물질 구조 일치 {gamma['same_repeat_material_equivalent']:,}/{gamma['repeat_same']:,}.
- gamma repeat가 바뀐 사례: {gamma['repeat_changed']:,}/{successful:,}; 이 중 물질 구조 일치 {gamma['changed_repeat_material_equivalent']:,}/{gamma['repeat_changed']:,}.

## 해석 기준

`material_equivalent`는 vacuum용 c-vector의 면내 성분과 원자 배열 순서를 무시하고,
surface 면내 PBC, 전역 면내 평행이동, 원소별 전체 원자 매칭을 검사합니다. 허용 오차는
원자 위치 {POSITION_TOL_A:.0e} Å, cell {CELL_TOL_A:.0e} Å입니다.

`periodic_cell_equivalent`는 위 조건에 전체 c-vector까지 같아야 합니다. 따라서 같은 유한
slab이라도 DB_v5 gamma의 기울어진 vacuum c와 현재 ARCAS의 순수 +z vacuum c는 여기서
다르다고 판정될 수 있습니다.

gamma의 핵심 차이는 다음과 같습니다.

- DB_v5 `slab_gamma_v4`: `nz = ceil(10 Å / |c|)`
- 현재 ARCAS: `nz = ceil(10 Å / c_z)`

repeat가 달라진 경우에는 같은 부모 surface/termination에서 출발했더라도 **유한 slab의
원자 수와 법선 두께가 달라지므로 물리적으로 동일한 finite slab은 아닙니다.** 이는 검증
실패가 아니라 현재 코드에 명시된 규칙 변경의 관측 결과입니다.

## 표본과 실행

- 모집단: {sample['population']:,}개 DB row
- 표본: {sample['completed']:,}개, 비복원 무작위
- seed: `{sample['seed']}`
- 방법: `{sample['method']}`
- GPU/에너지 계산: 사용하지 않음 (CPU 구조 연산만 수행)
- 실행 시간: {summary['elapsed_seconds']:.1f}초

## 파일

- `comparison_results.csv`: 1,000개 전체 상세 결과
- `comparison_results.parquet`: 위 표의 parquet 사본(후처리 단계에서 생성)
- `sample_manifest.csv` / `.parquet`: 재현용 표본 row ID
- `summary.json`: 집계 결과
- `run_config.json`: 입력 경로, 환경, source checksum
- `compare_dbv5_slabs.py`: 실행 당시 스크립트 사본
- `run.log`: 표준 출력 로그
"""


def main() -> int:
    args = parse_args()
    if args.n_samples <= 0:
        raise ValueError("--n-samples must be positive")
    db_paths = {
        "term": args.db_root / TERM_DB.name,
        "ads": args.db_root / ADS_DB.name,
        "gamma": args.db_root / GAMMA_DB.name,
    }
    for path in db_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")

    started = time.time()
    connections = {name: connect_readonly(path) for name, path in db_paths.items()}
    populations = {
        name: int(connection.execute("SELECT count(*) FROM systems").fetchone()[0])
        for name, connection in connections.items()
    }
    if len(set(populations.values())) != 1:
        raise ValueError(f"DB row counts differ: {populations}")
    population = populations["term"]
    if args.n_samples > population:
        raise ValueError("sample size exceeds DB population")

    rng = np.random.default_rng(args.seed)
    sample_ids = np.sort(
        rng.choice(np.arange(1, population + 1), size=args.n_samples, replace=False)
    )
    config = SlabBuildConfig.from_yaml()

    rows: list[dict[str, Any]] = []
    try:
        for sample_index, row_id in enumerate(sample_ids, start=1):
            result: dict[str, Any] = {
                "sample_index": sample_index,
                "row_id": int(row_id),
                "population": population,
                "seed": args.seed,
                "error": "",
            }
            try:
                term, term_kvp = read_atoms(connections["term"], int(row_id))
                db_ads, ads_kvp = read_atoms(connections["ads"], int(row_id))
                db_gamma, gamma_kvp = read_atoms(connections["gamma"], int(row_id))
                surface_ids = (
                    term_kvp.get("surface_id"),
                    ads_kvp.get("surface_id"),
                    gamma_kvp.get("surface_id"),
                )
                surface_id = str(surface_ids[0])

                primitive = PrimitivePlane(
                    term,
                    surface_id=surface_id,
                    bulk_id=str(term_kvp.get("bulk_id")),
                    check=True,
                )
                current_ads = primitive.build_slab(
                    "adsorption", config=config, tag_surface=False
                )
                current_gamma = primitive.build_slab(
                    "gamma", config=config, tag_surface=False
                )
                ads_atoms = current_ads.to_atoms(copy=False)
                gamma_atoms = current_gamma.to_atoms(copy=False)

                c = term.cell.array[2]
                c_norm = float(np.linalg.norm(c))
                c_z = float(abs(c[2]))
                tilt_deg = float(math.degrees(math.acos(np.clip(c_z / c_norm, 0, 1))))
                expected_legacy_gamma_nz = max(
                    1, int(math.ceil(config.min_thickness_A / c_norm))
                )
                expected_current_gamma_nz = max(
                    1, int(math.ceil(config.min_thickness_A / c_z))
                )
                db_gamma_nz = len(db_gamma) // len(term)
                db_ads_repeat_product = len(db_ads) // len(term)
                ads_repeat = tuple(int(value) for value in current_ads.repeat)
                gamma_repeat = tuple(int(value) for value in current_gamma.repeat)

                result.update(
                    {
                        "surface_id": surface_id,
                        "bulk_id": term_kvp.get("bulk_id"),
                        "miller": term_kvp.get("miller"),
                        "surface_id_match_all_three_dbs": len(set(surface_ids)) == 1,
                        "term_natoms": len(term),
                        "term_a_A": float(np.linalg.norm(term.cell.array[0])),
                        "term_b_A": float(np.linalg.norm(term.cell.array[1])),
                        "term_c_norm_A": c_norm,
                        "term_c_z_A": c_z,
                        "term_c_tilt_deg": tilt_deg,
                        "ads_current_nx": ads_repeat[0],
                        "ads_current_ny": ads_repeat[1],
                        "ads_current_nz": ads_repeat[2],
                        "ads_db_natoms": len(db_ads),
                        "ads_current_natoms": len(ads_atoms),
                        "ads_repeat_same": math.prod(ads_repeat)
                        == db_ads_repeat_product,
                        "gamma_db_nz": db_gamma_nz,
                        "gamma_current_nz": gamma_repeat[2],
                        "gamma_expected_legacy_norm_nz": expected_legacy_gamma_nz,
                        "gamma_expected_current_cz_nz": expected_current_gamma_nz,
                        "gamma_db_matches_legacy_norm_rule": db_gamma_nz
                        == expected_legacy_gamma_nz,
                        "gamma_current_matches_cz_rule": gamma_repeat[2]
                        == expected_current_gamma_nz,
                        "gamma_repeat_same": db_gamma_nz == gamma_repeat[2],
                        "gamma_db_natoms": len(db_gamma),
                        "gamma_current_natoms": len(gamma_atoms),
                    }
                )
                result.update(
                    prefixed(
                        physical_comparison(db_ads, ads_atoms),
                        "ads",
                    )
                )
                result.update(
                    prefixed(
                        physical_comparison(db_gamma, gamma_atoms),
                        "gamma",
                    )
                )
            except Exception as exc:  # 결과 표에 정확한 실패 원인을 남긴다.
                result["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(result)
            if sample_index == 1 or sample_index % 50 == 0:
                print(
                    f"[{sample_index:4d}/{args.n_samples}] row_id={int(row_id):,} "
                    f"errors={sum(bool(row['error']) for row in rows)}",
                    flush=True,
                )
    finally:
        for connection in connections.values():
            connection.close()

    elapsed_s = time.time() - started
    summary = summarize(rows, args, elapsed_s)
    manifest = [
        {
            "sample_index": row["sample_index"],
            "row_id": row["row_id"],
            "surface_id": row.get("surface_id", ""),
            "seed": args.seed,
            "population": population,
        }
        for row in rows
    ]
    write_csv(output_dir / "comparison_results.csv", rows)
    write_csv(output_dir / "sample_manifest.csv", manifest)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=json_safe) + "\n",
        encoding="utf-8",
    )
    source_files = {
        "builders.py": PACKAGE_ROOT / "src/arcas/structures/builders.py",
        "primitive_plane.py": PACKAGE_ROOT / "src/arcas/structures/primitive_plane.py",
        "slab.yaml": PACKAGE_ROOT / "configs/structures/slab.yaml",
        "comparison_script": Path(__file__).resolve(),
    }
    run_config = {
        "db_paths": {name: str(path) for name, path in db_paths.items()},
        "db_sizes_bytes": {name: path.stat().st_size for name, path in db_paths.items()},
        "sample_size": args.n_samples,
        "seed": args.seed,
        "slab_config": {
            "min_ab_A": config.min_ab_A,
            "min_thickness_A": config.min_thickness_A,
            "vacuum_A": config.vacuum_A,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "ase": ase.__version__,
            "scipy": scipy.__version__,
            "gpu_used": False,
        },
        "source_sha256": {name: sha256(path) for name, path in source_files.items()},
        "notes": {
            "surface_tagging": "disabled; geometry-only comparison",
            "energy_calculation": "not performed",
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=json_safe) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(render_readme(summary), encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), output_dir / "compare_dbv5_slabs.py")

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
