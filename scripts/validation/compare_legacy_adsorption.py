#!/usr/bin/env python3
"""legacy adslab과 ARCAS의 site/단원자 배치를 DB 표본에서 빠르게 대조한다.

이 스크립트는 calculator나 GPU를 사용하지 않는 CPU-only 회귀 검사입니다. 두
구현의 난수 생성기가 다르므로 random site 좌표 자체를 맞추지 않습니다. 대신 같은
표면 원자에서 만들어지는 Delaunay 삼각형 영역, 중앙 cell 판정, 반환 개수를
확인합니다. 결정론적인 heuristic site와 단원자 배치는 좌표까지 직접 대조합니다.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.db import connect
from ase.geometry import wrap_positions
from scipy.spatial import Delaunay

from arcas.adsorbates import AdsorbateRepository
from arcas.adsorption import (
    AdsorptionConfig,
    Site,
    find_heuristic_sites,
    find_random_sites,
    place_adsorbate,
    solve_scaled_normal,
    validate_adsorbate_slab_geometry,
)
from arcas.adsorption.placement import _surface_unit_normal
from arcas.adsorption.sites import _tile_atoms_inplane
from arcas.structures import Slab, StructureConfig


DEFAULT_DATABASE = Path(
    "/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/respect_DB/"
    "slab_adsorption_v6.db"
)
DEFAULT_LEGACY_ROOT = Path(
    "/home/users/sihyun/03_GEN/06_AdslabPackage/adslab_v1"
)


def _arguments() -> argparse.Namespace:
    """명령행 입력을 읽어 검증 범위와 입출력 경로를 반환한다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260806)
    parser.add_argument(
        "--random-sites",
        type=int,
        default=None,
        help="생략하면 configs/adsorption/sampling.yaml 값을 사용합니다.",
    )
    parser.add_argument(
        "--adsorbate-id",
        type=int,
        default=0,
        help="단원자 배치 대조에 사용할 adsorbates.pkl ID입니다.",
    )
    return parser.parse_args()


def _load_legacy_module(legacy_root: Path) -> Any:
    """legacy 소스 디렉터리에서 원본 AdsorbateSlabConfig 모듈을 읽는다.

    legacy는 package-relative import가 아니라 ``from adsorbate import ...``를
    사용하므로 디렉터리를 ``sys.path`` 앞에 한 번 추가해야 합니다. 이 함수는 legacy
    파일을 수정하지 않습니다.
    """

    source = legacy_root.expanduser().resolve()
    module_path = source / "adsorbate_slab_config.py"
    if not module_path.is_file():
        raise FileNotFoundError(module_path)
    source_string = str(source)
    if source_string not in sys.path:
        sys.path.insert(0, source_string)
    import adsorbate_slab_config  # type: ignore[import-not-found]

    return adsorbate_slab_config


def _database_population(database: Path) -> tuple[int, int, int]:
    """read-only SQLite 연결로 row 수와 최소/최대 ID를 반환한다."""

    uri = f"file:{database.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        count, minimum, maximum = connection.execute(
            "SELECT COUNT(*), MIN(id), MAX(id) FROM systems"
        ).fetchone()
    return int(count), int(minimum), int(maximum)


def _sample_row_ids(database: Path, sample_size: int, seed: int) -> list[int]:
    """실제 DB row ID에서 복원 가능한 비복원 표본을 고른다."""

    count, minimum, maximum = _database_population(database)
    if sample_size < 1:
        raise ValueError("sample-size must be positive")
    if sample_size > count:
        raise ValueError(f"sample-size {sample_size} exceeds DB row count {count}")

    rng = np.random.default_rng(seed)
    if count == maximum - minimum + 1:
        population = np.arange(minimum, maximum + 1, dtype=np.int64)
    else:
        uri = f"file:{database.resolve()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            population = np.fromiter(
                (int(row[0]) for row in connection.execute("SELECT id FROM systems")),
                dtype=np.int64,
                count=count,
            )
    selected = rng.choice(population, size=sample_size, replace=False)
    return sorted(int(value) for value in selected)


def _legacy_object(legacy_class: type, atoms: Atoms, mode: str) -> Any:
    """대량 배치를 만드는 legacy 생성자를 우회해 site 함수만 호출할 객체를 만든다."""

    instance = object.__new__(legacy_class)
    instance.slab = SimpleNamespace(atoms=atoms)
    instance.mode = mode
    instance.z_random_range = (0.0, 0.0)
    instance.allow_overlap = False
    return instance


def _row_seed(base_seed: int, row_id: int, stream: int) -> int:
    """legacy 전역 RNG도 row 처리 순서와 무관하도록 uint32 child seed를 만든다."""

    sequence = np.random.SeedSequence([int(base_seed), int(row_id), int(stream)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _sorted_points(points: Iterable[Iterable[float]]) -> np.ndarray:
    """좌표 multiset 비교를 위해 x/y/z 사전순 배열을 만든다."""

    array = np.asarray(list(points), dtype=float).reshape((-1, 3))
    if len(array) == 0:
        return array
    order = np.lexsort((array[:, 2], array[:, 1], array[:, 0]))
    return array[order]


def _triangle_domain(
    atoms: Atoms,
    tile: Callable[[Atoms], Atoms],
) -> np.ndarray:
    """타일링 함수가 만드는 중앙-cell Delaunay 삼각형의 정규화 좌표를 반환한다."""

    tiled = tile(atoms)
    surface_indices = np.flatnonzero(tiled.get_tags() == 1)
    surface_positions = tiled.positions[surface_indices]
    simplices = Delaunay(surface_positions[:, :2]).simplices
    central = [
        triangle
        for triangle in simplices
        if np.any(surface_indices[triangle] < len(atoms))
    ]

    canonical: list[np.ndarray] = []
    for triangle in central:
        vertices = np.asarray(surface_positions[triangle], dtype=float)
        vertex_order = np.lexsort(
            (vertices[:, 2], vertices[:, 1], vertices[:, 0])
        )
        canonical.append(vertices[vertex_order].reshape(-1))
    if not canonical:
        return np.empty((0, 9), dtype=float)
    triangles = np.asarray(canonical, dtype=float)
    triangle_order = np.lexsort(tuple(triangles[:, column] for column in range(8, -1, -1)))
    return triangles[triangle_order]


def _inside_central_cell(
    points: np.ndarray,
    atoms: Atoms,
    config: AdsorptionConfig,
) -> bool:
    """site 좌표가 xy 중앙 cell 안에 있는지 ARCAS YAML tolerance로 확인한다."""

    if len(points) == 0:
        return True
    wrapped = wrap_positions(
        points,
        atoms.cell,
        pbc=(True, True, False),
        eps=config.sites.wrap_epsilon_frac,
    )
    return bool(
        np.allclose(
            points,
            wrapped,
            rtol=0.0,
            atol=config.sites.central_cell_tolerance_A,
        )
    )


def _minimum_clearance(atoms: Atoms, slab_atom_count: int) -> float:
    """결합 구조에서 adsorbate-slab 최소 covalent-radius 여유를 계산한다."""

    slab_indices = np.arange(slab_atom_count, dtype=int)
    slab_radii = covalent_radii[atoms.numbers[:slab_atom_count]]
    margins: list[float] = []
    for adsorbate_index in range(slab_atom_count, len(atoms)):
        distances = atoms.get_distances(adsorbate_index, slab_indices, mic=True)
        margins.extend(
            (
                distances
                - slab_radii
                - covalent_radii[int(atoms.numbers[adsorbate_index])]
            ).tolist()
        )
    return float(min(margins))


def _make_slab(
    row: Any,
    atoms: Atoms,
    structure_config: StructureConfig,
) -> Slab:
    """ASE DB row를 검증용 ARCAS Slab으로 감싼다."""

    keys = row.key_value_pairs
    repeat = (
        int(keys.get("xy_tile_nx", 1)),
        int(keys.get("xy_tile_ny", 1)),
        int(keys.get("z_tile_nz", 1)),
    )
    return Slab(
        atoms,
        purpose="adsorption",
        surface_id=keys.get("surface_id"),
        repeat=repeat,
        vacuum_A=structure_config.slab.vacuum_A,
        metadata=keys,
        structure_config=structure_config,
    )


def _compare_row(
    row: Any,
    *,
    legacy_module: Any,
    adsorption_config: AdsorptionConfig,
    structure_config: StructureConfig,
    adsorbate: Any,
    random_sites: int,
    base_seed: int,
) -> dict[str, Any]:
    """DB row 하나에서 site 영역과 단원자 placement를 대조한다."""

    atoms = row.toatoms()
    slab = _make_slab(row, atoms, structure_config)
    record: dict[str, Any] = {
        "row_id": int(row.id),
        "surface_id": row.key_value_pairs.get("surface_id"),
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "surface_atoms": int(np.count_nonzero(atoms.get_tags() == 1)),
        "heuristic_legacy_count": None,
        "heuristic_arcas_count": None,
        "heuristic_max_error_A": None,
        "heuristic_exact": False,
        "triangle_legacy_count": None,
        "triangle_arcas_count": None,
        "triangle_max_error_A": None,
        "triangle_domain_match": False,
        "random_legacy_count": None,
        "random_arcas_count": None,
        "random_legacy_inside": False,
        "random_arcas_inside": False,
        "placement_max_error_A": None,
        "placement_tags_match": False,
        "placement_physical_match": False,
        "placement_classification": None,
        "legacy_top_margin_A": None,
        "arcas_top_margin_A": None,
        "legacy_clearance_A": None,
        "arcas_validation_passed": False,
        "arcas_validation_error": None,
        "legacy_final_pbc": None,
        "arcas_final_pbc": None,
        "arcas_clearance_A": None,
        "error_type": None,
        "error_message": None,
    }

    try:
        heuristic_seed = _row_seed(base_seed, row.id, 0)
        legacy_heuristic = _legacy_object(
            legacy_module.AdsorbateSlabConfig,
            atoms,
            "heuristic",
        )
        np.random.seed(heuristic_seed)
        legacy_sites = _sorted_points(
            legacy_heuristic.get_binding_sites(random_sites)
        )
        arcas_site_objects = find_heuristic_sites(
            slab,
            config=adsorption_config.sites,
        )
        arcas_sites = _sorted_points(site.xyz for site in arcas_site_objects)
        record["heuristic_legacy_count"] = len(legacy_sites)
        record["heuristic_arcas_count"] = len(arcas_sites)
        if legacy_sites.shape == arcas_sites.shape:
            heuristic_error = float(
                np.max(np.abs(legacy_sites - arcas_sites), initial=0.0)
            )
            record["heuristic_max_error_A"] = heuristic_error
            record["heuristic_exact"] = bool(
                np.array_equal(legacy_sites, arcas_sites)
            )

        legacy_triangles = _triangle_domain(
            atoms,
            legacy_module.custom_tile_atoms,
        )
        arcas_triangles = _triangle_domain(
            atoms,
            lambda value: _tile_atoms_inplane(value, adsorption_config.sites),
        )
        record["triangle_legacy_count"] = len(legacy_triangles)
        record["triangle_arcas_count"] = len(arcas_triangles)
        if legacy_triangles.shape == arcas_triangles.shape:
            triangle_error = float(
                np.max(np.abs(legacy_triangles - arcas_triangles), initial=0.0)
            )
            record["triangle_max_error_A"] = triangle_error
            record["triangle_domain_match"] = bool(
                triangle_error
                <= adsorption_config.sites.coordinate_match_tolerance_A
            )

        random_seed = _row_seed(base_seed, row.id, 1)
        legacy_random = _legacy_object(
            legacy_module.AdsorbateSlabConfig,
            atoms,
            "random_site_heuristic_placement",
        )
        np.random.seed(random_seed)
        legacy_random_sites = np.asarray(
            legacy_random.get_binding_sites(random_sites),
            dtype=float,
        ).reshape((-1, 3))
        arcas_random_objects = find_random_sites(
            slab,
            random_sites,
            np.random.default_rng(random_seed),
            config=adsorption_config.sites,
        )
        arcas_random_sites = np.asarray(
            [site.xyz for site in arcas_random_objects],
            dtype=float,
        ).reshape((-1, 3))
        record["random_legacy_count"] = len(legacy_random_sites)
        record["random_arcas_count"] = len(arcas_random_sites)
        record["random_legacy_inside"] = _inside_central_cell(
            legacy_random_sites,
            atoms,
            adsorption_config,
        )
        record["random_arcas_inside"] = _inside_central_cell(
            arcas_random_sites,
            atoms,
            adsorption_config,
        )

        if not arcas_site_objects:
            raise ValueError("heuristic site finder returned no site for placement")
        placement_site = arcas_site_objects[0]
        legacy_adsorbate = SimpleNamespace(
            atoms=adsorbate.to_atoms(),
            binding_indices=list(adsorbate.binding_indices),
        )
        placement_seed = _row_seed(base_seed, row.id, 2)
        np.random.seed(placement_seed)
        legacy_placed, _angles, _z_random = (
            legacy_heuristic.place_adsorbate_on_site(
                legacy_adsorbate,
                np.asarray(placement_site.xyz, dtype=float),
                adsorption_config.placement.interstitial_gap_A,
            )
        )
        # 단원자 adsorbate는 회전과 anchor 선택이 좌표를 바꾸지 않습니다. 따라서
        # validate gate가 구조 객체 생성을 거부하더라도 collision 결과 자체를 legacy와
        # 대조할 수 있도록 동일한 ARCAS solver로 candidate 좌표를 먼저 계산합니다.
        arcas_adsorbate = adsorbate.to_atoms()
        site_xyz = np.asarray(placement_site.xyz, dtype=float)
        arcas_adsorbate.translate(site_xyz - arcas_adsorbate.positions[0])
        unit_normal, _normal_was_flipped = _surface_unit_normal(
            atoms,
            adsorption_config.placement,
        )
        collision = solve_scaled_normal(
            arcas_adsorbate,
            atoms,
            site_xyz,
            unit_normal,
            config=adsorption_config.placement,
        )
        arcas_adsorbate.translate(collision.scaled_normal_A * unit_normal)
        arcas_atoms = atoms + arcas_adsorbate
        arcas_atoms.set_cell(atoms.cell, scale_atoms=False)
        arcas_atoms.set_pbc(atoms.pbc)
        arcas_atoms.set_tags(
            np.concatenate(
                [atoms.get_tags(), np.full(len(arcas_adsorbate), 2, dtype=int)]
            )
        )
        placement_error = float(
            np.max(np.abs(legacy_placed.positions - arcas_atoms.positions))
        )
        tag_match = bool(
            np.array_equal(legacy_placed.get_tags(), arcas_atoms.get_tags())
        )
        record["placement_max_error_A"] = placement_error
        record["placement_tags_match"] = tag_match
        record["placement_physical_match"] = bool(
            np.array_equal(legacy_placed.numbers, arcas_atoms.numbers)
            and np.array_equal(legacy_placed.cell.array, arcas_atoms.cell.array)
            and tag_match
            and placement_error
            <= adsorption_config.placement.geometry_tolerance_A
        )
        slab_top_z = float(atoms.positions[:, 2].max())
        legacy_top_margin = float(
            legacy_placed.positions[len(atoms) :, 2].min() - slab_top_z
        )
        arcas_top_margin = float(
            arcas_atoms.positions[len(atoms) :, 2].min() - slab_top_z
        )
        record["legacy_top_margin_A"] = legacy_top_margin
        record["arcas_top_margin_A"] = arcas_top_margin
        record["legacy_clearance_A"] = _minimum_clearance(
            legacy_placed,
            len(atoms),
        )
        record["legacy_final_pbc"] = "".join(
            "T" if value else "F" for value in legacy_placed.pbc
        )
        record["arcas_final_pbc"] = "".join(
            "T" if value else "F" for value in arcas_atoms.pbc
        )
        record["arcas_clearance_A"] = float(
            _minimum_clearance(arcas_atoms, len(atoms))
        )
        raw_match = bool(record["placement_physical_match"])
        above_top = bool(
            arcas_top_margin
            > adsorption_config.placement.geometry_tolerance_A
        )
        if raw_match and above_top:
            classification = "legacy_equivalent"
        elif raw_match:
            classification = "top_gate_rejection"
        elif above_top:
            classification = "collision_z_pbc_correction"
        else:
            classification = "negative_root_clamp_and_top_gate_rejection"

        try:
            arcas_placed = place_adsorbate(
                slab,
                adsorbate,
                Site(
                    xyz=placement_site.xyz,
                    mode="heuristic",
                    site_type=placement_site.site_type,
                ),
                np.random.default_rng(placement_seed),
                base_seed=base_seed,
                configuration_seed=placement_seed,
                config=adsorption_config.placement,
            )
            validate_adsorbate_slab_geometry(
                arcas_placed,
                placement_config=adsorption_config.placement,
                validation_config=adsorption_config.validation,
            )
        except ValueError as exc:
            record["arcas_validation_error"] = str(exc)
            if above_top:
                classification = "unexpected_validation_rejection"
        else:
            record["arcas_validation_passed"] = True
            if not above_top:
                classification = "unexpected_validation_acceptance"
            actual = arcas_placed.to_atoms()
            if not np.array_equal(actual.positions, arcas_atoms.positions):
                classification = "unexpected_candidate_rebuild_difference"
        record["placement_classification"] = classification
    except Exception as exc:  # row 하나의 실패가 나머지 49개를 막지 않게 기록한다.
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc)
    return record


def _count(rows: list[dict[str, Any]], key: str) -> int:
    """결과 row에서 bool 필드가 참인 개수를 반환한다."""

    return sum(bool(row[key]) for row in rows)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """row별 상세 결과를 한 개 CSV로 저장한다."""

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    database: Path,
    random_sites: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """사람과 프로그램이 함께 읽을 수 있는 집계 결과를 만든다."""

    stat = database.stat()
    errors = [row for row in rows if row["error_type"]]
    placement_errors = [
        float(row["placement_max_error_A"])
        for row in rows
        if row["placement_max_error_A"] is not None
    ]
    triangle_errors = [
        float(row["triangle_max_error_A"])
        for row in rows
        if row["triangle_max_error_A"] is not None
    ]
    heuristic_errors = [
        float(row["heuristic_max_error_A"])
        for row in rows
        if row["heuristic_max_error_A"] is not None
    ]
    classifications = {
        name: sum(row["placement_classification"] == name for row in rows)
        for name in sorted(
            {
                str(row["placement_classification"])
                for row in rows
                if row["placement_classification"] is not None
            }
        )
    }
    expected_classifications = {
        "legacy_equivalent",
        "top_gate_rejection",
        "collision_z_pbc_correction",
        "negative_root_clamp_and_top_gate_rejection",
    }
    site_checks_pass = not errors and all(
        _count(rows, key) == len(rows)
        for key in (
            "heuristic_exact",
            "triangle_domain_match",
            "random_legacy_inside",
            "random_arcas_inside",
        )
    )
    placements_classified = (
        sum(classifications.values()) == len(rows)
        and set(classifications).issubset(expected_classifications)
    )
    exact_placements = classifications.get("legacy_equivalent", 0)
    if site_checks_pass and placements_classified:
        status = (
            "PASS"
            if exact_placements == len(rows)
            else "PASS_WITH_EXPECTED_DIFFERENCES"
        )
    else:
        status = "REVIEW"
    return {
        "status": status,
        "source_database": str(database),
        "source_size_bytes": stat.st_size,
        "source_mtime_utc": datetime.fromtimestamp(
            stat.st_mtime,
            tz=timezone.utc,
        ).isoformat(),
        "source_sha256": "not computed: quick scan avoids reading the 19+ GB DB",
        "sample_size": len(rows),
        "sample_seed": args.seed,
        "sample_method": "numpy Generator choice without replacement from SQLite row IDs",
        "sampled_row_ids": [int(row["row_id"]) for row in rows],
        "random_sites_requested_per_row": random_sites,
        "placement_adsorbate_id": args.adsorbate_id,
        "checks": {
            "heuristic_exact_rows": _count(rows, "heuristic_exact"),
            "heuristic_max_coordinate_error_A": max(heuristic_errors, default=None),
            "delaunay_domain_match_rows": _count(rows, "triangle_domain_match"),
            "delaunay_max_coordinate_error_A": max(triangle_errors, default=None),
            "legacy_random_inside_rows": _count(rows, "random_legacy_inside"),
            "arcas_random_inside_rows": _count(rows, "random_arcas_inside"),
            "legacy_random_total": sum(
                int(row["random_legacy_count"] or 0) for row in rows
            ),
            "arcas_random_total": sum(
                int(row["random_arcas_count"] or 0) for row in rows
            ),
            "placement_physical_match_rows": _count(rows, "placement_physical_match"),
            "placement_max_coordinate_error_A": max(placement_errors, default=None),
            "placement_tag_match_rows": _count(rows, "placement_tags_match"),
            "placement_classifications": classifications,
            "arcas_validation_passed_rows": _count(rows, "arcas_validation_passed"),
            "legacy_final_pbc_TTF_rows": sum(
                row["legacy_final_pbc"] == "TTF" for row in rows
            ),
            "arcas_final_pbc_TTF_rows": sum(
                row["arcas_final_pbc"] == "TTF" for row in rows
            ),
        },
        "row_errors": len(errors),
        "error_types": sorted({str(row["error_type"]) for row in errors}),
        "elapsed_seconds": elapsed_seconds,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("ase", "numpy", "scipy", "pymatgen")
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(summary: dict[str, Any]) -> str:
    """핵심 결과와 비교 해석을 담은 짧은 Markdown 보고서를 만든다."""

    checks = summary["checks"]
    sample_size = summary["sample_size"]
    return f"""# Legacy adsorption → ARCAS 50-row quick scan

## 결론: {summary['status']}

- 입력 DB: `{summary['source_database']}`
- 표본: {sample_size}개 row, seed {summary['sample_seed']}
- 실행 시간: {summary['elapsed_seconds']:.2f}초 (CPU only, calculator/GPU 미사용)
- heuristic site 좌표 완전일치: {checks['heuristic_exact_rows']} / {sample_size}
- random Delaunay 삼각형 영역 일치: {checks['delaunay_domain_match_rows']} / {sample_size}
- random site 중앙 cell 통과: legacy {checks['legacy_random_inside_rows']} / {sample_size}, ARCAS {checks['arcas_random_inside_rows']} / {sample_size}
- 단원자 배치 물리 좌표/tag 일치: {checks['placement_physical_match_rows']} / {sample_size}
- 단원자 배치 분류: {checks['placement_classifications']}
- ARCAS의 최상단/vacuum/충돌 검증 통과: {checks['arcas_validation_passed_rows']} / {sample_size}
- row 처리 오류: {summary['row_errors']}

## Random 좌표를 직접 맞추지 않은 이유

legacy는 전역 ``np.random``을 사용하고 ARCAS는 호출자가 넘긴
``numpy.random.Generator``만 사용합니다. 따라서 좌표열 자체는 의도적으로 달라집니다.
대신 두 코드가 표집하는 Delaunay 삼각형 영역과 중앙 cell 판정을 비교했습니다.
요청한 site는 row당 최대 {summary['random_sites_requested_per_row']}개이며, 중앙 cell 밖
표본을 버린 뒤 oversampling 양이 부족하면 이보다 적게 반환될 수 있습니다. 이번 총계는
legacy {checks['legacy_random_total']}개, ARCAS {checks['arcas_random_total']}개입니다.

## PBC와 의도적으로 유지하지 않은 legacy edge case

legacy와 ARCAS의 완성된 AdsorbateSlab은 모두 ``[T,T,F]``입니다. 부모 clean Slab은
``[T,T,T]``를 유지합니다. site 탐색과 collision 계산 중에도 z 방향 wrap을 쓰지 않는
것이 ARCAS 계약입니다. 입력 DB가 ``[T,T,T]``인 상태에서 legacy collision 내부의
``wrap()``은 z도 감아 일부 구조를 필요 이상 높게 올릴 수 있습니다.
``collision_z_pbc_correction``은 이 차이를 뜻합니다. ``top_gate_rejection``은 legacy와
같은 좌표라도 선택된 낮은 tagged site가 slab의 전역 최상단 아래에 남아 ARCAS가
의도적으로 거부한 경우입니다. ``negative_root_clamp_and_top_gate_rejection``은 모든
fsolve 접촉점이 음수일 때 legacy가 흡착종을 아래로 이동한 반면 ARCAS는 이동량 하한을
0으로 둔 뒤 최상단 gate에서 거부한 경우입니다.

상세 row별 값과 실패 원인은 `row_comparison.csv`, 실행 설정과 버전은
`summary.json`에 있습니다. 대용량 DB 전체 SHA-256은 빠른 검사를 위해 계산하지
않았으며 경로, 크기와 수정 시간을 기록했습니다.
"""


def main() -> None:
    """설정을 한 번 읽고 50개 row를 순차 검사한 뒤 세 결과 파일을 저장한다."""

    args = _arguments()
    database = args.database.expanduser().resolve()
    legacy_root = args.legacy_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not database.is_file():
        raise FileNotFoundError(database)
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    adsorption_config = AdsorptionConfig.from_yaml()
    structure_config = StructureConfig.from_yaml()
    random_sites = (
        adsorption_config.sampling.num_random_sites
        if args.random_sites is None
        else int(args.random_sites)
    )
    if random_sites < 1:
        raise ValueError("random-sites must be positive")

    adsorbate = AdsorbateRepository().get(args.adsorbate_id)
    if len(adsorbate) != 1:
        raise ValueError(
            "quick placement comparison requires a one-atom adsorbate so rotation "
            "RNG differences do not obscure collision equivalence"
        )
    legacy_module = _load_legacy_module(legacy_root)
    row_ids = _sample_row_ids(database, args.sample_size, args.seed)
    database_connection = connect(database)

    started = time.perf_counter()
    rows = [
        _compare_row(
            database_connection.get(id=row_id),
            legacy_module=legacy_module,
            adsorption_config=adsorption_config,
            structure_config=structure_config,
            adsorbate=adsorbate,
            random_sites=random_sites,
            base_seed=args.seed,
        )
        for row_id in row_ids
    ]
    elapsed = time.perf_counter() - started
    summary = _summary(
        rows,
        args=args,
        database=database,
        random_sites=random_sites,
        elapsed_seconds=elapsed,
    )

    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "row_comparison.csv", rows)
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    (output / "REPORT.md").write_text(_report(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
