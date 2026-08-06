#!/usr/bin/env python3
"""50개 reference test_DB로 ARCAS의 실제 계산 경로를 끝까지 검증한다.

이 스크립트는 하나의 큰 숨은 workflow가 아니라 다음의 명시적인 단계로 나뉩니다.

``prepare``
    GPU를 쓰지 않고 surface tag, 32개 adsorption configuration, 직접 생성한 Wulff
    gamma Slab을 검증하고 manifest로 고정합니다.
``energy``
    50 Bulk/50 gamma Slab/Wulff 전체를 RPBE energy-only로, adsorption clean Slab을
    RPBE-D3 energy-only로 계산합니다.
``relax``
    선택된 gamma Slab 5개를 RPBE, ``surface_only``로 relaxation합니다.
``adsorb``
    manifest의 adsorption configuration을 shard별로 RPBE-D3,
    ``adsorbate_only`` relaxation합니다.
``analyze``
    모든 계산이 끝난 뒤 legacy energy, gamma, adsorption 및 Wulff column을 비교합니다.

물리 상수와 계산 protocol은 기존 ARCAS YAML을 읽습니다. 이 파일에는 파일 연결,
검증 및 변환 기능만 두며 campaign 선택값은 ``configs/campaigns`` YAML에 둡니다.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ase.db import connect

from arcas.adsorbates import (
    AdsorbateReferenceEnergyRepository,
    AdsorbateRepository,
)
from arcas.adsorption import (
    AdsorbateSlab,
    AdsorptionAnomalyConfig,
    evaluate_relaxed_adsorption_configuration,
    sample_adsorbate_slabs,
    select_best_adsorption_configuration,
)
from arcas.adsorption.settings import AdsorptionConfig
from arcas.analysis import (
    AnalysisConfig,
    FacetEnergy,
    build_wulff_result,
    calculate_surface_energy,
)
from arcas.calculators import CalculationMethodRegistry
from arcas.config import load_yaml_mapping
from arcas.simulations import CalculationExecutor, SimulationConfig
from arcas.storage import (
    AdsorptionManifestRepository,
    AseBulkRepository,
    CalculationRunRepository,
)
from arcas.structures import (
    Bulk,
    CellType,
    Slab,
    SlabPurpose,
    StructureConfig,
    enumerate_symmetrically_distinct_millers,
)
from arcas.structures.base import AtomicStructure
from arcas.structures.tagging import tag_surface_atoms


_REQUIRED_CAMPAIGN_SECTIONS = {
    "campaign",
    "legacy_references",
    "surface_tagging_check",
    "gamma_relaxation",
    "adsorption_energy",
    "gamma_energy",
    "wulff",
}


def _load_campaign(path: Path) -> dict[str, Any]:
    """campaign YAML을 한 번 읽고 필수 section과 입력 경로를 검사한다."""

    values = load_yaml_mapping(path)
    if values.get("schema_version") != 1:
        raise ValueError("campaign schema_version must be 1")
    missing = sorted(_REQUIRED_CAMPAIGN_SECTIONS.difference(values))
    if missing:
        raise ValueError(f"campaign YAML is missing sections: {missing}")
    for name in _REQUIRED_CAMPAIGN_SECTIONS:
        if not isinstance(values[name], dict):
            raise TypeError(f"campaign section {name!r} must be a mapping")
    test_root = Path(values["campaign"]["test_db_root"]).expanduser().resolve()
    required_inputs = (
        test_root / "bulk_lemat.db",
        test_root / "slab_adsorption_v6.db",
        test_root / "slab_gamma_v4.db",
        test_root / "sample_manifest.parquet",
        test_root / "property_stability.parquet",
        test_root / "property_adsorption.parquet",
        Path(values["legacy_references"]["gamma_all_parquet"]),
        Path(values["legacy_references"]["bulk_wulff_parquet"]),
    )
    missing_inputs = [str(item) for item in required_inputs if not item.is_file()]
    if missing_inputs:
        raise FileNotFoundError(f"campaign input files are missing: {missing_inputs}")
    return values


def _run_root(campaign: Mapping[str, Any]) -> Path:
    """현재 campaign이 소유하는 simulation output 디렉터리를 반환한다."""

    return Path(campaign["campaign"]["run_root"]).expanduser().resolve()


def _test_root(campaign: Mapping[str, Any]) -> Path:
    """읽기 전용 50개 test_DB 디렉터리를 반환한다."""

    return Path(campaign["campaign"]["test_db_root"]).expanduser().resolve()


def _miller(value: str | Sequence[int]) -> tuple[int, int, int]:
    """Parquet/ASE DB의 ``'(h,k,l)'`` 또는 sequence를 정수 tuple로 바꾼다."""

    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    result = tuple(int(item) for item in parsed)
    if len(result) != 3 or not any(result):
        raise ValueError(f"invalid Miller index: {value!r}")
    return result


def _atomic_write_json(path: Path, values: Any) -> None:
    """JSON을 같은 디렉터리의 임시 파일에 쓴 뒤 원자적으로 교체한다."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """UTF-8 보고서를 임시 파일에서 완성한 뒤 목표 경로로 교체한다."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """사람이 조회할 수 있는 row 목록을 새 Parquet 파일로 원자적으로 기록한다."""

    if not rows:
        raise ValueError(f"cannot write an empty Parquet table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table = pa.Table.from_pylist([dict(row) for row in rows])
        pq.write_table(table, temporary, compression="snappy")
        if pq.ParquetFile(temporary).metadata.num_rows != len(rows):
            raise RuntimeError("temporary Parquet row count changed")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sample_rows(campaign: Mapping[str, Any]) -> list[dict[str, Any]]:
    """50개 lineage manifest를 sample_rank 순으로 읽는다."""

    rows = pq.read_table(_test_root(campaign) / "sample_manifest.parquet").to_pylist()
    rows.sort(key=lambda row: int(row["sample_rank"]))
    if len(rows) != 50 or [row["sample_rank"] for row in rows] != list(range(1, 51)):
        raise ValueError("test_DB sample manifest must contain ranks 1..50 exactly")
    return rows


def _rows_for_ranks(
    rows: Sequence[dict[str, Any]], ranks: Iterable[int]
) -> list[dict[str, Any]]:
    """명시한 1-based sample rank를 원래 요청 순서대로 선택한다."""

    by_rank = {int(row["sample_rank"]): row for row in rows}
    selected = []
    for rank in ranks:
        if int(rank) not in by_rank:
            raise KeyError(f"unknown sample_rank: {rank}")
        selected.append(by_rank[int(rank)])
    return selected


def _bulk_repository(campaign: Mapping[str, Any], config: StructureConfig):
    """test_DB가 conventional working Bulk임을 명시한 read-only repository를 만든다."""

    return AseBulkRepository(
        _test_root(campaign) / "bulk_lemat.db",
        cell_type_key=None,
        default_cell_type=CellType.CONVENTIONAL,
        structure_config=config,
    )


def _surface_row(campaign: Mapping[str, Any], purpose: str, surface_id: str):
    """purpose에 맞는 legacy test ASE DB에서 surface row 하나를 찾는다."""

    filename = {
        "adsorption": "slab_adsorption_v6.db",
        "gamma": "slab_gamma_v4.db",
    }[purpose]
    return connect(_test_root(campaign) / filename).get(surface_id=surface_id)


def _load_slab(
    campaign: Mapping[str, Any],
    config: StructureConfig,
    *,
    purpose: str,
    surface_id: str,
) -> Slab:
    """legacy 구조 좌표는 보존하고 현재 ARCAS top-height tag만 명시적으로 붙인다."""

    row = _surface_row(campaign, purpose, surface_id)
    atoms, tagging = tag_surface_atoms(
        row.toatoms(), purpose=purpose, config=config.surface_tagging
    )
    metadata = dict(row.key_value_pairs)
    metadata.update(tagging)
    return Slab(
        atoms,
        purpose=purpose,
        surface_id=surface_id,
        parent_structure_id=surface_id,
        repeat=(1, 1, 1),
        vacuum_A=config.slab.vacuum_A,
        metadata=metadata,
        structure_config=config,
    )


def _wulff_structures(
    campaign: Mapping[str, Any],
    structure_config: StructureConfig,
    analysis_config: AnalysisConfig,
) -> tuple[Bulk, list[Slab], list[dict[str, Any]]]:
    """선택 Bulk에서 모든 max-index-2 Miller와 termination gamma Slab을 직접 만든다."""

    bulk_id = str(campaign["wulff"]["bulk_id"])
    bulk = _bulk_repository(campaign, structure_config).get(bulk_id=bulk_id)
    millers = enumerate_symmetrically_distinct_millers(
        bulk,
        max_index=analysis_config.wulff.max_miller_index,
        equivalence_tolerance=analysis_config.wulff.miller_equivalence_tolerance,
    )
    slabs: list[Slab] = []
    rows: list[dict[str, Any]] = []
    for miller in millers:
        oriented = bulk.orient(miller)
        generated = oriented.build_terminations()
        for primitive in generated.primitive_planes:
            slab = primitive.build_slab(SlabPurpose.GAMMA)
            assert slab.surface_id is not None
            slabs.append(slab)
            rows.append(
                {
                    "bulk_id": bulk_id,
                    "miller": str(tuple(miller)).replace(" ", ""),
                    "t_idx": int(primitive.t_idx),
                    "shift": float(primitive.shift),
                    "surface_id": slab.surface_id,
                    "natoms": len(slab),
                    "area_A2": float(
                        np.linalg.norm(np.cross(slab.to_atoms(copy=False).cell[0], slab.to_atoms(copy=False).cell[1]))
                    ),
                    "n_tag1": int(np.count_nonzero(slab.to_atoms(copy=False).get_tags() == 1)),
                }
            )
    if len({row["surface_id"] for row in rows}) != len(rows):
        raise RuntimeError("direct Wulff build produced duplicate surface IDs")
    return bulk, slabs, rows


def _surface_tag_report(
    campaign: Mapping[str, Any],
    structure_config: StructureConfig,
) -> list[dict[str, Any]]:
    """legacy stored tag와 현재 ARCAS input tag를 50 adsorption/gamma에서 비교한다."""

    difference = campaign["surface_tagging_check"][
        "gamma_legacy_difference_label"
    ]
    report: list[dict[str, Any]] = []
    for sample in _sample_rows(campaign):
        surface_id = str(sample["surface_id"])
        for purpose in ("adsorption", "gamma"):
            legacy_atoms = _surface_row(campaign, purpose, surface_id).toatoms()
            current_atoms, _metadata = tag_surface_atoms(
                legacy_atoms,
                purpose=purpose,
                config=structure_config.surface_tagging,
            )
            old_tags = np.asarray(legacy_atoms.get_tags(), dtype=int)
            new_tags = np.asarray(current_atoms.get_tags(), dtype=int)
            exact = bool(np.array_equal(old_tags, new_tags))
            if purpose == "gamma" and not exact and np.count_nonzero(old_tags) == 0:
                classification = str(difference)
            else:
                classification = "exact_match" if exact else "unexpected_difference"
            report.append(
                {
                    "sample_rank": int(sample["sample_rank"]),
                    "surface_id": surface_id,
                    "purpose": purpose,
                    "legacy_tag1_count": int(np.count_nonzero(old_tags == 1)),
                    "arcas_tag1_count": int(np.count_nonzero(new_tags == 1)),
                    "tags_exact": exact,
                    "classification": classification,
                }
            )
    unexpected = [row for row in report if row["classification"] == "unexpected_difference"]
    if unexpected:
        raise RuntimeError(f"unexpected surface tag differences: {unexpected[:3]}")
    return report


def _limited_success_results(iterator, requested: int):
    """실패 provenance는 보존하면서 요청한 수의 성공 configuration까지만 소비한다."""

    materialized = []
    successes = 0
    for result in iterator:
        materialized.append(result)
        successes += int(result.succeeded)
        if successes == requested:
            break
    if successes != requested:
        failure_summary = [
            {"type": item.failure_type, "message": item.failure_message}
            for item in materialized
            if not item.succeeded
        ]
        raise RuntimeError(
            f"requested {requested} successful placements, got {successes}; "
            f"failures={failure_summary}"
        )
    return materialized


def prepare(campaign: Mapping[str, Any], campaign_path: Path) -> None:
    """GPU 제출 전에 입력, tag, adsorption 재생성 및 Wulff 직접 생성을 고정한다."""

    run_root = _run_root(campaign)
    prepared_marker = run_root / "prepared.json"
    if prepared_marker.exists():
        print(f"already prepared: {prepared_marker}")
        return
    run_root.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "analysis", "manifests", "snapshots"):
        (run_root / name).mkdir(exist_ok=True)
    calculation_repository = CalculationRunRepository(
        run_root / "calculation_runs", create=True
    )
    del calculation_repository
    manifest_repository = AdsorptionManifestRepository(
        run_root / "manifests" / "adsorption", create=True
    )

    structure_config = StructureConfig.from_yaml()
    analysis_config = AnalysisConfig.from_yaml()
    adsorption_config = AdsorptionConfig.from_yaml()
    ads_section = campaign["adsorption_energy"]
    adsorption_config = replace(
        adsorption_config,
        sampling=replace(
            adsorption_config.sampling,
            num_random_sites=int(ads_section["random_sites_per_pair"]),
            num_augmentations_per_site=int(ads_section["augmentations_per_site"]),
        ),
    )

    tag_rows = _surface_tag_report(campaign, structure_config)
    _atomic_write_parquet(run_root / "analysis" / "surface_tag_report.parquet", tag_rows)

    sample_rows = _sample_rows(campaign)
    selected_surfaces = _rows_for_ranks(
        sample_rows, ads_section["surface_sample_ranks"]
    )
    adsorbates = AdsorbateRepository()
    base_seed = int(campaign["campaign"]["base_seed"])
    success_count = 0
    placement_parts = 0
    for surface_ordinal, sample in enumerate(selected_surfaces, start=1):
        # seed에는 선택 목록에서의 위치가 아니라 test_DB의 안정된 sample_rank를
        # 사용합니다. surface 선택 순서를 바꿔도 같은 surface의 site가 달라지지 않습니다.
        surface_seed_coordinate = int(sample["sample_rank"])
        slab = _load_slab(
            campaign,
            structure_config,
            purpose="adsorption",
            surface_id=str(sample["surface_id"]),
        )
        for adsorbate_ordinal, smiles in enumerate(ads_section["adsorbate_smiles"], start=1):
            adsorbate = adsorbates.get_by_smiles(str(smiles))
            for mode_ordinal, mode in enumerate(("heuristic", "random_delaunay"), start=1):
                requested = int(
                    ads_section[
                        "heuristic_sites_per_pair"
                        if mode == "heuristic"
                        else "random_sites_per_pair"
                    ]
                )
                seed = int(
                    np.random.SeedSequence(
                        [base_seed, surface_seed_coordinate, adsorbate_ordinal, mode_ordinal]
                    ).generate_state(1, dtype=np.uint64)[0]
                )
                results = _limited_success_results(
                    sample_adsorbate_slabs(
                        slab,
                        adsorbate,
                        mode=mode,
                        base_seed=seed,
                        config=adsorption_config,
                    ),
                    requested,
                )
                batch_name = (
                    f"surface{surface_ordinal:02d}-ads{adsorbate.adsorbate_id:03d}-"
                    f"{mode}"
                )
                manifest_repository.write_batch(
                    batch_name,
                    results,
                    slab=slab,
                    adsorbate=adsorbate,
                    config=adsorption_config,
                    adsorbate_asset_id="adsorbates.pkl",
                    adsorbate_asset_sha256=adsorbates.sha256,
                )
                success_count += sum(int(result.succeeded) for result in results)
                placement_parts += 1
    expected_placements = (
        len(selected_surfaces)
        * len(ads_section["adsorbate_smiles"])
        * (
            int(ads_section["heuristic_sites_per_pair"])
            + int(ads_section["random_sites_per_pair"])
        )
    )
    if success_count != expected_placements or expected_placements != 32:
        raise RuntimeError(
            f"adsorption preflight expected exactly 32 successes, got {success_count}"
        )

    _bulk, wulff_slabs, wulff_rows = _wulff_structures(
        campaign, structure_config, analysis_config
    )
    if not wulff_slabs:
        raise RuntimeError("direct Wulff build returned no gamma slabs")
    _atomic_write_parquet(
        run_root / "manifests" / "wulff_structures.parquet", wulff_rows
    )

    shutil.copy2(campaign_path, run_root / "snapshots" / campaign_path.name)
    config_root = Path(os.environ.get("ARCAS_CONFIG_ROOT", campaign_path.parents[2]))
    for relative in (
        "structures",
        "adsorption",
        "analysis",
        "methods",
        "simulations",
    ):
        source = config_root / relative
        if source.is_dir():
            shutil.copytree(source, run_root / "snapshots" / relative, dirs_exist_ok=True)
    summary = {
        "campaign_id": campaign["campaign"]["campaign_id"],
        "surface_tag_rows": len(tag_rows),
        "adsorption_manifest_parts": placement_parts,
        "adsorption_successful_placements": success_count,
        "wulff_bulk_id": campaign["wulff"]["bulk_id"],
        "wulff_gamma_slabs": len(wulff_slabs),
        "wulff_millers": sorted({row["miller"] for row in wulff_rows}),
    }
    _atomic_write_json(prepared_marker, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _calculation_repository(campaign: Mapping[str, Any]) -> CalculationRunRepository:
    """prepare가 만든 Calculation/Run 저장소를 연다."""

    prepared = _run_root(campaign) / "prepared.json"
    if not prepared.is_file():
        raise FileNotFoundError("run prepare before GPU calculation")
    return CalculationRunRepository(_run_root(campaign) / "calculation_runs")


def energy(campaign: Mapping[str, Any]) -> None:
    """RPBE gamma/Wulff와 RPBE-D3 clean adsorption energy-only 계산을 수행한다."""

    repository = _calculation_repository(campaign)
    structure_config = StructureConfig.from_yaml()
    analysis_config = AnalysisConfig.from_yaml()
    simulation_config = SimulationConfig.from_yaml()
    method_registry = CalculationMethodRegistry.from_yaml()
    samples = _sample_rows(campaign)
    gamma_section = campaign["gamma_energy"]
    if len(samples) != int(gamma_section["sample_size"]):
        raise ValueError("gamma sample_size must equal the 50-row manifest")
    bulk_repository = _bulk_repository(campaign, structure_config)
    bulks = [bulk_repository.get(bulk_id=str(row["bulk_id"])) for row in samples]
    gamma_slabs = [
        _load_slab(
            campaign,
            structure_config,
            purpose="gamma",
            surface_id=str(row["surface_id"]),
        )
        for row in samples
    ]
    wulff_bulk, wulff_slabs, _rows = _wulff_structures(
        campaign, structure_config, analysis_config
    )

    with CalculationExecutor(
        str(gamma_section["method_id"]),
        config=simulation_config,
        method_registry=method_registry,
    ) as executor:
        bulk_results = executor.single_point_without_forces(
            bulks,
            purpose="bulk_reference",
            case_ids=str(gamma_section["bulk_case_id"]),
            run_numbers=int(gamma_section["run_number"]),
        )
        repository.write_batch(
            "rpbe-test-bulk-50",
            bulk_results,
            method=executor.method,
            config=executor.config,
        )
        slab_results = executor.single_point_without_forces(
            gamma_slabs,
            purpose="gamma",
            case_ids=str(gamma_section["slab_case_id"]),
            run_numbers=int(gamma_section["run_number"]),
        )
        repository.write_batch(
            "rpbe-test-gamma-50",
            slab_results,
            method=executor.method,
            config=executor.config,
        )
        wulff_section = campaign["wulff"]
        wulff_bulk_result = executor.single_point_without_forces(
            [wulff_bulk],
            purpose="bulk_reference",
            case_ids=str(wulff_section["bulk_case_id"]),
            run_numbers=int(wulff_section["run_number"]),
        )
        repository.write_batch(
            "rpbe-wulff-bulk",
            wulff_bulk_result,
            method=executor.method,
            config=executor.config,
        )
        wulff_results = executor.single_point_without_forces(
            wulff_slabs,
            purpose="gamma",
            case_ids=str(wulff_section["slab_case_id"]),
            run_numbers=int(wulff_section["run_number"]),
        )
        repository.write_batch(
            "rpbe-wulff-gamma-all",
            wulff_results,
            method=executor.method,
            config=executor.config,
        )

    ads_section = campaign["adsorption_energy"]
    selected = _rows_for_ranks(samples, ads_section["surface_sample_ranks"])
    clean_slabs = [
        _load_slab(
            campaign,
            structure_config,
            purpose="adsorption",
            surface_id=str(row["surface_id"]),
        )
        for row in selected
    ]
    with CalculationExecutor(
        str(ads_section["method_id"]),
        config=simulation_config,
        method_registry=method_registry,
    ) as executor:
        clean_results = executor.single_point_without_forces(
            clean_slabs,
            purpose="adsorption",
            case_ids=str(ads_section["clean_slab_case_id"]),
            run_numbers=int(ads_section["run_number"]),
        )
        repository.write_batch(
            "rpbe-d3-adsorption-clean-2",
            clean_results,
            method=executor.method,
            config=executor.config,
        )
    print("energy stage completed")


def relax(campaign: Mapping[str, Any]) -> None:
    """gamma Slab 5개를 RPBE로 계산하며 tag=1 원자만 움직인다."""

    repository = _calculation_repository(campaign)
    structure_config = StructureConfig.from_yaml()
    simulation_config = SimulationConfig.from_yaml()
    method_registry = CalculationMethodRegistry.from_yaml()
    section = campaign["gamma_relaxation"]
    selected = _rows_for_ranks(_sample_rows(campaign), section["sample_ranks"])
    slabs = [
        _load_slab(
            campaign,
            structure_config,
            purpose="gamma",
            surface_id=str(row["surface_id"]),
        )
        for row in selected
    ]
    results = []
    with CalculationExecutor(
        str(section["method_id"]),
        config=simulation_config,
        method_registry=method_registry,
    ) as executor:
        for slab in slabs:
            results.append(
                executor.relaxation(
                    slab,
                    purpose="gamma",
                    mobility=str(section["mobility"]),
                    case_id=str(section["case_id"]),
                    run_number=int(section["run_number"]),
                )
            )
        repository.write_batch(
            "rpbe-gamma-surface-only-5",
            results,
            method=executor.method,
            config=executor.config,
        )
    print("gamma relaxation stage completed")


def _successful_adsorption_rows(campaign: Mapping[str, Any]) -> list[dict[str, Any]]:
    """prepare manifest의 성공 configuration 32개를 ID 순으로 읽는다."""

    paths = sorted((_run_root(campaign) / "manifests" / "adsorption").glob("part-*.parquet"))
    rows = [row for path in paths for row in pq.read_table(path).to_pylist()]
    successes = [row for row in rows if row["status"] == "success"]
    successes.sort(key=lambda row: str(row["configuration_id"]))
    if len(successes) != 32:
        raise ValueError(f"adsorption manifest must contain 32 successes, got {len(successes)}")
    return successes


def _rebuild_adsorbate_slab(
    campaign: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    manifest: AdsorptionManifestRepository,
    adsorbates: AdsorbateRepository,
    structure_config: StructureConfig,
) -> AdsorbateSlab:
    """manifest row 하나에서 영속 ID까지 같은 초기 AdsorbateSlab을 재생성한다."""

    configuration_id = str(row["configuration_id"])
    slab = _load_slab(
        campaign,
        structure_config,
        purpose="adsorption",
        surface_id=str(row["surface_id"]),
    )
    adsorbate = adsorbates.get(int(row["adsorbate_id"]))
    rebuilt = manifest.rebuild(
        configuration_id,
        slab=slab,
        adsorbate=adsorbate,
        adsorbate_asset_id="adsorbates.pkl",
        adsorbate_asset_sha256=adsorbates.sha256,
    )
    return AdsorbateSlab(
        rebuilt.to_atoms(),
        parent_slab=slab,
        adsorbate=adsorbate,
        provenance=rebuilt.provenance,
        placement_config=rebuilt.placement_config,
        adsorbate_slab_id=configuration_id,
    )


def adsorb(campaign: Mapping[str, Any], shard: int) -> None:
    """선택 shard의 AdsorbateSlab을 provenance로 재생성하고 tag=2만 relaxation한다."""

    section = campaign["adsorption_energy"]
    n_shards = int(section["shards"])
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard must be in [0, {n_shards})")
    repository = _calculation_repository(campaign)
    manifest = AdsorptionManifestRepository(
        _run_root(campaign) / "manifests" / "adsorption"
    )
    structure_config = StructureConfig.from_yaml()
    simulation_config = SimulationConfig.from_yaml()
    method_registry = CalculationMethodRegistry.from_yaml()
    adsorbates = AdsorbateRepository()
    selected_rows = [
        row
        for index, row in enumerate(_successful_adsorption_rows(campaign))
        if index % n_shards == shard
    ]
    structures: list[AdsorbateSlab] = []
    for row in selected_rows:
        structures.append(
            _rebuild_adsorbate_slab(
                campaign,
                row,
                manifest=manifest,
                adsorbates=adsorbates,
                structure_config=structure_config,
            )
        )
    results = []
    with CalculationExecutor(
        str(section["method_id"]),
        config=simulation_config,
        method_registry=method_registry,
    ) as executor:
        for structure in structures:
            results.append(
                executor.relaxation(
                    structure,
                    purpose="adsorption",
                    mobility=str(section["mobility"]),
                    case_id=str(section["case_id"]),
                    run_number=int(section["run_number"]),
                )
            )
        repository.write_batch(
            f"rpbe-d3-adsorbate-only-shard-{shard:02d}",
            results,
            method=executor.method,
            config=executor.config,
        )
    print(f"adsorption shard {shard} completed with {len(results)} structures")


def audit_adsorption_pbc(campaign: Mapping[str, Any]) -> None:
    """같은 최종 좌표를 z-PBC on/off로 재계산해 boundary 영향만 분리한다.

    relaxation을 다시 하지 않고 저장된 마지막 frame 32개와 clean Slab 2개를 그대로
    사용합니다. 각 구조를 ``[T,T,T]``와 ``[T,T,F]``로 한 번씩 energy-only 계산하여
    좌표·site·optimizer 차이가 전혀 없는 paired comparison을 만듭니다.
    """

    section = campaign["adsorption_energy"]
    run_root = _run_root(campaign)
    calculations = _calculation_rows(campaign)
    adslab_rows = {
        str(row["structure_id"]): row
        for row in calculations
        if row["case_id"] == section["case_id"]
    }
    clean_stored = _case_energy(
        calculations,
        str(section["clean_slab_case_id"]),
    )
    manifest_rows = _successful_adsorption_rows(campaign)
    manifest = AdsorptionManifestRepository(run_root / "manifests" / "adsorption")
    calculation_repository = CalculationRunRepository(
        run_root / "calculation_runs"
    )
    adsorbates = AdsorbateRepository()
    structure_config = StructureConfig.from_yaml()
    method_registry = CalculationMethodRegistry.from_yaml()
    simulation_config = SimulationConfig.from_yaml()
    method = method_registry.get(str(section["method_id"]))
    references = AdsorbateReferenceEnergyRepository()

    structures: list[AtomicStructure] = []
    records: list[dict[str, Any]] = []
    for row in manifest_rows:
        configuration_id = str(row["configuration_id"])
        initial = _rebuild_adsorbate_slab(
            campaign,
            row,
            manifest=manifest,
            adsorbates=adsorbates,
            structure_config=structure_config,
        )
        calculation = adslab_rows[configuration_id]
        stored = calculation_repository.get(str(calculation["run_id"]))
        final_atoms = stored.restore_final_atoms(initial)
        for z_periodic, suffix in ((True, "ttt"), (False, "ttf")):
            atoms = final_atoms.copy()
            atoms.set_pbc((True, True, z_periodic))
            structures.append(
                AtomicStructure(
                    atoms,
                    structure_id=f"{configuration_id}__pbc-{suffix}",
                )
            )
        records.append(
            {
                "configuration_id": configuration_id,
                "surface_id": str(row["surface_id"]),
                "adsorbate_id": int(row["adsorbate_id"]),
                "adsorbate_smiles": adsorbates.get(int(row["adsorbate_id"])).smiles,
                "mode": str(row["mode"]),
                "stored_E_adslab_TTT_eV": float(calculation["energy_eV"]),
            }
        )

    surface_ids = sorted({str(row["surface_id"]) for row in manifest_rows})
    for surface_id in surface_ids:
        slab = _load_slab(
            campaign,
            structure_config,
            purpose="adsorption",
            surface_id=surface_id,
        )
        for z_periodic, suffix in ((True, "ttt"), (False, "ttf")):
            atoms = slab.to_atoms()
            atoms.set_pbc((True, True, z_periodic))
            structures.append(
                AtomicStructure(
                    atoms,
                    structure_id=f"{surface_id}__clean__pbc-{suffix}",
                )
            )

    with CalculationExecutor(
        str(section["method_id"]),
        config=simulation_config,
        method_registry=method_registry,
    ) as executor:
        results = executor.single_point_without_forces(
            structures,
            purpose="adsorption",
            case_ids="pbc-audit",
            run_numbers=None,
        )
    energy_by_id = {
        str(result.structure_id): float(result.energy_eV) for result in results
    }

    clean_paired = {
        surface_id: {
            "ttt": energy_by_id[f"{surface_id}__clean__pbc-ttt"],
            "ttf": energy_by_id[f"{surface_id}__clean__pbc-ttf"],
        }
        for surface_id in surface_ids
    }
    output: list[dict[str, Any]] = []
    for record in records:
        configuration_id = str(record["configuration_id"])
        surface_id = str(record["surface_id"])
        adsorbate = adsorbates.get(int(record["adsorbate_id"]))
        reference = references.get_for_method(method, adsorbate)
        adslab_ttt = energy_by_id[f"{configuration_id}__pbc-ttt"]
        adslab_ttf = energy_by_id[f"{configuration_id}__pbc-ttf"]
        slab_ttt = clean_paired[surface_id]["ttt"]
        slab_ttf = clean_paired[surface_id]["ttf"]
        current_consistent = adslab_ttt - slab_ttt - reference.total_energy_eV
        legacy_mixed = adslab_ttf - slab_ttt - reference.total_energy_eV
        false_consistent = adslab_ttf - slab_ttf - reference.total_energy_eV
        output.append(
            {
                **record,
                "reference_set_id": reference.reference_set_id,
                "E_reference_eV": reference.total_energy_eV,
                "recalculated_E_adslab_TTT_eV": adslab_ttt,
                "E_adslab_TTF_eV": adslab_ttf,
                "delta_E_adslab_TTF_minus_TTT_eV": adslab_ttf - adslab_ttt,
                "stored_E_clean_slab_TTT_eV": clean_stored[surface_id],
                "recalculated_E_clean_slab_TTT_eV": slab_ttt,
                "E_clean_slab_TTF_eV": slab_ttf,
                "delta_E_clean_slab_TTF_minus_TTT_eV": slab_ttf - slab_ttt,
                "E_ads_consistent_TTT_eV": current_consistent,
                "E_ads_legacy_mixed_TTF_adslab_TTT_slab_eV": legacy_mixed,
                "E_ads_consistent_TTF_eV": false_consistent,
                "delta_legacy_mixed_minus_consistent_TTT_eV": (
                    legacy_mixed - current_consistent
                ),
                "abs_recalculation_error_E_adslab_TTT_eV": abs(
                    adslab_ttt - record["stored_E_adslab_TTT_eV"]
                ),
                "abs_recalculation_error_E_clean_slab_TTT_eV": abs(
                    slab_ttt - clean_stored[surface_id]
                ),
            }
        )

    analysis_root = run_root / "analysis"
    _atomic_write_parquet(
        analysis_root / "adsorption_pbc_paired_audit.parquet",
        output,
    )
    summary = {
        "configuration_count": len(output),
        "max_abs_recalculation_error_E_adslab_TTT_eV": max(
            row["abs_recalculation_error_E_adslab_TTT_eV"] for row in output
        ),
        "max_abs_recalculation_error_E_clean_slab_TTT_eV": max(
            row["abs_recalculation_error_E_clean_slab_TTT_eV"] for row in output
        ),
        "pbc_mixed_delta_min_eV": min(
            row["delta_legacy_mixed_minus_consistent_TTT_eV"] for row in output
        ),
        "pbc_mixed_delta_max_eV": max(
            row["delta_legacy_mixed_minus_consistent_TTT_eV"] for row in output
        ),
        "pbc_mixed_delta_mean_eV": float(
            np.mean(
                [
                    row["delta_legacy_mixed_minus_consistent_TTT_eV"]
                    for row in output
                ]
            )
        ),
    }
    _atomic_write_json(analysis_root / "adsorption_pbc_paired_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _calculation_rows(campaign: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Calculation repository의 모든 part를 하나의 row 목록으로 읽는다."""

    paths = sorted(
        (_run_root(campaign) / "calculation_runs" / "calculations").glob(
            "part-*.parquet"
        )
    )
    rows = [row for path in paths for row in pq.read_table(path).to_pylist()]
    run_ids = [row["run_id"] for row in rows]
    if len(run_ids) != len(set(run_ids)):
        raise RuntimeError("calculation repository contains duplicate run IDs")
    return rows


def _case_energy(rows: Sequence[dict[str, Any]], case_id: str) -> dict[str, float]:
    """case ID의 유효한 최종 energy를 structure ID별 mapping으로 반환한다.

    Relaxation이 YAML의 ``max_steps``에 도달하면 상태는 ``unconverged``이지만 마지막
    frame의 finite energy와 force는 정상 결과로 저장됩니다. 분석에서는 이 값을 버리지
    않고 사용하되, 수렴 여부는 별도 ``relaxation_summary``에 그대로 기록합니다.
    """

    selected = [row for row in rows if row["case_id"] == case_id]
    accepted_statuses = {"success", "unconverged"}
    failures = [row for row in selected if row["status"] not in accepted_statuses]
    if failures:
        raise RuntimeError(f"calculation failures in case {case_id!r}: {failures[:3]}")
    mapping = {}
    for row in selected:
        value = float(row["energy_eV"])
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite energy in case {case_id!r}")
        mapping[str(row["structure_id"])] = value
    if len(mapping) != len(selected):
        raise RuntimeError(f"duplicate structure energies in case {case_id!r}")
    return mapping


def _gamma_comparison(
    campaign: Mapping[str, Any],
    calculations: Sequence[dict[str, Any]],
    structure_config: StructureConfig,
    analysis_config: AnalysisConfig,
) -> list[dict[str, Any]]:
    """50개 새 RPBE energy와 legacy energy/gamma의 signed·absolute error를 만든다."""

    section = campaign["gamma_energy"]
    bulk_energies = _case_energy(calculations, str(section["bulk_case_id"]))
    slab_energies = _case_energy(calculations, str(section["slab_case_id"]))
    legacy_rows = {
        row["surface_id"]: row
        for row in pq.read_table(_test_root(campaign) / "property_stability.parquet").to_pylist()
    }
    output = []
    for sample in _sample_rows(campaign):
        surface_id = str(sample["surface_id"])
        bulk_id = str(sample["bulk_id"])
        bulk = _bulk_repository(campaign, structure_config).get(bulk_id=bulk_id)
        slab = _load_slab(
            campaign, structure_config, purpose="gamma", surface_id=surface_id
        )
        surface_energy = calculate_surface_energy(
            bulk_energy_eV=bulk_energies[bulk_id],
            bulk_natoms=len(bulk),
            slab_energy_eV=slab_energies[surface_id],
            slab_atoms=slab.to_atoms(copy=False),
            config=analysis_config.gamma,
        )
        legacy = legacy_rows[surface_id]
        row = {
            "sample_rank": int(sample["sample_rank"]),
            "surface_id": surface_id,
            "bulk_id": bulk_id,
            "miller": str(sample["miller"]),
            "arcas_E_bulk_per_atom_eV": surface_energy.E_bulk_per_atom_eV,
            "legacy_E_bulk_per_atom_eV": float(legacy["E_bulk_per_atom_sevennet_eV"]),
            "arcas_E_slab_eV": surface_energy.E_slab_eV,
            "legacy_E_slab_eV": float(legacy["E_slab_eV"]),
            "arcas_gamma_J_m2": surface_energy.gamma_J_m2,
            "legacy_gamma_J_m2": float(legacy["gamma"]),
        }
        for field in ("E_bulk_per_atom_eV", "E_slab_eV", "gamma_J_m2"):
            delta = row[f"arcas_{field}"] - row[f"legacy_{field}"]
            row[f"delta_{field}"] = delta
            row[f"abs_error_{field}"] = abs(delta)
        output.append(row)
    return output


def _current_wulff(
    campaign: Mapping[str, Any],
    calculations: Sequence[dict[str, Any]],
    structure_config: StructureConfig,
    analysis_config: AnalysisConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """직접 만든 gamma Slab energy를 gamma_all과 Wulff 결과로 변환한다."""

    section = campaign["wulff"]
    bulk_energy = _case_energy(calculations, str(section["bulk_case_id"]))
    slab_energies = _case_energy(calculations, str(section["slab_case_id"]))
    bulk, slabs, manifest_rows = _wulff_structures(
        campaign, structure_config, analysis_config
    )
    if set(slab_energies) != {str(slab.surface_id) for slab in slabs}:
        raise RuntimeError("Wulff calculated structure set differs from direct rebuild")
    by_id = {str(slab.surface_id): slab for slab in slabs}
    facets = []
    gamma_rows = []
    for record in manifest_rows:
        surface_id = str(record["surface_id"])
        slab = by_id[surface_id]
        value = calculate_surface_energy(
            bulk_energy_eV=bulk_energy[str(bulk.bulk_id)],
            bulk_natoms=len(bulk),
            slab_energy_eV=slab_energies[surface_id],
            slab_atoms=slab.to_atoms(copy=False),
            config=analysis_config.gamma,
        )
        gamma_rows.append({**record, **asdict(value)})
        facets.append(
            FacetEnergy(
                miller=_miller(record["miller"]),
                t_idx=int(record["t_idx"]),
                shift=float(record["shift"]),
                surface_id=surface_id,
                gamma_J_m2=value.gamma_J_m2,
            )
        )
    conventional = bulk.to_conventional()
    spacegroup = int(bulk.metadata["spacegroup"])
    result = build_wulff_result(
        bulk_id=str(bulk.bulk_id),
        spacegroup=spacegroup,
        conventional_cell=conventional.to_atoms(copy=False).cell.array,
        facets=facets,
        config=analysis_config.wulff,
    ).to_dict()
    return result, gamma_rows


def _miller_values(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """한 Wulff row의 stable/unstable list column을 Miller별 값으로 평평하게 만든다."""

    output: dict[str, dict[str, Any]] = {}
    for group in ("stable", "unstable"):
        millers = row.get(f"{group}_miller") or []
        gammas = row.get(f"{group}_gamma") or []
        hulls = row.get(f"{group}_gamma_hull") or []
        areas = row.get("stable_area") or [] if group == "stable" else []
        neighbors = (
            row.get("stable_gamma_hull_neighbors") or []
            if group == "stable"
            else []
        )
        for index, miller in enumerate(millers):
            output[str(miller)] = {
                "is_stable": group == "stable",
                "gamma_min_in_miller": float(gammas[index]),
                "gamma_hull": float(hulls[index]),
                "gamma_hull_neighbors": (
                    float(neighbors[index]) if index < len(neighbors) else None
                ),
                "wulff_area": float(areas[index]) if index < len(areas) else 0.0,
            }
    return output


def _wulff_comparisons(
    current: Mapping[str, Any], legacy: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Wulff scalar 및 Miller별 requested column의 오차 table 두 개를 만든다."""

    scalar_rows = []
    ignored = {"bulk_id", "spacegroup", "wulff_ok", "fail_reason"}
    for column in current:
        if column in ignored or column not in legacy:
            continue
        current_value = current[column]
        legacy_value = legacy[column]
        if isinstance(current_value, bool) or not isinstance(current_value, (int, float)):
            continue
        delta = float(current_value) - float(legacy_value)
        scalar_rows.append(
            {
                "column": column,
                "arcas": float(current_value),
                "legacy": float(legacy_value),
                "delta": delta,
                "abs_error": abs(delta),
                "relative_error": (
                    abs(delta) / abs(float(legacy_value))
                    if float(legacy_value) != 0.0
                    else None
                ),
            }
        )
    current_millers = _miller_values(current)
    legacy_millers = _miller_values(legacy)
    miller_rows = []
    for miller in sorted(set(current_millers).union(legacy_millers)):
        new = current_millers.get(miller, {})
        old = legacy_millers.get(miller, {})
        result: dict[str, Any] = {
            "miller": miller,
            "arcas_is_stable": new.get("is_stable"),
            "legacy_is_stable": old.get("is_stable"),
            "stable_match": new.get("is_stable") == old.get("is_stable"),
        }
        for column in (
            "gamma_min_in_miller",
            "gamma_hull",
            "gamma_hull_neighbors",
            "wulff_area",
        ):
            new_value = new.get(column)
            old_value = old.get(column)
            result[f"arcas_{column}"] = new_value
            result[f"legacy_{column}"] = old_value
            if new_value is None or old_value is None:
                result[f"delta_{column}"] = None
                result[f"abs_error_{column}"] = None
            else:
                delta = float(new_value) - float(old_value)
                result[f"delta_{column}"] = delta
                result[f"abs_error_{column}"] = abs(delta)
        miller_rows.append(result)
    return scalar_rows, miller_rows


def _adsorption_comparison(
    campaign: Mapping[str, Any], calculations: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """32개 RPBE-D3 결과를 anomaly 판정한 뒤 정상 best와 legacy를 비교한다.

    generic Calculation/Run에는 흡착 domain 판정을 섞지 않습니다. manifest에서 초기
    AdsorbateSlab을 재생성하고 저장 trajectory의 마지막 frame을 복원한 다음, 별도의
    adsorption 결과 column으로 code 0–4와 정상 best 여부를 기록합니다.
    """

    section = campaign["adsorption_energy"]
    adslab_energies = _case_energy(calculations, str(section["case_id"]))
    clean_energies = _case_energy(calculations, str(section["clean_slab_case_id"]))
    manifest_rows = _successful_adsorption_rows(campaign)
    legacy = {
        row["surface_id"]: row
        for row in pq.read_table(_test_root(campaign) / "property_adsorption.parquet").to_pylist()
    }
    adsorbates = AdsorbateRepository()
    method = CalculationMethodRegistry.from_yaml().get(str(section["method_id"]))
    references = AdsorbateReferenceEnergyRepository()
    anomaly_config = AdsorptionAnomalyConfig.from_yaml()
    structure_config = StructureConfig.from_yaml()
    manifest = AdsorptionManifestRepository(
        _run_root(campaign) / "manifests" / "adsorption"
    )
    calculation_repository = CalculationRunRepository(
        _run_root(campaign) / "calculation_runs"
    )
    calculation_by_structure = {
        str(row["structure_id"]): row
        for row in calculations
        if row["case_id"] == section["case_id"]
    }
    output = []
    for row in manifest_rows:
        configuration_id = str(row["configuration_id"])
        surface_id = str(row["surface_id"])
        adsorbate = adsorbates.get(int(row["adsorbate_id"]))
        initial = _rebuild_adsorbate_slab(
            campaign,
            row,
            manifest=manifest,
            adsorbates=adsorbates,
            structure_config=structure_config,
        )
        calculation = calculation_by_structure[configuration_id]
        stored_run = calculation_repository.get(str(calculation["run_id"]))
        final_atoms = stored_run.restore_final_atoms(initial)
        reference = references.get_for_method(method, adsorbate)
        configuration_result = evaluate_relaxed_adsorption_configuration(
            configuration_id,
            initial.to_atoms(),
            final_atoms,
            adslab_energy_eV=adslab_energies[configuration_id],
            slab_energy_eV=clean_energies[surface_id],
            adsorbate_reference_energy_eV=reference.total_energy_eV,
            converged=bool(calculation["converged"]),
            anomaly_config=anomaly_config,
        )
        anomaly = configuration_result.anomaly
        adsorption_energy = configuration_result.adsorption_energy_eV
        label = adsorbate.smiles.lstrip("*")
        output.append(
            {
                "configuration_id": configuration_id,
                "surface_id": surface_id,
                "adsorbate_smiles": adsorbate.smiles,
                "mode": row["mode"],
                "site_type": row["site_type"],
                "E_adslab_eV": adslab_energies[configuration_id],
                "E_clean_slab_eV": clean_energies[surface_id],
                "reference_set_id": reference.reference_set_id,
                "E_reference_eV": reference.total_energy_eV,
                "arcas_E_ads_eV": adsorption_energy,
                "legacy_E_ads_best_eV": float(legacy[surface_id][f"E_ads_best_{label}"]),
                "delta_from_legacy_best_eV": adsorption_energy
                - float(legacy[surface_id][f"E_ads_best_{label}"]),
                "converged": bool(calculation["converged"]),
                "anomaly_code": int(anomaly.primary_code),
                "anomaly_label": anomaly.label,
                "all_anomaly_codes": [int(code) for code in anomaly.detected_codes],
                "is_anomalous": anomaly.is_anomalous,
                "initial_adsorbate_bond_count": anomaly.initial_adsorbate_bond_count,
                "broken_adsorbate_bond_count": anomaly.broken_adsorbate_bond_count,
                "adsorbate_min_height_from_surface_top_A": (
                    anomaly.adsorbate_min_height_from_surface_top_A
                ),
                "adsorbate_max_depth_below_surface_bottom_A": (
                    anomaly.adsorbate_max_depth_below_surface_bottom_A
                ),
                "surface_new_bond_count": anomaly.surface_new_bond_count,
                "surface_lost_bond_count": anomaly.surface_lost_bond_count,
                "surface_reference": anomaly.surface_reference,
                "_configuration_result": configuration_result,
            }
        )

    # 이 smoke test에서는 사용자가 max-step 미수렴 energy도 비교해도 된다고 정했으므로
    # legacy와 같이 수렴 여부는 기록만 하고 anomaly code 1–4만 best에서 제외합니다.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in output:
        grouped.setdefault(
            (str(row["surface_id"]), str(row["adsorbate_smiles"])), []
        ).append(row)
    for rows in grouped.values():
        candidates = [row["_configuration_result"] for row in rows]
        best = select_best_adsorption_configuration(
            candidates,
            require_converged=False,
        )
        for row in rows:
            row["is_best_non_anomalous"] = bool(
                best is not None
                and row["configuration_id"] == best.configuration_id
            )
            row["arcas_best_non_anomalous_E_ads_eV"] = (
                None if best is None else best.adsorption_energy_eV
            )
            row["delta_best_non_anomalous_from_legacy_eV"] = (
                None
                if best is None
                else best.adsorption_energy_eV - row["legacy_E_ads_best_eV"]
            )
            del row["_configuration_result"]
    return output


def _relaxation_summary(
    campaign: Mapping[str, Any], calculations: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """mobility mask, 고정 원자 불변 여부와 수렴 상태를 함께 요약한다."""

    case_ids = {
        str(campaign["gamma_relaxation"]["case_id"]),
        str(campaign["adsorption_energy"]["case_id"]),
    }
    structure_config = StructureConfig.from_yaml()
    gamma_expected = {
        str(row["surface_id"]): int(
            np.count_nonzero(
                _load_slab(
                    campaign,
                    structure_config,
                    purpose="gamma",
                    surface_id=str(row["surface_id"]),
                )
                .to_atoms(copy=False)
                .get_tags()
                == 1
            )
        )
        for row in _rows_for_ranks(
            _sample_rows(campaign), campaign["gamma_relaxation"]["sample_ranks"]
        )
    }
    adsorbates = AdsorbateRepository()
    adsorption_expected = {
        str(row["configuration_id"]): len(
            adsorbates.get(int(row["adsorbate_id"]))
        )
        for row in _successful_adsorption_rows(campaign)
    }
    trajectory_rows = [
        frame
        for path in sorted(
            (_run_root(campaign) / "calculation_runs" / "trajectories").glob(
                "part-*.parquet"
            )
        )
        for frame in pq.read_table(path).to_pylist()
    ]
    frames_by_run: dict[str, list[dict[str, Any]]] = {}
    for frame in trajectory_rows:
        frames_by_run.setdefault(str(frame["run_id"]), []).append(frame)

    output = []
    for row in calculations:
        if row["case_id"] not in case_ids:
            continue
        mask = row["mobility_mask"] or []
        if len(mask) != int(row["natoms"]):
            raise RuntimeError("relaxation mobility mask length differs from natoms")
        frames = sorted(
            frames_by_run.get(str(row["run_id"]), []),
            key=lambda frame: int(frame["step"]),
        )
        if not frames:
            raise RuntimeError(f"relaxation has no trajectory: {row['run_id']}")
        initial = np.asarray(frames[0]["positions_A_flat"], dtype=float).reshape(-1, 3)
        final = np.asarray(frames[-1]["positions_A_flat"], dtype=float).reshape(-1, 3)
        mobile = np.asarray(mask, dtype=bool)
        fixed_atoms_unchanged = bool(np.array_equal(initial[~mobile], final[~mobile]))
        expected_mobile = (
            gamma_expected[str(row["structure_id"])]
            if row["case_id"] == campaign["gamma_relaxation"]["case_id"]
            else adsorption_expected[str(row["structure_id"])]
        )
        n_mobile = int(np.count_nonzero(mobile))
        output.append(
            {
                "structure_id": row["structure_id"],
                "case_id": row["case_id"],
                "method_id": row["method_id"],
                "status": row["status"],
                "converged": row["converged"],
                "n_steps": row["n_steps"],
                "energy_eV": row["energy_eV"],
                "fmax_eV_A": row["fmax_eV_A"],
                "natoms": row["natoms"],
                "n_mobile": n_mobile,
                "expected_n_mobile": expected_mobile,
                "mobility_matches_tag_policy": n_mobile == expected_mobile,
                "fixed_atoms_unchanged_exactly": fixed_atoms_unchanged,
            }
        )
    if not all(
        row["mobility_matches_tag_policy"]
        and row["fixed_atoms_unchanged_exactly"]
        for row in output
    ):
        raise RuntimeError("a relaxation violated its tag mobility contract")
    return output


def analyze(campaign: Mapping[str, Any]) -> None:
    """모든 Slurm 결과를 legacy 기준과 비교하고 machine-readable report를 만든다."""

    calculations = _calculation_rows(campaign)
    expected = 50 + 50 + 1 + 64 + 2 + 5 + 32
    if len(calculations) != expected:
        raise RuntimeError(
            f"analysis requires all {expected} calculations, found {len(calculations)}"
        )
    structure_config = StructureConfig.from_yaml()
    analysis_config = AnalysisConfig.from_yaml()
    analysis_root = _run_root(campaign) / "analysis"

    gamma_rows = _gamma_comparison(
        campaign, calculations, structure_config, analysis_config
    )
    _atomic_write_parquet(analysis_root / "gamma_50_comparison.parquet", gamma_rows)

    current_wulff, current_gamma_all = _current_wulff(
        campaign, calculations, structure_config, analysis_config
    )
    _atomic_write_parquet(analysis_root / "wulff_gamma_all_arcas.parquet", current_gamma_all)
    _atomic_write_parquet(analysis_root / "bulk_wulff_arcas.parquet", [current_wulff])
    legacy_path = Path(campaign["legacy_references"]["bulk_wulff_parquet"])
    legacy_table = pq.read_table(
        legacy_path, filters=[("bulk_id", "=", str(campaign["wulff"]["bulk_id"]))]
    )
    if legacy_table.num_rows != 1:
        raise RuntimeError("legacy bulk_wulff must contain exactly one target row")
    legacy_wulff = legacy_table.to_pylist()[0]
    scalar_rows, miller_rows = _wulff_comparisons(current_wulff, legacy_wulff)
    _atomic_write_parquet(analysis_root / "wulff_scalar_errors.parquet", scalar_rows)
    _atomic_write_parquet(analysis_root / "wulff_miller_errors.parquet", miller_rows)

    adsorption_rows = _adsorption_comparison(campaign, calculations)
    _atomic_write_parquet(
        analysis_root / "adsorption_32_comparison.parquet", adsorption_rows
    )
    relaxation_rows = _relaxation_summary(campaign, calculations)
    _atomic_write_parquet(analysis_root / "relaxation_summary.parquet", relaxation_rows)

    summary = {
        "calculation_count": len(calculations),
        "gamma_50": {
            "max_abs_bulk_per_atom_error_eV": max(
                row["abs_error_E_bulk_per_atom_eV"] for row in gamma_rows
            ),
            "max_abs_slab_error_eV": max(row["abs_error_E_slab_eV"] for row in gamma_rows),
            "max_abs_gamma_error_J_m2": max(
                row["abs_error_gamma_J_m2"] for row in gamma_rows
            ),
        },
        "gamma_top_tagging": {
            "policy": "ARCAS top tag retained",
            "legacy_difference": campaign["surface_tagging_check"][
                "gamma_legacy_difference_label"
            ],
        },
        "relaxation": {
            "gamma_count": sum(
                row["case_id"] == campaign["gamma_relaxation"]["case_id"]
                for row in relaxation_rows
            ),
            "adsorption_count": sum(
                row["case_id"] == campaign["adsorption_energy"]["case_id"]
                for row in relaxation_rows
            ),
            "gamma_converged_count": sum(
                row["case_id"] == campaign["gamma_relaxation"]["case_id"]
                and bool(row["converged"])
                for row in relaxation_rows
            ),
            "adsorption_converged_count": sum(
                row["case_id"] == campaign["adsorption_energy"]["case_id"]
                and bool(row["converged"])
                for row in relaxation_rows
            ),
            "converged_count": sum(bool(row["converged"]) for row in relaxation_rows),
            "mobility_contract_all_match": all(
                row["mobility_matches_tag_policy"] for row in relaxation_rows
            ),
            "fixed_atoms_all_unchanged_exactly": all(
                row["fixed_atoms_unchanged_exactly"] for row in relaxation_rows
            ),
        },
        "wulff": {
            "arcas_termination_count": len(current_gamma_all),
            "legacy_termination_count": int(
                pq.read_table(
                    Path(campaign["legacy_references"]["gamma_all_parquet"]),
                    filters=[("bulk_id", "=", str(campaign["wulff"]["bulk_id"]))],
                ).num_rows
            ),
            "stable_millers_match": all(row["stable_match"] for row in miller_rows),
            "max_abs_gamma_min_error_J_m2": max(
                row["abs_error_gamma_min_in_miller"]
                for row in miller_rows
                if row["abs_error_gamma_min_in_miller"] is not None
            ),
            "max_abs_gamma_hull_error_J_m2": max(
                row["abs_error_gamma_hull"]
                for row in miller_rows
                if row["abs_error_gamma_hull"] is not None
            ),
            "max_abs_gamma_hull_neighbors_error_J_m2": max(
                row["abs_error_gamma_hull_neighbors"]
                for row in miller_rows
                if row["abs_error_gamma_hull_neighbors"] is not None
            ),
        },
        "adsorption": {
            "placement_count": len(adsorption_rows),
            "reference_set_ids": sorted(
                {row["reference_set_id"] for row in adsorption_rows}
            ),
        },
    }
    _atomic_write_json(analysis_root / "summary.json", summary)
    report = f"""# ARCAS reference smoke 결과

이 보고서는 `{campaign['campaign']['campaign_id']}`의 실제 Slurm 계산 결과입니다.

## 계산 범위

- RPBE energy-only: Bulk 50, test gamma Slab 50, Wulff Bulk 1, 직접 생성한 Wulff gamma Slab 64
- RPBE gamma relaxation: 5개, `surface_only` (tag=1만 이동)
- RPBE-D3 adsorption relaxation: 32개, `adsorbate_only` (tag=2만 이동)
- gamma top tagging은 유지했습니다. legacy gamma DB의 tag 미저장은 `{campaign['surface_tagging_check']['gamma_legacy_difference_label']}`로 기록했습니다.
- adsorption surface는 CPU geometry preflight를 모두 통과한 sample rank `{campaign['adsorption_energy']['surface_sample_ranks']}`입니다.

## 핵심 비교

- 50개 Bulk 원자당 energy 최대 절대오차: {summary['gamma_50']['max_abs_bulk_per_atom_error_eV']:.9g} eV
- 50개 Slab energy 최대 절대오차: {summary['gamma_50']['max_abs_slab_error_eV']:.9g} eV
- 50개 gamma 최대 절대오차: {summary['gamma_50']['max_abs_gamma_error_J_m2']:.9g} J/m²
- Wulff termination 수: ARCAS {summary['wulff']['arcas_termination_count']}, legacy {summary['wulff']['legacy_termination_count']}
- Wulff stable/unstable Miller 판정 전부 일치: {summary['wulff']['stable_millers_match']}
- `gamma_min_in_miller` 최대 절대오차: {summary['wulff']['max_abs_gamma_min_error_J_m2']:.9g} J/m²
- `gamma_hull` 최대 절대오차: {summary['wulff']['max_abs_gamma_hull_error_J_m2']:.9g} J/m²
- `gamma_hull_neighbors` 최대 절대오차: {summary['wulff']['max_abs_gamma_hull_neighbors_error_J_m2']:.9g} J/m²
- gamma relaxation 수렴: {summary['relaxation']['gamma_converged_count']}/{summary['relaxation']['gamma_count']}
- adsorption relaxation 수렴: {summary['relaxation']['adsorption_converged_count']}/{summary['relaxation']['adsorption_count']} (미수렴 건은 YAML의 100 step에서 중단된 최종 상태와 energy를 보존)
- mobility mask와 tag 정책 전부 일치: {summary['relaxation']['mobility_contract_all_match']}
- 고정 원자의 초기/최종 좌표 exact 일치: {summary['relaxation']['fixed_atoms_all_unchanged_exactly']}

각 구조별 값과 signed error는 같은 디렉터리의 Parquet 파일에 저장했습니다. adsorption의 legacy 값은 같은 configuration의 정답이 아니라 기존 전체 configuration 중 best이므로, 새 4개 표본의 일치 판정이 아닌 참고 비교입니다. relaxation의 mobility mask와 고정 원자 좌표 불변 여부는 `relaxation_summary.parquet`에서 확인할 수 있습니다.
"""
    _atomic_write_text(analysis_root / "REPORT.md", report)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _parser() -> argparse.ArgumentParser:
    """사용자가 각 stage를 명확히 선택하는 command-line parser를 만든다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    subparsers.add_parser("energy")
    subparsers.add_parser("relax")
    adsorb_parser = subparsers.add_parser("adsorb")
    adsorb_parser.add_argument("--shard", type=int, required=True)
    subparsers.add_parser("analyze")
    subparsers.add_parser("pbc-audit")
    return parser


def main() -> None:
    """선택 stage만 실행하며 서로 다른 stage의 side effect를 섞지 않는다."""

    args = _parser().parse_args()
    campaign_path = args.campaign.expanduser().resolve()
    campaign = _load_campaign(campaign_path)
    if args.command == "prepare":
        prepare(campaign, campaign_path)
    elif args.command == "energy":
        energy(campaign)
    elif args.command == "relax":
        relax(campaign)
    elif args.command == "adsorb":
        adsorb(campaign, args.shard)
    elif args.command == "analyze":
        analyze(campaign)
    elif args.command == "pbc-audit":
        audit_adsorption_pbc(campaign)
    else:
        raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    main()
