"""대규모 AdsorbateSlab SevenNet full-force reference pool을 준비한다.

이 파일은 물리 계산을 새로 구현하지 않는다. DB_v5 복원, anomaly 판정, 비교 구조 변환,
SevenNet RPBE-D3 계산 및 Tower VASP schema는 모두 ARCAS 패키지의 기존 기능을 호출한다.
여기서는 큰 reference pool을 여러 GPU에 겹치지 않게 나누고 결과를 완성하는 일만 맡는다.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from arcas.calculations.execution import CalculationExecutor
from arcas.config import file_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.adsorption_traj_repository import (
    AdsorptionTrajectoryRepository,
)
from arcas.storage.vasp_validation_repository import (
    VaspValidationRepository,
    structure_from_prepared_frame_row,
)
from arcas.workflows.tower_vasp.energy_force.preparation import (
    ENERGY_FORCE_VALIDATION_CASE_ID,
    build_energy_force_comparison_structures,
    build_sevennet_result_rows,
    calculate_arcas_source_tree_fingerprint,
    copy_tower_vasp_config_snapshots,
)
from arcas.workflows.tower_vasp.energy_force.frame_sampling import (
    order_frame_rows,
    partition_frame_rows,
    select_energy_force_frames,
)
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.energy_force.pool_lifecycle import (
    ReferencePoolConfig,
    reference_definition_sha256,
    require_prepared_source_tree,
    submit_gpu_shards,
    utc_now,
)


def _tower_config(config: ReferencePoolConfig) -> TowerVaspConfig:
    """ReferencePool 생산에 사용할 ARCAS immutable root config를 읽는다."""

    return TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=config.tower_energy_force_config
    )


def prepare_reference_pool(config: ReferencePoolConfig) -> Path:
    """trajectory에서 정상 목표 frame을 복원해 계산 전 TTT 구조 pool로 저장한다."""

    tower = _tower_config(config)
    if config.reference_pool_campaign.exists():
        raise FileExistsError(config.reference_pool_campaign)
    starting_source_hash, starting_source_entries = (
        calculate_arcas_source_tree_fingerprint(tower)
    )
    source_repository = AdsorptionTrajectoryRepository(
        tower.energy_force.static_structure_path,
        tower.energy_force.trajectory_paths,
        campaign_tags_path=tower.energy_force.campaign_tags_path,
        source_pbc=tower.energy_force.source_pbc,
        maximum_cached_row_groups=tower.energy_force.maximum_cached_row_groups,
        maximum_row_group_uncompressed_bytes=(
            tower.energy_force.maximum_row_group_uncompressed_bytes
        ),
    )
    root_rng = np.random.Generator(np.random.PCG64(tower.energy_force.base_seed))
    selected_frames, sampling_summary = select_energy_force_frames(
        source_repository,
        tower.energy_force,
        tower.anomaly,
        root_rng,
    )
    counts = Counter(frame.adsorbate for frame in selected_frames)
    expected = dict(tower.energy_force.datapoints_per_adsorbate)
    if dict(counts) != expected:
        raise RuntimeError(
            f"reference sampling did not meet exact per-adsorbate quota: "
            f"expected={expected}, actual={dict(counts)}"
        )
    _, prepared_rows = build_energy_force_comparison_structures(
        selected_frames,
        tower,
    )
    ending_source_hash, ending_source_entries = (
        calculate_arcas_source_tree_fingerprint(tower)
    )
    if (
        ending_source_hash != starting_source_hash
        or ending_source_entries != starting_source_entries
    ):
        raise RuntimeError(
            "ARCAS source changed while preparing the reference pool; no output was written"
        )
    repository = VaspValidationRepository.create_new(
        config.reference_pool_campaign,
        calculation_type="energy_force_reference_pool",
    )
    repository.write_prepared_frames("reference-pool", prepared_rows)
    copy_tower_vasp_config_snapshots(
        tower,
        config.reference_pool_campaign / "configs",
    )
    shutil.copyfile(
        config.source_path,
        config.reference_pool_campaign / "provenance/reference_pool_config.yaml",
    )
    write_atomic_yaml(
        config.reference_pool_campaign / "provenance/source_files.yaml",
        {
            "schema_version": 1,
            "source_tree_sha256": starting_source_hash,
            "file_sha256": starting_source_entries,
        },
        replace_existing=False,
    )
    manifest = {
        "schema_version": 1,
        "campaign_id": tower.energy_force.campaign_id,
        "validation_type": "energy_force_reference_pool",
        "status": "prepared",
        "created_at_utc": utc_now(),
        "reference_datapoints_per_adsorbate": expected,
        "prepared_frame_count": len(prepared_rows),
        "gpu_shard_count": config.gpu_shard_count,
        "sampling_summary": sampling_summary,
        "comparison_pbc": list(tower.energy_force.comparison_pbc),
        "sevennet_method_id": tower.energy_force.sevennet_method_id,
        "source_tree_sha256": starting_source_hash,
        "reference_definition_sha256": reference_definition_sha256(config),
        "reference_pool_config_sha256": file_sha256(config.source_path),
        "orchestrator_source_sha256": file_sha256(Path(__file__).resolve()),
    }
    write_atomic_yaml(
        config.reference_pool_campaign / "manifest.yaml",
        manifest,
        replace_existing=False,
    )
    return config.reference_pool_campaign


def calculate_gpu_shard(config: ReferencePoolConfig, shard_index: int) -> Path:
    """Slurm이 배정한 GPU 한 장에서 자신의 6,000개 full force만 계산한다."""

    tower = _tower_config(config)
    repository = VaspValidationRepository.open_existing(
        config.reference_pool_campaign
    )
    require_prepared_source_tree(
        config.reference_pool_campaign,
        tower,
        config,
        orchestrator_source_path=Path(__file__),
    )
    all_rows = repository.read_prepared_frames().to_pylist()
    expected_total = sum(tower.energy_force.datapoints_per_adsorbate.values())
    if len(all_rows) != expected_total:
        raise RuntimeError(
            f"prepared reference count mismatch: expected={expected_total}, "
            f"actual={len(all_rows)}"
        )
    shard_rows = partition_frame_rows(
        all_rows,
        shard_index,
        config.gpu_shard_count,
    )
    expected_frame_ids = {str(row["frame_id"]) for row in shard_rows}
    part_name = f"gpu-shard-{shard_index:03d}"
    part_path = (
        config.reference_pool_campaign
        / "inputs/sevennet_results"
        / f"part-{part_name}.parquet"
    )
    if part_path.is_file():
        existing = set(
            str(value)
            for value in pq.read_table(part_path, columns=["frame_id"])[
                "frame_id"
            ].to_pylist()
        )
        if existing != expected_frame_ids:
            raise RuntimeError(f"existing shard result does not match shard {shard_index}")
        print(f"already complete: {part_path}")
        return part_path

    structures = tuple(structure_from_prepared_frame_row(row) for row in shard_rows)
    executor = CalculationExecutor(
        tower.energy_force.sevennet_method_id,
        config=tower.calculation,
        method_registry=tower.method_registry,
        profile_registry=tower.batch_profiles,
    )
    try:
        results = executor.single_point_with_forces(
            structures,
            purpose="adsorption",
            mobility="all",
            case_ids=ENERGY_FORCE_VALIDATION_CASE_ID,
            run_numbers=1,
        )
    finally:
        executor.close()
    result_rows = build_sevennet_result_rows(
        results,
        tower.energy_force.campaign_id,
    )
    actual_frame_ids = {str(row["frame_id"]) for row in result_rows}
    if actual_frame_ids != expected_frame_ids:
        raise RuntimeError("SevenNet shard output frame IDs do not match its input")
    require_prepared_source_tree(
        config.reference_pool_campaign,
        tower,
        config,
        orchestrator_source_path=Path(__file__),
    )
    written = repository.write_sevennet_results(part_name, result_rows)
    write_atomic_yaml(
        config.reference_pool_campaign
        / f"provenance/{part_name}.yaml",
        {
            "schema_version": 1,
            "shard_index": shard_index,
            "shard_count": config.gpu_shard_count,
            "frame_count": len(result_rows),
            "completed_at_utc": utc_now(),
            "part_sha256": file_sha256(written),
        },
        replace_existing=False,
    )
    return written


def _parser() -> argparse.ArgumentParser:
    """ReferencePool 내부 세 단계가 같은 config 인자를 사용하도록 parser를 정의한다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    calculate = subparsers.add_parser("calculate-shard")
    calculate.add_argument("--shard-index", required=True, type=int)
    subparsers.add_parser("submit")
    return parser


def main() -> None:
    """CLI 인자를 해석하고 실제 단계 함수 하나만 실행한다."""

    arguments = _parser().parse_args()
    config = ReferencePoolConfig.from_yaml(arguments.config)
    if arguments.command == "prepare":
        result = prepare_reference_pool(config)
    elif arguments.command == "calculate-shard":
        result = calculate_gpu_shard(config, arguments.shard_index)
    else:
        result = submit_gpu_shards(config, pool_script_path=Path(__file__))
    print(result)


if __name__ == "__main__":
    main()
