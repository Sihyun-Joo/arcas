"""ASE 구조 DB에서 SevenNet-0 bulk reference pool을 준비한다.

이 파일은 물리 계산을 새로 구현하지 않는다. 구조 검증·비교 복사본 변환·SevenNet
계산·Tower VASP 저장 schema는 모두 ARCAS의 기존 기능을 호출하며, trajectory pool
(`traj_pool.py`)과는 입구(무엇을 읽어 frame으로 만드는가)만 다르다 (HEC 계획서 §4.3).
구조 DB의 전 row를 사용하므로 pool 단계 표본 추출이 없고, 표본 선택은 bundle 단계
(`selection.datapoints_per_group`)의 책임이다.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
from ase.db import connect

from arcas.calculations.execution import CalculationExecutor
from arcas.calculations.vasp.vasp_inputs import make_right_handed_cell_copy
from arcas.config import file_sha256
from arcas.storage import atoms_fingerprint, write_atomic_yaml
from arcas.storage.vasp_validation_repository import (
    VaspValidationRepository,
    structure_from_prepared_frame_row,
)
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.energy_force.frame_sampling import (
    order_frame_rows,
    partition_frame_rows,
)
from arcas.workflows.tower_vasp.energy_force.preparation import (
    ENERGY_FORCE_VALIDATION_CASE_ID,
    build_sevennet_result_rows,
    calculate_arcas_source_tree_fingerprint,
    copy_tower_vasp_config_snapshots,
)
from arcas.workflows.tower_vasp.energy_force.pool_lifecycle import (
    ReferencePoolConfig,
    reference_definition_sha256,
    require_prepared_source_tree,
    submit_gpu_shards,
    utc_now,
)


def _tower_config(config: ReferencePoolConfig) -> TowerVaspConfig:
    """structure_db 갈래인지 확인하며 immutable root config를 읽는다."""

    tower = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=config.tower_energy_force_config
    )
    if tower.energy_force.source_type != "structure_db":
        raise ValueError(
            "db_pool requires an energy-force config with source.type=structure_db; "
            f"got {tower.energy_force.source_type!r} — trajectory pool은 traj_pool을 사용한다"
        )
    return tower


def read_structure_db_rows(tower: TowerVaspConfig) -> tuple[dict[str, Any], ...]:
    """구조 DB의 전 row를 BULK prepared-frame row로 검증·변환한다.

    입력값
    ------
    tower
        ``source.type=structure_db``로 검증된 root config.

    기능
    ----
    row마다 선언된 kvp 키(frame ID·구조 hash·그룹 라벨·저장 SevenNet energy)를 읽고,
    TTT 주기성·유한 저장 energy·선언 라벨 소속·frame ID 유일성을 검사한 뒤
    right-handed 비교 복사본을 만들어 BULK 스키마 row로 만든다. bulk 원자는 전원
    tag=0("bulk-like atom"의 정의 그대로)이다.

    오류
    ----
    키 부재, TTF 주기성, 선언 밖 라벨, 중복 frame ID는 조용히 건너뛰지 않고 즉시
    중단한다 — 15,000개 중 하나라도 계약이 어긋나면 pool 전체를 만들지 않는다.
    """

    energy_force = tower.energy_force
    db_path = Path(energy_force.structure_db_path).expanduser().resolve()
    if not db_path.is_file():
        raise FileNotFoundError(db_path)
    db_stat = db_path.stat()
    required_keys = (
        energy_force.frame_id_key,
        energy_force.structure_hash_key,
        energy_force.source_label_key,
        energy_force.stored_energy_key,
    )
    declared_labels = set(energy_force.source_labels)
    database = connect(db_path)
    total_rows = database.count()
    rows: list[dict[str, Any]] = []
    seen_frame_ids: set[str] = set()
    for db_row in database.select():
        key_value_pairs = dict(db_row.key_value_pairs)
        missing = [key for key in required_keys if key not in key_value_pairs]
        if missing:
            raise ValueError(
                f"structure DB row id={db_row.id} lacks declared keys: {missing}"
            )
        frame_id = str(key_value_pairs[energy_force.frame_id_key])
        if frame_id in seen_frame_ids:
            raise ValueError(f"structure DB contains duplicate frame_id: {frame_id}")
        seen_frame_ids.add(frame_id)
        source_label = str(key_value_pairs[energy_force.source_label_key])
        if source_label not in declared_labels:
            raise ValueError(
                f"structure DB row {frame_id} has undeclared source label "
                f"{source_label!r} (declared: {sorted(declared_labels)})"
            )
        stored_energy = float(key_value_pairs[energy_force.stored_energy_key])
        if not np.isfinite(stored_energy):
            raise ValueError(f"stored SevenNet energy is not finite for {frame_id}")
        atoms = db_row.toatoms()
        if not all(atoms.pbc):
            raise ValueError(f"structure DB row {frame_id} is not fully periodic (TTT)")
        # bulk 원자는 전원 내부(bulk-like) 원자이므로 tag=0을 명시적으로 부여한다.
        atoms.set_tags(np.zeros(len(atoms), dtype=int))
        structure = AtomicStructure(atoms, structure_id=frame_id)
        comparison, permutation = make_right_handed_cell_copy(
            structure, tower.vasp_protocol
        )
        comparison_atoms = comparison.to_atoms(copy=False)
        rows.append(
            {
                "campaign_id": energy_force.campaign_id,
                "frame_id": frame_id,
                "source_label": source_label,
                "db_row_id": int(db_row.id),
                "structure_hash": str(
                    key_value_pairs[energy_force.structure_hash_key]
                ),
                "atomic_numbers": np.asarray(
                    comparison_atoms.numbers, dtype=np.int16
                ).tolist(),
                "atom_indices": np.arange(
                    len(comparison_atoms), dtype=np.int32
                ).tolist(),
                "tags": np.asarray(
                    comparison_atoms.get_tags(), dtype=np.int8
                ).tolist(),
                "comparison_positions_A": np.asarray(
                    comparison_atoms.positions, dtype=np.float64
                ).reshape(-1).tolist(),
                "comparison_cell_A": np.asarray(
                    comparison_atoms.cell.array, dtype=np.float64
                ).reshape(-1).tolist(),
                "comparison_pbc": np.asarray(
                    comparison_atoms.pbc, dtype=bool
                ).tolist(),
                "source_to_comparison_cell_basis_permutation": list(permutation),
                "primary_parity_included": True,
                "stored_sevennet_total_energy_eV": stored_energy,
                "source_db_path": str(db_path),
                "source_db_file_size": int(db_stat.st_size),
                "source_db_file_mtime_ns": int(db_stat.st_mtime_ns),
                "source_db_num_rows": int(total_rows),
                "comparison_content_sha256": atoms_fingerprint(comparison_atoms),
            }
        )
    if not rows:
        raise ValueError(f"structure DB has no rows: {db_path}")
    return tuple(rows)


def verify_stored_energy_agreement(
    prepared_rows: Sequence[Mapping[str, Any]],
    result_rows: Sequence[Mapping[str, Any]],
    tolerance_eV: float,
) -> None:
    """재계산 SevenNet energy를 DB 저장 스칼라와 전수 대조한다 (계획서 결정 10).

    목적은 구조 매핑·checkpoint 착오의 적발이다 — 착오라면 차이가 수 eV로 벌어지므로
    허용오차는 부동소수 비결정성 여유만 두면 된다. 하나라도 어긋나면 상위 위반 사례를
    보여 주며 중단하고, 결과를 조용히 기록하지 않는다.
    """

    if not np.isfinite(tolerance_eV) or tolerance_eV <= 0:
        raise ValueError("stored-energy tolerance must be a positive finite number")
    stored = {
        str(row["frame_id"]): float(row["stored_sevennet_total_energy_eV"])
        for row in prepared_rows
    }
    violations: list[tuple[str, float]] = []
    for result in result_rows:
        frame_id = str(result["frame_id"])
        if frame_id not in stored:
            raise ValueError(f"recomputed result has unknown frame_id: {frame_id}")
        difference = abs(float(result["energy_eV"]) - stored[frame_id])
        if not difference <= tolerance_eV:
            violations.append((frame_id, difference))
    if violations:
        violations.sort(key=lambda item: item[1], reverse=True)
        preview = ", ".join(
            f"{frame_id}: |dE|={difference:.6g} eV"
            for frame_id, difference in violations[:5]
        )
        raise RuntimeError(
            f"recomputed SevenNet energies disagree with the stored scalars for "
            f"{len(violations)} structures (tolerance={tolerance_eV:g} eV): {preview}"
        )


def prepare_reference_pool(config: ReferencePoolConfig) -> Path:
    """구조 DB 전 row를 계산 전 TTT 비교 구조 pool로 저장한다."""

    tower = _tower_config(config)
    if config.reference_pool_campaign.exists():
        raise FileExistsError(config.reference_pool_campaign)
    starting_source_hash, starting_source_entries = (
        calculate_arcas_source_tree_fingerprint(tower)
    )
    prepared_rows = read_structure_db_rows(tower)
    counts = Counter(str(row["source_label"]) for row in prepared_rows)
    missing_labels = sorted(
        set(tower.energy_force.source_labels).difference(counts)
    )
    if missing_labels:
        # 선언만 있고 실제 row가 없는 라벨은 metric 그룹을 공허하게 만들므로 거부한다.
        raise ValueError(f"declared source labels have no rows: {missing_labels}")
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
        structure_source="structure_db",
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
        "structure_source": "structure_db",
        "status": "prepared",
        "created_at_utc": utc_now(),
        "reference_datapoints_per_source_label": dict(counts),
        "prepared_frame_count": len(prepared_rows),
        "gpu_shard_count": config.gpu_shard_count,
        "comparison_pbc": list(tower.energy_force.comparison_pbc),
        "sevennet_method_id": tower.energy_force.sevennet_method_id,
        "stored_energy_tolerance_eV": tower.energy_force.stored_energy_tolerance_eV,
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
    """GPU 한 장에서 자기 shard의 SevenNet-0 full force를 계산하고 전수 대조한다."""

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
    all_rows = order_frame_rows(repository.read_prepared_frames().to_pylist())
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
            purpose="bulk_reference",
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
    # 결과를 저장하기 전에 DB 저장 스칼라와 전수 대조한다. 어긋난 결과가 pool에
    # 기록되는 일 자체를 막는다 (계획서 결정 10).
    verify_stored_energy_agreement(
        shard_rows,
        result_rows,
        float(tower.energy_force.stored_energy_tolerance_eV),
    )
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


def submit_structure_db_gpu_shards(config: ReferencePoolConfig) -> str:
    """이 CLI 파일을 실행 대상으로 지정해 GPU shard Slurm array를 제출한다."""

    return submit_gpu_shards(config, pool_script_path=Path(__file__))


def _parser() -> argparse.ArgumentParser:
    """세 단계(prepare/calculate-shard/submit)가 같은 config 인자를 쓰게 한다."""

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
        result = submit_structure_db_gpu_shards(config)
    print(result)


if __name__ == "__main__":
    main()
