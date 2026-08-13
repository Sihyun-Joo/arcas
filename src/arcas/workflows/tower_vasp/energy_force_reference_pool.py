"""대규모 AdsorbateSlab SevenNet full-force pool과 VASP 부분집합을 준비한다.

이 파일은 물리 계산을 새로 구현하지 않는다. DB_v5 복원, anomaly 판정, 비교 구조 변환,
SevenNet RPBE-D3 계산 및 Tower VASP schema는 모두 ARCAS 패키지의 기존 기능을 호출한다.
여기서는 큰 reference pool을 여러 GPU에 겹치지 않게 나누고, 그 결과에서 VASP 표본만 고른다.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pyarrow.parquet as pq

from arcas.calculations.execution import CalculationExecutor
from arcas.config import file_sha256, load_yaml_mapping, text_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.adsorption_trajectory_repository import (
    AdsorptionTrajectoryRepository,
)
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.energy_force_run import (
    _CASE_ID,
    _build_exact_wheel,
    _comparison_structures,
    _copy_config_snapshots,
    _sevennet_rows,
    _source_tree_fingerprint,
    _task_rows,
)
from arcas.workflows.tower_vasp.energy_force_sampling import (
    order_frame_rows,
    partition_frame_rows,
    select_energy_force_frames,
    select_frame_rows_by_adsorbate,
)
from arcas.workflows.tower_vasp.tower_vasp_bundle import create_nurion_bundle
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig
from arcas.workflows.tower_vasp.tower_vasp_worker import (
    _structure_from_prepared_row,
)


@dataclass(frozen=True, slots=True)
class ReferencePoolConfig:
    """표본 수, 결과 경로와 두-GPU Slurm 자원을 한 번 읽어 고정한다.

    물리 protocol은 Tower VASP/Calculation YAML의 책임이므로 이 객체에 복사하지 않습니다.
    이 객체는 reference pool 크기와 실행 자원처럼 이번 검증 campaign 고유 값만 가집니다.
    """

    source_path: Path
    arcas_project_root: Path
    python_executable: Path
    tower_energy_force_config: Path
    reference_pool_campaign: Path
    vasp_campaign: Path
    vasp_bundle: Path
    slurm_script: Path
    log_directory: Path
    vasp_datapoints_per_adsorbate: Mapping[str, int]
    vasp_selection_seed: int
    gpu_shard_count: int
    slurm_partition: str
    slurm_gpu_resource: str
    slurm_cpus_per_task: int
    slurm_memory: str
    slurm_walltime: str

    def __post_init__(self) -> None:
        """VASP 부분집합 mapping도 dataclass와 함께 수정 불가능하게 고정한다."""

        object.__setattr__(
            self,
            "vasp_datapoints_per_adsorbate",
            MappingProxyType(dict(self.vasp_datapoints_per_adsorbate)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ReferencePoolConfig":
        """workspace YAML을 읽고 경로·표본 수·GPU 수의 모순을 시작 전에 거부한다."""

        source = Path(path).expanduser().resolve()
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError("unsupported reference-pool schema_version")
        paths = _mapping(document, "paths")
        selection = _mapping(document, "selection")
        calculation = _mapping(document, "calculation")
        slurm = _mapping(document, "slurm")
        config = cls(
            source_path=source,
            arcas_project_root=_path(paths, "arcas_project_root"),
            python_executable=_path(paths, "python_executable"),
            tower_energy_force_config=_path(paths, "tower_energy_force_config"),
            reference_pool_campaign=_path(paths, "reference_pool_campaign"),
            vasp_campaign=_path(paths, "vasp_campaign"),
            vasp_bundle=_path(paths, "vasp_bundle"),
            slurm_script=_path(paths, "slurm_script"),
            log_directory=_path(paths, "log_directory"),
            vasp_datapoints_per_adsorbate={
                str(label): int(count)
                for label, count in _mapping(
                    selection, "vasp_datapoints_per_adsorbate"
                ).items()
            },
            vasp_selection_seed=int(selection["vasp_selection_seed"]),
            gpu_shard_count=int(calculation["gpu_shard_count"]),
            slurm_partition=str(slurm["partition"]),
            slurm_gpu_resource=str(slurm["gpu_resource"]),
            slurm_cpus_per_task=int(slurm["cpus_per_task"]),
            slurm_memory=str(slurm["memory"]),
            slurm_walltime=str(slurm["walltime"]),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """잘못된 표본 수나 GPU 2장 초과 요청을 계산 제출 전에 차단한다."""

        required_files = (
            self.python_executable,
            self.tower_energy_force_config,
            self.slurm_script,
            self.arcas_project_root / "pyproject.toml",
        )
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"reference-pool input files are missing: {missing}")
        if not self.python_executable.stat().st_mode & 0o111:
            raise PermissionError(f"Python is not executable: {self.python_executable}")
        if (
            not self.vasp_datapoints_per_adsorbate
            or min(self.vasp_datapoints_per_adsorbate.values()) < 1
        ):
            raise ValueError("vasp_datapoints_per_adsorbate must contain positive counts")
        if self.gpu_shard_count < 1:
            raise ValueError("gpu_shard_count must be positive")
        if not all(
            value.strip()
            for value in (
                self.slurm_partition,
                self.slurm_gpu_resource,
                self.slurm_memory,
                self.slurm_walltime,
            )
        ):
            raise ValueError("Slurm resource values cannot be empty")
        if self.slurm_cpus_per_task < 1:
            raise ValueError("slurm cpus_per_task must be positive")


def _mapping(document: Mapping[str, Any], key: str) -> dict[str, Any]:
    """필수 YAML section이 mapping인지 한 곳에서 검사한다."""

    value = document.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"reference-pool YAML requires mapping section {key!r}")
    return dict(value)


def _path(document: Mapping[str, Any], key: str) -> Path:
    """YAML의 명시 경로를 현재 작업 directory와 무관한 절대경로로 만든다."""

    value = document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"path value {key!r} must be a non-empty string")
    return Path(value).expanduser().resolve()


def _tower_config(config: ReferencePoolConfig) -> TowerVaspConfig:
    """ARCAS immutable root config를 읽고 VASP 부분집합이 pool 안에 드는지 검사한다."""

    tower = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=config.tower_energy_force_config
    )
    targets = dict(tower.energy_force.datapoints_per_adsorbate)
    requested = dict(config.vasp_datapoints_per_adsorbate)
    if not set(requested).issubset(targets):
        raise ValueError("VASP adsorbates must be a subset of the reference pool")
    too_large = {
        label: count
        for label, count in requested.items()
        if count > targets[label]
    }
    if too_large:
        raise ValueError(f"VASP datapoints exceed reference-pool targets: {too_large}")
    return tower


def _utc_now() -> str:
    """manifest와 shard 완료 문서가 같은 UTC 표기법을 사용하도록 한다."""

    return datetime.now(timezone.utc).isoformat()


def _reference_definition_sha256(config: ReferencePoolConfig) -> str:
    """SevenNet pool을 바꾸는 값만 묶어 VASP 부분집합 설정과 분리한다.

    VASP 50→3,000 변경이나 새 bundle 출력 경로는 이미 계산한 12,000개 pool을 바꾸지
    않습니다. 반대로 입력 Tower YAML, 표본 수, shard 수 또는 Python 실행 환경이 바뀌면
    두 GPU 결과를 한 pool로 합치면 안 되므로 이 식별값이 달라집니다.
    """

    values = (
        str(config.arcas_project_root),
        str(config.python_executable),
        file_sha256(config.python_executable),
        file_sha256(config.tower_energy_force_config),
        str(config.gpu_shard_count),
    )
    return text_sha256("\n".join(values))


def _require_prepared_source_tree(
    campaign_directory: Path,
    tower: TowerVaspConfig,
    config: ReferencePoolConfig,
) -> str:
    """prepare 이후 ARCAS 계산 source가 바뀌었으면 혼합 campaign을 거부한다."""

    manifest = load_yaml_mapping(campaign_directory / "manifest.yaml")
    expected = str(manifest.get("source_tree_sha256", ""))
    expected_orchestrator = str(manifest.get("orchestrator_source_sha256", ""))
    expected_definition = str(manifest.get("reference_definition_sha256", ""))
    actual, _ = _source_tree_fingerprint(tower)
    actual_orchestrator = file_sha256(Path(__file__).resolve())
    if (
        not expected
        or actual != expected
        or not expected_orchestrator
        or actual_orchestrator != expected_orchestrator
        or not expected_definition
        or _reference_definition_sha256(config) != expected_definition
    ):
        raise RuntimeError(
            "ARCAS source changed after reference-pool preparation; "
            "refusing to mix structures/results from different code snapshots"
        )
    return actual


def prepare_reference_pool(config: ReferencePoolConfig) -> Path:
    """trajectory에서 정상 목표 frame을 복원해 계산 전 TTT 구조 pool로 저장한다."""

    tower = _tower_config(config)
    if config.reference_pool_campaign.exists():
        raise FileExistsError(config.reference_pool_campaign)
    starting_source_hash, starting_source_entries = _source_tree_fingerprint(tower)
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
    _, prepared_rows = _comparison_structures(selected_frames, tower)
    ending_source_hash, ending_source_entries = _source_tree_fingerprint(tower)
    if (
        ending_source_hash != starting_source_hash
        or ending_source_entries != starting_source_entries
    ):
        raise RuntimeError(
            "ARCAS source changed while preparing the reference pool; no output was written"
        )
    repository = VaspValidationRepository.create_new(config.reference_pool_campaign)
    repository.write_prepared_frames("reference-pool", prepared_rows)
    _copy_config_snapshots(tower, config.reference_pool_campaign / "configs")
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
        "created_at_utc": _utc_now(),
        "reference_datapoints_per_adsorbate": expected,
        "prepared_frame_count": len(prepared_rows),
        "gpu_shard_count": config.gpu_shard_count,
        "sampling_summary": sampling_summary,
        "comparison_pbc": list(tower.energy_force.comparison_pbc),
        "sevennet_method_id": tower.energy_force.sevennet_method_id,
        "source_tree_sha256": starting_source_hash,
        "reference_definition_sha256": _reference_definition_sha256(config),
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
    _require_prepared_source_tree(config.reference_pool_campaign, tower, config)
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

    structures = tuple(_structure_from_prepared_row(row) for row in shard_rows)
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
            case_ids=_CASE_ID,
            run_numbers=1,
        )
    finally:
        executor.close()
    result_rows = _sevennet_rows(results, tower.energy_force.campaign_id)
    actual_frame_ids = {str(row["frame_id"]) for row in result_rows}
    if actual_frame_ids != expected_frame_ids:
        raise RuntimeError("SevenNet shard output frame IDs do not match its input")
    _require_prepared_source_tree(config.reference_pool_campaign, tower, config)
    written = repository.write_sevennet_results(part_name, result_rows)
    write_atomic_yaml(
        config.reference_pool_campaign
        / f"provenance/{part_name}.yaml",
        {
            "schema_version": 1,
            "shard_index": shard_index,
            "shard_count": config.gpu_shard_count,
            "frame_count": len(result_rows),
            "completed_at_utc": _utc_now(),
            "part_sha256": file_sha256(written),
        },
        replace_existing=False,
    )
    return written


def build_vasp_bundle(config: ReferencePoolConfig) -> Path:
    """완료된 12,000점 중 50점/종만 복사해 누리온 pilot tgz를 만든다."""

    tower = _tower_config(config)
    pool = VaspValidationRepository.open_existing(config.reference_pool_campaign)
    _require_prepared_source_tree(config.reference_pool_campaign, tower, config)
    frame_rows = order_frame_rows(pool.read_prepared_frames().to_pylist())
    result_rows = order_frame_rows(pool.read_sevennet_results().to_pylist())
    expected_total = sum(tower.energy_force.datapoints_per_adsorbate.values())
    frame_ids = {str(row["frame_id"]) for row in frame_rows}
    result_ids = {str(row["frame_id"]) for row in result_rows}
    if len(frame_rows) != expected_total or frame_ids != result_ids:
        raise RuntimeError(
            "reference pool is incomplete; both GPU shard parts must finish before VASP selection"
        )
    selected_frames = select_frame_rows_by_adsorbate(
        frame_rows,
        config.vasp_datapoints_per_adsorbate,
        config.vasp_selection_seed,
    )
    selected_ids = {str(row["frame_id"]) for row in selected_frames}
    result_by_id = {str(row["frame_id"]): row for row in result_rows}
    selected_results = tuple(result_by_id[frame_id] for frame_id in sorted(selected_ids))
    selected_structures = tuple(
        _structure_from_prepared_row(row) for row in selected_frames
    )
    task_rows = _task_rows(selected_structures, tower)

    if config.vasp_campaign.exists() or config.vasp_bundle.exists():
        raise FileExistsError(
            f"VASP campaign/bundle already exists: "
            f"{config.vasp_campaign}, {config.vasp_bundle}"
        )
    pilot = VaspValidationRepository.create_new(config.vasp_campaign)
    # ARCAS Tower task provenance가 가리키는 표준 part 이름을 그대로 사용합니다.
    pilot.write_prepared_frames("prepare", selected_frames)
    pilot.write_sevennet_results("prepare", selected_results)
    pilot.write_tasks("prepare", task_rows)
    _copy_config_snapshots(tower, config.vasp_campaign / "configs")
    shutil.copyfile(
        config.reference_pool_campaign / "manifest.yaml",
        config.vasp_campaign / "provenance/reference_pool_manifest.yaml",
    )
    shutil.copyfile(
        config.source_path,
        config.vasp_campaign / "provenance/reference_pool_config.yaml",
    )
    wheel = _build_exact_wheel(config.vasp_campaign / "package")
    selected_counts = Counter(str(row["adsorbate"]) for row in selected_frames)
    manifest = {
        "schema_version": 1,
        "validation_type": "energy_force",
        "campaign_id": tower.energy_force.campaign_id,
        "created_at_utc": _utc_now(),
        "status": "ready_for_nurion",
        "comparison": {
            "sevennet_method_id": tower.energy_force.sevennet_method_id,
            "sevennet_protocol_id": (
                tower.calculation.single_point.with_forces_protocol_id
            ),
            "vasp_method_id": tower.vasp_protocol.method_id,
            "vasp_protocol_id": tower.vasp_protocol.protocol_id,
            "source_pbc": list(tower.energy_force.source_pbc),
            "comparison_pbc": list(tower.energy_force.comparison_pbc),
            "primary_energy_target": "vasp_e0_per_atom_eV",
            "energy_unit": "eV/atom",
            "force_unit": "eV/A",
        },
        "sampling": {
            "reference_pool_frame_count": expected_total,
            "reference_datapoints_per_adsorbate": dict(
                tower.energy_force.datapoints_per_adsorbate
            ),
            "vasp_datapoints_per_adsorbate": dict(
                config.vasp_datapoints_per_adsorbate
            ),
            "vasp_selection_seed": config.vasp_selection_seed,
            "vasp_selected_counts": dict(selected_counts),
            "vasp_selected_frame_ids_sha256": text_sha256(
                "\n".join(sorted(selected_ids))
            ),
        },
        "counts": {
            "prepared_frames": len(selected_frames),
            "sevennet_results": len(selected_results),
            "vasp_tasks": len(task_rows),
        },
        "exact_wheel": {
            "filename": wheel.name,
            "sha256": file_sha256(wheel),
        },
    }
    write_atomic_yaml(
        config.vasp_campaign / "manifest.yaml",
        manifest,
        replace_existing=False,
    )
    bundle = create_nurion_bundle(
        config.vasp_campaign,
        config.vasp_bundle,
        tower,
    )
    pool_manifest = load_yaml_mapping(config.reference_pool_campaign / "manifest.yaml")
    write_atomic_yaml(
        config.reference_pool_campaign / "manifest.yaml",
        {
            **pool_manifest,
            "status": "complete",
            "completed_at_utc": _utc_now(),
            "sevennet_result_count": len(result_rows),
            "vasp_bundle": str(bundle),
            "vasp_selected_frame_count": len(selected_frames),
        },
        replace_existing=True,
    )
    return bundle


def submit_gpu_shards(config: ReferencePoolConfig) -> str:
    """준비된 pool에 대해 GPU 1장짜리 Slurm array 두 task만 제출한다."""

    VaspValidationRepository.open_existing(config.reference_pool_campaign)
    config.log_directory.mkdir(parents=True, exist_ok=True)
    upper = config.gpu_shard_count - 1
    array = f"0-{upper}%{config.gpu_shard_count}"
    environment = ",".join(
        (
            "ALL",
            f"ARCAS_PROJECT_ROOT={config.arcas_project_root}",
            f"ARCAS_PYTHON_BIN={config.python_executable}",
            f"ARCAS_POOL_CONFIG={config.source_path}",
            f"ARCAS_POOL_SCRIPT={Path(__file__).resolve()}",
        )
    )
    completed = subprocess.run(
        [
            "sbatch",
            f"--array={array}",
            f"--partition={config.slurm_partition}",
            f"--gres={config.slurm_gpu_resource}",
            f"--cpus-per-task={config.slurm_cpus_per_task}",
            f"--mem={config.slurm_memory}",
            f"--time={config.slurm_walltime}",
            f"--output={config.log_directory}/%x_%A_%a.out",
            f"--error={config.log_directory}/%x_%A_%a.err",
            f"--export={environment}",
            str(config.slurm_script),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _parser() -> argparse.ArgumentParser:
    """네 단계 CLI가 같은 config 인자를 사용하도록 parser를 한 곳에서 정의한다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    calculate = subparsers.add_parser("calculate-shard")
    calculate.add_argument("--shard-index", required=True, type=int)
    subparsers.add_parser("submit")
    subparsers.add_parser("build-vasp-bundle")
    return parser


def main() -> None:
    """CLI 인자를 해석하고 실제 단계 함수 하나만 실행한다."""

    arguments = _parser().parse_args()
    config = ReferencePoolConfig.from_yaml(arguments.config)
    if arguments.command == "prepare":
        result = prepare_reference_pool(config)
    elif arguments.command == "calculate-shard":
        result = calculate_gpu_shard(config, arguments.shard_index)
    elif arguments.command == "submit":
        result = submit_gpu_shards(config)
    else:
        result = build_vasp_bundle(config)
    print(result)


if __name__ == "__main__":
    main()
