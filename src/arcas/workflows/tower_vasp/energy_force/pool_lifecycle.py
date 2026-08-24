"""ReferencePool의 입력 계보와 무관한 공통 lifecycle.

trajectory pool(traj_pool)과 구조 DB pool(db_pool)이 함께 쓰는 workspace 설정,
정의 hash, source-tree 게이트와 Slurm 제출을 중립 소유처에 모은다 (2026-08-18 —
db_pool이 traj_pool 내부에 의존하던 구조의 해소). 입력별 차이(무엇을 읽어 frame으로
만드는가)는 각 pool 모듈에만 남는다.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from arcas.config import file_sha256, load_yaml_mapping, text_sha256
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.energy_force.preparation import (
    calculate_arcas_source_tree_fingerprint,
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
    slurm_script: Path
    log_directory: Path
    gpu_shard_count: int
    slurm_partition: str
    slurm_gpu_resource: str
    slurm_cpus_per_task: int
    slurm_memory: str
    slurm_walltime: str

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ReferencePoolConfig":
        """workspace YAML을 읽고 경로·표본 수·GPU 수의 모순을 시작 전에 거부한다."""

        source = Path(path).expanduser().resolve()
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError("unsupported reference-pool schema_version")
        paths = _mapping(document, "paths")
        calculation = _mapping(document, "calculation")
        slurm = _mapping(document, "slurm")
        config = cls(
            source_path=source,
            arcas_project_root=_path(paths, "arcas_project_root"),
            python_executable=_path(paths, "python_executable"),
            tower_energy_force_config=_path(paths, "tower_energy_force_config"),
            reference_pool_campaign=_path(paths, "reference_pool_campaign"),
            slurm_script=_path(paths, "slurm_script"),
            log_directory=_path(paths, "log_directory"),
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
        """잘못된 입력 경로나 GPU shard 자원을 계산 제출 전에 차단한다."""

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


def utc_now() -> str:
    """manifest와 shard 완료 문서가 같은 UTC 표기법을 사용하도록 한다."""

    return datetime.now(timezone.utc).isoformat()


def reference_definition_sha256(config: ReferencePoolConfig) -> str:
    """SevenNet pool을 바꾸는 값만 묶어 이후 VASP campaign과 분리한다.

    이후 VASP 표본 수나 bundle 출력 경로는 이미 계산한 pool을 바꾸지 않습니다. 반대로
    입력 Tower YAML, 표본 수, shard 수 또는 Python 실행 환경이 바뀌면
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


def require_prepared_source_tree(
    campaign_directory: Path,
    tower: TowerVaspConfig,
    config: ReferencePoolConfig,
    *,
    orchestrator_source_path: Path,
) -> str:
    """prepare 이후 ARCAS 계산 source가 바뀌었으면 혼합 campaign을 거부한다.

    trajectory pool과 구조 DB pool(db_pool)이 같은 검증을 공유한다. orchestrator는
    pool을 실제로 만든 CLI 파일이며, 호출자가 자기 파일 경로를 넘긴다.
    """

    manifest = load_yaml_mapping(campaign_directory / "manifest.yaml")
    expected = str(manifest.get("source_tree_sha256", ""))
    expected_orchestrator = str(manifest.get("orchestrator_source_sha256", ""))
    expected_definition = str(manifest.get("reference_definition_sha256", ""))
    actual, _ = calculate_arcas_source_tree_fingerprint(tower)
    actual_orchestrator = file_sha256(Path(orchestrator_source_path).resolve())
    if (
        not expected
        or actual != expected
        or not expected_orchestrator
        or actual_orchestrator != expected_orchestrator
        or not expected_definition
        or reference_definition_sha256(config) != expected_definition
    ):
        raise RuntimeError(
            "ARCAS source changed after reference-pool preparation; "
            "refusing to mix structures/results from different code snapshots"
        )
    return actual


def submit_gpu_shards(
    config: ReferencePoolConfig,
    *,
    pool_script_path: Path,
) -> str:
    """준비된 pool에 대해 GPU 1장짜리 Slurm array task를 제출한다.

    ``pool_script_path``는 Slurm이 실행할 pool CLI 파일이다. traj_pool과 db_pool이
    각자 자기 파일 경로를 명시적으로 넘긴다 — 이 중립 모듈은 어느 입력 계보의
    스크립트도 기본값으로 가정하지 않는다.
    """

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
            "ARCAS_POOL_SCRIPT=" + str(Path(pool_script_path).resolve()),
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


