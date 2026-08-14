"""누리온에서 Tower VASP bundle을 검증하고 PBS campaign을 제출한다."""

from __future__ import annotations

import getpass
import importlib.metadata
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from arcas.calculations.vasp.vasp_inputs import build_potcar_snapshot
from arcas.config import file_sha256
from arcas.storage import copy_atomic_file, write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.bundle import (
    copy_arcas_source_snapshot,
    extract_nurion_bundle,
    find_arcas_git_repository,
    git_remote_repository_name,
    read_clean_arcas_git_identity,
)
from arcas.workflows.tower_vasp.configuration import (
    NurionConfig,
    TowerVaspConfig,
    pbs_walltime_seconds,
)


def load_campaign_tower_vasp_config(campaign: Path) -> TowerVaspConfig:
    """bundle 계산 설정과 campaign에 고정된 누리온 runtime 설정을 함께 읽는다.

    누리온 외부 YAML 원본은 최초 제출 이후 다시 읽지 않습니다. controller와 worker가 같은
    runtime/nurion.yaml을 사용해야 실행 중 파일 수정으로 queue·retry 정책이 섞이지 않습니다.
    """

    config_directory = campaign / "configs"
    return TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=config_directory / "energy_force.yaml",
        nurion_config_path=campaign / "runtime/nurion.yaml",
        vasp_protocol_config_path=config_directory / "oc20_rpbe_d3_static.yaml",
        calculation_config_path=config_directory / "execution.yaml",
        anomaly_config_path=config_directory / "anomalies.yaml",
        method_registry_path=config_directory / "calculation_methods.yaml",
        batch_profile_path=config_directory / "execution_batch_profiles.yaml",
    )


def _snapshot_nurion_config(
    campaign: Path,
    source_config: NurionConfig,
) -> NurionConfig:
    """사용자가 지정한 누리온 YAML을 검증한 뒤 campaign에 byte-exact하게 고정한다."""

    target = campaign / "runtime/nurion.yaml"
    if target.is_file():
        if file_sha256(target) != source_config.source_sha256:
            raise RuntimeError(
                "existing campaign uses a different Nurion runtime configuration"
            )
    else:
        copy_atomic_file(source_config.source_path, target, replace_existing=False)
    snapshot_config = NurionConfig.from_yaml(target)
    if snapshot_config.source_sha256 != source_config.source_sha256:
        raise RuntimeError("Nurion runtime configuration changed while snapshotting")
    provenance_path = campaign / "provenance/nurion_config_snapshot.yaml"
    document = {
        "schema_version": 1,
        "source_path_at_submission": str(source_config.source_path),
        "campaign_snapshot_path": target.relative_to(campaign).as_posix(),
        "sha256": source_config.source_sha256,
        "policy_snapshot_date": source_config.policy_snapshot_date,
    }
    if provenance_path.is_file():
        existing = yaml.safe_load(provenance_path.read_text(encoding="utf-8"))
        if existing != document:
            raise RuntimeError("Nurion runtime configuration provenance is inconsistent")
    else:
        write_atomic_yaml(provenance_path, document, replace_existing=False)
    return snapshot_config


def _required_executable(value: str | Path, name: str) -> Path:
    """누리온 preflight executable이 절대 regular file인지 검사한다."""

    path = Path(value).expanduser().resolve()
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Nurion {name} executable is missing/not executable: {path}")
    return path


def _verified_arcas_checkout(campaign: Path) -> tuple[Path, dict[str, object]]:
    """현재 import된 ARCAS checkout이 bundle의 commit·repository와 같은지 검사한다."""

    import arcas

    manifest_path = campaign / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("arcas_source") if isinstance(manifest, dict) else None
    if not isinstance(expected, dict):
        raise ValueError("Tower VASP manifest lacks ARCAS Git provenance")
    arcas_path = Path(arcas.__file__).resolve()
    repository = find_arcas_git_repository(arcas_path)
    expected_source_root = (repository / "src/arcas").resolve()
    if not arcas_path.is_relative_to(expected_source_root):
        raise RuntimeError(
            "Tower VASP requires ARCAS from the checked-out repository. "
            "Install the exact commit with 'pip install -e .'."
        )
    actual = read_clean_arcas_git_identity(repository)
    if actual["commit"] != expected.get("commit"):
        raise RuntimeError(
            "ARCAS Git commit does not match the VASP bundle: "
            f"expected={expected.get('commit')}, actual={actual['commit']}"
        )
    if git_remote_repository_name(str(actual["remote_url"])) != (
        git_remote_repository_name(str(expected.get("remote_url", "")))
    ):
        raise RuntimeError("ARCAS Git origin repository does not match the VASP bundle")
    return repository, actual


def _nurion_preflight(campaign: Path, config: TowerVaspConfig) -> dict[str, Any]:
    """실제 누리온 runtime/POTCAR/PBS 신원을 검사하고 snapshot을 원자적으로 고정한다."""

    import shutil as system_shutil
    from ase.data import chemical_symbols

    arcas_repository, arcas_git = _verified_arcas_checkout(campaign)
    source_snapshot, _source_entries = copy_arcas_source_snapshot(
        arcas_repository,
        campaign / "runtime/arcas_source",
        expected_commit=str(arcas_git["commit"]),
    )
    configured_python = _required_executable(
        str(config.nurion.runtime["python_executable"]), "Python"
    )
    if Path(sys.executable).resolve() != configured_python:
        raise RuntimeError(
            "Nurion submission child is not running with configured Python: "
            f"runtime={Path(sys.executable).resolve()}, configured={configured_python}"
        )
    mpi_launcher = _required_executable(
        str(config.nurion.runtime["mpi_launcher"]), "MPI launcher"
    )
    vasp_environment = str(
        config.nurion.runtime["vasp_binary_environment_variable"]
    )
    potcar_environment = str(
        config.nurion.runtime["potcar_root_environment_variable"]
    )
    if vasp_environment not in os.environ or potcar_environment not in os.environ:
        raise RuntimeError(
            "Nurion preflight requires environment variables "
            f"{vasp_environment!r} and {potcar_environment!r}"
        )
    vasp_binary = _required_executable(os.environ[vasp_environment], "VASP")
    potcar_root = Path(os.environ[potcar_environment]).expanduser().resolve()
    if not potcar_root.is_dir():
        raise FileNotFoundError(f"Nurion POTCAR root is missing: {potcar_root}")
    scheduler_paths = {}
    for command in ("qsub", "qstat", "qdel"):
        found = system_shutil.which(command)
        if found is None:
            raise FileNotFoundError(f"Nurion scheduler command is missing: {command}")
        scheduler_paths[command] = str(_required_executable(found, command))
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Tower VASP validation requires the ARCAS 'validation' extra (matplotlib)"
        ) from exc

    repository = VaspValidationRepository.open_existing(campaign)
    atomic_numbers = sorted(
        {
            int(number)
            for row in repository.read_prepared_frames().to_pylist()
            for number in row["atomic_numbers"]
        }
    )
    symbols = [chemical_symbols[number] for number in atomic_numbers]
    potcar_snapshot = build_potcar_snapshot(
        symbols,
        config.vasp_protocol,
        potcar_root=potcar_root,
    )
    potcar_path = campaign / "provenance/potcar_snapshot.yaml"
    if potcar_path.exists():
        existing = yaml.safe_load(potcar_path.read_text(encoding="utf-8"))
        if existing != potcar_snapshot:
            raise RuntimeError("Nurion POTCAR identity changed after preflight")
    else:
        write_atomic_yaml(potcar_path, potcar_snapshot, replace_existing=False)
    runtime_snapshot = {
        "schema_version": 1,
        "python_executable": str(configured_python),
        "python_executable_sha256": file_sha256(configured_python),
        "python_version": sys.version.split()[0],
        "python_prefix": sys.prefix,
        "arcas_version": importlib.metadata.version("arcas"),
        "arcas_repository_directory": str(arcas_repository),
        "arcas_source_directory": str(source_snapshot),
        "arcas_git": arcas_git,
        "vasp_binary": str(vasp_binary),
        "vasp_binary_sha256": file_sha256(vasp_binary),
        "vasp_version_source": "each_worker_OUTCAR",
        "potcar_root": str(potcar_root),
        "mpi_launcher": str(mpi_launcher),
        "mpi_launcher_sha256": file_sha256(mpi_launcher),
        "mpi_arguments": list(config.nurion.runtime["mpi_arguments"]),
        "qsub_executable": scheduler_paths["qsub"],
        "qsub_executable_sha256": file_sha256(scheduler_paths["qsub"]),
        "qstat_executable": scheduler_paths["qstat"],
        "qstat_executable_sha256": file_sha256(scheduler_paths["qstat"]),
        "qdel_executable": scheduler_paths["qdel"],
        "qdel_executable_sha256": file_sha256(scheduler_paths["qdel"]),
        "user": getpass.getuser(),
        "dependency_versions": {
            name: importlib.metadata.version(name)
            for name in (
                "ase",
                "numpy",
                "pyarrow",
                "scipy",
                "pymatgen",
                "matplotlib",
            )
        },
    }
    runtime_path = campaign / "provenance/runtime_snapshot.yaml"
    if runtime_path.exists():
        existing = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        if existing != runtime_snapshot:
            raise RuntimeError("Nurion runtime identity changed after preflight")
    else:
        write_atomic_yaml(runtime_path, runtime_snapshot, replace_existing=False)
    return runtime_snapshot


def _register_bundle_tasks(campaign: Path, config: TowerVaspConfig) -> None:
    """입력 task table을 file queue에 정확히 한 번 등록한다."""

    from arcas.workflows.tower_vasp.runtime.task_queue import (
        TowerVaspFileQueue,
        TowerVaspTaskReference,
    )

    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.nurion.worker["queue_state_shard_count"]),
    )
    repository = VaspValidationRepository.open_existing(campaign)
    references = [
        TowerVaspTaskReference(
            task_id=row["task_id"],
            frame_id=row["frame_id"],
            vasp_protocol_id=row["vasp_protocol_id"],
            attempt=int(row["attempt"]),
            input_part_reference=row["input_part_reference"],
        )
        for row in repository.read_tasks().to_pylist()
    ]
    queue.register(references)


def submit_energy_force_validation_campaign(campaign_directory: str | Path) -> Path:
    """검증된 ARCAS checkout에서 preflight 후 controller를 정확히 한 번 제출한다."""

    from arcas.workflows.tower_vasp.runtime.controller import (
        make_tower_vasp_job_name,
        select_nurion_controller_queue,
    )
    from arcas.workflows.tower_vasp.runtime.pbs import (
        query_nurion_jobs,
        submit_nurion_job,
        write_controller_pbs_script,
    )

    campaign = Path(campaign_directory).expanduser().resolve()
    config = load_campaign_tower_vasp_config(campaign)
    runtime = _nurion_preflight(campaign, config)
    _register_bundle_tasks(campaign, config)
    submission_path = campaign / "submission.yaml"
    maximum_name = int(config.nurion.pbs["job_name_maximum_length"])
    job_name = make_tower_vasp_job_name(
        str(config.nurion.pbs["controller_job_name_prefix"]),
        config.energy_force.campaign_id,
        maximum_name,
    )
    if submission_path.is_file():
        state = yaml.safe_load(submission_path.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("invalid Tower VASP submission state")
        if state.get("status") == "submitted" and state.get("controller_job_id"):
            return campaign
        if state.get("status") == "submitting":
            grace = int(config.nurion.controller["submission_recovery_grace_s"])
            interval = int(config.nurion.controller["submission_recovery_polling_s"])
            deadline = time.time() + grace
            while True:
                jobs = query_nurion_jobs(
                    str(runtime["qstat_executable"]), user=getpass.getuser()
                )
                matches = [job for job in jobs if job.get("Job_Name") == job_name]
                if len(matches) == 1:
                    write_atomic_yaml(
                        submission_path,
                        {
                            **state,
                            "status": "submitted",
                            "controller_job_id": matches[0]["job_id"],
                            "recovered_after_ambiguous_window": True,
                        },
                        replace_existing=True,
                    )
                    return campaign
                if len(matches) > 1:
                    raise RuntimeError("multiple controller jobs match ambiguous submission")
                if time.time() >= deadline:
                    write_atomic_yaml(
                        submission_path,
                        {**state, "status": "submission_ambiguous"},
                        replace_existing=True,
                    )
                    raise RuntimeError(
                        "controller submission remains ambiguous; refusing duplicate qsub"
                    )
                time.sleep(interval)
        raise RuntimeError(f"Tower VASP submission is not resumable: {state.get('status')}")

    jobs = query_nurion_jobs(str(runtime["qstat_executable"]), user=getpass.getuser())
    selected_queue = select_nurion_controller_queue(jobs, config)
    if selected_queue is None:
        raise RuntimeError("no configured Nurion queue has room for the controller")
    launch_claim = campaign / "queue/submission_claim"
    launch_claim.mkdir()
    try:
        script = campaign / "launchers/controller-00001.pbs"
        controller_resources = {
            **dict(config.nurion.controller),
            "walltime": str(config.nurion.controller["walltime"]),
        }
        write_controller_pbs_script(
            script,
            job_name=job_name,
            queue_name=selected_queue,
            account=str(config.nurion.pbs["account"]),
            queue=config.nurion.queues[selected_queue],
            controller_resources=controller_resources,
            module_loads=config.nurion.runtime["module_loads"],
            python_executable=str(runtime["python_executable"]),
            arcas_source_directory=runtime["arcas_source_directory"],
            config_root=campaign / "configs",
            campaign_directory=campaign,
            walltime_seconds=pbs_walltime_seconds(
                str(config.nurion.controller["walltime"])
            ),
        )
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "submitting",
                "campaign_id": config.energy_force.campaign_id,
                "controller_job_name": job_name,
                "controller_queue": selected_queue,
                "controller_script": script.relative_to(campaign).as_posix(),
            },
            replace_existing=False,
        )
        job_id = submit_nurion_job(str(runtime["qsub_executable"]), script)
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "submitted",
                "campaign_id": config.energy_force.campaign_id,
                "controller_job_name": job_name,
                "controller_queue": selected_queue,
                "controller_script": script.relative_to(campaign).as_posix(),
                "controller_job_id": job_id,
            },
            replace_existing=True,
        )
    finally:
        launch_claim.rmdir()
    return campaign


def run_energy_force_validation(
    bundle_path: str | Path,
    campaign_parent_directory: str | Path,
    nurion_config_path: str | Path,
) -> Path:
    """누리온에서 bundle·외부 runtime YAML·Git을 검증하고 controller를 제출한다.

    반환 시점은 비동기 PBS controller가 제출된 시점입니다. 최종 result tgz는 controller가
    모든 task를 terminal로 확인한 뒤 별도로 생성합니다.
    """

    source_config = NurionConfig.from_yaml(nurion_config_path)
    campaign = extract_nurion_bundle(
        bundle_path,
        campaign_parent_directory,
        bundle_validation=source_config.bundle_validation,
    )
    _verified_arcas_checkout(campaign)
    _snapshot_nurion_config(campaign, source_config)
    return submit_energy_force_validation_campaign(campaign)



__all__ = [
    "load_campaign_tower_vasp_config",
    "run_energy_force_validation",
    "submit_energy_force_validation_campaign",
]
