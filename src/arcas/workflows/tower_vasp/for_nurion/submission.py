"""누리온에서 Tower VASP bundle을 검증하고 PBS campaign을 제출한다."""

from __future__ import annotations

import getpass
import importlib.metadata
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Literal, Mapping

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
    RUNTIME_SNAPSHOT_SCHEMA_VERSION,
    NurionConfig,
    TowerVaspConfig,
    load_campaign_runtime_snapshot,
    load_campaign_tower_vasp_config,
    pbs_walltime_seconds,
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
            raise RuntimeError(
                "Nurion runtime configuration provenance is inconsistent"
            )
    else:
        write_atomic_yaml(provenance_path, document, replace_existing=False)
    return snapshot_config


def _required_executable(value: str | Path, name: str) -> Path:
    """누리온 preflight executable이 절대 regular file인지 검사한다."""

    path = Path(value).expanduser().resolve()
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(
            f"Nurion {name} executable is missing/not executable: {path}"
        )
    return path


def _resolved_vasp_binaries(nurion: NurionConfig) -> dict[str, dict[str, str]]:
    """runtime YAML이 지정한 환경변수에서 variant별 VASP 실행파일을 해석해 신원을 만든다.

    두 variant가 같은 파일을 가리키면 설정 실수(예: 둘 다 vasp_std)이므로 거부한다 —
    Γ-only task가 조용히 느린 실행파일로 돌거나 그 반대가 되는 것을 막기 위해서다.
    """

    environment_names = nurion.runtime["vasp_binary_environment_variables"]
    missing = [name for name in environment_names.values() if name not in os.environ]
    if missing:
        raise RuntimeError(
            f"Nurion preflight requires VASP environment variables {sorted(missing)}"
        )
    resolved = {
        variant: _required_executable(os.environ[name], f"VASP {variant}")
        for variant, name in environment_names.items()
    }
    paths = list(resolved.values())
    if len(set(paths)) != len(paths):
        raise RuntimeError(
            "VASP binary variants must be different executables: "
            f"{ {variant: str(path) for variant, path in resolved.items()} }"
        )
    return {
        variant: {"path": str(path), "sha256": file_sha256(path)}
        for variant, path in resolved.items()
    }


def _require_unchanged_vasp_binaries(
    resolved: Mapping[str, Mapping[str, str]],
    original: Any,
) -> None:
    """복구 generation이 원 campaign과 같은 VASP 실행파일(경로·내용)인지 검사한다.

    실행파일이 바뀌면 같은 campaign 안에서 결과의 재현 근거가 달라지므로, MPI launcher와
    마찬가지로 recovery에서 교체를 허용하지 않는다.
    """

    if not isinstance(original, Mapping) or set(original) != set(resolved):
        raise RuntimeError("campaign runtime snapshot lacks VASP binary variants")
    for variant, identity in resolved.items():
        recorded = original[variant]
        if not _same_resolved_runtime_path(
            identity["path"], str(recorded["path"])
        ) or identity["sha256"] != str(recorded["sha256"]):
            raise RuntimeError(
                f"recovery cannot change the campaign VASP {variant} binary"
            )


def _same_resolved_runtime_path(first: str | Path, second: str | Path) -> bool:
    """symlink 표기가 달라도 같은 실제 runtime 파일이면 동일하다고 판정한다.

    최초 preflight는 ``resolve()``된 경로를 snapshot에 기록하지만 외부 YAML은 사람이 쓰는
    module symlink 경로를 유지합니다. 문자열 비교는 같은 실행 파일을 변경으로 오탐합니다.
    """

    return Path(first).expanduser().resolve() == Path(second).expanduser().resolve()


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


def _verified_recovery_checkout(campaign: Path) -> tuple[Path, dict[str, object]]:
    """원 campaign과 같은 Git repository의 clean 최신 checkout인지 검사한다.

    복구 목적은 수정된 새 commit을 별도 generation으로 고정하는 것이므로 최초 bundle
    commit과 같을 필요는 없습니다. Repository origin과 실제 import 위치는 엄격히 유지합니다.
    """

    import arcas

    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text(encoding="utf-8"))
    expected = manifest.get("arcas_source") if isinstance(manifest, dict) else None
    if not isinstance(expected, dict):
        raise ValueError("Tower VASP manifest lacks ARCAS Git provenance")
    arcas_path = Path(arcas.__file__).resolve()
    repository = find_arcas_git_repository(arcas_path)
    if not arcas_path.is_relative_to((repository / "src/arcas").resolve()):
        raise RuntimeError(
            "resume-campaign requires ARCAS from the active Git checkout"
        )
    actual = read_clean_arcas_git_identity(repository)
    if git_remote_repository_name(str(actual["remote_url"])) != (
        git_remote_repository_name(str(expected.get("remote_url", "")))
    ):
        raise RuntimeError("ARCAS Git origin repository does not match the campaign")
    return repository, actual


def _next_runtime_generation(campaign: Path) -> int:
    """최초 runtime을 generation 1로 보고 아직 쓰이지 않은 다음 번호를 반환한다."""

    root = campaign / "provenance/runtime_generations"
    observed = []
    if root.is_dir():
        for path in root.glob("generation-*.yaml"):
            try:
                observed.append(int(path.stem.removeprefix("generation-")))
            except ValueError as exc:
                raise ValueError(
                    f"invalid runtime generation filename: {path}"
                ) from exc
    return max((1, *observed)) + 1


def _create_recovery_runtime_generation(
    campaign: Path,
    source_config: NurionConfig,
    repository: Path,
    git_identity: dict[str, object],
) -> tuple[int, TowerVaspConfig, dict[str, Any]]:
    """새 코드·누리온 YAML·runtime 신원을 기존 generation과 분리해 고정한다."""

    source_document = yaml.safe_load(
        source_config.source_path.read_text(encoding="utf-8")
    )
    if not isinstance(source_document, dict) or source_document.get(
        "schema_version"
    ) not in {5, 6}:
        raise ValueError("resume-campaign requires a Nurion schema_version 5 or 6 YAML")
    original_path = campaign / "provenance/runtime_snapshot.yaml"
    original = yaml.safe_load(original_path.read_text(encoding="utf-8"))
    if (
        not isinstance(original, dict)
        or original.get("schema_version") != RUNTIME_SNAPSHOT_SCHEMA_VERSION
    ):
        raise ValueError("campaign original runtime snapshot is invalid")
    configured_python = Path(str(source_config.runtime["python_executable"])).resolve()
    if not _same_resolved_runtime_path(
        configured_python,
        str(original["python_executable"]),
    ):
        raise RuntimeError("recovery cannot change the campaign Python executable")
    if Path(sys.executable).resolve() != configured_python:
        raise RuntimeError(
            "resume-campaign is not running with configured Nurion Python"
        )
    if not _same_resolved_runtime_path(
        str(source_config.runtime["mpi_launcher"]),
        str(original["mpi_launcher"]),
    ):
        raise RuntimeError("recovery cannot change the campaign MPI launcher")
    if list(source_config.runtime["mpi_arguments"]) != list(original["mpi_arguments"]):
        raise RuntimeError("recovery cannot change the campaign MPI command template")
    _require_unchanged_vasp_binaries(
        _resolved_vasp_binaries(source_config), original.get("vasp_binaries")
    )

    generation = _next_runtime_generation(campaign)
    name = f"generation-{generation:04d}"
    source_root = campaign / "runtime/arcas_source_generations" / name
    source_root.mkdir(parents=True, exist_ok=False)
    config_path: Path | None = None
    runtime_path: Path | None = None
    try:
        source_snapshot, _entries = copy_arcas_source_snapshot(
            repository,
            source_root / "arcas_source",
            expected_commit=str(git_identity["commit"]),
        )
        config_root = campaign / "runtime/nurion_config_generations"
        config_root.mkdir(parents=True, exist_ok=True)
        config_path = config_root / f"{name}.yaml"
        copy_atomic_file(source_config.source_path, config_path, replace_existing=False)
        generation_config = load_campaign_tower_vasp_config(
            campaign,
            nurion_config_path=config_path,
        )

        runtime = {
            **original,
            "arcas_version": importlib.metadata.version("arcas"),
            "arcas_repository_directory": str(repository),
            "arcas_source_directory": str(source_snapshot),
            "arcas_git": git_identity,
            "runtime_generation": generation,
            "parent_runtime_snapshot": original_path.relative_to(campaign).as_posix(),
        }
        runtime_root = campaign / "provenance/runtime_generations"
        runtime_root.mkdir(parents=True, exist_ok=True)
        runtime_path = runtime_root / f"{name}.yaml"
        write_atomic_yaml(runtime_path, runtime, replace_existing=False)
    except Exception:
        if runtime_path is not None:
            runtime_path.unlink(missing_ok=True)
        if config_path is not None:
            config_path.unlink(missing_ok=True)
        shutil.rmtree(source_root, ignore_errors=True)
        raise
    return (
        generation,
        generation_config,
        {
            **runtime,
            "runtime_snapshot_path": str(runtime_path),
            "nurion_config_path": str(config_path),
        },
    )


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
    vasp_binaries = _resolved_vasp_binaries(config.nurion)
    potcar_environment = str(config.nurion.runtime["potcar_root_environment_variable"])
    if potcar_environment not in os.environ:
        raise RuntimeError(
            f"Nurion preflight requires environment variable {potcar_environment!r}"
        )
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
    capability_sha256 = None
    if getattr(config, "neb", None) is not None:
        from arcas.workflows.tower_vasp.neb import check_capabilities, neb_symbols

        symbols = list(neb_symbols(campaign))
        check_capabilities(campaign, config, vasp_binaries)
        capability_sha256 = file_sha256(campaign / "provenance/neb_capabilities.yaml")
    else:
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
        "schema_version": RUNTIME_SNAPSHOT_SCHEMA_VERSION,
        "python_executable": str(configured_python),
        "python_executable_sha256": file_sha256(configured_python),
        "python_version": sys.version.split()[0],
        "python_prefix": sys.prefix,
        "arcas_version": importlib.metadata.version("arcas"),
        "arcas_repository_directory": str(arcas_repository),
        "arcas_source_directory": str(source_snapshot),
        "arcas_git": arcas_git,
        # variant별 실행파일 신원. worker는 task 입력이 Γ-only이면 gamma를 고른다.
        "vasp_binaries": vasp_binaries,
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
    if capability_sha256 is not None:
        runtime_snapshot["neb_capabilities_sha256"] = capability_sha256
    runtime_path = campaign / "provenance/runtime_snapshot.yaml"
    if runtime_path.exists():
        existing = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
        if existing != runtime_snapshot:
            raise RuntimeError("Nurion runtime identity changed after preflight")
    else:
        write_atomic_yaml(runtime_path, runtime_snapshot, replace_existing=False)
    return {
        **runtime_snapshot,
        "runtime_snapshot_path": str(runtime_path),
        "nurion_config_path": str(campaign / "runtime/nurion.yaml"),
    }


def _register_bundle_tasks(campaign: Path, config: TowerVaspConfig) -> None:
    """입력 task table을 file queue에 정확히 한 번 등록한다."""

    from arcas.workflows.tower_vasp.for_nurion.task_queue import (
        TowerVaspFileQueue,
        TowerVaspTaskReference,
    )

    if getattr(config, "neb", None) is not None:
        from arcas.workflows.tower_vasp.neb import register_neb

        register_neb(campaign, config)
        return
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


def submit_tower_vasp_campaign(campaign_directory: str | Path) -> Path:
    """검증된 ARCAS checkout에서 preflight 후 controller를 정확히 한 번 제출한다."""

    from arcas.workflows.tower_vasp.for_nurion.controller import (
        make_tower_vasp_job_name,
        select_nurion_controller_queue,
    )
    from arcas.workflows.tower_vasp.for_nurion.pbs import (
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
        config.campaign_id,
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
                    raise RuntimeError(
                        "multiple controller jobs match ambiguous submission"
                    )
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
        raise RuntimeError(
            f"Tower VASP submission is not resumable: {state.get('status')}"
        )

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
            core_dump_limit_blocks=int(config.nurion.pbs["core_dump_limit_blocks"]),
            queue=config.nurion.queues[selected_queue],
            controller_resources=controller_resources,
            module_loads=config.nurion.runtime["module_loads"],
            python_executable=str(runtime["python_executable"]),
            arcas_source_directory=runtime["arcas_source_directory"],
            runtime_snapshot_path=runtime["runtime_snapshot_path"],
            nurion_config_path=runtime["nurion_config_path"],
            config_root=campaign / "configs",
            campaign_directory=campaign,
            walltime_seconds=pbs_walltime_seconds(
                str(config.nurion.controller["walltime"])
            ),
            automatic_restart_count=0,
        )
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "submitting",
                "campaign_id": config.campaign_id,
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
                "campaign_id": config.campaign_id,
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


def resume_tower_vasp_campaign(
    campaign_directory: str | Path,
    nurion_config_path: str | Path,
    *,
    expired_claim_action: Literal["retry", "fail"],
) -> Path:
    """멈춘 campaign을 새 runtime generation으로 안전하게 재개한다.

    ``retry``는 만료 claim을 새 attempt로 되돌리고, ``fail``은 사용자가 포기한 인프라
    실패로 확정합니다. 기존 source/config/runtime snapshot은 수정하지 않습니다.
    """

    from arcas.workflows.tower_vasp.for_nurion.controller import (
        _claim_dead,
        _native_occupied,
        _recovery_audit,
        _submit_next_controller,
        make_tower_vasp_job_name,
        select_nurion_controller_queue,
    )
    from arcas.workflows.tower_vasp.for_nurion.pbs import query_nurion_jobs
    from arcas.workflows.tower_vasp.for_nurion.task_queue import TowerVaspFileQueue

    if expired_claim_action not in {"retry", "fail"}:
        raise ValueError("expired_claim_action must be 'retry' or 'fail'")
    campaign = Path(campaign_directory).expanduser().resolve()
    if not campaign.is_dir():
        raise FileNotFoundError(campaign)
    source_config = NurionConfig.from_yaml(nurion_config_path)
    repository_root, git_identity = _verified_recovery_checkout(campaign)
    original_config = load_campaign_tower_vasp_config(
        campaign,
        nurion_config_path=campaign / "runtime/nurion.yaml",
    )
    original_runtime = load_campaign_runtime_snapshot(
        campaign,
        runtime_snapshot_path=campaign / "provenance/runtime_snapshot.yaml",
        nurion_config_path=campaign / "runtime/nurion.yaml",
    )
    jobs = query_nurion_jobs(
        str(original_runtime["qstat_executable"]),
        user=getpass.getuser(),
    )
    maximum_name = int(source_config.pbs["job_name_maximum_length"])
    expected_names = {
        make_tower_vasp_job_name(
            str(original_config.nurion.pbs[key]),
            original_config.campaign_id,
            int(original_config.nurion.pbs["job_name_maximum_length"]),
        )
        for key in ("controller_job_name_prefix", "worker_job_name_prefix")
    }
    expected_names.update(
        make_tower_vasp_job_name(
            str(source_config.pbs[key]),
            original_config.campaign_id,
            maximum_name,
        )
        for key in ("controller_job_name_prefix", "worker_job_name_prefix")
    )
    active_states = {"Q", "R", "H", "W", "T"}
    active_campaign_jobs = [
        job
        for job in jobs
        if job.get("Job_Name") in expected_names
        and job.get("job_state") in active_states
    ]
    if active_campaign_jobs:
        identifiers = [str(job.get("job_id")) for job in active_campaign_jobs]
        raise RuntimeError(
            "cannot resume while Tower VASP controller/worker jobs are active: "
            f"{identifiers}"
        )

    resume_claim = campaign / "queue/resume_claim"
    try:
        resume_claim.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(
            "another resume-campaign process owns this campaign"
        ) from exc
    try:
        generation, config, runtime = _create_recovery_runtime_generation(
            campaign,
            source_config,
            repository_root,
            git_identity,
        )
        queue = TowerVaspFileQueue(
            campaign,
            shard_count=int(config.nurion.worker["queue_state_shard_count"]),
        )
        result_repository = VaspValidationRepository.open_existing(campaign)
        native = getattr(config, "neb", None) is not None
        recovered = queue.recover_expired(
            lease_s=int(config.nurion.worker["lease_s"]),
            maximum_infrastructure_retries=int(
                config.nurion.worker["maximum_infrastructure_retries"]
            ),
            expired_claim_action=expired_claim_action,
            recovery_callback=lambda record: _recovery_audit(
                campaign, config, result_repository, record
            ),
            **(
                {"job_dead": lambda record: _claim_dead(campaign, runtime, record)}
                if native
                else {}
            ),
        )
        if native:
            worker_name = make_tower_vasp_job_name(
                str(config.nurion.pbs["worker_job_name_prefix"]),
                config.campaign_id,
                maximum_name,
            )
            if _native_occupied(campaign, config, runtime, jobs, queue, worker_name):
                raise RuntimeError(
                    "native worker allocation or submission remains active/unknown; refusing duplicate resume"
                )
        selected_queue = select_nurion_controller_queue(jobs, config)
        if selected_queue is None:
            raise RuntimeError(
                "no configured Nurion queue has room for resumed controller"
            )
        receipt_root = campaign / "provenance/resume_submissions"
        receipt_root.mkdir(parents=True, exist_ok=True)
        receipt_path = receipt_root / f"generation-{generation:04d}.yaml"
        receipt = {
            "schema_version": 1,
            "status": "submitting",
            "runtime_generation": generation,
            "expired_claim_action": expired_claim_action,
            "recovered_claim_count": len(recovered),
            "arcas_git": git_identity,
            "runtime_snapshot": Path(str(runtime["runtime_snapshot_path"]))
            .relative_to(campaign)
            .as_posix(),
            "nurion_config": Path(str(runtime["nurion_config_path"]))
            .relative_to(campaign)
            .as_posix(),
            "controller_queue": selected_queue,
        }
        write_atomic_yaml(receipt_path, receipt, replace_existing=False)
        job_id = _submit_next_controller(
            campaign,
            selected_queue,
            config,
            runtime,
            automatic_restart_count=0,
        )
        completed_receipt = {
            **receipt,
            "status": "submitted",
            "controller_job_id": job_id,
        }
        write_atomic_yaml(receipt_path, completed_receipt, replace_existing=True)
        submission_path = campaign / "submission.yaml"
        previous = yaml.safe_load(submission_path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            raise ValueError("invalid Tower VASP submission state")
        write_atomic_yaml(
            submission_path,
            {
                **previous,
                "status": "resumed",
                "latest_runtime_generation": generation,
                "controller_job_id": job_id,
                "controller_queue": selected_queue,
                "latest_resume_receipt": receipt_path.relative_to(campaign).as_posix(),
            },
            replace_existing=True,
        )
    finally:
        resume_claim.rmdir()
    return campaign


def run_tower_vasp_campaign(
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
    return submit_tower_vasp_campaign(campaign)


def submit_energy_force_validation_campaign(campaign_directory: str | Path) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 제출 함수로 전달한다.

    2026-09-01 이전 공개 이름과 외부 script를 깨뜨리지 않기 위한 compatibility wrapper이며,
    실제 preflight·queue 등록 구현은 :func:`submit_tower_vasp_campaign` 한 벌뿐입니다.
    """

    return submit_tower_vasp_campaign(campaign_directory)


def resume_energy_force_validation_campaign(
    campaign_directory: str | Path,
    nurion_config_path: str | Path,
    *,
    expired_claim_action: Literal["retry", "fail"],
) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 재개 함수로 전달한다."""

    return resume_tower_vasp_campaign(
        campaign_directory,
        nurion_config_path,
        expired_claim_action=expired_claim_action,
    )


def run_energy_force_validation(
    bundle_path: str | Path,
    campaign_parent_directory: str | Path,
    nurion_config_path: str | Path,
) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 실행 함수로 전달한다."""

    return run_tower_vasp_campaign(
        bundle_path,
        campaign_parent_directory,
        nurion_config_path,
    )


__all__ = [
    "load_campaign_runtime_snapshot",
    "load_campaign_tower_vasp_config",
    "run_energy_force_validation",
    "run_tower_vasp_campaign",
    "resume_energy_force_validation_campaign",
    "resume_tower_vasp_campaign",
    "submit_energy_force_validation_campaign",
    "submit_tower_vasp_campaign",
]
