"""HPC 로그인 노드에서 Tower VASP bundle을 검증하고 campaign의 첫 controller를 제출한다."""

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
    extract_tower_vasp_bundle,
    find_arcas_git_repository,
    git_remote_repository_name,
    read_clean_arcas_git_identity,
)
from arcas.workflows.tower_vasp.configuration import (
    HPC_CONFIG_SCHEMA_VERSION,
    RUNTIME_SNAPSHOT_SCHEMA_VERSION,
    HpcConfig,
    TowerVaspConfig,
    load_campaign_runtime_snapshot,
    load_campaign_tower_vasp_config,
    walltime_seconds,
)
from arcas.workflows.tower_vasp.engine.scheduler import ACTIVE_STATES, scheduler_for


def _snapshot_hpc_config(
    campaign: Path,
    source_config: HpcConfig,
) -> HpcConfig:
    """사용자가 지정한 누리온 YAML을 검증한 뒤 campaign에 byte-exact하게 고정한다."""

    target = campaign / "runtime/hpc.yaml"
    if target.is_file():
        if file_sha256(target) != source_config.source_sha256:
            raise RuntimeError(
                "existing campaign uses a different Nurion runtime configuration"
            )
    else:
        copy_atomic_file(source_config.source_path, target, replace_existing=False)
    snapshot_config = HpcConfig.from_yaml(target)
    if snapshot_config.source_sha256 != source_config.source_sha256:
        raise RuntimeError("Nurion runtime configuration changed while snapshotting")
    provenance_path = campaign / "provenance/hpc_config_snapshot.yaml"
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


def _resolved_vasp_binaries(
    environment_names: Mapping[str, str],
) -> dict[str, dict[str, str]]:
    """queue runtime이 지정한 환경변수에서 variant별 VASP 실행파일을 해석해 신원을 만든다.

    두 variant가 같은 파일을 가리키면 설정 실수(예: 둘 다 vasp_std)이므로 거부한다 —
    Γ-only task가 조용히 느린 실행파일로 돌거나 그 반대가 되는 것을 막기 위해서다.
    다른 아키텍처의 실행파일도 공유 파일시스템에 있으면 경로·sha256을 고정할 수 있다
    (실행하지 않고 내용만 hash한다).
    """

    missing = [name for name in environment_names.values() if name not in os.environ]
    if missing:
        raise RuntimeError(
            f"preflight requires VASP environment variables {sorted(missing)}"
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


def _resolved_queue_runtime(hpc: HpcConfig, queue_name: str) -> dict[str, Any]:
    """queue runtime의 Python/MPI launcher/VASP 실행파일을 해석·hash해 snapshot 항목을 만든다."""

    runtime = hpc.queue_runtime(queue_name)
    python = _required_executable(
        str(runtime["python_executable"]), f"queue {queue_name!r} Python"
    )
    launcher = _required_executable(
        str(runtime["mpi_launcher"]), f"queue {queue_name!r} MPI launcher"
    )
    return {
        "python_executable": str(python),
        "python_executable_sha256": file_sha256(python),
        "mpi_launcher": str(launcher),
        "mpi_launcher_sha256": file_sha256(launcher),
        "mpi_arguments": list(runtime["mpi_arguments"]),
        "shell_prelude": list(runtime["shell_prelude"]),
        # {cpus_per_rank} token 값 (Slurm srun -c). queue 자원 키에서 가져와 snapshot에 고정한다.
        "cpus_per_rank": int(hpc.queues[queue_name]["cpus_per_rank"]),
        # variant별 실행파일 신원. worker는 task 입력이 Γ-only이면 gamma를 고른다.
        "vasp_binaries": _resolved_vasp_binaries(
            runtime["vasp_binary_environment_variables"]
        ),
    }


def _resolved_enabled_queue_runtimes(hpc: HpcConfig) -> dict[str, dict[str, Any]]:
    """enabled queue 전부의 runtime 신원을 queue 이름별로 만든다."""

    return {
        name: _resolved_queue_runtime(hpc, name)
        for name, queue in hpc.queues.items()
        if queue["enabled"]
    }


def _require_submission_python(
    hpc: HpcConfig, resolved: Mapping[str, Mapping[str, Any]]
):
    """이 process의 Python이 controller 후보 queue의 Python과 같은지 검사한다.

    controller script는 queue runtime의 Python을 실행하므로, 제출하는 쪽이 다른 환경이면
    controller가 import하는 ARCAS/의존성 버전이 preflight와 달라질 수 있다.
    """

    current = Path(sys.executable).resolve()
    for name in hpc.controller["queue_priority"]:
        configured = Path(str(resolved[str(name)]["python_executable"])).resolve()
        if current != configured:
            raise RuntimeError(
                "submission process is not running with the controller queue Python: "
                f"runtime={current}, queue {name!r} configured={configured}"
            )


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
    source_config: HpcConfig,
    repository: Path,
    git_identity: dict[str, object],
) -> tuple[int, TowerVaspConfig, dict[str, Any]]:
    """새 코드·누리온 YAML·runtime 신원을 기존 generation과 분리해 고정한다."""

    source_document = yaml.safe_load(
        source_config.source_path.read_text(encoding="utf-8")
    )
    if (
        not isinstance(source_document, dict)
        or source_document.get("schema_version") != HPC_CONFIG_SCHEMA_VERSION
    ):
        raise ValueError(
            f"resume-campaign requires an HPC schema_version {HPC_CONFIG_SCHEMA_VERSION} YAML"
        )
    original_path = campaign / "provenance/runtime_snapshot.yaml"
    original = yaml.safe_load(original_path.read_text(encoding="utf-8"))
    if (
        not isinstance(original, dict)
        or original.get("schema_version") != RUNTIME_SNAPSHOT_SCHEMA_VERSION
        or not isinstance(original.get("queues"), dict)
    ):
        raise ValueError("campaign original runtime snapshot is invalid")
    resolved_queues = _resolved_enabled_queue_runtimes(source_config)
    _require_submission_python(source_config, resolved_queues)
    # 원 campaign에 pin된 queue는 Python/launcher/명령 template/VASP 실행파일을 바꿀 수 없다.
    # 원 snapshot에 없던 queue(예: 나중에 enabled로 바꾼 queue)는 이 generation에서 새로 pin된다.
    for name, resolved in resolved_queues.items():
        recorded = original["queues"].get(name)
        if recorded is None:
            continue
        if not _same_resolved_runtime_path(
            resolved["python_executable"], str(recorded["python_executable"])
        ):
            raise RuntimeError(
                f"recovery cannot change the campaign Python executable of queue {name!r}"
            )
        if not _same_resolved_runtime_path(
            resolved["mpi_launcher"], str(recorded["mpi_launcher"])
        ):
            raise RuntimeError(
                f"recovery cannot change the campaign MPI launcher of queue {name!r}"
            )
        if list(resolved["mpi_arguments"]) != list(recorded["mpi_arguments"]):
            raise RuntimeError(
                f"recovery cannot change the campaign MPI command template of queue {name!r}"
            )
        _require_unchanged_vasp_binaries(
            resolved["vasp_binaries"], recorded.get("vasp_binaries")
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
        config_root = campaign / "runtime/hpc_config_generations"
        config_root.mkdir(parents=True, exist_ok=True)
        config_path = config_root / f"{name}.yaml"
        copy_atomic_file(source_config.source_path, config_path, replace_existing=False)
        generation_config = load_campaign_tower_vasp_config(
            campaign,
            hpc_config_path=config_path,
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
            "hpc_config_path": str(config_path),
        },
    )


def _hpc_preflight(campaign: Path, config: TowerVaspConfig) -> dict[str, Any]:
    """실제 누리온 runtime/POTCAR/PBS 신원을 검사하고 snapshot을 원자적으로 고정한다."""

    import shutil as system_shutil

    from ase.data import chemical_symbols

    arcas_repository, arcas_git = _verified_arcas_checkout(campaign)
    source_snapshot, _source_entries = copy_arcas_source_snapshot(
        arcas_repository,
        campaign / "runtime/arcas_source",
        expected_commit=str(arcas_git["commit"]),
    )
    queue_runtimes = _resolved_enabled_queue_runtimes(config.hpc)
    _require_submission_python(config.hpc, queue_runtimes)
    potcar_environment = str(config.hpc.runtime["potcar_root_environment_variable"])
    if potcar_environment not in os.environ:
        raise RuntimeError(
            f"preflight requires environment variable {potcar_environment!r}"
        )
    potcar_root = Path(os.environ[potcar_environment]).expanduser().resolve()
    if not potcar_root.is_dir():
        raise FileNotFoundError(f"POTCAR root is missing: {potcar_root}")
    scheduler = scheduler_for(config)
    scheduler_paths = {}
    for command in scheduler.required_commands():
        found = system_shutil.which(command)
        if found is None:
            raise FileNotFoundError(f"scheduler command is missing: {command}")
        scheduler_paths[command] = str(_required_executable(found, command))
    scheduler_facts = scheduler.preflight_snapshot(config.hpc, scheduler_paths)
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
        check_capabilities(
            campaign,
            config,
            {
                name: runtime["vasp_binaries"]
                for name, runtime in queue_runtimes.items()
            },
        )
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
        "site": str(config.hpc.site),
        "scheduler_kind": str(config.hpc.kind),
        # preflight를 실행한 Python(= controller 후보 queue의 Python). queue별 Python·launcher·
        # VASP 실행파일 신원은 queues.<name> 아래에 있고 worker는 자기 queue 항목을 읽는다.
        "submission_python_executable": str(Path(sys.executable).resolve()),
        "python_version": sys.version.split()[0],
        "python_prefix": sys.prefix,
        "arcas_version": importlib.metadata.version("arcas"),
        "arcas_repository_directory": str(arcas_repository),
        "arcas_source_directory": str(source_snapshot),
        "arcas_git": arcas_git,
        "queues": queue_runtimes,
        **scheduler_facts,
        "vasp_version_source": "each_worker_OUTCAR",
        "potcar_root": str(potcar_root),
        # scheduler 명령 경로와 sha256. adapter는 자기 명령 이름(qstat, squeue …)으로 찾는다.
        **{f"{command}_executable": path for command, path in scheduler_paths.items()},
        **{
            f"{command}_executable_sha256": file_sha256(path)
            for command, path in scheduler_paths.items()
        },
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
            raise RuntimeError("runtime identity changed after preflight")
    else:
        write_atomic_yaml(runtime_path, runtime_snapshot, replace_existing=False)
    return {
        **runtime_snapshot,
        "runtime_snapshot_path": str(runtime_path),
        "hpc_config_path": str(campaign / "runtime/hpc.yaml"),
    }


def _register_bundle_tasks(campaign: Path, config: TowerVaspConfig) -> None:
    """입력 task table을 file queue에 정확히 한 번 등록한다."""

    from arcas.workflows.tower_vasp.engine.task_queue import (
        TowerVaspFileQueue,
        TowerVaspTaskReference,
    )

    if getattr(config, "neb", None) is not None:
        from arcas.workflows.tower_vasp.neb import register_neb

        register_neb(campaign, config)
        return
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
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


def prepare_tower_vasp_campaign(campaign_directory: str | Path) -> dict[str, Any]:
    """controller 유무와 무관한 제출 준비(preflight와 task 등록)만 한다.

    입력값
    ------
    campaign_directory
        bundle을 풀고 HPC YAML snapshot을 고정한 campaign.

    기능
    ----
    runtime·POTCAR·scheduler 신원을 검사해 snapshot으로 고정하고(``_hpc_preflight``), 입력
    task를 file queue에 등록한다(``_register_bundle_tasks``). 두 단계 모두 기존 snapshot·등록과
    같으면 그대로 통과하므로 여러 번 불러도 결과가 같다.

    반환값
    ------
    preflight가 고정한 runtime snapshot mapping(``runtime_snapshot_path``·``hpc_config_path``
    포함).

    주의
    ----
    controller 제출과 분리한 이유는 controller job 없이 worker만 수동으로 내는 운용
    (worker-only)도 같은 검사·등록을 거쳐야 하기 때문이다.
    """

    campaign = Path(campaign_directory).expanduser().resolve()
    config = load_campaign_tower_vasp_config(campaign)
    runtime = _hpc_preflight(campaign, config)
    _register_bundle_tasks(campaign, config)
    return runtime


def submit_tower_vasp_campaign(
    campaign_directory: str | Path,
    *,
    controller: bool = True,
) -> Path:
    """검증된 ARCAS checkout에서 preflight 후 controller를 정확히 한 번 제출한다.

    ``controller=False``이면 preflight와 task 등록까지만 하고 ``submission.yaml``을
    ``status: worker_only``(``controller_job_id: null``)로 남긴다. worker는
    ``submit-worker``로 하나씩 수동 제출한다. 다시 불러도 결과가 같다.

    오류
    ----
    이미 controller로 제출한 campaign을 worker-only로, worker-only campaign을 controller로
    다시 제출하면 ``RuntimeError``다. 운용 방식 전환은 ``resume-campaign``이 새 runtime
    generation과 함께 기록한다.
    """

    from arcas.workflows.tower_vasp.engine.controller import (
        make_tower_vasp_job_name,
        select_controller_queue,
    )

    campaign = Path(campaign_directory).expanduser().resolve()
    config = load_campaign_tower_vasp_config(campaign)
    scheduler = scheduler_for(config)
    runtime = prepare_tower_vasp_campaign(campaign)
    submission_path = campaign / "submission.yaml"
    if not controller:
        if submission_path.is_file():
            state = yaml.safe_load(submission_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError("invalid Tower VASP submission state")
            if state.get("status") == "worker_only":
                return campaign
            raise RuntimeError(
                "campaign was already submitted with a controller "
                f"(status={state.get('status')}); use resume-campaign --no-controller"
            )
        # resume·수동 worker 제출이 이 파일을 읽으므로 controller가 없어도 남긴다.
        write_atomic_yaml(
            submission_path,
            {
                "schema_version": 1,
                "status": "worker_only",
                "campaign_id": config.campaign_id,
                "controller_queue": None,
                "controller_job_id": None,
            },
            replace_existing=False,
        )
        return campaign
    maximum_name = int(config.hpc.scheduler["job_name_maximum_length"])
    job_name = make_tower_vasp_job_name(
        str(config.hpc.scheduler["controller_job_name_prefix"]),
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
            grace = int(config.hpc.controller["submission_recovery_grace_s"])
            interval = int(config.hpc.controller["submission_recovery_polling_s"])
            deadline = time.time() + grace
            while True:
                jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
                matches = [job for job in jobs if job["name"] == job_name]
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
                        "controller submission remains ambiguous; "
                        "refusing duplicate submission"
                    )
                time.sleep(interval)
        if state.get("status") == "worker_only":
            raise RuntimeError(
                "worker-only campaign has no controller; "
                "use resume-campaign to attach one"
            )
        raise RuntimeError(
            f"Tower VASP submission is not resumable: {state.get('status')}"
        )

    jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
    selected_queue = select_controller_queue(jobs, config)
    if selected_queue is None:
        raise RuntimeError("no configured queue has room for the controller")
    launch_claim = campaign / "queue/submission_claim"
    launch_claim.mkdir()
    try:
        script = campaign / "launchers/controller-00001.pbs"
        scheduler.write_controller_script(
            script,
            job_name=job_name,
            queue_name=selected_queue,
            hpc=config.hpc,
            runtime=runtime,
            config_root=campaign / "configs",
            campaign_directory=campaign,
            walltime_seconds=walltime_seconds(str(config.hpc.controller["walltime"])),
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
        job_id = scheduler.submit(
            runtime,
            script,
            submit_host=config.hpc.queues[selected_queue].get("submit_host"),
        )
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
    hpc_config_path: str | Path,
    *,
    expired_claim_action: Literal["retry", "fail"],
    controller: bool = True,
) -> Path:
    """멈춘 campaign을 새 runtime generation으로 안전하게 재개한다.

    ``retry``는 만료 claim을 새 attempt로 되돌리고, ``fail``은 사용자가 포기한 인프라
    실패로 확정합니다. 기존 source/config/runtime snapshot은 수정하지 않습니다.

    ``controller=False``이면 새 generation 고정과 만료 claim 회수까지만 하고 controller를
    제출하지 않습니다. receipt의 ``controller_queue``·``controller_job_id``는 null이고
    ``submission.yaml``의 status는 ``worker_only``가 됩니다. 이후 worker는 ``submit-worker``가
    이 generation(``latest_resume_receipt``)으로 냅니다. worker-only campaign을 기본값
    (controller 있음)으로 resume해 controller 운용으로 되돌릴 수도 있습니다.
    """

    from arcas.workflows.tower_vasp.engine.controller import (
        _native_occupied,
        _submit_next_controller,
        make_tower_vasp_job_name,
        recover_expired_claims,
        select_controller_queue,
    )
    from arcas.workflows.tower_vasp.engine.task_queue import TowerVaspFileQueue

    if expired_claim_action not in {"retry", "fail"}:
        raise ValueError("expired_claim_action must be 'retry' or 'fail'")
    campaign = Path(campaign_directory).expanduser().resolve()
    if not campaign.is_dir():
        raise FileNotFoundError(campaign)
    source_config = HpcConfig.from_yaml(hpc_config_path)
    repository_root, git_identity = _verified_recovery_checkout(campaign)
    original_config = load_campaign_tower_vasp_config(
        campaign,
        hpc_config_path=campaign / "runtime/hpc.yaml",
    )
    original_runtime = load_campaign_runtime_snapshot(
        campaign,
        runtime_snapshot_path=campaign / "provenance/runtime_snapshot.yaml",
        hpc_config_path=campaign / "runtime/hpc.yaml",
    )
    scheduler = scheduler_for(original_config)
    jobs = scheduler.query_jobs(original_runtime, user=getpass.getuser())
    maximum_name = int(source_config.scheduler["job_name_maximum_length"])
    expected_names = {
        make_tower_vasp_job_name(
            str(original_config.hpc.scheduler[key]),
            original_config.campaign_id,
            int(original_config.hpc.scheduler["job_name_maximum_length"]),
        )
        for key in ("controller_job_name_prefix", "worker_job_name_prefix")
    }
    expected_names.update(
        make_tower_vasp_job_name(
            str(source_config.scheduler[key]),
            original_config.campaign_id,
            maximum_name,
        )
        for key in ("controller_job_name_prefix", "worker_job_name_prefix")
    )
    active_campaign_jobs = [
        job
        for job in jobs
        if job["name"] in expected_names and job["state"] in ACTIVE_STATES
    ]
    if active_campaign_jobs:
        identifiers = [str(job["job_id"]) for job in active_campaign_jobs]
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
            shard_count=int(config.hpc.worker["queue_state_shard_count"]),
        )
        result_repository = VaspValidationRepository.open_existing(campaign)
        native = getattr(config, "neb", None) is not None
        recovered = recover_expired_claims(
            campaign,
            config,
            queue,
            result_repository,
            scheduler,
            runtime,
            expired_claim_action=expired_claim_action,
        )
        if native:
            worker_name = make_tower_vasp_job_name(
                str(config.hpc.scheduler["worker_job_name_prefix"]),
                config.campaign_id,
                maximum_name,
            )
            if _native_occupied(campaign, scheduler, runtime, jobs, queue, worker_name):
                raise RuntimeError(
                    "native worker allocation or submission remains active/unknown; "
                    "refusing duplicate resume"
                )
        selected_queue = None
        if controller:
            selected_queue = select_controller_queue(jobs, config)
            if selected_queue is None:
                raise RuntimeError(
                    "no configured queue has room for resumed controller"
                )
        receipt_root = campaign / "provenance/resume_submissions"
        receipt_root.mkdir(parents=True, exist_ok=True)
        receipt_path = receipt_root / f"generation-{generation:04d}.yaml"
        receipt = {
            "schema_version": 1,
            "status": "submitting" if controller else "worker_only",
            "runtime_generation": generation,
            "expired_claim_action": expired_claim_action,
            "recovered_claim_count": len(recovered),
            "arcas_git": git_identity,
            "runtime_snapshot": Path(str(runtime["runtime_snapshot_path"]))
            .relative_to(campaign)
            .as_posix(),
            "hpc_config": Path(str(runtime["hpc_config_path"]))
            .relative_to(campaign)
            .as_posix(),
            "controller_queue": selected_queue,
        }
        # controller 모드 receipt는 기존 형식 그대로 두고, worker-only만 null을 명시한다.
        write_atomic_yaml(
            receipt_path,
            receipt if controller else {**receipt, "controller_job_id": None},
            replace_existing=False,
        )
        job_id = None
        if controller:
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
        # submit-worker는 latest_resume_receipt로 이 generation의 source·YAML을 찾는다.
        write_atomic_yaml(
            submission_path,
            {
                **previous,
                "status": "resumed" if controller else "worker_only",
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
    hpc_config_path: str | Path,
    *,
    controller: bool = True,
) -> Path:
    """HPC 로그인 노드에서 bundle·외부 runtime YAML·Git을 검증하고 controller를 제출한다.

    반환 시점은 비동기 controller가 제출된 시점입니다. 최종 결과 정리는 controller가 모든
    task를 terminal로 확인한 뒤 별도로 합니다. ``controller=False``이면 task 등록까지만 하고
    (``submit_tower_vasp_campaign`` 참고) 결과 정리(``_finalize``)도 사용자가 직접 실행합니다.
    """

    source_config = HpcConfig.from_yaml(hpc_config_path)
    campaign = extract_tower_vasp_bundle(
        bundle_path,
        campaign_parent_directory,
        bundle_validation=source_config.bundle_validation,
    )
    _verified_arcas_checkout(campaign)
    _snapshot_hpc_config(campaign, source_config)
    if controller:
        return submit_tower_vasp_campaign(campaign)
    return submit_tower_vasp_campaign(campaign, controller=False)


def submit_energy_force_validation_campaign(campaign_directory: str | Path) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 제출 함수로 전달한다.

    2026-09-01 이전 공개 이름과 외부 script를 깨뜨리지 않기 위한 compatibility wrapper이며,
    실제 preflight·queue 등록 구현은 :func:`submit_tower_vasp_campaign` 한 벌뿐입니다.
    """

    return submit_tower_vasp_campaign(campaign_directory)


def resume_energy_force_validation_campaign(
    campaign_directory: str | Path,
    hpc_config_path: str | Path,
    *,
    expired_claim_action: Literal["retry", "fail"],
) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 재개 함수로 전달한다."""

    return resume_tower_vasp_campaign(
        campaign_directory,
        hpc_config_path,
        expired_claim_action=expired_claim_action,
    )


def run_energy_force_validation(
    bundle_path: str | Path,
    campaign_parent_directory: str | Path,
    hpc_config_path: str | Path,
) -> Path:
    """기존 energy-force 호출자를 공통 Tower VASP 실행 함수로 전달한다."""

    return run_tower_vasp_campaign(
        bundle_path,
        campaign_parent_directory,
        hpc_config_path,
    )


__all__ = [
    "load_campaign_runtime_snapshot",
    "load_campaign_tower_vasp_config",
    "prepare_tower_vasp_campaign",
    "run_energy_force_validation",
    "run_tower_vasp_campaign",
    "resume_energy_force_validation_campaign",
    "resume_tower_vasp_campaign",
    "submit_energy_force_validation_campaign",
    "submit_tower_vasp_campaign",
]
