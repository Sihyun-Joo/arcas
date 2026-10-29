"""누리온 PBS worker pool을 task queue 상태에 맞춰 조정하는 controller."""

from __future__ import annotations

import getpass
import os
import time
from pathlib import Path
from typing import Literal, Mapping, Sequence

import yaml

from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.bundle import verify_arcas_source_snapshot
from arcas.workflows.tower_vasp.configuration import (
    TowerVaspConfig,
    load_campaign_runtime_snapshot,
    pbs_walltime_seconds,
)
from arcas.workflows.tower_vasp.for_nurion.pbs import (
    job_dead,
    query_nurion_jobs,
    submit_nurion_job,
    write_controller_pbs_script,
    write_worker_pbs_script,
)
from arcas.workflows.tower_vasp.for_nurion.task_queue import TowerVaspFileQueue


def _write_recovered_claim_failures(
    repository: VaspValidationRepository,
    campaign_id: str,
    records: Sequence[Mapping[str, object]],
) -> None:
    """hard kill로 worker가 기록하지 못한 lease 만료를 failure part로 보충한다."""

    for record in records:
        reference = dict(record["reference"])
        next_reference = dict(record["next_reference"])
        execution = dict(record.get("execution_provenance") or {})
        worker_id = str(record["worker_id"])
        attempt = int(reference["attempt"])
        task_id = str(reference["task_id"])
        provenance = {
            "worker_id": worker_id,
            "pbs_job_id": str(execution.get("pbs_job_id", "unknown")),
            "pbs_queue": str(execution.get("pbs_queue", "unknown")),
            "compute_architecture": str(
                execution.get("compute_architecture", "unknown")
            ),
            "pbs_select": int(execution.get("pbs_select", 0)),
            "mpiprocs_per_node": int(execution.get("mpiprocs_per_node", 0)),
            "ompthreads": int(execution.get("ompthreads", 0)),
            "mpi_ranks": int(execution.get("mpi_ranks", 0)),
            "compute_node_names": list(execution.get("compute_node_names", ())),
        }
        reason = str(record.get("reason", "expired_worker_lease"))
        repository.write_failure_part(
            text_sha256(f"failure:{task_id}:attempt-{attempt}:{reason}"),
            {
                "campaign_id": campaign_id,
                "stage": "worker_lease",
                "failure_category": "infrastructure",
                "task_id": task_id,
                "frame_id": str(reference["frame_id"]),
                "attempt": attempt,
                "calculation_failure_count": int(
                    next_reference["calculation_failure_count"]
                ),
                "infrastructure_retry_count": int(
                    next_reference["infrastructure_retry_count"]
                ),
                **provenance,
                "retryable": bool(record["retryable"]),
                "exception_type": "WorkerLeaseExpired",
                "message": (
                    "expired claim was abandoned by explicit resume policy"
                    if reason == "expired_claim_abandoned_by_user"
                    else "worker heartbeat lease expired before task commit"
                ),
                # lease 만료는 입력 사실을 모른다 — worker audit만 grid/variant를 갖는다.
                "kpoint_grid": None,
                "kpoint_centering": None,
                "vasp_binary_variant": None,
                "work_path": (f"work/{text_sha256(task_id)}/attempt-{attempt:02d}"),
            },
        )


def _claim_dead(
    campaign: Path, runtime: Mapping[str, object], record: Mapping[str, object]
) -> dict[str, object]:
    """scheduler 종료와 site가 남긴 같은 PBS allocation의 정리 근거를 함께 읽는다."""
    execution = dict(record.get("execution_provenance") or {})
    job_id = str(execution.get("pbs_job_id", ""))
    if not job_id or job_id == "unknown":
        return {"verified_dead": False, "reason": "missing_pbs_identity"}
    path = campaign / "provenance" / "mpi_cleanup" / f"{text_sha256(job_id)}.yaml"
    cleanup = (
        yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    )
    return job_dead(str(runtime["qstat_executable"]), job_id, cleanup=cleanup)


def _recovery_audit(
    campaign: Path,
    config: TowerVaspConfig,
    repository: VaspValidationRepository,
    record: Mapping[str, object],
) -> None:
    """native 소비/재개 근거와 legacy static failure row의 서로 다른 계약을 보존한다."""
    if getattr(config, "neb", None) is not None:
        from arcas.workflows.tower_vasp.neb import recover_neb

        recover_neb(campaign, config, record)
    else:
        _write_recovered_claim_failures(repository, config.campaign_id, (record,))


def _native_occupied(
    campaign: Path,
    config: TowerVaspConfig,
    runtime: Mapping[str, object],
    jobs: Sequence[Mapping[str, str]],
    queue: TowerVaspFileQueue,
    worker_job_name: str,
) -> int:
    """pending·unknown 제출과 아직 회수되지 않은 claim도 하나의 band allocation으로 센다."""
    occupied = {
        str(job["job_id"])
        for job in jobs
        if job.get("Job_Name") == worker_job_name
        and job.get("job_state") not in {"F", "C"}
    }
    claimed_ids = set()
    for claim in queue._iter_state_entries("claimed"):
        try:
            state = queue._read_document(claim / "state.yaml")
        except FileNotFoundError:
            continue
        job_id = str((state.get("execution_provenance") or {}).get("pbs_job_id", ""))
        if job_id:
            claimed_ids.add(job_id)
    occupied.update(claimed_ids)
    directory = campaign / "provenance" / "worker_submissions"
    for path in directory.glob("*.yaml") if directory.is_dir() else ():
        receipt = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            raise ValueError("invalid native worker submission receipt")
        if receipt.get("status") == "finished":
            continue
        job_id = receipt.get("pbs_job_id")
        if not job_id:
            occupied.add(f"unknown:{path.name}")
            continue
        job_id = str(job_id)
        if job_id in occupied:
            continue
        observed = next((job for job in jobs if job.get("job_id") == job_id), None)
        terminal = bool(
            observed
            and observed.get("job_state") in {"F", "C"}
            and "Exit_status" in observed
        )
        if observed is None:
            # live qstat에서 사라진 사실만으로는 끝났다고 할 수 없다.
            terminal = bool(
                job_dead(str(runtime["qstat_executable"]), job_id).get("terminal")
            )
        if terminal and job_id not in claimed_ids:
            write_atomic_yaml(
                path, {**receipt, "status": "finished"}, replace_existing=True
            )
        else:
            occupied.add(job_id)
    return len(occupied)


def _submit_native_worker(
    campaign: Path,
    runtime: Mapping[str, object],
    script: Path,
    worker_id: str,
    queue_name: str,
) -> str:
    """qsub 전에 durable receipt를 남겨 응답 유실을 다음 제출로 덮지 못하게 한다."""
    directory = campaign / "provenance" / "worker_submissions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{worker_id}.yaml"
    receipt = {
        "schema_version": 1,
        "status": "submitting",
        "worker_id": worker_id,
        "script": script.relative_to(campaign).as_posix(),
        "pbs_queue": queue_name,
    }
    write_atomic_yaml(path, receipt, replace_existing=False)
    try:
        job_id = submit_nurion_job(str(runtime["qsub_executable"]), script)
    except Exception:
        write_atomic_yaml(path, {**receipt, "status": "unknown"}, replace_existing=True)
        raise
    write_atomic_yaml(
        path,
        {**receipt, "status": "submitted", "pbs_job_id": job_id},
        replace_existing=True,
    )
    return job_id


def make_tower_vasp_job_name(
    prefix: str,
    campaign_id: str,
    maximum_length: int,
) -> str:
    """role prefix와 campaign digest가 모두 남는 PBS job name을 만든다.

    긴 ``arcas_tv_worker``를 앞에서 단순 절단하면 controller의 ``arcas_tv_ctrl``과 둘 다
    ``arcas_tv``가 됩니다. 앞 token의 첫 글자와 마지막 role token을 결합해 worker/controller가
    짧은 이름에서도 구분되게 합니다. 같은 campaign의 worker들은 같은 PBS name을 공유하며
    worker ID는 queue log에 별도로 남습니다.
    """

    digest = text_sha256(f"{campaign_id}:{prefix}")[:6]
    available = maximum_length - len(digest) - 1
    if available < 1:
        raise ValueError("PBS job-name limit is too short for stable digest")
    tokens = tuple(value for value in prefix.split("_") if value)
    compact = (
        "".join(value[0] for value in tokens[:-1]) + tokens[-1]
        if len(tokens) > 1
        else prefix
    )
    return f"{compact[:available]}_{digest}"


def _active_queue_jobs(
    queue_name: str,
    jobs: Sequence[Mapping[str, str]],
) -> tuple[Mapping[str, str], ...]:
    """PBS가 아직 terminal로 보지 않는 해당 queue의 사용자 job만 반환한다."""

    active_states = {"Q", "R", "H", "W", "T"}
    return tuple(
        job
        for job in jobs
        if job.get("queue") == queue_name and job.get("job_state") in active_states
    )


def _user_queue_free_slots(
    queue_name: str,
    jobs: Sequence[Mapping[str, str]],
    config: TowerVaspConfig,
) -> int:
    """관측된 PBS queued 한도에서 현재 사용자의 active job을 뺀 여유를 반환한다."""

    queue = config.nurion.queues[queue_name]
    maximum = int(queue["maximum_queued_jobs_per_user"])
    return max(0, maximum - len(_active_queue_jobs(queue_name, jobs)))


def select_nurion_controller_queue(
    jobs: Sequence[Mapping[str, str]],
    config: TowerVaspConfig,
) -> str | None:
    """계산하지 않는 controller의 독립 queue 우선순위에서 빈 slot을 찾는다."""

    for name in config.nurion.controller["queue_priority"]:
        if _user_queue_free_slots(str(name), jobs, config) > 0:
            return str(name)
    return None


def select_nurion_worker_queue(
    jobs: Sequence[Mapping[str, str]],
    config: TowerVaspConfig,
    *,
    worker_job_name: str,
    controller_queue: str | None,
) -> str | None:
    """bundle의 queue별 campaign 한도와 PBS 사용자 한도를 함께 지킨다.

    Queue 목록 순서가 worker 제출 우선순위입니다. Controller와 같은 queue에서는 다음
    controller handoff가 막히지 않도록 YAML self-reserve만큼 사용자 queued slot을 남깁니다.
    """

    if getattr(config, "neb", None) is not None:
        active = sum(
            job.get("Job_Name") == worker_job_name
            and job.get("job_state") not in {"F", "C"}
            for job in jobs
        )
        if active >= int(config.nurion.neb["maximum_active_band_jobs"]):
            return None
    for item in config.nurion.worker["queue_plan"]:
        name = str(item["queue_name"])
        queue_jobs = _active_queue_jobs(name, jobs)
        campaign_jobs = sum(
            job.get("Job_Name") == worker_job_name for job in queue_jobs
        )
        campaign_free = int(item["maximum_active_worker_jobs"]) - campaign_jobs
        user_free = _user_queue_free_slots(name, jobs, config)
        if controller_queue == name:
            user_free -= int(config.nurion.controller["self_reserve"])
        if min(campaign_free, user_free) > 0:
            return name
    return None


def _write_next_worker_script(
    campaign: Path,
    queue_name: str,
    config: TowerVaspConfig,
    runtime: Mapping[str, object],
) -> tuple[Path, str]:
    """겹치지 않는 worker ID/script path를 찾아 PBS script 하나를 쓴다."""

    existing = len(tuple((campaign / "launchers").glob("worker-*.pbs")))
    worker_id = f"worker-{existing + 1:05d}"
    script = campaign / "launchers" / f"worker-{existing + 1:05d}.pbs"
    queue = config.nurion.queues[queue_name]
    write_worker_pbs_script(
        script,
        job_name=make_tower_vasp_job_name(
            str(config.nurion.pbs["worker_job_name_prefix"]),
            config.campaign_id,
            int(config.nurion.pbs["job_name_maximum_length"]),
        ),
        queue_name=queue_name,
        account=str(config.nurion.pbs["account"]),
        core_dump_limit_blocks=int(config.nurion.pbs["core_dump_limit_blocks"]),
        queue=queue,
        module_loads=config.nurion.runtime["module_loads"],
        python_executable=str(runtime["python_executable"]),
        arcas_source_directory=str(runtime["arcas_source_directory"]),
        runtime_snapshot_path=str(runtime["runtime_snapshot_path"]),
        nurion_config_path=str(runtime["nurion_config_path"]),
        config_root=campaign / "configs",
        campaign_directory=campaign,
        worker_id=worker_id,
        walltime_seconds=pbs_walltime_seconds(str(queue["walltime"])),
    )
    return script, worker_id


def _submit_next_controller(
    campaign: Path,
    queue_name: str,
    config: TowerVaspConfig,
    runtime: Mapping[str, object],
    *,
    automatic_restart_count: int = 0,
) -> str:
    """walltime handoff용 새 controller script/job을 제출한다."""

    index = len(tuple((campaign / "launchers").glob("controller-*.pbs"))) + 1
    script = campaign / "launchers" / f"controller-{index:05d}.pbs"
    resources = {
        **dict(config.nurion.controller),
        "walltime": str(config.nurion.controller["walltime"]),
    }
    write_controller_pbs_script(
        script,
        job_name=make_tower_vasp_job_name(
            str(config.nurion.pbs["controller_job_name_prefix"]),
            config.campaign_id,
            int(config.nurion.pbs["job_name_maximum_length"]),
        ),
        queue_name=queue_name,
        account=str(config.nurion.pbs["account"]),
        core_dump_limit_blocks=int(config.nurion.pbs["core_dump_limit_blocks"]),
        queue=config.nurion.queues[queue_name],
        controller_resources=resources,
        module_loads=config.nurion.runtime["module_loads"],
        python_executable=str(runtime["python_executable"]),
        arcas_source_directory=str(runtime["arcas_source_directory"]),
        runtime_snapshot_path=str(runtime["runtime_snapshot_path"]),
        nurion_config_path=str(runtime["nurion_config_path"]),
        config_root=campaign / "configs",
        campaign_directory=campaign,
        walltime_seconds=pbs_walltime_seconds(
            str(config.nurion.controller["walltime"])
        ),
        automatic_restart_count=automatic_restart_count,
    )
    return submit_nurion_job(str(runtime["qsub_executable"]), script)


def resubmit_tower_vasp_controller_after_failure(
    campaign_directory: str | Path,
    tower_config: TowerVaspConfig,
    error: Exception,
) -> str | None:
    """예상하지 못한 controller 실패를 기록하고 YAML 한도 안에서 한 번 재제출한다.

    반환값이 job ID이면 후속 controller가 제출된 것입니다. ``None``이면 자동 재시작 예산이
    소진되어 사용자가 공개 ``resume-campaign`` 명령으로 상태를 확인해야 합니다.
    """

    campaign = Path(campaign_directory).expanduser().resolve()
    runtime = load_campaign_runtime_snapshot(campaign)
    current_count = int(
        os.environ.get("ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT", "0")
    )
    maximum = int(tower_config.nurion.controller["maximum_automatic_restarts"])
    pbs_job_id = str(os.environ.get("PBS_JOBID", f"local-{os.getpid()}"))
    receipt_root = campaign / "provenance/controller_failures"
    receipt_root.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_root / f"{text_sha256(pbs_job_id)}.yaml"
    receipt = {
        "schema_version": 1,
        "failed_controller_job_id": pbs_job_id,
        "automatic_restart_count": current_count,
        "maximum_automatic_restarts": maximum,
        "exception_type": type(error).__name__,
        "message": str(error),
    }
    if current_count >= maximum:
        write_atomic_yaml(
            receipt_path,
            {**receipt, "status": "manual_resume_required"},
            replace_existing=True,
        )
        return None
    jobs = query_nurion_jobs(
        str(runtime["qstat_executable"]),
        user=getpass.getuser(),
    )
    selected = select_nurion_controller_queue(jobs, tower_config)
    if selected is None:
        write_atomic_yaml(
            receipt_path,
            {**receipt, "status": "no_queue_slot_for_automatic_restart"},
            replace_existing=True,
        )
        return None
    try:
        successor = _submit_next_controller(
            campaign,
            selected,
            tower_config,
            runtime,
            automatic_restart_count=current_count + 1,
        )
    except Exception as submit_error:
        write_atomic_yaml(
            receipt_path,
            {
                **receipt,
                "status": "automatic_restart_submission_failed",
                "submission_exception_type": type(submit_error).__name__,
                "submission_message": str(submit_error),
            },
            replace_existing=True,
        )
        return None
    write_atomic_yaml(
        receipt_path,
        {
            **receipt,
            "status": "automatic_restart_submitted",
            "successor_controller_job_id": successor,
            "successor_queue": selected,
            "successor_automatic_restart_count": current_count + 1,
        },
        replace_existing=True,
    )
    return successor


def run_tower_vasp_controller(
    campaign_directory: str | Path,
    tower_config: TowerVaspConfig,
) -> Literal["complete", "resubmitted"]:
    """queue/PBS 상태를 반복 확인해 필요한 worker만 제출한다.

    controller는 VASP output을 읽지 않습니다. terminal task 수만 확인하며 walltime margin에
    들어가면 새 controller를 먼저 제출한 뒤 ``resubmitted``로 종료합니다.
    """

    if not isinstance(tower_config, TowerVaspConfig):
        raise TypeError("tower_config must be TowerVaspConfig")
    campaign = Path(campaign_directory).expanduser().resolve()
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(tower_config.nurion.worker["queue_state_shard_count"]),
    )
    repository = VaspValidationRepository.open_existing(campaign)
    runtime = load_campaign_runtime_snapshot(campaign)
    verify_arcas_source_snapshot(str(runtime["arcas_source_directory"]))
    claim = campaign / "queue/controller_claim"
    controller_identity = str(os.environ.get("PBS_JOBID", f"local-{os.getpid()}"))
    native = getattr(tower_config, "neb", None) is not None
    try:
        claim.mkdir()
    except FileExistsError:
        metadata_path = claim / "claim.yaml"
        metadata = None
        if metadata_path.is_file():
            metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
            heartbeat = float(
                metadata.get("heartbeat_epoch_s", claim.stat().st_mtime)
                if isinstance(metadata, dict)
                else claim.stat().st_mtime
            )
        else:
            heartbeat = float(claim.stat().st_mtime)
        if time.time() - heartbeat <= int(tower_config.nurion.controller["lease_s"]):
            raise RuntimeError("another Tower VASP controller owns this campaign")
        if native:
            previous_id = (
                metadata.get("controller_identity")
                if isinstance(metadata, dict)
                else None
            )
            if (
                not isinstance(previous_id, str)
                or previous_id.startswith("local-")
                or not job_dead(
                    str(runtime["qstat_executable"]),
                    previous_id,
                    cleanup={
                        "pbs_job_id": previous_id,
                        "ranks_gone": True,
                        "scope": "controller",
                    },
                    role="controller",
                ).get("verified_dead")
            ):
                raise RuntimeError(
                    "native controller lease expired but PBS termination is unverified"
                )
        metadata_path.unlink(missing_ok=True)
        claim.rmdir()
        try:
            claim.mkdir()
        except FileExistsError as exc:
            raise RuntimeError(
                "controller lease recovery lost an ownership race"
            ) from exc
    write_atomic_yaml(
        claim / "claim.yaml",
        {
            "schema_version": 1,
            "controller_identity": controller_identity,
            "heartbeat_epoch_s": time.time(),
        },
        replace_existing=False,
    )
    deadline_text = os.environ.get("ARCAS_TOWER_VASP_DEADLINE_EPOCH_S")
    deadline = None if deadline_text is None else float(deadline_text)
    polling = int(tower_config.nurion.controller["polling_interval_s"])
    try:
        while True:
            write_atomic_yaml(
                claim / "claim.yaml",
                {
                    "schema_version": 1,
                    "controller_identity": controller_identity,
                    "heartbeat_epoch_s": time.time(),
                },
                replace_existing=True,
            )
            queue.recover_expired(
                lease_s=int(tower_config.nurion.worker["lease_s"]),
                maximum_infrastructure_retries=int(
                    tower_config.nurion.worker["maximum_infrastructure_retries"]
                ),
                recovery_callback=lambda record: _recovery_audit(
                    campaign, tower_config, repository, record
                ),
                **(
                    {"job_dead": lambda record: _claim_dead(campaign, runtime, record)}
                    if native
                    else {}
                ),
            )
            ready = queue.ready_count() if native else None
            counts = queue.counts()
            if counts["pending"] == 0 and counts["claimed"] == 0:
                return "complete"
            jobs = query_nurion_jobs(
                str(runtime["qstat_executable"]),
                user=getpass.getuser(),
            )
            if deadline is not None and deadline - time.time() <= int(
                tower_config.nurion.controller["resubmit_margin_s"]
            ):
                selected = select_nurion_controller_queue(jobs, tower_config)
                if selected is None:
                    raise RuntimeError(
                        "no queue slot is available for controller resubmit"
                    )
                _submit_next_controller(campaign, selected, tower_config, runtime)
                return "resubmitted"

            worker_job_name = make_tower_vasp_job_name(
                str(tower_config.nurion.pbs["worker_job_name_prefix"]),
                tower_config.campaign_id,
                int(tower_config.nurion.pbs["job_name_maximum_length"]),
            )
            active_worker_jobs = [
                job
                for job in jobs
                if job.get("Job_Name") == worker_job_name
                and job.get("job_state") in {"Q", "R", "H", "W", "T"}
            ]
            # Worker 하나가 여러 task를 처리할 수 있어도 병렬도와 worker 수명을 결합하지
            # 않습니다. Queue별 campaign 한도까지 채우되 실제 pending보다 많이 만들지 않습니다.
            if native:
                occupied = _native_occupied(
                    campaign, tower_config, runtime, jobs, queue, worker_job_name
                )
                needed = min(
                    int(ready),
                    max(
                        0,
                        int(tower_config.nurion.neb["maximum_active_band_jobs"])
                        - occupied,
                    ),
                )
            else:
                needed = max(0, counts["pending"] - len(active_worker_jobs))
            for _ in range(needed):
                selected = select_nurion_worker_queue(
                    jobs,
                    tower_config,
                    worker_job_name=worker_job_name,
                    controller_queue=os.environ.get("ARCAS_TOWER_VASP_QUEUE_NAME"),
                )
                if selected is None:
                    break
                script, _worker_id = _write_next_worker_script(
                    campaign, selected, tower_config, runtime
                )
                try:
                    if native:
                        _submit_native_worker(
                            campaign, runtime, script, _worker_id, selected
                        )
                    else:
                        submit_nurion_job(str(runtime["qsub_executable"]), script)
                except RuntimeError:
                    # qstat→qsub 사이 limit race는 다음 polling cycle에서 다시 판단합니다.
                    break
                jobs = query_nurion_jobs(
                    str(runtime["qstat_executable"]),
                    user=getpass.getuser(),
                )
            time.sleep(polling)
    finally:
        metadata_path = claim / "claim.yaml"
        if metadata_path.is_file():
            metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
            if (
                isinstance(metadata, dict)
                and metadata.get("controller_identity") == controller_identity
            ):
                metadata_path.unlink()
                claim.rmdir()


__all__ = [
    "make_tower_vasp_job_name",
    "run_tower_vasp_controller",
    "resubmit_tower_vasp_controller_after_failure",
    "select_nurion_controller_queue",
    "select_nurion_worker_queue",
]
