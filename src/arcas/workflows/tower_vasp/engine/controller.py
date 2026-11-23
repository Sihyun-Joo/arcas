"""HPC scheduler의 worker pool을 task queue 상태에 맞춰 조정하는 controller.

scheduler 고유 동작(조회·제출·script)은 site adapter(``for_<site>``)가 맡고, 이 모듈은
queue 상태·lease·handoff 판단만 소유한다.

controller job 없이 운용하는 campaign(worker-only)의 수동 worker 제출
(:func:`submit_tower_vasp_worker`)도 여기에 둔다. controller와 같은 판단 함수를 같은 모듈
안에서 그대로 불러, 두 경로의 제출 규칙이 갈라지지 않게 하기 위해서다.
"""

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
    load_campaign_tower_vasp_config,
    walltime_seconds,
)
from arcas.workflows.tower_vasp.engine.scheduler import (
    ACTIVE_STATES,
    FINISHED_STATE,
    SchedulerAdapter,
    SubmissionRejected,
    scheduler_for,
)
from arcas.workflows.tower_vasp.engine.task_queue import TowerVaspFileQueue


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
            "scheduler_job_id": str(execution.get("scheduler_job_id", "unknown")),
            "queue_name": str(execution.get("queue_name", "unknown")),
            "compute_architecture": str(
                execution.get("compute_architecture", "unknown")
            ),
            "node_count": int(execution.get("node_count", 0)),
            "ranks_per_node": int(execution.get("ranks_per_node", 0)),
            "threads_per_rank": int(execution.get("threads_per_rank", 0)),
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
    campaign: Path,
    scheduler: SchedulerAdapter,
    runtime: Mapping[str, object],
    record: Mapping[str, object],
) -> dict[str, object]:
    """scheduler 종료와 site가 남긴 같은 allocation의 정리 근거를 함께 읽는다."""
    execution = dict(record.get("execution_provenance") or {})
    job_id = str(execution.get("scheduler_job_id", ""))
    if not job_id or job_id == "unknown":
        return {"verified_dead": False, "reason": "missing_scheduler_identity"}
    path = campaign / "provenance" / "mpi_cleanup" / f"{text_sha256(job_id)}.yaml"
    cleanup = (
        yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    )
    return scheduler.job_dead(runtime, job_id, cleanup=cleanup)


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


def recover_expired_claims(
    campaign: Path,
    config: TowerVaspConfig,
    queue: TowerVaspFileQueue,
    repository: VaspValidationRepository,
    scheduler: SchedulerAdapter,
    runtime: Mapping[str, object],
    *,
    expired_claim_action: Literal["retry", "fail"] = "retry",
) -> tuple[dict[str, object], ...]:
    """controller 루프·resume·수동 worker 제출이 같은 규칙으로 만료 claim을 회수한다.

    입력값
    ------
    campaign, config, queue, repository, scheduler, runtime
        같은 campaign의 경로·설정·file queue·결과 저장소·scheduler adapter·runtime snapshot.
    expired_claim_action
        ``retry``는 인프라 재시도 예산 안에서 pending으로, ``fail``은 terminal failed로 옮긴다.

    기능
    ----
    lease·인프라 재시도 한도는 HPC YAML(``worker.lease_s``,
    ``worker.maximum_infrastructure_retries``)에서 읽는다. audit(``_recovery_audit``)은
    queue 이동보다 먼저 기록되고, native(NEB) campaign이면 scheduler가 job 종료와 allocation
    정리를 확인한 claim(``_claim_dead``)만 회수한다.

    반환값
    ------
    회수한 claim의 recovery record tuple. 개수가 회수 건수다.

    주의
    ----
    세 호출부가 인자를 각자 조립하면 한 곳만 바뀌어 회수 규칙이 갈라진다(대원칙 [4] 중복 금지).
    그래서 인자 구성은 이 함수 한 곳에만 둔다.
    """

    native = getattr(config, "neb", None) is not None
    return queue.recover_expired(
        lease_s=int(config.hpc.worker["lease_s"]),
        maximum_infrastructure_retries=int(
            config.hpc.worker["maximum_infrastructure_retries"]
        ),
        expired_claim_action=expired_claim_action,
        recovery_callback=lambda record: _recovery_audit(
            campaign, config, repository, record
        ),
        **(
            {
                "job_dead": lambda record: _claim_dead(
                    campaign, scheduler, runtime, record
                )
            }
            if native
            else {}
        ),
    )


def _native_occupied(
    campaign: Path,
    scheduler: SchedulerAdapter,
    runtime: Mapping[str, object],
    jobs: Sequence[Mapping[str, object]],
    queue: TowerVaspFileQueue,
    worker_job_name: str,
) -> int:
    """pending·unknown 제출과 아직 회수되지 않은 claim도 하나의 band allocation으로 센다.

    scheduler가 명시적으로 거부한 제출(``rejected``)은 job이 없으므로 세지 않는다."""
    occupied = {
        str(job["job_id"])
        for job in jobs
        if job["name"] == worker_job_name and job["state"] != FINISHED_STATE
    }
    claimed_ids = set()
    for claim in queue._iter_state_entries("claimed"):
        try:
            state = queue._read_document(claim / "state.yaml")
        except FileNotFoundError:
            continue
        job_id = str(
            (state.get("execution_provenance") or {}).get("scheduler_job_id", "")
        )
        if job_id:
            claimed_ids.add(job_id)
    occupied.update(claimed_ids)
    directory = campaign / "provenance" / "worker_submissions"
    for path in directory.glob("*.yaml") if directory.is_dir() else ():
        receipt = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            raise ValueError("invalid native worker submission receipt")
        if receipt.get("status") in ("finished", "rejected"):
            continue
        job_id = receipt.get("scheduler_job_id")
        if not job_id:
            occupied.add(f"unknown:{path.name}")
            continue
        job_id = str(job_id)
        if job_id in occupied:
            continue
        observed = next((job for job in jobs if job["job_id"] == job_id), None)
        terminal = bool(observed and observed["state"] == FINISHED_STATE)
        if observed is None:
            # live 조회에서 사라진 사실만으로는 끝났다고 할 수 없다.
            terminal = bool(scheduler.job_dead(runtime, job_id).get("terminal"))
        if terminal and job_id not in claimed_ids:
            write_atomic_yaml(
                path, {**receipt, "status": "finished"}, replace_existing=True
            )
        else:
            occupied.add(job_id)
    return len(occupied)


def _submit_native_worker(
    campaign: Path,
    scheduler: SchedulerAdapter,
    runtime: Mapping[str, object],
    script: Path,
    worker_id: str,
    queue_name: str,
    *,
    submit_host: str | None = None,
) -> str:
    """제출 전에 durable receipt를 남겨 응답 유실을 다음 제출로 덮지 못하게 한다."""
    directory = campaign / "provenance" / "worker_submissions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{worker_id}.yaml"
    receipt = {
        "schema_version": 1,
        "status": "submitting",
        "worker_id": worker_id,
        "script": script.relative_to(campaign).as_posix(),
        "queue_name": queue_name,
    }
    write_atomic_yaml(path, receipt, replace_existing=False)
    try:
        job_id = scheduler.submit(runtime, script, submit_host=submit_host)
    except SubmissionRejected as error:
        # job이 만들어지지 않았으므로 allocation으로 세지 않는다(``_native_occupied``).
        write_atomic_yaml(
            path,
            {**receipt, "status": "rejected", "reason": str(error)},
            replace_existing=True,
        )
        raise
    except Exception:
        write_atomic_yaml(path, {**receipt, "status": "unknown"}, replace_existing=True)
        raise
    write_atomic_yaml(
        path,
        {**receipt, "status": "submitted", "scheduler_job_id": job_id},
        replace_existing=True,
    )
    return job_id


def make_tower_vasp_job_name(
    prefix: str,
    campaign_id: str,
    maximum_length: int,
) -> str:
    """role prefix와 campaign digest가 모두 남는 scheduler job name을 만든다.

    긴 ``arcas_tv_worker``를 앞에서 단순 절단하면 controller의 ``arcas_tv_ctrl``과 둘 다
    ``arcas_tv``가 됩니다. 앞 token의 첫 글자와 마지막 role token을 결합해 worker/controller가
    짧은 이름에서도 구분되게 합니다. 같은 campaign의 worker들은 같은 PBS name을 공유하며
    worker ID는 queue log에 별도로 남습니다.
    """

    digest = text_sha256(f"{campaign_id}:{prefix}")[:6]
    available = maximum_length - len(digest) - 1
    if available < 1:
        raise ValueError("job-name limit is too short for stable digest")
    tokens = tuple(value for value in prefix.split("_") if value)
    compact = (
        "".join(value[0] for value in tokens[:-1]) + tokens[-1]
        if len(tokens) > 1
        else prefix
    )
    return f"{compact[:available]}_{digest}"


def _active_queue_jobs(
    queue_name: str,
    jobs: Sequence[Mapping[str, object]],
) -> tuple[Mapping[str, object], ...]:
    """scheduler가 사용자 slot 점유로 보는 해당 queue의 job만 반환한다."""

    return tuple(
        job
        for job in jobs
        if job["queue"] == queue_name and job["state"] in ACTIVE_STATES
    )


def _user_queue_free_slots(
    queue_name: str,
    jobs: Sequence[Mapping[str, object]],
    config: TowerVaspConfig,
) -> int:
    """YAML의 사용자 queued 한도에서 현재 사용자의 active job을 뺀 여유를 반환한다."""

    queue = config.hpc.queues[queue_name]
    maximum = int(queue["maximum_queued_jobs_per_user"])
    return max(0, maximum - len(_active_queue_jobs(queue_name, jobs)))


def select_controller_queue(
    jobs: Sequence[Mapping[str, object]],
    config: TowerVaspConfig,
) -> str | None:
    """계산하지 않는 controller의 독립 queue 우선순위에서 빈 slot을 찾는다."""

    for name in config.hpc.controller["queue_priority"]:
        if _user_queue_free_slots(str(name), jobs, config) > 0:
            return str(name)
    return None


def select_worker_queue(
    jobs: Sequence[Mapping[str, object]],
    config: TowerVaspConfig,
    *,
    worker_job_name: str,
    controller_queue: str | None,
) -> str | None:
    """bundle의 queue별 campaign 한도와 scheduler 사용자 한도를 함께 지킨다.

    Queue 목록 순서가 worker 제출 우선순위입니다. Controller와 같은 queue에서는 다음
    controller handoff가 막히지 않도록 YAML self-reserve만큼 사용자 queued slot을 남깁니다.
    """

    if getattr(config, "neb", None) is not None:
        active = sum(
            job["name"] == worker_job_name and job["state"] != FINISHED_STATE
            for job in jobs
        )
        if active >= int(config.hpc.neb["maximum_active_band_jobs"]):
            return None
    for item in config.hpc.worker["queue_plan"]:
        name = str(item["queue_name"])
        queue_jobs = _active_queue_jobs(name, jobs)
        campaign_jobs = sum(job["name"] == worker_job_name for job in queue_jobs)
        campaign_free = int(item["maximum_active_worker_jobs"]) - campaign_jobs
        user_free = _user_queue_free_slots(name, jobs, config)
        if controller_queue == name:
            user_free -= int(config.hpc.controller["self_reserve"])
        if min(campaign_free, user_free) > 0:
            return name
    return None


def _next_worker_id(campaign: Path) -> str:
    """launchers/에 이미 있는 worker script 수로 다음 worker ID를 정한다.

    실제 script 작성(``_write_next_worker_script``)과 dry-run 보고가 같은 번호 규칙을 쓰도록
    한 곳에 둔다. script 확장자는 scheduler와 무관하게 기존 campaign과의 호환을 위해
    ``.pbs``를 유지한다(번호 매기기가 이 glob에 의존한다).
    """

    existing = len(tuple((campaign / "launchers").glob("worker-*.pbs")))
    return f"worker-{existing + 1:05d}"


def _write_next_worker_script(
    campaign: Path,
    scheduler: SchedulerAdapter,
    queue_name: str,
    config: TowerVaspConfig,
    runtime: Mapping[str, object],
) -> tuple[Path, str]:
    """겹치지 않는 worker ID/script path를 찾아 job script 하나를 쓴다.

    같은 번호의 script가 이미 있으면 adapter의 ``prepare_script_target``이 덮어쓰지 않고
    ``FileExistsError``를 낸다.
    """

    worker_id = _next_worker_id(campaign)
    script = campaign / "launchers" / f"{worker_id}.pbs"
    queue = config.hpc.queues[queue_name]
    scheduler.write_worker_script(
        script,
        job_name=make_tower_vasp_job_name(
            str(config.hpc.scheduler["worker_job_name_prefix"]),
            config.campaign_id,
            int(config.hpc.scheduler["job_name_maximum_length"]),
        ),
        queue_name=queue_name,
        hpc=config.hpc,
        runtime=runtime,
        config_root=campaign / "configs",
        campaign_directory=campaign,
        worker_id=worker_id,
        walltime_seconds=walltime_seconds(str(queue["walltime"])),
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

    scheduler = scheduler_for(config)
    index = len(tuple((campaign / "launchers").glob("controller-*.pbs"))) + 1
    script = campaign / "launchers" / f"controller-{index:05d}.pbs"
    scheduler.write_controller_script(
        script,
        job_name=make_tower_vasp_job_name(
            str(config.hpc.scheduler["controller_job_name_prefix"]),
            config.campaign_id,
            int(config.hpc.scheduler["job_name_maximum_length"]),
        ),
        queue_name=queue_name,
        hpc=config.hpc,
        runtime=runtime,
        config_root=campaign / "configs",
        campaign_directory=campaign,
        walltime_seconds=walltime_seconds(str(config.hpc.controller["walltime"])),
        automatic_restart_count=automatic_restart_count,
    )
    return scheduler.submit(
        runtime, script, submit_host=config.hpc.queues[queue_name].get("submit_host")
    )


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
    scheduler = scheduler_for(tower_config)
    runtime = load_campaign_runtime_snapshot(campaign)
    current_count = int(
        os.environ.get("ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT", "0")
    )
    maximum = int(tower_config.hpc.controller["maximum_automatic_restarts"])
    controller_job_id = scheduler.current_job_id() or f"local-{os.getpid()}"
    receipt_root = campaign / "provenance/controller_failures"
    receipt_root.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_root / f"{text_sha256(controller_job_id)}.yaml"
    receipt = {
        "schema_version": 1,
        "failed_controller_job_id": controller_job_id,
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
    jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
    selected = select_controller_queue(jobs, tower_config)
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


def _controller_heartbeat(claim: Path) -> tuple[float, object]:
    """controller claim의 마지막 heartbeat 시각과 claim 기록을 읽는다.

    heartbeat는 ``claim.yaml``의 ``heartbeat_epoch_s``이고, 기록이 없거나 mapping이 아니면
    claim 디렉터리 mtime으로 대신한다. controller 시작(이전 owner의 lease 판정)과 수동 worker
    제출(살아 있는 controller와의 충돌 방지)이 같은 규칙으로 판정하도록 한 곳에 둔다.

    반환값
    ------
    ``(heartbeat epoch 초, claim.yaml 내용 또는 None)``.

    오류
    ----
    읽는 도중 controller가 claim을 지우면 ``FileNotFoundError``.
    """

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
    return heartbeat, metadata


def run_tower_vasp_controller(
    campaign_directory: str | Path,
    tower_config: TowerVaspConfig,
) -> Literal["complete", "resubmitted"]:
    """queue/scheduler 상태를 반복 확인해 필요한 worker만 제출한다.

    controller는 VASP output을 읽지 않습니다. terminal task 수만 확인하며 walltime margin에
    들어가면 새 controller를 먼저 제출한 뒤 ``resubmitted``로 종료합니다.
    """

    if not isinstance(tower_config, TowerVaspConfig):
        raise TypeError("tower_config must be TowerVaspConfig")
    campaign = Path(campaign_directory).expanduser().resolve()
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(tower_config.hpc.worker["queue_state_shard_count"]),
    )
    repository = VaspValidationRepository.open_existing(campaign)
    scheduler = scheduler_for(tower_config)
    runtime = load_campaign_runtime_snapshot(campaign)
    verify_arcas_source_snapshot(str(runtime["arcas_source_directory"]))
    claim = campaign / "queue/controller_claim"
    controller_identity = scheduler.current_job_id() or f"local-{os.getpid()}"
    native = getattr(tower_config, "neb", None) is not None
    try:
        claim.mkdir()
    except FileExistsError:
        metadata_path = claim / "claim.yaml"
        heartbeat, metadata = _controller_heartbeat(claim)
        if time.time() - heartbeat <= int(tower_config.hpc.controller["lease_s"]):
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
                or not scheduler.job_dead(
                    runtime,
                    previous_id,
                    cleanup={
                        "scheduler_job_id": previous_id,
                        "ranks_gone": True,
                        "scope": "controller",
                    },
                    role="controller",
                ).get("verified_dead")
            ):
                raise RuntimeError(
                    "native controller lease expired but scheduler termination "
                    "is unverified"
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
    polling = int(tower_config.hpc.controller["polling_interval_s"])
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
            recover_expired_claims(
                campaign, tower_config, queue, repository, scheduler, runtime
            )
            ready = queue.ready_count() if native else None
            counts = queue.counts()
            if counts["pending"] == 0 and counts["claimed"] == 0:
                return "complete"
            jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
            if deadline is not None and deadline - time.time() <= int(
                tower_config.hpc.controller["resubmit_margin_s"]
            ):
                selected = select_controller_queue(jobs, tower_config)
                if selected is None:
                    raise RuntimeError(
                        "no queue slot is available for controller resubmit"
                    )
                _submit_next_controller(campaign, selected, tower_config, runtime)
                return "resubmitted"

            worker_job_name = make_tower_vasp_job_name(
                str(tower_config.hpc.scheduler["worker_job_name_prefix"]),
                tower_config.campaign_id,
                int(tower_config.hpc.scheduler["job_name_maximum_length"]),
            )
            active_worker_jobs = [
                job
                for job in jobs
                if job["name"] == worker_job_name and job["state"] in ACTIVE_STATES
            ]
            # Worker 하나가 여러 task를 처리할 수 있어도 병렬도와 worker 수명을 결합하지
            # 않습니다. Queue별 campaign 한도까지 채우되 실제 pending보다 많이 만들지 않습니다.
            if native:
                occupied = _native_occupied(
                    campaign, scheduler, runtime, jobs, queue, worker_job_name
                )
                needed = min(
                    int(ready),
                    max(
                        0,
                        int(tower_config.hpc.neb["maximum_active_band_jobs"])
                        - occupied,
                    ),
                )
            else:
                needed = max(0, counts["pending"] - len(active_worker_jobs))
            for _ in range(needed):
                selected = select_worker_queue(
                    jobs,
                    tower_config,
                    worker_job_name=worker_job_name,
                    controller_queue=os.environ.get("ARCAS_TOWER_VASP_QUEUE_NAME"),
                )
                if selected is None:
                    break
                script, _worker_id = _write_next_worker_script(
                    campaign, scheduler, selected, tower_config, runtime
                )
                submit_host = tower_config.hpc.queues[selected].get("submit_host")
                try:
                    if native:
                        _submit_native_worker(
                            campaign,
                            scheduler,
                            runtime,
                            script,
                            _worker_id,
                            selected,
                            submit_host=submit_host,
                        )
                    else:
                        scheduler.submit(runtime, script, submit_host=submit_host)
                except RuntimeError:
                    # 조회→제출 사이 limit race는 다음 polling cycle에서 다시 판단합니다.
                    break
                jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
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


def _current_runtime_paths(campaign: Path) -> tuple[Path, Path]:
    """campaign이 지금 쓰는 runtime generation의 snapshot·HPC YAML 경로를 반환한다.

    기능
    ----
    ``submission.yaml``의 ``latest_resume_receipt``가 가리키는 resume receipt에 기록된
    ``runtime_snapshot``·``hpc_config`` 경로를 쓴다. resume한 적이 없으면 최초 generation의
    ``provenance/runtime_snapshot.yaml``·``runtime/hpc.yaml``이다.

    주의
    ----
    loader의 기본값은 job script가 export하는 환경변수(``ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT``,
    ``ARCAS_TOWER_VASP_HPC_CONFIG``)이고 없으면 최초 generation이다. 로그인 노드에서 실행하는
    수동 명령은 그 환경변수가 없거나 예전 값이 남아 있을 수 있어, resume한 새 코드 generation
    대신 옛 source로 worker script를 쓰게 된다. 그래서 환경변수를 보지 않고 resume이 성공한
    뒤에만 갱신되는 이 기록을 따른다. generation 디렉터리의 최댓값은 쓰지 않는다 — 중간에
    거부된 resume도 generation 파일을 남기기 때문이다.

    오류
    ----
    ``submission.yaml``이 없으면(``submit-bundle`` 전) ``FileNotFoundError``.
    """

    submission = yaml.safe_load(
        (campaign / "submission.yaml").read_text(encoding="utf-8")
    )
    if not isinstance(submission, dict):
        raise ValueError("invalid Tower VASP submission state")
    receipt_path = submission.get("latest_resume_receipt")
    if not receipt_path:
        return (
            campaign / "provenance/runtime_snapshot.yaml",
            campaign / "runtime/hpc.yaml",
        )
    receipt = yaml.safe_load((campaign / receipt_path).read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError(f"invalid Tower VASP resume receipt: {receipt_path}")
    return campaign / receipt["runtime_snapshot"], campaign / receipt["hpc_config"]


def submit_tower_vasp_worker(
    campaign_directory: str | Path,
    queue_name: str,
    *,
    recover: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """controller 없이 운용하는 native campaign에 worker job 하나를 수동으로 제출한다.

    입력값
    ------
    campaign_directory
        ``submit-bundle``로 준비된 campaign.
    queue_name
        제출할 queue. ``worker.queue_plan``에 있고 enabled여야 한다.
    recover
        제출 판단 전에 만료 claim을 controller와 같은 규칙으로 한 번 회수한다(``retry``).
    dry_run
        판단 결과와 다음 worker ID만 보고하고 script·receipt·job을 만들지 않는다.

    기능
    ----
    controller가 polling 한 번에서 worker 하나를 낼 때와 같은 함수를 같은 순서로 부른다:
    controller 활성 확인 → (회수) → campaign 완료 확인 → ``ready_count`` →
    ``_native_occupied`` → band 상한 → ``select_worker_queue(controller_queue=None)`` →
    ``_write_next_worker_script`` → ``_submit_native_worker``. 한 번에 worker 하나만 내며
    반복·대기·재제출은 하지 않는다(한강 정책: 자동 재제출 금지).

    반환값
    ------
    ``counts``, ``ready``, ``occupied``, ``selected_queue``, ``recovered``, ``worker_id``,
    ``scheduler_job_id``, ``reason`` mapping. ``reason``이 ``None``이면 제출했거나(dry-run이면
    제출할 수 있음), 아니면 제출하지 않은 이유다:

    - ``controller_active``: 살아 있는 controller가 있다(worker 제출은 controller에 맡긴다).
    - ``campaign_complete``: pending·claimed task가 없다. 결과 정리는 ``_finalize``로 한다.
    - ``no_ready_task``: 지금 claim할 수 있는 band가 없다. claimed가 남아 있으면 죽은
      worker의 claim일 수 있으므로 ``recover=True``로 다시 본다.
    - ``band_limit``: 점유 allocation이 ``neb_runtime.maximum_active_band_jobs``에 닿았다.
    - ``queue_limit``: 요청 queue에 자리가 없거나 우선순위가 더 높은 queue에 자리가 있다
      (``selected_queue``가 그 queue다).

    오류
    ----
    native(NEB)가 아닌 campaign, queue_plan에 없거나 꺼진 queue는 ``ValueError``.
    ``submission.yaml``이 없으면 ``FileNotFoundError``. scheduler 거부·응답 유실은
    ``_submit_native_worker``가 receipt를 남긴 뒤 그대로 올린다.

    주의
    ----
    dry-run도 읽기 전용은 아니다. ``ready_count``의 blocked 전파, ``_native_occupied``의 끝난
    receipt 갱신, ``recover=True``의 회수는 controller가 매 polling마다 하는 멱등 정리라서
    그대로 일어난다. 같은 campaign에 이 함수를 동시에 둘 이상 실행하지 않는다.
    """

    campaign = Path(campaign_directory).expanduser().resolve()
    runtime_snapshot_path, hpc_config_path = _current_runtime_paths(campaign)
    config = load_campaign_tower_vasp_config(campaign, hpc_config_path=hpc_config_path)
    if getattr(config, "neb", None) is None:
        # static campaign의 controller 경로는 제출 receipt가 없어 중복 제출을 막을 근거가 없다.
        raise ValueError("submit-worker supports native NEB campaigns only")
    planned = [str(item["queue_name"]) for item in config.hpc.worker["queue_plan"]]
    if queue_name not in planned or not config.hpc.queues[queue_name]["enabled"]:
        raise ValueError(
            f"queue {queue_name!r} is not an enabled worker queue_plan entry: {planned}"
        )
    result: dict[str, object] = {
        "counts": None,
        "ready": None,
        "occupied": None,
        "selected_queue": None,
        "recovered": 0,
        "worker_id": None,
        "scheduler_job_id": None,
        "reason": None,
    }
    try:
        heartbeat, _metadata = _controller_heartbeat(
            campaign / "queue/controller_claim"
        )
    except FileNotFoundError:
        heartbeat = None
    if heartbeat is not None and time.time() - heartbeat <= int(
        config.hpc.controller["lease_s"]
    ):
        # 살아 있는 controller와 worker 번호·claim 회수가 겹치지 않게 controller에 맡긴다.
        return {**result, "reason": "controller_active"}

    scheduler = scheduler_for(config)
    runtime = load_campaign_runtime_snapshot(
        campaign,
        runtime_snapshot_path=runtime_snapshot_path,
        hpc_config_path=hpc_config_path,
    )
    verify_arcas_source_snapshot(str(runtime["arcas_source_directory"]))
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
    )
    if recover:
        result["recovered"] = len(
            recover_expired_claims(
                campaign,
                config,
                queue,
                VaspValidationRepository.open_existing(campaign),
                scheduler,
                runtime,
            )
        )
    counts = queue.counts()
    result["counts"] = counts
    if counts["pending"] == 0 and counts["claimed"] == 0:
        return {**result, "reason": "campaign_complete"}
    ready = queue.ready_count()
    worker_job_name = make_tower_vasp_job_name(
        str(config.hpc.scheduler["worker_job_name_prefix"]),
        config.campaign_id,
        int(config.hpc.scheduler["job_name_maximum_length"]),
    )
    jobs = scheduler.query_jobs(runtime, user=getpass.getuser())
    occupied = _native_occupied(
        campaign, scheduler, runtime, jobs, queue, worker_job_name
    )
    selected = select_worker_queue(
        jobs, config, worker_job_name=worker_job_name, controller_queue=None
    )
    result.update({"ready": ready, "occupied": occupied, "selected_queue": selected})
    # controller 루프의 needed 계산과 같은 규칙: ready band 수와 band 상한의 여유 중 작은 값.
    needed = min(
        int(ready),
        max(0, int(config.hpc.neb["maximum_active_band_jobs"]) - occupied),
    )
    if ready <= 0:
        return {**result, "reason": "no_ready_task"}
    if needed < 1:
        return {**result, "reason": "band_limit"}
    if selected != queue_name:
        return {**result, "reason": "queue_limit"}
    if dry_run:
        return {**result, "worker_id": _next_worker_id(campaign)}
    script, worker_id = _write_next_worker_script(
        campaign, scheduler, queue_name, config, runtime
    )
    job_id = _submit_native_worker(
        campaign,
        scheduler,
        runtime,
        script,
        worker_id,
        queue_name,
        submit_host=config.hpc.queues[queue_name].get("submit_host"),
    )
    return {**result, "worker_id": worker_id, "scheduler_job_id": job_id}


__all__ = [
    "make_tower_vasp_job_name",
    "recover_expired_claims",
    "run_tower_vasp_controller",
    "resubmit_tower_vasp_controller_after_failure",
    "select_controller_queue",
    "select_worker_queue",
    "submit_tower_vasp_worker",
]
