"""공통 엔진이 HPC scheduler에게 요구하는 계약(Protocol)과 상태 어휘.

왜 adapter인가
--------------
controller/worker/submission은 "어느 job이 살아 있는가, script를 어떻게 쓰는가, 어떻게
제출하는가"만 필요하고 PBS(`qstat`, `#PBS`)인지 Slurm(`squeue`, `#SBATCH`)인지는 몰라야
한다. site 패키지 ``arcas.workflows.tower_vasp.for_<site>``가 이 Protocol을 구현한 adapter
객체 ``SCHEDULER``를 내보내고, 엔진은 :func:`load_scheduler` 로 한 번 얻어 쓴다.

job 상태 어휘
------------
scheduler마다 다른 상태 문자(PBS ``Q/R/H/W/T/E/F/C``, Slurm ``PENDING/RUNNING/COMPLETED…``)를
adapter가 아래 다섯 가지로 정규화한다. 엔진의 모든 판단은 이 어휘로만 한다.

```text
QUEUED    제출됐고 아직 실행 전 (PBS Q/W/T, Slurm PENDING/CONFIGURING)
RUNNING   실행 중 또는 종료 처리 중 (PBS R/E, Slurm RUNNING/COMPLETING)
HELD      보류 (PBS H, Slurm SUSPENDED/REQUEUE_HOLD 등)
FINISHED  scheduler가 종료 record를 남김 (PBS F/C + Exit_status, Slurm COMPLETED/FAILED/CANCELLED/TIMEOUT/NODE_FAIL…)
UNKNOWN   그 밖의 상태. 살아 있을 수 있으므로 "끝났다"고 보지 않는다
```

- 사용자 queue 한도 계산(``ACTIVE_STATES``)은 QUEUED/RUNNING/HELD만 센다.
- campaign의 band/worker 상한은 FINISHED가 아닌 것을 전부 센다(UNKNOWN 포함). 끝났다는
  증거 없이 slot을 다시 쓰지 않기 위해서다.
"""

from __future__ import annotations

import importlib
import shlex
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

#: adapter가 정규화한 job record의 ``state`` 값.
JOB_STATES = ("QUEUED", "RUNNING", "HELD", "FINISHED", "UNKNOWN")

#: scheduler가 사용자 queue slot을 점유 중이라고 보는 상태.
ACTIVE_STATES = frozenset({"QUEUED", "RUNNING", "HELD"})

#: scheduler가 종료 record를 남긴 상태.
FINISHED_STATE = "FINISHED"

#: 정규화된 job record가 반드시 갖는 key. ``raw``는 adapter 원본 record다.
JOB_RECORD_KEYS = ("job_id", "name", "queue", "user", "state", "exit_status", "raw")


def make_job_record(
    *,
    job_id: str,
    name: str,
    queue: str,
    user: str,
    state: str,
    exit_status: int | None,
    raw: Mapping[str, Any],
) -> dict[str, Any]:
    """adapter가 같은 모양의 job record를 만들도록 하는 생성 함수."""

    if state not in JOB_STATES:
        raise ValueError(f"unknown normalized job state: {state!r}")
    return {
        "job_id": str(job_id),
        "name": str(name),
        "queue": str(queue),
        "user": str(user),
        "state": state,
        "exit_status": None if exit_status is None else int(exit_status),
        "raw": dict(raw),
    }


class SubmissionRejected(RuntimeError):
    """scheduler가 제출 명령을 비정상 종료 코드로 거부해 job이 만들어지지 않은 경우.

    응답 유실(job이 생겼는지 모르는 경우)과 구분하기 위한 예외다. controller는 이 경우 receipt를
    ``rejected``로 남겨 band allocation으로 세지 않는다(한강 운영 v3a, 2026-11-03: 두 campaign의
    controller가 같은 polling cycle에 제출해 사용자 한도 race로 거부된 receipt가 ``unknown``으로
    남아 allocation 하나를 영구히 차지했다)."""


@runtime_checkable
class SchedulerAdapter(Protocol):
    """site 패키지가 구현하는 scheduler 계약.

    ``runtime``은 campaign의 runtime snapshot(``load_campaign_runtime_snapshot``)이며
    adapter는 거기서 자기 명령 경로(``scheduler_commands`` 등)를 읽는다.
    """

    #: ``"pbs"`` / ``"slurm"`` 처럼 YAML ``scheduler.kind``와 같은 값.
    kind: str

    def required_commands(self) -> tuple[str, ...]:
        """preflight가 PATH에서 찾아 sha256을 고정할 scheduler 명령 이름."""

    def preflight_snapshot(
        self, hpc: Any, scheduler_paths: Mapping[str, str]
    ) -> dict[str, Any]:
        """제출 시점에 site에서 확인한 scheduler 사실을 runtime snapshot에 pin할 항목으로 돌려준다.

        예: Slurm의 ``ProctrackType``. YAML이 요구한 값과 실제 설정이 다르면 오류를 내어
        잘못된 전제로 campaign이 시작되지 않게 한다. 확인할 것이 없으면 빈 dict.
        """

    def query_jobs(
        self, runtime: Mapping[str, Any], *, user: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        """현재 사용자의 live job을 :func:`make_job_record` 모양으로 반환한다."""

    def job_dead(
        self,
        runtime: Mapping[str, Any],
        job_id: str,
        *,
        cleanup: Mapping[str, Any] | None = None,
        role: str = "worker",
    ) -> dict[str, Any]:
        """종료 record와 MPI 정리 근거를 함께 검사한다 (``verified_dead``, ``terminal``, ``reason``)."""

    def submit(
        self,
        runtime: Mapping[str, Any],
        script: str | Path,
        *,
        submit_host: str | None = None,
    ) -> str:
        """script를 제출하고 scheduler job ID를 반환한다. ``submit_host``가 있으면 그 호스트에서."""

    def current_job_id(self) -> str | None:
        """이 process가 scheduler 할당 안에서 돌고 있으면 그 job ID, 아니면 ``None``."""

    def execution_provenance(self, worker_id: str, mpi_ranks: int) -> dict[str, Any]:
        """worker 할당의 queue/architecture/node 이름을 환경에서 읽어 provenance로 만든다."""

    def mpi_cleanup_scope(self) -> str:
        """worker가 남기는 MPI 정리 증거의 ``scope`` 값 (예: ``pbs_allocation``)."""

    def mpi_cleanup_check(
        self, runtime: Mapping[str, Any], execution: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        """VASP 실패 직후 같은 allocation의 MPI rank가 모두 사라졌는지 검증한 증거를 돌려준다.

        검증할 수단이 없는 scheduler는 ``None``을 돌려주고, 그러면 엔진은 lease 만료까지
        기다린다(끝났다는 증거 없이 slot을 재사용하지 않는다).
        """

    def write_worker_script(
        self,
        script_path: str | Path,
        *,
        job_name: str,
        queue_name: str,
        hpc: Any,
        runtime: Mapping[str, Any],
        config_root: str | Path,
        campaign_directory: str | Path,
        worker_id: str,
        walltime_seconds: int,
    ) -> Path:
        """worker entrypoint만 호출하는 얇은 job script를 쓴다."""

    def write_controller_script(
        self,
        script_path: str | Path,
        *,
        job_name: str,
        queue_name: str,
        hpc: Any,
        runtime: Mapping[str, Any],
        config_root: str | Path,
        campaign_directory: str | Path,
        walltime_seconds: int,
        automatic_restart_count: int = 0,
    ) -> Path:
        """controller entrypoint만 호출하는 얇은 job script를 쓴다."""


#: worker script가 export하고 adapter의 execution_provenance가 읽는 환경변수 (adapter 공통).
PROVENANCE_ENVIRONMENT: Mapping[str, str] = {
    "queue_name": "ARCAS_TOWER_VASP_QUEUE_NAME",
    "compute_architecture": "ARCAS_TOWER_VASP_ARCHITECTURE",
    "node_count": "ARCAS_TOWER_VASP_NODES",
    "ranks_per_node": "ARCAS_TOWER_VASP_RANKS_PER_NODE",
    "threads_per_rank": "ARCAS_TOWER_VASP_THREADS_PER_RANK",
}


def prepare_script_target(script_path: str | Path) -> Path:
    """job script 경로를 검사한다: 부모 디렉터리가 있어야 하고 같은 이름의 파일은 덮어쓰지 않는다."""

    target = Path(script_path).expanduser().resolve()
    if not target.parent.is_dir() or target.exists():
        raise (
            FileExistsError(target)
            if target.exists()
            else FileNotFoundError(target.parent)
        )
    return target


def script_common_exports(
    *,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    hpc_config_path: str | Path,
    config_root: str | Path,
    queue_name: str,
    walltime_seconds: int,
) -> list[str]:
    """controller/worker script가 scheduler와 무관하게 export하는 ARCAS 환경변수 줄."""

    return [
        f"export PYTHONPATH={shlex.quote(str(Path(arcas_source_directory).resolve()))}",
        "export ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT="
        f"{shlex.quote(str(Path(runtime_snapshot_path).resolve()))}",
        "export ARCAS_TOWER_VASP_HPC_CONFIG="
        f"{shlex.quote(str(Path(hpc_config_path).resolve()))}",
        f"export ARCAS_CONFIG_ROOT={shlex.quote(str(Path(config_root).resolve()))}",
        f"export ARCAS_TOWER_VASP_QUEUE_NAME={shlex.quote(queue_name)}",
        f"export ARCAS_TOWER_VASP_DEADLINE_EPOCH_S=$(( $(date +%s) + {int(walltime_seconds)} ))",
    ]


def worker_resource_exports(queue: Mapping[str, Any]) -> list[str]:
    """worker script가 provenance용으로 export하는 queue 자원 값 줄 (adapter 공통)."""

    mpi_ranks = int(queue["nodes"]) * int(queue["ranks_per_node"])
    return [
        f"export ARCAS_TOWER_VASP_ARCHITECTURE={shlex.quote(str(queue['architecture']))}",
        f"export ARCAS_TOWER_VASP_NODES={int(queue['nodes'])}",
        f"export ARCAS_TOWER_VASP_RANKS_PER_NODE={int(queue['ranks_per_node'])}",
        f"export ARCAS_TOWER_VASP_THREADS_PER_RANK={int(queue['threads_per_rank'])}",
        f"export ARCAS_TOWER_VASP_CPUS_PER_RANK={int(queue['cpus_per_rank'])}",
        f"export ARCAS_TOWER_VASP_MPI_RANKS={mpi_ranks}",
    ]


def entrypoint_command(
    python_executable: str | Path,
    campaign_directory: str | Path,
    role: str,
    *arguments: str,
) -> str:
    """``cd <campaign> && python -m …entrypoint _<role> …`` 두 줄을 token quoting해 만든다."""

    campaign = str(Path(campaign_directory).resolve())
    command = " ".join(
        shlex.quote(value)
        for value in (
            str(Path(python_executable).resolve()),
            "-m",
            "arcas.workflows.tower_vasp.entrypoint",
            f"_{role}",
            campaign,
            *arguments,
        )
    )
    return f"cd {shlex.quote(campaign)}\n{command}"


def load_scheduler(site: str) -> SchedulerAdapter:
    """``arcas.workflows.tower_vasp.for_<site>`` 패키지의 ``SCHEDULER`` adapter를 가져온다.

    site 이름은 YAML ``site:`` 값이며 Python 식별자여야 한다. 모듈이 없거나 adapter를
    내보내지 않으면 조용히 기본값으로 대체하지 않고 오류를 낸다.
    """

    if not isinstance(site, str) or not site.isidentifier():
        raise ValueError(f"HPC site must be an identifier: {site!r}")
    module = importlib.import_module(f"arcas.workflows.tower_vasp.for_{site}")
    adapter = getattr(module, "SCHEDULER", None)
    if adapter is None:
        raise ValueError(f"site package for_{site} does not export SCHEDULER")
    return adapter


def scheduler_for(config: Any) -> SchedulerAdapter:
    """root config(``TowerVaspConfig``)의 ``hpc.site``가 가리키는 adapter를 얻는다.

    YAML ``scheduler.kind``와 adapter의 ``kind``가 다르면(예: ``site: nurion``에 ``kind: slurm``)
    조용히 진행하지 않고 오류를 낸다.
    """

    adapter = load_scheduler(str(config.hpc.site))
    expected = getattr(config.hpc, "kind", None)
    if expected is not None and str(expected) != str(adapter.kind):
        raise ValueError(
            f"scheduler.kind {expected!r} does not match site {config.hpc.site!r} "
            f"adapter kind {adapter.kind!r}"
        )
    return adapter


def active_jobs(
    jobs: Sequence[Mapping[str, Any]], *, queue_name: str | None = None
) -> tuple[Mapping[str, Any], ...]:
    """사용자 slot을 점유 중인 job만 고른다. ``queue_name``이 있으면 그 queue만."""

    return tuple(
        job
        for job in jobs
        if job["state"] in ACTIVE_STATES
        and (queue_name is None or job["queue"] == queue_name)
    )


__all__ = [
    "ACTIVE_STATES",
    "FINISHED_STATE",
    "JOB_RECORD_KEYS",
    "JOB_STATES",
    "PROVENANCE_ENVIRONMENT",
    "SchedulerAdapter",
    "SubmissionRejected",
    "active_jobs",
    "entrypoint_command",
    "load_scheduler",
    "make_job_record",
    "prepare_script_target",
    "scheduler_for",
    "script_common_exports",
    "worker_resource_exports",
]
