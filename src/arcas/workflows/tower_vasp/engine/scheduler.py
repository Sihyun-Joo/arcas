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
        self, execution: Mapping[str, Any]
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
    """root config(``TowerVaspConfig``)의 ``hpc.site``가 가리키는 adapter를 얻는다."""

    return load_scheduler(str(config.hpc.site))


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
    "SchedulerAdapter",
    "active_jobs",
    "load_scheduler",
    "make_job_record",
    "scheduler_for",
]
