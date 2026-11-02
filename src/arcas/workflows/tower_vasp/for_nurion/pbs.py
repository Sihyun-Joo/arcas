"""누리온 PBS adapter: 조회·제출·종료 검증과 controller/worker script rendering.

공통 엔진(``engine/``)은 :class:`PbsScheduler` 를 ``engine.scheduler.SchedulerAdapter`` 계약으로만
쓴다. 이 모듈의 공개 함수(``query_pbs_jobs`` 등)는 adapter 메서드가 호출하는 PBS 고유 구현이다.

schema 7 queue 키 → PBS directive
---------------------------------
```text
nodes            → select=
cpus_per_node    → ncpus=
ranks_per_node   → mpiprocs=
threads_per_rank → ompthreads=
placement        → -l place=
```
``cpus_per_rank``·``gres``·``exclusive``·``submit_host``는 Slurm용이며 PBS script에는 쓰지 않는다.

PBS 상태 문자 → 정규화 상태
---------------------------
```text
Q, W, T  → QUEUED      H → HELD      R, E → RUNNING
F, C     → FINISHED (Exit_status가 있을 때만; 없으면 UNKNOWN)
그 밖    → UNKNOWN
```
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from arcas.workflows.tower_vasp.engine.scheduler import make_job_record

#: ``job_dead``가 worker allocation 정리 증거에 요구하는 scope 값.
MPI_CLEANUP_SCOPE = "pbs_allocation"

#: PBS ``job_state`` 문자 → 정규화 상태. 표에 없는 문자는 UNKNOWN이다.
_STATE_BY_LETTER = {
    "Q": "QUEUED",
    "W": "QUEUED",
    "T": "QUEUED",
    "H": "HELD",
    "R": "RUNNING",
    "E": "RUNNING",
    "F": "FINISHED",
    "C": "FINISHED",
}


def query_pbs_jobs(
    qstat_executable: str | Path,
    *,
    user: str | None = None,
) -> tuple[dict[str, str], ...]:
    """``qstat -f``의 key/value block을 읽어 column 위치에 의존하지 않고 반환한다."""

    executable = Path(qstat_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    completed = subprocess.run(
        [str(executable), "-f"],
        check=False,
        capture_output=True,
        text=True,
    )
    # PBS는 조회 대상이 없을 때도 site별 non-zero를 낼 수 있습니다. stderr가 비었고
    # stdout도 비었으면 빈 queue로 해석하며, 그 외 실패는 숨기지 않습니다.
    if completed.returncode != 0 and (
        completed.stdout.strip() or completed.stderr.strip()
    ):
        raise RuntimeError(f"qstat failed: {completed.stderr.strip()}")
    jobs = list(_parse_jobs(completed.stdout))
    if user is not None:
        jobs = [
            job for job in jobs if job.get("Job_Owner", "").split("@", 1)[0] == user
        ]
    return tuple(jobs)


def _parse_jobs(text: str) -> tuple[dict[str, str], ...]:
    """live/history 조회가 같은 PBS block parser를 써 상태 해석이 갈라지지 않게 한다."""
    jobs: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    last_key: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("Job Id:"):
            if current is not None:
                jobs.append(current)
            current = {"job_id": line.split(":", 1)[1].strip()}
            last_key = None
            continue
        if current is None:
            continue
        stripped = line.strip()
        if " = " in stripped:
            key, value = stripped.split(" = ", 1)
            current[key] = value
            last_key = key
        elif line.startswith(("\t", " ")) and stripped and last_key is not None:
            current[last_key] += stripped
    if current is not None:
        jobs.append(current)
    return tuple(jobs)


def normalize_pbs_job(job: Mapping[str, str]) -> dict[str, Any]:
    """``qstat -f`` record 하나를 엔진 공통 job record로 바꾼다."""

    letter = str(job.get("job_state", ""))
    state = _STATE_BY_LETTER.get(letter, "UNKNOWN")
    exit_status = None
    if state == "FINISHED":
        if "Exit_status" not in job:
            state = "UNKNOWN"
        else:
            try:
                exit_status = int(str(job["Exit_status"]))
            except ValueError:
                exit_status = None
    return make_job_record(
        job_id=str(job.get("job_id", "")),
        name=str(job.get("Job_Name", "")),
        queue=str(job.get("queue", "")),
        user=str(job.get("Job_Owner", "")).split("@", 1)[0],
        state=state,
        exit_status=exit_status,
        raw=job,
    )


def job_dead(
    qstat_executable: str | Path,
    job_id: str,
    *,
    cleanup: Mapping[str, Any] | None = None,
    role: str = "worker",
) -> dict[str, Any]:
    """정확한 PBS 종료 record와 별도 allocation 정리 근거가 함께 있어야 회수를 허용한다.

    입력값
    ------
    cleanup : site에서 검증한 scheduler_job_id/ranks_gone/scope 근거. launcher 종료만으로 만들면 안 된다.

    반환값
    ------
    terminal은 PBS allocation 종료 관측, verified_dead는 MPI 전체 종료까지 검증됐다는 뜻이다.
    qstat에서 누락되거나 history 조회가 실패하면 unknown이며 재제출 근거가 아니다.
    """
    if role not in {"worker", "controller"}:
        raise ValueError("unknown PBS job role")
    if (
        not isinstance(job_id, str)
        or not job_id
        or job_id.startswith("-")
        or any(c.isspace() for c in job_id)
    ):
        raise ValueError("invalid PBS job identity")
    executable = Path(qstat_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    completed = subprocess.run(
        [str(executable), "-xf", job_id], check=False, capture_output=True, text=True
    )
    result = {
        "scheduler_job_id": job_id,
        "verified_dead": False,
        "terminal": False,
        "reason": "scheduler_history_unknown",
    }
    if completed.returncode != 0:
        return result
    matches = [
        job for job in _parse_jobs(completed.stdout) if job.get("job_id") == job_id
    ]
    if len(matches) != 1:
        return result
    job = matches[0]
    terminal = job.get("job_state") in {"F", "C"} and "Exit_status" in job
    result = {
        **result,
        "terminal": terminal,
        "scheduler_record": job,
        "reason": "mpi_cleanup_unverified"
        if terminal
        else "scheduler_job_active_or_unknown",
    }
    if (
        terminal
        and isinstance(cleanup, Mapping)
        and cleanup.get("scheduler_job_id") == job_id
        and cleanup.get("ranks_gone") is True
        and cleanup.get("scope")
        == ("controller" if role == "controller" else MPI_CLEANUP_SCOPE)
    ):
        return {
            **result,
            "verified_dead": True,
            "ranks_gone": True,
            "cleanup": dict(cleanup),
            "reason": "verified_allocation_shutdown",
        }
    return result


def submit_pbs_job(qsub_executable: str | Path, script_path: str | Path) -> str:
    """PBS script 하나를 제출하고 scheduler가 돌려준 전체 job ID를 반환한다."""

    executable = Path(qsub_executable).expanduser().resolve()
    script = Path(script_path).expanduser().resolve()
    if not executable.is_file() or not script.is_file():
        raise FileNotFoundError(executable if not executable.is_file() else script)
    completed = subprocess.run(
        [str(executable), str(script)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"qsub failed: {completed.stderr.strip()}")
    job_id = (
        completed.stdout.strip().splitlines()[0] if completed.stdout.strip() else ""
    )
    if not job_id or any(character.isspace() for character in job_id):
        raise RuntimeError(f"qsub returned an invalid job ID: {job_id!r}")
    return job_id


def cancel_pbs_job(qdel_executable: str | Path, job_id: str) -> None:
    """명시한 job ID 하나를 qdel하며 실패를 조용히 무시하지 않는다."""

    executable = Path(qdel_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    if not job_id or any(character.isspace() for character in job_id):
        raise ValueError("invalid PBS job ID")
    subprocess.run(
        [str(executable), job_id], check=True, capture_output=True, text=True
    )


#: worker script가 export하고 provenance가 읽는 환경변수. 엔진 공통 이름이며 Slurm adapter도 같다.
PROVENANCE_ENVIRONMENT = {
    "queue_name": "ARCAS_TOWER_VASP_QUEUE_NAME",
    "compute_architecture": "ARCAS_TOWER_VASP_ARCHITECTURE",
    "node_count": "ARCAS_TOWER_VASP_NODES",
    "ranks_per_node": "ARCAS_TOWER_VASP_RANKS_PER_NODE",
    "threads_per_rank": "ARCAS_TOWER_VASP_THREADS_PER_RANK",
}


def pbs_execution_provenance(worker_id: str, mpi_ranks: int) -> dict[str, Any]:
    """PBS script가 명시한 queue/architecture/resource와 실제 node 이름을 기록한다.

    PBS 밖의 단위시험은 ``local-unset``으로 명확히 표시합니다. PBS job에서는 빠진 환경
    변수를 추정하지 않고 즉시 오류로 처리해 SKL/KNL 결과가 섞여도 출처를 잃지 않습니다.
    """

    job_id = os.environ.get("PBS_JOBID")
    if job_id is None:
        return {
            "worker_id": worker_id,
            "scheduler_job_id": "local-unset",
            "queue_name": "local-unset",
            "compute_architecture": "local-unset",
            "node_count": 1,
            "ranks_per_node": mpi_ranks,
            "threads_per_rank": 1,
            "mpi_ranks": mpi_ranks,
            "compute_node_names": ["local-unset"],
        }
    required = PROVENANCE_ENVIRONMENT
    missing = [name for name in required.values() if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"PBS worker provenance environment is missing: {missing}")
    nodefile_value = os.environ.get("PBS_NODEFILE")
    if not nodefile_value:
        raise RuntimeError(
            "PBS worker requires PBS_NODEFILE for compute-node provenance"
        )
    nodefile = Path(nodefile_value).expanduser().resolve()
    if not nodefile.is_file():
        raise FileNotFoundError(nodefile)
    node_names = tuple(
        dict.fromkeys(
            line.strip() for line in nodefile.read_text().splitlines() if line.strip()
        )
    )
    if not node_names:
        raise ValueError("PBS_NODEFILE contains no compute node names")
    values = {
        key: int(os.environ[environment_name])
        for key, environment_name in required.items()
        if key not in {"queue_name", "compute_architecture"}
    }
    if values["node_count"] != len(node_names):
        raise ValueError("PBS select does not match unique PBS_NODEFILE node count")
    if values["node_count"] * values["ranks_per_node"] != mpi_ranks:
        raise ValueError("PBS resources do not match worker MPI rank count")
    return {
        "worker_id": worker_id,
        "scheduler_job_id": str(job_id),
        "queue_name": str(os.environ[required["queue_name"]]),
        "compute_architecture": str(os.environ[required["compute_architecture"]]),
        **values,
        "mpi_ranks": mpi_ranks,
        "compute_node_names": list(node_names),
    }


def _pbs_lines(
    *,
    job_name: str,
    queue_name: str,
    account: str,
    core_dump_limit_blocks: int,
    resources: Mapping[str, Any],
    shell_prelude: Sequence[str],
) -> list[str]:
    """controller와 worker가 공유하는 PBS directive/prelude prefix를 만든다."""

    placement = resources.get("placement")
    if placement is None:
        raise ValueError("PBS resources require placement")
    text_values = (job_name, queue_name, account, str(placement))
    if any(not value or any(char in value for char in "\n\r") for value in text_values):
        raise ValueError("PBS text values cannot be empty or contain newlines")
    resource = (
        f"select={int(resources['nodes'])}:ncpus={int(resources['cpus_per_node'])}:"
        f"mpiprocs={int(resources['ranks_per_node'])}:"
        f"ompthreads={int(resources['threads_per_rank'])}"
    )
    lines = [
        "#!/bin/bash",
        f"#PBS -N {job_name}",
        f"#PBS -A {account}",
        f"#PBS -q {queue_name}",
        f"#PBS -l {resource}",
        f"#PBS -l walltime={resources['walltime']}",
        f"#PBS -l place={placement}",
        "set -euo pipefail",
        f"ulimit -c {int(core_dump_limit_blocks)}",
        # runtime source snapshot은 읽기 전용 실행 입력입니다. 각 PBS process가 같은
        # Lustre directory에 __pycache__를 만들지 않게 Python bytecode 쓰기를 막습니다.
        "export PYTHONDONTWRITEBYTECODE=1",
    ]
    # shell_prelude는 YAML이 소유한 shell 문장(module load …)이라 quoting하지 않고 그대로 쓴다.
    lines.extend(str(line) for line in shell_prelude)
    return lines


def _common_exports(
    *,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    hpc_config_path: str | Path,
    config_root: str | Path,
    queue_name: str,
    walltime_seconds: int,
) -> list[str]:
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


def write_worker_pbs_script(
    script_path: str | Path,
    *,
    job_name: str,
    queue_name: str,
    account: str,
    core_dump_limit_blocks: int,
    queue: Mapping[str, Any],
    shell_prelude: Sequence[str],
    python_executable: str | Path,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    hpc_config_path: str | Path,
    config_root: str | Path,
    campaign_directory: str | Path,
    worker_id: str,
    walltime_seconds: int,
) -> Path:
    """물리 설정 없이 worker entrypoint와 명시적 runtime만 담은 PBS script를 쓴다."""

    target = Path(script_path).expanduser().resolve()
    if not target.parent.is_dir() or target.exists():
        raise (
            FileExistsError(target)
            if target.exists()
            else FileNotFoundError(target.parent)
        )
    mpi_ranks = int(queue["nodes"]) * int(queue["ranks_per_node"])
    lines = _pbs_lines(
        job_name=job_name,
        queue_name=queue_name,
        account=account,
        core_dump_limit_blocks=core_dump_limit_blocks,
        resources=queue,
        shell_prelude=shell_prelude,
    )
    lines.extend(
        _common_exports(
            arcas_source_directory=arcas_source_directory,
            runtime_snapshot_path=runtime_snapshot_path,
            hpc_config_path=hpc_config_path,
            config_root=config_root,
            queue_name=queue_name,
            walltime_seconds=walltime_seconds,
        )
    )
    lines.extend(
        [
            "export ARCAS_TOWER_VASP_ARCHITECTURE="
            f"{shlex.quote(str(queue['architecture']))}",
            f"export ARCAS_TOWER_VASP_NODES={int(queue['nodes'])}",
            f"export ARCAS_TOWER_VASP_RANKS_PER_NODE={int(queue['ranks_per_node'])}",
            f"export ARCAS_TOWER_VASP_THREADS_PER_RANK={int(queue['threads_per_rank'])}",
            f"export ARCAS_TOWER_VASP_MPI_RANKS={mpi_ranks}",
            f"cd {shlex.quote(str(Path(campaign_directory).resolve()))}",
            " ".join(
                shlex.quote(value)
                for value in (
                    str(Path(python_executable).resolve()),
                    "-m",
                    "arcas.workflows.tower_vasp.entrypoint",
                    "_worker",
                    str(Path(campaign_directory).resolve()),
                    worker_id,
                )
            ),
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(0o700)
    return target


def write_controller_pbs_script(
    script_path: str | Path,
    *,
    job_name: str,
    queue_name: str,
    account: str,
    core_dump_limit_blocks: int,
    controller_resources: Mapping[str, Any],
    shell_prelude: Sequence[str],
    python_executable: str | Path,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    hpc_config_path: str | Path,
    config_root: str | Path,
    campaign_directory: str | Path,
    walltime_seconds: int,
    automatic_restart_count: int = 0,
) -> Path:
    """controller entrypoint만 호출하는 얇은 PBS script를 쓴다.

    ``controller_resources``는 YAML ``controller:`` 절(nodes·cpus_per_node·ranks_per_node·
    threads_per_rank·placement·walltime)이다. queue 자원은 쓰지 않는다 — controller는 계산하지 않는다.
    """

    target = Path(script_path).expanduser().resolve()
    if not target.parent.is_dir() or target.exists():
        raise (
            FileExistsError(target)
            if target.exists()
            else FileNotFoundError(target.parent)
        )
    lines = _pbs_lines(
        job_name=job_name,
        queue_name=queue_name,
        account=account,
        core_dump_limit_blocks=core_dump_limit_blocks,
        resources=controller_resources,
        shell_prelude=shell_prelude,
    )
    lines.extend(
        _common_exports(
            arcas_source_directory=arcas_source_directory,
            runtime_snapshot_path=runtime_snapshot_path,
            hpc_config_path=hpc_config_path,
            config_root=config_root,
            queue_name=queue_name,
            walltime_seconds=walltime_seconds,
        )
    )
    lines.extend(
        [
            "export ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT="
            f"{int(automatic_restart_count)}",
            f"cd {shlex.quote(str(Path(campaign_directory).resolve()))}",
            " ".join(
                shlex.quote(value)
                for value in (
                    str(Path(python_executable).resolve()),
                    "-m",
                    "arcas.workflows.tower_vasp.entrypoint",
                    "_controller",
                    str(Path(campaign_directory).resolve()),
                )
            ),
        ]
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(0o700)
    return target


class PbsScheduler:
    """``SchedulerAdapter`` 계약의 PBS(누리온) 구현.

    runtime snapshot의 ``qstat_executable``/``qsub_executable``/``qdel_executable``
    경로를 쓴다. 제출은 항상 로컬 ``qsub``이며 ``submit_host``는 받지 않는다(누리온은
    로그인 노드와 계산 노드 모두에서 제출할 수 있다).
    """

    kind = "pbs"

    def required_commands(self) -> tuple[str, ...]:
        return ("qsub", "qstat", "qdel")

    def query_jobs(
        self, runtime: Mapping[str, Any], *, user: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        jobs = query_pbs_jobs(str(runtime["qstat_executable"]), user=user)
        return tuple(normalize_pbs_job(job) for job in jobs)

    def job_dead(
        self,
        runtime: Mapping[str, Any],
        job_id: str,
        *,
        cleanup: Mapping[str, Any] | None = None,
        role: str = "worker",
    ) -> dict[str, Any]:
        return job_dead(
            str(runtime["qstat_executable"]), job_id, cleanup=cleanup, role=role
        )

    def submit(
        self,
        runtime: Mapping[str, Any],
        script: str | Path,
        *,
        submit_host: str | None = None,
    ) -> str:
        if submit_host is not None:
            raise ValueError("PBS adapter submits locally; submit_host must be null")
        return submit_pbs_job(str(runtime["qsub_executable"]), script)

    def current_job_id(self) -> str | None:
        value = os.environ.get("PBS_JOBID")
        return value if value else None

    def execution_provenance(self, worker_id: str, mpi_ranks: int) -> dict[str, Any]:
        return pbs_execution_provenance(worker_id, mpi_ranks)

    def mpi_cleanup_scope(self) -> str:
        return MPI_CLEANUP_SCOPE

    def mpi_cleanup_check(
        self, execution: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        # 누리온에는 allocation 안에서 rank 소멸을 증명할 site 도구가 없다. 증거를 지어내지
        # 않고 None을 돌려주면 엔진은 lease 만료와 qstat history로만 회수를 판단한다.
        return None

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
        queue_runtime = hpc.queue_runtime(queue_name)
        return write_worker_pbs_script(
            script_path,
            job_name=job_name,
            queue_name=queue_name,
            account=str(hpc.scheduler["pbs"]["account"]),
            core_dump_limit_blocks=int(hpc.scheduler["core_dump_limit_blocks"]),
            queue=hpc.queues[queue_name],
            shell_prelude=queue_runtime["shell_prelude"],
            python_executable=str(queue_runtime["python_executable"]),
            arcas_source_directory=str(runtime["arcas_source_directory"]),
            runtime_snapshot_path=str(runtime["runtime_snapshot_path"]),
            hpc_config_path=str(runtime["hpc_config_path"]),
            config_root=config_root,
            campaign_directory=campaign_directory,
            worker_id=worker_id,
            walltime_seconds=walltime_seconds,
        )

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
        queue_runtime = hpc.queue_runtime(queue_name)
        return write_controller_pbs_script(
            script_path,
            job_name=job_name,
            queue_name=queue_name,
            account=str(hpc.scheduler["pbs"]["account"]),
            core_dump_limit_blocks=int(hpc.scheduler["core_dump_limit_blocks"]),
            controller_resources=hpc.controller,
            shell_prelude=queue_runtime["shell_prelude"],
            python_executable=str(queue_runtime["python_executable"]),
            arcas_source_directory=str(runtime["arcas_source_directory"]),
            runtime_snapshot_path=str(runtime["runtime_snapshot_path"]),
            hpc_config_path=str(runtime["hpc_config_path"]),
            config_root=config_root,
            campaign_directory=campaign_directory,
            walltime_seconds=walltime_seconds,
            automatic_restart_count=automatic_restart_count,
        )


__all__ = [
    "MPI_CLEANUP_SCOPE",
    "PROVENANCE_ENVIRONMENT",
    "PbsScheduler",
    "cancel_pbs_job",
    "job_dead",
    "normalize_pbs_job",
    "pbs_execution_provenance",
    "query_pbs_jobs",
    "submit_pbs_job",
    "write_controller_pbs_script",
    "write_worker_pbs_script",
]
