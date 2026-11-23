"""한강 Slurm adapter: 조회·제출·종료 검증과 controller/worker script rendering.

공통 엔진(``engine/``)은 :class:`SlurmScheduler` 를 ``engine.scheduler.SchedulerAdapter`` 계약으로만
쓴다. 모든 Slurm 명령은 ``--json``(``squeue``·``sacct``) 또는 ``--parsable``(``sbatch``) 출력을
읽어 사람이 보는 표의 열 위치에 의존하지 않는다 (Slurm 26.05에서 실측, 2026-11-02).

schema 7 queue 키 → sbatch directive
------------------------------------
```text
nodes            → --nodes
ranks_per_node   → --ntasks-per-node
cpus_per_rank    → --cpus-per-task     (srun -c 와 같아야 한다: mpi_arguments의 {cpus_per_rank})
gres             → --gres              (null이면 생략)
exclusive        → --exclusive         (true일 때만)
walltime         → --time
placement        → (Slurm은 쓰지 않음, null)
scheduler.slurm.comment → --comment    (한강 cli_filter 필수: "field=mse;appl=vasp")
```

Slurm 상태 → 정규화 상태
------------------------
```text
PENDING CONFIGURING REQUEUED RESIZING            → QUEUED
RUNNING COMPLETING STAGE_OUT SIGNALING           → RUNNING
SUSPENDED STOPPED REQUEUE_HOLD REQUEUE_FED
SPECIAL_EXIT                                     → HELD
COMPLETED FAILED CANCELLED TIMEOUT NODE_FAIL
PREEMPTED BOOT_FAIL DEADLINE OUT_OF_MEMORY       → FINISHED
그 밖                                             → UNKNOWN
```
``squeue --json``의 ``job_state``는 목록(``["RUNNING"]``)이며 첫 항목이 기본 상태다.

제출 호스트
---------
한강 로그인 노드는 CPU job은 clogin에서, GPU job은 glogin에서만 제출할 수 있다(사용자 규칙).
계산 노드에서는 두 파티션 모두 로컬 ``sbatch``가 된다(2026-11-02 probe). 그래서 queue의
``submit_host``가 ``null``이면 로컬 제출, 호스트 이름이면 ``ssh -o BatchMode=yes <host>``로
그 호스트에서 제출한다. 어느 쪽이든 cwd를 script 디렉터리(campaign/launchers, /scratch 아래)로
옮긴 뒤 실행한다 — 한강 cli_filter가 제출 cwd를 /scratch·/appsdata 아래로 제한하기 때문이다.

MPI 정리 증거
-----------
한강은 ``ProctrackType=proctrack/cgroup``이라 ``srun`` step이 끝나면 Slurm이 step의 cgroup 안
process를 모두 거두고, job이 종료 상태가 되면 allocation의 cgroup 전체가 사라진다. 그래서

- worker 안에서는 :meth:`SlurmScheduler.mpi_cleanup_check` 가 ``squeue --steps``로 같은 job에
  VASP step이 남아 있지 않음을 확인한 뒤 ``scope: slurm_allocation`` 증거를 남기고,
- worker가 증거를 남기지 못한 채 죽었을 때(scancel, walltime)는 :func:`job_dead` 가 ``sacct`` 종료
  record와 preflight가 pin한 ``proctrack_type == proctrack/cgroup`` 을 근거로 같은 증거를 합성한다.

PBS(누리온)에서는 allocation 종료가 rank 소멸을 보장하지 않아 두 번째 경로가 없다. preflight는
``scontrol show config``의 ``ProctrackType``이 YAML ``scheduler.slurm.proctrack_type``과 같은지 검사해
snapshot에 pin한다(:meth:`SlurmScheduler.preflight_snapshot`).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from arcas.workflows.tower_vasp.engine.scheduler import (
    PROVENANCE_ENVIRONMENT,
    SubmissionRejected,
    entrypoint_command,
    make_job_record,
    prepare_script_target,
    script_common_exports,
    worker_resource_exports,
)

#: ``job_dead``가 worker allocation 정리 증거에 요구하는 scope 값.
MPI_CLEANUP_SCOPE = "slurm_allocation"

#: Slurm 기본 상태 이름 → 정규화 상태. 표에 없는 이름은 UNKNOWN이다.
_STATE_BY_NAME = {
    "PENDING": "QUEUED",
    "CONFIGURING": "QUEUED",
    "REQUEUED": "QUEUED",
    "RESIZING": "QUEUED",
    "RUNNING": "RUNNING",
    "COMPLETING": "RUNNING",
    "STAGE_OUT": "RUNNING",
    "SIGNALING": "RUNNING",
    "SUSPENDED": "HELD",
    "STOPPED": "HELD",
    "REQUEUE_HOLD": "HELD",
    "REQUEUE_FED": "HELD",
    "SPECIAL_EXIT": "HELD",
    "COMPLETED": "FINISHED",
    "FAILED": "FINISHED",
    "CANCELLED": "FINISHED",
    "TIMEOUT": "FINISHED",
    "NODE_FAIL": "FINISHED",
    "PREEMPTED": "FINISHED",
    "BOOT_FAIL": "FINISHED",
    "DEADLINE": "FINISHED",
    "OUT_OF_MEMORY": "FINISHED",
}

#: batch job 자체가 만드는 step 이름. 이들만 남아 있으면 VASP rank는 모두 사라진 것이다.
_HOUSEKEEPING_STEP_SUFFIXES = (".batch", ".extern", ".interactive")


def _base_state(value: Any) -> str:
    """``job_state``(목록 또는 문자열)에서 기본 상태 이름을 꺼낸다."""

    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    text = str(value).upper()
    # sacct는 "CANCELLED by <uid>" 처럼 뒤에 설명이 붙을 수 있다.
    return text.split()[0] if text else ""


def _run_json(executable: str | Path, arguments: Sequence[str]) -> dict[str, Any]:
    """``--json`` 출력을 읽는다. 실패를 숨기지 않는다."""

    path = Path(executable).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    completed = subprocess.run(
        [str(path), *arguments, "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{path.name} failed ({completed.returncode}): {completed.stderr.strip()}"
        )
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{path.name} returned invalid JSON") from exc
    if not isinstance(document, dict) or not isinstance(document.get("jobs"), list):
        raise RuntimeError(f"{path.name} JSON lacks a jobs list")
    return document


def _exit_status(job: Mapping[str, Any]) -> int | None:
    code = job.get("exit_code")
    if isinstance(code, Mapping):
        number = code.get("return_code")
        if isinstance(number, Mapping) and number.get("set"):
            return int(number.get("number", 0))
    return None


def normalize_slurm_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """``squeue --json`` job 하나를 엔진 공통 job record로 바꾼다."""

    state = _STATE_BY_NAME.get(_base_state(job.get("job_state")), "UNKNOWN")
    return make_job_record(
        job_id=str(job.get("job_id", "")),
        name=str(job.get("name", "")),
        queue=str(job.get("partition", "")),
        user=str(job.get("user_name", "")),
        state=state,
        exit_status=_exit_status(job) if state == "FINISHED" else None,
        raw=job,
    )


def query_slurm_jobs(
    squeue_executable: str | Path,
    *,
    user: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """``squeue --json``으로 live job을 읽어 정규화한다. ``user``가 있으면 그 사용자만 조회한다."""

    arguments = ["-u", user] if user is not None else []
    document = _run_json(squeue_executable, arguments)
    return tuple(normalize_slurm_job(job) for job in document["jobs"])


#: job 종료만으로 rank 소멸을 보장하는 process tracking 방식.
CGROUP_PROCTRACK = "proctrack/cgroup"


def job_dead(
    sacct_executable: str | Path,
    job_id: str,
    *,
    cleanup: Mapping[str, Any] | None = None,
    role: str = "worker",
    proctrack_type: str | None = None,
) -> dict[str, Any]:
    """``sacct`` 종료 record와 allocation 정리 근거가 함께 있어야 회수를 허용한다.

    반환값은 PBS adapter와 같은 모양이다: ``terminal``은 Slurm이 종료 상태를 기록했다는 관측,
    ``verified_dead``는 MPI rank 전체 종료까지 검증됐다는 뜻이다. ``sacct``가 job을 모르거나
    실패하면 unknown이며 재제출 근거가 아니다.

    정리 근거는 둘 중 하나다: worker가 남긴 ``cleanup``(``squeue --steps`` 확인), 또는
    ``proctrack_type``이 ``proctrack/cgroup``일 때 종료 record 자체(allocation cgroup 소멸).
    후자는 preflight가 ``scontrol show config``로 확인해 snapshot에 pin한 값일 때만 쓴다.
    """

    if role not in {"worker", "controller"}:
        raise ValueError("unknown Slurm job role")
    if (
        not isinstance(job_id, str)
        or not job_id
        or job_id.startswith("-")
        or any(c.isspace() for c in job_id)
    ):
        raise ValueError("invalid Slurm job identity")
    result = {
        "scheduler_job_id": job_id,
        "verified_dead": False,
        "terminal": False,
        "reason": "scheduler_history_unknown",
    }
    try:
        document = _run_json(sacct_executable, ["-j", job_id, "-X"])
    except (RuntimeError, FileNotFoundError):
        return result
    matches = [job for job in document["jobs"] if str(job.get("job_id")) == job_id]
    if len(matches) != 1:
        return result
    job = matches[0]
    state_value = job.get("state")
    current = state_value.get("current") if isinstance(state_value, Mapping) else None
    state = _STATE_BY_NAME.get(_base_state(current), "UNKNOWN")
    terminal = state == "FINISHED"
    result = {
        **result,
        "terminal": terminal,
        "scheduler_record": {
            "state": _base_state(current),
            "exit_status": _exit_status(job),
            "nodes": job.get("nodes"),
            "partition": job.get("partition"),
        },
        "reason": "mpi_cleanup_unverified"
        if terminal
        else "scheduler_job_active_or_unknown",
    }
    expected_scope = "controller" if role == "controller" else MPI_CLEANUP_SCOPE
    if (
        terminal
        and isinstance(cleanup, Mapping)
        and cleanup.get("scheduler_job_id") == job_id
        and cleanup.get("ranks_gone") is True
        and cleanup.get("scope") == expected_scope
    ):
        return {
            **result,
            "verified_dead": True,
            "ranks_gone": True,
            "cleanup": dict(cleanup),
            "reason": "verified_allocation_shutdown",
        }
    if terminal and proctrack_type == CGROUP_PROCTRACK:
        synthesized = {
            "scheduler_job_id": job_id,
            "ranks_gone": True,
            "scope": expected_scope,
            "evidence": {
                "basis": "job terminal under proctrack/cgroup",
                "sacct_state": result["scheduler_record"]["state"],
                "proctrack_type": proctrack_type,
            },
        }
        return {
            **result,
            "verified_dead": True,
            "ranks_gone": True,
            "cleanup": synthesized,
            "reason": "verified_allocation_shutdown_by_cgroup_proctrack",
        }
    return result


def read_proctrack_type(scontrol_executable: str | Path) -> str:
    """``scontrol show config``에서 ``ProctrackType`` 값을 읽는다."""

    executable = Path(scontrol_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    completed = subprocess.run(
        [str(executable), "show", "config"], check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(f"scontrol show config failed: {completed.stderr.strip()}")
    for line in completed.stdout.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "ProctrackType":
            return value.strip()
    raise RuntimeError("scontrol show config has no ProctrackType")


def _parse_sbatch_job_id(stdout: str) -> str:
    """``sbatch --parsable`` 출력(``<jobid>`` 또는 ``<jobid>;<cluster>``)에서 job ID를 꺼낸다.

    한강 cli_filter는 stderr에 경고를 내지만 stdout은 ID 한 줄이다. 혹시 섞여도 숫자로 시작하는
    마지막 줄만 받는다.
    """

    candidates = [
        line.strip()
        for line in stdout.splitlines()
        if line.strip() and line.strip()[0].isdigit()
    ]
    if not candidates:
        raise RuntimeError(f"sbatch returned no job ID: {stdout!r}")
    job_id = candidates[-1].split(";", 1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"sbatch returned an invalid job ID: {job_id!r}")
    return job_id


#: 중첩 제출 때 부모 allocation에서 새 job으로 새어 들어가면 안 되는 환경변수 접두어.
_ALLOCATION_ENVIRONMENT_PREFIXES = ("SLURM_", "SBATCH_", "SRUN_", "SLURMD_")


def submission_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """``sbatch`` 자식 process에 넘길 환경: 부모 Slurm allocation의 변수를 모두 뺀다.

    controller는 Slurm job 안에서 worker를 제출한다. ``sbatch``는 기본(``--export=ALL``)으로 현재
    환경을 새 job에 복사하므로 controller allocation의 ``SLURM_MEM_PER_CPU``·``SLURM_CPUS_PER_TASK``
    같은 값이 worker job에 들어가고, worker의 ``srun``이 그 값으로 step을 만들어 VASP가 OOM으로
    죽었다(한강 pilot v4, 2026-11-03, step 1202587.0). 사용자 환경(PATH, VASP_* 등)은 그대로 둔다.
    """

    return {
        key: value
        for key, value in environment.items()
        if not key.startswith(_ALLOCATION_ENVIRONMENT_PREFIXES)
    }


def submit_slurm_job(
    sbatch_executable: str | Path,
    script_path: str | Path,
    *,
    submit_host: str | None = None,
    ssh_executable: str | Path | None = None,
) -> str:
    """script를 제출하고 job ID를 반환한다. ``submit_host``가 있으면 ssh로 그 호스트에서 제출한다.

    두 경우 모두 cwd를 script 디렉터리로 옮기고(한강 제출 cwd 제한), 부모 allocation의 ``SLURM_*``
    환경변수는 넘기지 않는다(:func:`submission_environment`). ssh는 ``BatchMode=yes``라 암호를
    묻는 대신 즉시 실패하고, 그 실패는 ``RuntimeError``로 올라가 controller가 다음 polling에서
    다시 판단한다. 로컬 ``sbatch``가 비정상 종료하면 :class:`SubmissionRejected`다.
    """

    script = Path(script_path).expanduser().resolve()
    if not script.is_file():
        raise FileNotFoundError(script)
    sbatch = Path(sbatch_executable).expanduser().resolve()
    environment = submission_environment(os.environ)
    if submit_host is None:
        if not sbatch.is_file():
            raise FileNotFoundError(sbatch)
        command = [str(sbatch), "--parsable", str(script)]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            cwd=str(script.parent),
            env=environment,
        )
    else:
        ssh = Path(ssh_executable or "/usr/bin/ssh").expanduser().resolve()
        if not ssh.is_file():
            raise FileNotFoundError(ssh)
        remote = (
            f"cd {shlex.quote(str(script.parent))} && "
            f"{shlex.quote(str(sbatch))} --parsable {shlex.quote(str(script))}"
        )
        command = [
            str(ssh),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=30",
            str(submit_host),
            remote,
        ]
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, env=environment
        )
    if completed.returncode != 0:
        message = f"sbatch failed ({completed.returncode}): {completed.stderr.strip()}"
        if submit_host is None:
            # 로컬 sbatch의 비정상 종료는 job이 만들어지지 않았다는 뜻이다. ssh 경유는 연결이
            # 끊긴 뒤 원격 sbatch가 성공했을 수 있으므로 응답 유실로 둔다.
            raise SubmissionRejected(message)
        raise RuntimeError(message)
    return _parse_sbatch_job_id(completed.stdout)


def cancel_slurm_job(scancel_executable: str | Path, job_id: str) -> None:
    """명시한 job ID 하나를 scancel하며 실패를 조용히 무시하지 않는다."""

    executable = Path(scancel_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    if not job_id or any(character.isspace() for character in job_id):
        raise ValueError("invalid Slurm job ID")
    subprocess.run(
        [str(executable), job_id], check=True, capture_output=True, text=True
    )


def _hostnames(scontrol_executable: str | Path, nodelist: str) -> tuple[str, ...]:
    """``scontrol show hostnames``로 압축 nodelist(``node[1830-1831]``)를 풀어 고유 이름을 만든다."""

    executable = Path(scontrol_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    completed = subprocess.run(
        [str(executable), "show", "hostnames", nodelist],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"scontrol show hostnames failed: {completed.stderr.strip()}"
        )
    names = tuple(
        dict.fromkeys(
            line.strip() for line in completed.stdout.splitlines() if line.strip()
        )
    )
    if not names:
        raise ValueError("SLURM_JOB_NODELIST expands to no compute node names")
    return names


def slurm_execution_provenance(
    worker_id: str,
    mpi_ranks: int,
    *,
    scontrol_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Slurm script가 export한 queue/architecture/resource와 실제 node 이름을 기록한다.

    Slurm 밖의 단위시험은 ``local-unset``으로 표시한다. job 안에서는 빠진 값을 추정하지 않는다.
    """

    job_id = os.environ.get("SLURM_JOB_ID")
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
        raise RuntimeError(f"Slurm worker provenance environment is missing: {missing}")
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        raise RuntimeError(
            "Slurm worker requires SLURM_JOB_NODELIST for compute-node provenance"
        )
    node_names = _hostnames(scontrol_executable or "/usr/bin/scontrol", nodelist)
    values = {
        key: int(os.environ[environment_name])
        for key, environment_name in required.items()
        if key not in {"queue_name", "compute_architecture"}
    }
    if values["node_count"] != len(node_names):
        raise ValueError("Slurm nodes does not match unique SLURM_JOB_NODELIST count")
    if values["node_count"] * values["ranks_per_node"] != mpi_ranks:
        raise ValueError("Slurm resources do not match worker MPI rank count")
    return {
        "worker_id": worker_id,
        "scheduler_job_id": str(job_id),
        "queue_name": str(os.environ[required["queue_name"]]),
        "compute_architecture": str(os.environ[required["compute_architecture"]]),
        **values,
        "mpi_ranks": mpi_ranks,
        "compute_node_names": list(node_names),
    }


def remaining_vasp_steps(
    squeue_executable: str | Path, job_id: str
) -> tuple[str, ...] | None:
    """같은 job에 batch/extern 외의 step이 남아 있는지 본다. 조회 실패면 ``None``."""

    executable = Path(squeue_executable).expanduser().resolve()
    if not executable.is_file():
        return None
    completed = subprocess.run(
        [str(executable), "--steps", "-j", job_id, "-h", "-o", "%i"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    steps = tuple(
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip() and not line.strip().endswith(_HOUSEKEEPING_STEP_SUFFIXES)
    )
    return steps


def _sbatch_lines(
    *,
    job_name: str,
    queue_name: str,
    comment: str,
    core_dump_limit_blocks: int,
    resources: Mapping[str, Any],
    shell_prelude: Sequence[str],
    log_directory: Path,
) -> list[str]:
    """controller와 worker가 공유하는 ``#SBATCH`` directive/prelude prefix를 만든다."""

    text_values = (job_name, queue_name, comment)
    if any(not value or any(char in value for char in "\n\r") for value in text_values):
        raise ValueError("Slurm text values cannot be empty or contain newlines")
    gres = resources.get("gres")
    exclusive = bool(resources.get("exclusive"))
    # 공유(non-exclusive) GPU 할당은 GRES에서 CPU/노드를 자동 산정하므로 task 수는
    # --ntasks-per-node 로만 적는다. 한강 cli_filter는 이때 --nodes/--cpus-per-task를 거부한다
    # (2026-11-03 pilot 실측: "Single-node GPU jobs cannot specify CPU … other than --ntasks-per-node").
    shared_gpu = bool(gres) and not exclusive
    if shared_gpu and int(resources["nodes"]) != 1:
        raise ValueError(
            "a shared (non-exclusive) GPU allocation must be a single node"
        )
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={queue_name}",
    ]
    if not shared_gpu:
        lines.append(f"#SBATCH --nodes={int(resources['nodes'])}")
    lines.append(f"#SBATCH --ntasks-per-node={int(resources['ranks_per_node'])}")
    if not shared_gpu:
        lines.append(f"#SBATCH --cpus-per-task={int(resources['cpus_per_rank'])}")
    lines.extend(
        [
            f"#SBATCH --time={resources['walltime']}",
            f"#SBATCH --comment={shlex.quote(comment)}",
            f"#SBATCH --output={shlex.quote(str(log_directory / '%x_%j.out'))}",
            f"#SBATCH --error={shlex.quote(str(log_directory / '%x_%j.err'))}",
        ]
    )
    if gres:
        lines.append(f"#SBATCH --gres={gres}")
    if exclusive:
        lines.append("#SBATCH --exclusive")
    lines.extend(
        [
            "set -euo pipefail",
            f"ulimit -c {int(core_dump_limit_blocks)}",
            # runtime source snapshot은 읽기 전용 실행 입력입니다. 각 process가 같은
            # 공유 디렉터리에 __pycache__를 만들지 않게 Python bytecode 쓰기를 막습니다.
            "export PYTHONDONTWRITEBYTECODE=1",
        ]
    )
    # shell_prelude는 YAML이 소유한 shell 문장(source env.sh, export OMP_NUM_THREADS …)이라
    # quoting하지 않고 그대로 쓴다.
    lines.extend(str(line) for line in shell_prelude)
    return lines


def write_worker_sbatch_script(
    script_path: str | Path,
    *,
    job_name: str,
    queue_name: str,
    comment: str,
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
    """물리 설정 없이 worker entrypoint와 명시적 runtime만 담은 sbatch script를 쓴다."""

    target = prepare_script_target(script_path)
    lines = _sbatch_lines(
        job_name=job_name,
        queue_name=queue_name,
        comment=comment,
        core_dump_limit_blocks=core_dump_limit_blocks,
        resources=queue,
        shell_prelude=shell_prelude,
        log_directory=target.parent,
    )
    lines.extend(
        script_common_exports(
            arcas_source_directory=arcas_source_directory,
            runtime_snapshot_path=runtime_snapshot_path,
            hpc_config_path=hpc_config_path,
            config_root=config_root,
            queue_name=queue_name,
            walltime_seconds=walltime_seconds,
        )
    )
    lines.extend(worker_resource_exports(queue))
    lines.append(
        entrypoint_command(python_executable, campaign_directory, "worker", worker_id)
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(0o700)
    return target


def write_controller_sbatch_script(
    script_path: str | Path,
    *,
    job_name: str,
    queue_name: str,
    comment: str,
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
    """controller entrypoint만 호출하는 얇은 sbatch script를 쓴다."""

    target = prepare_script_target(script_path)
    lines = _sbatch_lines(
        job_name=job_name,
        queue_name=queue_name,
        comment=comment,
        core_dump_limit_blocks=core_dump_limit_blocks,
        resources=controller_resources,
        shell_prelude=shell_prelude,
        log_directory=target.parent,
    )
    lines.extend(
        script_common_exports(
            arcas_source_directory=arcas_source_directory,
            runtime_snapshot_path=runtime_snapshot_path,
            hpc_config_path=hpc_config_path,
            config_root=config_root,
            queue_name=queue_name,
            walltime_seconds=walltime_seconds,
        )
    )
    lines.append(
        "export ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT="
        f"{int(automatic_restart_count)}"
    )
    lines.append(
        entrypoint_command(python_executable, campaign_directory, "controller")
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target.chmod(0o700)
    return target


class SlurmScheduler:
    """``SchedulerAdapter`` 계약의 Slurm(한강) 구현.

    runtime snapshot의 ``sbatch_executable``/``squeue_executable``/``sacct_executable``/
    ``scancel_executable``/``scontrol_executable``/``ssh_executable`` 경로를 쓴다.
    """

    kind = "slurm"

    def required_commands(self) -> tuple[str, ...]:
        return ("sbatch", "squeue", "sacct", "scancel", "scontrol", "ssh")

    def preflight_snapshot(
        self, hpc: Any, scheduler_paths: Mapping[str, str]
    ) -> dict[str, Any]:
        expected = str(hpc.scheduler["slurm"]["proctrack_type"])
        actual = read_proctrack_type(scheduler_paths["scontrol"])
        if actual != expected:
            raise RuntimeError(
                f"Slurm ProctrackType is {actual!r} but the HPC YAML expects {expected!r}"
            )
        return {"proctrack_type": actual}

    def query_jobs(
        self, runtime: Mapping[str, Any], *, user: str | None = None
    ) -> tuple[dict[str, Any], ...]:
        return query_slurm_jobs(str(runtime["squeue_executable"]), user=user)

    def job_dead(
        self,
        runtime: Mapping[str, Any],
        job_id: str,
        *,
        cleanup: Mapping[str, Any] | None = None,
        role: str = "worker",
    ) -> dict[str, Any]:
        return job_dead(
            str(runtime["sacct_executable"]),
            job_id,
            cleanup=cleanup,
            role=role,
            proctrack_type=runtime.get("proctrack_type"),
        )

    def submit(
        self,
        runtime: Mapping[str, Any],
        script: str | Path,
        *,
        submit_host: str | None = None,
    ) -> str:
        return submit_slurm_job(
            str(runtime["sbatch_executable"]),
            script,
            submit_host=submit_host,
            ssh_executable=runtime.get("ssh_executable"),
        )

    def current_job_id(self) -> str | None:
        value = os.environ.get("SLURM_JOB_ID")
        return value if value else None

    def execution_provenance(self, worker_id: str, mpi_ranks: int) -> dict[str, Any]:
        return slurm_execution_provenance(worker_id, mpi_ranks)

    def mpi_cleanup_scope(self) -> str:
        return MPI_CLEANUP_SCOPE

    def mpi_cleanup_check(
        self, runtime: Mapping[str, Any], execution: Mapping[str, Any]
    ) -> Mapping[str, Any] | None:
        """같은 job에 VASP step이 남아 있지 않을 때만 allocation 정리 증거를 만든다.

        ``squeue --steps`` 조회가 실패하거나 step이 남아 있으면 ``None``이다. 증거에는 남은 step
        목록(빈 목록)과 조회 명령을 함께 적어 사후 감사가 가능하게 한다.
        """

        job_id = str(execution.get("scheduler_job_id", ""))
        if not job_id or job_id == "local-unset":
            return None
        squeue = str(runtime["squeue_executable"])
        steps = remaining_vasp_steps(squeue, job_id)
        if steps is None or steps:
            return None
        return {
            "scheduler_job_id": job_id,
            "ranks_gone": True,
            "scope": MPI_CLEANUP_SCOPE,
            "evidence": {
                "command": f"{squeue} --steps -j {job_id} -h -o %i",
                "remaining_steps": [],
                "proctrack": "proctrack/cgroup",
            },
        }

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
        return write_worker_sbatch_script(
            script_path,
            job_name=job_name,
            queue_name=queue_name,
            comment=str(hpc.scheduler["slurm"]["comment"]),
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
        return write_controller_sbatch_script(
            script_path,
            job_name=job_name,
            queue_name=queue_name,
            comment=str(hpc.scheduler["slurm"]["comment"]),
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
    "CGROUP_PROCTRACK",
    "MPI_CLEANUP_SCOPE",
    "SlurmScheduler",
    "cancel_slurm_job",
    "job_dead",
    "normalize_slurm_job",
    "query_slurm_jobs",
    "read_proctrack_type",
    "remaining_vasp_steps",
    "slurm_execution_provenance",
    "submission_environment",
    "submit_slurm_job",
    "write_controller_sbatch_script",
    "write_worker_sbatch_script",
]
