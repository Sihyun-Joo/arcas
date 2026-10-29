"""누리온 PBS 조회·제출과 controller/worker script rendering."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence


def query_nurion_jobs(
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
    cleanup : site에서 검증한 pbs_job_id/ranks_gone/scope 근거. launcher 종료만으로 만들면 안 된다.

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
        "pbs_job_id": job_id,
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
        and cleanup.get("pbs_job_id") == job_id
        and cleanup.get("ranks_gone") is True
        and cleanup.get("scope")
        == ("controller" if role == "controller" else "pbs_allocation")
    ):
        return {
            **result,
            "verified_dead": True,
            "ranks_gone": True,
            "cleanup": dict(cleanup),
            "reason": "verified_allocation_shutdown",
        }
    return result


def submit_nurion_job(qsub_executable: str | Path, script_path: str | Path) -> str:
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


def cancel_nurion_job(qdel_executable: str | Path, job_id: str) -> None:
    """명시한 job ID 하나를 qdel하며 실패를 조용히 무시하지 않는다."""

    executable = Path(qdel_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    if not job_id or any(character.isspace() for character in job_id):
        raise ValueError("invalid PBS job ID")
    subprocess.run(
        [str(executable), job_id], check=True, capture_output=True, text=True
    )


def _pbs_lines(
    *,
    job_name: str,
    queue_name: str,
    account: str,
    core_dump_limit_blocks: int,
    queue: Mapping[str, Any],
    module_loads: Sequence[str],
) -> list[str]:
    """controller와 worker가 공유하는 PBS directive/module prefix를 만든다."""

    text_values = (job_name, queue_name, account, str(queue["placement"]))
    if any(not value or any(char in value for char in "\n\r") for value in text_values):
        raise ValueError("PBS text values cannot be empty or contain newlines")
    resource = (
        f"select={int(queue['select'])}:ncpus={int(queue['ncpus'])}:"
        f"mpiprocs={int(queue['mpiprocs'])}:ompthreads={int(queue['ompthreads'])}"
    )
    lines = [
        "#!/bin/bash",
        f"#PBS -N {job_name}",
        f"#PBS -A {account}",
        f"#PBS -q {queue_name}",
        f"#PBS -l {resource}",
        f"#PBS -l walltime={queue['walltime']}",
        f"#PBS -l place={queue['placement']}",
        "set -euo pipefail",
        f"ulimit -c {int(core_dump_limit_blocks)}",
        # runtime source snapshot은 읽기 전용 실행 입력입니다. 각 PBS process가 같은
        # Lustre directory에 __pycache__를 만들지 않게 Python bytecode 쓰기를 막습니다.
        "export PYTHONDONTWRITEBYTECODE=1",
    ]
    for module in module_loads:
        lines.append(f"module load {shlex.quote(str(module))}")
    return lines


def write_worker_pbs_script(
    script_path: str | Path,
    *,
    job_name: str,
    queue_name: str,
    account: str,
    core_dump_limit_blocks: int,
    queue: Mapping[str, Any],
    module_loads: Sequence[str],
    python_executable: str | Path,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    nurion_config_path: str | Path,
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
    mpi_ranks = int(queue["select"]) * int(queue["mpiprocs"])
    lines = _pbs_lines(
        job_name=job_name,
        queue_name=queue_name,
        account=account,
        core_dump_limit_blocks=core_dump_limit_blocks,
        queue=queue,
        module_loads=module_loads,
    )
    lines.extend(
        [
            f"export PYTHONPATH={shlex.quote(str(Path(arcas_source_directory).resolve()))}",
            "export ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT="
            f"{shlex.quote(str(Path(runtime_snapshot_path).resolve()))}",
            "export ARCAS_TOWER_VASP_NURION_CONFIG="
            f"{shlex.quote(str(Path(nurion_config_path).resolve()))}",
            f"export ARCAS_CONFIG_ROOT={shlex.quote(str(Path(config_root).resolve()))}",
            f"export ARCAS_TOWER_VASP_QUEUE_NAME={shlex.quote(queue_name)}",
            "export ARCAS_TOWER_VASP_ARCHITECTURE="
            f"{shlex.quote(str(queue['architecture']))}",
            f"export ARCAS_TOWER_VASP_SELECT={int(queue['select'])}",
            f"export ARCAS_TOWER_VASP_MPIPROCS_PER_NODE={int(queue['mpiprocs'])}",
            f"export ARCAS_TOWER_VASP_OMPTHREADS={int(queue['ompthreads'])}",
            f"export ARCAS_TOWER_VASP_MPI_RANKS={mpi_ranks}",
            f"export ARCAS_TOWER_VASP_DEADLINE_EPOCH_S=$(( $(date +%s) + {int(walltime_seconds)} ))",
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
    queue: Mapping[str, Any],
    controller_resources: Mapping[str, Any],
    module_loads: Sequence[str],
    python_executable: str | Path,
    arcas_source_directory: str | Path,
    runtime_snapshot_path: str | Path,
    nurion_config_path: str | Path,
    config_root: str | Path,
    campaign_directory: str | Path,
    walltime_seconds: int,
    automatic_restart_count: int = 0,
) -> Path:
    """controller entrypoint만 호출하는 얇은 PBS script를 쓴다."""

    target = Path(script_path).expanduser().resolve()
    if not target.parent.is_dir() or target.exists():
        raise (
            FileExistsError(target)
            if target.exists()
            else FileNotFoundError(target.parent)
        )
    controller_queue = {
        **dict(queue),
        "select": int(controller_resources["select"]),
        "ncpus": int(controller_resources["ncpus"]),
        "mpiprocs": int(controller_resources["mpiprocs"]),
        "ompthreads": int(controller_resources["ompthreads"]),
        "placement": str(controller_resources["placement"]),
        "walltime": str(controller_resources["walltime"]),
    }
    lines = _pbs_lines(
        job_name=job_name,
        queue_name=queue_name,
        account=account,
        core_dump_limit_blocks=core_dump_limit_blocks,
        queue=controller_queue,
        module_loads=module_loads,
    )
    lines.extend(
        [
            f"export PYTHONPATH={shlex.quote(str(Path(arcas_source_directory).resolve()))}",
            "export ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT="
            f"{shlex.quote(str(Path(runtime_snapshot_path).resolve()))}",
            "export ARCAS_TOWER_VASP_NURION_CONFIG="
            f"{shlex.quote(str(Path(nurion_config_path).resolve()))}",
            "export ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT="
            f"{int(automatic_restart_count)}",
            f"export ARCAS_CONFIG_ROOT={shlex.quote(str(Path(config_root).resolve()))}",
            f"export ARCAS_TOWER_VASP_QUEUE_NAME={shlex.quote(queue_name)}",
            f"export ARCAS_TOWER_VASP_DEADLINE_EPOCH_S=$(( $(date +%s) + {int(walltime_seconds)} ))",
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


__all__ = [
    "cancel_nurion_job",
    "job_dead",
    "query_nurion_jobs",
    "submit_nurion_job",
    "write_controller_pbs_script",
    "write_worker_pbs_script",
]
