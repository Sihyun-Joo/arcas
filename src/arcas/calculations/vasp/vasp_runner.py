"""VASP subprocess 한 건을 shell 없이 실행한다."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from arcas.calculations.vasp.vasp_results import VaspProcessResult


def _utc_now_text() -> str:
    """timezone이 명시된 ISO-8601 UTC 시각을 반환한다."""

    return datetime.now(timezone.utc).isoformat()


def _terminate_process_group(
    process: subprocess.Popen,
    *,
    termination_grace_s: float,
) -> None:
    """MPI launcher와 그 자식 rank를 같은 process group 단위로 종료한다.

    mpirun 부모 process만 terminate하면 계산 rank가 node에 남을 수 있습니다. VASP를 독립
    session으로 시작한 뒤 SIGTERM과 YAML grace를 적용하고, 끝나지 않을 때만 SIGKILL을
    보내 timeout·PBS deadline 뒤 orphan MPI process가 다음 task를 방해하지 않게 합니다.
    """

    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=termination_grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_vasp_single_point(
    command_tokens: Sequence[str],
    calculation_directory: str | Path,
    *,
    timeout_s: float,
    poll_interval_s: float,
    termination_grace_s: float,
    progress_callback: Callable[[], None] | None = None,
) -> VaspProcessResult:
    """이미 준비된 directory에서 VASP process 하나를 실행한다.

    입력값
    ------
    command_tokens
        MPI launcher, rank 인자와 VASP binary를 분리한 token sequence.
    calculation_directory
        POSCAR/INCAR/KPOINTS/POTCAR가 있는 task directory.
    timeout_s, poll_interval_s, termination_grace_s
        실행 제한시간, process 확인 간격과 terminate 뒤 kill 전 대기시간. 모두 Nurion
        YAML에서 전달합니다.
    progress_callback
        worker heartbeat가 필요할 때 polling마다 호출할 인자 없는 함수.

    기능
    ----
    ``shell=False``로 VASP를 실행하고 stdout/stderr를 task별 파일에 씁니다. queue나
    PBS 상태는 알지 못합니다.

    반환값
    ------
    종료 코드, UTC 시각, walltime과 출력 파일 위치를 가진 ``VaspProcessResult``.

    오류
    ----
    command가 비었거나 timeout이면 명확한 오류를 내며, timeout process는 terminate 후
    필요하면 kill합니다.
    """

    tokens = tuple(str(value) for value in command_tokens)
    if not tokens or any(not value for value in tokens):
        raise ValueError("command_tokens must contain non-empty strings")
    if timeout_s <= 0 or poll_interval_s <= 0 or termination_grace_s <= 0:
        raise ValueError("VASP timeout, poll interval and termination grace must be positive")
    directory = Path(calculation_directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"VASP calculation directory does not exist: {directory}")

    stdout_path = directory / "vasp.stdout"
    stderr_path = directory / "vasp.stderr"
    started_at = _utc_now_text()
    start = time.monotonic()
    with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
        process = subprocess.Popen(
            tokens,
            cwd=directory,
            stdout=stdout_handle,
            stderr=stderr_handle,
            shell=False,
            # mpirun만 죽고 VASP rank가 남는 일을 막기 위해 task마다 독립 process group을
            # 만듭니다. 누리온은 Linux/PBS 환경이므로 session group 종료를 사용할 수 있습니다.
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= timeout_s:
                    _terminate_process_group(
                        process,
                        termination_grace_s=termination_grace_s,
                    )
                    raise TimeoutError(
                        f"VASP process exceeded timeout_s={timeout_s:g}"
                    )
                if progress_callback is not None:
                    progress_callback()
                time.sleep(min(poll_interval_s, max(timeout_s - elapsed, 0.0)))
        except BaseException:
            if process.poll() is None:
                _terminate_process_group(
                    process,
                    termination_grace_s=termination_grace_s,
                )
            raise

    finished_at = _utc_now_text()
    return VaspProcessResult(
        return_code=int(process.returncode),
        started_at_utc=started_at,
        finished_at_utc=finished_at,
        walltime_s=float(time.monotonic() - start),
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
    )
