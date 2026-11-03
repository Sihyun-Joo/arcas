"""VASP subprocess 한 건을 shell 없이 실행한다."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

from arcas.calculations.vasp.vasp_results import VaspProcessResult

_TRUNCATION_MARKER = b"\n[... VASP stdout middle omitted by ARCAS ...]\n"


class _BoundedStdoutCapture:
    """process pipe를 계속 비우면서 stdout의 앞부분과 끝부분만 디스크에 보존한다.

    큰 stdout 전체를 메모리에 올리지 않습니다. 앞부분은 최종 파일에 순차 기록하고,
    끝부분은 고정 크기 임시 원형 파일에 덮어써서 VASP 출력량과 무관하게 사용량을 제한합니다.
    """

    def __init__(
        self,
        source,
        destination: Path,
        *,
        maximum_bytes: int,
        head_bytes: int,
        tail_bytes: int,
    ) -> None:
        """pipe, 최종 경로와 YAML에서 받은 byte 한도를 저장한다."""

        if min(maximum_bytes, head_bytes, tail_bytes) < 1:
            raise ValueError("stdout byte limits must be positive")
        if head_bytes + len(_TRUNCATION_MARKER) + tail_bytes > maximum_bytes:
            raise ValueError("stdout head, marker and tail exceed maximum bytes")
        self.source = source
        self.destination = destination
        self.tail_path = destination.with_name(f".{destination.name}.tail.tmp")
        self.maximum_bytes = int(maximum_bytes)
        self.head_bytes = int(head_bytes)
        self.tail_bytes = int(tail_bytes)
        self.total_bytes = 0
        self.tail_size = 0
        self.tail_write_position = 0
        self.error: BaseException | None = None
        self.thread = threading.Thread(
            target=self._drain,
            name="arcas-vasp-stdout-drain",
            daemon=False,
        )

    def start(self) -> None:
        """stdout pipe 소비 스레드를 시작한다."""

        self.thread.start()

    def _write_tail(self, handle, data: bytes) -> None:
        """마지막 ``tail_bytes``만 남도록 임시 파일을 원형으로 덮어쓴다."""

        if len(data) >= self.tail_bytes:
            data = data[-self.tail_bytes :]
            handle.seek(0)
            handle.write(data)
            self.tail_size = self.tail_bytes
            self.tail_write_position = 0
            return
        first = min(len(data), self.tail_bytes - self.tail_write_position)
        handle.seek(self.tail_write_position)
        handle.write(data[:first])
        remaining = data[first:]
        if remaining:
            handle.seek(0)
            handle.write(remaining)
        self.tail_write_position = (
            self.tail_write_position + len(data)
        ) % self.tail_bytes
        self.tail_size = min(self.tail_bytes, self.tail_size + len(data))

    def _drain(self) -> None:
        """pipe EOF까지 소비하고, 디스크 오류가 나도 process가 막히지 않게 계속 읽는다."""

        try:
            with (
                self.destination.open("wb") as head_handle,
                self.tail_path.open("w+b") as tail_handle,
            ):
                while True:
                    chunk = (
                        self.source.read1()
                        if hasattr(self.source, "read1")
                        else self.source.read(8192)
                    )
                    if not chunk:
                        break
                    previous_total = self.total_bytes
                    self.total_bytes += len(chunk)
                    head_remaining = max(0, self.head_bytes - previous_total)
                    if head_remaining:
                        head_handle.write(chunk[:head_remaining])
                    after_head = chunk[head_remaining:]
                    if after_head:
                        self._write_tail(tail_handle, after_head)
                head_handle.flush()
                if self.total_bytes > self.head_bytes:
                    if self.total_bytes > self.head_bytes + self.tail_bytes:
                        head_handle.write(_TRUNCATION_MARKER)
                    if self.tail_size < self.tail_bytes:
                        tail_handle.seek(0)
                        head_handle.write(tail_handle.read(self.tail_size))
                    else:
                        tail_handle.seek(self.tail_write_position)
                        head_handle.write(tail_handle.read())
                        tail_handle.seek(0)
                        head_handle.write(tail_handle.read(self.tail_write_position))
                head_handle.flush()
                if head_handle.tell() > self.maximum_bytes:
                    raise RuntimeError(
                        "bounded VASP stdout exceeded configured maximum"
                    )
        except BaseException as exc:
            self.error = exc
            # Writer 오류로 pipe를 방치하면 VASP가 full pipe에서 멈춥니다. 남은 출력은
            # 버리더라도 EOF까지 계속 읽어 계산 process가 종료할 수 있게 합니다.
            try:
                while self.source.read(8192):
                    pass
            except BaseException:
                pass
        finally:
            self.source.close()
            self.tail_path.unlink(missing_ok=True)

    def finish(self) -> None:
        """drain 완료를 기다리고 background 오류를 호출자에게 전달한다."""

        self.thread.join()
        if self.error is not None:
            raise RuntimeError("failed to capture bounded VASP stdout") from self.error


def _utc_now_text() -> str:
    """timezone이 명시된 ISO-8601 UTC 시각을 반환한다."""

    return datetime.now(timezone.utc).isoformat()


def _terminate_process_group(
    process: subprocess.Popen,
    *,
    termination_grace_s: float,
) -> None:
    """local launcher process group을 종료한다. 원격 MPI rank 종료 증거는 아니다.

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


class VaspProgressStalled(TimeoutError):
    """VASP process가 살아 있지만 계산 directory에 정해진 시간 동안 아무 출력도 쓰지 않았다.

    GPU/MPI 교착(rank 일부가 collective에서 영원히 기다리는 경우)처럼 process는 끝나지
    않는데 OUTCAR/OSZICAR/stdout이 멈추는 상황을 뜻합니다. ``TimeoutError``의 하위 형이라
    worker는 이를 infrastructure 실패(재시도 가능)로 분류합니다.
    """


def _newest_mtime_s(directory: Path) -> float:
    """directory 아래(하위 directory 포함) 가장 최근 수정 시각을 돌려준다.

    NEB처럼 image별 하위 directory에 출력을 쓰는 경우도 같은 기준으로 봅니다. 읽는
    도중 지워진 파일은 무시합니다(VASP가 임시 파일을 만들었다 지우는 경우).
    """

    newest = 0.0
    for root, _directories, files in os.walk(directory):
        for name in files:
            try:
                newest = max(newest, os.stat(os.path.join(root, name)).st_mtime)
            except OSError:
                continue
    return newest


def run_vasp(
    command_tokens: Sequence[str],
    calculation_directory: str | Path,
    *,
    timeout_s: float,
    poll_interval_s: float,
    termination_grace_s: float,
    stdout_maximum_bytes: int,
    stdout_head_bytes: int,
    stdout_tail_bytes: int,
    progress_callback: Callable[[], None] | None = None,
    progress_stall_timeout_s: float | None = None,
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
    stdout_maximum_bytes, stdout_head_bytes, stdout_tail_bytes
        VASP stdout 전체를 계속 소비하되 디스크에는 앞부분과 끝부분만 남기는 byte 한도.
    progress_callback
        worker heartbeat가 필요할 때 polling마다 호출할 인자 없는 함수.
    progress_stall_timeout_s
        계산 directory(하위 포함)의 파일 수정 시각이 이 시간(초) 동안 새로워지지 않으면
        process group을 종료하고 ``VaspProgressStalled``를 냅니다. ``None``이면 감지하지
        않습니다. HPC YAML ``worker.progress_stall_timeout_s``에서 전달합니다.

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
    필요하면 kill합니다. 출력이 멈춘 process는 ``VaspProgressStalled``로 구분합니다.
    """

    tokens = tuple(str(value) for value in command_tokens)
    if not tokens or any(not value for value in tokens):
        raise ValueError("command_tokens must contain non-empty strings")
    if timeout_s <= 0 or poll_interval_s <= 0 or termination_grace_s <= 0:
        raise ValueError(
            "VASP timeout, poll interval and termination grace must be positive"
        )
    if min(stdout_maximum_bytes, stdout_head_bytes, stdout_tail_bytes) < 1:
        raise ValueError("stdout byte limits must be positive")
    if progress_stall_timeout_s is not None and progress_stall_timeout_s <= 0:
        raise ValueError("progress stall timeout must be positive when given")
    if (
        stdout_head_bytes + len(_TRUNCATION_MARKER) + stdout_tail_bytes
        > stdout_maximum_bytes
    ):
        raise ValueError("stdout head, marker and tail exceed maximum bytes")
    directory = Path(calculation_directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(
            f"VASP calculation directory does not exist: {directory}"
        )

    stdout_path = directory / "vasp.stdout"
    stderr_path = directory / "vasp.stderr"
    started_at = _utc_now_text()
    start = time.monotonic()
    # 정체 감지 기준: 시작 시점의 가장 최근 mtime보다 새 파일/수정이 있어야 "진행"이다.
    newest_seen = _newest_mtime_s(directory)
    last_progress = start
    with stderr_path.open("wb") as stderr_handle:
        process = subprocess.Popen(
            tokens,
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=stderr_handle,
            shell=False,
            # mpirun만 죽고 VASP rank가 남는 일을 막기 위해 task마다 독립 process group을
            # 만듭니다. 누리온은 Linux/PBS 환경이므로 session group 종료를 사용할 수 있습니다.
            start_new_session=True,
        )
        if process.stdout is None:
            raise RuntimeError("VASP stdout pipe was not created")
        capture = _BoundedStdoutCapture(
            process.stdout,
            stdout_path,
            maximum_bytes=stdout_maximum_bytes,
            head_bytes=stdout_head_bytes,
            tail_bytes=stdout_tail_bytes,
        )
        capture.start()
        try:
            while process.poll() is None:
                if capture.error is not None:
                    raise RuntimeError("VASP stdout capture failed") from capture.error
                elapsed = time.monotonic() - start
                if elapsed >= timeout_s:
                    _terminate_process_group(
                        process,
                        termination_grace_s=termination_grace_s,
                    )
                    raise TimeoutError(f"VASP process exceeded timeout_s={timeout_s:g}")
                if progress_stall_timeout_s is not None:
                    newest = _newest_mtime_s(directory)
                    now = time.monotonic()
                    if newest > newest_seen:
                        newest_seen = newest
                        last_progress = now
                    elif now - last_progress >= progress_stall_timeout_s:
                        _terminate_process_group(
                            process,
                            termination_grace_s=termination_grace_s,
                        )
                        raise VaspProgressStalled(
                            "VASP wrote no output for "
                            f"progress_stall_timeout_s={progress_stall_timeout_s:g}"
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
        finally:
            capture.finish()

    finished_at = _utc_now_text()
    return VaspProcessResult(
        return_code=int(process.returncode),
        started_at_utc=started_at,
        finished_at_utc=finished_at,
        walltime_s=float(time.monotonic() - start),
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
    )


def run_vasp_single_point(
    command_tokens: Sequence[str],
    calculation_directory: str | Path,
    *,
    timeout_s: float,
    poll_interval_s: float,
    termination_grace_s: float,
    stdout_maximum_bytes: int,
    stdout_head_bytes: int,
    stdout_tail_bytes: int,
    progress_callback: Callable[[], None] | None = None,
    progress_stall_timeout_s: float | None = None,
) -> VaspProcessResult:
    """기존 static 호출을 공통 native process 실행에 위임한다.

    입력값/기능/반환값/오류
    -----------------------
    ``run_vasp``와 같으며 기존 keyword·signature 계약도 보존합니다.
    """
    return run_vasp(
        command_tokens,
        calculation_directory,
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        termination_grace_s=termination_grace_s,
        stdout_maximum_bytes=stdout_maximum_bytes,
        stdout_head_bytes=stdout_head_bytes,
        stdout_tail_bytes=stdout_tail_bytes,
        progress_callback=progress_callback,
        progress_stall_timeout_s=progress_stall_timeout_s,
    )


def vasp_command(
    runtime_snapshot, mpi_ranks: int, binary_variant: str
) -> tuple[str, ...]:
    """runtime token template를 공통 방식으로 렌더링한다.

    입력값/기능/반환값/오류
    -----------------------
    native/static이 같은 명령 계약을 사용하며 shell 문자열을 만들지 않습니다.
    """
    from collections.abc import Mapping

    if isinstance(mpi_ranks, bool) or not isinstance(mpi_ranks, int) or mpi_ranks < 1:
        raise ValueError("Tower VASP worker MPI ranks must be positive")
    launcher = str(runtime_snapshot.get("mpi_launcher", ""))
    binaries = runtime_snapshot.get("vasp_binaries")
    if not isinstance(binaries, Mapping) or binary_variant not in binaries:
        raise ValueError(
            f"runtime snapshot lacks VASP binary variant {binary_variant!r}"
        )
    binary = str(binaries[binary_variant].get("path", ""))
    arguments = runtime_snapshot.get("mpi_arguments")
    if not Path(launcher).is_absolute() or not Path(binary).is_absolute():
        raise ValueError("runtime snapshot launcher and VASP binary must be absolute")
    if not isinstance(arguments, list) or not arguments:
        raise ValueError("runtime snapshot requires mpi_arguments token list")
    replacements = {"{mpi_ranks}": str(mpi_ranks), "{vasp_binary}": binary}
    # {cpus_per_rank}는 Slurm `srun -c`용 선택 token이다. 값은 queue runtime(snapshot의
    # queues.<name>.cpus_per_rank)이 주며, token을 썼는데 값이 없으면 추정하지 않고 오류다.
    if "{cpus_per_rank}" in [str(token) for token in arguments]:
        cpus_per_rank = runtime_snapshot.get("cpus_per_rank")
        if isinstance(cpus_per_rank, bool) or not isinstance(cpus_per_rank, int):
            raise ValueError(
                "runtime mpi_arguments use {cpus_per_rank} but the snapshot has no "
                "integer cpus_per_rank"
            )
        replacements["{cpus_per_rank}"] = str(cpus_per_rank)
    tokens = (
        launcher,
        *(replacements.get(str(token), str(token)) for token in arguments),
    )
    if binary not in tokens or str(mpi_ranks) not in tokens:
        raise ValueError(
            "runtime mpi_arguments did not use VASP binary/rank placeholders"
        )
    return tokens
