"""Runs a single VASP subprocess without using a shell."""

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
    """A streaming pipe processor that retains only the beginning and end portions of stdout on disk.

    Does not load the entire stdout into memory. It appends the beginning sequentially to the
    final file and overwrites the end with a fixed-size temporary circular file, limiting usage
    independently of VASP output volume.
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
        """Store the final path and the byte limit received from YAML."""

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
        """Start the stdout pipe consumption thread."""

        self.thread.start()

    def _write_tail(self, handle, data: bytes) -> None:
        """Overwrite the temporary file in a circular manner to retain only the last `tail_bytes`."""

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
        """Read until EOF is reached, and continue reading without blocking the process even if a disk
        error occurs.
        """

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
            # If a pipe error occurs during writing, VASP will stall in full pipe mode; even if
            # leftover output is discarded, reading until EOF ensures the calculation process
            # can terminate.
            try:
                while self.source.read(8192):
                    pass
            except BaseException:
                pass
        finally:
            self.source.close()
            self.tail_path.unlink(missing_ok=True)

    def finish(self) -> None:
        """Wait for drain completion and pass background errors to the caller."""

        self.thread.join()
        if self.error is not None:
            raise RuntimeError("failed to capture bounded VASP stdout") from self.error


def _utc_now_text() -> str:
    """Return the ISO-8601 UTC time with specified timezone."""

    return datetime.now(timezone.utc).isoformat()


def _terminate_process_group(
    process: subprocess.Popen,
    *,
    termination_grace_s: float,
) -> None:
    """Terminate the local launcher process group. Remote MPI rank termination is not guaranteed.

    Stopping only the MPI launcher can leave worker processes running. Start VASP in a separate
    session, send SIGTERM to the group and wait for the configured grace period. Use SIGKILL
    only if processes remain.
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
    """VASP process is running but has not written any output to the calculation directory for the
    specified time period.

    This refers to a situation where processes do not terminate, such as in GPU/MPI deadlock
    (where some ranks permanently wait in collective operations), while OUTCAR/OSZICAR/stdout
    stop updating, and the worker classifies this as an infrastructure failure (retryable) under
    TimeoutError.
    """


def _newest_mtime_s(directory: Path) -> float:
    """Return the most recent modification timestamp of the directory (including all subdirectories).

    In cases where output is written to separate subdirectories for each image, like in NEB,
    files are ignored if deleted during reading (e.g., when VASP creates and removes temporary
    files).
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
    """Run a VASP process in an already prepared directory.

    Parameters
    ----------
    command_tokens
        MPI launcher with a separated rank argument and VASP binary, represented as a token
        sequence.
    calculation_directory
        Directory containing POSCAR, INCAR, KPOINTS, and POTCAR files.
    timeout_s, poll_interval_s, termination_grace_s
        Time limit, polling interval and grace period between termination and a forced stop.
    stdout_maximum_bytes, stdout_head_bytes, stdout_tail_bytes
        Consume the entire VASP stdout continuously, keeping only the beginning and end portions
        on disk within a byte limit.
    progress_callback
        Function to call each time polling occurs, with no arguments, when a worker heartbeat is
        needed.
    progress_stall_timeout_s
        If no files in the computation directory (including subdirectories) are modified within
        this time (seconds), the process group is terminated and ``VaspProgressStalled`` is
        raised. If ``None``, monitoring is disabled. Provided via HPC YAML
        ``worker.progress_stall_timeout_s``.

    Behavior
    --------
    Run VASP with ``shell=False`` and write stdout and stderr to files specific to this task.

    Returns
    -------
    A ``VaspProcessResult`` containing the exit code, UTC timestamp, walltime, and output file
    path.

    Raises
    ------
    If the command is empty or a timeout occurs, raise a clear error; after terminating the
    timeout process, kill it if necessary. Processes with halted output are flagged as
    ``VaspProgressStalled``.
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
    # Progress detection criterion: "Progress" is indicated only when a new file or modification
    # is detected, i.e., when the file's mtime is greater than the most recent mtime at the
    # start point.
    newest_seen = _newest_mtime_s(directory)
    last_progress = start
    with stderr_path.open("wb") as stderr_handle:
        process = subprocess.Popen(
            tokens,
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=stderr_handle,
            shell=False,
            # Keep each task in a separate process group so that stopping the launcher also
            # stops the VASP ranks.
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
    """Defer existing static calls to the common native process execution.

    Inputs, behavior, results and exceptions
    ----------------------------------------
    Identical to ``run_vasp`` and preserves the existing keyword and signature contract.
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
    """Render the runtime token template using a common method.

    Inputs, behavior, results and exceptions
    ----------------------------------------
    native/static use the same command contract and do not generate shell strings.
    """
    from collections.abc import Mapping

    if isinstance(mpi_ranks, bool) or not isinstance(mpi_ranks, int) or mpi_ranks < 1:
        raise ValueError("The number of MPI ranks must be positive")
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
    # Expand the optional {cpus_per_rank} placeholder only when the caller supplies an explicit
    # value.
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
