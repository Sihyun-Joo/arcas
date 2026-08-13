"""누리온 worker가 공유하는 append-only file queue와 원자적 task claim."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml


@dataclass(frozen=True, slots=True)
class TowerVaspTaskReference:
    """queue가 보관하는 작은 VASP task 참조.

    원자 좌표와 설정 본문은 frame/config 정본에만 두고 queue에는 신원과 위치만 둡니다.
    ``attempt``는 1부터 시작하며 retry마다 증가합니다.
    """

    task_id: str
    frame_id: str
    vasp_protocol_id: str
    attempt: int
    input_part_reference: str

    def __post_init__(self) -> None:
        """task 참조의 필수 문자열과 1-based attempt를 검사한다."""

        text_fields = (
            self.task_id,
            self.frame_id,
            self.vasp_protocol_id,
            self.input_part_reference,
        )
        if any(not isinstance(value, str) or not value for value in text_fields):
            raise ValueError("Tower VASP task reference text fields cannot be empty")
        if self.attempt < 1:
            raise ValueError("Tower VASP task attempt must be 1-based")


def _append_json_line(path: Path, document: dict[str, Any]) -> None:
    """한 JSON event를 O_APPEND 단일 write와 fsync로 추가한다."""

    encoded = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError("short append while writing Tower VASP queue event")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class TowerVaspFileQueue:
    """입력 task와 worker 상태를 append-only event로 관리한다.

    입력값
    ------
    campaign_directory
        검증된 Tower VASP campaign root. repository가 만든 ``queue/`` 하위 directory가
        이미 있어야 하며 이 class는 누락 경로를 조용히 만들지 않습니다.

    동시성
    ------
    task claim의 유일성은 긴 ID의 SHA256 이름을 가진 directory ``mkdir``로 보장합니다.
    event log는 결과의 정본이 아니며 input/result Parquet와 함께 audit할 수 있습니다.
    """

    def __init__(self, campaign_directory: str | Path) -> None:
        """기존 campaign queue 경로를 열되 누락 directory를 만들지 않는다."""

        self.campaign_directory = Path(campaign_directory).expanduser().resolve()
        self.queue_directory = self.campaign_directory / "queue"
        self.claim_directory = self.queue_directory / "task_claims"
        self.worker_log_directory = self.queue_directory / "worker_logs"
        required = (self.queue_directory, self.claim_directory, self.worker_log_directory)
        missing = [str(path) for path in required if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Tower VASP queue directories are missing: {missing}")
        self.event_path = self.queue_directory / "events.jsonl"

    @staticmethod
    def _reference(document: dict[str, Any]) -> TowerVaspTaskReference:
        """event의 reference mapping을 immutable 자료구조로 복원한다."""

        return TowerVaspTaskReference(**document)

    def _events(self) -> tuple[dict[str, Any], ...]:
        """완전히 기록된 queue event를 순서대로 읽고 깨진 JSONL은 거부한다."""

        if not self.event_path.exists():
            return ()
        events = []
        with self.event_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"queue event line {line_number} is incomplete")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid queue JSON at line {line_number}") from exc
                if not isinstance(value, dict) or "event" not in value:
                    raise ValueError(f"invalid queue event at line {line_number}")
                events.append(value)
        return tuple(events)

    def _state(self) -> dict[str, dict[str, Any]]:
        """append log를 task별 현재 상태로 replay한다."""

        states: dict[str, dict[str, Any]] = {}
        for event in self._events():
            name = str(event["event"])
            task_id = str(event.get("task_id", ""))
            if name == "registered":
                reference = self._reference(dict(event["reference"]))
                if reference.task_id in states:
                    raise ValueError(f"duplicate registered task_id: {reference.task_id}")
                states[reference.task_id] = {
                    "status": "pending",
                    "reference": reference,
                    "worker_id": None,
                    "heartbeat_epoch_s": None,
                }
                continue
            if task_id not in states:
                raise ValueError(f"queue event references unknown task_id: {task_id!r}")
            state = states[task_id]
            if name == "claimed":
                state.update(
                    status="claimed",
                    worker_id=str(event["worker_id"]),
                    heartbeat_epoch_s=float(event["epoch_s"]),
                )
            elif name == "heartbeat":
                if state["status"] != "claimed":
                    raise ValueError(f"heartbeat for non-claimed task: {task_id}")
                state["heartbeat_epoch_s"] = float(event["epoch_s"])
            elif name in {"retry", "recovered"}:
                state.update(
                    status="pending",
                    reference=self._reference(dict(event["reference"])),
                    worker_id=None,
                    heartbeat_epoch_s=None,
                )
            elif name == "done":
                state.update(status="done", worker_id=None, heartbeat_epoch_s=None)
            elif name == "terminal_failed":
                state.update(
                    status="failed",
                    worker_id=None,
                    heartbeat_epoch_s=None,
                )
            else:
                raise ValueError(f"unknown Tower VASP queue event: {name!r}")
        return states

    def _log_event(self, event: dict[str, Any], worker_id: str | None = None) -> None:
        """공용 event log와 선택적인 worker별 audit log에 같은 event를 추가한다."""

        if worker_id is not None:
            if not worker_id or "/" in worker_id or ".." in worker_id:
                raise ValueError("worker_id contains unsupported path characters")
        _append_json_line(self.event_path, event)
        if worker_id is not None:
            _append_json_line(self.worker_log_directory / f"{worker_id}.jsonl", event)

    def register(self, references: Iterable[TowerVaspTaskReference]) -> None:
        """새 campaign task를 한 번 등록하며 기존/입력 중복 ID를 거부한다."""

        values = tuple(references)
        if not values:
            raise ValueError("cannot register an empty Tower VASP task list")
        if any(not isinstance(value, TowerVaspTaskReference) for value in values):
            raise TypeError("register requires TowerVaspTaskReference values")
        identifiers = [value.task_id for value in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("task registration contains duplicate task_id values")
        existing = self._state()
        overlap = sorted(set(identifiers).intersection(existing))
        if overlap:
            raise ValueError(f"task IDs are already registered: {overlap}")
        for reference in values:
            self._log_event(
                {
                    "event": "registered",
                    "epoch_s": time.time(),
                    "task_id": reference.task_id,
                    "reference": asdict(reference),
                }
            )

    def _claim_path(self, task_id: str) -> Path:
        """긴 task ID를 filesystem-safe SHA256 claim path로 바꾼다."""

        return self.claim_directory / text_sha256(task_id)

    def claim(self, worker_id: str) -> TowerVaspTaskReference | None:
        """정렬된 pending task 하나를 원자적으로 claim하고 없으면 ``None``을 반환한다."""

        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("worker_id cannot be empty")
        states = self._state()
        pending = sorted(
            (
                state["reference"]
                for state in states.values()
                if state["status"] == "pending"
            ),
            key=lambda reference: reference.task_id,
        )
        for reference in pending:
            claim_path = self._claim_path(reference.task_id)
            try:
                claim_path.mkdir()
            except FileExistsError:
                continue
            epoch = time.time()
            try:
                write_atomic_yaml(
                    claim_path / "claim.yaml",
                    {
                        "schema_version": 1,
                        "task_id": reference.task_id,
                        "worker_id": worker_id,
                        "attempt": reference.attempt,
                        "claimed_epoch_s": epoch,
                        "heartbeat_epoch_s": epoch,
                    },
                    replace_existing=False,
                )
                self._log_event(
                    {
                        "event": "claimed",
                        "epoch_s": epoch,
                        "task_id": reference.task_id,
                        "attempt": reference.attempt,
                        "worker_id": worker_id,
                    },
                    worker_id,
                )
            except Exception:
                (claim_path / "claim.yaml").unlink(missing_ok=True)
                claim_path.rmdir()
                raise
            return reference
        return None

    def _owned_claim(self, reference: TowerVaspTaskReference, worker_id: str) -> Path:
        """claim metadata의 원문 ID/attempt/worker가 호출자와 같은지 검사한다."""

        import yaml

        path = self._claim_path(reference.task_id)
        metadata_path = path / "claim.yaml"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)
        document = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        expected = (reference.task_id, reference.attempt, worker_id)
        actual = (
            document.get("task_id"),
            int(document.get("attempt", 0)),
            document.get("worker_id"),
        )
        if actual != expected:
            raise PermissionError(f"Tower VASP claim ownership mismatch: {actual!r}")
        return path

    def heartbeat(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """소유한 claim의 lease 시간을 원자적으로 갱신한다."""

        claim_path = self._owned_claim(reference, worker_id)
        epoch = time.time()
        write_atomic_yaml(
            claim_path / "claim.yaml",
            {
                "schema_version": 1,
                "task_id": reference.task_id,
                "worker_id": worker_id,
                "attempt": reference.attempt,
                "heartbeat_epoch_s": epoch,
            },
            replace_existing=True,
        )
        self._log_event(
            {
                "event": "heartbeat",
                "epoch_s": epoch,
                "task_id": reference.task_id,
                "attempt": reference.attempt,
                "worker_id": worker_id,
            },
            worker_id,
        )

    def _release_claim(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """소유권 확인 후 정확한 task claim directory만 제거한다."""

        path = self._owned_claim(reference, worker_id)
        (path / "claim.yaml").unlink()
        path.rmdir()

    def mark_done(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """result part commit 뒤 task를 terminal success로 표시한다."""

        self._owned_claim(reference, worker_id)
        self._log_event(
            {
                "event": "done",
                "epoch_s": time.time(),
                "task_id": reference.task_id,
                "attempt": reference.attempt,
                "worker_id": worker_id,
            },
            worker_id,
        )
        self._release_claim(reference, worker_id)

    def mark_failed(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
        *,
        retryable: bool,
        maximum_attempts: int,
        reason: str,
    ) -> None:
        """실패를 기록하고 허용된 경우 attempt를 올려 pending으로 되돌린다."""

        if maximum_attempts < 1:
            raise ValueError("maximum_attempts must be positive")
        if not isinstance(reason, str) or not reason:
            raise ValueError("failure reason cannot be empty")
        self._owned_claim(reference, worker_id)
        can_retry = retryable and reference.attempt < maximum_attempts
        event_name = "retry" if can_retry else "terminal_failed"
        event: dict[str, Any] = {
            "event": event_name,
            "epoch_s": time.time(),
            "task_id": reference.task_id,
            "attempt": reference.attempt,
            "worker_id": worker_id,
            "retryable": bool(retryable),
            "reason": reason,
        }
        if can_retry:
            event["reference"] = asdict(
                TowerVaspTaskReference(
                    task_id=reference.task_id,
                    frame_id=reference.frame_id,
                    vasp_protocol_id=reference.vasp_protocol_id,
                    attempt=reference.attempt + 1,
                    input_part_reference=reference.input_part_reference,
                )
            )
        self._log_event(event, worker_id)
        self._release_claim(reference, worker_id)

    def recover_expired(
        self,
        *,
        lease_s: int,
        maximum_attempts: int,
        now_epoch_s: float | None = None,
    ) -> int:
        """heartbeat가 만료된 claim을 retry 또는 terminal failure로 회수한다.

        빈 claim directory처럼 worker가 event 기록 전에 죽은 경우에도 directory mtime을 lease
        기준으로 사용해 영구 교착을 피합니다. active lease는 절대 건드리지 않습니다.
        """

        if lease_s < 1 or maximum_attempts < 1:
            raise ValueError("lease_s and maximum_attempts must be positive")
        now = time.time() if now_epoch_s is None else float(now_epoch_s)
        states = self._state()
        recovered = 0
        for claim_path in sorted(self.claim_directory.iterdir()):
            if not claim_path.is_dir():
                raise ValueError(f"unexpected file in task_claims: {claim_path}")
            metadata_path = claim_path / "claim.yaml"
            if metadata_path.is_file():
                import yaml

                document = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
                heartbeat = float(document.get("heartbeat_epoch_s", claim_path.stat().st_mtime))
                task_id = str(document.get("task_id", ""))
                worker_id = str(document.get("worker_id", "unknown"))
            else:
                heartbeat = float(claim_path.stat().st_mtime)
                task_id = ""
                worker_id = "unknown"
            if now - heartbeat <= lease_s:
                continue
            state = states.get(task_id)
            if state is None:
                # mkdir 뒤 metadata/event 전에 죽은 orphan은 등록 state와 hash로 연결합니다.
                matches = [
                    (identifier, value)
                    for identifier, value in states.items()
                    if self._claim_path(identifier).name == claim_path.name
                ]
                if len(matches) != 1:
                    raise ValueError(f"cannot identify expired orphan claim: {claim_path}")
                task_id, state = matches[0]
            if state["status"] in {"done", "failed"}:
                # result/failure event commit 뒤 claim 제거 전에 process가 죽은 crash window입니다.
                # terminal 정본을 되돌리지 않고 남은 lock만 정리합니다.
                metadata_path.unlink(missing_ok=True)
                claim_path.rmdir()
                recovered += 1
                continue
            reference = state["reference"]
            can_retry = reference.attempt < maximum_attempts
            event: dict[str, Any] = {
                "event": "recovered" if can_retry else "terminal_failed",
                "epoch_s": now,
                "task_id": task_id,
                "attempt": reference.attempt,
                "worker_id": worker_id,
                "retryable": can_retry,
                "reason": "expired_worker_lease",
            }
            if can_retry:
                event["reference"] = asdict(
                    TowerVaspTaskReference(
                        task_id=reference.task_id,
                        frame_id=reference.frame_id,
                        vasp_protocol_id=reference.vasp_protocol_id,
                        attempt=reference.attempt + 1,
                        input_part_reference=reference.input_part_reference,
                    )
                )
            self._log_event(event, None if worker_id == "unknown" else worker_id)
            metadata_path.unlink(missing_ok=True)
            claim_path.rmdir()
            recovered += 1
        return recovered

    def counts(self) -> dict[str, int]:
        """pending/claimed/done/failed와 전체 task 수를 반환한다."""

        states = self._state()
        counts = {name: 0 for name in ("pending", "claimed", "done", "failed")}
        for state in states.values():
            counts[state["status"]] += 1
        counts["total"] = len(states)
        return counts


__all__ = ["TowerVaspFileQueue", "TowerVaspTaskReference"]
