"""누리온 다중 worker가 공유하는 sharded file task queue."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml


_STATE_NAMES = ("pending", "claimed", "done", "failed")


@dataclass(frozen=True, slots=True)
class TowerVaspTaskReference:
    """queue가 보관하는 작은 VASP task 참조.

    원자 좌표는 prepared-frame part에만 두고 queue에는 ID와 정확한 part 경로만 둡니다.
    ``attempt``는 1부터 시작하며 retry 때만 증가합니다.
    """

    task_id: str
    frame_id: str
    vasp_protocol_id: str
    attempt: int
    input_part_reference: str

    def __post_init__(self) -> None:
        """빈 ID와 0-based attempt가 queue 경로까지 전파되지 않게 막는다."""

        values = (
            self.task_id,
            self.frame_id,
            self.vasp_protocol_id,
            self.input_part_reference,
        )
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError("Tower VASP task reference text fields cannot be empty")
        if self.attempt < 1:
            raise ValueError("Tower VASP task attempt must be 1-based")


def _append_json_line(path: Path, document: dict[str, Any]) -> None:
    """worker별 audit log에 event 하나를 단일 append로 기록한다."""

    encoded = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        if os.write(descriptor, encoded) != len(encoded):
            raise OSError("short append while writing Tower VASP worker event")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class TowerVaspFileQueue:
    """task별 상태 파일과 atomic directory claim으로 동시 실행을 조정한다.

    이전 공용 ``events.jsonl`` replay 방식은 claim마다 전체 campaign history를 읽어
    12,000-task에서 O(N²) I/O가 됐습니다. 이 구현은 상태별 hash shard를 정본으로 사용하고,
    worker log는 감사 기록으로만 남깁니다.
    """

    def __init__(self, campaign_directory: str | Path, *, shard_count: int) -> None:
        """기존 queue root와 YAML shard 수를 검증하되 task 상태는 만들지 않는다."""

        if not isinstance(shard_count, int) or isinstance(shard_count, bool) or shard_count < 1:
            raise ValueError("queue shard_count must be a positive integer")
        self.campaign_directory = Path(campaign_directory).expanduser().resolve()
        self.queue_directory = self.campaign_directory / "queue"
        self.worker_log_directory = self.queue_directory / "worker_logs"
        self.shard_count = shard_count
        self._claim_cursor = 0
        self._roots = {
            name: self.queue_directory / name for name in _STATE_NAMES
        }
        required = (self.queue_directory, self.worker_log_directory, *self._roots.values())
        missing = [str(path) for path in required if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Tower VASP queue directories are missing: {missing}")
        self.registration_path = self.queue_directory / "registration.yaml"
        self._validate_existing_shards()

    def _shard_name(self, task_id: str) -> str:
        """긴 task ID hash를 YAML 개수의 균등한 shard 이름으로 바꾼다."""

        return f"{int(text_sha256(task_id)[:16], 16) % self.shard_count:04d}"

    def _validate_existing_shards(self) -> None:
        """부분 shard layout을 정상 queue로 오인하지 않게 네 상태 root를 함께 검사한다."""

        expected = {f"{index:04d}" for index in range(self.shard_count)}
        observed_by_state = {
            name: {path.name for path in root.iterdir() if path.is_dir()}
            for name, root in self._roots.items()
        }
        if not any(observed_by_state.values()):
            return
        invalid = {
            name: sorted(values.symmetric_difference(expected))
            for name, values in observed_by_state.items()
            if values != expected
        }
        if invalid:
            raise ValueError(f"Tower VASP queue shard layout is incomplete: {invalid}")

    def _ensure_shards(self) -> None:
        """첫 등록 때 모든 상태 shard를 만든 뒤에만 task 파일을 쓴다."""

        for root in self._roots.values():
            for index in range(self.shard_count):
                (root / f"{index:04d}").mkdir(exist_ok=True)

    def _state_file(self, state: str, task_id: str) -> Path:
        """pending/done/failed task의 유일한 상태 파일 경로를 반환한다."""

        return self._roots[state] / self._shard_name(task_id) / f"{text_sha256(task_id)}.yaml"

    def _claim_directory(self, task_id: str) -> Path:
        """atomic mkdir ownership에 사용하는 claimed task directory를 반환한다."""

        return self._roots["claimed"] / self._shard_name(task_id) / text_sha256(task_id)

    @staticmethod
    def _read_document(path: Path) -> dict[str, Any]:
        """불완전하거나 다른 schema의 queue state를 즉시 거부한다."""

        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError(f"invalid Tower VASP queue state: {path}")
        return document

    @staticmethod
    def _reference(document: dict[str, Any]) -> TowerVaspTaskReference:
        """state document의 명시적 reference mapping만 복원한다."""

        value = document.get("reference")
        if not isinstance(value, dict):
            raise ValueError("Tower VASP queue state has no reference mapping")
        return TowerVaspTaskReference(**value)

    def _write_pending(self, reference: TowerVaspTaskReference) -> None:
        """재시작 가능한 pending 정본 한 건을 원자적으로 쓴다."""

        write_atomic_yaml(
            self._state_file("pending", reference.task_id),
            {
                "schema_version": 1,
                "status": "pending",
                "reference": asdict(reference),
            },
            replace_existing=False,
        )

    def _log_event(self, worker_id: str, event: dict[str, Any]) -> None:
        """공용 append 경합 없이 해당 worker의 audit log만 갱신한다."""

        if not worker_id or "/" in worker_id or ".." in worker_id:
            raise ValueError("worker_id contains unsupported path characters")
        _append_json_line(
            self.worker_log_directory / f"{worker_id}.jsonl",
            event,
        )

    def register(self, references: Iterable[TowerVaspTaskReference]) -> None:
        """입력 task를 멱등 등록하고 완료 receipt로 부분 등록을 구분한다."""

        values = tuple(references)
        if not values or any(not isinstance(value, TowerVaspTaskReference) for value in values):
            raise ValueError("register requires non-empty TowerVaspTaskReference values")
        identifiers = [value.task_id for value in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("task registration contains duplicate task_id values")
        digest = text_sha256("\n".join(sorted(identifiers)))
        if self.registration_path.is_file():
            receipt = self._read_document(self.registration_path)
            if (
                receipt.get("task_count") != len(values)
                or receipt.get("task_ids_sha256") != digest
            ):
                raise ValueError("registered Tower VASP tasks differ from bundle task table")
            return
        self._ensure_shards()
        terminal_or_claimed = sum(
            1
            for name in ("claimed", "done", "failed")
            for _path in self._iter_state_entries(name)
        )
        if terminal_or_claimed:
            raise RuntimeError("cannot recover registration after task execution started")
        for reference in values:
            path = self._state_file("pending", reference.task_id)
            if path.is_file():
                existing = self._reference(self._read_document(path))
                if existing != reference:
                    raise ValueError(f"partial registration mismatch: {reference.task_id}")
            else:
                self._write_pending(reference)
        write_atomic_yaml(
            self.registration_path,
            {
                "schema_version": 1,
                "task_count": len(values),
                "task_ids_sha256": digest,
            },
            replace_existing=False,
        )

    def _iter_state_entries(self, state: str):
        """상태 root의 task file 또는 claimed directory를 shard 순서로 순회한다."""

        root = self._roots[state]
        for shard in sorted(path for path in root.iterdir() if path.is_dir()):
            pattern = "*" if state == "claimed" else "*.yaml"
            yield from sorted(shard.glob(pattern))

    def claim(self, worker_id: str) -> TowerVaspTaskReference | None:
        """shard를 순환하며 pending task 하나를 atomic mkdir로 소유한다."""

        if not worker_id:
            raise ValueError("worker_id cannot be empty")
        start = (int(text_sha256(worker_id)[:16], 16) + self._claim_cursor) % self.shard_count
        for offset in range(self.shard_count):
            index = (start + offset) % self.shard_count
            shard = self._roots["pending"] / f"{index:04d}"
            for pending_path in sorted(shard.glob("*.yaml")):
                document = self._read_document(pending_path)
                reference = self._reference(document)
                claim = self._claim_directory(reference.task_id)
                try:
                    claim.mkdir()
                except FileExistsError:
                    continue
                state_path = claim / "state.yaml"
                try:
                    os.replace(pending_path, state_path)
                except FileNotFoundError:
                    claim.rmdir()
                    continue
                epoch = time.time()
                write_atomic_yaml(
                    state_path,
                    {
                        **document,
                        "status": "claimed",
                        "worker_id": worker_id,
                        "claimed_epoch_s": epoch,
                        "heartbeat_epoch_s": epoch,
                    },
                    replace_existing=True,
                )
                self._claim_cursor = (index + 1) % self.shard_count
                self._log_event(
                    worker_id,
                    {
                        "event": "claimed",
                        "epoch_s": epoch,
                        "task_id": reference.task_id,
                        "attempt": reference.attempt,
                    },
                )
                return reference
        return None

    def _owned_claim(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
    ) -> tuple[Path, Path, dict[str, Any]]:
        """claim state의 원문 task/attempt/worker가 호출자와 같은지 검증한다."""

        claim = self._claim_directory(reference.task_id)
        state_path = claim / "state.yaml"
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        document = self._read_document(state_path)
        actual_reference = self._reference(document)
        if actual_reference != reference or document.get("worker_id") != worker_id:
            raise PermissionError("Tower VASP claim ownership mismatch")
        return claim, state_path, document

    def heartbeat(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """소유한 claim의 lease 시각만 원자적으로 갱신한다."""

        _claim, state_path, document = self._owned_claim(reference, worker_id)
        epoch = time.time()
        write_atomic_yaml(
            state_path,
            {**document, "heartbeat_epoch_s": epoch},
            replace_existing=True,
        )
        self._log_event(
            worker_id,
            {"event": "heartbeat", "epoch_s": epoch, "task_id": reference.task_id},
        )

    def _move_claim_state(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
        destination_state: str,
        document: dict[str, Any],
    ) -> None:
        """상태 내용을 먼저 고정한 뒤 claimed file을 목표 상태로 atomic 이동한다."""

        claim, state_path, _existing = self._owned_claim(reference, worker_id)
        write_atomic_yaml(state_path, document, replace_existing=True)
        destination = self._state_file(destination_state, reference.task_id)
        if destination.exists():
            raise FileExistsError(destination)
        os.replace(state_path, destination)
        claim.rmdir()

    def mark_done(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """성공 result commit 뒤 task를 terminal done으로 atomic 이동한다."""

        epoch = time.time()
        self._move_claim_state(
            reference,
            worker_id,
            "done",
            {
                "schema_version": 1,
                "status": "done",
                "reference": asdict(reference),
                "worker_id": worker_id,
                "finished_epoch_s": epoch,
            },
        )
        self._log_event(
            worker_id,
            {"event": "done", "epoch_s": epoch, "task_id": reference.task_id},
        )

    def mark_failed(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
        *,
        retryable: bool,
        maximum_attempts: int,
        reason: str,
    ) -> None:
        """실패 attempt를 audit하고 retry 또는 terminal failed 상태로 이동한다."""

        if maximum_attempts < 1 or not reason:
            raise ValueError("failure policy and reason must be valid")
        epoch = time.time()
        can_retry = retryable and reference.attempt < maximum_attempts
        if can_retry:
            next_reference = TowerVaspTaskReference(
                task_id=reference.task_id,
                frame_id=reference.frame_id,
                vasp_protocol_id=reference.vasp_protocol_id,
                attempt=reference.attempt + 1,
                input_part_reference=reference.input_part_reference,
            )
            destination_state = "pending"
            status = "pending"
        else:
            next_reference = reference
            destination_state = "failed"
            status = "failed"
        self._move_claim_state(
            reference,
            worker_id,
            destination_state,
            {
                "schema_version": 1,
                "status": status,
                "reference": asdict(next_reference),
                "last_worker_id": worker_id,
                "last_failure_epoch_s": epoch,
                "retryable": bool(can_retry),
                "reason": reason,
            },
        )
        self._log_event(
            worker_id,
            {
                "event": "retry" if can_retry else "terminal_failed",
                "epoch_s": epoch,
                "task_id": reference.task_id,
                "attempt": reference.attempt,
                "reason": reason,
            },
        )

    def recover_expired(
        self,
        *,
        lease_s: int,
        maximum_attempts: int,
        now_epoch_s: float | None = None,
    ) -> int:
        """만료된 claimed shard만 보며 orphan/retry/terminal 상태를 회수한다."""

        if lease_s < 1 or maximum_attempts < 1:
            raise ValueError("lease_s and maximum_attempts must be positive")
        now = time.time() if now_epoch_s is None else float(now_epoch_s)
        recovered = 0
        for claim in self._iter_state_entries("claimed"):
            if not claim.is_dir():
                raise ValueError(f"unexpected file in claimed queue: {claim}")
            state_path = claim / "state.yaml"
            if not state_path.is_file():
                if now - claim.stat().st_mtime > lease_s:
                    claim.rmdir()
                    recovered += 1
                continue
            document = self._read_document(state_path)
            heartbeat = float(document.get("heartbeat_epoch_s", state_path.stat().st_mtime))
            if now - heartbeat <= lease_s:
                continue
            reference = self._reference(document)
            worker_id = str(document.get("worker_id", "unknown"))
            status = str(document.get("status", "claimed"))
            if status in {"done", "failed"}:
                destination_state = status
                next_reference = reference
            elif reference.attempt < maximum_attempts:
                destination_state = "pending"
                next_reference = TowerVaspTaskReference(
                    task_id=reference.task_id,
                    frame_id=reference.frame_id,
                    vasp_protocol_id=reference.vasp_protocol_id,
                    attempt=reference.attempt + 1,
                    input_part_reference=reference.input_part_reference,
                )
            else:
                destination_state = "failed"
                next_reference = reference
            recovered_document = {
                "schema_version": 1,
                "status": destination_state,
                "reference": asdict(next_reference),
                "last_worker_id": worker_id,
                "last_failure_epoch_s": now,
                "retryable": destination_state == "pending",
                "reason": "expired_worker_lease",
            }
            write_atomic_yaml(state_path, recovered_document, replace_existing=True)
            destination = self._state_file(destination_state, reference.task_id)
            if destination.exists():
                raise FileExistsError(destination)
            os.replace(state_path, destination)
            claim.rmdir()
            if worker_id != "unknown":
                self._log_event(
                    worker_id,
                    {
                        "event": "recovered",
                        "epoch_s": now,
                        "task_id": reference.task_id,
                        "attempt": reference.attempt,
                        "next_status": destination_state,
                    },
                )
            recovered += 1
        return recovered

    def counts(self) -> dict[str, int]:
        """네 상태 directory의 file 수만 세어 campaign 진행 상태를 반환한다."""

        state_ids: dict[str, set[str]] = {}
        for name in ("pending", "done", "failed"):
            state_ids[name] = {path.stem for path in self._iter_state_entries(name)}
        state_ids["claimed"] = {
            path.name
            for path in self._iter_state_entries("claimed")
            if path.is_dir() and (path / "state.yaml").is_file()
        }
        all_ids: set[str] = set()
        for name, identifiers in state_ids.items():
            overlap = all_ids.intersection(identifiers)
            if overlap:
                raise ValueError(f"queue task exists in multiple states: {sorted(overlap)[:3]}")
            all_ids.update(identifiers)
        return {
            "pending": len(state_ids["pending"]),
            "claimed": len(state_ids["claimed"]),
            "done": len(state_ids["done"]),
            "failed": len(state_ids["failed"]),
            "total": len(all_ids),
        }


__all__ = ["TowerVaspFileQueue", "TowerVaspTaskReference"]
