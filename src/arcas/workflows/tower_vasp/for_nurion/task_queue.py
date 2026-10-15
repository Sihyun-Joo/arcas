"""누리온 다중 worker가 공유하는 sharded file task queue."""

from __future__ import annotations

import json
import os
import stat as stat_module  # Path.stat() 과 이름이 겹치지 않도록 별칭
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import yaml

from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml


_STATE_NAMES = ("pending", "claimed", "done", "failed")
_FAILURE_CATEGORIES = ("calculation", "infrastructure", "input", "internal")


@dataclass(frozen=True, slots=True)
class TowerVaspTaskReference:
    """queue가 보관하는 작은 VASP task 참조.

    원자 좌표는 prepared-frame part에만 두고 queue에는 ID와 정확한 part 경로만 둡니다.
    ``attempt``는 1부터 시작하는 실제 실행 이력 번호입니다. 계산 실패뿐 아니라 PBS나
    worker 중단 뒤 다시 실행할 때도 work directory와 run ID 충돌을 막기 위해 증가합니다.
    실패 예산은 별도의 두 count가 담당합니다.
    """

    task_id: str
    frame_id: str
    vasp_protocol_id: str
    attempt: int
    input_part_reference: str
    calculation_failure_count: int = 0
    infrastructure_retry_count: int = 0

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
        if min(self.calculation_failure_count, self.infrastructure_retry_count) < 0:
            raise ValueError("Tower VASP failure/retry counts cannot be negative")

    def after_failure(self, failure_category: str) -> "TowerVaspTaskReference":
        """현재 실패 종류에 해당하는 count만 하나 증가시킨 참조를 반환한다."""

        if failure_category not in _FAILURE_CATEGORIES:
            raise ValueError(f"unsupported Tower VASP failure category: {failure_category}")
        return TowerVaspTaskReference(
            task_id=self.task_id,
            frame_id=self.frame_id,
            vasp_protocol_id=self.vasp_protocol_id,
            attempt=self.attempt,
            input_part_reference=self.input_part_reference,
            calculation_failure_count=(
                self.calculation_failure_count
                + int(failure_category == "calculation")
            ),
            infrastructure_retry_count=(
                self.infrastructure_retry_count
                + int(failure_category == "infrastructure")
            ),
        )

    def next_attempt(self) -> "TowerVaspTaskReference":
        """실패 count는 보존하고 실제 재실행 번호만 하나 증가시킨다."""

        return TowerVaspTaskReference(
            task_id=self.task_id,
            frame_id=self.frame_id,
            vasp_protocol_id=self.vasp_protocol_id,
            attempt=self.attempt + 1,
            input_part_reference=self.input_part_reference,
            calculation_failure_count=self.calculation_failure_count,
            infrastructure_retry_count=self.infrastructure_retry_count,
        )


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

    def claim(
        self,
        worker_id: str,
        *,
        execution_provenance: dict[str, Any] | None = None,
    ) -> TowerVaspTaskReference | None:
        """shard를 순환하며 pending task 하나를 atomic mkdir로 즉시 소유·기록한다."""

        if not worker_id:
            raise ValueError("worker_id cannot be empty")
        start = (
            int(text_sha256(worker_id)[:16], 16) + self._claim_cursor
        ) % self.shard_count
        for offset in range(self.shard_count):
            index = (start + offset) % self.shard_count
            shard = self._roots["pending"] / f"{index:04d}"
            for pending_path in sorted(shard.glob("*.yaml")):
                # glob 뒤 다른 worker가 먼저 os.replace하는 것은 정상적인 claim 경쟁입니다.
                # 목록에 보였다는 이유만으로 파일이 아직 있다고 가정하면 대규모 worker에서
                # FileNotFoundError가 worker process 전체를 종료시킵니다.
                try:
                    document = self._read_document(pending_path)
                except FileNotFoundError:
                    continue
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
                        "execution_provenance": dict(execution_provenance or {}),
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
        failure_category: str,
        maximum_calculation_attempts: int,
        maximum_infrastructure_retries: int,
        reason: str,
    ) -> None:
        """실패 종류별 예산으로 retry 또는 terminal failed 상태로 이동한다."""

        if (
            maximum_calculation_attempts < 1
            or maximum_infrastructure_retries < 1
            or failure_category not in _FAILURE_CATEGORIES
            or not reason
        ):
            raise ValueError("failure policy and reason must be valid")
        epoch = time.time()
        failed_reference = reference.after_failure(failure_category)
        if failure_category == "calculation":
            within_budget = (
                failed_reference.calculation_failure_count
                < maximum_calculation_attempts
            )
        elif failure_category == "infrastructure":
            within_budget = (
                failed_reference.infrastructure_retry_count
                <= maximum_infrastructure_retries
            )
        else:
            within_budget = False
        can_retry = retryable and within_budget
        if can_retry:
            next_reference = failed_reference.next_attempt()
            destination_state = "pending"
            status = "pending"
        else:
            next_reference = failed_reference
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
                "failure_category": failure_category,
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
                "failure_category": failure_category,
                "reason": reason,
            },
        )

    def recover_expired(
        self,
        *,
        lease_s: int,
        maximum_infrastructure_retries: int,
        now_epoch_s: float | None = None,
        recovery_callback: Callable[[dict[str, Any]], None] | None = None,
        expired_claim_action: Literal["retry", "fail"] = "retry",
    ) -> tuple[dict[str, Any], ...]:
        """만료된 claim을 인프라 중단으로 회수하고 audit용 record를 반환한다.

        ``recovery_callback``은 queue 상태를 옮기기 전에 호출합니다. 이 순서 덕분에
        controller가 audit 저장 직후 중단되어도 다음 controller가 같은 claim을 다시
        발견하며, audit 저장소의 멱등 쓰기로 누락이나 중복 없이 복구할 수 있습니다.

        주의
        ----
        scan 뒤 worker가 ``mark_done``/``mark_failed``로 claim을 옮기는 것은 정상 전이이므로
        사라진 항목은 ``claim()``과 같은 이유로 건너뜁니다. 다만 lease가 지났는데도 살아 있던
        worker와 겹치는 µs 창은 닫지 않습니다(디렉터리 단위 선점이 필요). 그 경우 worker의
        terminal 전이가 정본이며 같은 task가 잠시 pending에도 보일 수 있습니다.
        """

        if (
            lease_s < 1
            or maximum_infrastructure_retries < 1
            or expired_claim_action not in {"retry", "fail"}
        ):
            raise ValueError(
                "lease/retry policy and expired_claim_action must be valid"
            )
        now = time.time() if now_epoch_s is None else float(now_epoch_s)
        recovered: list[dict[str, Any]] = []
        for claim in self._iter_state_entries("claimed"):
            # glob 뒤 worker가 mark_done/mark_failed로 claim을 옮기고 rmdir하는 것은 정상
            # 전이입니다. claim()과 같은 이유로 목록에 보였다고 아직 있다고 가정하지 않습니다
            # (SCALAR v3 campaign에서 controller가 이 자리에서 두 번 중단됨, 2026-10-10).
            try:
                claim_stat = claim.stat()
            except FileNotFoundError:
                continue
            if not stat_module.S_ISDIR(claim_stat.st_mode):
                raise ValueError(f"unexpected file in claimed queue: {claim}")
            state_path = claim / "state.yaml"
            try:
                document = self._read_document(state_path)
            except FileNotFoundError:
                # mkdir 직후 중단된 orphan이거나 방금 완료된 claim입니다. orphan만 lease 뒤
                # 정리하고, rmdir 경쟁(이미 사라짐·worker가 state.yaml을 막 넣음)은 무시합니다.
                if now - claim_stat.st_mtime > lease_s:
                    try:
                        claim.rmdir()
                    except OSError:
                        pass
                continue
            # heartbeat가 없는 문서는 claim()의 os.replace와 heartbeat 기록 사이 순간뿐입니다.
            # state 파일 mtime은 pending 등록 시각일 수 있어 방금 잡은 task를 만료로 오판하므로,
            # 기본값은 claim 디렉터리 mtime(mkdir·마지막 state 쓰기 시각)을 쓰고 미리 평가하지
            # 않습니다.
            heartbeat = float(document.get("heartbeat_epoch_s", claim_stat.st_mtime))
            if now - heartbeat <= lease_s:
                continue
            reference = self._reference(document)
            worker_id = str(document.get("worker_id", "unknown"))
            status = str(document.get("status", "claimed"))
            if status in {"done", "failed"}:
                destination_state = status
                next_reference = reference
            else:
                failed_reference = reference.after_failure("infrastructure")
                if (
                    expired_claim_action == "retry"
                    and failed_reference.infrastructure_retry_count
                    <= maximum_infrastructure_retries
                ):
                    destination_state = "pending"
                    next_reference = failed_reference.next_attempt()
                else:
                    destination_state = "failed"
                    next_reference = failed_reference
            reason = (
                "expired_claim_abandoned_by_user"
                if status not in {"done", "failed"}
                and expired_claim_action == "fail"
                else "expired_worker_lease"
            )
            recovered_document = {
                "schema_version": 1,
                "status": destination_state,
                "reference": asdict(next_reference),
                "last_worker_id": worker_id,
                "last_failure_epoch_s": now,
                "retryable": destination_state == "pending",
                "failure_category": (
                    "infrastructure" if status not in {"done", "failed"} else None
                ),
                "reason": reason,
            }
            recovery_record = None
            if status not in {"done", "failed"}:
                recovery_record = {
                    "reference": asdict(reference),
                    "next_reference": asdict(next_reference),
                    "worker_id": worker_id,
                    "execution_provenance": dict(
                        document.get("execution_provenance") or {}
                    ),
                    "recovered_epoch_s": now,
                    "retryable": destination_state == "pending",
                    "next_status": destination_state,
                    "failure_category": "infrastructure",
                    "reason": reason,
                }
                if recovery_callback is not None:
                    recovery_callback(recovery_record)
            try:
                write_atomic_yaml(state_path, recovered_document, replace_existing=True)
                destination = self._state_file(destination_state, reference.task_id)
                if destination.exists():
                    raise FileExistsError(destination)
                os.replace(state_path, destination)
                claim.rmdir()
            except FileNotFoundError:
                # lease는 지났지만 살아 있던 worker가 그 사이 terminal로 옮긴 경우입니다.
                # worker의 전이가 정본이고, 위 recovery audit은 validate_terminal에서 대조됩니다.
                continue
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
            if recovery_record is not None:
                recovered.append(recovery_record)
        return tuple(recovered)

    def _state_identifiers(self) -> dict[str, set[str]]:
        """각 상태를 순차 관측한 task hash 집합을 반환한다."""

        state_ids: dict[str, set[str]] = {}
        for name in ("pending", "done", "failed"):
            state_ids[name] = {path.stem for path in self._iter_state_entries(name)}
        state_ids["claimed"] = {
            path.name
            for path in self._iter_state_entries("claimed")
            if path.is_dir() and (path / "state.yaml").is_file()
        }
        return state_ids

    def counts(self) -> dict[str, int]:
        """실행 중 상태 이동을 허용하는 controller용 근사 진행 수를 반환한다.

        네 directory는 하나의 filesystem snapshot으로 읽히지 않습니다. Pending을 읽은 뒤
        claimed/done을 읽는 사이 정상 전이가 일어나면 같은 task가 두 집합에 보일 수 있으므로,
        terminal → claimed → pending 순으로 더 진행된 상태를 채택합니다. Done과 failed는 서로
        전이하지 않는 terminal 상태이므로 그 둘의 중복만 실제 손상으로 거부합니다.
        """

        observed = self._state_identifiers()
        terminal_overlap = observed["done"].intersection(observed["failed"])
        if terminal_overlap:
            raise ValueError(
                "queue task exists in both terminal states: "
                f"{sorted(terminal_overlap)[:3]}"
            )
        terminal = observed["done"].union(observed["failed"])
        claimed = observed["claimed"].difference(terminal)
        pending = observed["pending"].difference(terminal, claimed)
        all_ids = terminal.union(claimed, pending)
        return {
            "pending": len(pending),
            "claimed": len(claimed),
            "done": len(observed["done"]),
            "failed": len(observed["failed"]),
            "total": len(all_ids),
        }

    def validate_terminal_task_ids(self) -> dict[str, frozenset[str]]:
        """검증된 terminal task ID를 성공·실패별 immutable 집합으로 반환한다.

        Controller의 실행 중 근사 집계와 달리 finalize 직전에만 호출합니다. Pending/claimed,
        상태 중복, 등록 receipt와 다른 task 집합을 하나라도 발견하면 파생 결과 생성을 막습니다.
        개수뿐 아니라 정확한 ID 집합을 반환하므로 결과가 다른 task에 잘못 연결된 경우도
        finalize 계층에서 대조할 수 있습니다.
        """

        state_ids = self._state_identifiers()
        if state_ids["pending"] or state_ids["claimed"]:
            raise RuntimeError(
                "cannot validate non-terminal Tower VASP queue: "
                f"pending={len(state_ids['pending'])}, "
                f"claimed={len(state_ids['claimed'])}"
            )
        terminal_task_ids: dict[str, set[str]] = {"done": set(), "failed": set()}
        for name in terminal_task_ids:
            for path in self._iter_state_entries(name):
                reference = self._reference(self._read_document(path))
                if path.stem != text_sha256(reference.task_id):
                    raise ValueError(f"terminal queue path hash mismatch: {path}")
                terminal_task_ids[name].add(reference.task_id)
        overlap = terminal_task_ids["done"].intersection(terminal_task_ids["failed"])
        if overlap:
            raise ValueError(
                f"queue task exists in multiple terminal states: {sorted(overlap)[:3]}"
            )
        all_ids = terminal_task_ids["done"].union(terminal_task_ids["failed"])
        receipt = self._read_document(self.registration_path)
        digest = text_sha256("\n".join(sorted(all_ids)))
        if (
            receipt.get("task_count") != len(all_ids)
            or receipt.get("task_ids_sha256") != digest
        ):
            raise ValueError("terminal queue task set differs from registration receipt")
        return {
            "done": frozenset(terminal_task_ids["done"]),
            "failed": frozenset(terminal_task_ids["failed"]),
        }

    def validate_terminal(self) -> dict[str, int]:
        """기존 finalize가 사용하는 terminal 개수 형식을 그대로 반환한다.

        정확한 상태 검증은 :meth:`validate_terminal_task_ids` 한 곳에서만 수행합니다. 이 wrapper는
        기존 energy-force 호출부의 반환 계약을 바꾸지 않으면서 검증된 ID 집합을 개수로 바꿉니다.
        """

        terminal_task_ids = self.validate_terminal_task_ids()
        done = len(terminal_task_ids["done"])
        failed = len(terminal_task_ids["failed"])
        return {
            "pending": 0,
            "claimed": 0,
            "done": done,
            "failed": failed,
            "total": done + failed,
        }


__all__ = ["TowerVaspFileQueue", "TowerVaspTaskReference"]
