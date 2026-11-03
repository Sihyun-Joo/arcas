"""다중 worker가 공유하는 sharded file task queue (scheduler 무관)."""

from __future__ import annotations

import json
import os
import stat as stat_module  # Path.stat() 과 이름이 겹치지 않도록 별칭
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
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
    task_kind: str = "static"
    band_id: str | None = None
    stage_id: str | None = None
    parent_task_ids: tuple[str, ...] = ()
    required_parent_commits: tuple[str, ...] = ()
    attempt_id: str | None = None
    generation: int = 0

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

        object.__setattr__(self, "parent_task_ids", tuple(self.parent_task_ids))
        object.__setattr__(
            self, "required_parent_commits", tuple(self.required_parent_commits)
        )
        if not self.task_kind or self.generation < 0:
            raise ValueError("task kind and generation must be valid")
        if self.task_kind != "static" and (not self.band_id or not self.stage_id):
            raise ValueError("native band tasks require band_id and stage_id")
        if (
            len(set(self.parent_task_ids)) != len(self.parent_task_ids)
            or self.task_id in self.parent_task_ids
        ):
            raise ValueError("task parents must be unique and cannot include self")
        if self.required_parent_commits and len(self.required_parent_commits) != len(
            self.parent_task_ids
        ):
            raise ValueError("required parent commits must match parent task order")

    def after_failure(self, failure_category: str) -> "TowerVaspTaskReference":
        """현재 실패 종류에 해당하는 count만 하나 증가시킨 참조를 반환한다."""

        if failure_category not in _FAILURE_CATEGORIES:
            raise ValueError(
                f"unsupported Tower VASP failure category: {failure_category}"
            )
        return replace(
            self,
            calculation_failure_count=self.calculation_failure_count
            + int(failure_category == "calculation"),
            infrastructure_retry_count=self.infrastructure_retry_count
            + int(failure_category == "infrastructure"),
        )

    def next_attempt(self) -> "TowerVaspTaskReference":
        """실패 count와 부모 계보를 보존하고 새 attempt nonce만 다음 claim에 위임한다."""
        return replace(self, attempt=self.attempt + 1, attempt_id=None, generation=0)


def _append_json_line(path: Path, document: dict[str, Any]) -> None:
    """worker별 audit log에 event 하나를 단일 append로 기록한다."""

    encoded = (
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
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

        if (
            not isinstance(shard_count, int)
            or isinstance(shard_count, bool)
            or shard_count < 1
        ):
            raise ValueError("queue shard_count must be a positive integer")
        self.campaign_directory = Path(campaign_directory).expanduser().resolve()
        self.queue_directory = self.campaign_directory / "queue"
        self.worker_log_directory = self.queue_directory / "worker_logs"
        self.shard_count = shard_count
        self._claim_cursor = 0
        self._roots = {name: self.queue_directory / name for name in _STATE_NAMES}
        required = (
            self.queue_directory,
            self.worker_log_directory,
            *self._roots.values(),
        )
        missing = [str(path) for path in required if not path.is_dir()]
        if missing:
            raise FileNotFoundError(
                f"Tower VASP queue directories are missing: {missing}"
            )
        self.registration_path = self.queue_directory / "registration.yaml"
        self._validate_existing_shards()
        # 파일 lock은 프로세스 종료 시 kernel이 회수하므로 stale mkdir lock을 강제로 지울 필요가 없다.
        for name in ("band_locks", "band_owners", "checkpoints"):
            (self.queue_directory / name).mkdir(exist_ok=True)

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

        return (
            self._roots[state]
            / self._shard_name(task_id)
            / f"{text_sha256(task_id)}.yaml"
        )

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
        if not values or any(
            not isinstance(value, TowerVaspTaskReference) for value in values
        ):
            raise ValueError(
                "register requires non-empty TowerVaspTaskReference values"
            )
        identifiers = [value.task_id for value in values]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("task registration contains duplicate task_id values")
        graph = {value.task_id: value.parent_task_ids for value in values}
        for task, parents in graph.items():
            if any(parent not in graph for parent in parents):
                raise ValueError(f"task dependency is not registered: {task}")

        def visit(task, active, done):
            if task in active:
                raise ValueError("task dependency cycle")
            if task in done:
                return
            active.add(task)
            for parent in graph[task]:
                visit(parent, active, done)
            active.remove(task)
            done.add(task)

        checked = set()
        for task in graph:
            visit(task, set(), checked)
        digest = text_sha256("\n".join(sorted(identifiers)))
        references_digest = text_sha256(
            json.dumps(
                [
                    asdict(value)
                    for value in sorted(values, key=lambda value: value.task_id)
                ],
                sort_keys=True,
            )
        )
        if self.registration_path.is_file():
            receipt = self._read_document(self.registration_path)
            if (
                receipt.get("task_count") != len(values)
                or receipt.get("task_ids_sha256") != digest
                or (
                    receipt.get("references_sha256") is not None
                    and receipt["references_sha256"] != references_digest
                )
                or (
                    receipt.get("references_sha256") is None
                    and any(value.band_id for value in values)
                )
            ):
                raise ValueError(
                    "registered Tower VASP tasks differ from bundle task table"
                )
            return
        self._ensure_shards()
        terminal_or_claimed = sum(
            1
            for name in ("claimed", "done", "failed")
            for _path in self._iter_state_entries(name)
        )
        if terminal_or_claimed:
            raise RuntimeError(
                "cannot recover registration after task execution started"
            )
        for reference in values:
            path = self._state_file("pending", reference.task_id)
            if path.is_file():
                existing = self._reference(self._read_document(path))
                if existing != reference:
                    raise ValueError(
                        f"partial registration mismatch: {reference.task_id}"
                    )
            else:
                self._write_pending(reference)
        write_atomic_yaml(
            self.registration_path,
            {
                "schema_version": 1,
                "task_count": len(values),
                "task_ids_sha256": digest,
                "references_sha256": references_digest,
            },
            replace_existing=False,
        )

    def _iter_state_entries(self, state: str):
        """상태 root의 task file 또는 claimed directory를 shard 순서로 순회한다."""

        root = self._roots[state]
        for shard in sorted(path for path in root.iterdir() if path.is_dir()):
            pattern = "*" if state == "claimed" else "*.yaml"
            yield from sorted(shard.glob(pattern))

    @contextmanager
    def _guard(self, reference: TowerVaspTaskReference):
        """같은 band의 claim·heartbeat·소유권 이전·채택을 한 임계 구간으로 묶는다."""
        if reference.band_id is None:
            yield
            return
        import fcntl

        path = (
            self.queue_directory
            / "band_locks"
            / f"{text_sha256(reference.band_id)}.lock"
        )
        with path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _owner_path(self, band_id: str) -> Path:
        return self.queue_directory / "band_owners" / f"{text_sha256(band_id)}.yaml"

    def task_state(self, task_id: str) -> dict[str, Any] | None:
        """상태 파일을 검증해 공개하며 전이 중에는 terminal·claimed 순으로 우선한다.

        claim 직전·직후의 rename은 관찰 사이에 일어날 수 있습니다. 중복 관찰은 더 진행된
        상태를 반환하지만 done/failed 동시 존재나 다른 task의 문서는 손상으로 거부합니다.
        """
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id cannot be empty")
        observed = {}
        paths = {
            "done": self._state_file("done", task_id),
            "failed": self._state_file("failed", task_id),
            "claimed": self._claim_directory(task_id) / "state.yaml",
            "pending": self._state_file("pending", task_id),
        }
        for location, path in paths.items():
            try:
                document = self._read_document(path)
            except FileNotFoundError:
                continue
            if self._reference(document).task_id != task_id:
                raise ValueError("queue state task identity mismatch")
            status = document.get("status")
            allowed = set(_STATE_NAMES) if location == "claimed" else {location}
            if location == "pending":
                allowed.add("failed")  # blocked parent의 atomic rename 직전
            if status not in allowed:
                raise ValueError("queue state status differs from its location")
            # claim intent의 pending 문서는 아직 worker에 반환되지 않았어도 이미 소유 중이다.
            effective = status if status in {"done", "failed"} else location
            observed[location] = {**document, "status": effective}
        if "done" in observed and "failed" in observed:
            raise ValueError("queue task exists in both terminal states")
        for location in ("done", "failed", "claimed", "pending"):
            if location in observed:
                return observed[location]
        return None

    def receipt(self, task_id: str) -> dict[str, Any] | None:
        """done와 별도로 저장된 채택 근거가 있어야 부모로 사용할 수 있다."""
        path = self._state_file("done", task_id)
        if not path.is_file():
            return None
        document = self._read_document(path)
        value = document.get("acceptance")
        return dict(value) if isinstance(value, dict) else None

    def readiness(self, reference: TowerVaspTaskReference) -> str:
        """기존 네 상태는 유지하고 의존성의 ready/waiting/blocked를 파생한다."""
        for index, parent in enumerate(reference.parent_task_ids):
            if self._state_file("failed", parent).is_file():
                return "blocked"
            done = self._state_file("done", parent)
            if not done.is_file():
                return "waiting"
            receipt = self.receipt(parent)
            if receipt is None or not receipt.get("eligible", False):
                return "blocked"
            if (
                reference.required_parent_commits
                and receipt.get("commit_id") != reference.required_parent_commits[index]
            ):
                return "blocked"
        return "ready"

    def ready_count(self) -> int:
        """failed parent를 끝까지 전파한 뒤 실제로 claim할 수 있는 pending 수만 센다.

        같은 band의 다른 task가 아직 활성 owner(``band_owners``)이면 ``claim()``이 그 band의
        ready task를 거부하므로 여기서도 세지 않는다. 세어 버리면 controller가 잡을 수 없는
        task를 위해 매 polling마다 worker를 추가 제출하고 그 worker는 즉시 빈손으로 끝난다
        (한강 pilot v4, 2026-11-03: GPU worker 4개가 그렇게 낭비됐다).

        band는 worker 하나가 lock을 잡고 stage를 차례로 처리하므로, owner가 없는 band의 ready
        task가 여럿(endpoint_initial·endpoint_final)이어도 worker는 하나만 필요하다. 반환값은
        "worker가 필요한 band 수 + band 없는 ready task 수"다(한강 운영 v3b, 2026-11-03: band 2개에
        worker 4개가 제출돼 GPU 사용자 한도를 낭비했다).
        """
        changed = True
        while changed:
            changed = False
            for path in tuple(self._iter_state_entries("pending")):
                try:
                    reference = self._reference(self._read_document(path))
                except FileNotFoundError:
                    continue
                if self.readiness(reference) != "blocked":
                    continue
                with self._guard(reference):
                    if path.is_file() and self.readiness(reference) == "blocked":
                        document = self._read_document(path)
                        write_atomic_yaml(
                            path,
                            {
                                **document,
                                "status": "failed",
                                "reason": "blocked_parent",
                                "retryable": False,
                            },
                            replace_existing=True,
                        )
                        os.replace(path, self._state_file("failed", reference.task_id))
                        changed = True
        count = 0
        bands: set[str] = set()
        for path in self._iter_state_entries("pending"):
            try:
                reference = self._reference(self._read_document(path))
            except FileNotFoundError:
                continue
            if self.readiness(reference) != "ready":
                continue
            if not reference.band_id:
                count += 1
                continue
            if self._band_owner_active(reference.band_id):
                continue
            bands.add(reference.band_id)
        return count + len(bands)

    def _band_owner_active(self, band_id: str) -> bool:
        """band owner가 활성이고 그 task가 아직 terminal이 아니면 True (``claim()``과 같은 규칙)."""

        path = self._owner_path(band_id)
        if not path.exists():
            return False
        owner = self._read_document(path)
        if not owner.get("active", False):
            return False
        previous = str(owner["task_id"])
        return not any(
            self._state_file(name, previous).exists() for name in ("done", "failed")
        )

    def _claim_path(
        self, pending_path: Path, worker_id: str, provenance: dict[str, Any]
    ) -> TowerVaspTaskReference | None:
        """band lock 안에서 부모와 이전 generation을 확인한 뒤 하나의 gang task를 claim한다."""
        try:
            document = self._read_document(pending_path)
        except FileNotFoundError:
            return None
        reference = self._reference(document)
        with self._guard(reference):
            if not pending_path.is_file():
                return None
            document = self._read_document(pending_path)
            reference = self._reference(document)
            ready = self.readiness(reference)
            if ready == "waiting":
                return None
            if ready == "blocked":
                write_atomic_yaml(
                    pending_path,
                    {
                        **document,
                        "status": "failed",
                        "reason": "blocked_parent",
                        "retryable": False,
                    },
                    replace_existing=True,
                )
                os.replace(pending_path, self._state_file("failed", reference.task_id))
                return None
            owner = None
            if reference.band_id:
                if not provenance.get("scheduler_job_id"):
                    raise ValueError("native band claim requires a PBS job identity")
                path = self._owner_path(reference.band_id)
                owner = self._read_document(path) if path.exists() else None
                if owner is not None and owner.get("active", False):
                    previous = str(owner["task_id"])
                    if not any(
                        self._state_file(name, previous).exists()
                        for name in ("done", "failed")
                    ):
                        return None
                reference = replace(
                    reference,
                    generation=(int(owner["generation"]) + 1 if owner else 1),
                    attempt_id=uuid.uuid4().hex,
                )
            claim = self._claim_directory(reference.task_id)
            try:
                claim.mkdir()
            except FileExistsError:
                return None
            state_path = claim / "state.yaml"
            try:
                os.replace(pending_path, state_path)
            except FileNotFoundError:
                claim.rmdir()
                return None
            epoch = time.time()
            owner_record = None
            if reference.band_id:
                # claim()이 반환되기 전에는 MPI를 시작할 수 없다. preparing intent를 먼저
                # 고정해 두면 둘째 파일 쓰기 중 crash한 claim을 실행 중 band와 구분한다.
                owner_record = {
                    "schema_version": 1,
                    "task_id": reference.task_id,
                    "generation": reference.generation,
                    "attempt_id": reference.attempt_id,
                    "scheduler_job_id": provenance["scheduler_job_id"],
                    "active": True,
                    "claim_phase": "preparing",
                }
                write_atomic_yaml(
                    self._owner_path(reference.band_id),
                    owner_record,
                    replace_existing=True,
                )
            write_atomic_yaml(
                state_path,
                {
                    **document,
                    "reference": asdict(reference),
                    "status": "claimed",
                    "worker_id": worker_id,
                    "claimed_epoch_s": epoch,
                    "heartbeat_epoch_s": epoch,
                    "execution_provenance": provenance,
                },
                replace_existing=True,
            )
            if reference.band_id:
                write_atomic_yaml(
                    self._owner_path(reference.band_id),
                    {**owner_record, "claim_phase": "active"},
                    replace_existing=True,
                )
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

    def claim(
        self, worker_id: str, *, execution_provenance: dict[str, Any] | None = None
    ) -> TowerVaspTaskReference | None:
        """실행 가능한 pending task만 claim하며 parent 실패는 terminal blocked로 전파한다."""
        if not worker_id:
            raise ValueError("worker_id cannot be empty")
        start = (
            int(text_sha256(worker_id)[:16], 16) + self._claim_cursor
        ) % self.shard_count
        for offset in range(self.shard_count):
            index = (start + offset) % self.shard_count
            for path in sorted(
                (self._roots["pending"] / f"{index:04d}").glob("*.yaml")
            ):
                reference = self._claim_path(
                    path, worker_id, dict(execution_provenance or {})
                )
                if reference is not None:
                    self._claim_cursor = (index + 1) % self.shard_count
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
        if reference.band_id:
            owner = self._read_document(self._owner_path(reference.band_id))
            if (
                owner.get("task_id"),
                owner.get("generation"),
                owner.get("attempt_id"),
            ) != (reference.task_id, reference.generation, reference.attempt_id):
                raise PermissionError("stale band generation cannot publish")
        return claim, state_path, document

    def heartbeat(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """동일 band 소유권 확인과 heartbeat 갱신을 분리하지 않아 recovery 경쟁을 막는다."""
        with self._guard(reference):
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

    def checkpoint(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
        receipt: dict[str, Any],
        *,
        validate: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """좌표 checkpoint receipt를 저장하되 task를 done으로 만들지 않는다."""
        with self._guard(reference):
            self._owned_claim(reference, worker_id)
            self._check_receipt(reference, receipt)
            if validate is not None and validate(receipt) is False:
                raise ValueError("band commit validation rejected the receipt")
            directory = (
                self.queue_directory
                / "checkpoints"
                / text_sha256(reference.task_id)
                / str(reference.attempt_id)
            )
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{receipt['commit_id']}.yaml"
            document = {"schema_version": 1, **receipt, "worker_id": worker_id}
            if path.exists():
                if self._read_document(path) != document:
                    raise ValueError("checkpoint receipt differs")
            else:
                write_atomic_yaml(path, document, replace_existing=False)
        return dict(receipt)

    @staticmethod
    def _check_receipt(
        reference: TowerVaspTaskReference, receipt: dict[str, Any]
    ) -> None:
        """commit 이름만 믿지 않고 band/stage/attempt/generation의 정확한 대응을 검사한다."""
        expected = {
            "band_id": reference.band_id,
            "stage_id": reference.stage_id,
            "attempt_id": reference.attempt_id,
            "generation": reference.generation,
        }
        commit_id = receipt.get("commit_id")
        if (
            not isinstance(commit_id, str)
            or len(commit_id) != 64
            or any(c not in "0123456789abcdef" for c in commit_id)
            or any(receipt.get(key) != value for key, value in expected.items())
        ):
            raise ValueError("band receipt ownership or stage mismatch")

    def accept(
        self,
        reference: TowerVaspTaskReference,
        worker_id: str,
        receipt: dict[str, Any],
        *,
        eligible: bool = True,
        validate: Callable[[dict[str, Any]], Any] | None = None,
    ) -> dict[str, Any]:
        """검증된 commit의 채택 receipt와 done 상태를 같은 band lock에서 원자적으로 확정한다.

        eligible은 후속 stage의 parent 자격이다. 장벽 채택 여부는 snapshot의 별도 과학 판정이며,
        force-validation task가 아직 필요하다는 이유로 그 자식의 실행을 막지 않는다.
        """
        if reference.band_id is None:
            raise ValueError("accept is reserved for native band tasks")
        with self._guard(reference):
            _claim, _path, state = self._owned_claim(reference, worker_id)
            self._check_receipt(reference, receipt)
            if receipt.get("checkpoint", False):
                raise ValueError("checkpoint receipt is not a terminal stage result")
            if validate is not None and validate(receipt) is False:
                raise ValueError("band commit validation rejected the receipt")
            acceptance = {
                **receipt,
                "eligible": bool(eligible),
                "task_id": reference.task_id,
                "scheduler_job_id": state["execution_provenance"]["scheduler_job_id"],
            }
            self._move_claim_state(
                reference,
                worker_id,
                "done",
                {
                    "schema_version": 1,
                    "status": "done",
                    "reference": asdict(reference),
                    "worker_id": worker_id,
                    "finished_epoch_s": time.time(),
                    "acceptance": acceptance,
                },
            )
            return acceptance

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
        if reference.band_id:
            owner = self._read_document(self._owner_path(reference.band_id))
            write_atomic_yaml(
                self._owner_path(reference.band_id),
                {**owner, "active": False},
                replace_existing=True,
            )

    def mark_done(self, reference: TowerVaspTaskReference, worker_id: str) -> None:
        """성공 result commit 뒤 task를 terminal done으로 atomic 이동한다."""

        if reference.band_id:
            raise ValueError("native band tasks require an accepted commit receipt")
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
        with self._guard(reference):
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
        job_dead: Callable[[dict[str, Any]], bool | dict[str, Any]] | None = None,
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
            with self._guard(reference):
                try:
                    current = self._read_document(state_path)
                except FileNotFoundError:
                    continue
                if self._reference(current) != reference:
                    continue
                if (
                    now - float(current.get("heartbeat_epoch_s", claim_stat.st_mtime))
                    <= lease_s
                ):
                    continue
                document = current
                if reference.band_id:
                    owner_path = self._owner_path(reference.band_id)
                    owner = (
                        self._read_document(owner_path) if owner_path.exists() else None
                    )
                    never_launched = document.get("status") == "pending" or (
                        owner is not None
                        and owner.get("task_id") == reference.task_id
                        and owner.get("claim_phase") == "preparing"
                    )
                    if never_launched:
                        restored = replace(reference, attempt_id=None, generation=0)
                        write_atomic_yaml(
                            state_path,
                            {
                                "schema_version": 1,
                                "status": "pending",
                                "reference": asdict(restored),
                                "reason": "interrupted_claim_before_launch",
                            },
                            replace_existing=True,
                        )
                        os.replace(
                            state_path, self._state_file("pending", reference.task_id)
                        )
                        claim.rmdir()
                        if (
                            owner is not None
                            and owner.get("task_id") == reference.task_id
                        ):
                            write_atomic_yaml(
                                owner_path,
                                {**owner, "active": False, "claim_phase": "abandoned"},
                                replace_existing=True,
                            )
                        continue
                if reference.band_id and str(document.get("status")) not in {
                    "done",
                    "failed",
                }:
                    owner = self._read_document(self._owner_path(reference.band_id))
                    if (
                        owner.get("task_id"),
                        owner.get("generation"),
                        owner.get("attempt_id"),
                    ) != (
                        reference.task_id,
                        reference.generation,
                        reference.attempt_id,
                    ):
                        raise PermissionError(
                            "claim and band owner generation differ during recovery"
                        )
                    evidence = job_dead(document) if job_dead is not None else None
                    verified = evidence is True or (
                        isinstance(evidence, dict)
                        and evidence.get("verified_dead") is True
                        and evidence.get("scheduler_job_id")
                        == document.get("execution_provenance", {}).get(
                            "scheduler_job_id"
                        )
                    )
                    if not verified:
                        continue
                    document = {**document, "job_death_evidence": evidence}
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
                    **document,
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
                        "job_death_evidence": document.get("job_death_evidence"),
                        "recovered_epoch_s": now,
                        "retryable": destination_state == "pending",
                        "next_status": destination_state,
                        "failure_category": "infrastructure",
                        "reason": reason,
                    }
                    if recovery_callback is not None:
                        recovery_callback(recovery_record)
                try:
                    write_atomic_yaml(
                        state_path, recovered_document, replace_existing=True
                    )
                    destination = self._state_file(destination_state, reference.task_id)
                    if destination.exists():
                        raise FileExistsError(destination)
                    os.replace(state_path, destination)
                    claim.rmdir()
                    if reference.band_id:
                        owner = self._read_document(self._owner_path(reference.band_id))
                        write_atomic_yaml(
                            self._owner_path(reference.band_id),
                            {**owner, "active": False},
                            replace_existing=True,
                        )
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
            raise ValueError(
                "terminal queue task set differs from registration receipt"
            )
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
