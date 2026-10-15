from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.for_nurion.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


_TEST_SHARD_COUNT = 4


def _queue(campaign) -> TowerVaspFileQueue:
    """단위시험에서는 작은 shard 수를 명시해 production YAML 의존을 피한다."""

    return TowerVaspFileQueue(campaign, shard_count=_TEST_SHARD_COUNT)


def _task(name: str, attempt: int = 1) -> TowerVaspTaskReference:
    return TowerVaspTaskReference(
        task_id=f"task-{name}",
        frame_id=f"frame-{name}",
        vasp_protocol_id="protocol-v1",
        attempt=attempt,
        input_part_reference=f"inputs/prepared_frames/part.parquet#{name}",
    )


def test_queue_claim_retry_and_done_state_are_replayable(tmp_path) -> None:
    """claim은 한 worker만 얻고 retry attempt와 terminal success가 보존된다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("b"), _task("a")])

    first = queue.claim(
        "worker-1",
        execution_provenance={
            "pbs_job_id": "1.server",
            "pbs_queue": "flat",
        },
    )
    assert first in {_task("a"), _task("b")}
    claimed_state = yaml.safe_load(
        (queue._claim_directory(first.task_id) / "state.yaml").read_text()
    )
    assert claimed_state["heartbeat_epoch_s"] == claimed_state["claimed_epoch_s"]
    assert claimed_state["execution_provenance"]["pbs_job_id"] == "1.server"
    assert queue.counts() == {
        "pending": 1,
        "claimed": 1,
        "done": 0,
        "failed": 0,
        "total": 2,
    }
    queue.heartbeat(first, "worker-1")
    queue.mark_failed(
        first,
        "worker-1",
        retryable=True,
        failure_category="calculation",
        maximum_calculation_attempts=3,
        maximum_infrastructure_retries=5,
        reason="fake failure",
    )
    retried = queue.claim("worker-2")
    if retried is not None and retried.task_id != first.task_id:
        queue.mark_done(retried, "worker-2")
        retried = queue.claim("worker-2")
    assert retried is not None and retried.task_id == first.task_id
    assert retried.attempt == 2
    assert retried.calculation_failure_count == 1
    assert retried.infrastructure_retry_count == 0
    queue.mark_done(retried, "worker-2")

    remaining = queue.claim("worker-3")
    if remaining is not None:
        assert remaining.task_id != first.task_id
        queue.mark_done(remaining, "worker-3")
    assert _queue(campaign).counts()["done"] == 2


def test_expired_claim_increments_only_infrastructure_retry_count(tmp_path) -> None:
    """lease 만료는 실행 번호를 올리되 계산 실패 예산을 소비하지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("one")])
    claimed = queue.claim("worker-old")
    assert claimed is not None
    claim_path = queue._claim_directory(claimed.task_id)
    document = yaml.safe_load((claim_path / "state.yaml").read_text())
    heartbeat = float(document["heartbeat_epoch_s"])

    assert queue.recover_expired(
        lease_s=100,
        maximum_infrastructure_retries=5,
        now_epoch_s=heartbeat + 50,
    ) == ()
    recovered_records = queue.recover_expired(
        lease_s=100,
        maximum_infrastructure_retries=5,
        now_epoch_s=heartbeat + 101,
    )
    assert len(recovered_records) == 1
    assert recovered_records[0]["failure_category"] == "infrastructure"
    recovered = queue.claim("worker-new")
    assert recovered is not None and recovered.attempt == 2
    assert recovered.calculation_failure_count == 0
    assert recovered.infrastructure_retry_count == 1


def test_expired_claim_stays_claimed_when_audit_callback_fails(tmp_path) -> None:
    """audit 저장 실패 시 claim을 먼저 옮겨 복구 기록을 잃어버리지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("audit-first")])
    claimed = queue.claim("worker-old")
    assert claimed is not None
    claim_path = queue._claim_directory(claimed.task_id)
    state = yaml.safe_load((claim_path / "state.yaml").read_text())

    def fail_audit(_record) -> None:
        raise RuntimeError("simulated audit storage failure")

    with pytest.raises(RuntimeError, match="audit storage failure"):
        queue.recover_expired(
            lease_s=10,
            maximum_infrastructure_retries=5,
            now_epoch_s=float(state["heartbeat_epoch_s"]) + 11,
            recovery_callback=fail_audit,
        )

    assert claim_path.is_dir()
    assert queue.counts()["claimed"] == 1
    records = queue.recover_expired(
        lease_s=10,
        maximum_infrastructure_retries=5,
        now_epoch_s=float(state["heartbeat_epoch_s"]) + 11,
        recovery_callback=lambda _record: None,
    )
    assert len(records) == 1
    assert queue.counts()["pending"] == 1


def test_orphan_claim_directory_is_identified_by_stable_hash(tmp_path) -> None:
    """mkdir 직후 죽어 metadata가 없는 orphan도 task hash로 회수한다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    task = _task("orphan")
    queue.register([task])
    claim_path = queue._claim_directory(task.task_id)
    claim_path.mkdir()
    os.utime(claim_path, (10.0, 10.0))

    assert queue.recover_expired(
        lease_s=5,
        maximum_infrastructure_retries=5,
        now_epoch_s=20.0,
    ) == ()
    assert queue.claim("worker") is not None


def test_two_workers_cannot_claim_the_same_task(tmp_path) -> None:
    """동시에 읽은 두 queue instance에서도 atomic mkdir 승자는 정확히 하나다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    _queue(campaign).register([_task("race")])

    def claim(worker_id: str):
        return _queue(campaign).claim(worker_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        claimed = list(executor.map(claim, ("worker-a", "worker-b")))
    assert sum(value is not None for value in claimed) == 1


def test_claim_skips_pending_file_taken_after_directory_scan(
    tmp_path,
    monkeypatch,
) -> None:
    """glob 뒤 사라진 pending file은 정상 경쟁으로 보고 다음 task를 찾는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("lost-race"), _task("available")])
    original = queue._read_document
    vanished_once = False

    def lose_first_read(path):
        nonlocal vanished_once
        if not vanished_once and path.parent.parent.name == "pending":
            vanished_once = True
            path.unlink()
            raise FileNotFoundError(path)
        return original(path)

    monkeypatch.setattr(queue, "_read_document", lose_first_read)
    claimed = queue.claim("worker")
    assert vanished_once is True
    assert claimed is not None


def test_live_counts_normalize_forward_transition_overlap(tmp_path, monkeypatch) -> None:
    """순차 scan 중 pending과 claimed에 보인 task를 손상으로 오인하지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("moving")])
    task_hash = queue._state_file("pending", "task-moving").stem

    def observed(state):
        if state == "pending":
            return iter([queue._state_file("pending", "task-moving")])
        if state == "claimed":
            return iter([queue._claim_directory("task-moving")])
        return iter(())

    claim = queue._claim_directory("task-moving")
    claim.mkdir()
    write_atomic_yaml(
        claim / "state.yaml",
        {
            "schema_version": 1,
            "status": "claimed",
            "reference": _task("moving").__dict__
            if hasattr(_task("moving"), "__dict__")
            else {
                "task_id": "task-moving",
                "frame_id": "frame-moving",
                "vasp_protocol_id": "protocol-v1",
                "attempt": 1,
                "input_part_reference": "inputs/prepared_frames/part.parquet#moving",
                "calculation_failure_count": 0,
                "infrastructure_retry_count": 0,
            },
        },
        replace_existing=False,
    )
    monkeypatch.setattr(queue, "_iter_state_entries", observed)
    assert queue.counts() == {
        "pending": 0,
        "claimed": 1,
        "done": 0,
        "failed": 0,
        "total": 1,
    }
    assert task_hash == claim.name


def test_validate_terminal_checks_registration_receipt(tmp_path) -> None:
    """finalize용 검증은 정확한 terminal task 집합만 허용한다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("terminal")])
    claimed = queue.claim("worker")
    assert claimed is not None
    queue.mark_done(claimed, "worker")
    assert queue.validate_terminal_task_ids() == {
        "done": frozenset({"task-terminal"}),
        "failed": frozenset(),
    }
    assert queue.validate_terminal()["done"] == 1


def test_expired_claim_can_be_abandoned_as_terminal_infrastructure_failure(
    tmp_path,
) -> None:
    """사용자가 포기한 고아 claim은 계산 실패 예산 없이 terminal failed가 된다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("abandon")])
    claimed = queue.claim("worker-old")
    assert claimed is not None
    state = yaml.safe_load(
        (queue._claim_directory(claimed.task_id) / "state.yaml").read_text()
    )
    records = queue.recover_expired(
        lease_s=10,
        maximum_infrastructure_retries=5,
        now_epoch_s=float(state["heartbeat_epoch_s"]) + 11,
        expired_claim_action="fail",
    )
    assert records[0]["reason"] == "expired_claim_abandoned_by_user"
    terminal = queue.validate_terminal()
    assert terminal["failed"] == 1
    failed = yaml.safe_load(queue._state_file("failed", claimed.task_id).read_text())
    assert failed["reference"]["calculation_failure_count"] == 0
    assert failed["reference"]["infrastructure_retry_count"] == 1


def test_calculation_failures_use_their_own_terminal_budget(tmp_path) -> None:
    """인프라 count와 무관하게 세 번째 실제 계산 실패에서만 terminal 처리한다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("calculation-budget")])

    for expected_attempt in (1, 2, 3):
        reference = queue.claim(f"worker-{expected_attempt}")
        assert reference is not None
        assert reference.attempt == expected_attempt
        queue.mark_failed(
            reference,
            f"worker-{expected_attempt}",
            retryable=True,
            failure_category="calculation",
            maximum_calculation_attempts=3,
            maximum_infrastructure_retries=5,
            reason="SCF did not converge",
        )
    assert queue.counts()["failed"] == 1
    failed_path = queue._state_file("failed", reference.task_id)
    failed = yaml.safe_load(failed_path.read_text())
    assert failed["reference"]["calculation_failure_count"] == 3
    assert failed["reference"]["infrastructure_retry_count"] == 0


def test_result_done_state_crash_window_does_not_requeue_task(tmp_path) -> None:
    """done commit 뒤 claim 제거 실패 시 lease recovery가 VASP를 재실행하지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("done-crash")])
    reference = queue.claim("worker")
    assert reference is not None

    claim = queue._claim_directory(reference.task_id)
    state_path = claim / "state.yaml"
    document = yaml.safe_load(state_path.read_text())
    write_atomic_yaml(
        state_path,
        {**document, "status": "done", "heartbeat_epoch_s": 1.0},
        replace_existing=True,
    )
    assert queue.recover_expired(
        lease_s=1,
        maximum_infrastructure_retries=5,
        now_epoch_s=10**12,
    ) == ()
    assert queue.counts()["done"] == 1
    assert queue.claim("another-worker") is None


def test_recover_expired_skips_claim_finished_after_directory_scan(
    tmp_path,
    monkeypatch,
) -> None:
    """scan 뒤 worker가 mark_done으로 치운 claim은 정상 전이로 보고 건너뛴다.

    v3 SCALAR campaign에서 controller가 이 창에서 FileNotFoundError로 두 번 중단됐다.
    """

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("finished-during-scan")])
    reference = queue.claim("worker")
    assert reference is not None
    original = queue._iter_state_entries

    def finish_before_yield(state: str):
        # 목록에 올라간 뒤, controller가 그 항목을 만지기 직전에 worker가 완료한다.
        for path in list(original(state)):
            if state == "claimed":
                queue.mark_done(reference, "worker")
            yield path

    monkeypatch.setattr(queue, "_iter_state_entries", finish_before_yield)
    assert queue.recover_expired(lease_s=10, maximum_infrastructure_retries=5) == ()
    counts = queue.counts()
    assert counts["done"] == 1 and counts["claimed"] == 0 and counts["pending"] == 0


def test_recover_expired_tolerates_state_file_moved_before_directory_removed(
    tmp_path,
) -> None:
    """state.yaml만 먼저 옮겨진 claim은 lease 안이면 두고, lease 밖이면 디렉터리만 정리한다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("half-moved")])
    reference = queue.claim("worker")
    assert reference is not None
    claim = queue._claim_directory(reference.task_id)
    # worker의 _move_claim_state 두 단계 사이: state.yaml은 done으로 갔고 디렉터리는 남았다.
    os.replace(claim / "state.yaml", queue._state_file("done", reference.task_id))
    directory_mtime = claim.stat().st_mtime

    assert queue.recover_expired(
        lease_s=10,
        maximum_infrastructure_retries=5,
        now_epoch_s=directory_mtime + 1,
    ) == ()
    assert claim.is_dir()
    assert queue.recover_expired(
        lease_s=10,
        maximum_infrastructure_retries=5,
        now_epoch_s=directory_mtime + 11,
    ) == ()
    assert not claim.exists()
    counts = queue.counts()
    assert counts["done"] == 1 and counts["claimed"] == 0 and counts["pending"] == 0


def test_recover_expired_uses_claim_directory_mtime_when_heartbeat_missing(
    tmp_path,
) -> None:
    """heartbeat가 아직 없는 claim은 state 파일 mtime(등록 시각)으로 만료를 판정하지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    queue.register([_task("fresh-no-heartbeat")])
    reference = queue.claim("worker")
    assert reference is not None
    claim = queue._claim_directory(reference.task_id)
    state_path = claim / "state.yaml"
    document = yaml.safe_load(state_path.read_text())
    document.pop("heartbeat_epoch_s")
    document.pop("claimed_epoch_s")
    write_atomic_yaml(state_path, document, replace_existing=True)
    now = claim.stat().st_mtime
    # claim()의 os.replace 직후처럼 state 파일 mtime만 pending 등록 시각(아주 옛날)이다.
    os.utime(state_path, (now - 10_000.0, now - 10_000.0))

    assert queue.recover_expired(
        lease_s=100,
        maximum_infrastructure_retries=5,
        now_epoch_s=now + 1,
    ) == ()
    assert state_path.is_file()
    assert queue.counts()["claimed"] == 1
