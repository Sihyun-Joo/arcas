from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.engine.task_queue import (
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
            "scheduler_job_id": "1.server",
            "queue_name": "flat",
        },
    )
    assert first in {_task("a"), _task("b")}
    claimed_state = yaml.safe_load(
        (queue._claim_directory(first.task_id) / "state.yaml").read_text()
    )
    assert claimed_state["heartbeat_epoch_s"] == claimed_state["claimed_epoch_s"]
    assert claimed_state["execution_provenance"]["scheduler_job_id"] == "1.server"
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

    assert (
        queue.recover_expired(
            lease_s=100,
            maximum_infrastructure_retries=5,
            now_epoch_s=heartbeat + 50,
        )
        == ()
    )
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

    assert (
        queue.recover_expired(
            lease_s=5,
            maximum_infrastructure_retries=5,
            now_epoch_s=20.0,
        )
        == ()
    )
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


def test_live_counts_normalize_forward_transition_overlap(
    tmp_path, monkeypatch
) -> None:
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
    assert (
        queue.recover_expired(
            lease_s=1,
            maximum_infrastructure_retries=5,
            now_epoch_s=10**12,
        )
        == ()
    )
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

    assert (
        queue.recover_expired(
            lease_s=10,
            maximum_infrastructure_retries=5,
            now_epoch_s=directory_mtime + 1,
        )
        == ()
    )
    assert claim.is_dir()
    assert (
        queue.recover_expired(
            lease_s=10,
            maximum_infrastructure_retries=5,
            now_epoch_s=directory_mtime + 11,
        )
        == ()
    )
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

    assert (
        queue.recover_expired(
            lease_s=100,
            maximum_infrastructure_retries=5,
            now_epoch_s=now + 1,
        )
        == ()
    )
    assert state_path.is_file()
    assert queue.counts()["claimed"] == 1


def _band_task(name, *, stage="ordinary", parents=(), required=()):
    from dataclasses import replace

    return replace(
        _task(name),
        task_kind=stage,
        band_id="band-one",
        stage_id=stage,
        parent_task_ids=parents,
        required_parent_commits=required,
    )


def _band_claim(queue, worker="worker"):
    return queue.claim(worker, execution_provenance={"scheduler_job_id": "1.server"})


def _receipt(reference, *, checkpoint=False):
    return {
        "band_id": reference.band_id,
        "stage_id": reference.stage_id,
        "attempt_id": reference.attempt_id,
        "generation": reference.generation,
        "commit_id": str(reference.generation) * 64,
        "checkpoint": checkpoint,
    }


def test_native_parent_requires_accepted_commit_and_later_ci_preserves_parent(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    ordinary = _band_task("ordinary")
    ci = _band_task("ci", stage="climbing", parents=(ordinary.task_id,))
    queue.register([ordinary, ci])
    assert queue.readiness(ci) == "waiting"
    first = _band_claim(queue)
    assert first.task_id == ordinary.task_id
    with pytest.raises(ValueError, match="accepted commit"):
        queue.mark_done(first, "worker")
    queue.accept(first, "worker", _receipt(first))
    parent = queue.receipt(first.task_id)
    assert queue.readiness(ci) == "ready"
    second = _band_claim(queue)
    assert second.task_id == ci.task_id and second.generation > first.generation
    assert queue.receipt(first.task_id) == parent
    with pytest.raises((FileNotFoundError, PermissionError)):
        queue.accept(first, "worker", _receipt(first))
    queue.accept(second, "worker", _receipt(second))
    assert queue.validate_terminal()["done"] == 2


def test_native_failed_parent_is_terminal_blocked_not_forever_waiting(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    first = _band_task("ordinary")
    child = _band_task("ci", stage="climbing", parents=(first.task_id,))
    queue.register([first, child])
    claimed = _band_claim(queue)
    queue.accept(claimed, "worker", _receipt(claimed), eligible=False)
    assert _band_claim(queue) is None
    assert queue.validate_terminal()["failed"] == 1
    failed = yaml.safe_load(queue._state_file("failed", child.task_id).read_text())
    assert failed["reason"] == "blocked_parent"


def test_native_lease_alone_cannot_take_over_live_or_unknown_mpi(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    queue.register([_band_task("one")])
    old = _band_claim(queue)
    state = queue._read_document(queue._claim_directory(old.task_id) / "state.yaml")
    policy = dict(
        lease_s=1,
        maximum_infrastructure_retries=5,
        now_epoch_s=state["heartbeat_epoch_s"] + 2,
    )
    assert queue.recover_expired(**policy) == ()
    assert (
        queue.recover_expired(
            **policy,
            job_dead=lambda doc: {
                "verified_dead": True,
                "scheduler_job_id": "another.server",
            },
        )
        == ()
    )
    assert queue.counts()["claimed"] == 1
    assert (
        len(
            queue.recover_expired(
                **policy,
                job_dead=lambda doc: {
                    "verified_dead": True,
                    "scheduler_job_id": "1.server",
                    "ranks_gone": True,
                },
            )
        )
        == 1
    )
    new = _band_claim(queue, "new-worker")
    assert new.generation > old.generation and new.attempt_id != old.attempt_id
    with pytest.raises(PermissionError):
        queue.accept(old, "worker", _receipt(old))
    queue.accept(new, "new-worker", _receipt(new))


def test_checkpoint_is_not_terminal_and_wrong_stage_commit_is_rejected(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    queue.register([_band_task("one")])
    ref = _band_claim(queue)
    checkpoint = _receipt(ref, checkpoint=True)
    queue.checkpoint(ref, "worker", checkpoint)
    assert queue.receipt(ref.task_id) is None and queue.counts()["claimed"] == 1
    with pytest.raises(ValueError, match="not a terminal"):
        queue.accept(ref, "worker", checkpoint)
    with pytest.raises(ValueError, match="mismatch"):
        queue.accept(ref, "worker", {**_receipt(ref), "stage_id": "other"})


def test_parent_pin_mismatch_blocks_child_and_cycles_fail_at_registration(tmp_path):
    from dataclasses import replace

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    first = _band_task("one")
    child = _band_task(
        "two", stage="climbing", parents=(first.task_id,), required=("wrong",)
    )
    queue.register([first, child])
    ref = _band_claim(queue)
    queue.accept(ref, "worker", _receipt(ref))
    assert queue.readiness(child) == "blocked"
    assert _band_claim(queue) is None
    assert queue.validate_terminal()["failed"] == 1
    other = tmp_path / "cycle"
    VaspValidationRepository.create_new(
        other, structure_source="generic", calculation_type="vasp_neb"
    )
    with pytest.raises(ValueError, match="cycle"):
        _queue(other).register(
            [replace(first, parent_task_ids=(child.task_id,)), child]
        )


def test_native_registration_rejects_changed_dag_with_same_task_ids(tmp_path):
    from dataclasses import replace

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    first = _band_task("one")
    child = _band_task("two", stage="climbing", parents=(first.task_id,))
    queue.register([first, child])
    with pytest.raises(ValueError, match="differ"):
        queue.register([first, replace(child, parent_task_ids=())])


def test_failed_validation_callback_never_accepts_a_native_commit(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    queue.register([_band_task("one")])
    ref = _band_claim(queue)
    with pytest.raises(ValueError, match="validation rejected"):
        queue.accept(ref, "worker", _receipt(ref), validate=lambda receipt: False)
    assert queue.receipt(ref.task_id) is None and queue.counts()["claimed"] == 1


def test_native_done_crash_recovery_preserves_authoritative_acceptance(
    tmp_path, monkeypatch
):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    queue.register([_band_task("one")])
    ref = _band_claim(queue)
    original = os.replace

    def fail_done_move(source, destination):
        if str(destination) == str(queue._state_file("done", ref.task_id)):
            raise OSError("crash before authoritative state rename")
        return original(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_done_move)
        with pytest.raises(OSError, match="crash before"):
            queue.accept(ref, "worker", _receipt(ref))
    assert (
        queue.recover_expired(
            lease_s=1, maximum_infrastructure_retries=3, now_epoch_s=10**12
        )
        == ()
    )
    assert queue.receipt(ref.task_id)["commit_id"] == _receipt(ref)["commit_id"]
    assert queue.validate_terminal()["done"] == 1


def test_interrupted_claim_intent_never_started_mpi_and_is_recoverable(tmp_path):
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    queue.register([_band_task("one")])
    ref = _band_claim(queue)
    owner_path = queue._owner_path(ref.band_id)
    owner = queue._read_document(owner_path)
    write_atomic_yaml(
        owner_path, {**owner, "claim_phase": "preparing"}, replace_existing=True
    )
    assert (
        queue.recover_expired(
            lease_s=1, maximum_infrastructure_retries=3, now_epoch_s=10**12
        )
        == ()
    )
    new = _band_claim(queue)
    assert new.generation > ref.generation
    assert new.calculation_failure_count == ref.calculation_failure_count
    assert new.infrastructure_retry_count == ref.infrastructure_retry_count
    with pytest.raises(PermissionError):
        queue.accept(ref, "worker", _receipt(ref))


def test_public_task_state_tracks_progress_and_keeps_failure_reason(tmp_path):
    """caller가 private 경로 없이 pending·소유권·실패 사유를 확인한다."""
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    reference = _task("state")
    assert queue.task_state(reference.task_id) is None
    queue.register([reference])
    assert queue.task_state(reference.task_id)["status"] == "pending"
    claimed = queue.claim("worker")
    assert queue.task_state(reference.task_id)["worker_id"] == "worker"
    assert queue.task_state(reference.task_id)["status"] == "claimed"
    queue.mark_failed(
        claimed,
        "worker",
        retryable=False,
        failure_category="input",
        maximum_calculation_attempts=1,
        maximum_infrastructure_retries=1,
        reason="intended_endpoint_unavailable",
    )
    state = queue.task_state(reference.task_id)
    assert state["status"] == "failed"
    assert state["reason"] == "intended_endpoint_unavailable"
    assert state["reference"]["task_id"] == reference.task_id


def test_public_task_state_exposes_blocked_parent_without_accepting_barrier(tmp_path):
    """실패한 부모의 child는 결과 누락 대신 terminal blocked_parent로 보고된다."""
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    parent = _band_task("parent")
    child = _band_task("child", stage="climbing", parents=(parent.task_id,))
    queue.register([parent, child])
    reference = _band_claim(queue)
    queue.mark_failed(
        reference,
        "worker",
        retryable=False,
        failure_category="input",
        maximum_calculation_attempts=1,
        maximum_infrastructure_retries=1,
        reason="invalid_initial",
    )
    assert queue.ready_count() == 0
    assert queue.task_state(child.task_id)["status"] == "failed"
    assert queue.task_state(child.task_id)["reason"] == "blocked_parent"
    assert queue.receipt(child.task_id) is None


def test_ready_count_excludes_tasks_of_a_band_with_an_active_owner(tmp_path):
    """band owner가 활성인 동안 같은 band의 ready task는 claim할 수 없으므로 ready로 세지 않는다."""
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    initial = _band_task("initial", stage="endpoint_initial")
    final = _band_task("final", stage="endpoint_final")
    queue.register([initial, final])
    # 같은 band의 endpoint 2개는 worker 하나가 차례로 처리하므로 1로 센다.
    assert queue.ready_count() == 1
    claimed = _band_claim(queue)
    assert claimed is not None
    # 다른 endpoint는 pending이지만 band owner가 활성이라 claim()도 거부한다.
    assert _band_claim(queue, worker="second") is None
    assert queue.ready_count() == 0
    queue.accept(claimed, "worker", _receipt(claimed))
    assert queue.ready_count() == 1
    assert _band_claim(queue, worker="second") is not None


def test_ready_count_counts_one_worker_per_unowned_band(tmp_path):
    """owner 없는 band의 ready task가 둘(IS·FS endpoint)이어도 worker는 band당 하나만 필요하다."""
    from dataclasses import replace

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = _queue(campaign)
    first = [
        _band_task("a-initial", stage="endpoint_initial"),
        _band_task("a-final", stage="endpoint_final"),
    ]
    second = [
        replace(_band_task("b-initial", stage="endpoint_initial"), band_id="band-two"),
        replace(_band_task("b-final", stage="endpoint_final"), band_id="band-two"),
    ]
    queue.register(first + second)
    assert queue.ready_count() == 2
    claimed = _band_claim(queue)
    assert claimed is not None
    # 한 band가 잡히면 남은 band 하나만 센다.
    assert queue.ready_count() == 1
    assert _band_claim(queue, worker="second") is not None
    assert queue.ready_count() == 0


def test_public_task_state_prioritizes_forward_overlap_and_rejects_wrong_task(tmp_path):
    """rename 직전의 겹침은 완료를 우선하지만 다른 task 문서는 즉시 거부한다."""
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    reference = _task("state")
    queue.register([reference])
    pending = queue.task_state(reference.task_id)
    claimed = queue.claim("worker")
    queue.mark_done(claimed, "worker")
    write_atomic_yaml(
        queue._state_file("pending", reference.task_id), pending, replace_existing=False
    )
    assert queue.task_state(reference.task_id)["status"] == "done"
    done_path = queue._state_file("done", reference.task_id)
    document = yaml.safe_load(done_path.read_text())
    document["reference"]["task_id"] = "different-task"
    write_atomic_yaml(done_path, document, replace_existing=True)
    with pytest.raises(ValueError, match="task identity"):
        queue.task_state(reference.task_id)


def test_public_task_state_recognizes_terminal_claim_before_rename(
    tmp_path, monkeypatch
):
    """최종 receipt를 쓴 직후 crash해도 caller는 완료 결과를 식별할 수 있다."""
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    queue = _queue(campaign)
    reference = _task("state")
    queue.register([reference])
    claimed = queue.claim("worker")
    original = os.replace

    def fail_move(source, destination):
        if source == queue._claim_directory(reference.task_id) / "state.yaml":
            raise OSError("interrupted rename")
        return original(source, destination)

    monkeypatch.setattr(os, "replace", fail_move)
    with pytest.raises(OSError, match="interrupted rename"):
        queue.mark_done(claimed, "worker")
    assert queue.task_state(reference.task_id)["status"] == "done"
