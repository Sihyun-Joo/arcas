from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import yaml

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.runtime.task_queue import (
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
    VaspValidationRepository.create_new(campaign)
    queue = _queue(campaign)
    queue.register([_task("b"), _task("a")])

    first = queue.claim("worker-1")
    assert first in {_task("a"), _task("b")}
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
        maximum_attempts=3,
        reason="fake failure",
    )
    retried = queue.claim("worker-2")
    if retried is not None and retried.task_id != first.task_id:
        queue.mark_done(retried, "worker-2")
        retried = queue.claim("worker-2")
    assert retried is not None and retried.task_id == first.task_id
    assert retried.attempt == 2
    queue.mark_done(retried, "worker-2")

    remaining = queue.claim("worker-3")
    if remaining is not None:
        assert remaining.task_id != first.task_id
        queue.mark_done(remaining, "worker-3")
    assert _queue(campaign).counts()["done"] == 2


def test_expired_claim_increments_attempt_but_active_claim_is_untouched(tmp_path) -> None:
    """YAML lease보다 오래된 claim만 회수해 새 attempt로 되돌린다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(campaign)
    queue = _queue(campaign)
    queue.register([_task("one")])
    claimed = queue.claim("worker-old")
    assert claimed is not None
    claim_path = queue._claim_directory(claimed.task_id)
    document = yaml.safe_load((claim_path / "state.yaml").read_text())
    heartbeat = float(document["heartbeat_epoch_s"])

    assert queue.recover_expired(
        lease_s=100,
        maximum_attempts=3,
        now_epoch_s=heartbeat + 50,
    ) == 0
    assert queue.recover_expired(
        lease_s=100,
        maximum_attempts=3,
        now_epoch_s=heartbeat + 101,
    ) == 1
    recovered = queue.claim("worker-new")
    assert recovered is not None and recovered.attempt == 2


def test_orphan_claim_directory_is_identified_by_stable_hash(tmp_path) -> None:
    """mkdir 직후 죽어 metadata가 없는 orphan도 task hash로 회수한다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(campaign)
    queue = _queue(campaign)
    task = _task("orphan")
    queue.register([task])
    claim_path = queue._claim_directory(task.task_id)
    claim_path.mkdir()
    os.utime(claim_path, (10.0, 10.0))

    assert queue.recover_expired(
        lease_s=5,
        maximum_attempts=3,
        now_epoch_s=20.0,
    ) == 1
    assert queue.claim("worker") is not None


def test_two_workers_cannot_claim_the_same_task(tmp_path) -> None:
    """동시에 읽은 두 queue instance에서도 atomic mkdir 승자는 정확히 하나다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(campaign)
    _queue(campaign).register([_task("race")])

    def claim(worker_id: str):
        return _queue(campaign).claim(worker_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        claimed = list(executor.map(claim, ("worker-a", "worker-b")))
    assert sum(value is not None for value in claimed) == 1


def test_result_done_state_crash_window_does_not_requeue_task(tmp_path) -> None:
    """done commit 뒤 claim 제거 실패 시 lease recovery가 VASP를 재실행하지 않는다."""

    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(campaign)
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
        maximum_attempts=3,
        now_epoch_s=10**12,
    ) == 1
    assert queue.counts()["done"] == 1
    assert queue.claim("another-worker") is None
