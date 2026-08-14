from __future__ import annotations

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.runtime.controller import (
    run_tower_vasp_controller,
    select_nurion_worker_queue,
)
from arcas.workflows.tower_vasp.runtime.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)
import arcas.workflows.tower_vasp.runtime.controller as tower_vasp_controller


def test_terminal_controller_finishes_without_querying_or_submitting_pbs(
    tmp_path, monkeypatch
) -> None:
    """모든 task가 terminal이면 controller는 PBS/VASP를 건드리지 않고 complete를 반환한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(campaign)
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {"schema_version": 1, "arcas_source_directory": str(tmp_path / "source")},
        replace_existing=False,
    )
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.nurion.worker["queue_state_shard_count"]),
    )
    reference = TowerVaspTaskReference(
        task_id="task",
        frame_id="frame",
        vasp_protocol_id="protocol",
        attempt=1,
        input_part_reference="input",
    )
    queue.register([reference])
    claimed = queue.claim("worker")
    assert claimed == reference
    queue.mark_done(reference, "worker")

    monkeypatch.setattr(
        tower_vasp_controller,
        "verify_arcas_source_snapshot",
        lambda _path: {},
    )
    assert run_tower_vasp_controller(campaign, config) == "complete"
    assert not (campaign / "queue/controller_claim").exists()


def test_worker_queue_selection_respects_per_queue_campaign_limit() -> None:
    """첫 queue campaign 한도가 차면 다음 queue를 고르고 미등록 SKL은 섞지 않는다."""

    config = TowerVaspConfig.from_yaml_paths()
    worker_name = "worker-campaign"
    jobs = tuple(
        {
            "queue": "flat",
            "job_state": "R",
            "Job_Name": worker_name,
        }
        for _ in range(15)
    )
    assert select_nurion_worker_queue(
        jobs,
        config,
        worker_job_name=worker_name,
        controller_queue="debug",
    ) == "normal"
