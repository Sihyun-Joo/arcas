from __future__ import annotations

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig
from arcas.workflows.tower_vasp.tower_vasp_controller import (
    run_tower_vasp_controller,
)
from arcas.workflows.tower_vasp.tower_vasp_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


def test_terminal_controller_finishes_without_querying_or_submitting_pbs(tmp_path) -> None:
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
        {"schema_version": 1},
        replace_existing=False,
    )
    queue = TowerVaspFileQueue(campaign)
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

    assert run_tower_vasp_controller(campaign, config) == "complete"
    assert not (campaign / "queue/controller_claim").exists()
