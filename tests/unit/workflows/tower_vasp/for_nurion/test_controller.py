from __future__ import annotations

import yaml

import arcas.workflows.tower_vasp.for_nurion.controller as tower_vasp_controller
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.for_nurion.controller import (
    _write_recovered_claim_failures,
    resubmit_tower_vasp_controller_after_failure,
    run_tower_vasp_controller,
    select_nurion_worker_queue,
)
from arcas.workflows.tower_vasp.for_nurion.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


def test_terminal_controller_finishes_without_querying_or_submitting_pbs(
    tmp_path, monkeypatch
) -> None:
    """모든 task가 terminal이면 controller는 PBS/VASP를 건드리지 않고 complete를 반환한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {"schema_version": 2, "arcas_source_directory": str(tmp_path / "source")},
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
            "queue": queue_name,
            "job_state": "R",
            "Job_Name": worker_name,
        }
        for queue_name, count in (("norm_skl", 6), ("flat", 50))
        for _ in range(count)
    )
    assert (
        select_nurion_worker_queue(
            jobs,
            config,
            worker_job_name=worker_name,
            controller_queue="debug",
        )
        == "normal"
    )


def test_expired_worker_claim_is_written_as_infrastructure_failure(
    tmp_path,
) -> None:
    """hard kill로 worker가 못 쓴 실패도 controller 회수 시 정형 audit에 남는다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    repository = VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.nurion.worker["queue_state_shard_count"]),
    )
    reference = TowerVaspTaskReference(
        task_id="lease-task",
        frame_id="frame",
        vasp_protocol_id="protocol",
        attempt=1,
        input_part_reference="input",
    )
    queue.register([reference])
    claimed = queue.claim(
        "worker-1",
        execution_provenance={
            "pbs_job_id": "123.server",
            "pbs_queue": "normal",
            "compute_architecture": "knl",
            "pbs_select": 2,
            "mpiprocs_per_node": 64,
            "ompthreads": 1,
            "mpi_ranks": 128,
            "compute_node_names": ["node1", "node2"],
        },
    )
    claim_path = queue._claim_directory(claimed.task_id)
    state = yaml.safe_load((claim_path / "state.yaml").read_text())
    records = queue.recover_expired(
        lease_s=10,
        maximum_infrastructure_retries=5,
        now_epoch_s=float(state["heartbeat_epoch_s"]) + 11,
    )
    _write_recovered_claim_failures(
        repository,
        config.energy_force.campaign_id,
        records,
    )
    # controller가 record 직후 재시작해도 같은 값은 중복 row가 되지 않습니다.
    _write_recovered_claim_failures(
        repository,
        config.energy_force.campaign_id,
        records,
    )

    failure = repository.read_failures().to_pylist()[0]
    assert failure["failure_category"] == "infrastructure"
    assert failure["infrastructure_retry_count"] == 1
    assert failure["calculation_failure_count"] == 0
    assert failure["pbs_job_id"] == "123.server"


def test_controller_failure_restart_is_bounded_and_audited(
    tmp_path, monkeypatch
) -> None:
    """예상 밖 controller 오류는 YAML 횟수까지만 후속 job을 제출한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    monkeypatch.setenv("PBS_JOBID", "123.server")
    monkeypatch.setenv("ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT", "0")
    monkeypatch.setattr(
        tower_vasp_controller,
        "load_campaign_runtime_snapshot",
        lambda _campaign: {"qstat_executable": "/bin/true"},
    )
    monkeypatch.setattr(tower_vasp_controller, "query_nurion_jobs", lambda *a, **k: ())
    monkeypatch.setattr(
        tower_vasp_controller,
        "select_nurion_controller_queue",
        lambda _jobs, _config: "debug",
    )
    observed = []
    monkeypatch.setattr(
        tower_vasp_controller,
        "_submit_next_controller",
        lambda *a, **k: observed.append(k["automatic_restart_count"]) or "456.server",
    )

    assert (
        resubmit_tower_vasp_controller_after_failure(
            campaign, config, RuntimeError("boom")
        )
        == "456.server"
    )
    assert observed == [1]
    receipt = yaml.safe_load(
        next((campaign / "provenance/controller_failures").glob("*.yaml")).read_text()
    )
    assert receipt["status"] == "automatic_restart_submitted"

    monkeypatch.setenv(
        "ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT",
        str(config.nurion.controller["maximum_automatic_restarts"]),
    )
    assert (
        resubmit_tower_vasp_controller_after_failure(
            campaign, config, RuntimeError("again")
        )
        is None
    )
    assert observed == [1]


def test_native_worker_global_cap_includes_unknown_live_states_across_queues():
    from types import SimpleNamespace

    original = TowerVaspConfig.from_yaml_paths()
    config = SimpleNamespace(
        neb=object(),
        nurion=SimpleNamespace(
            neb={"maximum_active_band_jobs": 1},
            worker=original.nurion.worker,
            queues=original.nurion.queues,
            controller=original.nurion.controller,
        ),
    )
    jobs = [{"queue": "normal", "Job_Name": "native-worker", "job_state": "E"}]
    assert (
        select_nurion_worker_queue(
            jobs, config, worker_job_name="native-worker", controller_queue="debug"
        )
        is None
    )


def test_native_unknown_qsub_receipt_blocks_another_allocation(tmp_path):
    from types import SimpleNamespace

    from arcas.workflows.tower_vasp.for_nurion.controller import _native_occupied

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = TowerVaspFileQueue(campaign, shard_count=2)
    directory = campaign / "provenance/worker_submissions"
    directory.mkdir()
    write_atomic_yaml(
        directory / "worker-1.yaml",
        {"schema_version": 1, "status": "unknown", "worker_id": "worker-1"},
        replace_existing=False,
    )
    assert (
        _native_occupied(
            campaign,
            SimpleNamespace(),
            {"qstat_executable": "/bin/true"},
            (),
            queue,
            "native-worker",
        )
        == 1
    )


def test_native_missing_live_job_requires_historical_terminal_record(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from arcas.workflows.tower_vasp.for_nurion.controller import _native_occupied

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = TowerVaspFileQueue(campaign, shard_count=2)
    directory = campaign / "provenance/worker_submissions"
    directory.mkdir()
    path = directory / "worker-1.yaml"
    write_atomic_yaml(
        path,
        {"schema_version": 1, "status": "submitted", "pbs_job_id": "123.server"},
        replace_existing=False,
    )
    monkeypatch.setattr(
        tower_vasp_controller,
        "job_dead",
        lambda *a, **k: {"terminal": False, "verified_dead": False},
    )
    assert (
        _native_occupied(
            campaign,
            SimpleNamespace(),
            {"qstat_executable": "/bin/true"},
            (),
            queue,
            "native-worker",
        )
        == 1
    )
    monkeypatch.setattr(
        tower_vasp_controller,
        "job_dead",
        lambda *a, **k: {"terminal": True, "verified_dead": False},
    )
    assert (
        _native_occupied(
            campaign,
            SimpleNamespace(),
            {"qstat_executable": "/bin/true"},
            (),
            queue,
            "native-worker",
        )
        == 0
    )
    assert yaml.safe_load(path.read_text())["status"] == "finished"


def test_native_ambiguous_qsub_is_durably_recorded_before_retry(tmp_path, monkeypatch):
    import pytest

    from arcas.workflows.tower_vasp.for_nurion.controller import _submit_native_worker

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    script = campaign / "launchers/worker-1.pbs"
    script.write_text("#!/bin/sh\n")

    def lost_response(*args):
        path = campaign / "provenance/worker_submissions/worker-1.yaml"
        assert yaml.safe_load(path.read_text())["status"] == "submitting"
        raise RuntimeError("qsub response lost")

    monkeypatch.setattr(tower_vasp_controller, "submit_nurion_job", lost_response)
    with pytest.raises(RuntimeError, match="response lost"):
        _submit_native_worker(
            campaign, {"qsub_executable": "/bin/true"}, script, "worker-1", "normal"
        )
    assert (
        yaml.safe_load(
            (campaign / "provenance/worker_submissions/worker-1.yaml").read_text()
        )["status"]
        == "unknown"
    )
