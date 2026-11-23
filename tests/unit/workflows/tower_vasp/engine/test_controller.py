from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

import arcas.workflows.tower_vasp.engine.controller as tower_vasp_controller
from arcas.config.loader import default_config_path
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import HpcConfig, TowerVaspConfig
from arcas.workflows.tower_vasp.engine.controller import (
    _write_recovered_claim_failures,
    make_tower_vasp_job_name,
    resubmit_tower_vasp_controller_after_failure,
    run_tower_vasp_controller,
    select_worker_queue,
    submit_tower_vasp_worker,
)
from arcas.workflows.tower_vasp.engine.task_queue import (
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
        {"schema_version": 3, "arcas_source_directory": str(tmp_path / "source")},
        replace_existing=False,
    )
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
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
        {"queue": queue_name, "state": "RUNNING", "name": worker_name}
        for queue_name, count in (("norm_skl", 6), ("flat", 50))
        for _ in range(count)
    )
    assert (
        select_worker_queue(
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
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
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
            "scheduler_job_id": "123.server",
            "queue_name": "normal",
            "compute_architecture": "knl",
            "node_count": 2,
            "ranks_per_node": 64,
            "threads_per_rank": 1,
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
    assert failure["scheduler_job_id"] == "123.server"


def test_controller_failure_restart_is_bounded_and_audited(
    tmp_path, monkeypatch
) -> None:
    """예상 밖 controller 오류는 YAML 횟수까지만 후속 job을 제출한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    monkeypatch.setenv("ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT", "0")
    monkeypatch.setattr(
        tower_vasp_controller,
        "load_campaign_runtime_snapshot",
        lambda _campaign: {"qstat_executable": "/bin/true"},
    )
    # scheduler adapter를 통째로 바꿔 끼운다: 현재 job 신원과 빈 queue 조회만 흉내 낸다.
    fake_scheduler = SimpleNamespace(
        current_job_id=lambda: "123.server",
        query_jobs=lambda *a, **k: (),
    )
    monkeypatch.setattr(
        tower_vasp_controller, "scheduler_for", lambda _config: fake_scheduler
    )
    monkeypatch.setattr(
        tower_vasp_controller,
        "select_controller_queue",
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
        str(config.hpc.controller["maximum_automatic_restarts"]),
    )
    assert (
        resubmit_tower_vasp_controller_after_failure(
            campaign, config, RuntimeError("again")
        )
        is None
    )
    assert observed == [1]


def test_native_worker_global_cap_includes_unknown_live_states_across_queues():
    original = TowerVaspConfig.from_yaml_paths()
    config = SimpleNamespace(
        neb=object(),
        hpc=SimpleNamespace(
            neb={"maximum_active_band_jobs": 1},
            worker=original.hpc.worker,
            queues=original.hpc.queues,
            controller=original.hpc.controller,
        ),
    )
    # UNKNOWN(= scheduler가 끝났다고 하지 않은 상태)도 band 상한에 포함된다.
    jobs = [{"queue": "normal", "name": "native-worker", "state": "UNKNOWN"}]
    assert (
        select_worker_queue(
            jobs, config, worker_job_name="native-worker", controller_queue="debug"
        )
        is None
    )


def test_native_unknown_qsub_receipt_blocks_another_allocation(tmp_path):
    from arcas.workflows.tower_vasp.engine.controller import _native_occupied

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


def test_native_rejected_submission_receipt_does_not_occupy_an_allocation(tmp_path):
    """scheduler가 거부한 제출은 job이 없으므로 ``rejected``로 남고 allocation으로 세지 않는다."""
    from arcas.workflows.tower_vasp.engine.controller import (
        _native_occupied,
        _submit_native_worker,
    )
    from arcas.workflows.tower_vasp.engine.scheduler import SubmissionRejected

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    queue = TowerVaspFileQueue(campaign, shard_count=2)
    script = campaign / "launchers/worker-1.pbs"
    script.write_text("#!/bin/sh\n")

    def rejected(*args, **kwargs):
        raise SubmissionRejected("sbatch failed (1): MaxSubmitJobsPerUser")

    with pytest.raises(SubmissionRejected):
        _submit_native_worker(
            campaign,
            SimpleNamespace(submit=rejected),
            {"qsub_executable": "/bin/true"},
            script,
            "worker-1",
            "normal",
        )
    receipt = yaml.safe_load(
        (campaign / "provenance/worker_submissions/worker-1.yaml").read_text()
    )
    assert receipt["status"] == "rejected"
    assert "MaxSubmitJobsPerUser" in receipt["reason"]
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


def test_native_missing_live_job_requires_historical_terminal_record(
    tmp_path, monkeypatch
):
    from arcas.workflows.tower_vasp.engine.controller import _native_occupied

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
        {"schema_version": 1, "status": "submitted", "scheduler_job_id": "123.server"},
        replace_existing=False,
    )
    alive = SimpleNamespace(
        job_dead=lambda *a, **k: {"terminal": False, "verified_dead": False}
    )
    assert (
        _native_occupied(
            campaign,
            alive,
            {"qstat_executable": "/bin/true"},
            (),
            queue,
            "native-worker",
        )
        == 1
    )
    finished = SimpleNamespace(
        job_dead=lambda *a, **k: {"terminal": True, "verified_dead": False}
    )
    assert (
        _native_occupied(
            campaign,
            finished,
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

    from arcas.workflows.tower_vasp.engine.controller import _submit_native_worker

    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    script = campaign / "launchers/worker-1.pbs"
    script.write_text("#!/bin/sh\n")

    def lost_response(*args, **kwargs):
        path = campaign / "provenance/worker_submissions/worker-1.yaml"
        assert yaml.safe_load(path.read_text())["status"] == "submitting"
        raise RuntimeError("submit response lost")

    scheduler = SimpleNamespace(submit=lost_response)
    with pytest.raises(RuntimeError, match="response lost"):
        _submit_native_worker(
            campaign,
            scheduler,
            {"qsub_executable": "/bin/true"},
            script,
            "worker-1",
            "normal",
        )
    assert (
        yaml.safe_load(
            (campaign / "provenance/worker_submissions/worker-1.yaml").read_text()
        )["status"]
        == "unknown"
    )


# --- worker-only 운용: submit_tower_vasp_worker -------------------------------------


def _band_reference(name, *, stage="endpoint_initial"):
    """test_task_queue의 band task와 같은 형식의 native task 하나를 만든다."""

    return replace(
        TowerVaspTaskReference(
            task_id=f"task-{name}",
            frame_id=f"frame-{name}",
            vasp_protocol_id="protocol-v1",
            attempt=1,
            input_part_reference=f"inputs/prepared_frames/part.parquet#{name}",
        ),
        task_kind=stage,
        band_id="band-one",
        stage_id=stage,
    )


def _worker_only_campaign(tmp_path, monkeypatch, *, maximum_active_band_jobs=None):
    """한강 HPC YAML과 fake scheduler로 controller 없는 native campaign을 만든다.

    config loader·runtime loader는 호출 인자를 ``loads``에 기록해 generation 선택을 검사할 수
    있게 하고, scheduler는 ``jobs`` 목록을 조회 결과로 돌려주며 제출·script를 기록한다.
    """

    hpc = HpcConfig.from_yaml(
        default_config_path("workflows/tower_vasp/hangang_slurm_neb.yaml")
    )
    neb = dict(hpc.neb)
    if maximum_active_band_jobs is not None:
        neb["maximum_active_band_jobs"] = maximum_active_band_jobs
    config = SimpleNamespace(
        neb=object(),
        campaign_id="worker-only-campaign",
        hpc=SimpleNamespace(
            neb=neb,
            worker=hpc.worker,
            queues=hpc.queues,
            scheduler=hpc.scheduler,
            controller=hpc.controller,
        ),
    )
    campaign = tmp_path / "native"
    VaspValidationRepository.create_new(
        campaign, structure_source="generic", calculation_type="vasp_neb"
    )
    # recover가 결과 저장소를 열 때 native campaign manifest(schema 3)가 필요하다.
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {
            "schema_version": 3,
            "campaign_id": config.campaign_id,
            "calculation_type": "vasp_neb",
            "structure_source": "generic",
        },
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "submission.yaml",
        {"schema_version": 1, "status": "worker_only", "controller_job_id": None},
        replace_existing=False,
    )
    loads, jobs, submitted, scripts = [], [], [], []

    def load_config(_campaign, *, hpc_config_path=None):
        loads.append(("config", hpc_config_path))
        return config

    def load_runtime(_campaign, *, runtime_snapshot_path=None, hpc_config_path=None):
        loads.append(("runtime", runtime_snapshot_path, hpc_config_path))
        return {
            "arcas_source_directory": str(tmp_path / "source"),
            "runtime_snapshot_path": str(runtime_snapshot_path),
            "hpc_config_path": str(hpc_config_path),
        }

    def write_worker_script(script, **kwargs):
        scripts.append(kwargs)
        script.write_text("#!/bin/sh\n", encoding="utf-8")

    def submit(_runtime, script, submit_host=None):
        submitted.append(script)
        return "9001"

    scheduler = SimpleNamespace(
        query_jobs=lambda _runtime, user: list(jobs),
        # scheduler 종료와 allocation 정리가 모두 확인된 경우를 흉내 낸다.
        job_dead=lambda _runtime, job_id, cleanup=None, role=None: {
            "terminal": True,
            "verified_dead": True,
            "scheduler_job_id": job_id,
        },
        write_worker_script=write_worker_script,
        submit=submit,
    )
    monkeypatch.setattr(
        tower_vasp_controller, "load_campaign_tower_vasp_config", load_config
    )
    monkeypatch.setattr(
        tower_vasp_controller, "load_campaign_runtime_snapshot", load_runtime
    )
    monkeypatch.setattr(
        tower_vasp_controller, "verify_arcas_source_snapshot", lambda _path: {}
    )
    monkeypatch.setattr(
        tower_vasp_controller, "scheduler_for", lambda _config: scheduler
    )
    return SimpleNamespace(
        campaign=campaign,
        config=config,
        queue=TowerVaspFileQueue(
            campaign, shard_count=int(hpc.worker["queue_state_shard_count"])
        ),
        worker_name=make_tower_vasp_job_name(
            str(hpc.scheduler["worker_job_name_prefix"]),
            config.campaign_id,
            int(hpc.scheduler["job_name_maximum_length"]),
        ),
        loads=loads,
        jobs=jobs,
        submitted=submitted,
        scripts=scripts,
    )


def test_worker_submission_refuses_when_no_band_is_ready(tmp_path, monkeypatch):
    """(a) 남은 task가 owner가 살아 있는 band뿐이면 ready 0이라 아무것도 만들지 않는다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register(
        [_band_reference("initial"), _band_reference("final", stage="endpoint_final")]
    )
    assert setup.queue.claim(
        "worker-old", execution_provenance={"scheduler_job_id": "1.server"}
    )

    result = submit_tower_vasp_worker(setup.campaign, "5thEx")

    assert result["reason"] == "no_ready_task"
    assert result["ready"] == 0
    assert result["counts"]["claimed"] == 1
    assert setup.submitted == []
    assert not tuple((setup.campaign / "launchers").glob("worker-*.pbs"))


def test_worker_submission_respects_the_band_allocation_limit(tmp_path, monkeypatch):
    """(b) band 상한만큼 worker가 살아 있으면 ready band가 있어도 제출하지 않는다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch, maximum_active_band_jobs=1)
    setup.queue.register([_band_reference("one")])
    setup.jobs.append(
        {"job_id": "7", "name": setup.worker_name, "queue": "5thEx", "state": "RUNNING"}
    )

    result = submit_tower_vasp_worker(setup.campaign, "5thEx")

    assert result["reason"] == "band_limit"
    assert (result["ready"], result["occupied"]) == (1, 1)
    assert setup.submitted == []


def test_worker_submission_writes_script_and_receipt(tmp_path, monkeypatch):
    """(c) 정상 경로는 controller와 같은 script·receipt를 남기고 우선 queue만 허용한다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register([_band_reference("one")])

    # queue_plan의 첫 queue(5thEx)에 자리가 있으면 뒤 queue 요청은 controller처럼 거절한다.
    refused = submit_tower_vasp_worker(setup.campaign, "5thEx_cpu")
    assert refused["reason"] == "queue_limit"
    assert refused["selected_queue"] == "5thEx"

    result = submit_tower_vasp_worker(setup.campaign, "5thEx")

    assert result["reason"] is None
    assert (result["worker_id"], result["scheduler_job_id"]) == ("worker-00001", "9001")
    assert (setup.campaign / "launchers/worker-00001.pbs").is_file()
    receipt = yaml.safe_load(
        (setup.campaign / "provenance/worker_submissions/worker-00001.yaml").read_text()
    )
    assert receipt["status"] == "submitted"
    assert receipt["scheduler_job_id"] == "9001"
    assert receipt["queue_name"] == "5thEx"
    assert setup.scripts[-1]["queue_name"] == "5thEx"
    # resume한 적이 없으면 최초 generation 파일을 명시적으로 읽는다.
    assert setup.loads[-2:] == [
        ("config", setup.campaign / "runtime/hpc.yaml"),
        (
            "runtime",
            setup.campaign / "provenance/runtime_snapshot.yaml",
            setup.campaign / "runtime/hpc.yaml",
        ),
    ]


def test_worker_submission_dry_run_creates_no_script_or_receipt(tmp_path, monkeypatch):
    """(d) dry-run은 다음 worker ID만 보고하고 script·receipt·job을 만들지 않는다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register([_band_reference("one")])

    result = submit_tower_vasp_worker(setup.campaign, "5thEx", dry_run=True)

    assert result["reason"] is None
    assert (result["worker_id"], result["scheduler_job_id"]) == ("worker-00001", None)
    assert setup.submitted == [] and setup.scripts == []
    assert not tuple((setup.campaign / "launchers").glob("worker-*.pbs"))
    assert not tuple((setup.campaign / "provenance").glob("worker_submissions/*"))


def test_worker_submission_recover_returns_dead_claim_to_pending(tmp_path, monkeypatch):
    """(e) recover는 lease가 지나고 scheduler가 사망을 확인한 claim을 pending으로 되돌린다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register([_band_reference("one")])
    claimed = setup.queue.claim(
        "worker-dead", execution_provenance={"scheduler_job_id": "1.server"}
    )
    state_path = setup.queue._claim_directory(claimed.task_id) / "state.yaml"
    state = yaml.safe_load(state_path.read_text())
    state["heartbeat_epoch_s"] = 0.0
    write_atomic_yaml(state_path, state, replace_existing=True)
    audits = []
    # native audit(recover_neb)은 test_neb.py가 검사한다. 여기서는 호출 여부만 본다.
    monkeypatch.setattr(
        tower_vasp_controller,
        "_recovery_audit",
        lambda _campaign, _config, _repository, record: audits.append(record),
    )

    stuck = submit_tower_vasp_worker(setup.campaign, "5thEx", dry_run=True)
    assert stuck["reason"] == "no_ready_task"
    assert (stuck["recovered"], stuck["counts"]["claimed"]) == (0, 1)

    result = submit_tower_vasp_worker(
        setup.campaign, "5thEx", recover=True, dry_run=True
    )

    assert result["recovered"] == 1 and len(audits) == 1
    assert (result["counts"]["pending"], result["counts"]["claimed"]) == (1, 0)
    assert result["reason"] is None and result["worker_id"] == "worker-00001"


def test_worker_submission_uses_the_latest_resumed_generation(tmp_path, monkeypatch):
    """(f) resume 뒤에는 환경변수가 아니라 최신 resume receipt의 generation 경로를 쓴다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register([_band_reference("one")])
    receipt = "provenance/resume_submissions/generation-0002.yaml"
    snapshot = "provenance/runtime_generations/generation-0002.yaml"
    hpc_config = "runtime/hpc_config_generations/generation-0002.yaml"
    (setup.campaign / receipt).parent.mkdir(parents=True, exist_ok=True)
    write_atomic_yaml(
        setup.campaign / receipt,
        {
            "schema_version": 1,
            "status": "worker_only",
            "runtime_generation": 2,
            "runtime_snapshot": snapshot,
            "hpc_config": hpc_config,
        },
        replace_existing=False,
    )
    write_atomic_yaml(
        setup.campaign / "submission.yaml",
        {
            "schema_version": 1,
            "status": "worker_only",
            "latest_runtime_generation": 2,
            "latest_resume_receipt": receipt,
        },
        replace_existing=True,
    )
    # 로그인 셸에 남은 옛 값은 무시해야 한다.
    monkeypatch.setenv("ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT", str(tmp_path / "old.yaml"))
    monkeypatch.setenv("ARCAS_TOWER_VASP_HPC_CONFIG", str(tmp_path / "old_hpc.yaml"))

    result = submit_tower_vasp_worker(setup.campaign, "5thEx")

    assert result["reason"] is None
    assert setup.loads == [
        ("config", setup.campaign / hpc_config),
        ("runtime", setup.campaign / snapshot, setup.campaign / hpc_config),
    ]
    assert setup.scripts[0]["runtime"]["runtime_snapshot_path"] == str(
        setup.campaign / snapshot
    )


def test_worker_submission_defers_to_a_live_controller(tmp_path, monkeypatch):
    """(g) heartbeat가 controller lease 안이면 회수·제출 없이 controller에 맡긴다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    setup.queue.register([_band_reference("one")])
    claim = setup.campaign / "queue/controller_claim"
    claim.mkdir()
    write_atomic_yaml(
        claim / "claim.yaml",
        {
            "schema_version": 1,
            "controller_identity": "55",
            "heartbeat_epoch_s": time.time(),
        },
        replace_existing=False,
    )

    live = submit_tower_vasp_worker(setup.campaign, "5thEx", recover=True)
    assert live["reason"] == "controller_active"
    assert live["counts"] is None and setup.submitted == []

    stale = time.time() - int(setup.config.hpc.controller["lease_s"]) - 1
    write_atomic_yaml(
        claim / "claim.yaml",
        {"schema_version": 1, "controller_identity": "55", "heartbeat_epoch_s": stale},
        replace_existing=True,
    )
    assert (
        submit_tower_vasp_worker(setup.campaign, "5thEx", dry_run=True)["reason"]
        is None
    )


def test_worker_submission_rejects_unknown_queue_and_static_campaign(
    tmp_path, monkeypatch
):
    """queue_plan 밖 queue와 receipt 근거가 없는 static campaign은 즉시 거부한다."""

    setup = _worker_only_campaign(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="not an enabled worker queue_plan"):
        submit_tower_vasp_worker(setup.campaign, "normal")
    monkeypatch.setattr(
        tower_vasp_controller,
        "load_campaign_tower_vasp_config",
        lambda _campaign, **_kwargs: SimpleNamespace(neb=None, hpc=setup.config.hpc),
    )
    with pytest.raises(ValueError, match="native NEB campaigns only"):
        submit_tower_vasp_worker(setup.campaign, "5thEx")
