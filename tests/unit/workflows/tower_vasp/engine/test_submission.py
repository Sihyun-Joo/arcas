from __future__ import annotations

import shutil

import pytest
import yaml

import arcas.workflows.tower_vasp.engine.submission as energy_force_run
import arcas.workflows.tower_vasp.for_nurion.pbs as tower_vasp_pbs
from arcas.config import file_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import HpcConfig, TowerVaspConfig
from arcas.workflows.tower_vasp.engine.controller import make_tower_vasp_job_name
from arcas.workflows.tower_vasp.engine.task_queue import TowerVaspFileQueue


def _campaign_with_bundled_configs(tmp_path, config: TowerVaspConfig):
    """submission 단계에 필요한 exact config snapshot과 task 한 건을 만든다."""

    campaign = tmp_path / "campaign"
    repository = VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": config.energy_force.campaign_id,
            "arcas_source": {
                "commit": "1" * 40,
                "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            },
        },
        replace_existing=False,
    )
    sources = {
        "energy_force.yaml": config.energy_force.source_path,
        "hpc_template.yaml": config.hpc.source_path,
        "vasp_protocol.yaml": config.vasp_protocol.source_path,
        "execution.yaml": config.calculation_source_path,
        "anomalies.yaml": config.anomaly_source_path,
        "calculation_methods.yaml": config.method_registry.source_path,
        "execution_batch_profiles.yaml": config.batch_profiles.path,
    }
    for name, source in sources.items():
        shutil.copyfile(source, campaign / "configs" / name)
    shutil.copyfile(config.hpc.source_path, campaign / "runtime/hpc.yaml")
    repository.write_tasks(
        "prepare",
        [
            {
                "campaign_id": config.energy_force.campaign_id,
                "task_id": "task-1",
                "run_id": "task-1__r01",
                "frame_id": "frame-1",
                "vasp_protocol_id": config.vasp_protocol.protocol_id,
                "attempt": 1,
                "input_part_reference": ("inputs/prepared_frames/part-prepare.parquet"),
            }
        ],
    )
    return campaign


def test_submission_registers_tasks_and_is_idempotent_after_qsub(
    tmp_path, monkeypatch
) -> None:
    """preflight 뒤 controller를 한 번만 qsub하고 submitted state를 재사용한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    runtime = {
        "qstat_executable": "/bin/true",
        "qsub_executable": "/bin/true",
        "python_executable": "/bin/true",
        "arcas_source_directory": str(tmp_path / "arcas/src"),
        "runtime_snapshot_path": str(campaign / "provenance/runtime_snapshot.yaml"),
        "hpc_config_path": str(campaign / "runtime/hpc.yaml"),
    }
    submissions: list[str] = []
    monkeypatch.setattr(
        energy_force_run,
        "_hpc_preflight",
        lambda campaign_path, root_config: runtime,
    )
    monkeypatch.setattr(tower_vasp_pbs, "query_pbs_jobs", lambda *args, **kwargs: ())

    def fake_submit(executable, script):
        submissions.append(str(script))
        return "12345.server"

    monkeypatch.setattr(tower_vasp_pbs, "submit_pbs_job", fake_submit)

    assert (
        energy_force_run.submit_energy_force_validation_campaign(campaign) == campaign
    )
    assert (
        energy_force_run.submit_energy_force_validation_campaign(campaign) == campaign
    )
    assert len(submissions) == 1
    state = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert state["status"] == "submitted"
    assert state["controller_job_id"] == "12345.server"
    assert (
        TowerVaspFileQueue(
            campaign,
            shard_count=int(config.hpc.worker["queue_state_shard_count"]),
        ).counts()["total"]
        == 1
    )
    assert (campaign / "launchers/controller-00001.pbs").is_file()


def test_submitting_state_recovers_qsub_job_without_duplicate_submission(
    tmp_path, monkeypatch
) -> None:
    """qsub 성공 직후 state update가 끊겨도 같은 PBS name을 찾아 복구한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    runtime = {
        "qstat_executable": "/bin/true",
        "qsub_executable": "/bin/true",
        "python_executable": "/bin/true",
        "arcas_source_directory": str(tmp_path / "arcas/src"),
    }
    name = make_tower_vasp_job_name(
        str(config.hpc.scheduler["controller_job_name_prefix"]),
        config.energy_force.campaign_id,
        int(config.hpc.scheduler["job_name_maximum_length"]),
    )
    write_atomic_yaml(
        campaign / "submission.yaml",
        {
            "schema_version": 1,
            "status": "submitting",
            "campaign_id": config.energy_force.campaign_id,
            "controller_job_name": name,
        },
        replace_existing=False,
    )
    monkeypatch.setattr(
        energy_force_run,
        "_hpc_preflight",
        lambda campaign_path, root_config: runtime,
    )
    monkeypatch.setattr(
        tower_vasp_pbs,
        "query_pbs_jobs",
        lambda *args, **kwargs: ({"job_id": "777.server", "Job_Name": name},),
    )

    assert (
        energy_force_run.submit_energy_force_validation_campaign(campaign) == campaign
    )
    state = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert state["controller_job_id"] == "777.server"
    assert state["recovered_after_ambiguous_window"] is True


def test_nurion_checkout_rejects_a_different_git_commit(tmp_path, monkeypatch) -> None:
    """bundle과 다른 ARCAS commit에서는 PBS 제출 전 즉시 중단한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    repository_root = energy_force_run.find_arcas_git_repository()
    monkeypatch.setattr(
        energy_force_run,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "2" * 40,
            "remote_url": "ssh://git@ssh.github.com:443/Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )
    monkeypatch.setattr(
        energy_force_run,
        "find_arcas_git_repository",
        lambda _start=None: repository_root,
    )

    with pytest.raises(RuntimeError, match="commit does not match"):
        energy_force_run._verified_arcas_checkout(campaign)


def test_runtime_path_comparison_accepts_a_symlink_to_the_snapshot_file(
    tmp_path,
) -> None:
    """YAML module symlink와 preflight의 resolved MPI 경로를 같은 파일로 판정한다."""

    actual = tmp_path / "real-mpirun"
    actual.write_text("binary", encoding="utf-8")
    link = tmp_path / "module-mpirun"
    link.symlink_to(actual)

    assert energy_force_run._same_resolved_runtime_path(link, actual)


def test_external_nurion_yaml_is_fixed_byte_exactly_for_campaign(tmp_path) -> None:
    """외부 YAML은 최초 제출 때 고정되고 같은 campaign의 정책 교체를 거부한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    (campaign / "runtime/hpc.yaml").unlink()
    external = tmp_path / "tower_vasp_nurion.yaml"
    shutil.copyfile(config.hpc.source_path, external)

    snapshot = energy_force_run._snapshot_hpc_config(
        campaign,
        HpcConfig.from_yaml(external),
    )
    target = campaign / "runtime/hpc.yaml"
    assert target.read_bytes() == external.read_bytes()
    assert snapshot.source_sha256 == file_sha256(external)

    changed = yaml.safe_load(external.read_text())
    changed["controller"]["walltime"] = "11:00:00"
    write_atomic_yaml(external, changed, replace_existing=True)
    with pytest.raises(RuntimeError, match="different Nurion"):
        energy_force_run._snapshot_hpc_config(
            campaign,
            HpcConfig.from_yaml(external),
        )


def test_public_submission_uses_trusted_external_archive_limits(
    tmp_path, monkeypatch
) -> None:
    """archive 해제 상한은 tgz 내부 template이 아니라 명시한 누리온 YAML에서 가져온다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    observed = {}

    def fake_extract(bundle, parent, *, bundle_validation):
        observed["limits"] = dict(bundle_validation)
        return campaign

    monkeypatch.setattr(energy_force_run, "extract_tower_vasp_bundle", fake_extract)
    monkeypatch.setattr(
        energy_force_run,
        "_verified_arcas_checkout",
        lambda _campaign: None,
    )
    monkeypatch.setattr(
        energy_force_run,
        "_snapshot_hpc_config",
        lambda _campaign, source_config: source_config,
    )
    monkeypatch.setattr(
        energy_force_run,
        "submit_tower_vasp_campaign",
        lambda _campaign: _campaign,
    )

    assert (
        energy_force_run.run_energy_force_validation(
            tmp_path / "bundle.tgz",
            tmp_path,
            config.hpc.source_path,
        )
        == campaign
    )
    assert observed["limits"] == dict(config.hpc.bundle_validation)


def test_resume_can_abandon_expired_claim_and_submit_new_generation(
    tmp_path, monkeypatch
) -> None:
    """공개 resume가 고아 claim을 실패 확정하고 generation 2 controller를 제출한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
    )
    energy_force_run._register_bundle_tasks(campaign, config)
    reference = queue.claim("dead-worker")
    claim_state = queue._claim_directory(reference.task_id) / "state.yaml"
    state = yaml.safe_load(claim_state.read_text())
    state["heartbeat_epoch_s"] = 0.0
    write_atomic_yaml(claim_state, state, replace_existing=True)
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {"schema_version": 3, "qstat_executable": "/bin/true"},
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "submission.yaml",
        {"schema_version": 1, "status": "submitted", "controller_job_id": "old"},
        replace_existing=False,
    )
    monkeypatch.setattr(
        energy_force_run,
        "_verified_recovery_checkout",
        lambda _campaign: (
            tmp_path,
            {
                "commit": "2" * 40,
                "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
                "branch": "main",
                "worktree_clean": True,
            },
        ),
    )
    monkeypatch.setattr(
        energy_force_run,
        "load_campaign_runtime_snapshot",
        lambda _campaign, **_kwargs: {"qstat_executable": "/bin/true"},
    )
    generation_runtime = {
        "runtime_snapshot_path": str(
            campaign / "provenance/runtime_generations/generation-0002.yaml"
        ),
        "hpc_config_path": str(
            campaign / "runtime/hpc_config_generations/generation-0002.yaml"
        ),
    }
    monkeypatch.setattr(
        energy_force_run,
        "_create_recovery_runtime_generation",
        lambda *args: (2, config, generation_runtime),
    )
    monkeypatch.setattr(tower_vasp_pbs, "query_pbs_jobs", lambda *a, **k: ())
    import arcas.workflows.tower_vasp.engine.controller as controller

    monkeypatch.setattr(
        controller,
        "select_controller_queue",
        lambda _jobs, _config: "debug",
    )
    monkeypatch.setattr(
        controller,
        "_submit_next_controller",
        lambda *a, **k: "new.server",
    )

    assert (
        energy_force_run.resume_energy_force_validation_campaign(
            campaign,
            config.hpc.source_path,
            expired_claim_action="fail",
        )
        == campaign
    )
    assert queue.counts() == {
        "pending": 0,
        "claimed": 0,
        "done": 0,
        "failed": 1,
        "total": 1,
    }
    failure = (
        VaspValidationRepository.open_existing(campaign).read_failures().to_pylist()[0]
    )
    assert failure["message"] == "expired claim was abandoned by explicit resume policy"
    submission = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert submission["controller_job_id"] == "new.server"
    assert submission["latest_runtime_generation"] == 2


def test_preflight_pins_distinct_vasp_binaries_per_variant(
    tmp_path, monkeypatch
) -> None:
    """standard/gamma 실행파일을 환경변수에서 각각 해석·hash하고 결손·중복·교체를 거부한다."""

    import os

    config = TowerVaspConfig.from_yaml_paths()
    binaries = {}
    for name in ("vasp_std", "vasp_gam"):
        path = tmp_path / name
        path.write_text(f"#!/bin/sh\necho {name}\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | 0o111)
        binaries[name] = path
    monkeypatch.setenv("VASP_BIN", str(binaries["vasp_std"]))
    monkeypatch.setenv("VASP_GAM_BIN", str(binaries["vasp_gam"]))

    names = config.hpc.queue_runtime("normal")["vasp_binary_environment_variables"]
    resolved = energy_force_run._resolved_vasp_binaries(names)
    assert set(resolved) == {"standard", "gamma"}
    assert resolved["gamma"]["path"] == str(binaries["vasp_gam"].resolve())
    assert resolved["gamma"]["sha256"] == file_sha256(binaries["vasp_gam"])
    # recovery: 같은 신원이면 통과, 내용(hash)이 바뀌면 거부.
    energy_force_run._require_unchanged_vasp_binaries(resolved, resolved)
    with pytest.raises(RuntimeError, match="VASP gamma binary"):
        energy_force_run._require_unchanged_vasp_binaries(
            resolved, {**resolved, "gamma": {**resolved["gamma"], "sha256": "f" * 64}}
        )
    with pytest.raises(RuntimeError, match="lacks VASP binary variants"):
        energy_force_run._require_unchanged_vasp_binaries(
            resolved, {"standard": resolved["standard"]}
        )

    monkeypatch.setenv("VASP_GAM_BIN", str(binaries["vasp_std"]))
    with pytest.raises(RuntimeError, match="different executables"):
        energy_force_run._resolved_vasp_binaries(names)
    monkeypatch.delenv("VASP_GAM_BIN")
    assert "VASP_GAM_BIN" not in os.environ
    with pytest.raises(RuntimeError, match="VASP_GAM_BIN"):
        energy_force_run._resolved_vasp_binaries(names)


def test_native_task_registration_delegates_to_the_neb_workflow(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import arcas.workflows.tower_vasp.neb as neb

    observed = []
    config = SimpleNamespace(neb=object())
    monkeypatch.setattr(
        neb,
        "register_neb",
        lambda campaign, supplied: observed.append((campaign, supplied)),
    )
    energy_force_run._register_bundle_tasks(tmp_path, config)
    assert observed == [(tmp_path, config)]


@pytest.mark.parametrize("native", [False, True])
def test_preflight_pins_native_capability_file_bytes_only_for_native(
    tmp_path, monkeypatch, native
):
    """VTST proof 내용이 runtime 신원에 묶이고 static snapshot은 그대로 유지된다."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    import arcas.workflows.tower_vasp.neb as neb

    campaign = tmp_path / "campaign"
    (campaign / "provenance").mkdir(parents=True)
    executable = Path(sys.executable).resolve()
    root = tmp_path / "potcars"
    root.mkdir()
    monkeypatch.setenv("TEST_POTCAR_ROOT", str(root))
    queue_runtime = {
        "python_executable": str(executable),
        "mpi_launcher": str(executable),
        "mpi_arguments": [],
        "shell_prelude": [],
        "vasp_binary_environment_variables": {"standard": "A", "gamma": "B"},
    }
    config = SimpleNamespace(
        neb=object() if native else None,
        hpc=SimpleNamespace(
            site="nurion",
            kind="pbs",
            runtime={"potcar_root_environment_variable": "TEST_POTCAR_ROOT"},
            queues={
                "q": {"enabled": True, "cpus_per_rank": 1, "runtime": queue_runtime}
            },
            controller={"queue_priority": ["q"]},
            queue_runtime=lambda name: queue_runtime,
        ),
        vasp_protocol=object(),
    )
    monkeypatch.setattr(
        energy_force_run,
        "_verified_arcas_checkout",
        lambda path: (tmp_path, {"commit": "a" * 40}),
    )
    monkeypatch.setattr(
        energy_force_run,
        "copy_arcas_source_snapshot",
        lambda *args, **kwargs: (tmp_path / "source", ()),
    )
    monkeypatch.setattr(
        energy_force_run,
        "_resolved_vasp_binaries",
        lambda names: {
            "standard": {"path": str(executable), "sha256": file_sha256(executable)}
        },
    )
    monkeypatch.setattr(shutil, "which", lambda name: str(executable))
    monkeypatch.setattr(
        energy_force_run.importlib.metadata, "version", lambda name: "test-version"
    )
    monkeypatch.setattr(
        energy_force_run,
        "build_potcar_snapshot",
        lambda *args, **kwargs: {"test": "potcar"},
    )
    repository = SimpleNamespace(
        read_prepared_frames=lambda: SimpleNamespace(
            to_pylist=lambda: [{"atomic_numbers": [78]}]
        )
    )
    monkeypatch.setattr(
        energy_force_run.VaspValidationRepository,
        "open_existing",
        lambda path: repository,
    )
    monkeypatch.setattr(neb, "neb_symbols", lambda path: ("Pt",))
    proof_path = campaign / "provenance/neb_capabilities.yaml"

    def proof(*args):
        if not proof_path.exists():
            write_atomic_yaml(
                proof_path,
                {"schema_version": 1, "probe": "verified"},
                replace_existing=False,
            )
        return yaml.safe_load(proof_path.read_text())

    monkeypatch.setattr(neb, "check_capabilities", proof)
    result = energy_force_run._hpc_preflight(campaign, config)
    snapshot = yaml.safe_load(
        (campaign / "provenance/runtime_snapshot.yaml").read_text()
    )
    if native:
        assert result["neb_capabilities_sha256"] == file_sha256(proof_path)
        assert snapshot["neb_capabilities_sha256"] == file_sha256(proof_path)
        proof_path.write_text("schema_version: 1\nprobe: changed\n")
        with pytest.raises(RuntimeError, match="runtime identity changed"):
            energy_force_run._hpc_preflight(campaign, config)
    else:
        assert "neb_capabilities_sha256" not in result
        assert "neb_capabilities_sha256" not in snapshot
        assert not proof_path.exists()


# --- worker-only 운용 (controller=False) -------------------------------------------


def test_worker_only_submission_registers_tasks_without_a_controller(
    tmp_path, monkeypatch
) -> None:
    """controller=False는 preflight·task 등록까지만 하고 worker_only 상태를 멱등하게 남긴다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign_with_bundled_configs(tmp_path, config)
    runtime = {
        "qstat_executable": "/bin/true",
        "qsub_executable": "/bin/true",
        "python_executable": "/bin/true",
        "arcas_source_directory": str(tmp_path / "arcas/src"),
        "runtime_snapshot_path": str(campaign / "provenance/runtime_snapshot.yaml"),
        "hpc_config_path": str(campaign / "runtime/hpc.yaml"),
    }
    monkeypatch.setattr(
        energy_force_run,
        "_hpc_preflight",
        lambda campaign_path, root_config: runtime,
    )

    def scheduler_must_not_run(*args, **kwargs):
        raise AssertionError("worker-only submission must not query or submit jobs")

    monkeypatch.setattr(tower_vasp_pbs, "query_pbs_jobs", scheduler_must_not_run)
    monkeypatch.setattr(tower_vasp_pbs, "submit_pbs_job", scheduler_must_not_run)

    for _ in range(2):
        assert (
            energy_force_run.submit_tower_vasp_campaign(campaign, controller=False)
            == campaign
        )
    state = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert state["status"] == "worker_only"
    assert state["controller_job_id"] is None
    assert not tuple((campaign / "launchers").glob("controller-*.pbs"))
    assert (
        TowerVaspFileQueue(
            campaign,
            shard_count=int(config.hpc.worker["queue_state_shard_count"]),
        ).counts()["total"]
        == 1
    )
    # 운용 방식 전환은 resume-campaign만 한다.
    with pytest.raises(RuntimeError, match="resume-campaign to attach"):
        energy_force_run.submit_tower_vasp_campaign(campaign)
    write_atomic_yaml(
        campaign / "submission.yaml",
        {**state, "status": "submitted", "controller_job_id": "1.server"},
        replace_existing=True,
    )
    with pytest.raises(RuntimeError, match="resume-campaign --no-controller"):
        energy_force_run.submit_tower_vasp_campaign(campaign, controller=False)


def _resume_ready_campaign(tmp_path, monkeypatch, config, *, status):
    """만료 claim 하나와 generation 2 준비를 흉내 낸 resume 시험 campaign을 만든다."""

    campaign = _campaign_with_bundled_configs(tmp_path, config)
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
    )
    energy_force_run._register_bundle_tasks(campaign, config)
    reference = queue.claim("dead-worker")
    claim_state = queue._claim_directory(reference.task_id) / "state.yaml"
    state = yaml.safe_load(claim_state.read_text())
    state["heartbeat_epoch_s"] = 0.0
    write_atomic_yaml(claim_state, state, replace_existing=True)
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {"schema_version": 3, "qstat_executable": "/bin/true"},
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "submission.yaml",
        {
            "schema_version": 1,
            "status": status,
            "controller_job_id": "old" if status == "submitted" else None,
        },
        replace_existing=False,
    )
    monkeypatch.setattr(
        energy_force_run,
        "_verified_recovery_checkout",
        lambda _campaign: (
            tmp_path,
            {
                "commit": "2" * 40,
                "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
                "branch": "main",
                "worktree_clean": True,
            },
        ),
    )
    monkeypatch.setattr(
        energy_force_run,
        "load_campaign_runtime_snapshot",
        lambda _campaign, **_kwargs: {"qstat_executable": "/bin/true"},
    )
    generation_runtime = {
        "runtime_snapshot_path": str(
            campaign / "provenance/runtime_generations/generation-0002.yaml"
        ),
        "hpc_config_path": str(
            campaign / "runtime/hpc_config_generations/generation-0002.yaml"
        ),
    }
    monkeypatch.setattr(
        energy_force_run,
        "_create_recovery_runtime_generation",
        lambda *args: (2, config, generation_runtime),
    )
    monkeypatch.setattr(tower_vasp_pbs, "query_pbs_jobs", lambda *a, **k: ())
    return campaign, queue


def test_resume_without_controller_recovers_claim_and_records_worker_only(
    tmp_path, monkeypatch
) -> None:
    """--no-controller resume은 generation 고정·claim 회수만 하고 controller를 내지 않는다."""

    import arcas.workflows.tower_vasp.engine.controller as controller

    config = TowerVaspConfig.from_yaml_paths()
    campaign, queue = _resume_ready_campaign(
        tmp_path, monkeypatch, config, status="submitted"
    )

    def controller_must_not_run(*args, **kwargs):
        raise AssertionError(
            "worker-only resume must not select or submit a controller"
        )

    monkeypatch.setattr(controller, "select_controller_queue", controller_must_not_run)
    monkeypatch.setattr(controller, "_submit_next_controller", controller_must_not_run)

    assert (
        energy_force_run.resume_tower_vasp_campaign(
            campaign,
            config.hpc.source_path,
            expired_claim_action="retry",
            controller=False,
        )
        == campaign
    )
    counts = queue.counts()
    assert (counts["pending"], counts["claimed"]) == (1, 0)
    submission = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert submission["status"] == "worker_only"
    assert submission["controller_job_id"] is None
    assert submission["controller_queue"] is None
    assert submission["latest_runtime_generation"] == 2
    receipt = yaml.safe_load(
        (campaign / submission["latest_resume_receipt"]).read_text()
    )
    assert receipt["status"] == "worker_only"
    assert receipt["recovered_claim_count"] == 1
    assert receipt["controller_queue"] is None
    assert receipt["controller_job_id"] is None
    # submit-worker가 이 receipt로 새 generation의 경로를 찾는다.
    assert receipt["runtime_snapshot"] == (
        "provenance/runtime_generations/generation-0002.yaml"
    )


def test_worker_only_campaign_can_resume_with_a_controller(
    tmp_path, monkeypatch
) -> None:
    """worker-only campaign도 기본 resume으로 controller 운용에 돌아갈 수 있다."""

    import arcas.workflows.tower_vasp.engine.controller as controller

    config = TowerVaspConfig.from_yaml_paths()
    campaign, _queue = _resume_ready_campaign(
        tmp_path, monkeypatch, config, status="worker_only"
    )
    monkeypatch.setattr(
        controller, "select_controller_queue", lambda _jobs, _config: "debug"
    )
    monkeypatch.setattr(
        controller, "_submit_next_controller", lambda *a, **k: "new.server"
    )

    energy_force_run.resume_tower_vasp_campaign(
        campaign,
        config.hpc.source_path,
        expired_claim_action="retry",
    )

    submission = yaml.safe_load((campaign / "submission.yaml").read_text())
    assert submission["status"] == "resumed"
    assert submission["controller_job_id"] == "new.server"
    assert submission["controller_queue"] == "debug"
    receipt = yaml.safe_load(
        (campaign / submission["latest_resume_receipt"]).read_text()
    )
    assert (receipt["status"], receipt["controller_job_id"]) == (
        "submitted",
        "new.server",
    )
