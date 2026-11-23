"""실제 ARCAS DAG를 CPU VASP 출력 fixture로 검증한다. VASP/PBS는 실행하지 않는다."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.io import read, write

import arcas.workflows.tower_vasp.neb as neb
from arcas.calculations.vasp.vasp_inputs import build_potcar_snapshot
from arcas.calculations.vasp.vasp_results import VaspProcessResult
from arcas.config.checksums import file_sha256
from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.vasp_neb_repository import BandRepository
from arcas.workflows.tower_vasp.configuration import load_campaign_tower_vasp_config


def _setup(
    tmp_path, monkeypatch, *, ci=True, surface=False, interval=1, validation=None
):
    atoms = Atoms(
        "PtPtPtOOH",
        positions=[
            [0, 0, 1],
            [3, 0, 1],
            [0, 3, 1],
            [0, 0, 3],
            [1.3, 0, 3],
            [1.8, 0, 3.8],
        ],
        cell=[8, 8, 12],
        pbc=True,
    )
    final = atoms.copy()
    final.positions[4:] = [[3, 0, 3], [3.6, 0, 3.7]]
    first = tmp_path / "IS.traj"
    last = tmp_path / "FS.traj"
    write(first, atoms)
    write(last, final)
    manifest = tmp_path / "endpoints.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "candidates": [
                    {
                        "candidate_id": "pt_ooh",
                        "material": "Pt",
                        "initial": str(first),
                        "final": str(last),
                        "initial_sha256": file_sha256(first),
                        "final_sha256": file_sha256(last),
                        "atom_uids": ["m0", "m1", "m2", "oa", "ob", "h"],
                        "adsorbate_indices": [3, 4, 5],
                        "surface_indices": [1],
                        "reaction_policy": {
                            "allowed_breaks": [["oa", "ob"]],
                            "required_bonds": [["ob", "h"]],
                            "fragments": [["oa"], ["ob", "h"]],
                        },
                    }
                ],
            }
        )
    )
    config = tmp_path / "campaign_input.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "calculation_type": "neb",
                "campaign_id": "cpu_neb",
                "source": {"manifest": str(manifest), "elements": ["Pt"]},
                "calculation": {
                    "surface_relaxation": {"enabled": surface},
                    "neb": {
                        "n_images_total": 3,
                        "interpolation": {"method": "linear"},
                        "ordinary": {"max_steps": 20},
                        "climbing": {"enabled": ci, "max_steps": 20},
                    },
                },
                "outputs": {"trajectory_interval_steps": interval},
                **({"validation": validation} if validation else {}),
            }
        )
    )
    monkeypatch.setattr(
        neb,
        "read_clean_arcas_git_identity",
        lambda path: {
            "commit": "a" * 40,
            "remote_url": "test",
            "branch": "test",
            "worktree_clean": True,
        },
    )

    def fake_source(repository, destination, *, expected_commit):
        destination = Path(destination)
        destination.mkdir(parents=True)
        write_atomic_yaml(
            destination.parent / "arcas_source_snapshot.yaml",
            {
                "schema_version": 1,
                "commit": expected_commit,
                "source_tree_sha256": "f" * 64,
                "file_sha256": {},
            },
            replace_existing=False,
        )

    monkeypatch.setattr(neb, "copy_arcas_source_snapshot", fake_source)
    monkeypatch.setattr(neb, "verify_arcas_source_snapshot", lambda path: None)
    root = neb.prepare_neb(config, tmp_path / "prepared")
    (root / "runtime").mkdir(exist_ok=True)
    import shutil

    shutil.copyfile(root / "configs/hpc_template.yaml", root / "runtime/hpc.yaml")
    loaded = load_campaign_tower_vasp_config(root)
    potcar = tmp_path / "potcar"
    for symbol in ["Pt", "O", "H"]:
        folder = potcar / symbol
        folder.mkdir(parents=True)
        (folder / "POTCAR").write_text(f"TITEL = PAW_PBE {symbol} CPU fixture\n")
    snapshot = build_potcar_snapshot(
        ["Pt", "O", "H"], loaded.vasp_protocol, potcar_root=potcar
    )
    write_atomic_yaml(
        root / "provenance/potcar_snapshot.yaml", snapshot, replace_existing=False
    )
    binaries = {
        kind: {"path": "/fake/" + kind, "sha256": "b" * 64}
        for kind in ["standard", "gamma"]
    }
    # snapshot schema 3: queue별 runtime. 기본 nurion_neb.yaml의 enabled queue는 flat 하나다.
    runtime = {
        "schema_version": 3,
        "queues": {
            "flat": {
                "python_executable": "/fake/python",
                "mpi_launcher": "/fake/mpirun",
                "mpi_arguments": ["-np", "{mpi_ranks}", "{vasp_binary}"],
                "shell_prelude": [],
                "vasp_binaries": binaries,
            }
        },
        "potcar_root": str(potcar),
    }
    write_atomic_yaml(
        root / "provenance/runtime_snapshot.yaml", runtime, replace_existing=False
    )
    write_atomic_yaml(
        root / "provenance/neb_capabilities.yaml",
        {
            "schema_version": 2,
            "binaries_by_queue": {
                "flat": {
                    key: {**value, "raw_force_verified": False}
                    for key, value in binaries.items()
                }
            },
        },
        replace_existing=False,
    )
    neb.register_neb(root, loaded)
    return root, loaded


def _outcar(atoms, energies):
    text = " vasp.6.4.3 CPU-fixture\n"
    for step, energy in enumerate(energies, 1):
        text += f"Iteration {step}( 1)\n direct lattice vectors reciprocal lattice vectors\n"
        for vector in atoms.cell.array:
            text += " ".join(map(str, [*vector, 0, 0, 0])) + "\n"
        text += "aborting loop because EDIFF is reached\n POSITION TOTAL-FORCE (eV/Angst)\n ----------\n"
        for position in atoms.positions:
            text += " ".join(map(str, [*position, 0, 0, 0])) + "\n"
        text += f"free energy TOTEN = {energy} eV\n energy without entropy= {energy} energy(sigma->0) = {energy + 0.01}\n"
        text += " FORCES: max atom, RMS     0.010000    0.005000\n"
    return (
        text
        + "reached required accuracy - stopping structural energy minimisation\nGeneral timing and accounting informations for this job:\n"
    )


def _runner(command, directory, **kwargs):
    directory = Path(directory)
    if (directory / "POSCAR").is_file():
        atoms = read(directory / "POSCAR")
        oxygen = np.flatnonzero(atoms.numbers == 8)
        distance = np.linalg.norm(
            atoms.positions[oxygen[0]] - atoms.positions[oxygen[1]]
        )
        energy = (
            1.2
            if "NSW = 0" in (directory / "INCAR").read_text()
            else 0.0
            if distance < 2
            else 0.2
        )
        (directory / "OUTCAR").write_text(_outcar(atoms, [energy]))
    else:
        for path in directory.glob("[0-9][0-9]/POSCAR"):
            index = int(path.parent.name)
            if index in {0, 2}:
                continue
            (path.parent / "OUTCAR").write_text(
                _outcar(read(path), [0.8, 0.9, 1.0, 1.1, 1.2])
            )
        (directory / "vasp.stdout").write_text("")
    kwargs["progress_callback"]()
    return VaspProcessResult(
        0,
        "start",
        "finish",
        0.1,
        str(directory / "vasp.stdout"),
        str(directory / "vasp.stderr"),
    )


def test_cpu_ordinary_to_ci_and_matched_force_pipeline(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome == {"completed": 5, "failed": 0, "cleanup_unproven": 0}
    status = neb.finalize_neb(root)
    assert status["valid_ci_candidates"] == 1 and status["complete"]
    assert status["candidates"][0]["ci_activation_barrier_eV"] == pytest.approx(1.2)
    assert (root / "reports/neb/pt_ooh/ordinary/plots/energy_profile.svg").is_file()
    assert (root / "reports/neb/pt_ooh/climbing/plots/convergence.png").is_file()
    # 수치 상태는 그림 제목이 아니라 sheet 설명에 남긴다(MANUAL Plot [1]).
    assert (
        "ci_valid"
        in (
            root / "reports/neb/pt_ooh/climbing/plots/energy_profile_description.md"
        ).read_text()
    )
    assert sorted(
        {
            row["step"]
            for row in BandRepository(root)
            .read_frames("pt_ooh", "climbing")
            .to_pylist()
        }
    ) == [1, 2, 3, 4, 5]


def test_ordinary_only_never_labels_ci_activation_barrier(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch, ci=False, interval=3)
    assert (
        neb.run_neb_worker(
            root,
            "cpu",
            config,
            runner=_runner,
            execution_provenance={
                "scheduler_job_id": "cpu-job",
                "queue_name": "flat",
                "mpi_ranks": 64,
            },
        )["completed"]
        == 3
    )
    status = neb.finalize_neb(root)
    assert status["candidates"][0]["ci_activation_barrier_eV"] is None
    assert status["candidates"][0]["ordinary_path_height_eV"] == pytest.approx(1.2)
    assert sorted(
        {
            row["step"]
            for row in BandRepository(root)
            .read_frames("pt_ooh", "ordinary")
            .to_pylist()
        }
    ) == [1, 3, 5]


def test_prepare_records_endpoint_displacement_without_warning(tmp_path, monkeypatch):
    # fixture의 FS는 O_b 1.7 Å, H 1.8 Å 이동: 기본 문턱 2.5 Å 아래라 경고 없이 기록만 남는다.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        root, _ = _setup(tmp_path, monkeypatch)
    case = yaml.safe_load((root / "inputs/neb_cases.yaml").read_text())["cases"][0]
    record = case["endpoint_displacement"]
    assert record["exceeds_threshold"] is False
    assert record["warning_threshold_A"] == pytest.approx(2.5)
    assert record["atom_uid"] == "h"
    assert record["maximum_A"] == pytest.approx(np.hypot(3.6 - 1.8, 3.7 - 3.8))


def test_prepare_warns_when_fs_adsorbate_migrates_far(tmp_path, monkeypatch):
    # 문턱을 1.0 Å로 낮추면 같은 FS가 "표면 이동이 섞인 경로"로 경고된다. 준비는 거부되지 않는다.
    with pytest.warns(UserWarning, match="exceeds 1.00 Å"):
        root, _ = _setup(
            tmp_path,
            monkeypatch,
            validation={"maximum_endpoint_mobile_displacement_A": 1.0},
        )
    case = yaml.safe_load((root / "inputs/neb_cases.yaml").read_text())["cases"][0]
    assert case["endpoint_displacement"]["exceeds_threshold"] is True
    assert case["endpoint_displacement"]["warning_threshold_A"] == pytest.approx(1.0)


def test_surface_relaxation_pins_explicit_mask(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch, surface=True)
    case = neb._cases(root)[0]
    assert case["mobility_mask"] == [False, True, False, True, True, True]
    assert read(root / case["initial"]).constraints[0].get_indices().tolist() == [0, 2]


def test_binary_hash_mismatch_stops_before_runner(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)
    path = root / "provenance/neb_capabilities.yaml"
    values = yaml.safe_load(path.read_text())
    values["binaries_by_queue"]["flat"]["gamma"]["sha256"] = "c" * 64
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="binary differs"):
        neb.run_neb_worker(
            root,
            "cpu",
            config,
            runner=lambda *a, **kw: pytest.fail("must not launch"),
            execution_provenance={
                "scheduler_job_id": "cpu-job",
                "queue_name": "flat",
                "mpi_ranks": 64,
            },
        )


def test_forced_stop_without_allocation_proof_retains_claim(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)

    def stopped(*args, **kwargs):
        raise TimeoutError("CPU forced-stop fixture")

    result = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=stopped,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert result["cleanup_unproven"] == 1
    assert neb.TowerVaspFileQueue(root, shard_count=64).counts()["claimed"] == 1


def test_capability_requires_hashed_probe_evidence(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="capability_manifest"):
        neb.check_capabilities(root, config, {})


def test_ordinary_only_reports_reaction_energy_and_energy_convention(
    tmp_path, monkeypatch
):
    root, config = _setup(tmp_path, monkeypatch, ci=False)
    neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    row = neb.finalize_neb(root)["candidates"][0]
    assert row["reaction_energy_eV"] == pytest.approx(0.2)
    assert row["e0_path_height_eV"] == pytest.approx(1.2)
    assert row["energy_convention_difference_eV"] == pytest.approx(0)
    assert row["energy_convention_within_tolerance"] is True


def test_normal_process_invalid_endpoint_is_terminal_not_cleanup_unknown(
    tmp_path, monkeypatch
):
    root, config = _setup(tmp_path, monkeypatch)

    def wrong_endpoint(command, directory, **kwargs):
        result = _runner(command, directory, **kwargs)
        path = Path(directory) / "OUTCAR"
        if path.is_file():
            path.write_text(
                path.read_text().replace("reached required accuracy", "not converged")
            )
        return result

    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=wrong_endpoint,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome == {"completed": 0, "failed": 1, "cleanup_unproven": 0}
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    queue.ready_count()
    status = neb.finalize_neb(root)
    assert status["candidates"][0]["status"] == "calculation_failed"
    assert status["candidates"][0]["ci_activation_barrier_eV"] is None
    assert "convergence" in status["candidates"][0]["reason"]


def test_endpoint_interruption_reuses_checkpoint_without_resetting_nsw(
    tmp_path, monkeypatch
):
    import time

    root, config = _setup(tmp_path, monkeypatch)

    def interrupted(command, directory, **kwargs):
        _runner(command, directory, **kwargs)
        raise TimeoutError("fixture after one evaluated endpoint")

    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=interrupted,
        execution_provenance={
            "scheduler_job_id": "old-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome["cleanup_unproven"] == 1
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    recovered = queue.recover_expired(
        lease_s=1,
        maximum_infrastructure_retries=3,
        now_epoch_s=time.time() + 1000,
        job_dead=lambda record: {"verified_dead": True, "scheduler_job_id": "old-job"},
        recovery_callback=lambda record: neb.recover_neb(root, config, record),
    )
    assert len(recovered) == 1
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "new-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome["completed"] == 5
    maximum = config.neb.band.endpoint_max_steps
    budget = BandRepository(root).budget("pt_ooh", "endpoint_final", maximum=maximum)
    assert budget["consumed"] == 2 and budget["remaining"] == maximum - 2
    assert any(
        f"NSW = {maximum - 1}" in path.read_text()
        for path in root.glob("work/*/*/INCAR")
    )
    assert neb.finalize_neb(root)["valid_ci_candidates"] == 1


def test_deferred_ci_uses_captured_parent_after_original_repository_moves(
    tmp_path, monkeypatch
):
    import shutil

    original, config = _setup(tmp_path, monkeypatch, ci=False)
    neb.run_neb_worker(
        original,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "old-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    queue = neb.TowerVaspFileQueue(original, shard_count=64)
    receipt = queue.receipt("pt_ooh--ordinary")
    values = yaml.safe_load((tmp_path / "campaign_input.yaml").read_text())
    values["campaign_id"] = "deferred_ci"
    values["parent_band"] = {
        "repository": str(original),
        "commit_id": receipt["commit_id"],
        "manifest_sha256": receipt["manifest_sha256"],
    }
    values["calculation"]["neb"]["ordinary"] = {"enabled": False}
    values["calculation"]["neb"]["climbing"] = {"enabled": True, "max_steps": 20}
    path = tmp_path / "deferred.yaml"
    path.write_text(yaml.safe_dump(values))
    root = neb.prepare_neb(path, tmp_path / "deferred")
    (root / "runtime").mkdir(exist_ok=True)
    shutil.copyfile(root / "configs/hpc_template.yaml", root / "runtime/hpc.yaml")
    for name in (
        "runtime_snapshot.yaml",
        "potcar_snapshot.yaml",
        "neb_capabilities.yaml",
    ):
        shutil.copyfile(original / "provenance" / name, root / "provenance" / name)
    # Binary locations/job IDs may change; immutable binary bytes and source commit may not.
    for name in ("runtime_snapshot.yaml", "neb_capabilities.yaml"):
        target = root / "provenance" / name
        data = yaml.safe_load(target.read_text())
        records = (
            data["queues"]["flat"]["vasp_binaries"]
            if name == "runtime_snapshot.yaml"
            else data["binaries_by_queue"]["flat"]
        )
        for record in records.values():
            record["path"] = "/new/site/" + Path(record["path"]).name
        target.write_text(yaml.safe_dump(data))
    original.rename(tmp_path / "retained_original")
    config = load_campaign_tower_vasp_config(root)
    neb.register_neb(root, config)
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "new-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome == {"completed": 3, "failed": 0, "cleanup_unproven": 0}
    status = neb.finalize_neb(root)
    assert status["valid_ci_candidates"] == 1
    imported = BandRepository(root).read(
        neb.TowerVaspFileQueue(root, shard_count=64).receipt("pt_ooh--ordinary_parent")[
            "commit_id"
        ]
    )
    for commit in imported["snapshot"]["endpoint_refs"]:
        assert BandRepository(root).read(commit)["snapshot"]["stage_kind"] == "endpoint"


def test_endpoint_warm_start_rejects_changed_binary_bytes(tmp_path, monkeypatch):
    import time

    root, config = _setup(tmp_path, monkeypatch)

    def interrupted(command, directory, **kwargs):
        _runner(command, directory, **kwargs)
        raise TimeoutError("fixture")

    neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=interrupted,
        execution_provenance={
            "scheduler_job_id": "old-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    queue.recover_expired(
        lease_s=1,
        maximum_infrastructure_retries=3,
        now_epoch_s=time.time() + 1000,
        job_dead=lambda record: {"verified_dead": True, "scheduler_job_id": "old-job"},
        recovery_callback=lambda record: neb.recover_neb(root, config, record),
    )
    for name in ("runtime_snapshot.yaml", "neb_capabilities.yaml"):
        path = root / "provenance" / name
        data = yaml.safe_load(path.read_text())
        records = (
            data["queues"]["flat"]["vasp_binaries"]
            if name == "runtime_snapshot.yaml"
            else data["binaries_by_queue"]["flat"]
        )
        records["gamma"]["sha256"] = "f" * 64
        path.write_text(yaml.safe_dump(data))
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=lambda *a, **kw: pytest.fail("must not launch"),
        execution_provenance={
            "scheduler_job_id": "new-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome["failed"] == 1 and outcome["cleanup_unproven"] == 0
    assert "binary/source changed" in neb.finalize_neb(root)["candidates"][0]["reason"]


def test_unregistered_native_campaign_is_not_complete(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    for task in (
        neb.VaspValidationRepository.open_existing(root).read_tasks().to_pylist()
    ):
        state = queue.task_state(task["task_id"])
        assert state["status"] == "pending"
    # A copied manifest with no registered queue cannot be announced as completed.
    for path in (queue.queue_directory / "pending").rglob("*.yaml"):
        path.unlink()
    assert neb.finalize_neb(root)["complete"] is False


def test_ase_band_trajectories_preserve_evaluations_and_uids(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch, interval=3)
    neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    paths = list(root.glob("work/*/*/trajectory/band_final.traj"))
    assert len(paths) == 2
    for path in paths:
        final = read(path, index=":")
        history = read(path.with_name("band_history.traj"), index=":")
        initial = read(path.with_name("band_initial.traj"), index=":")
        assert len(final) == 3 and len(history) == 9 and len(initial) == 3
        assert sorted({frame.info["band_step"] for frame in history}) == [1, 3, 5]
        assert all(
            frame.info["atom_uids"] == neb._cases(root)[0]["atom_uids"]
            for frame in final
        )
        assert final[1].get_potential_energy() == pytest.approx(1.2)
        assert final[1].get_forces(apply_constraint=False).shape == (6, 3)
        assert initial[1].calc is None
        assert initial[1].info["evaluation_status"] == "geometry_only"


def test_native_bundle_round_trip_has_full_source_provenance(tmp_path, monkeypatch):
    from arcas.workflows.tower_vasp.bundle import (
        create_tower_vasp_bundle,
        extract_tower_vasp_bundle,
        verify_tower_vasp_bundle,
    )

    root, config = _setup(tmp_path, monkeypatch)
    bundle = create_tower_vasp_bundle(root, tmp_path / "native.tgz", config)
    destination = tmp_path / "extract"
    destination.mkdir()
    extracted = extract_tower_vasp_bundle(bundle, destination)
    verify_tower_vasp_bundle(extracted)
    manifest = yaml.safe_load((extracted / "manifest.yaml").read_text())
    assert manifest["arcas_source"]["source_tree_sha256"] == "f" * 64
    assert manifest["arcas_source"]["worktree_clean"] is True
    assert manifest["task_count"] == 5
    assert not any(path.name == "POTCAR" for path in extracted.rglob("*"))


def test_plot_failure_keeps_accepted_band_and_collect_repairs_outputs(
    tmp_path, monkeypatch
):
    root, config = _setup(tmp_path, monkeypatch)
    exporter = neb.export_report

    def unavailable(*args, **kwargs):
        raise OSError("fixture plot filesystem unavailable")

    monkeypatch.setattr(neb, "export_report", unavailable)
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=_runner,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome == {"completed": 5, "failed": 0, "cleanup_unproven": 0}
    assert neb.finalize_neb(root)["valid_ci_candidates"] == 1
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    before = queue.receipt("pt_ooh--force_validation")["commit_id"]
    paths = list((root / "reports/neb/output_status").glob("*.yaml"))
    assert paths and all(
        yaml.safe_load(path.read_text())["status"] == "output_failed" for path in paths
    )
    monkeypatch.setattr(neb, "export_report", exporter)
    assert neb.collect_neb(root)["valid_ci_candidates"] == 1
    assert queue.receipt("pt_ooh--force_validation")["commit_id"] == before
    assert (root / "reports/neb/pt_ooh/climbing/plots/energy_profile.svg").is_file()
    assert any(
        yaml.safe_load(path.read_text())["status"] == "complete" for path in paths
    )


def test_short_worker_walltime_does_not_claim_or_launch(tmp_path, monkeypatch):
    import time

    root, config = _setup(tmp_path, monkeypatch)
    outcome = neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=lambda *a, **kw: pytest.fail("insufficient walltime must not launch"),
        worker_deadline_epoch_s=time.time()
        + config.hpc.worker["minimum_remaining_walltime_s"]
        - 1,
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome == {"completed": 0, "failed": 0, "cleanup_unproven": 0}
    assert neb.TowerVaspFileQueue(root, shard_count=64).counts()["claimed"] == 0


def test_prelaunch_deadline_is_retryable_infrastructure_not_scientific_failure(
    tmp_path, monkeypatch
):
    root, config = _setup(tmp_path, monkeypatch)

    def deadline(*args, **kwargs):
        raise TimeoutError("worker deadline reserve reached before launch")

    monkeypatch.setattr(neb, "_run_task", deadline)
    neb.run_neb_worker(
        root,
        "cpu",
        config,
        runner=lambda *a, **kw: pytest.fail("must not launch"),
        execution_provenance={
            "scheduler_job_id": "cpu-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    assert queue.counts()["failed"] == 0 and queue.counts()["pending"] == 5
    states = [
        queue.task_state(row["task_id"])
        for row in neb.VaspValidationRepository.open_existing(root)
        .read_tasks()
        .to_pylist()
    ]
    retry = next(row for row in states if row.get("failure_category"))
    assert retry["failure_category"] == "infrastructure" and retry["retryable"] is True
    assert retry["reference"]["calculation_failure_count"] == 0


def test_direct_worker_rechecks_source_snapshot_before_claim(tmp_path, monkeypatch):
    root, config = _setup(tmp_path, monkeypatch)

    def changed(path):
        raise RuntimeError("source snapshot changed")

    monkeypatch.setattr(neb, "verify_arcas_source_snapshot", changed)
    with pytest.raises(RuntimeError, match="snapshot changed"):
        neb.run_neb_worker(
            root,
            "cpu",
            config,
            runner=lambda *a, **kw: pytest.fail("must not launch"),
            execution_provenance={
                "scheduler_job_id": "cpu-job",
                "queue_name": "flat",
                "mpi_ranks": 64,
            },
        )
    assert neb.TowerVaspFileQueue(root, shard_count=64).counts()["claimed"] == 0


def test_printed_fixed_coordinates_keep_original_raw_positions_and_exact_constraints(
    tmp_path, monkeypatch
):
    from arcas.calculations.vasp.vasp_results import IonicFrame

    root, config = _setup(tmp_path, monkeypatch)
    case = neb._cases(root)[0]
    reference = read(root / case["initial"])
    reference.positions[0, 0] = 1.23456789
    raw = reference.positions.copy()
    raw[0, 0] = 1.23457
    raw[3, 2] = 3.12346
    frame = IonicFrame(
        1,
        0.0,
        0.01,
        tuple(map(tuple, raw)),
        tuple(map(tuple, np.zeros_like(raw))),
        True,
        "raw",
        "a" * 64,
        tuple(map(tuple, reference.cell.array)),
    )
    restored = neb._native_frame(frame, case, reference, config)
    assert restored.positions[0][0] == reference.positions[0, 0]
    assert restored.native_positions[0][0] == 1.23457
    assert restored.positions[3][2] == 3.12346
    order = list(reversed(range(len(reference))))
    assert (
        neb._restore(neb._sorted(restored, order), order).native_positions
        == restored.native_positions
    )
    raw[0, 0] += 0.001
    with pytest.raises(ValueError, match="moved fixed atoms"):
        neb._native_frame(
            neb.replace(frame, positions=tuple(map(tuple, raw))),
            case,
            reference,
            config,
        )


def test_band_stalled_before_any_step_is_retryable_with_zero_consumption(
    tmp_path, monkeypatch
):
    """worker가 직접 끊은 정체(출력 없음)는 소비 0으로 확정되어 재시도가 막히지 않는다."""
    from arcas.calculations.vasp.vasp_runner import VaspProgressStalled

    root, config = _setup(tmp_path, monkeypatch)
    launched = []

    def stalled(command, directory, **kwargs):
        directory = Path(directory)
        if (directory / "POSCAR").is_file():
            return _runner(command, directory, **kwargs)
        launched.append(directory)
        (directory / "vasp.stdout").write_text("")
        raise VaspProgressStalled("VASP wrote no output for progress_stall_timeout_s=1")

    outcome = neb.run_neb_worker(
        root,
        "w1",
        config,
        runner=stalled,
        execution_provenance={
            "scheduler_job_id": "job-1",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
        cleanup_check=lambda execution: {
            "scheduler_job_id": execution["scheduler_job_id"],
            "ranks_gone": True,
            "scope": neb.scheduler_for(config).mpi_cleanup_scope(),
        },
    )
    assert launched and outcome["completed"] == 2
    budget = BandRepository(root).budget("pt_ooh", "ordinary", maximum=20)
    assert budget["blocked"] is False and budget["consumed"] == 0
    attempt = next(iter(budget["attempts"].values()))
    assert attempt["evidence"]["consumption_source"] == "observed_native_steps"
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    assert queue.counts()["failed"] == 0
    state = queue.task_state("pt_ooh--ordinary")
    assert state["status"] == "pending"
    assert state["reference"]["infrastructure_retry_count"] == 1


def test_whole_band_restart_keeps_checkpoint_coordinates_and_total_nsw(
    tmp_path, monkeypatch
):
    import time

    root, config = _setup(tmp_path, monkeypatch)

    def interrupted(command, directory, **kwargs):
        directory = Path(directory)
        if (directory / "POSCAR").is_file():
            return _runner(command, directory, **kwargs)
        for path in directory.glob("[0-9][0-9]/POSCAR"):
            if int(path.parent.name) in {0, 2}:
                continue
            atoms = read(path)
            atoms.positions[atoms.numbers == 8, 2] += 0.2
            (path.parent / "OUTCAR").write_text(
                _outcar(atoms, [0.8 + i * 0.01 for i in range(12)])
            )
        (directory / "vasp.stdout").write_text("")
        kwargs["progress_callback"]()
        raise TimeoutError("band interrupted after 12 evaluated steps")

    outcome = neb.run_neb_worker(
        root,
        "old",
        config,
        runner=interrupted,
        execution_provenance={
            "scheduler_job_id": "old-job",
            "queue_name": "flat",
            "mpi_ranks": 64,
        },
    )
    assert outcome["completed"] == 2 and outcome["cleanup_unproven"] == 1
    queue = neb.TowerVaspFileQueue(root, shard_count=64)
    recovered = queue.recover_expired(
        lease_s=1,
        maximum_infrastructure_retries=3,
        now_epoch_s=time.time() + 1000,
        job_dead=lambda row: {"verified_dead": True, "scheduler_job_id": "old-job"},
        recovery_callback=lambda row: neb.recover_neb(root, config, row),
    )
    assert len(recovered) == 1
    checked = []

    def resumed(command, directory, **kwargs):
        directory = Path(directory)
        if (directory / "01/POSCAR").exists() and "LCLIMB = .FALSE." in (
            directory / "INCAR"
        ).read_text():
            assert "NSW = 8" in (directory / "INCAR").read_text()
            atoms = read(directory / "01/POSCAR")
            assert np.allclose(atoms.positions[atoms.numbers == 8, 2], 3.2)
            checked.append(True)
        return _runner(command, directory, **kwargs)

    assert (
        neb.run_neb_worker(
            root,
            "new",
            config,
            runner=resumed,
            execution_provenance={
                "scheduler_job_id": "new-job",
                "queue_name": "flat",
                "mpi_ranks": 64,
            },
        )["completed"]
        == 3
    )
    assert (
        checked
        and BandRepository(root).budget("pt_ooh", "ordinary", maximum=20)["consumed"]
        == 17
    )
    assert neb.finalize_neb(root)["valid_ci_candidates"] == 1
