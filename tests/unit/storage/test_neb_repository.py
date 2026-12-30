"""Verifies transaction storage and restart agreements with a small CPU bandwidth."""

from dataclasses import replace

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read

from arcas.calculations.neb.results import NEBCheckpoint, NEBSnapshot
from arcas.storage.neb_repository import NEBRunRepository


@pytest.fixture
def repository(tmp_path):
    repo = NEBRunRepository(tmp_path / "neb")
    with repo.calculation_lock("path"):
        _, run = repo.allocate_run("path", physics_signature="physics")
    return repo, run


def band(step=0, *, stage_id="ordinary", idpp=False, checkpoint=False, history=True):
    positions = np.array(
        [
            [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.2 + step * 0.01, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    force = np.arange(18, dtype=float).reshape(3, 2, 3) / 100
    projected = np.ones_like(force)
    projected[[0, -1]] = np.nan
    cp = (
        NEBCheckpoint(
            band_positions_A=positions,
            cell_A=np.eye(3) * 10,
            pbc=[False] * 3,
            numbers=[1, 1],
            mobility_mask=[False, True],
            stage_index=0,
            stage_id=stage_id,
            stage_step=step,
            global_step=step,
            velocity=np.zeros(6),
            dt=0.05,
            physics_signature="physics",
            ase_version="test",
        )
        if checkpoint
        else None
    )
    return NEBSnapshot(
        stage_id=stage_id,
        stage_type="idpp" if idpp else "ordinary",
        stage_step=step,
        global_step=step,
        positions_A=positions,
        cell_A=np.eye(3) * 10,
        pbc=[False] * 3,
        numbers=[1, 1],
        mobility_mask=[False, True],
        energies_eV=None if idpp else np.array([0.0, 1.0, -0.2]),
        raw_forces_eV_A=None if idpp else force,
        neb_forces_eV_A=None if idpp else projected,
        residual_eV_A=None if idpp else 0.1,
        idpp_objectives=np.array([0.0, 0.5, 0.0]) if idpp else None,
        idpp_gradients=force if idpp else None,
        checkpoint=cp,
        metadata={"save_trajectory": history},
    )


def test_run_registry_requires_calculation_lock_and_preserves_signature(tmp_path):
    repo = NEBRunRepository(tmp_path)
    with pytest.raises(RuntimeError, match="calculation_lock"):
        repo.allocate_run("path", physics_signature="p")
    with repo.calculation_lock("path"):
        n1, run1 = repo.allocate_run("path", physics_signature="p")
        n2, run2 = repo.allocate_run("path", physics_signature="p")
        assert (n1, n2) == (1, 2)
        assert run1 != run2
        with pytest.raises(ValueError, match="signature"):
            repo.allocate_run("path", physics_signature="changed")
        with pytest.raises(RuntimeError, match="already active"):
            with NEBRunRepository(tmp_path).calculation_lock("path"):
                pytest.fail("second writer acquired calculation lock")


def test_input_identity_and_constraints_are_preserved(repository):
    repo, run = repository
    atoms = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]], cell=np.eye(3) * 10)
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.set_array("atom_uid", np.array(["slab", "adsorbate"]))
    identity = repo.allocate_input_id(atoms)
    assert repo.allocate_input_id(atoms.copy()) == identity
    changed = atoms.copy()
    changed.set_constraint()
    with pytest.raises(ValueError, match="different content"):
        repo.allocate_input_id(changed, identity)
    repo.write_inputs(
        run,
        original_initial=atoms,
        original_final=atoms,
        prepared_initial=atoms,
        prepared_final=atoms,
        initial_images=[atoms, atoms, atoms],
    )
    restored = repo.read_inputs(run)
    assert restored["prepared_initial"].constraints[0].get_indices().tolist() == [0]
    assert restored["prepared_initial"].arrays["atom_uid"].tolist() == [
        "slab",
        "adsorbate",
    ]
    assert len(restored["initial_images"]) == 3
    repo.write_input_manifest(run, {"prepared_id": identity})
    assert repo.read_input_manifest(run) == {"prepared_id": identity}
    with pytest.raises(FileExistsError):
        repo.write_input_manifest(run, {"prepared_id": "other"})


def test_snapshot_roundtrip_and_boundary_idempotence(repository):
    repo, run = repository
    initial = band()
    path = repo.write_snapshot(run, initial)
    assert repo.write_snapshot(run, replace(initial, event="stage_final")) == path
    snapshots = list(repo.iter_snapshots(run))
    assert len(snapshots) == 1
    np.testing.assert_array_equal(snapshots[0].positions_A, initial.positions_A)
    np.testing.assert_array_equal(snapshots[0].raw_forces_eV_A, initial.raw_forces_eV_A)
    assert np.isnan(snapshots[0].neb_forces_eV_A[[0, -1]]).all()
    with pytest.raises(ValueError, match="different band"):
        repo.write_snapshot(run, replace(initial, energies_eV=[0.0, 2.0, 0.0]))


def test_orphan_data_is_invisible_and_hash_corruption_is_rejected(repository):
    repo, run = repository
    (run / "bands" / "part-orphan.parquet").write_bytes(b"unfinished")
    assert list(repo.iter_snapshots(run)) == []
    manifest = repo.write_snapshot(run, band())
    content = yaml.safe_load(manifest.read_text())
    data = (manifest.parent / content["data"]["path"]).resolve()
    data.write_bytes(data.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        list(repo.iter_snapshots(run))


def test_checkpoint_preserves_state_and_rejects_mixed_generation(repository):
    repo, run = repository
    snapshot = band(checkpoint=True)
    repo.write_snapshot(run, snapshot)
    cp = repo.read_checkpoint(run, expected_signature="physics")
    np.testing.assert_array_equal(cp.velocity, snapshot.checkpoint.velocity)
    assert cp.dt == 0.05 and cp.stage_step == 0
    with pytest.raises(ValueError, match="no valid compatible"):
        repo.read_checkpoint(run, expected_signature="other")
    with pytest.raises(ValueError, match="different generations"):
        repo.write_checkpoint(
            run, replace(cp, band_positions_A=cp.band_positions_A + 0.1)
        )


def test_corrupt_latest_checkpoint_falls_back_with_audit(repository):
    repo, run = repository
    repo.write_snapshot(run, band(0, checkpoint=True))
    repo.write_snapshot(run, band(1, checkpoint=True))
    latest = repo.read_checkpoint(run)
    assert latest.global_step == 1
    manifest = next(
        path
        for path in (run / "checkpoints").glob("*/commit.yaml")
        if yaml.safe_load(path.read_text())["global_step"] == 1
    )
    data = manifest.parent / "state.npz"
    data.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        repo.read_checkpoint(manifest)
    assert repo.read_checkpoint(run).global_step == 0
    events = [
        yaml.safe_load(path.read_text()) for path in (run / "events").glob("*.yaml")
    ]
    assert any(
        event.get("kind") == "checkpoint_recovery" and event["skipped"]
        for event in events
    )


def test_checkpoint_only_band_does_not_override_history_interval(repository):
    repo, run = repository
    snapshot = band(1, checkpoint=True, history=False)
    repo.write_snapshot(run, snapshot)
    assert list(repo.iter_snapshots(run)) == []
    assert len(list(repo.iter_snapshots(run, include_checkpoint_only=True))) == 1
    assert repo.read_checkpoint(run).global_step == 1
    # If the same step occurs at stage termination, it is promoted to essential history without
    # separately copying the band.
    repo.write_snapshot(
        run, replace(snapshot, event="stage_final", metadata={"save_trajectory": True})
    )
    assert len(list(repo.iter_snapshots(run))) == 1


def test_trajectories_keep_physical_forces_and_idpp_has_no_energy(repository):
    repo, run = repository
    repo.write_snapshot(run, band(stage_id="idpp", idpp=True))
    physical = band(1)
    repo.write_snapshot(run, physical)
    repo.write_result(
        run,
        {"execution_status": "completed", "numerical_status": "unconverged"},
        {"nominal_forward_path_height_eV": None},
    )
    paths = repo.export_trajectories(run)
    final = read(paths["final_band"], ":")
    assert len(final) == 3
    assert final[1].get_potential_energy() == 1.0
    np.testing.assert_array_equal(
        final[1].get_forces(apply_constraint=False), physical.raw_forces_eV_A[1]
    )
    assert final[1].info["numerical_status"] == "unconverged"
    assert final[1].constraints[0].get_indices().tolist() == [0]
    artificial = read(paths["idpp"], ":")
    assert artificial[1].calc is None
    assert not artificial[1].info["physical_evaluation"]


def test_terminal_result_immutable_but_output_status_can_recover(repository):
    repo, run = repository
    repo.write_result(run, {"execution_status": "completed"}, None)
    with pytest.raises(FileExistsError):
        repo.write_result(run, {"execution_status": "failed"}, None)
    repo.write_output_status(run, {"plot": "failed"})
    path = repo.write_output_status(run, {"plot": "completed"})
    assert yaml.safe_load(path.read_text()) == {"plot": "completed"}


def test_stage_final_checkpoint_at_same_step_wins_without_duplicate_band(repository):
    repo, run = repository
    snapshot = band(2, checkpoint=True)
    repo.write_snapshot(run, snapshot)
    finished = replace(
        snapshot,
        event="stage_final",
        checkpoint=replace(
            snapshot.checkpoint,
            stage_complete=True,
            metadata={"completed_stages": ["ordinary"]},
        ),
    )
    repo.write_snapshot(run, finished)
    assert len(list(repo.iter_snapshots(run))) == 1
    assert len(list((run / "checkpoints").glob("*/commit.yaml"))) == 2
    selected = repo.read_checkpoint(run)
    assert selected.stage_complete
    assert selected.metadata == {"completed_stages": ["ordinary"]}
    assert selected.global_step == 2


def test_stage_order_at_same_global_step_uses_configured_index(repository):
    repo, run = repository
    ordinary = replace(band(2, stage_id="z-ordinary"), metadata={"stage_index": 0})
    climbing = replace(
        band(0, stage_id="a-climbing"), global_step=2, metadata={"stage_index": 1}
    )
    repo.write_snapshot(run, ordinary)
    repo.write_snapshot(run, climbing)
    assert [snapshot.stage_id for snapshot in repo.iter_snapshots(run)] == [
        "z-ordinary",
        "a-climbing",
    ]
    exported = repo.export_trajectories(run)
    assert read(exported["final_band"], 0).info["stage_id"] == "a-climbing"


def test_real_engine_zero_step_stage_boundaries_roundtrip(tmp_path):
    from arcas.calculations.neb.configuration import NEBConfig
    from arcas.calculations.neb.execution import execute_neb
    from arcas.calculations.neb.validation import physics_signature, prepare_neb_inputs

    config = replace(NEBConfig.from_yaml(), n_images_total=3, idpp_enabled=False)
    initial = Atoms("H", positions=[[-1.0, 0.0, 0.0]], cell=np.eye(3) * 10)
    final = initial.copy()
    final.positions[0, 0] = 1.0
    mask = np.array([True])
    images, metadata = prepare_neb_inputs(
        initial, final, config=config, mobility_mask=mask
    )
    signature = physics_signature(
        images,
        config=config,
        mobility_mask=mask,
        provenance={},
        input_metadata=metadata,
    )

    def evaluate(images):
        energies, forces = [], []
        for atoms in images:
            x = atoms.positions[0, 0]
            energies.append((x * x - 1.0) ** 2)
            force = np.zeros((1, 3))
            force[0, 0] = -4 * x * (x * x - 1.0)
            forces.append(force)
        return np.array(energies), np.array(forces), {}

    repo = NEBRunRepository(tmp_path)
    with repo.calculation_lock("analytic"):
        _, run = repo.allocate_run("analytic", physics_signature=signature)
        result = execute_neb(
            initial,
            final,
            config=config,
            mobility_mask=mask,
            evaluate_images=evaluate,
            snapshot_callback=lambda snapshot: repo.write_snapshot(run, snapshot),
        )
    assert result.converged, result.termination_reason
    snapshots = list(repo.iter_snapshots(run))
    assert [item.stage_id for item in snapshots] == [
        stage.stage_id for stage in config.stages
    ]
    assert all(item.stage_step == 0 for item in snapshots)
    cp = repo.read_checkpoint(run, expected_signature=signature)
    assert cp.stage_complete and cp.stage_id == config.stages[-1].stage_id
    assert len(cp.metadata["stage_results"]) == len(config.stages)
    exported = repo.export_trajectories(run)
    assert read(exported["final_band"], 1).get_potential_energy() == 1.0


def test_corrupt_latest_band_manifest_invalidates_linked_checkpoint(repository):
    repo, run = repository
    repo.write_snapshot(run, band(0, checkpoint=True))
    newest_band = repo.write_snapshot(run, band(1, checkpoint=True))
    newest_checkpoint = next(
        path
        for path in (run / "checkpoints").glob("*/commit.yaml")
        if yaml.safe_load(path.read_text())["global_step"] == 1
    )
    document = yaml.safe_load(newest_band.read_text())
    document["global_step"] = 999
    newest_band.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="counters"):
        list(repo.iter_snapshots(run))
    with pytest.raises(ValueError, match="checksum"):
        repo.read_checkpoint(newest_checkpoint)
    assert repo.read_checkpoint(run).global_step == 0


def test_checkpoint_cannot_link_another_valid_band_generation(repository):
    from arcas.config.checksums import file_sha256

    repo, run = repository
    old_band = repo.write_snapshot(run, band(0, checkpoint=True))
    repo.write_snapshot(run, band(1, checkpoint=True))
    newest_checkpoint = next(
        path
        for path in (run / "checkpoints").glob("*/commit.yaml")
        if yaml.safe_load(path.read_text())["global_step"] == 1
    )
    document = yaml.safe_load(newest_checkpoint.read_text())
    document["band"] = {
        "path": "../../commits/" + old_band.name,
        "sha256": file_sha256(old_band),
    }
    newest_checkpoint.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="generation"):
        repo.read_checkpoint(newest_checkpoint)
    assert repo.read_checkpoint(run).global_step == 0


def test_run_paths_and_stage_names_cannot_escape(repository, tmp_path):
    repo, run = repository
    outside = tmp_path / "outside"
    outside.mkdir()
    for invalid in (outside, repo.root / "runs", run / "inputs", run / ".." / ".."):
        with pytest.raises(ValueError, match="run directory"):
            repo.write_input_manifest(invalid, {"bad": True})
    with pytest.raises(ValueError, match="unsupported filename"):
        repo.write_snapshot(run, replace(band(), stage_id="../escape"))
    assert not (outside / "input_manifest.yaml").exists()


def test_manifest_data_reference_cannot_escape_even_with_valid_hash(
    repository, tmp_path
):
    from arcas.config.checksums import file_sha256

    repo, run = repository
    manifest = repo.write_snapshot(run, band())
    document = yaml.safe_load(manifest.read_text())
    original = (manifest.parent / document["data"]["path"]).resolve()
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(original.read_bytes())
    document["data"] = {"path": str(outside), "sha256": file_sha256(outside)}
    manifest.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="escapes run"):
        list(repo.iter_snapshots(run))


def test_symlinked_run_cannot_escape_repository(repository, tmp_path):
    repo, run = repository
    outside = tmp_path / "outside"
    outside.mkdir()
    link = repo.root / "runs" / "escaped"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="run directory"):
        repo.write_result(link, {"execution_status": "failed"})
    assert not (outside / "result.yaml").exists()


@pytest.mark.parametrize("field", ["energies_eV", "raw_forces_eV_A"])
def test_checkpoint_physical_reference_mismatch_rejected_even_with_valid_hash(
    repository, field
):
    import json

    from arcas.config.checksums import file_sha256, text_sha256

    repo, run = repository
    snapshot = band(checkpoint=True)
    checkpoint = replace(
        snapshot.checkpoint,
        energies_eV=snapshot.energies_eV,
        raw_forces_eV_A=snapshot.raw_forces_eV_A,
    )
    repo.write_snapshot(run, replace(snapshot, checkpoint=checkpoint))
    with pytest.raises(ValueError, match="physical reference"):
        repo.write_checkpoint(
            run, replace(checkpoint, **{field: getattr(checkpoint, field) + 1.0})
        )
    manifest = next((run / "checkpoints").glob("*/commit.yaml"))
    data_path = manifest.parent / "state.npz"
    with np.load(data_path, allow_pickle=False) as payload:
        arrays = {name: payload[name].copy() for name in payload.files}
    arrays[field] += 1.0
    np.savez(data_path, **arrays)
    document = yaml.safe_load(manifest.read_text())
    document["data"]["sha256"] = file_sha256(data_path)
    document["content_sha256"] = text_sha256(
        json.dumps(
            {
                "metadata": document["state"],
                "arrays": {name: value.tolist() for name, value in arrays.items()},
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    manifest.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="physical reference"):
        repo.read_checkpoint(manifest)


def test_idpp_checkpoint_physical_references_are_not_artificial_objectives(repository):
    repo, run = repository
    artificial = band(stage_id="idpp", idpp=True, checkpoint=True)
    physical = band()
    checkpoint = replace(
        artificial.checkpoint,
        energies_eV=physical.energies_eV,
        raw_forces_eV_A=physical.raw_forces_eV_A,
    )
    repo.write_snapshot(run, replace(artificial, checkpoint=checkpoint))
    restored = repo.read_checkpoint(run)
    np.testing.assert_array_equal(restored.energies_eV, physical.energies_eV)
    assert not np.array_equal(restored.energies_eV, artificial.idpp_objectives)
