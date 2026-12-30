"""Verifies the cache, convergence, and storage interval of ASE NEB using an analytic potential."""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from arcas.calculations.neb.configuration import NEBConfig, NEBStageConfig
from arcas.calculations.neb.execution import _BatchNEB, execute_neb
from arcas.calculations.neb.validation import prepare_neb_inputs


@pytest.fixture
def inputs():
    config = replace(
        NEBConfig.from_yaml(),
        n_images_total=7,
        idpp_enabled=False,
        stages=(
            NEBStageConfig("ordinary", "ordinary", 0.005, 300, 0.1, 0.2),
            NEBStageConfig("climbing", "climbing", 0.001, 400, 0.1, 0.2),
        ),
    )
    a = Atoms("HHe", positions=[[-1, 0, 0], [3, 3, 3]], cell=[10, 10, 10])
    b = a.copy()
    b.positions[0, 0] = 1
    seed = []
    for t in np.linspace(0, 1, config.n_images_total):
        image = a.copy()
        image.positions[0] = [-1 + 2 * t, 0.3 * np.sin(np.pi * t), 0]
        seed.append(image)

    def evaluator(images):
        p = np.array([i.positions[0] for i in images])
        x = p[:, 0]
        energy = (x * x - 1) ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2
        force = np.zeros((len(images), 2, 3))
        force[:, 0] = -2 * p
        force[:, 0, 0] = -4 * x * (x * x - 1)
        force[:, 1] = 123  # The raw forces of fixed atoms must be stored actually.
        return energy, force, {"actual_batch_size": len(images)}

    return a, b, seed, config, evaluator


def run(inputs, **kwargs):
    a, b, seed, cfg, evaluate = inputs
    return execute_neb(
        a,
        b,
        config=cfg,
        mobility_mask=np.array([True, False]),
        initial_images=seed,
        evaluate_images=evaluate,
        **kwargs,
    )


def test_analytic_barrier_converges_and_every_step_is_emitted(
    inputs, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    snapshots = []
    result = run(inputs, snapshot_callback=snapshots.append)
    assert result.converged, result.metadata_dict()
    assert result.endpoint_status == "checked_converged"
    assert abs(max(result.final_snapshot.energies_eV) - 1) < 1e-5
    for stage in result.stage_results:
        rows = [s for s in snapshots if s.stage_id == stage["stage_id"]]
        assert [s.stage_step for s in rows] == list(range(stage["steps"] + 1))
    assert not list(
        tmp_path.iterdir()
    )  # The computational layer does not create hidden log/traj files.
    assert np.all(result.final_snapshot.raw_forces_eV_A[:, 1] == 123)
    assert np.all(result.final_snapshot.neb_forces_eV_A[1:-1, 1] == 0)
    assert np.isnan(result.final_snapshot.neb_forces_eV_A[[0, -1]]).all()
    assert (
        result.final_images[3].get_potential_energy()
        == result.final_snapshot.energies_eV[3]
    )
    with pytest.raises(ValueError):
        result.final_snapshot.positions_A[0, 0, 0] = 3


def test_sparse_history_independent_of_checkpoint_cadence(inputs):
    a, b, seed, cfg, evaluate = inputs
    cfg = replace(cfg, trajectory_interval_steps=5, checkpoint_interval_steps=3)
    snapshots = []
    result = run((a, b, seed, cfg, evaluate), snapshot_callback=snapshots.append)
    assert result.converged
    assert any(s.checkpoint and not s.metadata["save_trajectory"] for s in snapshots)
    for s in snapshots:
        if s.metadata["save_trajectory"]:
            assert s.stage_step % 5 == 0 or s.event in {"initial", "stage_final"}
        if s.checkpoint:
            assert np.array_equal(s.positions_A, s.checkpoint.band_positions_A)
            assert s.global_step == s.checkpoint.global_step


def test_endpoint_rejection_does_not_start_band(inputs):
    a, b, seed, cfg, evaluate = inputs
    calls = []

    def bad(images):
        calls.append(len(images))
        e, f, m = evaluate(images)
        f[:, 0, 0] = 1
        return e, f, m

    result = run((a, b, seed, cfg, bad))
    assert result.termination_reason == "endpoint_not_converged"
    assert result.final_snapshot is None
    assert result.final_images == ()
    assert calls == [2]


def test_cache_energy_first_partial_updates_and_atomic_failure(inputs):
    a, b, seed, cfg, evaluate = inputs
    images, _ = prepare_neb_inputs(
        a, b, config=cfg, mobility_mask=np.array([True, False]), initial_images=seed
    )
    calls = []
    fail = [False]

    def callback(batch):
        calls.append(len(batch))
        e, f, m = evaluate(batch)
        if fail[0]:
            f[0, 0, 0] = np.nan
        return e, f, m

    band = _BatchNEB(
        images,
        config=cfg,
        mobility_mask=np.array([True, False]),
        evaluator=callback,
        validator=lambda: None,
        climb=True,
    )
    e0 = band.get_potential_energy()
    band.get_forces()
    assert calls == [len(images)]
    images[2].positions[0, 1] += 0.1
    band.get_potential_energy()
    assert calls[-1] == 1
    saved = band.raw_energies.copy()
    fail[0] = True
    images[3].positions[0, 1] += 0.1
    with pytest.raises(ValueError, match="nonfinite"):
        band.get_forces()
    assert np.array_equal(band.raw_energies, saved)
    assert np.isfinite(e0)


def test_nonfinite_midrun_returns_last_complete_band(inputs):
    a, b, seed, cfg, evaluate = inputs
    calls = [0]

    def failing(images):
        calls[0] += 1
        if calls[0] == 5:
            raise RuntimeError("simulated backend failure")
        return evaluate(images)

    result = run((a, b, seed, cfg, failing))
    assert result.execution_status == "failed"
    assert result.numerical_status == "invalid_evaluation"
    assert result.final_snapshot is not None
    assert np.isfinite(result.final_snapshot.energies_eV).all()
    assert result.total_steps == result.final_snapshot.global_step
    assert all(
        np.array_equal(a.positions, p)
        for a, p in zip(result.final_images, result.final_snapshot.positions_A)
    )


def test_ci_residual_includes_climbing_image(inputs):
    a, b, seed, cfg, evaluate = inputs
    seed[3].positions[0] = [0.1, 0, 0]
    images, _ = prepare_neb_inputs(
        a, b, config=cfg, mobility_mask=np.array([True, False]), initial_images=seed
    )
    band = _BatchNEB(
        images,
        config=cfg,
        mobility_mask=np.array([True, False]),
        evaluator=evaluate,
        validator=lambda: None,
        climb=True,
    )
    forces = band.get_forces().reshape((-1, 2, 3))
    ci_force = np.linalg.norm(forces[band.imax - 1, 0])
    assert ci_force > 0.1
    assert np.max(np.linalg.norm(forces[:, 0], axis=-1)) >= ci_force


def test_step_limit_is_not_convergence(inputs):
    a, b, seed, cfg, evaluate = inputs
    cfg = replace(
        cfg, stages=tuple(replace(s, max_steps=1, fmax_eV_A=1e-12) for s in cfg.stages)
    )
    result = run((a, b, seed, cfg, evaluate))
    assert result.execution_status == "completed"
    assert result.numerical_status == "unconverged"
    assert len(result.stage_results) == 2


def test_idpp_outputs_are_not_physical_energies(inputs):
    a, b, seed, cfg, evaluate = inputs
    cfg = replace(
        cfg, idpp_enabled=True, idpp_on_seed=True, idpp=replace(cfg.idpp, max_steps=500)
    )
    snapshots = []
    result = run((a, b, seed, cfg, evaluate), snapshot_callback=snapshots.append)
    idpp = [s for s in snapshots if s.stage_type == "idpp"]
    assert idpp
    assert all(
        s.energies_eV is None
        and s.raw_forces_eV_A is None
        and s.residual_eV_A is None
        and s.checkpoint is None
        for s in idpp
    )
    assert all(s.idpp_objectives is not None for s in idpp)
    assert result.execution_status == "completed"


def test_unsupported_ase_version_fails_before_evaluation(inputs, monkeypatch):
    import ase

    a, b, seed, cfg, evaluate = inputs
    calls = []

    def tracking(images):
        calls.append(len(images))
        return evaluate(images)

    monkeypatch.setattr(ase, "__version__", "unvalidated-test-version")
    result = run((a, b, seed, cfg, tracking))
    assert result.execution_status == "failed"
    assert result.numerical_status == "not_evaluated"
    assert result.failure_stage == "compatibility_check"
    assert not calls


def test_neutral_idpp_does_not_call_physical_calculator_or_modify_inputs(inputs):
    from ase.calculators.calculator import Calculator

    from arcas.calculations.neb.configuration import IDPPConfig
    from arcas.calculations.neb.execution import relax_idpp

    class Forbidden(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, *args, **kwargs):
            raise AssertionError("physical calculator must not be called by IDPP")

    _, _, images, config, _ = inputs
    before = [image.positions.copy() for image in images]
    for image in images:
        image.calc = Forbidden()
    history = []
    result, record = relax_idpp(
        images,
        config=IDPPConfig.from_neb(config),
        callback=lambda band, row: history.append(row),
    )
    assert record["converged"]
    assert [row["steps"] for row in history] == list(range(record["steps"] + 1))
    assert all(
        np.array_equal(image.positions, old) for image, old in zip(images, before)
    )
    assert np.array_equal(result[0].positions, before[0])
    assert np.array_equal(result[-1].positions, before[-1])
    assert all(image.calc is None for image in result)


def test_neutral_idpp_step_limit_remains_unconverged(inputs):
    from arcas.calculations.neb.configuration import IDPPConfig
    from arcas.calculations.neb.execution import relax_idpp

    _, _, images, config, _ = inputs
    settings = replace(IDPPConfig.from_neb(config), max_steps=1, fmax_eV_A=1e-20)
    _, record = relax_idpp(images, config=settings)
    assert not record["converged"]
    assert record["steps"] == 1
    assert record["termination_reason"] == "step_limit"
