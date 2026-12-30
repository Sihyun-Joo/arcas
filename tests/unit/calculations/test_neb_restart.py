"""Compares the coordinates, velocities, and remaining budget of MDMin after termination with
actual CPU execution.
"""

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from arcas.calculations.neb.configuration import NEBConfig, NEBStageConfig
from arcas.calculations.neb.execution import execute_neb
from arcas.calculations.neb.results import NEBCheckpoint


def setup_run():
    cfg = replace(
        NEBConfig.from_yaml(),
        n_images_total=5,
        idpp_enabled=False,
        checkpoint_interval_steps=1,
        stages=(
            NEBStageConfig("ordinary", "ordinary", 0.002, 200, 0.1, 0.2),
            NEBStageConfig("climbing", "climbing", 0.001, 200, 0.1, 0.2),
        ),
    )
    a = Atoms("H", positions=[[-1, 0, 0]], cell=[8, 8, 8])
    b = a.copy()
    b.positions[0, 0] = 1
    seed = [a.copy() for _ in range(5)]
    for i, image in enumerate(seed):
        image.positions[0] = [-1 + i / 2, (i % 2) * 0.2, 0]

    def evaluate(images):
        p = np.array([image.positions for image in images])
        x = p[:, :, 0]
        e = ((x * x - 1) ** 2 + 2 * p[:, :, 1] ** 2).sum(axis=1)
        f = np.zeros_like(p)
        f[:, :, 0] = -4 * x * (x * x - 1)
        f[:, :, 1] = -4 * p[:, :, 1]
        return e, f, {}

    def run(**kwargs):
        return execute_neb(
            a,
            b,
            config=cfg,
            mobility_mask=np.array([True]),
            initial_images=seed,
            evaluate_images=evaluate,
            **kwargs,
        )

    return cfg, a, b, seed, evaluate, run


@pytest.mark.parametrize("interrupt_at", [0, 4, 9])
def test_exact_continuation_matches_uninterrupted_cpu(interrupt_at):
    cfg, a, b, seed, evaluate, run = setup_run()
    reference = run()
    captured = []

    def interrupt(s):
        captured.append(s)
        if s.global_step == interrupt_at and s.stage_type == "ordinary":
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=interrupt)
    assert partial.execution_status == "interrupted"
    checkpoint = partial.checkpoint
    assert checkpoint is not None
    restored = NEBCheckpoint.from_dict(checkpoint.to_dict())
    continued = run(resume_state=restored)
    assert continued.converged, continued.metadata_dict()
    assert continued.total_steps == reference.total_steps
    np.testing.assert_array_equal(
        continued.final_snapshot.positions_A, reference.final_snapshot.positions_A
    )
    np.testing.assert_array_equal(
        continued.final_snapshot.energies_eV, reference.final_snapshot.energies_eV
    )


def test_completed_stage_not_optimized_again():
    *_, run = setup_run()

    def stop_boundary(s):
        if s.stage_type == "ordinary" and s.event == "stage_final":
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=stop_boundary)
    assert partial.checkpoint.stage_complete
    snapshots = []
    continued = run(resume_state=partial.checkpoint, snapshot_callback=snapshots.append)
    assert continued.converged
    assert all(s.stage_type != "ordinary" for s in snapshots)
    assert len(continued.stage_results) == 2


@pytest.mark.parametrize(
    "field, value",
    [
        ("physics_signature", "wrong"),
        ("ase_version", "wrong"),
        ("dt", 0.5),
        ("stage_step", 99999),
    ],
)
def test_incompatible_checkpoint_rejected(field, value):
    *_, run = setup_run()

    def interrupt(s):
        if s.stage_step == 3:
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=interrupt)
    bad = replace(partial.checkpoint, **{field: value})
    result = run(resume_state=bad)
    assert result.execution_status == "failed"
    assert result.numerical_status == "invalid_input"


def test_resume_does_not_reset_exhausted_budget():
    cfg, a, b, seed, evaluate, run = setup_run()
    cfg = replace(
        cfg, stages=tuple(replace(s, max_steps=1, fmax_eV_A=1e-15) for s in cfg.stages)
    )

    def calculate(cp=None):
        return execute_neb(
            a,
            b,
            config=cfg,
            mobility_mask=np.array([True]),
            initial_images=seed,
            evaluate_images=evaluate,
            resume_state=cp,
        )

    result = calculate()
    continued = calculate(result.checkpoint)
    assert continued.total_steps == result.total_steps
    assert continued.numerical_status == "unconverged"


@pytest.mark.parametrize("change", ["energy", "force"])
def test_changed_evaluator_rejected_before_resume_step(change):
    cfg, a, b, seed, evaluate, run = setup_run()

    def stop(s):
        if s.stage_type == "ordinary" and s.stage_step == 4:
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=stop)
    checkpoint = partial.checkpoint
    np.testing.assert_array_equal(
        checkpoint.energies_eV, partial.final_snapshot.energies_eV
    )
    np.testing.assert_array_equal(
        checkpoint.raw_forces_eV_A, partial.final_snapshot.raw_forces_eV_A
    )

    def changed(images):
        energy, force, metadata = evaluate(images)
        if change == "energy":
            energy += 0.01
        else:
            for i, image in enumerate(images):
                force[i, 0, 1] += 0.01 * (1 - image.positions[0, 0] ** 2)
        return energy, force, metadata

    snapshots = []
    result = execute_neb(
        a,
        b,
        config=cfg,
        mobility_mask=np.array([True]),
        initial_images=seed,
        evaluate_images=changed,
        resume_state=checkpoint,
        snapshot_callback=snapshots.append,
    )
    assert result.execution_status == "failed"
    assert result.failure_stage == "resume_evaluation"
    assert "re-evaluation differs" in result.termination_reason
    assert not snapshots
    assert result.total_steps == checkpoint.global_step


def test_resume_without_physical_reference_is_rejected():
    *_, run = setup_run()

    def stop(s):
        if s.stage_step == 3:
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=stop)
    old = replace(partial.checkpoint, energies_eV=None, raw_forces_eV_A=None)
    result = run(resume_state=old)
    assert result.numerical_status == "invalid_input"
    assert "physical energies and raw forces" in result.termination_reason


def test_small_runtime_difference_within_explicit_tolerance_is_recorded():
    cfg, a, b, seed, evaluate, run = setup_run()

    def stop(s):
        if s.stage_step == 4:
            raise KeyboardInterrupt()

    partial = run(snapshot_callback=stop)

    def close_evaluator(images):
        energy, force, metadata = evaluate(images)
        return energy + cfg.evaluation_energy_tolerance_eV / 2, force, metadata

    result = execute_neb(
        a,
        b,
        config=cfg,
        mobility_mask=np.array([True]),
        initial_images=seed,
        evaluate_images=close_evaluator,
        resume_state=partial.checkpoint,
    )
    assert result.converged
    assert (
        0
        < result.input_metadata["resume_evaluation"]["max_energy_difference_eV"]
        <= cfg.evaluation_energy_tolerance_eV
    )


def test_resume_tolerance_argument_relaxes_check_without_changing_signature():
    # The config tolerance (1e-6) is preserved in the signature and passed only as a runtime
    # argument to relax the comparison.
    cfg, a, b, seed, evaluate, _ = setup_run()
    cfg = replace(
        cfg,
        evaluation_energy_tolerance_eV=1.0e-6,
        evaluation_force_tolerance_eV_A=1.0e-5,
    )

    def stop(s):
        if s.stage_step == 4:
            raise KeyboardInterrupt()

    common = dict(config=cfg, mobility_mask=np.array([True]), initial_images=seed)
    partial = execute_neb(
        a, b, evaluate_images=evaluate, snapshot_callback=stop, **common
    )

    def float32_like(images):
        # Fake energy difference of 1.5e-4 eV to mimic GPU summation order variations
        energy, force, metadata = evaluate(images)
        return energy + 1.5e-4, force, metadata

    strict = execute_neb(
        a, b, evaluate_images=float32_like, resume_state=partial.checkpoint, **common
    )
    assert strict.failure_stage == "resume_evaluation"
    relaxed = execute_neb(
        a,
        b,
        evaluate_images=float32_like,
        resume_state=partial.checkpoint,
        resume_evaluation_energy_tolerance_eV=1.0e-3,
        resume_evaluation_force_tolerance_eV_A=1.0e-3,
        **common,
    )
    record = relaxed.input_metadata["resume_evaluation"]
    assert relaxed.execution_status == "completed"
    assert record["energy_tolerance_eV"] == 1.0e-3
    assert record["config_energy_tolerance_eV"] == 1.0e-6
    assert (
        relaxed.input_metadata["physics_signature"]
        == partial.checkpoint.physics_signature
    )


@pytest.mark.parametrize("value", [0.0, -1.0e-3, float("nan"), True])
def test_invalid_resume_tolerance_argument_is_rejected(value):
    *_, run = setup_run()
    with pytest.raises(ValueError):
        run(resume_evaluation_energy_tolerance_eV=value)
