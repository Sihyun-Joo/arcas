"""Verifies the finite state and history of geometry retries in a real public NEB workflow using
CPU.

Does not rebuild the numerical engine. Reuses the existing analytic backend and actual run
storage path, injecting only the necessary failure points as the return state of executor.neb.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from arcas.calculations.calculation_results import RunStatus
from arcas.calculations.neb.results import NEBResult
from arcas.config.loader import load_yaml_mapping
from arcas.properties.property_config import ReactionPathConfig
from arcas.storage.neb_repository import NEBRunRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.neb_run import run_neb
from tests.unit.workflows.test_neb_run import _setup


def _numerical(*, converged=False, status="unconverged", stage="climbing"):
    """Inject only the explicit final states of a NEBResult, rather than implementing an optimizer."""
    return NEBResult(
        execution_status="completed"
        if status in {"converged", "unconverged"}
        else "failed",
        numerical_status="converged" if converged else status,
        endpoint_status="checked_converged",
        termination_reason="force_converged" if converged else "step_limit",
        failure_stage=None if converged else stage,
    )


def _request(tmp_path):
    executor, backend, neb, first, last, _ = _setup()
    options = dict(
        executor=executor,
        neb_config=neb,
        analysis_config=replace(ReactionPathConfig.from_yaml(), plot_enabled=False),
        output_dir=tmp_path,
        case_id="retry-contract",
        mobility="adsorbate_only",
    )
    return executor, backend, first, last, options


def _builders(first, last):
    """Distinguish only the order of candidates and does not hide NEB/relaxation physics in the
    callback.
    """
    calls = {"is": [], "fs": []}

    def build_is(*, is_fs_attempt, previous_initial):
        calls["is"].append((is_fs_attempt, previous_initial.copy()))
        candidate = first.copy()
        candidate.positions[0, 1] = 0.2
        return candidate

    def build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        calls["fs"].append(
            (is_fs_attempt, fs_attempt, initial.copy(), previous_final.copy())
        )
        candidate = last.copy()
        candidate.positions[0, 1] = 0.05 * (len(calls["fs"]) + 1)
        return candidate

    return calls, build_is, build_fs


def test_zero_retry_keeps_one_execution_and_does_not_generate_geometry(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    evaluations = []
    calls, build_is, build_fs = _builders(first, last)

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical()

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 0},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert not result.converged
    assert len(evaluations) == 1
    assert calls == {"is": [], "fs": []}


def test_two_level_retry_has_at_most_six_pairs_and_reuses_is(tmp_path, monkeypatch):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    calls, build_is, build_fs = _builders(first, last)
    evaluations = []

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical()

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert not result.converged
    assert len(evaluations) == 6
    assert len(calls["is"]) == 1
    assert len(calls["fs"]) == 5
    for start in (0, 3):
        assert all(
            np.array_equal(evaluations[start][0].positions, pair[0].positions)
            for pair in evaluations[start : start + 3]
        )
    assert len(result.attempts) == 6
    assert [(row["is_fs_attempt"], row["fs_attempt"]) for row in result.attempts] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    ]
    assert [row[0] for row in calls["is"]] == [1]
    assert [(row[0], row[1]) for row in calls["fs"]] == [
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    ]
    assert result.retry_state_path is not None


def test_first_numerical_success_stops_remaining_geometry_search(tmp_path, monkeypatch):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=len(count) == 2)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert len(count) == 2
    assert not calls["is"]
    assert len(calls["fs"]) == 1
    assert len(result.attempts) == 2


@pytest.mark.parametrize("stage", ["ordinary", "climbing"])
def test_stage_step_limit_changes_fs_instead_of_repeating_same_band(
    tmp_path, monkeypatch, stage
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    calls, build_is, build_fs = _builders(first, last)
    finals = []

    def evaluate(initial, final, **kwargs):
        finals.append(final.to_atoms())
        return _numerical(converged=len(finals) == 2, stage=stage)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 1},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert len(finals) == 2
    assert len(calls["fs"]) == 1


@pytest.mark.parametrize(
    "status", ["invalid_input", "invalid_evaluation", "not_evaluated"]
)
def test_technical_failure_is_not_hidden_by_geometry_retries(
    tmp_path, monkeypatch, status
):
    executor, _, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(
            status=status,
            stage="input_validation"
            if status == "invalid_input"
            else "execution_or_storage",
        )

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert not result.converged
    assert len(count) == 1
    assert calls == {"is": [], "fs": []}


def test_callbacks_receive_copies_and_cannot_mutate_current_is_or_caller(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    original_i, original_f = first.positions.copy(), last.positions.copy()
    evaluations = []

    def build_is(*, is_fs_attempt, previous_initial):
        previous_initial.positions[0, 1] = 99
        candidate = first.copy()
        candidate.positions[0, 1] = 0.2
        return candidate

    def build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        initial.positions[0, 1] = 99
        previous_final.positions[0, 1] = 99
        candidate = last.copy()
        candidate.positions[0, 1] = 0.1
        return candidate

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical(converged=len(evaluations) == 2)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 1, "fs_retries": 1},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert np.array_equal(first.positions, original_i)
    assert np.array_equal(last.positions, original_f)
    assert np.array_equal(evaluations[0][0].positions, evaluations[1][0].positions)


def test_same_outer_relaxes_is_once_but_each_new_fs_separately(tmp_path, monkeypatch):
    executor, backend, first, last, options = _request(tmp_path)
    first.positions[0, 1] = 0.1
    last.positions[0, 1] = -0.1
    calls, build_is, build_fs = _builders(first, last)
    evaluations = []

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical(converged=len(evaluations) == 3)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        endpoint_policy="relax",
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert len(evaluations) == 3
    assert backend.relaxations == 4  # One IS plus different three FS
    for call, pair in zip(calls["fs"], evaluations[1:]):
        assert np.array_equal(call[2].positions, pair[0].positions)
    assert all(
        np.array_equal(evaluations[0][0].positions, pair[0].positions)
        for pair in evaluations
    )


def test_is_relaxation_failure_skips_inner_fs_and_moves_outer(tmp_path, monkeypatch):
    executor, backend, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    relax = executor.relaxation
    relax_calls = []
    evaluations = []

    def relax_once_unconverged(structure, **kwargs):
        value = relax(structure, **kwargs)
        relax_calls.append(structure.to_atoms())
        if len(relax_calls) == 1:
            return replace(value, converged=False, status=RunStatus.UNCONVERGED)
        return value

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "relaxation", relax_once_unconverged)
    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        endpoint_policy="relax",
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert len(evaluations) == 1
    assert len(calls["is"]) == 1
    assert len(calls["fs"]) == 1
    assert backend.relaxations == 3  # Failure IS, new IS, FS dependent on new IS


def test_fs_relaxation_failure_retries_fs_without_relaxing_is_again(
    tmp_path, monkeypatch
):
    executor, backend, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    relax = executor.relaxation
    relax_calls = []
    evaluations = []

    def fs_once_unconverged(structure, **kwargs):
        value = relax(structure, **kwargs)
        relax_calls.append(structure.to_atoms())
        if len(relax_calls) == 2:
            return replace(value, converged=False, status=RunStatus.UNCONVERGED)
        return value

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "relaxation", fs_once_unconverged)
    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        endpoint_policy="relax",
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert len(evaluations) == 1
    assert not calls["is"]
    assert len(calls["fs"]) == 1
    assert backend.relaxations == 3  # One IS, failed FS, new FS


def test_endpoint_calculator_error_does_not_trigger_geometry_search(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)

    def unavailable(*args, **kwargs):
        raise OSError("test calculator unavailable")

    def no_band(*args, **kwargs):
        pytest.fail("endpoint calculator failure must not launch a band")

    monkeypatch.setattr(executor, "relaxation", unavailable)
    monkeypatch.setattr(executor, "neb", no_band)
    result = run_neb(
        first,
        last,
        **options,
        endpoint_policy="relax",
        retry_config={"is_fs_retries": 1, "fs_retries": 2},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert not result.converged
    assert calls == {"is": [], "fs": []}
    assert result.numerical_result.numerical_status != "converged"


def test_successful_retry_journal_resume_does_not_rerun_any_attempt(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=len(count) == 2)

    monkeypatch.setattr(executor, "neb", evaluate)
    retry = {"is_fs_retries": 1, "fs_retries": 2}
    result = run_neb(
        first, last, **options, retry_config=retry, build_is=build_is, build_fs=build_fs
    )
    assert result.converged
    before = (len(count), len(calls["is"]), len(calls["fs"]))
    resumed = run_neb(
        first,
        last,
        **options,
        retry_config=retry,
        build_is=build_is,
        build_fs=build_fs,
        resume_from=result.retry_state_path,
    )
    assert resumed.converged
    assert resumed.run_id == result.run_id
    assert (len(count), len(calls["is"]), len(calls["fs"])) == before
    assert len(resumed.attempts) == 2


def test_exhausted_retry_journal_does_not_reset_geometry_budget(tmp_path, monkeypatch):
    executor, _, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical()

    monkeypatch.setattr(executor, "neb", evaluate)
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    result = run_neb(
        first, last, **options, retry_config=retry, build_is=build_is, build_fs=build_fs
    )
    assert not result.converged
    before = (len(count), len(calls["is"]), len(calls["fs"]))
    resumed = run_neb(
        first,
        last,
        **options,
        retry_config=retry,
        build_is=build_is,
        build_fs=build_fs,
        resume_from=result.retry_state_path,
    )
    assert not resumed.converged
    assert len(resumed.attempts) == 2
    assert (len(count), len(calls["is"]), len(calls["fs"])) == before


def test_retry_resume_rejects_changed_retry_budget_before_evaluation(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 1},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    with pytest.raises(ValueError):
        run_neb(
            first,
            last,
            **options,
            retry_config={"is_fs_retries": 1, "fs_retries": 2},
            build_is=build_is,
            build_fs=build_fs,
            resume_from=result.retry_state_path,
        )
    assert len(count) == 1
    assert not calls["is"]
    assert not calls["fs"]


def test_duplicate_fs_consumes_candidate_slot_without_recalculating_band(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    count = []
    generated = []

    def duplicate_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        generated.append((is_fs_attempt, fs_attempt))
        return last.copy()

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical()

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 2},
        build_fs=duplicate_fs,
    )
    assert not result.converged
    assert len(count) == 1
    assert generated == [(0, 1), (0, 2)]
    assert [row["status"] for row in result.attempts[1:]] == [
        "duplicate_final",
        "duplicate_final",
    ]


def test_duplicate_is_skips_its_fs_without_recalculating_band(tmp_path, monkeypatch):
    executor, _, first, last, options = _request(tmp_path)
    count = []
    calls = []

    def duplicate_is(*, is_fs_attempt, previous_initial):
        calls.append(("is", is_fs_attempt))
        return first.copy()

    def no_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        pytest.fail("a duplicate IS must not start an FS attempt")

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical()

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 1, "fs_retries": 0},
        build_is=duplicate_is,
        build_fs=no_fs,
    )
    assert not result.converged
    assert len(count) == 1
    assert calls == [("is", 1)]
    assert result.attempts[-1]["status"] == "duplicate_initial"


@pytest.mark.parametrize(
    "retry, missing",
    [
        ({"is_fs_retries": 1, "fs_retries": 0}, "is"),
        ({"is_fs_retries": 0, "fs_retries": 1}, "fs"),
        ({"is_fs_retries": 1, "fs_retries": 0}, "fs"),
    ],
)
def test_missing_required_builder_is_preflight_error(
    tmp_path, monkeypatch, retry, missing
):
    executor, backend, first, last, options = _request(tmp_path)
    _, build_is, build_fs = _builders(first, last)

    def no_band(*args, **kwargs):
        pytest.fail("missing geometry builder must fail before numerical execution")

    monkeypatch.setattr(executor, "neb", no_band)
    with pytest.raises((TypeError, ValueError)):
        run_neb(
            first,
            last,
            **options,
            retry_config=retry,
            build_is=None if missing == "is" else build_is,
            build_fs=None if missing == "fs" else build_fs,
        )
    assert backend.calls == 0
    assert backend.relaxations == 0


def test_retry_resume_rejects_changed_neb_physics_before_evaluation(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    calls, build_is, build_fs = _builders(first, last)
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "neb", evaluate)
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    result = run_neb(
        first, last, **options, retry_config=retry, build_is=build_is, build_fs=build_fs
    )
    changed = dict(options)
    changed["neb_config"] = replace(options["neb_config"], spring_eV_A2=0.2)
    with pytest.raises(ValueError):
        run_neb(
            first,
            last,
            **changed,
            retry_config=retry,
            build_is=build_is,
            build_fs=build_fs,
            resume_from=result.retry_state_path,
        )
    assert len(count) == 1
    assert not calls["fs"]


def test_duplicate_first_outer_is_does_not_erase_previous_is_for_next_outer(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    calls = []
    evaluations = []

    def build_is(*, is_fs_attempt, previous_initial):
        assert previous_initial is not None
        calls.append((is_fs_attempt, previous_initial.copy()))
        candidate = first.copy()
        if is_fs_attempt == 2:
            candidate.positions[0, 1] = 0.2
        return candidate

    def build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        candidate = last.copy()
        candidate.positions[0, 1] = 0.1
        return candidate

    def evaluate(initial, final, **kwargs):
        evaluations.append((initial.to_atoms(), final.to_atoms()))
        return _numerical(converged=len(evaluations) == 2)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 2, "fs_retries": 0},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert [row[0] for row in calls] == [1, 2]
    assert len(evaluations) == 2
    assert [row["status"] for row in result.attempts] == [
        "unconverged",
        "duplicate_initial",
        "converged",
    ]


@pytest.mark.parametrize("use_ci", [False, True])
def test_retry_preserves_user_stage_list_and_numerical_settings(
    tmp_path, monkeypatch, use_ci
):
    executor, _, first, last, options = _request(tmp_path)
    _, build_is, build_fs = _builders(first, last)
    original = options["neb_config"]
    ordinary = replace(original.stages[0], fmax_eV_A=0.123, max_steps=17)
    climbing = replace(original.stages[1], fmax_eV_A=0.042, max_steps=19)
    configured = replace(
        original, stages=(ordinary, climbing) if use_ci else (ordinary,)
    )
    options["neb_config"] = configured
    passed = []

    def evaluate(initial, final, **kwargs):
        passed.append(kwargs["neb_config"])
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 1},
        build_is=build_is,
        build_fs=build_fs,
    )
    assert result.converged
    assert passed == [configured]
    assert passed[0] is configured
    assert [stage.stage_type for stage in passed[0].stages] == (
        ["ordinary", "climbing"] if use_ci else ["ordinary"]
    )
    assert passed[0].stages[0].max_steps == 17
    assert passed[0].stages[0].fmax_eV_A == 0.123
    if use_ci:
        assert passed[0].stages[1].max_steps == 19
        assert passed[0].stages[1].fmax_eV_A == 0.042


def test_interrupted_band_resumes_its_checkpoint_without_resetting_stage_budget(
    tmp_path, monkeypatch
):
    executor, backend, neb, first, last, images = _setup(short=True)
    analysis = replace(ReactionPathConfig.from_yaml(), plot_enabled=False)
    options = dict(
        executor=executor,
        neb_config=neb,
        analysis_config=analysis,
        output_dir=tmp_path,
        case_id="interrupted-retry",
        mobility="adsorbate_only",
        initial_images=images,
    )
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    original_evaluate = backend.energies_and_forces
    interrupted = []

    def interrupt_once(atoms_list, *, batch_size):
        values = original_evaluate(atoms_list, batch_size=batch_size)
        # After verifying the two endpoints, the point when an ordinary 1-step and CI initial
        # checkpoint are saved.
        if backend.calls == 7 and not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt("test saved CI checkpoint interruption")
        return values

    def duplicate_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        return last.copy()

    monkeypatch.setattr(backend, "energies_and_forces", interrupt_once)
    result = run_neb(first, last, **options, retry_config=retry, build_fs=duplicate_fs)
    assert interrupted
    assert result.numerical_result.execution_status == "interrupted"
    assert len(result.attempts) == 1
    repository = NEBRunRepository(tmp_path)
    checkpoint = repository.read_checkpoint(result.run_directory)
    assert checkpoint.global_step == 1
    assert checkpoint.stage_step == 0
    assert checkpoint.stage_id == neb.stages[-1].stage_id
    assert [stage["steps"] for stage in checkpoint.metadata["stage_results"]] == [1]

    resumed = run_neb(
        first,
        last,
        **options,
        retry_config=retry,
        build_fs=duplicate_fs,
        resume_from=result.retry_state_path,
    )
    resumed_rows = [
        row
        for row in resumed.attempts
        if row["status"] == "unconverged"
        and (row["is_fs_attempt"], row["fs_attempt"]) == (0, 0)
    ]
    assert len(resumed_rows) == 1
    continuation = load_yaml_mapping(
        Path(resumed_rows[0]["run_directory"]) / "result.yaml"
    )["result"]
    assert continuation["parent_steps"] == 1
    assert continuation["current_run_steps"] == 1
    assert continuation["total_steps"] == 2
    assert [stage["steps"] for stage in continuation["stage_results"]] == [1, 1]
    assert all(
        stage["steps"] <= configured.max_steps
        for stage, configured in zip(continuation["stage_results"], neb.stages)
    )
    assert resumed.attempts[-1]["status"] == "duplicate_final"


def test_atomic_structure_builder_metadata_survives_journal_and_result(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    options["reaction_metadata"] = {"study_id": "caller-metadata-kept"}
    expected = {"generator_seed": 917, "source_family": "fs-orientation-regression"}
    count = []

    def build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
        candidate = last.copy()
        candidate.positions[0, 1] = 0.1
        return AtomicStructure(candidate, metadata=expected)

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=len(count) == 2)

    def contains(value):
        if isinstance(value, dict):
            if all(value.get(key) == item for key, item in expected.items()):
                return True
            return any(contains(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(contains(item) for item in value)
        return False

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(
        first,
        last,
        **options,
        retry_config={"is_fs_retries": 0, "fs_retries": 1},
        build_fs=build_fs,
    )
    assert result.converged
    repository = NEBRunRepository(tmp_path)
    state = repository.read_retry_state(options["case_id"])
    assert contains(state)
    record = load_yaml_mapping(result.run_directory / "result.yaml")["result"]
    assert contains(record["reaction_metadata"])
    assert record["reaction_metadata"]["caller"] == {"study_id": "caller-metadata-kept"}


def test_periodic_retry_keeps_raw_alias_canonical_band_and_metadata_after_restore(
    tmp_path, monkeypatch
):
    """Preserve both raw representation and canonical computation input so that MIC correction does not
    obscure the original.
    """
    executor, backend, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    first.pbc = [True, True, False]
    last.pbc = first.pbc
    fixed = np.array([False, True])
    first_source = first.positions.copy()
    original_final_shift = np.array([2, -1, 0])
    last.positions[fixed] += original_final_shift @ first.cell.array
    last_source = last.positions.copy()
    original_is_metadata = {"seed": 11, "source": "periodic-input-is"}
    original_fs_metadata = {"seed": 12, "source": "periodic-input-fs"}
    rebuilt_metadata = {"seed": 77, "source": "periodic-fs-builder"}
    initial = AtomicStructure(first, metadata=original_is_metadata)
    final = AtomicStructure(last, metadata=original_fs_metadata)
    rebuilt_shift = np.array([-1, 2, 0])
    generated_raw = []
    evaluated = []
    native_neb = executor.neb

    def build_fs(prepared_initial, *, is_fs_attempt, fs_attempt, previous_final):
        candidate = last.copy()
        candidate.positions[fixed] = (
            first.positions[fixed] + rebuilt_shift @ first.cell.array
        )
        candidate.positions[0, 1] = 0.1
        generated_raw.append(candidate.positions.copy())
        return AtomicStructure(candidate, metadata=rebuilt_metadata)

    def fail_first_band(initial, final, **kwargs):
        evaluated.append((initial.to_atoms(), final.to_atoms()))
        if len(evaluated) == 1:
            return _numerical()
        # Uses actual ARCAS CPU engine, snapshot, and checkpoint to verify restoration along the
        # same path.
        return native_neb(initial, final, **kwargs)

    monkeypatch.setattr(executor, "neb", fail_first_band)
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    result = run_neb(initial, final, **options, retry_config=retry, build_fs=build_fs)
    assert result.converged
    assert len(evaluated) == 2
    assert len(generated_raw) == 1
    assert np.array_equal(first.positions, first_source)
    assert np.array_equal(last.positions, last_source)

    repository = NEBRunRepository(tmp_path)
    state = repository.read_retry_state(options["case_id"])

    def read_structure(reference):
        return repository.read_retry_structure(options["case_id"], reference)

    assert np.array_equal(
        read_structure(state["original_initial"]).positions, first_source
    )
    assert np.array_equal(
        read_structure(state["original_final"]).positions, last_source
    )
    assert np.array_equal(
        read_structure(state["raw_final"]).positions, generated_raw[0]
    )
    for key in ("prepared_initial", "prepared_final"):
        assert np.array_equal(
            read_structure(state[key]).positions[fixed], first_source[fixed]
        )

    first_row, last_row = result.attempts
    assert np.array_equal(read_structure(first_row["raw_final"]).positions, last_source)
    assert np.array_equal(
        read_structure(last_row["raw_final"]).positions, generated_raw[0]
    )
    assert state["input_normalization"]["fixed_coordinates_normalized"]
    initial_correction = state["input_normalization"]["fixed_coordinate_normalization"]
    assert initial_correction["atom_indices"] == [1]
    assert np.array_equal(
        initial_correction["lattice_corrections"], [-original_final_shift]
    )
    assert np.allclose(initial_correction["mic_displacements_A"], 0)
    final_correction = state["final_normalization"]
    assert final_correction["normalized"]
    assert final_correction["atom_indices"] == [1]
    assert np.array_equal(final_correction["lattice_corrections"], [-rebuilt_shift])
    assert np.allclose(final_correction["mic_displacements_A"], 0)
    assert last_row["final_normalization"] == final_correction
    assert state["initial_metadata"] == original_is_metadata
    assert first_row["final_metadata"] == original_fs_metadata
    assert state["final_metadata"] == rebuilt_metadata

    manifest = repository.read_input_manifest(result.run_directory)
    assert manifest["prepared_context"]["initial"] == original_is_metadata
    assert manifest["prepared_context"]["final"] == rebuilt_metadata
    document = load_yaml_mapping(result.run_directory / "result.yaml")["result"][
        "reaction_metadata"
    ]["retry"]
    assert document["raw_final"] == state["raw_final"]
    assert document["final_normalization"] == final_correction
    assert document["final_metadata"] == rebuilt_metadata
    assert all(
        np.array_equal(image.positions[fixed], first_source[fixed])
        for image in result.numerical_result.final_images
    )

    before = (len(evaluated), len(generated_raw), backend.calls, backend.relaxations)
    resumed = run_neb(
        initial,
        final,
        **options,
        retry_config=retry,
        build_fs=build_fs,
        resume_from=result.retry_state_path,
    )
    assert resumed.converged
    assert resumed.run_id == result.run_id
    assert resumed.attempts == result.attempts
    assert resumed.summary == result.summary
    assert resumed.numerical_result.final_images
    assert all(
        np.array_equal(image.positions[fixed], first_source[fixed])
        for image in resumed.numerical_result.final_images
    )
    assert resumed.attempts[-1]["final_metadata"] == rebuilt_metadata
    assert resumed.attempts[-1]["final_normalization"] == final_correction
    assert before == (
        len(evaluated),
        len(generated_raw),
        backend.calls,
        backend.relaxations,
    )


def _assert_environment(environment):
    """Verify the authenticity of the record and basic provenance without enforcing actual Git usage."""
    assert isinstance(environment["versions"]["arcas"], str)
    assert len(environment["arcas_source_sha256"]) == 64
    git = environment["git"]
    assert set(git) == {"commit", "worktree_clean", "repository", "unavailable_reason"}
    assert git["worktree_clean"] is None or isinstance(git["worktree_clean"], bool)
    if git["commit"] is None:
        assert isinstance(git["unavailable_reason"], str) and git["unavailable_reason"]
    else:
        assert isinstance(git["commit"], str) and len(git["commit"]) in {40, 64}
        assert (
            isinstance(git["repository"], str) and Path(git["repository"]).is_absolute()
        )


def _assert_memory_paths(paths):
    """Use actual storage and output paths instead of creating original files."""
    assert paths["input_mode"] == "memory"
    assert paths["source_inputs"] == {"initial": None, "final": None}
    assert isinstance(paths["source_reason"], str) and paths["source_reason"]
    for value in paths["saved_inputs"].values():
        assert Path(value).is_absolute()
        assert Path(value).is_file()
    for value in paths["outputs"].values():
        assert Path(value).is_absolute()


def test_single_run_records_environment_and_honest_memory_input_paths(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)

    def evaluate(initial, final, **kwargs):
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(first, last, **options)
    repository = NEBRunRepository(tmp_path)
    manifest = repository.read_input_manifest(result.run_directory)
    record = load_yaml_mapping(result.run_directory / "result.yaml")["result"]
    _assert_environment(manifest["environment"])
    _assert_memory_paths(manifest["paths"])
    assert record["environment"] == manifest["environment"]
    assert record["paths"] == manifest["paths"]
    paths = record["paths"]
    assert (
        Path(paths["saved_inputs"]["structures"])
        == result.run_directory / "inputs/structures.json"
    )
    assert (
        Path(paths["saved_inputs"]["manifest"])
        == result.run_directory / "inputs/manifest.yaml"
    )
    assert Path(paths["outputs"]["run_directory"]) == result.run_directory
    assert Path(paths["outputs"]["result"]).is_file()
    assert Path(paths["outputs"]["output_status"]).is_file()
    assert manifest["neb_config"]["protocol_id"] == options["neb_config"].protocol_id
    for saved, expected in zip(
        manifest["neb_config"]["stages"], options["neb_config"].stages
    ):
        assert saved["fmax_eV_A"] == expected.fmax_eV_A
        assert saved["max_steps"] == expected.max_steps


def test_endpoint_only_retry_failure_retains_provenance_and_effective_settings(
    tmp_path, monkeypatch
):
    executor, _, first, last, options = _request(tmp_path)
    options["endpoint_policy"] = "relax"
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    _, _, build_fs = _builders(first, last)
    relax = executor.relaxation

    def unconverged_initial(structure, **kwargs):
        value = relax(structure, **kwargs)
        return replace(value, converged=False, status=RunStatus.UNCONVERGED)

    def no_band(*args, **kwargs):
        pytest.fail("an unconverged IS must not launch a numerical band")

    def contains(value, expected):
        if value == expected:
            return True
        if isinstance(value, dict):
            return any(contains(item, expected) for item in value.values())
        if isinstance(value, list):
            return any(contains(item, expected) for item in value)
        return False

    monkeypatch.setattr(executor, "relaxation", unconverged_initial)
    monkeypatch.setattr(executor, "neb", no_band)
    result = run_neb(first, last, **options, retry_config=retry, build_fs=build_fs)
    assert not result.converged
    assert result.summary is None
    assert not (tmp_path / "runs").exists() or not any(
        "nudged_elastic_band" in directory.name
        for directory in (tmp_path / "runs").iterdir()
    )
    state = NEBRunRepository(tmp_path).read_retry_state(options["case_id"])
    _assert_environment(state["environment"])
    _assert_memory_paths(state["paths"])
    assert set(state["paths"]["saved_inputs"]) == {"original_initial", "original_final"}
    assert Path(state["paths"]["outputs"]["retry_state"]) == result.retry_state_path
    assert Path(state["paths"]["outputs"]["retry_directory"]) == result.run_directory
    provenance = result.numerical_result.provenance
    assert provenance["environment"] == state["environment"]
    assert provenance["paths"] == state["paths"]
    assert contains(provenance, json.loads(json.dumps(options["neb_config"].to_dict())))
    assert contains(provenance, json.loads(json.dumps(executor.config.to_dict())))
    assert contains(provenance, retry)


def test_completed_retry_restore_preserves_original_git_evidence_and_paths(
    tmp_path, monkeypatch
):
    import arcas.workflows.neb_run as workflow

    executor, _, first, last, options = _request(tmp_path)
    _, _, build_fs = _builders(first, last)
    retry = {"is_fs_retries": 0, "fs_retries": 1}
    count = []

    def evaluate(initial, final, **kwargs):
        count.append(None)
        return _numerical(converged=True)

    monkeypatch.setattr(executor, "neb", evaluate)
    result = run_neb(first, last, **options, retry_config=retry, build_fs=build_fs)
    repository = NEBRunRepository(tmp_path)
    original = repository.read_retry_state(options["case_id"])
    environment = workflow._environment

    def changed_git_status():
        current = environment()
        current["git"] = dict(current["git"])
        current["git"]["worktree_clean"] = not bool(current["git"]["worktree_clean"])
        return current

    monkeypatch.setattr(workflow, "_environment", changed_git_status)
    resumed = run_neb(
        first,
        last,
        **options,
        retry_config=retry,
        build_fs=build_fs,
        resume_from=result.retry_state_path,
    )
    restored = repository.read_retry_state(options["case_id"])
    assert resumed.converged
    assert len(count) == 1
    assert restored["environment"] == original["environment"]
    assert restored["paths"] == original["paths"]
    assert "git" not in original["request"]["environment"]
    record = load_yaml_mapping(resumed.run_directory / "result.yaml")["result"]
    assert record["environment"] == original["environment"]
    assert record["paths"]["outputs"]["run_directory"] == str(resumed.run_directory)
