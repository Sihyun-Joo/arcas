"""GPU 없이 공개 NEB workflow의 저장·그림·재개 계약을 검증한다."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read

from arcas.calculations.calculation_config import CalculationConfig
from arcas.calculations.execution import CalculationExecutor
from arcas.calculations.neb.configuration import NEBConfig
from arcas.properties.property_config import ReactionPathConfig
from arcas.storage.neb_repository import NEBRunRepository
from arcas.workflows.neb_run import regenerate_neb_outputs, run_neb


def _analytic(atoms):
    # 독립적으로 최대점 에너지 1을 아는 double well. NEB 구현 수식을 복제하지 않는다.
    p = atoms.positions
    e = np.sum((p[:, 0] ** 2 - 1) ** 2 + p[:, 1] ** 2 + p[:, 2] ** 2)
    f = np.column_stack((-4 * p[:, 0] * (p[:, 0] ** 2 - 1), -2 * p[:, 1], -2 * p[:, 2]))
    return float(e), f


class _AnalyticCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        e, f = _analytic(atoms)
        self.results = {"energy": e, "forces": f}


class _Backend:
    model_artifact_id = "sevennet_omni"
    model_artifact_sha256 = "a" * 64

    def __init__(self):
        self.calls = 0
        self.relaxations = 0
        self.fail_on_call = None

    def energies_and_forces(self, atoms_list, *, batch_size):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("test evaluation interruption")
        return [_analytic(atoms) for atoms in atoms_list]

    def ase_calculator(self):
        self.relaxations += 1
        return _AnalyticCalculator()

    def close(self):
        pass

    def recover_after_oom(self):
        pass


def _setup(*, interval=1, short=False):
    config = CalculationConfig.from_yaml()
    config = replace(
        config,
        execution=replace(
            config.execution, device="cpu", flash_tp_enabled=False, cpu_batch_size=5
        ),
    )
    backend = _Backend()
    executor = CalculationExecutor("oc20-d3", config=config, backend=backend)
    neb = NEBConfig.from_yaml()
    neb = replace(
        neb,
        n_images_total=5,
        idpp_enabled=False,
        trajectory_interval_steps=interval,
        checkpoint_interval_steps=1,
        stages=(
            replace(neb.stages[0], max_steps=1 if short else 100, dt=0.1),
            replace(
                neb.stages[1], max_steps=1 if short else 150, dt=0.1, fmax_eV_A=0.01
            ),
        ),
    )
    first = Atoms(
        "HHe",
        positions=[[-1, 0, 0], [0, 3, 0]],
        cell=[10, 10, 10],
        pbc=False,
        tags=[2, 0],
    )
    last = first.copy()
    last.positions[0, 0] = 1
    images = []
    for t in np.linspace(0, 1, neb.n_images_total):
        a = first.copy()
        a.positions[0] = [-1 + 2 * t, 0.2 * np.sin(np.pi * t), 0]
        images.append(a)
    images[0], images[-1] = first.copy(), last.copy()
    return executor, backend, neb, first, last, images


def _run(tmp_path, *, interval=1, short=False, plot=True):
    executor, backend, neb, first, last, images = _setup(interval=interval, short=short)
    analysis = replace(ReactionPathConfig.from_yaml(), plot_enabled=plot)
    result = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=analysis,
        output_dir=tmp_path,
        case_id="double-well",
        mobility="adsorbate_only",
        initial_images=images,
    )
    return result, executor, backend, neb, analysis, first, last, images


def test_public_workflow_saves_full_band_png_svg_and_regenerates_without_model(
    tmp_path,
):
    result, executor, backend, neb, config, first, last, images = _run(tmp_path)
    assert result.converged, result.numerical_result.termination_reason
    assert result.summary.forward_path_height_eV == pytest.approx(1, abs=0.002)
    assert result.output_errors == ()
    band = read(result.run_directory / "final_band.traj", ":")
    assert len(band) == neb.n_images_total
    assert all(np.array_equal(a.positions[1], first.positions[1]) for a in band)
    assert band[2].get_forces(apply_constraint=False)[1, 1] == pytest.approx(-6)
    for name in ("energy_profile", "convergence"):
        for ext in ("png", "svg"):
            assert (
                result.run_directory / "plots" / (name + "." + ext)
            ).stat().st_size > 100
    repo = NEBRunRepository(tmp_path)
    snapshots = list(repo.iter_snapshots(result.run_directory))
    for stage in neb.stages:
        steps = [s.stage_step for s in snapshots if s.stage_id == stage.stage_id]
        assert steps == list(range(max(steps) + 1))
    before = backend.calls
    paths, errors = regenerate_neb_outputs(result.run_directory)
    assert not errors and paths["energy_profile_png"].is_file()
    assert backend.calls == before
    assert backend.relaxations == 0


def test_configurable_interval_keeps_initial_and_stage_final(tmp_path):
    result, _, _, neb, _, _, _, _ = _run(tmp_path, interval=5, plot=False)
    repo = NEBRunRepository(tmp_path)
    snapshots = list(repo.iter_snapshots(result.run_directory))
    for stage in neb.stages:
        selected = [s for s in snapshots if s.stage_id == stage.stage_id]
        assert selected[0].stage_step == 0
        assert selected[-1].event == "stage_final"
        assert all(
            s.stage_step % 5 == 0 or s.event in {"stage_final", "final"}
            for s in selected
        )


def test_unconverged_endpoint_stops_without_relaxation_or_band(tmp_path):
    executor, backend, neb, first, last, _ = _setup()
    first.positions[0, 1] = 0.5
    result = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=replace(ReactionPathConfig.from_yaml(), plot_enabled=False),
        output_dir=tmp_path,
        case_id="bad-endpoint",
        mobility="adsorbate_only",
    )
    assert not result.converged
    assert result.numerical_result.endpoint_status == "unconverged"
    assert result.summary is None
    assert backend.relaxations == 0
    assert not (result.run_directory / "final_band.traj").exists()


def test_plot_failure_preserves_committed_numerical_result(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    def fail(*args, **kwargs):
        raise OSError("test plot output failure")

    monkeypatch.setattr(Figure, "savefig", fail)
    result, *_ = _run(tmp_path)
    assert result.converged
    assert result.output_errors
    assert (result.run_directory / "result.yaml").is_file()
    assert (result.run_directory / "final_band.traj").is_file()


def test_continue_preserves_signature_and_parent_does_not_rerun_stages(tmp_path):
    result, executor, backend, neb, analysis, first, last, images = _run(
        tmp_path, plot=False
    )
    calls = backend.calls
    continued = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=analysis,
        output_dir=tmp_path,
        case_id="double-well",
        mobility="adsorbate_only",
        initial_images=images,
        resume_from=result.run_directory,
    )
    assert continued.converged
    assert continued.run_id.endswith("__r02")
    assert result.run_directory.exists()
    assert continued.summary.forward_path_height_eV == pytest.approx(
        result.summary.forward_path_height_eV
    )
    assert backend.relaxations == 0
    # 完了 stage는 반복하지 않고 복원 band의 일관성 평가만 할 수 있다.
    assert backend.calls - calls < 5


def test_continue_rejects_physics_change(tmp_path):
    result, executor, backend, neb, analysis, first, last, images = _run(
        tmp_path, plot=False
    )
    changed = replace(neb, spring_eV_A2=neb.spring_eV_A2 * 2)
    with pytest.raises(ValueError, match="signature"):
        run_neb(
            first,
            last,
            executor=executor,
            neb_config=changed,
            analysis_config=analysis,
            output_dir=tmp_path,
            case_id="double-well",
            mobility="adsorbate_only",
            initial_images=images,
            resume_from=result.run_directory,
        )


def test_unconverged_band_retains_observed_not_nominal(tmp_path):
    from arcas.config.loader import load_yaml_mapping

    result, *_ = _run(tmp_path, short=True, plot=False)
    document = load_yaml_mapping(result.run_directory / "result.yaml")
    assert not result.converged
    assert document["result"]["observed"] is not None
    assert document["result"]["nominal"] is None
    assert document["result"]["validated"] is None


def test_unknown_input_is_registered_and_changed_same_case_is_not_overwritten(tmp_path):
    result, executor, backend, neb, analysis, first, last, images = _run(
        tmp_path, plot=False
    )
    altered = [a.copy() for a in images]
    altered[2].positions[0, 1] += 0.1
    with pytest.raises(ValueError, match="signature"):
        run_neb(
            first,
            last,
            executor=executor,
            neb_config=neb,
            analysis_config=analysis,
            output_dir=tmp_path,
            case_id="double-well",
            mobility="adsorbate_only",
            initial_images=altered,
        )
    assert result.run_directory.exists()


def test_original_structure_metadata_is_preserved(tmp_path):
    from arcas.structures.base import AtomicStructure

    executor, _, neb, first, last, images = _setup()
    first = AtomicStructure(
        first, metadata={"source": "archived-best", "nested": {"seed": 7}}
    )
    last = AtomicStructure(last, metadata={"source": "designed-fs"})
    result = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=replace(ReactionPathConfig.from_yaml(), plot_enabled=False),
        output_dir=tmp_path,
        case_id="metadata",
        mobility="adsorbate_only",
        initial_images=images,
    )
    manifest = NEBRunRepository(tmp_path).read_input_manifest(result.run_directory)
    assert (
        manifest["request"]["original_context"]["initial"]["metadata"] == first.metadata
    )
    assert manifest["prepared_context"]["final"] == last.metadata
    assert manifest["started_at_utc"]
    assert first.structure_id is None


def test_explicit_endpoint_relaxation_is_separate_and_saved(tmp_path):
    executor, backend, neb, first, last, _ = _setup()
    first.positions[0, 1] = 0.2
    last.positions[0, 1] = -0.2
    result = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=replace(ReactionPathConfig.from_yaml(), plot_enabled=False),
        output_dir=tmp_path,
        case_id="explicit-relax",
        mobility="adsorbate_only",
        endpoint_policy="relax",
    )
    assert result.converged, result.numerical_result.termination_reason
    assert backend.relaxations == 2
    repo = NEBRunRepository(tmp_path)
    manifest = repo.read_input_manifest(result.run_directory)
    inputs = repo.read_inputs(result.run_directory)
    assert len(manifest["endpoint_runs"]) == 2
    assert np.array_equal(inputs["original_initial"].positions, first.positions)
    assert abs(inputs["prepared_initial"].positions[0, 1]) < 0.02


def test_endpoint_calculator_error_is_not_invalid_input(tmp_path, monkeypatch):
    from arcas.config.loader import load_yaml_mapping

    executor, _, neb, first, last, _ = _setup()

    def unavailable(*args, **kwargs):
        raise OSError("calculator unavailable")

    monkeypatch.setattr(executor, "relaxation", unavailable)
    result = run_neb(
        first,
        last,
        executor=executor,
        neb_config=neb,
        analysis_config=replace(ReactionPathConfig.from_yaml(), plot_enabled=False),
        output_dir=tmp_path,
        case_id="relax-error",
        mobility="adsorbate_only",
        endpoint_policy="relax",
    )
    assert result.numerical_result.numerical_status == "not_evaluated"
    assert result.numerical_result.failure_stage == "endpoint_relaxation"
    assert (
        load_yaml_mapping(result.run_directory / "result.yaml")["result"]["nominal"]
        is None
    )


def test_analysis_failure_preserves_numerical_band_and_is_reported(
    tmp_path, monkeypatch
):
    import arcas.workflows.neb_run as workflow
    from arcas.config.loader import load_yaml_mapping

    def fail(*args, **kwargs):
        raise ValueError("test analysis failure")

    monkeypatch.setattr(workflow, "_summarize", fail)
    result, *_ = _run(tmp_path, plot=False)
    assert result.converged
    assert result.summary is None
    assert (result.run_directory / "final_band.traj").is_file()
    assert any("test analysis failure" in error for error in result.output_errors)
    status = load_yaml_mapping(result.run_directory / "output_status.yaml")
    assert status["status"] == "failed"


def test_continue_rejects_changed_source_before_model_call(tmp_path, monkeypatch):
    import arcas.workflows.neb_run as workflow

    result, executor, backend, neb, analysis, first, last, images = _run(
        tmp_path, plot=False
    )
    current = workflow._environment()
    current["arcas_source_sha256"] = "0" * 64
    monkeypatch.setattr(workflow, "_environment", lambda: current)
    before = backend.calls
    with pytest.raises(ValueError, match="unchanged ARCAS source"):
        run_neb(
            first,
            last,
            executor=executor,
            neb_config=neb,
            analysis_config=analysis,
            output_dir=tmp_path,
            case_id="double-well",
            mobility="adsorbate_only",
            initial_images=images,
            resume_from=result.run_directory,
        )
    assert backend.calls == before


def test_parabolic_diagram_preserves_supplied_state_and_ts_heights(
    tmp_path, monkeypatch
):
    from matplotlib.figure import Figure

    from arcas.workflows.neb_run import plot_reaction_energy_diagram

    captured = []
    real_savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        title_box = figure.axes[0].title.get_window_extent(renderer)
        for annotation in figure.axes[0].texts:
            if annotation.get_text().startswith("TS "):
                assert not title_box.overlaps(annotation.get_window_extent(renderer))
        captured.append(
            [
                (line.get_xdata().copy(), line.get_ydata().copy())
                for line in figure.axes[0].lines
            ]
        )
        return real_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    config = ReactionPathConfig.from_yaml()
    paths = plot_reaction_energy_diagram(
        [0.0, -0.4, 0.2],
        [0.7, 0.8],
        state_labels=["IS", "Intermediate", "FS"],
        output_prefix=tmp_path / "parabolic_ts",
        config=config,
    )
    assert set(paths) == {"png", "svg"} and all(p.is_file() for p in paths.values())
    curves = [y for x, y in captured[0] if len(x) == config.diagram_curve_points]
    assert len(curves) == 2
    assert curves[0][0] == pytest.approx(0.0)
    assert curves[0][-1] == pytest.approx(-0.4)
    assert max(curves[0]) == pytest.approx(0.7)
    assert max(curves[1]) == pytest.approx(0.8)
    assert curves[1][-1] == pytest.approx(0.2)
    assert all(np.diff(curve, n=2).max() < 0 for curve in curves)


def test_parabolic_diagram_rejects_inconsistent_ts_without_inventing_barrier(tmp_path):
    from arcas.workflows.neb_run import plot_reaction_energy_diagram

    with pytest.raises(ValueError, match="both adjacent"):
        plot_reaction_energy_diagram(
            [0.0, 1.0],
            [0.4],
            state_labels=["IS", "FS"],
            output_prefix=tmp_path / "invalid",
            config=ReactionPathConfig.from_yaml(),
        )
    assert not (tmp_path / "invalid.png").exists()
