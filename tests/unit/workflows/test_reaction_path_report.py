"""모델 없는 중립 report와 기존 NEB wrapper의 출력 계약을 확인한다."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import analyze_reaction_path
from arcas.workflows.reaction_path_report import export_report, plot_diagram


def _summary():
    positions = np.array([[[0, 0, 0]], [[1, 0, 0]], [[2, 0, 0]]], dtype=float)
    return analyze_reaction_path(
        [0.0, 0.8, -0.4],
        positions,
        cell_A=np.eye(3) * 10,
        pbc=[False] * 3,
        mobility_mask=[True],
        config=ReactionPathConfig.from_yaml(),
    )


def test_report_exports_real_profile_and_convergence_in_png_svg(tmp_path):
    summary = _summary()
    paths = export_report(
        summary,
        [
            {"stage_id": "ordinary", "step": 0, "residual": 0.2},
            {"stage_id": "ordinary", "step": 1, "residual": 0.08},
        ],
        output_directory=tmp_path,
        config=ReactionPathConfig.from_yaml(),
        status="converged",
        thresholds={"ordinary": 0.1},
    )
    assert set(paths) == {
        "path_profile",
        "energy_profile_png",
        "energy_profile_svg",
        "convergence_png",
        "convergence_svg",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
    assert summary.forward_path_height_eV == pytest.approx(0.8)
    assert ",0.8," in paths["path_profile"].read_text()


def test_disabled_plots_keep_csv_and_do_not_invent_missing_band(tmp_path):
    config = replace(ReactionPathConfig.from_yaml(), plot_enabled=False)
    assert set(
        export_report(
            _summary(), [], output_directory=tmp_path / "finite", config=config
        )
    ) == {"path_profile"}
    assert (
        export_report(None, [], output_directory=tmp_path / "missing", config=config)
        == {}
    )
    assert not (tmp_path / "missing" / "path_profile.csv").exists()


def test_diagram_is_shared_by_legacy_wrapper(tmp_path):
    from arcas.workflows.neb_run import plot_reaction_energy_diagram

    config = replace(ReactionPathConfig.from_yaml(), plot_formats=("svg",))
    direct = plot_diagram(
        [0, -0.4],
        [0.8],
        state_labels=["IS", "FS"],
        output_prefix=tmp_path / "direct",
        config=config,
    )
    wrapper = plot_reaction_energy_diagram(
        [0, -0.4],
        [0.8],
        state_labels=["IS", "FS"],
        output_prefix=tmp_path / "wrapper",
        config=config,
    )
    assert direct["svg"].is_file() and wrapper["svg"].is_file()


def test_report_imports_only_allowed_arcas_layers():
    import arcas.workflows.reaction_path_report as report

    tree = ast.parse(Path(report.__file__).read_text())
    imported = [
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    assert all(
        not module.startswith("arcas.") or module.startswith("arcas.properties.")
        for module in imported
        if module
    )
