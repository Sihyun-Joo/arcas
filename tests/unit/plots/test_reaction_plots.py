"""Verifies whether the electrocatalysis·reaction_path plot preserves properties values and
displays them both in the plot and as a table.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from arcas.plots.plot_config import (
    FreeEnergyDiagramConfig,
    ReactionPathPlotConfig,
    VolcanoConfig,
)
from arcas.properties.electrocatalysis import (
    calculate_overpotentials,
    volcano_overpotential,
)
from arcas.properties.property_config import ElectrocatalysisConfig, ReactionPathConfig
from arcas.properties.reaction_path import analyze_reaction_path

electrocatalysis = pytest.importorskip("arcas.plots.electrocatalysis")
reaction_path = pytest.importorskip("arcas.plots.reaction_path")


@pytest.fixture(scope="module")
def physics() -> ElectrocatalysisConfig:
    return ElectrocatalysisConfig.from_yaml()


def _result(physics, shift=0.0):
    return calculate_overpotentials(
        {"H": -0.1, "O": 2.0 + shift, "OH": 1.0, "OOH": 3.5}, config=physics
    )


def test_free_energy_diagram_table_matches_properties(physics, font_ready) -> None:
    result = _result(physics)
    sheet = electrocatalysis.plot_free_energy_diagram(result, physics)
    assert len(sheet.axes) == 6
    assert [ax.get_title() for ax in sheet.axes[:2]] == ["HER, solv", "HER, nonsolv"]
    rows = sheet.table.to_pylist()
    oer = result.path("oer", "solv")
    at_eq = [
        row["free_energy_eV"]
        for row in rows
        if row["reaction"] == "oer"
        and row["correction"] == "solv"
        and row["potential_V"] == physics.equilibrium_potential("oer")
    ]
    assert at_eq == pytest.approx(
        oer.free_energies_at_potential(physics.equilibrium_potential("oer"))
    )
    # The equilibrium potential of HER is 0 V, so only one line is plotted.
    assert {row["potential_V"] for row in rows if row["reaction"] == "her"} == {0.0}
    # Unicode subscripts of state names are converted to subscript notation in formulas.
    labels = [tick.get_text() for tick in sheet.axes[2].get_xticklabels()]
    assert "O$_2$ + *" in labels


def test_free_energy_diagram_without_hydrogen_has_two_rows(physics, font_ready) -> None:
    result = calculate_overpotentials({"O": 2.0, "OH": 1.0, "OOH": 3.5}, config=physics)
    sheet = electrocatalysis.plot_free_energy_diagram(result, physics)
    assert len(sheet.axes) == 4


def test_free_energy_diagram_config_validation(tmp_path) -> None:
    path = FreeEnergyDiagramConfig.from_yaml().source_path
    document = yaml.safe_load(open(path, encoding="utf-8"))
    document["free_energy_diagram"]["show_zero_potential"] = False
    document["free_energy_diagram"]["show_equilibrium_potential"] = False
    target = tmp_path / "electrocatalysis.yaml"
    target.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one potential"):
        FreeEnergyDiagramConfig.from_yaml(target)
    document = yaml.safe_load(open(path, encoding="utf-8"))
    document["volcano"]["typo"] = 1
    target.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected"):
        VolcanoConfig.from_yaml(target)


def test_volcano_points_and_line(physics, font_ready) -> None:
    results = {"A": _result(physics), "B": _result(physics, shift=0.4)}
    sheet = electrocatalysis.plot_volcano(results, "oer", "solv", physics)
    rows = sheet.table.to_pylist()
    points = {row["name"]: row for row in rows if row["kind"] == "catalyst"}
    assert points["A"]["overpotential_V"] == pytest.approx(
        results["A"].overpotential_oer_solv
    )
    line = [row for row in rows if row["kind"] == "limit_line"]
    x = np.array([row["descriptor_eV"] for row in line])
    y = np.array([row["overpotential_V"] for row in line])
    assert y == pytest.approx(volcano_overpotential(x, "oer", config=physics))
    # The top c/2 must be within the horizontal range to exhibit a volcano shape.
    assert x.min() < physics.ooh_oh_scaling_eV / 2 < x.max()
    with pytest.raises(ValueError, match="at least one"):
        electrocatalysis.plot_volcano({}, "oer", "solv", physics)


def test_path_profile_and_convergence_tables(font_ready) -> None:
    positions = np.array([[[0, 0, 0]], [[1, 0, 0]], [[2, 0, 0]]], dtype=float)
    summary = analyze_reaction_path(
        [0.0, 0.8, -0.4],
        positions,
        cell_A=np.eye(3) * 10,
        pbc=[False] * 3,
        mobility_mask=[True],
        config=ReactionPathConfig.from_yaml(),
    )
    sheet = reaction_path.plot_path_profile(summary, status="converged")
    assert sheet.table.column("relative_energy_eV").to_pylist() == pytest.approx(
        [0.0, 0.8, -0.4]
    )
    assert "converged" in sheet.description
    history = [
        {"stage_id": "ordinary", "step": 0, "residual": 0.2},
        {"stage_id": "ordinary", "step": 1, "residual": 0.05},
    ]
    convergence = reaction_path.plot_convergence_history(
        history, thresholds={"ordinary": 0.1}
    )
    assert convergence.axes[0].get_yscale() == "log"
    with pytest.raises(ValueError, match="empty"):
        reaction_path.plot_convergence_history([])


def test_reaction_diagram_keeps_ts_heights(font_ready) -> None:
    sheet = reaction_path.plot_reaction_diagram(
        [0.0, -0.4], [0.8], state_labels=["IS", "FS"]
    )
    rows = sheet.table.to_pylist()
    assert [row["energy_eV"] for row in rows] == pytest.approx([0.0, -0.4, 0.8])
    points = ReactionPathPlotConfig.from_yaml().diagram_curve_points
    curves = [line for line in sheet.axes[0].lines if len(line.get_xdata()) == points]
    assert max(curves[0].get_ydata()) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="TS height"):
        reaction_path.check_diagram_inputs([0.0, -0.4], [-1.0], ["IS", "FS"])
