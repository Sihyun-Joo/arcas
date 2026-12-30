"""Checks whether the rendering (render(light·webgl)), charge, and parity match the same timing,
color rules, and input values.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111
from matplotlib.patches import Circle

from arcas.plots.plot_config import RenderConfig
from arcas.properties.charge import (
    bader_net_charges,
    density_difference,
    normal_heights,
    plane_integrated_profile,
)

render = pytest.importorskip("arcas.plots.render")
charge = pytest.importorskip("arcas.plots.charge")
parity = pytest.importorskip("arcas.plots.parity")


@pytest.fixture(scope="module")
def slab() -> Atoms:
    atoms = fcc111("Pt", (2, 2, 3), vacuum=6.0)
    add_adsorbate(atoms, "O", 1.2, "fcc")
    return atoms


@pytest.fixture(scope="module")
def boundary_config() -> RenderConfig:
    """Enable boundary image and disable coupling settings (slab unit style with similar display
    options).
    """
    return replace(RenderConfig.from_yaml(), show_bonds=False, show_boundary_atoms=True)


@pytest.fixture(scope="module")
def ceo2() -> Atoms:
    """Return a CeO2 fluorite conventional cell (12 atoms): Ce is located at the corners and face
    centers.
    """
    return bulk("CeO2", "fluorite", a=5.41, cubic=True)


#: Number of boundary images formed by atoms on the a·b cell face of a Pt(111) 2×2×3 + O slab (1
#: corner atom → 3, 2 face atoms → 1 each).
SLAB_IMAGE_COUNT = 5

#: Number of boundary image sites (vertices Ce → 7, face-centered Ce 3 sites → 1 each) for the
#: CeO2 conventional cell (bulk role).
CEO2_IMAGE_COUNT = 10


def _circles(ax) -> list[Circle]:
    return [patch for patch in ax.patches if isinstance(patch, Circle)]


def _scene_primitives(node, kind: str) -> list[dict]:
    """Collect all primitive objects from the Crystal Toolkit scene JSON where the type is kind."""
    found = []
    if isinstance(node, dict):
        if node.get("type") == kind:
            found.append(node)
        for value in node.values():
            found += _scene_primitives(value, kind)
    elif isinstance(node, list):
        for value in node:
            found += _scene_primitives(value, kind)
    return found


def test_prepare_view_aligns_surface_and_wraps_only_ab(slab) -> None:
    shifted = slab.copy()
    shifted.positions[0] += shifted.cell[0]  # Out of the a direction cell
    view = render.prepare_view(shifted, role="slab")
    # a → +x, a×b → +z
    assert view.cell_A[0, 1:] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert view.cell_A[:2, 2] == pytest.approx([0.0, 0.0], abs=1e-12)
    fractional = view.positions_A @ np.linalg.inv(view.cell_A)
    # The inverse-transformed fractional coordinates retain rounding errors on the order of
    # 1e-16.
    assert ((fractional[:, :2] > -1e-12) & (fractional[:, :2] < 1 - 1e-12)).all()
    # c fractional coordinates are not enclosed.
    original = shifted.cell.scaled_positions(shifted.positions)
    assert fractional[:, 2] == pytest.approx(original[:, 2])
    # Since it's a rigid rotation (between atoms without wrapping), distances remain unchanged.
    plain = render.prepare_view(slab, role="slab")
    assert np.linalg.norm(plain.positions_A[1] - plain.positions_A[2]) == pytest.approx(
        slab.get_distance(1, 2, mic=False), abs=1e-9
    )
    assert view.colors[0] == render.element_colors(["Pt"])[0]


def test_b_edge_view_matches_kit_formula(slab) -> None:
    config = RenderConfig.from_yaml()
    view = render.prepare_view(slab, role="slab", config=config)
    b = view.cell_A[1]
    expected = -np.degrees(np.arctan2(b[1], b[0])) - config.view("slab").yaw_deg
    assert view.azimuth_deg == pytest.approx(expected)
    basis = view.basis
    assert basis @ basis.T == pytest.approx(np.eye(3), abs=1e-12)
    with pytest.raises(ValueError, match="unknown structure role"):
        render.prepare_view(slab, role="primitive")


def test_light_render_sheet(slab, font_ready) -> None:
    sheet = render.render_structure(slab, role="slab", mode="light")
    assert sheet.table.num_rows == len(slab)
    assert sheet.metadata["mode"] == "light"
    assert sheet.metadata["bond_count"] > 0
    with pytest.raises(ValueError, match="one entry per atom"):
        render.prepare_view(slab, colors=["red"])
    with pytest.raises(ValueError, match="mode"):
        render.render_structure(slab, mode="ray")


@pytest.mark.skipif(
    not os.environ.get(render.WEBGL_PYTHON_ENV),
    reason="set ARCAS_WEBGL_PYTHON to the WebGL Python interpreter to run",
)
def test_webgl_render_smoke(slab, font_ready, tmp_path) -> None:
    colors = ["#0072B2"] * (len(slab) - 1) + ["#D55E00"]
    sheet = render.render_structure(
        slab, role="slab", mode="webgl", colors=colors, workdir=tmp_path / "webgl"
    )
    assert sheet.metadata["mode"] == "webgl"
    assert (tmp_path / "webgl" / "render" / "sample.png").is_file()


def test_webgl_requires_python(slab, monkeypatch) -> None:
    monkeypatch.delenv(render.WEBGL_PYTHON_ENV, raising=False)
    view = render.prepare_view(slab)
    with pytest.raises(RuntimeError, match="WebGL Python interpreter"):
        render.render_webgl_png(view)


def test_cell_radius_setting() -> None:
    config = RenderConfig.from_yaml()
    assert config.cell_radius_A is None  # Basic: WebGL is also currently a 1 px line
    assert replace(config, cell_radius_A=0.04).cell_radius_A == pytest.approx(0.04)
    for bad in (0.0, -0.04, True):
        with pytest.raises(ValueError, match="cell_radius_A"):
            replace(config, cell_radius_A=bad)


def test_boundary_settings_are_validated() -> None:
    config = RenderConfig.from_yaml()
    # Keep the default values the same as in the previous figure.
    assert config.show_boundary_atoms is False
    assert config.show_bonds is True
    assert config.boundary_atom_tolerance == pytest.approx(1e-3)
    for bad in (0.0, -1e-3, 0.5, True, float("nan")):
        with pytest.raises(ValueError, match="boundary_atom_tolerance"):
            replace(config, boundary_atom_tolerance=bad)
    with pytest.raises(ValueError, match="show_boundary_atoms"):
        replace(config, show_boundary_atoms="yes")


def test_boundary_images_rule(boundary_config) -> None:
    cell = np.diag([4.0, 4.0, 15.0])
    atoms = Atoms(
        "Cu5",
        scaled_positions=[
            [0.0, 0.5, 0.3],  # (100) facet → +a 1 unit
            [0.0, 0.0, 0.4],  # Corner → +a, +b, +a+b
            [0.9995, 0.5, 0.5],  # 1 plane a → −a 1 unit
            [0.5, 0.5, 0.0],  # c facet → not duplicated
            [0.5, 0.5, 0.6],  # Inner → none
        ],
        cell=cell,
        pbc=True,
    )
    view = render.prepare_view(atoms, role="slab", config=boundary_config)
    indices, positions, shifts = render.boundary_images(view, boundary_config)
    found = [(int(i), tuple(s)) for i, s in zip(indices, shifts.tolist(), strict=True)]
    assert found == [
        (0, (1, 0, 0)),
        (1, (1, 0, 0)),
        (1, (0, 1, 0)),
        (1, (1, 1, 0)),
        (2, (-1, 0, 0)),
    ]
    assert positions[-1] == pytest.approx(view.positions_A[2] - view.cell_A[0])
    # The bulk role copies atoms on the c face (atom 3) also to +c.
    bulk_view = render.prepare_view(atoms, role="bulk", config=boundary_config)
    indices, _, shifts = render.boundary_images(bulk_view, boundary_config)
    assert [
        (int(i), tuple(s)) for i, s in zip(indices, shifts.tolist(), strict=True)
    ] == found[:4] + [(2, (-1, 0, 0)), (3, (0, 0, 1))]
    # If empty but connected, it has a shape that can be attached, regardless of its role.
    off = replace(boundary_config, show_boundary_atoms=False)
    for role in ("slab", "bulk"):
        empty = render.boundary_images(
            render.prepare_view(atoms, role=role, config=off), off
        )
        assert [array.shape for array in empty] == [(0,), (0, 3), (0, 3)]


def test_bulk_boundary_images(ceo2, font_ready) -> None:
    on = replace(RenderConfig.from_yaml(), show_boundary_atoms=True)
    view = render.prepare_view(ceo2, role="bulk", config=on)
    indices, _, shifts = render.boundary_images(view, on)
    # Corner Ce (0th) atoms: 7, face-centered Ce: 3 sites each with 1 atom → total 10. O at 1/4
    # site is not on a face.
    assert len(indices) == CEO2_IMAGE_COUNT
    assert (indices == 0).sum() == 7
    assert {tuple(s) for s in shifts[indices == 0].tolist()} == {
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    }
    plain = render.render_structure(ceo2, role="bulk", mode="light")
    assert len(_circles(plain.axes[0])) == len(ceo2)
    sheet = render.render_structure(ceo2, role="bulk", mode="light", config=on)
    assert len(_circles(sheet.axes[0])) == len(ceo2) + CEO2_IMAGE_COUNT
    assert "a, b and c" in sheet.description
    # The c-direction supercell can be regenerated using the image_c column of the table.
    assert set(sheet.table.column("image_c").to_pylist()) == {0, 1}


def test_light_boundary_images_and_tables(slab, boundary_config, font_ready) -> None:
    plain = render.render_structure(slab, role="slab", mode="light")
    assert len(_circles(plain.axes[0])) == len(slab)
    assert set(plain.table.column("image_a").to_pylist()) == {0}
    assert plain.metadata["boundary_image_count"] == 0

    sheet = render.render_structure(
        slab, role="slab", mode="light", config=boundary_config
    )
    spheres = len(slab) + SLAB_IMAGE_COUNT
    assert len(_circles(sheet.axes[0])) == spheres
    assert sheet.metadata["boundary_image_count"] == SLAB_IMAGE_COUNT
    assert sheet.metadata["bond_count"] == 0
    assert "Sticks" not in sheet.description
    table = sheet.table.to_pylist()
    assert len(table) == spheres
    colors = {row["atom_index"]: row["color"] for row in table[: len(slab)]}
    for row in table[len(slab) :]:
        assert (row["image_a"], row["image_b"]) != (0, 0)
        assert row["color"] == colors[row["atom_index"]]

    # Uses a Bader charge-like charge density function to carry the original atom's q directly
    # into the image row.
    charges = np.linspace(-1.0, 1.0, len(slab))
    bader = charge.plot_bader_charges(slab, charges, render_config=boundary_config)
    rows = bader.table.to_pylist()
    assert len(rows) == spheres
    assert len(_circles(bader.axes[0])) == spheres
    for row in rows:
        assert row["net_charge_e"] == pytest.approx(charges[row["atom_index"]])


def test_webgl_request_carries_display_options(
    slab, boundary_config, monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(render.WEBGL_PYTHON_ENV, sys.executable)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", "stopped by test")

    monkeypatch.setattr(render.subprocess, "run", fake_run)
    view = render.prepare_view(slab, role="slab", config=boundary_config)
    with pytest.raises(RuntimeError, match="stopped by test"):
        render.render_webgl_png(view, config=boundary_config, workdir=tmp_path / "w")
    request = json.loads((tmp_path / "w_request.json").read_text())
    assert request["show_bonds"] is False
    assert (
        request["show_outside_atoms"] is True
    )  # Basic: atoms bonded outside the cell are shown in the diagram
    assert request["show_boundary_atoms"] is True
    assert request["boundary_atom_tolerance"] == boundary_config.boundary_atom_tolerance
    # Also passes light mode-style render.yaml values to the kit (the kit original uses fixed
    # values).
    assert request["wrap_tolerance"] == boundary_config.wrap_tolerance
    assert request["bond_radius_A"] == boundary_config.bond_radius_A
    assert request["show_cell"] is boundary_config.show_cell
    assert request["cell_color"] == "#102332"
    assert request["cell_radius_A"] is None  # Base is a 1 px line
    assert request["colors"] == list(view.colors)
    indices, _, shifts = render.boundary_images(view, boundary_config)
    assert request["boundary_images"] == [
        [index, shift]
        for index, shift in zip(indices.tolist(), shifts.tolist(), strict=True)
    ]
    assert len(request["boundary_images"]) == SLAB_IMAGE_COUNT
    assert calls[0][1].endswith("arcas_webgl.py")


@pytest.mark.skipif(
    not os.environ.get(render.WEBGL_PYTHON_ENV),
    reason="set ARCAS_WEBGL_PYTHON to the WebGL Python interpreter to run",
)
def test_webgl_boundary_images_without_bonds(
    slab, boundary_config, font_ready, tmp_path
) -> None:
    workdir = tmp_path / "webgl"
    # Also check cell hiding (WebGL rendering is slow, so do it once).
    config = replace(boundary_config, show_cell=False)
    sheet = render.render_structure(
        slab, role="slab", mode="webgl", config=config, workdir=workdir
    )
    manifest = sheet.metadata["webgl_manifest"]
    assert manifest["boundary_image_count"] == SLAB_IMAGE_COUNT
    assert manifest["entries"][0]["hidden_cell_lines"] == 12
    scene = json.loads((workdir / "scene" / "sample.scene.json").read_text())
    metadata = json.loads((workdir / "scene" / "sample.metadata.json").read_text())
    # No bonding means no cylindrical (bonding) atoms, and the sphere consists of the original
    # atom plus boundary images.
    assert _scene_primitives(scene, "cylinders") == []
    assert len(_scene_primitives(scene, "spheres")) == len(slab) + SLAB_IMAGE_COUNT
    # The cell group is retained for capture checks, but lines are replaced with a single
    # length-0 line at the atom center to avoid appearing as lines.
    for lines in _scene_primitives(scene, "lines"):
        start, end = lines["positions"]
        assert start == end
    shown = {
        (index, tuple(image))
        for index, image in metadata["displayed_source_indices_and_lattice_images"]
    }
    assert all(image[2] == 0 for _, image in shown)
    view = render.prepare_view(slab, role="slab", config=boundary_config)
    indices, _, shifts = render.boundary_images(view, boundary_config)
    expected = {(index, (0, 0, 0)) for index in range(len(slab))} | {
        (index, tuple(shift))
        for index, shift in zip(indices.tolist(), shifts.tolist(), strict=True)
    }
    assert shown == expected


@pytest.mark.skipif(
    not os.environ.get(render.WEBGL_PYTHON_ENV),
    reason="set ARCAS_WEBGL_PYTHON to the WebGL Python interpreter to run",
)
def test_webgl_follows_render_style(slab, font_ready, tmp_path) -> None:
    config = replace(
        RenderConfig.from_yaml(),
        color_scheme="Jmol",
        bond_radius_A=0.15,
        cell_color="#AA3300",
        cell_radius_A=0.05,
    )
    workdir = tmp_path / "webgl"
    sheet = render.render_structure(
        slab, role="slab", mode="webgl", config=config, workdir=workdir
    )
    scene = json.loads((workdir / "scene" / "sample.scene.json").read_text())
    jmol = render.element_colors(slab.get_chemical_symbols(), "Jmol")
    # Cube: Jmol element colors like in light mode (not Crystal Toolkit basic VESTA).
    atom_colors = {}
    for sphere in _scene_primitives(scene, "spheres"):
        index = int(sphere["tooltip"].split("index:")[1].split()[0])
        assert sphere["color"] == jmol[index]
        for position in sphere["positions"]:
            atom_colors[tuple(position)] = sphere["color"]
    groups = {group["name"]: group for group in scene["contents"]}
    # Bond half: start atom color, radius from render.yaml.
    cylinders = _scene_primitives(groups["bonds"], "cylinders")
    assert cylinders
    for cylinder in cylinders:
        assert cylinder["radius"] == pytest.approx(0.15)
        for pair in cylinder["positionPairs"]:
            assert cylinder["color"] == atom_colors[tuple(pair[0])]
    # cell: Instead of 1 px line, 12 cylindrical cells with radius cell_radius_A and color
    # cell_color.
    assert _scene_primitives(groups["unit_cell"], "lines") == []
    (edges,) = _scene_primitives(groups["unit_cell"], "cylinders")
    assert len(edges["positionPairs"]) == 12
    assert edges["radius"] == pytest.approx(0.05)
    assert edges["color"] == "#aa3300"
    entry = sheet.metadata["webgl_manifest"]["entries"][0]
    assert (
        entry["recolored_bond_halves"] > 0
    )  # O has different colors in VESTA and Jmol.
    assert entry["cell_cylinder_edges"] == 12
    assert entry["cell_color"] == "#aa3300"


@pytest.mark.skipif(
    not os.environ.get(render.WEBGL_PYTHON_ENV),
    reason="set ARCAS_WEBGL_PYTHON to the WebGL Python interpreter to run",
)
def test_webgl_bulk_boundary_and_outside_atoms(ceo2, font_ready, tmp_path) -> None:
    base = RenderConfig.from_yaml()

    def shown(workdir):
        metadata = json.loads((workdir / "scene" / "sample.metadata.json").read_text())
        return {
            (index, tuple(image))
            for index, image in metadata["displayed_source_indices_and_lattice_images"]
        }

    originals = {(index, (0, 0, 0)) for index in range(len(ceo2))}
    # If boundary atoms are disabled, the WebGL bulk will not use a 0.05 copy of Crystal Toolkit
    # (if bonding is disabled, only atoms inside the cell are present).
    render.render_structure(
        ceo2,
        role="bulk",
        mode="webgl",
        config=replace(base, show_bonds=False),
        workdir=tmp_path / "off",
    )
    assert shown(tmp_path / "off") == originals
    # Turn on the atoms bonded outside the cell and turn off those bonded within the cell,
    # leaving only the bonds between 22 atoms (face-centered cubic symmetric) drawn like light.
    config = replace(base, show_boundary_atoms=True, show_outside_atoms=False)
    render.render_structure(
        ceo2, role="bulk", mode="webgl", config=config, workdir=tmp_path / "on"
    )
    view = render.prepare_view(ceo2, role="bulk", config=config)
    indices, _, shifts = render.boundary_images(view, config)
    images = {
        (index, tuple(shift))
        for index, shift in zip(indices.tolist(), shifts.tolist(), strict=True)
    }
    assert shown(tmp_path / "on") == originals | images
    assert len(images) == CEO2_IMAGE_COUNT
    scene = json.loads((tmp_path / "on" / "scene" / "sample.scene.json").read_text())
    groups = {group["name"]: group for group in scene["contents"]}
    assert _scene_primitives(groups["bonds"], "cylinders")


def test_bader_charges_and_coloring(slab, font_ready) -> None:
    symbols = slab.get_chemical_symbols()
    counts = [10.2 if s == "Pt" else 6.8 for s in symbols]
    q = bader_net_charges(counts, symbols, {"Pt": 10.0, "O": 6.0})
    assert q[-1] == pytest.approx(-0.8)
    with pytest.raises(ValueError, match="missing"):
        bader_net_charges(counts, symbols, {"Pt": 10.0})
    sheet = charge.plot_bader_charges(slab, q)
    assert sheet.table.column("net_charge_e").to_pylist() == pytest.approx(q)
    # The most negatively charged O is at one end of the color map.
    colors = sheet.table.column("color").to_pylist()
    assert colors[-1] != colors[0]


def test_charge_profile_integrates_plane(font_ready) -> None:
    cell = np.diag([2.0, 3.0, 10.0])
    rho = np.zeros((4, 4, 10))
    rho[:, :, 2] = 0.5  # One layer: e/Å³
    profile = plane_integrated_profile(rho, cell)
    # λ = 0.5 × area_6 = 3 e/Å, with a thickness of 1 Å per cell, resulting in a total of 3 e
    assert profile.line_density_e_per_A[2] == pytest.approx(3.0)
    assert profile.cumulative_e[-1] == pytest.approx(3.0)
    assert normal_heights([[0, 0, 12.0]], cell) == pytest.approx([2.0])
    with pytest.raises(ValueError, match="same shape"):
        density_difference(rho, [np.zeros((2, 2, 2))])
    sheet = charge.plot_charge_profile(profile, atom_heights_A=[2.0, 5.0])
    assert len(sheet.axes) == 2


def test_charge_isosurface(font_ready) -> None:
    pytest.importorskip("skimage")
    atoms = Atoms("Pt", positions=[[2.0, 2.0, 2.0]], cell=np.diag([4.0] * 3), pbc=True)
    grid = np.linspace(0, 1, 16, endpoint=False)
    x, y, z = np.meshgrid(grid, grid, grid, indexing="ij")
    rho = 0.01 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) / 0.02)
    sheet = charge.plot_charge_isosurface(atoms, rho - 0.004 * (z > 0.8), role="bulk")
    signs = set(sheet.table.column("sign").to_pylist())
    assert signs == {1, -1}
    with pytest.raises(ValueError, match="no isosurface"):
        charge.plot_charge_isosurface(atoms, np.zeros_like(rho), role="bulk")


def test_parity_plot_table(font_ready) -> None:
    sheet = parity.plot_parity(
        [0.0, 1.0, 2.0],
        [0.1, 0.9, 2.2],
        ["a", "a", "b"],
        axis_limits=(-0.5, 2.5),
        x_label="DFT",
        y_label="MLIP",
        width_mm=60.0,
        height_mm=60.0,
        marker_area_pt2=4.0,
        marker_alpha=0.8,
    )
    assert sheet.axes[0].get_xlim() == pytest.approx((-0.5, 2.5))
    assert sheet.table.column("y").to_pylist() == pytest.approx([0.1, 0.9, 2.2])
