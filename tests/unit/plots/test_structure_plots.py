"""render(light·webgl), charge, parity 그림이 같은 시점·색 규칙과 입력값을 지키는지 검사한다."""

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
    """경계 이미지를 켜고 결합을 끈 설정(slab unit 스키매틱과 같은 표시 옵션)."""
    return replace(RenderConfig.from_yaml(), show_bonds=False, show_boundary_atoms=True)


@pytest.fixture(scope="module")
def ceo2() -> Atoms:
    """CeO2 fluorite conventional cell(원자 12개): Ce가 꼭짓점·면 중심에 있다."""
    return bulk("CeO2", "fluorite", a=5.41, cubic=True)


#: Pt(111) 2×2×3 + O slab에서 a·b 셀 면 위 원자가 만드는 경계 이미지 수(모서리 원자 1개 → 3, 면 원자 2개 → 1씩).
SLAB_IMAGE_COUNT = 5

#: CeO2 conventional cell(bulk 역할)의 경계 이미지 수(꼭짓점 Ce → 7, 면 중심 Ce 3개 → 1씩).
CEO2_IMAGE_COUNT = 10


def _circles(ax) -> list[Circle]:
    return [patch for patch in ax.patches if isinstance(patch, Circle)]


def _scene_primitives(node, kind: str) -> list[dict]:
    """Crystal Toolkit scene JSON에서 ``type``이 ``kind``인 primitive를 모두 모은다."""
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
    shifted.positions[0] += shifted.cell[0]  # a 방향으로 한 cell 밖
    view = render.prepare_view(shifted, role="slab")
    # a → +x, a×b → +z
    assert view.cell_A[0, 1:] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert view.cell_A[:2, 2] == pytest.approx([0.0, 0.0], abs=1e-12)
    fractional = view.positions_A @ np.linalg.inv(view.cell_A)
    # 역행렬로 되돌린 분수좌표에는 1e-16 수준 반올림이 남는다.
    assert ((fractional[:, :2] > -1e-12) & (fractional[:, :2] < 1 - 1e-12)).all()
    # c 분수좌표는 감싸지 않는다.
    original = shifted.cell.scaled_positions(shifted.positions)
    assert fractional[:, 2] == pytest.approx(original[:, 2])
    # 강체 회전이므로 (감싸기가 필요 없는 원자 사이) 거리는 그대로다.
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
    reason="set ARCAS_WEBGL_PYTHON to the SCALAR rendering Python to run",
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
    with pytest.raises(RuntimeError, match="SCALAR rendering Python"):
        render.render_webgl_png(view)


def test_cell_radius_setting() -> None:
    config = RenderConfig.from_yaml()
    assert config.cell_radius_A is None  # 기본: webgl도 지금처럼 1 px 선
    assert replace(config, cell_radius_A=0.04).cell_radius_A == pytest.approx(0.04)
    for bad in (0.0, -0.04, True):
        with pytest.raises(ValueError, match="cell_radius_A"):
            replace(config, cell_radius_A=bad)


def test_boundary_settings_are_validated() -> None:
    config = RenderConfig.from_yaml()
    # 기본값은 이전 그림과 같게 둔다.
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
            [0.0, 0.5, 0.3],  # a 면 → +a 1개
            [0.0, 0.0, 0.4],  # 모서리 → +a, +b, +a+b
            [0.9995, 0.5, 0.5],  # 1 쪽 a 면 → −a 1개
            [0.5, 0.5, 0.0],  # c 면 → 복제하지 않음
            [0.5, 0.5, 0.6],  # 안쪽 → 없음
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
    # bulk 역할은 c 면 위 원자(3번)도 +c로 복제한다.
    bulk_view = render.prepare_view(atoms, role="bulk", config=boundary_config)
    indices, _, shifts = render.boundary_images(bulk_view, boundary_config)
    assert [
        (int(i), tuple(s)) for i, s in zip(indices, shifts.tolist(), strict=True)
    ] == found[:4] + [(2, (-1, 0, 0)), (3, (0, 0, 1))]
    # 꺼져 있으면 역할과 관계없이 비어 있되 이어 붙일 수 있는 모양이다.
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
    # 꼭짓점 Ce(0번)는 7개, 면 중심 Ce 3개는 1개씩 → 10개. O(1/4 자리)는 면 위가 아니다.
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
    assert "a·b·c 방향" in sheet.description
    # 표의 image_c 열로 c 방향 복제도 다시 그릴 수 있다.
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
    assert "막대" not in sheet.description
    table = sheet.table.to_pylist()
    assert len(table) == spheres
    colors = {row["atom_index"]: row["color"] for row in table[: len(slab)]}
    for row in table[len(slab) :]:
        assert (row["image_a"], row["image_b"]) != (0, 0)
        assert row["color"] == colors[row["atom_index"]]

    # Bader 표도 같은 표 함수를 써서 이미지 행에 원래 원자의 q를 그대로 싣는다.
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
    assert request["show_outside_atoms"] is True  # 기본: cell 밖 결합 원자도 그림
    assert request["show_boundary_atoms"] is True
    assert request["boundary_atom_tolerance"] == boundary_config.boundary_atom_tolerance
    # light mode와 같은 render.yaml 스타일 값도 kit에 넘긴다(kit 원본은 고정값).
    assert request["wrap_tolerance"] == boundary_config.wrap_tolerance
    assert request["bond_radius_A"] == boundary_config.bond_radius_A
    assert request["show_cell"] is boundary_config.show_cell
    assert request["cell_color"] == "#102332"
    assert request["cell_radius_A"] is None  # 기본은 1 px 선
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
    reason="set ARCAS_WEBGL_PYTHON to the SCALAR rendering Python to run",
)
def test_webgl_boundary_images_without_bonds(
    slab, boundary_config, font_ready, tmp_path
) -> None:
    workdir = tmp_path / "webgl"
    # cell 숨김도 함께 확인한다(webgl 렌더는 느리므로 한 번에).
    config = replace(boundary_config, show_cell=False)
    sheet = render.render_structure(
        slab, role="slab", mode="webgl", config=config, workdir=workdir
    )
    manifest = sheet.metadata["webgl_manifest"]
    assert manifest["boundary_image_count"] == SLAB_IMAGE_COUNT
    assert manifest["entries"][0]["hidden_cell_lines"] == 12
    scene = json.loads((workdir / "scene" / "sample.scene.json").read_text())
    metadata = json.loads((workdir / "scene" / "sample.metadata.json").read_text())
    # 결합이 없으므로 원기둥(결합)은 0개이고, 구는 원래 원자 + 경계 이미지다.
    assert _scene_primitives(scene, "cylinders") == []
    assert len(_scene_primitives(scene, "spheres")) == len(slab) + SLAB_IMAGE_COUNT
    # cell 그룹은 캡처 검사 때문에 남기되, 선은 원자 중심의 길이 0 선 하나로 바꿔 보이지 않게 한다.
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
    reason="set ARCAS_WEBGL_PYTHON to the SCALAR rendering Python to run",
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
    # 구: light mode와 같은 Jmol 원소 색(Crystal Toolkit 기본 VESTA가 아님).
    atom_colors = {}
    for sphere in _scene_primitives(scene, "spheres"):
        index = int(sphere["tooltip"].split("index:")[1].split()[0])
        assert sphere["color"] == jmol[index]
        for position in sphere["positions"]:
            atom_colors[tuple(position)] = sphere["color"]
    groups = {group["name"]: group for group in scene["contents"]}
    # 결합 반쪽: 시작 원자의 색, render.yaml의 반지름.
    cylinders = _scene_primitives(groups["bonds"], "cylinders")
    assert cylinders
    for cylinder in cylinders:
        assert cylinder["radius"] == pytest.approx(0.15)
        for pair in cylinder["positionPairs"]:
            assert cylinder["color"] == atom_colors[tuple(pair[0])]
    # cell: 1 px 선 대신 cell_radius_A 반지름의 cell_color 원기둥 12개.
    assert _scene_primitives(groups["unit_cell"], "lines") == []
    (edges,) = _scene_primitives(groups["unit_cell"], "cylinders")
    assert len(edges["positionPairs"]) == 12
    assert edges["radius"] == pytest.approx(0.05)
    assert edges["color"] == "#aa3300"
    entry = sheet.metadata["webgl_manifest"]["entries"][0]
    assert entry["recolored_bond_halves"] > 0  # O는 VESTA와 Jmol 색이 다르다
    assert entry["cell_cylinder_edges"] == 12
    assert entry["cell_color"] == "#aa3300"


@pytest.mark.skipif(
    not os.environ.get(render.WEBGL_PYTHON_ENV),
    reason="set ARCAS_WEBGL_PYTHON to the SCALAR rendering Python to run",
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
    # 경계 원자를 끄면 webgl bulk도 Crystal Toolkit의 0.05 복제를 쓰지 않는다(결합도 끄면 cell 안 원자만).
    render.render_structure(
        ceo2,
        role="bulk",
        mode="webgl",
        config=replace(base, show_bonds=False),
        workdir=tmp_path / "off",
    )
    assert shown(tmp_path / "off") == originals
    # 켜고 cell 밖 결합 원자를 끄면 light와 같은 22개(대칭 입방체)에 그려진 원자끼리의 결합만 남는다.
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
    # 가장 음전하인 O는 색 지도의 한쪽 끝 색이다.
    colors = sheet.table.column("color").to_pylist()
    assert colors[-1] != colors[0]


def test_charge_profile_integrates_plane(font_ready) -> None:
    cell = np.diag([2.0, 3.0, 10.0])
    rho = np.zeros((4, 4, 10))
    rho[:, :, 2] = 0.5  # 한 층에 e/Å³
    profile = plane_integrated_profile(rho, cell)
    # λ = 0.5 × 면적 6 = 3 e/Å, 두께 1 Å 한 칸이므로 누적 3 e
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
