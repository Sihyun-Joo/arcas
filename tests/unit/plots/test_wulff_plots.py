"""Checks whether the Wulff geometry (properties and plots) preserves the same facet and area and
works with view options.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from arcas.plots.plot_config import WulffPlotConfig
from arcas.properties.property_config import PropertyConfig
from arcas.properties.wulff import (
    FAIL_NEGATIVE_GAMMA,
    FacetEnergy,
    build_wulff_result,
    wulff_geometry,
)

wulff_plot = pytest.importorskip("arcas.plots.wulff")

_PT_GAMMA = {(1, 0, 0): 1.86, (1, 1, 1): 1.49, (1, 1, 0): 1.95}


@pytest.fixture(scope="module")
def wulff_config():
    return PropertyConfig.from_yaml().wulff


@pytest.fixture(scope="module")
def geometry(wulff_config):
    return wulff_geometry(
        spacegroup=225,
        conventional_cell=np.eye(3) * 3.92,
        facets=_PT_GAMMA,
        config=wulff_config,
    )


def test_geometry_matches_wulff_result(geometry, wulff_config) -> None:
    facets = [
        FacetEnergy(miller=m, t_idx=1, shift=0.0, surface_id=str(m), gamma=g)
        for m, g in _PT_GAMMA.items()
    ]
    result = build_wulff_result(
        bulk_id="pt",
        spacegroup=225,
        conventional_cell=np.eye(3) * 3.92,
        facets=facets,
        config=wulff_config,
    ).to_dict()
    assert sum(geometry.area_fractions) == pytest.approx(1.0, abs=1e-6)
    stable = {m: a for m, a in zip(geometry.families, geometry.area_fractions) if a > 0}
    assert sorted(stable.values()) == pytest.approx(sorted(result["stable_area"]))
    # Truncated octahedron facet: {111} 8-face + {100} 6-face, all equivalent Miller indices are
    # different.
    assert len(geometry.facets) == 14
    assert len({facet.miller for facet in geometry.facets}) == 14
    for facet in geometry.facets:
        offsets = (facet.vertices - facet.vertices.mean(axis=0)) @ facet.normal
        assert offsets == pytest.approx(0.0, abs=1e-9)
        # The vertex is oriented counterclockwise when viewed from outside.
        v = facet.vertices
        assert np.dot(np.cross(v[1] - v[0], v[2] - v[0]), facet.normal) > 0
        # Equivalent indices are parallel to the normal (cubic case).
        assert np.allclose(np.cross(np.asarray(facet.miller, float), facet.normal), 0)


def test_geometry_rejects_unbuildable_input(wulff_config) -> None:
    with pytest.raises(ValueError, match=FAIL_NEGATIVE_GAMMA):
        wulff_geometry(
            spacegroup=225,
            conventional_cell=np.eye(3),
            facets={(1, 0, 0): -0.1, (1, 1, 1): 1.0},
            config=wulff_config,
        )


def test_camera_frame_and_view_options(geometry) -> None:
    config = WulffPlotConfig.from_yaml()
    along_111 = dataclasses.replace(config, view_direction=(1, 1, 1))
    frame = wulff_plot.camera_frame(geometry, along_111)
    assert frame @ frame.T == pytest.approx(np.eye(3), abs=1e-12)
    assert frame[2] == pytest.approx(np.ones(3) / np.sqrt(3))
    # right × up = view (right-handed coordinate system)
    assert np.cross(frame[0], frame[1]) == pytest.approx(frame[2])
    with pytest.raises(ValueError, match="parallel"):
        wulff_plot.camera_frame(
            geometry, dataclasses.replace(config, view_direction=(0, 0, 1))
        )
    angled = dataclasses.replace(
        config, view_direction=None, elevation_deg=90.0, azimuth_deg=0.0,
        up_direction=(0, 1, 0),
    )  # fmt: skip
    assert wulff_plot.camera_frame(geometry, angled)[2] == pytest.approx([0, 0, 1])


def test_plot_options(geometry, font_ready) -> None:
    config = WulffPlotConfig.from_yaml()
    sheet = wulff_plot.plot_wulff(geometry, config=config)
    assert sheet.metadata["shadow_drawn"] is True
    visible = {row["facet_id"] for row in sheet.table.to_pylist() if row["visible"]}
    # At the [111] projection, exactly half of the 14 facets (the front 7 facets) are visible.
    front = wulff_plot.plot_wulff(
        geometry, config=dataclasses.replace(config, view_direction=(1, 1, 1))
    )
    assert len({r["facet_id"] for r in front.table.to_pylist() if r["visible"]}) == 7
    assert 0 < len(visible) < 14
    plain = wulff_plot.plot_wulff(
        geometry,
        config=dataclasses.replace(
            config, shadow=False, projection="perspective", perspective_distance=3.0
        ),
    )
    assert plain.metadata["shadow_drawn"] is False
    gamma = wulff_plot.plot_wulff(
        geometry,
        config=dataclasses.replace(config, color_mode="gamma", label_facets=True),
    )
    assert len(gamma.axes) == 2  # Figure + color bar
    labels = [text.get_text() for text in gamma.axes[0].texts]
    assert labels and all(label.startswith("$(") for label in labels)


def test_miller_label_uses_overbars() -> None:
    assert wulff_plot.miller_label((1, -1, 0)) == r"$\{1\bar{1}0\}$"
    assert wulff_plot.miller_label((1, 1, 1), family=False) == "$(111)$"
