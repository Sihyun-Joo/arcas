"""Verifies path arithmetic, conserved quantum numbers, and independent band settings for a small,
isolated slab configuration.
"""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import analyze_reaction_path


def summarize(energies, positions=None, **kwargs):
    if positions is None:
        positions = np.zeros((len(energies), 1, 3))
        positions[:, 0, 0] = np.arange(len(energies))
    options = dict(
        cell_A=np.eye(3) * 10,
        pbc=[True, True, False],
        mobility_mask=[True],
        config=ReactionPathConfig.from_yaml(),
    )
    options.update(kwargs)
    return analyze_reaction_path(energies, positions, **options)


def test_asymmetric_band_and_reverse_have_consistent_heights():
    forward = summarize([-2, -1.1, -0.4, -1.7, -3])
    reverse = summarize([-3, -1.7, -0.4, -1.1, -2])
    assert forward.forward_path_height_eV == pytest.approx(1.6)
    assert forward.reverse_path_height_eV == pytest.approx(2.6)
    assert forward.reaction_energy_eV == pytest.approx(-1)
    assert (
        forward.forward_path_height_eV - forward.reverse_path_height_eV
        == pytest.approx(-1)
    )
    assert reverse.forward_path_height_eV == forward.reverse_path_height_eV
    assert reverse.reverse_path_height_eV == forward.forward_path_height_eV
    assert reverse.reaction_energy_eV == -forward.reaction_energy_eV
    assert forward.maximum_index == 2
    assert forward.internal_maximum_status == "resolved"
    assert forward.has_internal_maximum


def test_endpoint_maximum_is_observed_zero_not_a_validated_saddle():
    result = summarize([3, 2, 1])
    assert result.forward_path_height_eV == 0
    assert result.reverse_path_height_eV == 2
    assert result.internal_maximum_status == "no_internal_maximum_resolved"
    assert not result.has_internal_maximum
    assert result.maximum_index == 0
    assert "validated_activation_barrier_eV" not in result.to_dict()


def test_plateau_and_separated_ties_preserve_all_candidates():
    plateau = summarize([0, 2, 2, -1])
    assert plateau.maximum_index == 1
    assert plateau.maximum_indices == (1, 2)
    assert plateau.internal_maximum_status == "tied"
    assert plateau.is_plateau
    assert plateau.has_internal_maximum
    separated = summarize([0, 2, 1, 2, 0])
    assert separated.maximum_indices == (1, 3)
    assert not separated.is_plateau


def test_tolerance_never_zero_fills_small_positive_height():
    result = summarize([0, 2e-7, -1])
    assert result.forward_path_height_eV == 2e-7
    assert result.maximum_index == 1
    assert result.maximum_indices == (0, 1)
    assert result.internal_maximum_status == "tied"
    assert not result.has_internal_maximum
    assert result.energies_eV == (0, 2e-7, -1)


def test_coordinates_use_mobile_unwrapped_positions_without_mic_or_mutation():
    positions = np.array(
        [
            [[9.0, 0, 0], [0, 0, 0]],
            [[11.0, 0, 0], [100, 0, 0]],
            [[14.0, 4, 0], [200, 0, 0]],
        ]
    )
    original = positions.copy()
    result = summarize([0, 1, -1], positions, mobility_mask=[True, False])
    assert result.cumulative_displacement_A == (0, 2, 7)
    assert result.coordinate_convention == "unwrapped_mobile_frobenius"
    np.testing.assert_array_equal(positions, original)
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("energies", [None, [], [0, 1], [0, np.nan, 1], [0, np.inf, 1]])
def test_missing_or_nonfinite_energies_are_not_replaced_with_zero(energies):
    with pytest.raises(ValueError):
        analyze_reaction_path(
            energies,
            np.zeros((3, 1, 3)),
            cell_A=np.eye(3),
            pbc=[False] * 3,
            mobility_mask=[True],
            config=ReactionPathConfig.from_yaml(),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"mobility_mask": [False]},
        {"mobility_mask": [1]},
        {"pbc": [1, 1, 0]},
        {"cell_A": [[1, 0, 0]]},
        {"positions": np.zeros((2, 1, 3))},
    ],
)
def test_invalid_geometry_contract_is_rejected(overrides):
    with pytest.raises(ValueError):
        summarize([0, 1, -1], **overrides)


def test_default_config_enables_plot_formats_and_provenance():
    config = ReactionPathConfig.from_yaml()
    assert config.plot_enabled
    assert config.plot_formats == ("png", "pdf", "svg")
    assert config.peak_energy_tolerance_eV == 1e-6
    assert len(config.source_sha256) == 64
    assert config.source_path.endswith("properties/reaction_path.yaml")
    json.dumps(config.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "overrides",
    [
        {"peak_energy_tolerance_eV": 0},
        {"peak_energy_tolerance_eV": True},
        {"peak_energy_tolerance_eV": np.nan},
        {"peak_energy_tolerance_eV": None},
        {"plot_enabled": 1},
        {"plot_formats": ["png", "png"]},
        {"plot_formats": ["jpg"]},
        {"plot_formats": []},
        {"plot_formats": [["png"]]},
    ],
)
def test_invalid_analysis_or_plot_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        replace(ReactionPathConfig.from_yaml(), **overrides)


def test_yaml_unknown_key_is_not_silently_ignored(tmp_path):
    config = ReactionPathConfig.from_yaml()
    document = yaml.safe_load(open(config.source_path))
    document["plot"]["typo"] = 1
    path = tmp_path / "reaction_path.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="missing or unexpected"):
        ReactionPathConfig.from_yaml(path)


_LEGACY_PLOT = {
    "enabled": True,
    "formats": ["png", "svg"],
    "figure_size_inches": [7.0, 4.8],
    "dpi": 180,
    "font_size": 11.0,
    "legend_font_size": 9.0,
    "line_width": 1.5,
    "marker_size": 4.0,
    "path_color": "#475569",
    "maximum_color": "#d62728",
    "grid_alpha": 0.2,
    "diagram_plateau_width": 0.35,
    "diagram_curve_points": 81,
    "diagram_line_style": "--",
    "diagram_vertical_margin": 0.18,
}


def test_schema1_snapshot_and_legacy_manifest_still_load(tmp_path):
    """Discard the plot style key from the deployed snapshot (schema 1) and previous NEB manifest."""
    document = {
        "schema_version": 1,
        "reaction_path": {"peak_energy_tolerance_eV": 1.0e-6},
        "plot": dict(_LEGACY_PLOT),
    }
    path = tmp_path / "reaction_path.yaml"
    path.write_text(yaml.safe_dump(document))
    legacy = ReactionPathConfig.from_yaml(path)
    assert legacy.plot_formats == ("png", "svg")

    manifest = {
        "peak_energy_tolerance_eV": 1.0e-6,
        "plot_enabled": True,
        "plot_formats": ["png", "svg"],
        **{k: v for k, v in _LEGACY_PLOT.items() if k not in {"enabled", "formats"}},
        "source_path": None,
        "source_sha256": None,
    }
    assert ReactionPathConfig.from_dict(manifest).plot_formats == ("png", "svg")
    with pytest.raises(ValueError, match="unknown reaction path config"):
        ReactionPathConfig.from_dict({**manifest, "typo": 1})
    # Schema 2 does not support the style key.
    document["schema_version"] = 2
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="missing or unexpected"):
        ReactionPathConfig.from_yaml(path)


def test_yaml_sequences_are_immutable_copies():
    formats = ["png", "svg"]
    config = replace(ReactionPathConfig.from_yaml(), plot_formats=formats)
    formats.clear()
    assert config.plot_formats == ("png", "svg")
