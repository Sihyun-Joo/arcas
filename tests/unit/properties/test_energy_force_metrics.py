from __future__ import annotations

import numpy as np
import pytest

from arcas.properties.energy_force_metrics import (
    calculate_energy_error_summary,
    calculate_force_error_summary,
)


def test_energy_summary_uses_sevennet_minus_vasp_e0() -> None:
    """Fix the sign and magnitude of the eV/atom error using a small manual example."""

    result = calculate_energy_error_summary(
        [-9.0, -18.0],
        [-10.0, -20.0],
        [2, 4],
    )

    assert result["energy_per_atom_mae_eV"] == pytest.approx(0.5)
    assert result["energy_per_atom_rmse_eV"] == pytest.approx(0.5)
    assert result["energy_per_atom_bias_eV"] == pytest.approx(0.5)
    assert not any(name.startswith("total_energy_") for name in result)


def test_force_summary_respects_mask_and_direction_threshold() -> None:
    """Exclude atoms outside the group mask from the metric and omit small forces from the directional
    statistics.
    """

    sevennet = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0e-8]])
    vasp = np.asarray([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0e-8]])
    result = calculate_force_error_summary(
        sevennet,
        vasp,
        [True, True],
        direction_min_force_norm_eV_A=1.0e-6,
    )

    assert result["n_atoms"] == 2
    assert result["direction_n_atoms"] == 1
    assert result["force_direction_cosine_mean"] == pytest.approx(0.0)
    only_second = calculate_force_error_summary(
        sevennet,
        vasp,
        [False, True],
        direction_min_force_norm_eV_A=1.0e-6,
    )
    assert only_second["direction_metric_status"] == "no_rows"


def test_empty_metric_group_is_explicit() -> None:
    """Do not fill a blank group with NaN values."""

    assert calculate_energy_error_summary([], [], [])["metric_status"] == "no_rows"
    forces = np.zeros((2, 3))
    assert (
        calculate_force_error_summary(forces, forces, [False, False], 1.0e-6)[
            "metric_status"
        ]
        == "no_rows"
    )
