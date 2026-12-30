"""Pure, standalone, independent functions for calculating SevenNet–VASP energy/force differences,
including storage and plotting.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _summary(values: np.ndarray) -> tuple[float, float, float]:
    """Return the tuple (MAE, RMSE, bias) of the 1D error array."""

    return (
        float(np.mean(np.abs(values))),
        float(np.sqrt(np.mean(values * values))),
        float(np.mean(values)),
    )


def calculate_energy_error_summary(
    sevennet_energies_eV,
    vasp_e0_energies_eV,
    atom_counts,
) -> dict[str, Any]:
    """Summarize the atomic energy error between SevenNet and VASP E0.

    Parameters
    ----------
    sevennet_energies_eV, vasp_e0_energies_eV
        One-dimensional energy array with the same structural order.
    atom_counts
        The number of positive atoms in each structure.

    Behavior
    --------
    Computes MAE/RMSE/bias of error/atom = SevenNet/atom - VASP(E0)/atom by dividing the total
    energy returned by the engine by the number of atoms in each structure exactly once. The raw
    total energy is stored separately and is not used as a validation metric.

    Returns
    -------
    A scalar dictionary suitable for direct insertion into Parquet or YAML. Empty input returns
    `metric_status='no_rows'` without treating NaN as a valid value.
    """

    sevennet = np.asarray(sevennet_energies_eV, dtype=float)
    vasp = np.asarray(vasp_e0_energies_eV, dtype=float)
    counts = np.asarray(atom_counts, dtype=int)
    if (
        sevennet.ndim != 1
        or vasp.shape != sevennet.shape
        or counts.shape != sevennet.shape
    ):
        raise ValueError("energy arrays and atom_counts must have equal 1D shape")
    if len(sevennet) == 0:
        return {"metric_status": "no_rows", "n": 0}
    if not np.isfinite(sevennet).all() or not np.isfinite(vasp).all():
        raise ValueError("energy arrays must be finite")
    if np.any(counts < 1):
        raise ValueError("atom_counts must be positive")
    per_atom_error = (sevennet - vasp) / counts
    per_atom_mae, per_atom_rmse, per_atom_bias = _summary(per_atom_error)
    return {
        "metric_status": "ok",
        "n": int(len(sevennet)),
        "error_definition": "sevennet_minus_vasp_e0_per_atom",
        "energy_per_atom_mae_eV": per_atom_mae,
        "energy_per_atom_rmse_eV": per_atom_rmse,
        "energy_per_atom_bias_eV": per_atom_bias,
    }


def calculate_force_error_summary(
    sevennet_forces_eV_A,
    vasp_forces_eV_A,
    selected_atoms_mask,
    direction_min_force_norm_eV_A: float,
) -> dict[str, Any]:
    """Summarize the force component/vector/direction error of selected atoms.

    Parameters
    ----------
    sevennet_forces_eV_A, vasp_forces_eV_A
        Array with the same shape and Cartesian 3-component last axis.
    selected_atoms_mask
        Boolean mask with the same shape as the force array except for the last axis.
        tag/element group triggers the workflow to generate this mask and repeatedly calls the
        same function.
    direction_min_force_norm_eV_A
        The direction cosine is defined only for atoms where both engine force norms are greater
        than or equal to this value.

    Returns
    -------
    Component MAE/RMSE/bias, atomic vector error norm and direction cosine statistics. If no
    atoms are selected, set to ``no_rows``; if no atoms define a direction, only indicate
    direction status as ``no_rows``.
    """

    if direction_min_force_norm_eV_A <= 0:
        raise ValueError("direction force norm threshold must be positive")
    sevennet = np.asarray(sevennet_forces_eV_A, dtype=float)
    vasp = np.asarray(vasp_forces_eV_A, dtype=float)
    mask = np.asarray(selected_atoms_mask, dtype=bool)
    if sevennet.shape != vasp.shape or sevennet.ndim < 2 or sevennet.shape[-1] != 3:
        raise ValueError("force arrays must have equal shape (..., 3)")
    if mask.shape != sevennet.shape[:-1]:
        raise ValueError(
            "selected_atoms_mask shape must equal force shape without Cartesian axis"
        )
    if not np.isfinite(sevennet).all() or not np.isfinite(vasp).all():
        raise ValueError("force arrays must be finite")
    selected_sevennet = sevennet[mask]
    selected_vasp = vasp[mask]
    if len(selected_sevennet) == 0:
        return {"metric_status": "no_rows", "n_atoms": 0, "n_components": 0}

    component_error = (selected_sevennet - selected_vasp).reshape(-1)
    component_mae, component_rmse, component_bias = _summary(component_error)
    vector_error_norm = np.linalg.norm(selected_sevennet - selected_vasp, axis=1)
    vector_mae = float(np.mean(vector_error_norm))
    vector_rmse = float(np.sqrt(np.mean(vector_error_norm * vector_error_norm)))

    sevennet_norm = np.linalg.norm(selected_sevennet, axis=1)
    vasp_norm = np.linalg.norm(selected_vasp, axis=1)
    direction_mask = (sevennet_norm >= direction_min_force_norm_eV_A) & (
        vasp_norm >= direction_min_force_norm_eV_A
    )
    result: dict[str, Any] = {
        "metric_status": "ok",
        "n_atoms": int(len(selected_sevennet)),
        "n_components": int(component_error.size),
        "error_definition": "sevennet_minus_vasp",
        "force_component_mae_eV_A": component_mae,
        "force_component_rmse_eV_A": component_rmse,
        "force_component_bias_eV_A": component_bias,
        "force_vector_error_norm_mean_eV_A": vector_mae,
        "force_vector_error_norm_rmse_eV_A": vector_rmse,
        "direction_min_force_norm_eV_A": float(direction_min_force_norm_eV_A),
        "direction_n_atoms": int(np.count_nonzero(direction_mask)),
    }
    if not np.any(direction_mask):
        result["direction_metric_status"] = "no_rows"
        return result
    cosine = np.sum(
        selected_sevennet[direction_mask] * selected_vasp[direction_mask], axis=1
    ) / (sevennet_norm[direction_mask] * vasp_norm[direction_mask])
    cosine = np.clip(cosine, -1.0, 1.0)
    result.update(
        {
            "direction_metric_status": "ok",
            "force_direction_cosine_mean": float(np.mean(cosine)),
            "force_direction_cosine_median": float(np.median(cosine)),
        }
    )
    return result
