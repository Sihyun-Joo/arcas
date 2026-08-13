"""SevenNet–VASP energy/force 차이를 계산하는 저장·plotting 독립 순수 함수."""

from __future__ import annotations

from typing import Any

import numpy as np


def _summary(values: np.ndarray) -> tuple[float, float, float]:
    """1차원 error 배열의 ``(MAE, RMSE, bias)``를 반환한다."""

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
    """SevenNet과 VASP E0의 원자당 energy 오차만 요약한다.

    입력값
    ------
    sevennet_energies_eV, vasp_e0_energies_eV
        같은 구조 순서의 1차원 energy 배열.
    atom_counts
        각 구조의 양의 원자 수.

    기능
    ----
    엔진이 반환한 total energy를 각 구조의 원자 수로 정확히 한 번 나눈 뒤,
    ``error/atom = SevenNet/atom - VASP(E0)/atom``의 MAE/RMSE/bias를 계산합니다.
    raw total energy는 storage 계층에 별도로 보존하며 validation metric으로 쓰지 않습니다.

    반환값
    ------
    Parquet/YAML에 바로 넣을 수 있는 scalar dictionary. 빈 입력은 NaN을 정상값처럼
    만들지 않고 ``metric_status='no_rows'``로 반환합니다.
    """

    sevennet = np.asarray(sevennet_energies_eV, dtype=float)
    vasp = np.asarray(vasp_e0_energies_eV, dtype=float)
    counts = np.asarray(atom_counts, dtype=int)
    if sevennet.ndim != 1 or vasp.shape != sevennet.shape or counts.shape != sevennet.shape:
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
    """선택 원자의 force component/vector/direction 오차를 요약한다.

    입력값
    ------
    sevennet_forces_eV_A, vasp_forces_eV_A
        마지막 축이 Cartesian 3성분인 같은 shape의 배열.
    selected_atoms_mask
        force 배열의 마지막 축을 제외한 shape와 같은 bool mask. tag/원소 group은
        workflow가 이 mask를 만들어 같은 함수를 반복 호출합니다.
    direction_min_force_norm_eV_A
        두 engine force norm이 모두 이 값 이상인 원자에서만 방향 cosine을 정의합니다.

    반환값
    ------
    component MAE/RMSE/bias, 원자별 vector error norm과 direction cosine 통계.
    선택 원자가 없으면 ``no_rows``, 방향을 정의할 원자가 없으면 direction status만
    ``no_rows``로 명시합니다.
    """

    if direction_min_force_norm_eV_A <= 0:
        raise ValueError("direction force norm threshold must be positive")
    sevennet = np.asarray(sevennet_forces_eV_A, dtype=float)
    vasp = np.asarray(vasp_forces_eV_A, dtype=float)
    mask = np.asarray(selected_atoms_mask, dtype=bool)
    if sevennet.shape != vasp.shape or sevennet.ndim < 2 or sevennet.shape[-1] != 3:
        raise ValueError("force arrays must have equal shape (..., 3)")
    if mask.shape != sevennet.shape[:-1]:
        raise ValueError("selected_atoms_mask shape must equal force shape without Cartesian axis")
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
