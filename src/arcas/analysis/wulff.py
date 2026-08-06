"""Miller별 대표 γ에서 Wulff shape와 hull energy를 계산합니다."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from pymatgen.analysis.wulff import WulffShape
from pymatgen.core import Lattice

from arcas.analysis.settings import WulffConfig
from arcas.structures.millers import transform_miller_index


def _miller_text(miller: tuple[int, int, int]) -> str:
    return f"({miller[0]},{miller[1]},{miller[2]})"


@dataclass(frozen=True, slots=True)
class FacetEnergy:
    """Wulff 입력이 되는 한 termination의 계산 γ와 구조 provenance."""

    miller: tuple[int, int, int]
    t_idx: int
    shift: float
    surface_id: str
    gamma_J_m2: float

    def __post_init__(self) -> None:
        if len(self.miller) != 3 or not any(self.miller):
            raise ValueError("FacetEnergy requires a non-zero Miller triple")
        if self.t_idx < 1:
            raise ValueError("ARCAS t_idx must start at 1")


@dataclass(frozen=True, slots=True)
class WulffResult:
    """한 Bulk의 Wulff scalar와 stable/unstable Miller별 raw 값."""

    values: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Parquet/JSON에 바로 저장할 독립적인 dictionary를 반환합니다."""

        return dict(self.values)


def _cartesian_normal(lattice_matrix: np.ndarray, miller) -> np.ndarray:
    reciprocal = np.linalg.inv(lattice_matrix).T
    normal = np.asarray(miller, dtype=float) @ reciprocal
    return normal / float(np.linalg.norm(normal))


def _gamma_hull(points: np.ndarray, lattice_matrix: np.ndarray, miller) -> float:
    normal = _cartesian_normal(lattice_matrix, miller)
    return float(np.max(points @ normal))


def _uses_r_trigonal_basis(
    spacegroup: int,
    conventional_cell: np.ndarray,
    config: WulffConfig,
) -> bool:
    if int(spacegroup) not in config.r_trigonal_spacegroups:
        return False
    lengths = np.linalg.norm(conventional_cell, axis=1)
    return (
        abs(float(lengths[0] - lengths[2]))
        >= config.rhombohedral_length_tolerance_A
    )


def build_wulff_result(
    *,
    bulk_id: str,
    spacegroup: int,
    conventional_cell: np.ndarray,
    facets: Sequence[FacetEnergy],
    config: WulffConfig,
) -> WulffResult:
    """모든 termination γ에서 Miller 대표값과 Wulff raw column을 만듭니다."""

    cell = np.asarray(conventional_cell, dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("conventional_cell must be a finite 3x3 matrix")
    if not facets:
        raise ValueError("at least one FacetEnergy is required")

    by_miller: dict[tuple[int, int, int], list[FacetEnergy]] = {}
    for facet in facets:
        by_miller.setdefault(tuple(int(v) for v in facet.miller), []).append(facet)

    representatives: list[tuple[tuple[int, int, int], FacetEnergy, list[FacetEnergy]]] = []
    invalid_millers = 0
    for miller in sorted(by_miller):
        valid = [
            facet
            for facet in by_miller[miller]
            if np.isfinite(facet.gamma_J_m2) and facet.gamma_J_m2 > 0.0
        ]
        if not valid:
            invalid_millers += 1
            continue
        valid.sort(key=lambda facet: (facet.gamma_J_m2, facet.t_idx, facet.shift))
        best = valid[0]
        ties = [
            facet
            for facet in valid
            if facet.gamma_J_m2 - best.gamma_J_m2 <= config.tie_tolerance_J_m2
        ]
        representatives.append((miller, best, ties))
    if not representatives:
        raise ValueError("no Miller has a positive finite representative gamma")
    gammas = np.asarray(
        [best.gamma_J_m2 for _miller, best, _ties in representatives], dtype=float
    )
    if float(gammas.min()) < config.representative_floor_J_m2:
        raise ValueError("representative gamma is below the configured Wulff floor")

    millers_conventional = [item[0] for item in representatives]
    if _uses_r_trigonal_basis(spacegroup, cell, config):
        lattice_matrix = config.transformation_matrix @ cell
        millers_wulff = [
            transform_miller_index(config.transformation_matrix, miller)
            for miller in millers_conventional
        ]
        if len(set(millers_wulff)) != len(millers_wulff):
            raise ValueError("R-trigonal Miller transformation produced a collision")
    else:
        lattice_matrix = cell
        millers_wulff = millers_conventional

    lattice = Lattice(lattice_matrix)
    shape = WulffShape(lattice, millers_wulff, gammas.tolist())
    fractions = {
        tuple(miller): float(value)
        for miller, value in shape.area_fraction_dict.items()
    }
    areas = np.asarray(
        [fractions.get(tuple(miller), 0.0) for miller in millers_wulff], dtype=float
    )
    if not config.area_fraction_sum_min <= float(areas.sum()) <= config.area_fraction_sum_max:
        raise ValueError("Wulff area fractions do not sum to one")
    points = np.asarray(shape.wulff_pt_list, dtype=float)
    gamma_hulls = np.asarray(
        [_gamma_hull(points, lattice_matrix, miller) for miller in millers_wulff]
    )
    stable = areas > config.stable_area_fraction_tolerance
    if not np.any(stable):
        raise ValueError("Wulff shape contains no stable facet")

    neighbor_hulls: dict[int, float] = {}
    for index in np.flatnonzero(stable):
        keep = [i for i in range(len(millers_wulff)) if i != index]
        try:
            neighbor_shape = WulffShape(
                lattice,
                [millers_wulff[i] for i in keep],
                [float(gammas[i]) for i in keep],
            )
            neighbor_hulls[index] = _gamma_hull(
                np.asarray(neighbor_shape.wulff_pt_list, dtype=float),
                lattice_matrix,
                millers_wulff[index],
            )
        except Exception:
            neighbor_hulls[index] = math.inf

    values: dict[str, Any] = {
        "bulk_id": bulk_id,
        "spacegroup": int(spacegroup),
        "wulff_ok": True,
        "fail_reason": None,
        "n_millers": len(representatives),
        "n_millers_invalid": invalid_millers,
        "n_stable": int(np.count_nonzero(stable)),
        "gamma_min": float(gammas.min()),
        "gamma_cutoff": float(gammas[stable].max()),
        "weighted_gamma": float(shape.weighted_surface_energy),
        "wulff_volume": float(shape.volume),
        "wulff_surface_area": float(shape.surface_area),
        "effective_radius": float(shape.effective_radius),
        "shape_factor": float(shape.shape_factor),
        "anisotropy": float(shape.anisotropy),
        "wulff_metastable_volume_ratio": float(
            shape.volume
            / (4.0 / 3.0 * np.pi * float(gammas[stable].max()) ** 3)
        ),
    }
    for group, mask in (("stable", stable), ("unstable", ~stable)):
        indices = np.flatnonzero(mask)
        indices = indices[np.argsort(gammas[indices], kind="stable")]
        values[f"{group}_miller"] = [
            _miller_text(millers_conventional[i]) for i in indices
        ]
        values[f"{group}_gamma"] = [float(gammas[i]) for i in indices]
        values[f"{group}_gamma_hull"] = [float(gamma_hulls[i]) for i in indices]
        values[f"{group}_term_idx"] = [
            [facet.t_idx for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_shift"] = [
            [facet.shift for facet in representatives[i][2]] for i in indices
        ]
        values[f"{group}_surface_id"] = [
            [facet.surface_id for facet in representatives[i][2]] for i in indices
        ]
        if group == "stable":
            values["stable_area"] = [float(areas[i]) for i in indices]
            values["stable_gamma_hull_neighbors"] = [
                float(neighbor_hulls[i]) for i in indices
            ]
    return WulffResult(values)
