"""Reusable property calculation API decoupled from structure and computation methods."""

from arcas.properties.adsorption_energy import calculate_adsorption_energy
from arcas.properties.electrocatalysis import (
    ElectrocatalysisResult,
    ReactionFreeEnergyPath,
    calculate_overpotentials,
)
from arcas.properties.energy_force_metrics import (
    calculate_energy_error_summary,
    calculate_force_error_summary,
)
from arcas.properties.gamma import SurfaceEnergy, calculate_surface_energy
from arcas.properties.property_config import (
    AdsorbateFreeEnergyCorrections,
    ElectrocatalysisConfig,
    GammaConfig,
    PropertyConfig,
    StabilityConfig,
    WulffConfig,
)
from arcas.properties.stability import (
    EnergyAboveHull,
    calculate_energy_above_hull,
)
from arcas.properties.wulff import (
    FAIL_NEGATIVE_GAMMA,
    FAIL_NO_FINITE_GAMMA,
    FAIL_POST_GUARD,
    FAIL_PRIM_HKL_COLLISION,
    FAIL_WULFF_ERROR_PREFIX,
    FAIL_ZERO_GAMMA,
    FacetEnergy,
    WulffResult,
    build_wulff_result,
    flatten_by_miller,
    is_surface_on_wulff,
    representative_order_key,
    select_representative,
    surface_hull_distances,
)

__all__ = [
    "AdsorbateFreeEnergyCorrections",
    "ElectrocatalysisConfig",
    "ElectrocatalysisResult",
    "PropertyConfig",
    "ReactionFreeEnergyPath",
    "FAIL_NEGATIVE_GAMMA",
    "FAIL_NO_FINITE_GAMMA",
    "FAIL_POST_GUARD",
    "FAIL_PRIM_HKL_COLLISION",
    "FAIL_WULFF_ERROR_PREFIX",
    "FAIL_ZERO_GAMMA",
    "FacetEnergy",
    "EnergyAboveHull",
    "GammaConfig",
    "StabilityConfig",
    "SurfaceEnergy",
    "WulffConfig",
    "WulffResult",
    "build_wulff_result",
    "calculate_adsorption_energy",
    "calculate_overpotentials",
    "calculate_energy_above_hull",
    "calculate_energy_error_summary",
    "calculate_force_error_summary",
    "calculate_surface_energy",
    "flatten_by_miller",
    "is_surface_on_wulff",
    "representative_order_key",
    "select_representative",
    "surface_hull_distances",
]

from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary, analyze_reaction_path

__all__ += ["ReactionPathConfig", "ReactionPathSummary", "analyze_reaction_path"]
