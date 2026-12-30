"""Coordinate structure generation, calculation and analysis.

Workflows call the calculation backends for energies and forces. The properties
and adsorption modules provide numerical analysis and geometry checks. The
Wulff workflow reads previously calculated surface energies and reports gaps
in coverage so that the caller can decide which calculations to run.
"""

from arcas.workflows.adsorption_run import (
    AdsorptionConfigurationRecord,
    AdsorptionRunResult,
    CleanSlabReference,
    build_adsorption_rows,
    prepare_clean_slab_reference,
    run_adsorption,
    store_adsorption_results,
)
from arcas.workflows.electrocatalysis_run import run_electrocatalysis
from arcas.workflows.energy_above_hull_run import (
    EnergyAboveHullRunResult,
    run_energy_above_hull,
)
from arcas.workflows.neb_run import (
    NEBRunResult,
    plot_reaction_energy_diagram,
    regenerate_neb_outputs,
    run_neb,
)
from arcas.workflows.reaction_path_report import (
    export_report,
    plot_convergence,
    plot_diagram,
    plot_path,
)
from arcas.workflows.relaxation_run import RelaxationBatchResult, relax_structures
from arcas.workflows.surface_energy_run import (
    GammaSurface,
    SurfaceEnergyRunResult,
    build_surface_ranking_rows,
    enumerate_gamma_surfaces,
    run_surface_energy,
)
from arcas.workflows.wulff_run import (
    WulffRunResult,
    collect_facet_energies,
    run_wulff,
)

__all__ = [
    "AdsorptionConfigurationRecord",
    "AdsorptionRunResult",
    "CleanSlabReference",
    "EnergyAboveHullRunResult",
    "GammaSurface",
    "RelaxationBatchResult",
    "SurfaceEnergyRunResult",
    "WulffRunResult",
    "build_adsorption_rows",
    "build_surface_ranking_rows",
    "collect_facet_energies",
    "enumerate_gamma_surfaces",
    "prepare_clean_slab_reference",
    "relax_structures",
    "run_adsorption",
    "run_energy_above_hull",
    "run_electrocatalysis",
    "run_surface_energy",
    "run_wulff",
    "store_adsorption_results",
]

__all__ += [
    "NEBRunResult",
    "run_neb",
    "regenerate_neb_outputs",
    "plot_reaction_energy_diagram",
]

__all__ += ["export_report", "plot_path", "plot_convergence", "plot_diagram"]
