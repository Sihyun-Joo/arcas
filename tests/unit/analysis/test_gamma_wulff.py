from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk as ase_bulk

from arcas.analysis import (
    AnalysisConfig,
    FacetEnergy,
    build_wulff_result,
    calculate_surface_energy,
)


def test_surface_energy_uses_two_surfaces_and_ab_area_from_yaml() -> None:
    config = AnalysisConfig.from_yaml().gamma
    slab = Atoms(
        "Cu4",
        positions=np.zeros((4, 3)),
        cell=[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=True,
    )
    result = calculate_surface_energy(
        bulk_energy_eV=-4.0,
        bulk_natoms=1,
        slab_energy_eV=-14.8,
        slab_atoms=slab,
        config=config,
    )

    assert result.area_A2 == 6.0
    assert np.isclose(result.gamma_eV_A2, 0.1)
    assert np.isclose(result.gamma_J_m2, 0.1 * config.eV_A2_to_J_m2)


def test_wulff_result_preserves_ties_and_computes_neighbor_hulls() -> None:
    config = AnalysisConfig.from_yaml().wulff
    cell = ase_bulk("Cu", "fcc", a=3.6, cubic=True).cell.array
    facets = [
        FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.0),
        FacetEnergy((1, 0, 0), 2, 0.5, "cu_h1k0l0_t2", 1.00005),
        FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
        FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
    ]
    result = build_wulff_result(
        bulk_id="cu",
        spacegroup=225,
        conventional_cell=cell,
        facets=facets,
        config=config,
    ).to_dict()

    assert result["wulff_ok"] is True
    assert result["n_millers"] == 3
    assert result["stable_miller"] == ["(1,0,0)", "(1,1,0)", "(1,1,1)"]
    assert result["stable_term_idx"][0] == [1, 2]
    assert len(result["stable_gamma_hull_neighbors"]) == result["n_stable"]
    assert np.isclose(sum(result["stable_area"]), 1.0)
