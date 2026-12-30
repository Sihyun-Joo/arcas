from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arcas.adsorption import (
    Adsorbate,
    Site,
    minimum_adsorbate_periodic_image_margin,
    place_adsorbate,
    validate_adsorbate_slab_geometry,
)
from arcas.structures import Slab


def test_periodic_adsorbate_overlap_is_reported() -> None:
    atoms = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 5.0]],
        cell=[0.5, 0.5, 30.0],
        pbc=True,
        tags=[1],
    )
    slab = Slab(atoms, purpose="adsorption", vacuum_A=25.0)
    adsorbate = Adsorbate(
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
    )
    placed = place_adsorbate(
        slab,
        adsorbate,
        Site((0.0, 0.0, 5.0), "random_delaunay", "random"),
        np.random.default_rng(4),
        base_seed=4,
    )

    assert minimum_adsorbate_periodic_image_margin(placed) < 0.0
    with pytest.raises(ValueError, match="periodic image"):
        validate_adsorbate_slab_geometry(placed)


def test_adsorbate_below_global_slab_top_is_accepted() -> None:
    """Fix whether the site placement is rejected if it is lower than the global top of the slab.

    The legacy ``adslab_v1.place_adsorbate_on_site`` function lacks a check comparing the
    adsorbate height to the slab's top surface. Therefore, ARCAS also does not enforce a global
    top gate (removed on 2026-08-06), as overlap detection is handled by covalent radius-based
    clearance and periodic-image checks.
    """

    # Creates a corrugated surface by placing two tagged atoms at different heights.
    atoms = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 5.0], [4.0, 4.0, 9.0]],
        cell=[8.0, 8.0, 40.0],
        pbc=True,
        tags=[1, 1],
    )
    slab = Slab(atoms, purpose="adsorption", vacuum_A=30.0)
    adsorbate = Adsorbate(
        Atoms("H", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
    )

    # Placing the adsorbate on the atom at the lower z=5.0 position keeps it below the global
    # maximum at z=9.0.
    placed = place_adsorbate(
        slab,
        adsorbate,
        Site((0.0, 0.0, 5.0), "heuristic", "ontop"),
        np.random.default_rng(11),
        base_seed=11,
    )

    placed_atoms = placed.to_atoms()
    slab_top_z = float(slab.to_atoms().positions[:, 2].max())
    adsorbate_min_z = float(placed_atoms.positions[placed.slab_atom_count :, 2].min())
    assert adsorbate_min_z < slab_top_z

    # Previously, a ValueError occurred when using a global top gate; now it should pass.
    validate_adsorbate_slab_geometry(placed)
    placed.validate()
