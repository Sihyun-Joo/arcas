from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arcas.adsorbates import Adsorbate
from arcas.adsorption import (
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
