from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arcas.adsorption import Adsorbate
from arcas.adsorption import Site, minimum_adsorbate_periodic_image_margin, place_adsorbate, validate_adsorbate_slab_geometry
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
    """slab 전역 최상단보다 낮은 site 배치를 거부하지 않는지 고정한다.

    legacy ``adslab_v1.place_adsorbate_on_site``에는 흡착종 높이를 slab 최상단과
    비교하는 검사가 없다. corrugated surface에서 낮은 tagged site에 정상적으로 배치된
    구조까지 거부하므로 ARCAS도 이 global top gate를 두지 않는다(2026-08-06 삭제).
    겹침 판정은 covalent radius 기반 clearance와 periodic-image 검사가 담당한다.
    """

    # 두 개의 tagged 원자를 서로 다른 높이에 둔 corrugated surface를 만든다.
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

    # 낮은 쪽(z=5.0) 원자 위에 배치하면 흡착종은 전역 최상단(z=9.0)보다 아래에 남는다.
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

    # 예전 global top gate라면 여기서 ValueError가 났다. 이제는 통과해야 한다.
    validate_adsorbate_slab_geometry(placed)
    placed.validate()
