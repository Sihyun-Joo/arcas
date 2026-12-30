from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from ase.build import fcc111
from ase.geometry import wrap_positions

from arcas.adsorption import SiteConfig, find_heuristic_sites, find_random_sites
from arcas.adsorption.sites import _tile_atoms_inplane
from arcas.structures import Slab


def _fcc111_slab(*, with_surface_tags: bool = True) -> Slab:
    """Create a small Cu(111)-like slab for site testing without an external database."""

    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=15.0, periodic=True)
    tags = np.zeros(len(atoms), dtype=int)
    if with_surface_tags:
        tags[np.isclose(atoms.positions[:, 2], atoms.positions[:, 2].max())] = 1
    atoms.set_tags(tags)
    atoms.set_pbc(True)
    return Slab(
        atoms,
        purpose="adsorption",
        repeat=(1, 1, 1),
        vacuum_A=30.0,
    )


def test_find_heuristic_sites_is_deterministic_and_typed() -> None:
    slab = _fcc111_slab()

    first = find_heuristic_sites(slab)
    second = find_heuristic_sites(slab)

    assert first == second
    assert first
    assert {site.site_type for site in first} <= {"ontop", "bridge", "hollow"}
    assert first == sorted(first, key=lambda site: (site.site_type, *site.xyz))


def test_site_search_requires_explicit_surface_tags() -> None:
    slab = _fcc111_slab(with_surface_tags=False)

    with pytest.raises(ValueError, match="tag=1"):
        find_heuristic_sites(slab)
    with pytest.raises(ValueError, match="tag=1"):
        find_random_sites(slab, 5, np.random.default_rng(1))


def test_find_random_sites_is_seeded_bounded_and_inside_central_cell() -> None:
    slab = _fcc111_slab()

    first = find_random_sites(slab, 25, np.random.default_rng(2026))
    second = find_random_sites(slab, 25, np.random.default_rng(2026))

    assert first == second
    assert 0 < len(first) <= 25
    coordinates = np.asarray([site.xyz for site in first])
    wrapped = wrap_positions(coordinates, slab.to_atoms().cell, pbc=(True, True, False))
    assert np.allclose(coordinates, wrapped, rtol=0.0, atol=1.0e-8)
    assert {site.mode for site in first} == {"random_delaunay"}
    assert {site.site_type for site in first} == {"random"}


def test_inplane_tiling_preserves_legacy_coordinate_arithmetic() -> None:
    """Fix the legacy coordinate calculation order to prevent perturbation of the parkpoint Delaunay."""

    atoms = _fcc111_slab().to_atoms()
    config = SiteConfig.from_yaml()
    tiled = _tile_atoms_inplane(atoms, config)
    original_positions = atoms.get_positions()
    translations = list(product((-1, 0, 1), repeat=2))
    translations.remove((0, 0))
    expected = np.concatenate(
        [original_positions]
        + [
            original_positions
            + repeat_a * atoms.cell.array[0]
            + repeat_b * atoms.cell.array[1]
            for repeat_a, repeat_b in translations
        ],
        axis=0,
    )

    assert np.array_equal(tiled.positions, expected)
    assert np.array_equal(tiled.positions[: len(atoms)], original_positions)
