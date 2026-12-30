from __future__ import annotations

from dataclasses import replace

import numpy as np
from ase import Atoms
from ase.build import fcc111

import arcas.adsorption.sampling as sampling_module
from arcas.adsorption import (
    Adsorbate,
    AdsorptionConfig,
    SamplingStatus,
    Site,
    derive_child_seed,
    find_heuristic_sites,
    sample_adsorbate_slabs,
)
from arcas.structures import Slab


def _fcc_slab() -> Slab:
    """Return a tagged Cu(111) slab without requiring an external database."""

    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=15.0, periodic=True)
    tags = np.zeros(len(atoms), dtype=int)
    tags[np.isclose(atoms.positions[:, 2], atoms.positions[:, 2].max())] = 1
    atoms.set_tags(tags)
    atoms.set_pbc(True)
    return Slab(
        atoms,
        purpose="adsorption",
        surface_id="cu_h1k1l1_t1",
        vacuum_A=30.0,
    )


def _oxygen() -> Adsorbate:
    """Return a single-atom O test adsorbate with a persistent ID."""

    return Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
        adsorbate_id=0,
    )


def _config(*, random_sites: int, augmentations: int) -> AdsorptionConfig:
    """Return a configuration with only the sampling count modified, unchanged otherwise."""

    config = AdsorptionConfig.from_yaml()
    return replace(
        config,
        sampling=replace(
            config.sampling,
            num_random_sites=random_sites,
            num_augmentations_per_site=augmentations,
        ),
    )


def test_random_sampling_is_reproducible_with_independent_child_seeds() -> None:
    slab = _fcc_slab()
    adsorbate = _oxygen()
    config = _config(random_sites=3, augmentations=2)

    first = list(
        sample_adsorbate_slabs(
            slab,
            adsorbate,
            mode="random_delaunay",
            base_seed=42,
            config=config,
        )
    )
    second = list(
        sample_adsorbate_slabs(
            slab,
            adsorbate,
            mode="random_delaunay",
            base_seed=42,
            config=config,
        )
    )

    assert len(first) == 6
    assert [item.configuration_seed for item in first] == [
        item.configuration_seed for item in second
    ]
    assert len({item.configuration_seed for item in first}) == len(first)
    assert all(item.status is SamplingStatus.SUCCESS for item in first)
    for left, right in zip(first, second, strict=True):
        assert left.configuration_id == right.configuration_id
        assert left.site == right.site
        assert np.array_equal(
            left.adsorbate_slab.to_atoms().positions,
            right.adsorbate_slab.to_atoms().positions,
        )


def test_heuristic_uses_every_found_site_regardless_of_random_limit() -> None:
    slab = _fcc_slab()
    adsorbate = _oxygen()
    config = _config(random_sites=1, augmentations=1)
    expected_sites = find_heuristic_sites(slab, config=config.sites)

    results = list(
        sample_adsorbate_slabs(
            slab,
            adsorbate,
            mode="heuristic",
            base_seed=3,
            config=config,
        )
    )

    assert len(results) == len(expected_sites)
    assert [result.site for result in results] == expected_sites
    assert all(result.site_sampling_seed is None for result in results)


def test_one_failed_configuration_does_not_stop_or_shift_the_next_seed(
    monkeypatch,
) -> None:
    atoms = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 5.0]],
        cell=[20.0, 20.0, 30.0],
        pbc=True,
        tags=[1],
    )
    slab = Slab(
        atoms,
        purpose="adsorption",
        surface_id="cu_h0k0l1_t1",
        vacuum_A=25.0,
    )
    sites = [
        Site((10.0, 10.0, 5.0), "random_delaunay", "random"),
        Site((0.0, 0.0, 5.0), "random_delaunay", "random"),
    ]
    monkeypatch.setattr(
        sampling_module,
        "_find_sites",
        lambda slab, mode, base_seed, config: (sites, 1234),
    )

    results = list(
        sample_adsorbate_slabs(
            slab,
            _oxygen(),
            mode="random_delaunay",
            base_seed=8,
            config=_config(random_sites=2, augmentations=1),
        )
    )

    assert [result.status for result in results] == [
        SamplingStatus.FAILED,
        SamplingStatus.SUCCESS,
    ]
    assert results[0].failure_type == "NoCollisionCandidateError"
    assert results[1].configuration_seed == derive_child_seed(8, 1, 2, 1)
    assert results[1].adsorbate_slab is not None
