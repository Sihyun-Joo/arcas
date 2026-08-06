from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

pytest.importorskip("dscribe")

from arcas.adsorbates import Adsorbate
from arcas.adsorption import (
    AdsorptionConfig,
    deduplicate_adsorbate_slabs,
    sample_adsorbate_slabs,
    sample_soap_distinct_adsorbate_slabs,
)
from arcas.structures import Slab


def _inputs() -> tuple[Slab, Adsorbate, AdsorptionConfig]:
    """실제 DScribe SOAP test에 사용할 작은 Cu(111)+O 입력을 만든다."""

    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=15.0, periodic=True)
    tags = np.zeros(len(atoms), dtype=int)
    tags[np.isclose(atoms.positions[:, 2], atoms.positions[:, 2].max())] = 1
    atoms.set_tags(tags)
    atoms.set_pbc(True)
    slab = Slab(
        atoms,
        purpose="adsorption",
        surface_id="cu_h1k1l1_t1",
        vacuum_A=30.0,
    )
    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
        adsorbate_id=0,
    )
    config = AdsorptionConfig.from_yaml()
    config = replace(
        config,
        sampling=replace(
            config.sampling,
            num_random_sites=1,
            num_augmentations_per_site=1,
            soap_random_pool_factor=1,
            soap_max_random_pool_tries=1,
        ),
    )
    return slab, adsorbate, config


def test_identical_adsorbate_slabs_are_soap_duplicates() -> None:
    slab, adsorbate, config = _inputs()
    candidate = next(
        item.adsorbate_slab
        for item in sample_adsorbate_slabs(
            slab,
            adsorbate,
            mode="heuristic",
            base_seed=1,
            config=config,
        )
        if item.succeeded
    )
    assert candidate is not None

    result = deduplicate_adsorbate_slabs(
        [candidate, candidate],
        config=config.sampling,
    )

    assert result.kept_indices == (0,)
    assert len(result.kept_descriptors) == 1


def test_soap_sampling_is_reproducible_and_records_selection() -> None:
    slab, adsorbate, config = _inputs()

    first = sample_soap_distinct_adsorbate_slabs(
        slab,
        adsorbate,
        n_heuristic=1,
        n_random=1,
        base_seed=17,
        config=config,
    )
    second = sample_soap_distinct_adsorbate_slabs(
        slab,
        adsorbate,
        n_heuristic=1,
        n_random=1,
        base_seed=17,
        config=config,
    )

    assert [item.configuration_id for item in first.configurations] == [
        item.configuration_id for item in second.configurations
    ]
    assert all(item.selection_method == "soap_dedup" for item in first.configurations)
    for left, right in zip(first.configurations, second.configurations, strict=True):
        assert left.adsorbate_slab is not None
        assert right.adsorbate_slab is not None
        assert np.array_equal(
            left.adsorbate_slab.to_atoms().positions,
            right.adsorbate_slab.to_atoms().positions,
        )
