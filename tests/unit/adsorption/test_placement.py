from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.data import covalent_radii

from arcas.adsorption import (
    Adsorbate,
    AdsorbateSlab,
    NoCollisionCandidateError,
    PlacementConfig,
    Site,
    assert_exact_provenance_rebuild,
    place_adsorbate,
    rebuild_from_provenance,
)
from arcas.structures import Slab


def _slab(*, downward_normal: bool = False) -> Slab:
    """Create a small Cu(111) slab with sufficient vacuum and an explicit top tag."""

    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=15.0, periodic=True)
    tags = np.zeros(len(atoms), dtype=int)
    tags[np.isclose(atoms.positions[:, 2], atoms.positions[:, 2].max())] = 1
    atoms.set_tags(tags)
    if downward_normal:
        cell = atoms.cell.array.copy()
        cell[1] *= -1.0
        atoms.set_cell(cell, scale_atoms=False)
    atoms.set_pbc(True)
    return Slab(
        atoms,
        purpose="adsorption",
        repeat=(1, 1, 1),
        vacuum_A=30.0,
    )


def _top_site(slab: Slab, *, mode: str = "random_delaunay") -> Site:
    """Choose the coordinate of the top Cu atom closest to the center as the test site."""

    atoms = slab.to_atoms(copy=False)
    indices = np.flatnonzero(atoms.get_tags() == 1)
    center = np.dot(np.asarray([0.5, 0.5, 0.0]), atoms.cell.array)
    index = min(
        indices, key=lambda idx: np.linalg.norm(atoms.positions[idx, :2] - center[:2])
    )
    return Site(
        xyz=tuple(float(value) for value in atoms.positions[index]),
        mode=mode,
        site_type="random" if mode == "random_delaunay" else "ontop",
    )


def _hydrogen_molecule() -> Adsorbate:
    """Return a H2 adsorbate with verified atomic rotations and binding-atom anchor."""

    return Adsorbate(
        molecule("H2"),
        binding_indices=(0, 1),
        smiles="[H][H]",
        reaction_string="test only",
    )


def test_same_rng_seed_and_rebuild_produce_exact_coordinates() -> None:
    slab = _slab()
    adsorbate = _hydrogen_molecule()
    site = _top_site(slab)

    first = place_adsorbate(
        slab,
        adsorbate,
        site,
        np.random.default_rng(91),
        base_seed=91,
    )
    second = place_adsorbate(
        slab,
        adsorbate,
        site,
        np.random.default_rng(91),
        base_seed=91,
    )
    rebuilt = rebuild_from_provenance(slab, adsorbate, first.provenance)

    assert np.array_equal(first.to_atoms().positions, second.to_atoms().positions)
    assert np.array_equal(first.to_atoms().positions, rebuilt.to_atoms().positions)
    assert first.provenance == second.provenance
    assert first.provenance.binding_idx in adsorbate.binding_indices
    assert first.provenance.placement_anchor == "binding_atom"
    assert first.provenance.configuration_seed == 91
    assert "reference_set_id" not in first.provenance.to_dict()
    assert_exact_provenance_rebuild(first)


def test_heuristic_placement_records_selected_binding_atom() -> None:
    slab = _slab()
    adsorbate = _hydrogen_molecule()
    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab, mode="heuristic"),
        np.random.default_rng(12),
        base_seed=12,
    )

    assert placed.provenance.binding_idx in adsorbate.binding_indices
    assert placed.provenance.placement_anchor == "binding_atom"


def test_random_delaunay_uses_legacy_binding_atom_cone() -> None:
    slab = _slab()
    adsorbate = _hydrogen_molecule()
    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab, mode="random_delaunay"),
        np.random.default_rng(13),
        base_seed=13,
    )
    target = np.asarray(placed.provenance.tilt_target_unit_vector)
    normal = np.asarray(placed.provenance.unit_normal)
    config = PlacementConfig.from_yaml()

    assert placed.provenance.binding_idx in adsorbate.binding_indices
    assert placed.provenance.placement_anchor == "binding_atom"
    assert np.dot(target, normal) >= np.cos(np.deg2rad(config.heuristic_tilt_cone_deg))


def test_placement_preserves_tags_and_covalent_clearance() -> None:
    slab = _slab()
    adsorbate = _hydrogen_molecule()
    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab),
        np.random.default_rng(7),
        base_seed=7,
    )

    combined = placed.to_atoms()
    parent = slab.to_atoms()
    n_slab = len(parent)
    assert np.array_equal(combined.get_tags()[:n_slab], parent.get_tags())
    assert np.all(combined.get_tags()[n_slab:] == 2)
    assert combined.positions[n_slab:, 2].min() > parent.positions[:, 2].max()
    assert np.array_equal(parent.pbc, [True, True, True])
    assert np.array_equal(combined.pbc, [True, True, False])

    config = PlacementConfig.from_yaml()
    for slab_index in range(n_slab):
        for ads_index in range(n_slab, len(combined)):
            distance = combined.get_distance(slab_index, ads_index, mic=True)
            minimum = (
                covalent_radii[combined.numbers[slab_index]]
                + covalent_radii[combined.numbers[ads_index]]
                + config.interstitial_gap_A
            )
            assert distance >= minimum - 1.0e-6


def test_adsorbate_slab_rejects_ttt_pbc() -> None:
    """Reject a adsorption configuration that accidentally copies the TTT of the parent slab."""

    slab = _slab()
    adsorbate = _hydrogen_molecule()
    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab),
        np.random.default_rng(17),
        base_seed=17,
    )
    invalid_atoms = placed.to_atoms()
    invalid_atoms.set_pbc(True)

    with pytest.raises(ValueError, match=r"PBC must be \[True, True, False\]"):
        AdsorbateSlab(
            invalid_atoms,
            parent_slab=slab,
            adsorbate=adsorbate,
            provenance=placed.provenance,
            placement_config=placed.placement_config,
        )


def test_downward_cell_normal_is_flipped_toward_vacuum() -> None:
    slab = _slab(downward_normal=True)
    adsorbate = Adsorbate(Atoms("H", positions=[[0.0, 0.0, 0.0]]), binding_indices=(0,))

    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab),
        np.random.default_rng(3),
        base_seed=3,
    )

    assert placed.provenance.normal_was_flipped is True
    assert placed.provenance.unit_normal[2] > 0.0


@pytest.mark.parametrize("symbol", ["H", "O"])
def test_single_atom_adsorbates_skip_rotation(symbol: str) -> None:
    slab = _slab()
    adsorbate = Adsorbate(
        Atoms(symbol, positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
    )
    placed = place_adsorbate(
        slab,
        adsorbate,
        _top_site(slab),
        np.random.default_rng(5),
        base_seed=5,
    )

    assert placed.provenance.z_rotation_deg == 0.0
    assert placed.provenance.tilt_target_unit_vector == placed.provenance.unit_normal


def test_vacuum_gate_rejects_an_unsafe_threshold() -> None:
    slab = _slab()
    adsorbate = Adsorbate(Atoms("H", positions=[[0.0, 0.0, 0.0]]), binding_indices=(0,))
    config = PlacementConfig.from_yaml()
    unsafe = replace(config, min_vacuum_after_adsorption_A=100.0)

    with pytest.raises(ValueError, match="insufficient z gap"):
        place_adsorbate(
            slab,
            adsorbate,
            _top_site(slab),
            np.random.default_rng(6),
            base_seed=6,
            config=unsafe,
        )


def test_missing_collision_candidates_are_not_silently_placed_at_zero() -> None:
    atoms = Atoms(
        "Cu",
        positions=[[0.0, 0.0, 5.0]],
        cell=[20.0, 20.0, 30.0],
        pbc=True,
        tags=[1],
    )
    slab = Slab(atoms, purpose="adsorption", vacuum_A=25.0)
    adsorbate = Adsorbate(Atoms("H", positions=[[0.0, 0.0, 0.0]]), binding_indices=(0,))
    distant_site = Site((10.0, 10.0, 5.0), "random_delaunay", "random")

    with pytest.raises(NoCollisionCandidateError, match="scaled_normal=0"):
        place_adsorbate(
            slab,
            adsorbate,
            distant_site,
            np.random.default_rng(8),
            base_seed=8,
        )
