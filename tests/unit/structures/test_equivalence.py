"""Establishes a contract for determining surface structure equivalence.

Each test verifies one item from an equivalence class. The entire purpose of this function is to
determine what to ignore and what not to ignore, thus pairing for each item the things that
should and should not be ignored.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from arcas.structures import EquivalenceConfig, surfaces_equivalent


@pytest.fixture(scope="module")
def config() -> EquivalenceConfig:
    return EquivalenceConfig.from_yaml()


def _slab() -> Atoms:
    """Return a vacuum-containing small two-element TTF slab that is asymmetric due to different
    elements on top and bottom faces.
    """

    return Atoms(
        symbols="CuCuAgAg",
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 1.5, 0.0],
            [0.0, 0.0, 2.0],
            [1.5, 1.5, 2.0],
        ],
        cell=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 17.0]],
        pbc=[True, True, False],
    )


# Levels of structural equivalence


def test_same_object_is_identical(config) -> None:
    """Compare with itself; when all three rung conditions are true and there is no reason."""

    result = surfaces_equivalent(_slab(), _slab(), config=config)
    assert (result.material_equivalent, result.cell_equivalent, result.identical) == (
        True,
        True,
        True,
    )
    assert result.reason is None
    assert result.permutation == (0, 1, 2, 3)


def test_vacuum_difference_separates_material_from_cell(config) -> None:
    """Return different calculation cells for the same surface due to different vacuum conditions."""

    other = _slab()
    cell = other.cell.array.copy()
    cell[2, 2] = 22.0
    other.set_cell(cell, scale_atoms=False)

    result = surfaces_equivalent(_slab(), other, config=config)
    assert result.material_equivalent is True  # Same surface
    assert result.cell_equivalent is False  # Another computational cell
    assert result.identical is False
    assert result.reason == "periodic_cell"
    assert result.vacuum_difference_A == pytest.approx(5.0)


def test_atom_reordering_is_material_but_not_identical(config) -> None:
    """Return False if atomic positions are permuted but the system is physically equivalent, as
    identical configurations are not considered identical in physical terms.
    """

    reordered = _slab()[[2, 0, 3, 1]]

    result = surfaces_equivalent(_slab(), reordered, config=config)
    assert result.cell_equivalent is True
    assert result.identical is False
    assert result.reason == "atom_order"
    # Atomic properties should be transferable via permutation.
    assert result.permutation == (2, 0, 3, 1)


def test_ladder_is_monotonic(config) -> None:
    """If the top cell is true, the bottom cell must also be true — it enforces the ladder structure
    itself.
    """

    for other in (_slab(), _slab()[[3, 2, 1, 0]]):
        result = surfaces_equivalent(_slab(), other, config=config)
        assert not (result.identical and not result.cell_equivalent)
        assert not (result.cell_equivalent and not result.material_equivalent)


# ── Items to be ignored ─────────────────────────────────────────────────────────


def test_inplane_translation_is_ignored(config) -> None:
    """Translate: Surface translations parallel to the plane are periodic, so the surface remains
    equivalent even if shifted outside the cell.
    """

    shifted = _slab()
    shifted.positions[:, :2] += np.array([2.4, 1.1])

    assert surfaces_equivalent(_slab(), shifted, config=config).material_equivalent


def test_normal_translation_is_ignored(config) -> None:
    """Return the vacuum position as it has no physical effect."""

    lifted = _slab()
    lifted.positions[:, 2] += 6.0

    assert surfaces_equivalent(_slab(), lifted, config=config).material_equivalent


def test_rigid_rotation_of_the_whole_cell_is_ignored(config) -> None:
    """Rotate the cell and coordinates together is equivalent to merely changing the coordinate system."""

    angle = np.deg2rad(37.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = _slab()
    rotated.set_cell((rotation @ rotated.cell.array.T).T, scale_atoms=False)
    rotated.set_positions((rotation @ rotated.positions.T).T)

    result = surfaces_equivalent(_slab(), rotated, config=config)
    assert result.cell_equivalent is True


def _asymmetric_slab() -> Atoms:
    """Return a slab configuration with non-centrosymmetric in-plane arrangement.

    Two points within a periodic cell are always centrosymmetric with respect to the center, so
    a C2 rotation is only necessary when the same element is placed asymmetrically at three or
    more sites.
    """

    return Atoms(
        symbols="CuCuCuAg",
        positions=np.array(
            [[0.0, 0.0, 0.0], [2.4, 0.6, 0.0], [0.6, 3.0, 0.0], [1.8, 4.2, 2.0]]
        ),
        cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 17.0]],
        pbc=[True, True, False],
    )


def test_inplane_c2_rotation_is_ignored(config) -> None:
    """Return the same surface since a 180° rotation about the normal axis is a proper operation.

    This configuration is shifted by 3.39 Å without C2, meaning the alignment is achieved by
    actually applying C2 symmetry, not by coincidence.
    """

    turned = _asymmetric_slab()
    turned.positions[:, :2] *= -1.0

    result = surfaces_equivalent(_asymmetric_slab(), turned, config=config)
    assert result.material_equivalent is True
    assert result.inplane_c2_applied is True
    assert result.normal_reversed is False


# ── Must not be ignored ──────────────────────────────────────────────────────


def test_flipping_top_and_bottom_is_rejected_by_default(config) -> None:
    """Swap ceiling/floor is essentially a different surface — critical for adsorption."""

    flipped = _slab()
    flipped.positions[:, 2] *= -1.0

    assert (
        surfaces_equivalent(_slab(), flipped, config=config).material_equivalent
        is False
    )


def test_flipping_is_accepted_only_when_explicitly_allowed(config) -> None:
    """Allow inversion only in γ comparison."""

    flipped = _slab()
    flipped.positions[:, 2] *= -1.0

    result = surfaces_equivalent(
        _slab(), flipped, allow_normal_reversal=True, config=config
    )
    assert result.material_equivalent is True
    assert result.normal_reversed is True


def test_moving_one_atom_is_rejected(config) -> None:
    """Report the surface termination and the displacement distance when an atom is moved."""

    moved = _slab()
    moved.positions[0, 0] += 0.4

    result = surfaces_equivalent(_slab(), moved, config=config)
    assert result.material_equivalent is False
    assert result.reason == "positions"
    assert result.mapping_error_A == pytest.approx(0.4, abs=1.0e-9)


def test_different_composition_stops_early(config) -> None:
    """Return immediately the reason if the composition differs, without performing an expensive
    matching.
    """

    other = _slab()
    other.numbers[0] = 79  # Cu -> Au

    result = surfaces_equivalent(_slab(), other, config=config)
    assert (result.material_equivalent, result.reason) == (False, "composition")
    assert result.mapping_error_A == float("inf")


def test_different_atom_count_stops_early(config) -> None:
    assert (
        surfaces_equivalent(_slab(), _slab()[:3], config=config).reason == "atom_count"
    )


def test_basis_reselection_is_the_same_surface(config) -> None:
    """Consider that specifying the same lattice as (a, a+b) denotes the same surface.

    Previously it was rejected with ``reason='cell'``. To align the cell from the legacy
    ``primplane_lemat`` with that from ARCAS ``OrientedBulk`` for transferring the γ label, the
    two cells must be considered equivalent. No atoms moved; only the way the cell was written
    changed.
    """

    other = _slab()
    cell = other.cell.array.copy()
    cell[1] = cell[0] + cell[1]
    other.set_cell(cell, scale_atoms=False)

    result = surfaces_equivalent(_slab(), other, config=config)
    assert result.material_equivalent is True
    assert result.inplane_transform is not None
    # Basis reselection is a proper transformation therefore mirror images are not required.
    assert result.inplane_mirrored is False


def test_basis_swap_is_the_same_surface(config) -> None:
    """Swap a and b to ensure they represent the same surface."""

    other = _slab()
    cell = other.cell.array.copy()
    cell[[0, 1]] = cell[[1, 0]]
    other.set_cell(cell, scale_atoms=False)

    assert (
        surfaces_equivalent(_slab(), other, config=config).material_equivalent is True
    )


def test_inplane_mirror_needs_explicit_permission(config) -> None:
    """Disallow by default; allow only when explicitly specified."""

    mirrored = _slab()
    positions = mirrored.positions.copy()
    positions[:, 0] = -positions[:, 0]
    mirrored.set_positions(positions)

    assert (
        surfaces_equivalent(_slab(), mirrored, config=config).inplane_mirrored is False
    )
    allowed = surfaces_equivalent(
        _slab(), mirrored, allow_inplane_mirror=True, config=config
    )
    assert allowed.material_equivalent is True


def test_mixed_pbc_is_the_same_material_but_a_different_cell(config) -> None:
    """Distinguish legacy TTT/TTF mixtures as "same material, different calculation cell"."""

    periodic = _slab()
    periodic.set_pbc([True, True, True])

    result = surfaces_equivalent(_slab(), periodic, config=config)
    assert result.material_equivalent is True
    assert result.cell_equivalent is False
    assert result.reason == "periodic_cell"


# ── tag ─────────────────────────────────────────────────────────────────────


def test_tags_are_ignored_unless_requested(config) -> None:
    """Ignore tag as it is not geometric by default, but distinguish it if requested.

    For cases where adsorbate C and surface C atoms cannot be distinguished solely by elemental
    identity on a carbide surface, such as CO adsorption.
    """

    tagged = _slab()
    tagged.set_tags([0, 0, 2, 2])

    assert surfaces_equivalent(_slab(), tagged, config=config).cell_equivalent is True
    assert (
        surfaces_equivalent(_slab(), tagged, match_tags=True, config=config).reason
        == "composition"
    )


# ── Input contract ────────────────────────────────────────────────────────────────


def test_degenerate_cell_is_an_error_not_a_verdict(config) -> None:
    """Return an error if the input is not comparable, without hiding it as 'different'."""

    degenerate = _slab()
    degenerate.set_cell(
        [[3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 17.0]], scale_atoms=False
    )
    with pytest.raises(ValueError):
        surfaces_equivalent(_slab(), degenerate, config=config)


def test_unsupported_input_type_is_rejected(config) -> None:
    with pytest.raises(TypeError, match="ase.Atoms"):
        surfaces_equivalent(_slab(), "not a structure", config=config)


def test_config_rejects_inverted_tolerance_ladder() -> None:
    """Prevent the ladder from flipping if the material is softer than identical."""

    with pytest.raises(ValueError, match="identical_tolerance_A"):
        EquivalenceConfig(
            position_tolerance_A=1.0e-10,
            cell_tolerance_A=1.0e-7,
            identical_tolerance_A=1.0e-7,
            degenerate_area_tolerance_A2=1.0e-12,
            inplane_gram_tolerance_A2=1.0e-6,
            inplane_transform_range=2,
        )
