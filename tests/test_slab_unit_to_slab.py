from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from arcas.structures import (
    SlabBuildConfig,
    SlabPurpose,
    SlabUnit,
    canonicalize_slab_unit,
    round_trip_error,
)
from arcas.structures.builders import adsorption_repeat, gamma_repeat


@pytest.fixture
def slab_unit() -> SlabUnit:
    cell = np.array(
        [
            [4.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [0.8, -0.3, 3.0],
        ]
    )
    atoms = Atoms(
        "Cu2",
        scaled_positions=[[0.0, 0.0, 1.0], [0.5, 0.5, 0.5]],
        cell=cell,
        pbc=[True, True, False],
        tags=[1, 0],
    )
    return SlabUnit(
        atoms,
        surface_id="cu_h1k1l1_t1",
        bulk_id="cu",
        oriented_bulk_id="cu_h1k1l1",
        miller=(1, 1, 1),
        t_idx=1,
        shift=0.0,
    )


def test_adsorption_repeat_uses_normal_c_height(slab_unit: SlabUnit) -> None:
    config = SlabBuildConfig(min_ab_A=8.0, min_thickness_A=10.0, vacuum_A=15.0)
    assert adsorption_repeat(slab_unit.to_atoms(), config) == (2, 2, 4)


def test_gamma_repeat_uses_surface_normal_height_not_c_length(
    slab_unit: SlabUnit,
) -> None:
    """Use the same normal height `c_z` as in adsorption (determined on 2026-08-06).

    The legacy `slab_gamma_v4` used `|c|`, but for tilted c, `|c| > c_z` results in a slab
    thinner than the target thickness. Physically correct `c_z` is now used, intentionally
    making the number of iterations differ between legacy (2 times) and ARCAS (4 times) in this
    case.
    """

    config = SlabBuildConfig(min_ab_A=8.0, min_thickness_A=10.0, vacuum_A=15.0)
    atoms = slab_unit.to_atoms()
    cell = atoms.cell.array.copy()
    cell[2] = [
        4.0,
        0.0,
        3.0,
    ]  # The lattice constant |c| is 5 Å, but the surface-normal height is 3 Å.
    atoms.set_cell(cell, scale_atoms=False)

    assert gamma_repeat(atoms, config) == (
        1,
        1,
        4,
    )  # ceil(10/3) = 4, legacy behaves as ceil(10/5) = 2
    # The z-repetition of adsorption must exactly match that of the cell.
    assert gamma_repeat(atoms, config)[2] == adsorption_repeat(atoms, config)[2]


@pytest.mark.parametrize("purpose", [SlabPurpose.ADSORPTION, SlabPurpose.GAMMA])
def test_build_and_round_trip(
    slab_unit: SlabUnit,
    purpose: SlabPurpose,
) -> None:
    slab = slab_unit.build_slab(purpose, tag_surface=False)
    assert slab.purpose is purpose
    assert slab.parent_structure_id == slab_unit.surface_id
    assert np.all(slab.to_atoms(copy=False).pbc)
    assert round_trip_error(slab_unit, purpose) < 1.0e-12


def test_adsorption_slab_has_exact_total_z_vacuum(
    slab_unit: SlabUnit,
) -> None:
    slab = slab_unit.build_slab(SlabPurpose.ADSORPTION, tag_surface=False)
    atoms = slab.to_atoms(copy=False)
    z_spread = float(np.ptp(atoms.positions[:, 2]))
    assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, z_spread + 15.0])


def test_gamma_slab_has_pure_z_cell_and_exact_total_vacuum(
    slab_unit: SlabUnit,
) -> None:
    slab = slab_unit.build_slab(SlabPurpose.GAMMA, tag_surface=False)
    atoms = slab.to_atoms(copy=False)
    z_spread = float(np.ptp(atoms.positions[:, 2]))
    assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, z_spread + 15.0])


def test_surface_id_requires_bulk_id(slab_unit: SlabUnit) -> None:
    with pytest.raises(ValueError, match="bulk_id is required"):
        SlabUnit(
            slab_unit.to_atoms(),
            surface_id="cu_h1k1l1_t1",
        )


def test_canonicalize_arbitrary_rotation(slab_unit: SlabUnit) -> None:
    rotated = slab_unit.to_atoms()
    rotated.rotate(37.0, "y", rotate_cell=True)
    canonical = canonicalize_slab_unit(rotated)
    result = SlabUnit(canonical)
    cell = result.to_atoms(copy=False).cell.array
    assert cell[0, 1:] == pytest.approx([0.0, 0.0], abs=1.0e-12)
    assert cell[1, 2] == pytest.approx(0.0, abs=1.0e-12)
    assert cell[2, 2] > 0.0


def test_canonicalize_corrects_negative_c_basis_without_removing_oblique_part() -> None:
    """Correct the c_z sign to enforce canonical frame invariance, not surface generation."""

    atoms = Atoms(
        "Cu2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        cell=[[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.8, -0.3, -3.0]],
        pbc=[True, True, False],
    )

    canonical = canonicalize_slab_unit(atoms, align_top=False)
    c_vector = canonical.cell.array[2]

    assert c_vector == pytest.approx([-0.8, 0.3, 3.0])
    assert np.linalg.norm(c_vector[:2]) == pytest.approx(np.hypot(0.8, 0.3))


@pytest.mark.parametrize("purpose", [SlabPurpose.ADSORPTION, SlabPurpose.GAMMA])
def test_vasp_write(
    slab_unit: SlabUnit,
    purpose: SlabPurpose,
    tmp_path,
) -> None:
    slab = slab_unit.build_slab(purpose, tag_surface=False)
    output = slab.write_vasp(tmp_path / purpose.value)
    assert output.name == f"{purpose.value}.vasp"
    restored = read(output)
    assert restored.numbers.tolist() == slab.to_atoms(copy=False).numbers.tolist()
    assert restored.cell.array == pytest.approx(slab.to_atoms(copy=False).cell.array)


def test_vasp_sort_groups_species_without_mutating_internal_order(tmp_path) -> None:
    atoms = Atoms(
        symbols=["O", "Cu", "O", "Cu"],
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
        cell=np.eye(3) * 4.0,
        pbc=True,
    )
    structure = SlabUnit(
        atoms,
        check=False,
    )

    assert structure.vasp_atom_order() == (1, 3, 0, 2)
    output = structure.write_vasp(tmp_path / "grouped")
    restored = read(output)

    assert restored.get_chemical_symbols() == ["Cu", "Cu", "O", "O"]
    assert structure.to_atoms(copy=False).get_chemical_symbols() == [
        "O",
        "Cu",
        "O",
        "Cu",
    ]
