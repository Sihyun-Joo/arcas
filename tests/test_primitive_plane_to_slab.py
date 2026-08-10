from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from arcas.structures import (
    PrimitivePlane,
    SlabBuildConfig,
    SlabPurpose,
    canonicalize_primitive_plane,
    round_trip_error,
)
from arcas.structures.builders import adsorption_repeat, gamma_repeat


@pytest.fixture
def primitive_plane() -> PrimitivePlane:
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
    return PrimitivePlane(
        atoms,
        surface_id="cu_h1k1l1_t1",
        bulk_id="cu",
        oriented_bulk_id="cu_h1k1l1",
        miller=(1, 1, 1),
        t_idx=1,
        shift=0.0,
    )


def test_adsorption_repeat_uses_normal_c_height(primitive_plane: PrimitivePlane) -> None:
    config = SlabBuildConfig(min_ab_A=8.0, min_thickness_A=10.0, vacuum_A=15.0)
    assert adsorption_repeat(primitive_plane.to_atoms(), config) == (2, 2, 4)


def test_gamma_repeat_uses_surface_normal_height_not_c_length(
    primitive_plane: PrimitivePlane,
) -> None:
    """gamma도 adsorption과 같이 법선 높이 ``c_z``를 쓴다(2026-08-06 결정).

    legacy ``slab_gamma_v4``는 ``|c|``를 썼지만, 기울어진 c에서 ``|c| > c_z``라
    목표 두께보다 얇은 slab이 만들어진다. 물리적으로 옳은 ``c_z``로 바꿨으므로
    이 케이스에서 legacy(2회)와 ARCAS(4회)의 반복 수가 의도적으로 다르다.
    """

    config = SlabBuildConfig(min_ab_A=8.0, min_thickness_A=10.0, vacuum_A=15.0)
    atoms = primitive_plane.to_atoms()
    cell = atoms.cell.array.copy()
    cell[2] = [4.0, 0.0, 3.0]  # |c|=5 Å이지만 surface-normal 높이는 3 Å다.
    atoms.set_cell(cell, scale_atoms=False)

    assert gamma_repeat(atoms, config) == (1, 1, 4)  # ceil(10/3) = 4, legacy는 ceil(10/5)=2
    # 같은 cell에서 adsorption의 z 반복과 정확히 같아야 한다.
    assert gamma_repeat(atoms, config)[2] == adsorption_repeat(atoms, config)[2]


@pytest.mark.parametrize("purpose", [SlabPurpose.ADSORPTION, SlabPurpose.GAMMA])
def test_build_and_round_trip(
    primitive_plane: PrimitivePlane,
    purpose: SlabPurpose,
) -> None:
    slab = primitive_plane.build_slab(purpose, tag_surface=False)
    assert slab.purpose is purpose
    assert slab.parent_structure_id == primitive_plane.surface_id
    assert np.all(slab.to_atoms(copy=False).pbc)
    assert round_trip_error(primitive_plane, purpose) < 1.0e-12


def test_adsorption_slab_has_exact_total_z_vacuum(
    primitive_plane: PrimitivePlane,
) -> None:
    slab = primitive_plane.build_slab(SlabPurpose.ADSORPTION, tag_surface=False)
    atoms = slab.to_atoms(copy=False)
    z_spread = float(np.ptp(atoms.positions[:, 2]))
    assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, z_spread + 15.0])


def test_gamma_slab_has_pure_z_cell_and_exact_total_vacuum(
    primitive_plane: PrimitivePlane,
) -> None:
    slab = primitive_plane.build_slab(SlabPurpose.GAMMA, tag_surface=False)
    atoms = slab.to_atoms(copy=False)
    z_spread = float(np.ptp(atoms.positions[:, 2]))
    assert atoms.cell.array[2] == pytest.approx([0.0, 0.0, z_spread + 15.0])


def test_surface_id_requires_bulk_id(primitive_plane: PrimitivePlane) -> None:
    with pytest.raises(ValueError, match="bulk_id is required"):
        PrimitivePlane(
            primitive_plane.to_atoms(),
            surface_id="cu_h1k1l1_t1",
        )


def test_canonicalize_arbitrary_rotation(primitive_plane: PrimitivePlane) -> None:
    rotated = primitive_plane.to_atoms()
    rotated.rotate(37.0, "y", rotate_cell=True)
    canonical = canonicalize_primitive_plane(rotated)
    result = PrimitivePlane(canonical)
    cell = result.to_atoms(copy=False).cell.array
    assert cell[0, 1:] == pytest.approx([0.0, 0.0], abs=1.0e-12)
    assert cell[1, 2] == pytest.approx(0.0, abs=1.0e-12)
    assert cell[2, 2] > 0.0


def test_canonicalize_corrects_negative_c_basis_without_removing_oblique_part() -> None:
    """c_z 부호 보정은 표면 생성이 아니라 canonical frame 불변조건이다."""

    atoms = Atoms(
        "Cu2",
        scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        cell=[[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.8, -0.3, -3.0]],
        pbc=[True, True, False],
    )

    canonical = canonicalize_primitive_plane(atoms, align_top=False)
    c_vector = canonical.cell.array[2]

    assert c_vector == pytest.approx([-0.8, 0.3, 3.0])
    assert np.linalg.norm(c_vector[:2]) == pytest.approx(np.hypot(0.8, 0.3))


@pytest.mark.parametrize("purpose", [SlabPurpose.ADSORPTION, SlabPurpose.GAMMA])
def test_vasp_write(
    primitive_plane: PrimitivePlane,
    purpose: SlabPurpose,
    tmp_path,
) -> None:
    slab = primitive_plane.build_slab(purpose, tag_surface=False)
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
    structure = PrimitivePlane(
        atoms,
        check=False,
    )

    assert structure.vasp_atom_order() == (1, 3, 0, 2)
    output = structure.write_vasp(tmp_path / "grouped")
    restored = read(output)

    assert restored.get_chemical_symbols() == ["Cu", "Cu", "O", "O"]
    assert structure.to_atoms(copy=False).get_chemical_symbols() == ["O", "Cu", "O", "Cu"]
