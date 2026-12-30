from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from arcas.calculations.vasp.vasp_config import (
    LengthDensityKpoints,
    ReciprocalDensityKpoints,
    VaspProtocolConfig,
)
from arcas.calculations.vasp.vasp_inputs import (
    build_potcar_snapshot,
    make_right_handed_cell_copy,
    write_vasp_single_point_inputs,
)
from arcas.structures.base import AtomicStructure


def _write_fake_potcar(root, variant: str) -> None:
    directory = root / variant
    directory.mkdir(parents=True)
    (directory / "POTCAR").write_text(
        f"TITEL  = PAW_PBE {variant} test\ncomponent-{variant}\n",
        encoding="utf-8",
    )


def test_default_vasp_protocol_is_immutable_and_explicit() -> None:
    """Verify the static RPBE-D3 agreement and nested mapping invariance in the base YAML."""

    protocol = VaspProtocolConfig.from_yaml()

    assert protocol.protocol_id == "oc20-rpbe-d3-static-v1"
    assert protocol.incar["NELM"] == 200
    assert protocol.incar["EDIFF"] == 1.0e-4
    assert "KPAR" not in protocol.incar
    assert "LCHARG" not in protocol.incar
    with pytest.raises(TypeError):
        protocol.incar["ENCUT"] = 999  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        protocol.protocol_id = "changed"  # type: ignore[misc]


def test_vasp_input_round_trip_and_force_mappings_use_arcas_order(tmp_path) -> None:
    """Verify left-handed cell correction, stable species sorting, and bidirectional indexing against
    the actual writer.
    """

    protocol = VaspProtocolConfig.from_yaml()
    atoms = Atoms(
        symbols=["O", "Cu", "O", "Cu", "H"],
        positions=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [1.0, 1.1, 1.2],
            [1.3, 1.4, 1.5],
        ],
        cell=[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, -10.0]],
        pbc=True,
        tags=[0, 1, 0, 1, 2],
    )
    source = AtomicStructure(atoms, structure_id="frame-1")
    comparison, basis_permutation = make_right_handed_cell_copy(source, protocol)

    assert basis_permutation == (1, 0, 2)
    assert np.linalg.det(comparison.to_atoms().cell.array) > 0
    np.testing.assert_array_equal(comparison.to_atoms().positions, atoms.positions)
    np.testing.assert_array_equal(comparison.to_atoms().get_tags(), atoms.get_tags())

    potcar_root = tmp_path / "potpaw_PBE"
    for variant in ("H", "Cu", "O"):
        _write_fake_potcar(potcar_root, variant)
    # Finds the element identity based on elemental composition regardless of the order of the
    # campaign snapshot sequence relative to the POSCAR species order.
    snapshot = build_potcar_snapshot(
        ["H", "O", "Cu"], protocol, potcar_root=potcar_root
    )
    calculation_directory = tmp_path / "calculation"
    calculation_directory.mkdir()
    record = write_vasp_single_point_inputs(
        comparison,
        calculation_directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=snapshot,
        source_to_comparison_cell_basis_permutation=basis_permutation,
    )

    assert record.poscar_to_arcas_atom_index == (1, 3, 4, 0, 2)
    assert record.arcas_to_poscar_atom_index == (3, 0, 4, 1, 2)
    assert record.potcar_component_symbols == ("Cu", "H", "O")
    assert record.source_to_comparison_cell_basis_permutation == (1, 0, 2)
    assert set(path.name for path in calculation_directory.iterdir()) == {
        "POSCAR",
        "INCAR",
        "KPOINTS",
        "POTCAR",
    }
    restored = read(calculation_directory / "POSCAR", format="vasp")
    assert restored.get_chemical_symbols() == ["Cu", "Cu", "H", "O", "O"]
    assert "13 20 1" in (calculation_directory / "KPOINTS").read_text()
    assert record.kpoint_grid == (13, 20, 1)
    assert record.kpoint_centering == "Monkhorst-Pack"
    assert record.is_gamma_only is False
    incar = (calculation_directory / "INCAR").read_text()
    assert "EDIFF = 0.0001" in incar
    assert "KPAR" not in incar
    assert "LCHARG" not in incar


def test_vasp_writer_refuses_nonempty_directory(tmp_path) -> None:
    """Refuse the existing file to prevent previous attempt outputs from being mixed with the new
    parser.
    """

    protocol = VaspProtocolConfig.from_yaml()
    structure = AtomicStructure(
        Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    )
    directory = tmp_path / "calculation"
    directory.mkdir()
    (directory / "old.OUTCAR").write_text("old")

    with pytest.raises(FileExistsError, match="must be empty"):
        write_vasp_single_point_inputs(
            structure,
            directory,
            protocol,
            potcar_root=tmp_path,
            potcar_snapshot={},
            source_to_comparison_cell_basis_permutation=(0, 1, 2),
        )


def test_vasp_protocol_rejects_contract_violations() -> None:
    """Reject unsupported tags and incompatible settings in the OC20 protocol."""

    protocol = VaspProtocolConfig.from_yaml()
    base_incar = dict(protocol.incar)

    with pytest.raises(ValueError, match="unsupported INCAR tags"):
        replace(protocol, incar={**base_incar, "ALGO": "Fast"})
    with pytest.raises(ValueError, match="missing required INCAR tags"):
        replace(protocol, incar={k: v for k, v in base_incar.items() if k != "NELM"})
    with pytest.raises(ValueError, match="RPBE-D3"):
        replace(protocol, incar={**base_incar, "GGA": "PE"})
    with pytest.raises(ValueError, match="RPBE-D3"):
        replace(protocol, incar={**base_incar, "IVDW": 11})
    with pytest.raises(ValueError, match="static"):
        replace(protocol, incar={**base_incar, "NSW": 3})
    with pytest.raises(ValueError, match="minimal"):
        replace(protocol, potcar_setup_profile="mp_like")
    with pytest.raises(ValueError, match="Monkhorst-Pack"):
        replace(protocol.kpoints, centering="Gamma")
    with pytest.raises(ValueError, match="infinity"):
        replace(protocol.kpoints, vector_norm="euclidean")
    # oc20 contract only allows the length density formula—mixing MPtrj rules is rejected.
    with pytest.raises(ValueError, match="generation_method"):
        replace(protocol, kpoints=ReciprocalDensityKpoints(reciprocal_density=64))


def test_surface_kpoint_grid_keeps_z_one_for_large_cubic_cell(tmp_path) -> None:
    """Keep one k-point along the surface normal even for a large cubic cell."""

    protocol = VaspProtocolConfig.from_yaml()
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "H")
    snapshot = build_potcar_snapshot(["H"], protocol, potcar_root=potcar_root)
    structure = AtomicStructure(
        Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[18.18, 18.18, 18.18], pbc=True),
        structure_id="frame-cube",
    )
    directory = tmp_path / "calculation"
    directory.mkdir()
    write_vasp_single_point_inputs(
        structure,
        directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=snapshot,
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
    )

    assert "2 2 1" in (directory / "KPOINTS").read_text()


def test_vasp_protocol_rejects_unknown_protocol_type() -> None:
    """Reject immediately any protocol_type not listed in the agreement table without providing a
    silent default.

    If the protocol_type has a typo that is silently interpreted as another contract, the
    physical setup validation becomes meaningless, so the supported list is displayed alongside
    the error message.
    """

    protocol = VaspProtocolConfig.from_yaml()
    with pytest.raises(ValueError, match="unknown VASP protocol_type"):
        replace(protocol, protocol_type="mptrj-typo-static")


_MPTRJ_TEST_INCAR = {
    "SYSTEM": "HEC216-test",
    "GGA": "PE",
    "ENCUT": 520.0,
    "PREC": "Accurate",
    "ALGO": "Fast",
    "EDIFF": 1.0e-5,
    "ISMEAR": 0,
    "SIGMA": 0.05,
    "ISPIN": 1,
    "ISYM": 0,
    "LREAL": "Auto",
    "LASPH": True,
    "LWAVE": False,
    "LCHARG": False,
    "ICHARG": 2,
    "NELM": 100,
    "NELMIN": 4,
    "NSW": 0,
    "IBRION": -1,
    "ISIF": 2,
    "LMAXMIX": 6,
    "NCORE": 4,
    "KPAR": 2,
}


def _mptrj_protocol():
    """Create a test protocol instance satisfying the mptrj-pbe-static contract.

    Modifies only the contract-related fields (MP k-point rule, KPAR, variant specification)
    from the oc20 base protocol to fix the contract branching independently of the actual YAML.
    """

    base = VaspProtocolConfig.from_yaml()
    return replace(
        base,
        protocol_id="mptrj-pbe-ispin1-static",
        protocol_type="mptrj-pbe-static",
        method_id="mpa",
        incar={**_MPTRJ_TEST_INCAR, "KPAR": 1},
        kpoints=ReciprocalDensityKpoints(reciprocal_density=64),
        potcar_setup_profile="mp_like",
        potcar_element_variants={"H": "", "Cu": "_pv"},
    )


def test_mptrj_contract_accepts_hec_incar_and_rejects_variations() -> None:
    """Fix the acceptance or rejection action for mptrj-pbe-static contracts before YAML generation
    (2-c).
    """

    protocol = _mptrj_protocol()
    assert protocol.contract.required_method_dispersion is None

    with pytest.raises(ValueError, match="unsupported INCAR tags"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "IVDW": 12})
    with pytest.raises(ValueError, match="MPtrj-aligned PBE static"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "GGA": "RP"})
    with pytest.raises(ValueError, match="MPtrj-aligned PBE static"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "NSW": 5})
    # The MPtrj contract only allows pymatgen reciprocal density rules—the length density
    # formula is rejected.
    with pytest.raises(ValueError, match="generation_method"):
        replace(protocol, kpoints=VaspProtocolConfig.from_yaml().kpoints)
    with pytest.raises(ValueError, match="mp_like"):
        replace(protocol, potcar_setup_profile="minimal")


def test_length_density_policy_validates_axis_policy() -> None:
    """Perform length density policy's axis policy and z_grid compatibility check; the policy object
    itself conducts this validation.
    """

    surface = VaspProtocolConfig.from_yaml().kpoints
    assert isinstance(surface, LengthDensityKpoints)
    with pytest.raises(ValueError, match="z_grid"):
        replace(surface, z_grid=None)
    with pytest.raises(ValueError, match="must not declare z_grid"):
        replace(surface, grid_mode="isotropic")
    with pytest.raises(ValueError, match="grid_mode"):
        replace(surface, grid_mode="cubic")
    isotropic = replace(surface, grid_mode="isotropic", z_grid=None)
    assert isotropic.to_dict()["generation_method"] == "length_density"


@pytest.mark.parametrize(
    ("cell", "expected_grid", "expected_centering"),
    [
        # pymatgen 2026.7.31 MPRelaxSet(reciprocal_density 64) fixes measured values; 15 Å is
        # the boundary where round(25.13/15)=2, serving as a check for whether MP's floor rule
        # (1) is satisfied.
        ([12.0, 12.0, 12.0], (2, 2, 2), "Monkhorst-Pack"),
        ([15.0, 15.0, 15.0], (1, 1, 1), "Gamma"),
        ([18.18, 18.18, 18.18], (1, 1, 1), "Gamma"),
        ([5.0, 5.0, 5.0], (5, 5, 5), "Gamma"),
        # hexagonal(a=5, c=8, γ=120°): odd grid + hexagonal → Gamma.
        (
            [[5.0, 0.0, 0.0], [-2.5, 4.330127018922193, 0.0], [0.0, 0.0, 8.0]],
            (5, 5, 3),
            "Gamma",
        ),
    ],
)
def test_mptrj_reciprocal_density_kpoints_follow_mprelaxset(
    tmp_path, cell, expected_grid, expected_centering
) -> None:
    """Fix the value indicating whether the MPtrj policy adopts the same grid-centering as MPRelaxSet.

    Embeds the literal result of the MPtrj rule adopted by ARCAS such that when the pymatgen
    version changes and the rule differs, this test fails first instead of silently adapting.
    """

    protocol = _mptrj_protocol()
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "H")
    snapshot = build_potcar_snapshot(["H"], protocol, potcar_root=potcar_root)
    structure = AtomicStructure(
        Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=True),
        structure_id="frame-kpoints",
    )
    directory = tmp_path / "calculation"
    directory.mkdir()
    record = write_vasp_single_point_inputs(
        structure,
        directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=snapshot,
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
    )
    lines = (directory / "KPOINTS").read_text().splitlines()
    assert lines[2] == expected_centering
    assert tuple(int(v) for v in lines[3].split()) == expected_grid
    assert lines[4] == "0 0 0"
    assert record.kpoint_grid == expected_grid
    assert record.kpoint_centering == expected_centering
    # Γ-only is valid only for a single k-point — (5,5,5) Gamma-centered is not.
    assert record.is_gamma_only is (expected_grid == (1, 1, 1))


def test_gamma_only_inputs_reject_kpar_above_one(tmp_path) -> None:
    """Reject if KPAR > 1 because it would alter the rank, as a single point Γ is specified."""

    protocol = replace(_mptrj_protocol(), incar={**_MPTRJ_TEST_INCAR, "KPAR": 2})
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "H")
    snapshot = build_potcar_snapshot(["H"], protocol, potcar_root=potcar_root)
    structure = AtomicStructure(
        Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[18.18, 18.18, 18.18], pbc=True),
        structure_id="frame-hec-cube",
    )
    directory = tmp_path / "calculation"
    directory.mkdir()
    with pytest.raises(ValueError, match="Gamma-only but INCAR KPAR=2"):
        write_vasp_single_point_inputs(
            structure,
            directory,
            protocol,
            potcar_root=potcar_root,
            potcar_snapshot=snapshot,
            source_to_comparison_cell_basis_permutation=(0, 1, 2),
        )


def test_mptrj_kpoints_write_gamma_for_hec_cell(tmp_path) -> None:
    """Fix the MPtrj policy to generate a Γ point in an 18.18 Å HEC cell (Crystal 17).

    The previous length density of 40 created a 2×2×2 supercell — different k-point from the
    learned PES(MPtrj).
    """

    protocol = _mptrj_protocol()
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "H")
    snapshot = build_potcar_snapshot(["H"], protocol, potcar_root=potcar_root)
    structure = AtomicStructure(
        Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[18.18, 18.18, 18.18], pbc=True),
        structure_id="frame-hec-cube",
    )
    directory = tmp_path / "calculation"
    directory.mkdir()
    write_vasp_single_point_inputs(
        structure,
        directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=snapshot,
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
    )

    assert "Gamma\n1 1 1\n0 0 0" in (directory / "KPOINTS").read_text()
    incar_text = (directory / "INCAR").read_text()
    assert "GGA = PE" in incar_text
    assert "KPAR = 1" in incar_text
    assert "LASPH = .TRUE." in incar_text
    assert "IVDW" not in incar_text


def test_mp_like_profile_rejects_unlisted_potcar_element(tmp_path) -> None:
    """Return a profile that does not pass bare element names for elements not present in the variant
    table.

    Rejects immediately at snapshot generation time because it is the most difficult error to
    detect: elements outside the list are calculated silently with a POTCAR different from MP.
    """

    protocol = _mptrj_protocol()
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "Ag")
    with pytest.raises(ValueError, match="requires an explicit"):
        build_potcar_snapshot(["Ag"], protocol, potcar_root=potcar_root)
