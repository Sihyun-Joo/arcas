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
    """기본 YAML의 static RPBE-D3 계약과 nested mapping 불변성을 확인한다."""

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
    """left-handed cell 보정, stable species sort와 양방향 index를 실제 writer로 검증한다."""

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
    # campaign snapshot 순서가 이 task의 POSCAR species 순서와 달라도 원소별 신원으로 찾는다.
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
    """이전 attempt 산출물이 새 parser에 섞이지 않도록 기존 파일을 거부한다."""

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
    """현행 oc20 protocol 검증의 거부 동작을 리팩터 전에 고정한다 (Phase 1 characterization).

    Phase 1에서 하드코딩 가드를 protocol_type 계약 조회로 옮긴 뒤에도 같은 입력이
    같은 이유로 거부되어야 흡착 경로의 동작 보존이 증명된다.
    """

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
    # oc20 계약은 길이 밀도 공식만 허용한다 — MPtrj 규칙이 섞이면 거부.
    with pytest.raises(ValueError, match="generation_method"):
        replace(protocol, kpoints=ReciprocalDensityKpoints(reciprocal_density=64))


def test_surface_kpoint_grid_keeps_z_one_for_large_cubic_cell(tmp_path) -> None:
    """표면 공식이 큰 정육면체 cell에서도 z=1을 유지함을 고정한다 (Phase 1 characterization).

    18.18 Å cell은 round(40/18.18)=2라 in-plane grid가 2이고, 현행 oc20 계약은 z를 항상
    1로 둔다. Phase 1의 grid_mode 일반화 뒤에도 surface 경로는 정확히 이 값을 유지해야
    하고, 새 isotropic 경로만 z에도 공식을 적용해 (2,2,2)를 만들게 된다.
    """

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
    """계약 표에 없는 protocol_type은 조용한 기본값 없이 즉시 거부한다.

    protocol_type 오타가 다른 계약으로 조용히 해석되면 물리 설정 검증 전체가
    무의미해지므로, 지원 목록을 오류 문장에 함께 보여 준다.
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
    """mptrj-pbe-static 계약을 만족하는 시험용 protocol 인스턴스를 만든다.

    oc20 기본 protocol에서 계약 관련 필드(MP k-point 규칙·KPAR·variant 명시)만 바꿔
    구성해, 실제 YAML과 독립적으로 계약 분기를 고정한다.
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
    """mptrj-pbe-static 계약의 수용·거부 동작을 YAML 작성(2-c) 전에 고정한다."""

    protocol = _mptrj_protocol()
    assert protocol.contract.required_method_dispersion is None

    with pytest.raises(ValueError, match="unsupported INCAR tags"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "IVDW": 12})
    with pytest.raises(ValueError, match="MPtrj-aligned PBE static"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "GGA": "RP"})
    with pytest.raises(ValueError, match="MPtrj-aligned PBE static"):
        replace(protocol, incar={**_MPTRJ_TEST_INCAR, "NSW": 5})
    # MPtrj 계약은 pymatgen reciprocal density 규칙만 허용한다 — 길이 밀도 공식은 거부.
    with pytest.raises(ValueError, match="generation_method"):
        replace(protocol, kpoints=VaspProtocolConfig.from_yaml().kpoints)
    with pytest.raises(ValueError, match="mp_like"):
        replace(protocol, potcar_setup_profile="minimal")


def test_length_density_policy_validates_axis_policy() -> None:
    """길이 밀도 정책의 축 정책·z_grid 정합성 검사를 정책 객체 자체가 수행한다."""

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
        # pymatgen 2026.7.31 MPRelaxSet(reciprocal_density 64) 실측값을 고정한다.
        # 15 Å는 round(25.13/15)=2 였을 경계라, MP의 floor 규칙(1)이 지켜지는지 잡는 값이다.
        ([12.0, 12.0, 12.0], (2, 2, 2), "Monkhorst-Pack"),
        ([15.0, 15.0, 15.0], (1, 1, 1), "Gamma"),
        ([18.18, 18.18, 18.18], (1, 1, 1), "Gamma"),
        ([5.0, 5.0, 5.0], (5, 5, 5), "Gamma"),
        # hexagonal(a=5, c=8, γ=120°): 짝수 없이 홀수 grid + hexagonal → Gamma.
        ([[5.0, 0.0, 0.0], [-2.5, 4.330127018922193, 0.0], [0.0, 0.0, 8.0]], (5, 5, 3), "Gamma"),
    ],
)
def test_mptrj_reciprocal_density_kpoints_follow_mprelaxset(
    tmp_path, cell, expected_grid, expected_centering
) -> None:
    """MPtrj 정책이 MPRelaxSet과 같은 grid·centering을 내는지 값으로 고정한다.

    ARCAS가 채택한 MPtrj 규칙의 결과를 리터럴로 박아, pymatgen 버전이 바뀌어 규칙이
    달라지면 조용히 따라가지 않고 이 테스트가 먼저 실패하게 한다.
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
    # Γ-only는 단일 k-point일 때만 — (5,5,5) Gamma-centered는 아니다.
    assert record.is_gamma_only is (expected_grid == (1, 1, 1))


def test_gamma_only_inputs_reject_kpar_above_one(tmp_path) -> None:
    """Γ 한 점인데 KPAR>1이면 랭크를 놀리므로 입력 작성 단계에서 거부한다."""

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
    """MPtrj 정책이 18.18 Å HEC cell에서 Γ 한 점을 생성함을 고정한다 (결정 17).

    이전 길이 밀도 40은 같은 셀에 2×2×2를 만들었다 — 학습 PES(MPtrj)와 다른 k-point.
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
    """mp_like profile은 variant 표에 없는 원소를 bare 이름으로 통과시키지 않는다.

    목록 밖 원소가 MP와 다른 POTCAR로 조용히 계산되는 것이 가장 발견하기 어려운
    오류이므로, snapshot 생성 시점에 즉시 거부한다.
    """

    protocol = _mptrj_protocol()
    potcar_root = tmp_path / "potpaw_PBE"
    _write_fake_potcar(potcar_root, "Ag")
    with pytest.raises(ValueError, match="requires an explicit"):
        build_potcar_snapshot(["Ag"], protocol, potcar_root=potcar_root)
