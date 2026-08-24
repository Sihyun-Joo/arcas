from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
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
        replace(protocol, kpoint_centering="Gamma")
    with pytest.raises(ValueError, match="infinity"):
        replace(protocol, kpoint_vector_norm="euclidean")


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
