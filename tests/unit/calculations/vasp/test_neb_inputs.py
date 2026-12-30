"""Native input validation using a real common writer. VASP execution is not performed."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read

from arcas.calculations.vasp.neb_config import BandConfig, StageConfig
from arcas.calculations.vasp.neb_inputs import write_band, write_endpoint
from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
from arcas.calculations.vasp.vasp_inputs import build_potcar_snapshot
from arcas.config.loader import default_config_path


def _inputs(tmp_path):
    protocol = VaspProtocolConfig.from_yaml(
        default_config_path("calculations/vasp/oc20_rpbe_d3_neb.yaml")
    )
    root = tmp_path / "potcar"
    for symbol in ["H", "O", "Pt"]:
        folder = root / symbol
        folder.mkdir(parents=True)
        (folder / "POTCAR").write_text(f"TITEL = PAW_PBE {symbol} test\n")
    snapshot = build_potcar_snapshot(["Pt", "H", "O"], protocol, potcar_root=root)
    atoms = Atoms(
        "OPtH", positions=[[1, 1, 3], [1, 1, 1], [1, 1, 4]], cell=[10, 10, 15], pbc=True
    )
    atoms.set_array("atom_uid", np.array(["oa", "metal", "h"]))
    atoms.set_constraint(FixAtoms(indices=[1]))
    images = [atoms.copy() for _ in range(3)]
    images[1].positions[0, 0] += 0.2
    images[2].positions[0, 0] += 0.4
    stage = StageConfig(True, 0.05, 10, "quick_min", 0.1, 0.2)
    config = BandConfig(
        3,
        5,
        stage,
        stage,
        0.03,
        10,
        0.5,
        1e-8,
        1e-8,
        0.5,
        2,
        1e-5,
        "raw_or_matched_static",
        1e-4,
        1e-5,
        3.0,
        2.5,
    )
    return protocol, root, snapshot, images, config


def test_band_uses_one_mapping_and_only_root_electronic_files(tmp_path):
    protocol, root, snapshot, images, config = _inputs(tmp_path)
    output = tmp_path / "band"
    output.mkdir()
    written = write_band(
        images,
        output,
        protocol,
        config,
        "ordinary",
        potcar_root=root,
        potcar_snapshot=snapshot,
        resources={"NCORE": 1},
        total_ranks=4,
        consumed_steps=4,
    )
    assert written.remaining_steps == 6
    assert written.record.poscar_to_arcas_atom_index == (2, 0, 1)
    assert written.incar["LCLIMB"] is False
    assert "NSW = 6" in (output / "INCAR").read_text()
    assert not (output / "POSCAR").exists()
    for index in range(3):
        folder = output / f"{index:02d}"
        assert [f.name for f in folder.iterdir()] == ["POSCAR"]
        restored = read(folder / "POSCAR", format="vasp")
        np.testing.assert_allclose(
            restored.positions, images[index].positions[[2, 0, 1]]
        )
        assert restored.constraints[0].get_indices().tolist() == [2]


def test_endpoint_and_matched_force_keep_native_hamiltonian(tmp_path):
    protocol, root, snapshot, images, config = _inputs(tmp_path)
    for force_validation in [False, True]:
        folder = tmp_path / str(force_validation)
        folder.mkdir()
        write_endpoint(
            images[0],
            folder,
            protocol,
            potcar_root=root,
            potcar_snapshot=snapshot,
            fmax=0.03,
            max_steps=100,
            potim=0.5,
            resources={"NCORE": 1},
            force_validation=force_validation,
        )
        text = (folder / "INCAR").read_text()
        assert "EDIFF = 1e-06" in text
        assert "LCLIMB" not in text and "IMAGES" not in text
        assert ("NSW = 0" if force_validation else "NSW = 100") in text


def test_changed_uid_is_rejected_before_writer(tmp_path):
    protocol, root, snapshot, images, config = _inputs(tmp_path)
    images[1].arrays["atom_uid"][0] = "xx"
    output = tmp_path / "band"
    output.mkdir()
    with pytest.raises(ValueError, match="atom_uid"):
        write_band(
            images,
            output,
            protocol,
            config,
            "ordinary",
            potcar_root=root,
            potcar_snapshot=snapshot,
            resources={"NCORE": 1},
            total_ranks=4,
        )
    assert not list(output.iterdir())


def test_common_writer_cannot_override_native_electronic_protocol(tmp_path):
    from arcas.calculations.vasp.vasp_inputs import write_inputs
    from arcas.structures.base import AtomicStructure

    protocol, root, snapshot, images, config = _inputs(tmp_path)
    output = tmp_path / "bad"
    output.mkdir()
    with pytest.raises(ValueError, match="electronic protocol"):
        write_inputs(
            AtomicStructure(images[0]),
            output,
            protocol,
            potcar_root=root,
            potcar_snapshot=snapshot,
            source_to_comparison_cell_basis_permutation=(0, 1, 2),
            incar={**protocol.incar, "ENCUT": 999},
        )
    assert not list(output.iterdir())
