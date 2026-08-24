from __future__ import annotations

import sys

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.db import connect

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import EnergyForceValidationConfig
import arcas.workflows.tower_vasp.energy_force.db_pool as db_pool
from arcas.workflows.tower_vasp.energy_force.traj_pool import ReferencePoolConfig


def _write_structure_db(path, rows) -> None:
    """kvp 계약을 갖춘 소형 ASE 구조 DB를 만든다."""

    database = connect(path)
    for atoms, key_value_pairs in rows:
        database.write(atoms, key_value_pairs=key_value_pairs)


def _atoms(pbc=True) -> Atoms:
    return Atoms(
        "CuAg",
        positions=[[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=pbc,
    )


def _kvp(index: int, label: str = "production_mc", energy: float = -7.25) -> dict:
    return {
        "dataset_id": f"DFT15K_{index:05d}",
        "structure_hash": f"hash-{index:05d}",
        "candidate_source": label,
        "sevennet_total_energy_eV": energy,
    }


def _energy_force_yaml(tmp_path, db_path) -> "Path":
    base = yaml.safe_load(
        EnergyForceValidationConfig.from_yaml().source_path.read_text(encoding="utf-8")
    )
    document = {
        "schema_version": 3,
        "campaign_id": "hec-db-pool-test",
        "source": {
            "type": "structure_db",
            "db_path": str(db_path),
            "frame_id_key": "dataset_id",
            "structure_hash_key": "structure_hash",
            "source_label_key": "candidate_source",
            "stored_energy_key": "sevennet_total_energy_eV",
            "stored_energy_tolerance_eV": 5.0e-3,
            "source_labels": ["production_mc", "random_poscar"],
            "source_pbc": [True, True, True],
        },
        "comparison": {
            "sevennet_method_id": "zero",
            "vasp_protocol_id": "mptrj-pbe-ispin1-static",
            "vasp_protocol_config": "calculations/vasp/mptrj_pbe_ispin1_static.yaml",
            "pbc": [True, True, True],
        },
        "metrics": dict(base["metrics"]),
        "report": dict(base["report"]),
    }
    path = tmp_path / "energy_force.yaml"
    write_atomic_yaml(path, document, replace_existing=False)
    return path


def _pool_config(tmp_path, energy_force_path) -> ReferencePoolConfig:
    slurm_script = tmp_path / "run_shard.sh"
    slurm_script.write_text("#!/bin/bash\n", encoding="utf-8")
    document = {
        "schema_version": 1,
        "paths": {
            "arcas_project_root": str(Path(db_pool.__file__).resolve().parents[5]),
            "python_executable": sys.executable,
            "tower_energy_force_config": str(energy_force_path),
            "reference_pool_campaign": str(tmp_path / "pool"),
            "slurm_script": str(slurm_script),
            "log_directory": str(tmp_path / "logs"),
        },
        "calculation": {"gpu_shard_count": 1},
        "slurm": {
            "partition": "gpu",
            "gpu_resource": "gpu:1",
            "cpus_per_task": 4,
            "memory": "16G",
            "walltime": "01:00:00",
        },
    }
    path = tmp_path / "pool_config.yaml"
    write_atomic_yaml(path, document, replace_existing=False)
    return ReferencePoolConfig.from_yaml(path)


from pathlib import Path  # noqa: E402  (helper 타입 힌트용)


def test_prepare_reference_pool_builds_bulk_rows_from_db(tmp_path) -> None:
    """DB 전 row가 BULK 스키마 pool이 되고 manifest가 출처·개수를 기록함을 고정한다."""

    db_path = tmp_path / "hec_small.db"
    _write_structure_db(
        db_path,
        [
            (_atoms(), _kvp(0)),
            (_atoms(), _kvp(1)),
            (_atoms(), _kvp(2, label="random_poscar", energy=-7.10)),
        ],
    )
    config = _pool_config(tmp_path, _energy_force_yaml(tmp_path, db_path))

    campaign = db_pool.prepare_reference_pool(config)

    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["structure_source"] == "structure_db"
    assert manifest["reference_datapoints_per_source_label"] == {
        "production_mc": 2,
        "random_poscar": 1,
    }
    assert manifest["prepared_frame_count"] == 3
    assert manifest["stored_energy_tolerance_eV"] == 5.0e-3

    repository = VaspValidationRepository.open_existing(campaign)
    assert repository.structure_source == "structure_db"
    rows = repository.read_prepared_frames().to_pylist()
    assert len(rows) == 3
    first = next(row for row in rows if row["frame_id"] == "DFT15K_00000")
    assert first["source_label"] == "production_mc"
    assert first["tags"] == [0, 0]
    assert first["source_to_comparison_cell_basis_permutation"] == [0, 1, 2]
    assert first["stored_sevennet_total_energy_eV"] == -7.25
    # snapshot 관례: pool이 자기완결로 protocol을 갖는다.
    assert (campaign / "configs/vasp_protocol.yaml").is_file()


def test_read_structure_db_rows_rejects_contract_violations(tmp_path) -> None:
    """TTF 주기성·선언 밖 라벨은 조용히 건너뛰지 않고 즉시 거부한다."""

    db_path = tmp_path / "bad_pbc.db"
    _write_structure_db(db_path, [(_atoms(pbc=[True, True, False]), _kvp(0))])
    config = _pool_config(tmp_path, _energy_force_yaml(tmp_path, db_path))
    with pytest.raises(ValueError, match="TTT"):
        db_pool.prepare_reference_pool(config)

    db_path = tmp_path / "bad_label.db"
    _write_structure_db(db_path, [(_atoms(), _kvp(0, label="unknown_mc"))])
    other = tmp_path / "other"
    other.mkdir()
    config = _pool_config(other, _energy_force_yaml(other, db_path))
    with pytest.raises(ValueError, match="undeclared source label"):
        db_pool.prepare_reference_pool(config)


def test_stored_energy_agreement_gate() -> None:
    """전수 대조가 위반 구조를 명시하며 중단함을 고정한다 (계획서 결정 10)."""

    prepared = [
        {"frame_id": "A", "stored_sevennet_total_energy_eV": -10.0},
        {"frame_id": "B", "stored_sevennet_total_energy_eV": -20.0},
    ]
    matching = [
        {"frame_id": "A", "energy_eV": -10.0004},
        {"frame_id": "B", "energy_eV": -19.9996},
    ]
    db_pool.verify_stored_energy_agreement(prepared, matching, 5.0e-3)

    drifted = [
        {"frame_id": "A", "energy_eV": -10.0004},
        {"frame_id": "B", "energy_eV": -21.5},
    ]
    with pytest.raises(RuntimeError, match="disagree.*B"):
        db_pool.verify_stored_energy_agreement(prepared, drifted, 5.0e-3)
