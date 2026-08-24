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
from arcas.workflows.tower_vasp.energy_force.pool_lifecycle import ReferencePoolConfig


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


def test_bulk_pool_feeds_bundle_creation_end_to_end(tmp_path, monkeypatch) -> None:
    """bulk pool에서 VASP bundle 생성까지 이어지는 §4.3 분기 사슬을 고정한다.

    validator의 그룹/개수 키 분기(분기 2), 표본 선택의 group_column(분기 3),
    staged campaign의 BULK 스키마 상속(분기 1), manifest의 structure_source 전파를
    가짜 계산 없이 한 번에 검증한다.
    """

    import arcas.workflows.tower_vasp.energy_force.preparation as energy_force_run
    from arcas.config import file_sha256
    from arcas.workflows.tower_vasp.configuration import TowerVaspConfig

    db_path = tmp_path / "hec_small.db"
    _write_structure_db(
        db_path,
        [
            (_atoms(), _kvp(0)),
            (_atoms(), _kvp(1, energy=-7.30)),
            (_atoms(), _kvp(2, label="random_poscar", energy=-7.10)),
        ],
    )
    config = _pool_config(tmp_path, _energy_force_yaml(tmp_path, db_path))
    pool = db_pool.prepare_reference_pool(config)

    tower = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=pool / "configs/energy_force.yaml"
    )
    repository = VaspValidationRepository.open_existing(pool)
    prepared = repository.read_prepared_frames().to_pylist()
    result_rows = [
        {
            "campaign_id": tower.energy_force.campaign_id,
            "frame_id": row["frame_id"],
            "calculation_id": f"calc-{row['frame_id']}",
            "run_id": f"calc-{row['frame_id']}__r01",
            "structure_id": row["frame_id"],
            "task": "single_point_with_forces",
            "purpose": "bulk_reference",
            "case_id": "energy-force-validation",
            "method_id": "zero",
            "protocol_id": tower.calculation.single_point.with_forces_protocol_id,
            "status": "success",
            "natoms": 2,
            # 재계산-저장 대조를 통과하는 값 (허용오차 5e-3 eV 내).
            "energy_eV": row["stored_sevennet_total_energy_eV"] + 1.0e-4,
            "forces_eV_A": [0.0] * 6,
            "mobility_mask": [True, True],
            "profile_id": "fake-profile",
            "profile_validation_status": "test",
            "requested_batch_size": 1,
            "actual_batch_size": 1,
            "method_registry_sha256": tower.method_registry.source_sha256,
            "batch_profile_sha256": tower.batch_profiles.source_sha256,
            "model_artifact_id": "sevennet_zero",
            "model_artifact_sha256": "a" * 64,
        }
        for row in prepared
    ]
    part = repository.write_sevennet_results("gpu-shard-000", result_rows)
    write_atomic_yaml(
        pool / "provenance/gpu-shard-000.yaml",
        {
            "schema_version": 1,
            "shard_index": 0,
            "shard_count": 1,
            "frame_count": len(result_rows),
            "completed_at_utc": "2026-08-18T00:00:00+00:00",
            "part_sha256": file_sha256(part),
        },
        replace_existing=False,
    )

    bundle_yaml = tmp_path / "bundle.yaml"
    write_atomic_yaml(
        bundle_yaml,
        {
            "schema_version": 4,
            "campaign_id": "hec-bundle-test",
            "input": {"reference_pool_directory": str(pool)},
            "selection": {
                "datapoints_per_group": {"production_mc": 1, "random_poscar": 1},
                "selection_seed": 20260818,
                "frame_ids_path": None,
            },
            "storage": {"prepared_frames_per_part": 100},
            "output": {
                "local_run_directory": str(tmp_path / "runs"),
                "outgoing_directory": str(tmp_path / "outgoing"),
            },
        },
        replace_existing=False,
    )
    monkeypatch.setattr(
        energy_force_run,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "1" * 40,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )

    bundle = energy_force_run.create_energy_force_vasp_bundle(config_path=bundle_yaml)
    assert bundle.name == "hec-bundle-test.tgz"

    campaign = tmp_path / "runs/hec-bundle-test"
    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["structure_source"] == "structure_db"
    assert manifest["sampling"]["selected_datapoints_per_group"] == {
        "production_mc": 1,
        "random_poscar": 1,
    }
    assert manifest["counts"]["vasp_tasks"] == 2
    campaign_repository = VaspValidationRepository.open_existing(campaign)
    assert campaign_repository.structure_source == "structure_db"
    selected = campaign_repository.read_prepared_frames().to_pylist()
    assert {row["source_label"] for row in selected} == {
        "production_mc",
        "random_poscar",
    }


def test_bundle_protocol_override_builds_ispin2_paired_campaign(tmp_path, monkeypatch) -> None:
    """같은 pool에서 protocol만 바꾼 paired campaign(ISPIN=2)의 계약을 고정한다.

    override는 검증 우회가 아니다 — replace가 교차검증을 재실행하며, campaign snapshot의
    vasp_protocol.yaml과 energy_force comparison이 함께 override protocol을 가리켜
    자기일관이 유지된다 (HEC 계획서 결정 1의 paired 대조 메커니즘).
    """

    import arcas.workflows.tower_vasp.energy_force.preparation as energy_force_run
    from arcas.config import file_sha256
    from arcas.workflows.tower_vasp.configuration import TowerVaspConfig

    db_path = tmp_path / "hec_small.db"
    _write_structure_db(
        db_path,
        [(_atoms(), _kvp(0)), (_atoms(), _kvp(1, label="random_poscar"))],
    )
    config = _pool_config(tmp_path, _energy_force_yaml(tmp_path, db_path))
    pool = db_pool.prepare_reference_pool(config)

    tower = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=pool / "configs/energy_force.yaml"
    )
    repository = VaspValidationRepository.open_existing(pool)
    prepared = repository.read_prepared_frames().to_pylist()
    result_rows = [
        {
            "campaign_id": tower.energy_force.campaign_id,
            "frame_id": row["frame_id"],
            "calculation_id": f"calc-{row['frame_id']}",
            "run_id": f"calc-{row['frame_id']}__r01",
            "structure_id": row["frame_id"],
            "task": "single_point_with_forces",
            "purpose": "bulk_reference",
            "case_id": "energy-force-validation",
            "method_id": "zero",
            "protocol_id": tower.calculation.single_point.with_forces_protocol_id,
            "status": "success",
            "natoms": 2,
            "energy_eV": row["stored_sevennet_total_energy_eV"],
            "forces_eV_A": [0.0] * 6,
            "mobility_mask": [True, True],
            "profile_id": "fake-profile",
            "profile_validation_status": "test",
            "requested_batch_size": 1,
            "actual_batch_size": 1,
            "method_registry_sha256": tower.method_registry.source_sha256,
            "batch_profile_sha256": tower.batch_profiles.source_sha256,
            "model_artifact_id": "sevennet_zero",
            "model_artifact_sha256": "a" * 64,
        }
        for row in prepared
    ]
    part = repository.write_sevennet_results("gpu-shard-000", result_rows)
    write_atomic_yaml(
        pool / "provenance/gpu-shard-000.yaml",
        {
            "schema_version": 1,
            "shard_index": 0,
            "shard_count": 1,
            "frame_count": len(result_rows),
            "completed_at_utc": "2026-08-18T00:00:00+00:00",
            "part_sha256": file_sha256(part),
        },
        replace_existing=False,
    )
    frame_ids_path = tmp_path / "frame_ids.yaml"
    write_atomic_yaml(
        frame_ids_path,
        {"schema_version": 1, "frame_ids": ["DFT15K_00000"]},
        replace_existing=False,
    )
    bundle_yaml = tmp_path / "bundle_ispin2.yaml"
    write_atomic_yaml(
        bundle_yaml,
        {
            "schema_version": 4,
            "campaign_id": "hec-ispin2-paired-test",
            "input": {
                "reference_pool_directory": str(pool),
                "vasp_protocol_config": str(
                    Path(db_pool.__file__).resolve().parents[5]
                    / "configs/calculations/vasp/mptrj_pbe_ispin2_static.yaml"
                ),
            },
            "selection": {
                "datapoints_per_group": {"production_mc": 1},
                "selection_seed": 20260818,
                "frame_ids_path": str(frame_ids_path),
            },
            "storage": {"prepared_frames_per_part": 100},
            "output": {
                "local_run_directory": str(tmp_path / "runs"),
                "outgoing_directory": str(tmp_path / "outgoing"),
            },
        },
        replace_existing=False,
    )
    monkeypatch.setattr(
        energy_force_run,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "1" * 40,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )

    energy_force_run.create_energy_force_vasp_bundle(config_path=bundle_yaml)

    campaign = tmp_path / "runs/hec-ispin2-paired-test"
    snapshot = yaml.safe_load(
        (campaign / "configs/vasp_protocol.yaml").read_text(encoding="utf-8")
    )
    assert snapshot["protocol_id"] == "mptrj-pbe-ispin2-static"
    assert snapshot["incar"]["ISPIN"] == 2
    energy_snapshot = yaml.safe_load(
        (campaign / "configs/energy_force.yaml").read_text(encoding="utf-8")
    )
    assert energy_snapshot["comparison"]["vasp_protocol_id"] == "mptrj-pbe-ispin2-static"
    tasks = VaspValidationRepository.open_existing(campaign).read_tasks().to_pylist()
    assert [row["vasp_protocol_id"] for row in tasks] == ["mptrj-pbe-ispin2-static"]
    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text(encoding="utf-8"))
    assert manifest["sampling"]["selection_policy"] == "explicit_frame_ids"
