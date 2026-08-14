from __future__ import annotations

import shutil

import numpy as np
import yaml
from ase import Atoms

from arcas.calculations.calculation_identifiers import (
    CalculationPurpose,
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.calculation_results import RunStatus, SinglePointResult
from arcas.config import file_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.adsorption_trajectory_repository import (
    ReconstructedAdsorptionFrame,
)
from arcas.structures.base import AtomicStructure
import arcas.workflows.tower_vasp.energy_force.preparation as energy_force_run
from arcas.workflows.tower_vasp.bundle import extract_nurion_bundle
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig


def _selected_frame() -> ReconstructedAdsorptionFrame:
    """DB 없이 prepare 전체 계약을 시험할 작은 TTF adsorption frame을 만든다."""

    atoms = Atoms(
        "Cu3H",
        positions=[
            [0.0, 0.0, 2.0],
            [1.8, 0.0, 2.0],
            [0.9, 1.5, 2.0],
            [0.9, 0.5, 3.4],
        ],
        cell=[[4.0, 0.0, 0.0], [0.0, -4.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, False],
        tags=[1, 1, 1, 2],
    )
    atoms.new_array("atom_index", np.arange(len(atoms), dtype=np.int64))
    initial = AtomicStructure(atoms)
    frame_id = "surface1__ads-H__src-heuristic__cfg-000__frame-0000"
    selected = AtomicStructure(
        atoms,
        structure_id=frame_id,
        metadata={
            "selected_frame_anomaly": {
                "primary_code": 0,
                "detected_codes": (),
                "surface_reference": "initial_adsorbate_slab",
                "initial_adsorbate_bond_count": 0,
                "broken_adsorbate_bond_count": 0,
                "adsorbate_min_height_from_surface_top_A": 1.4,
                "adsorbate_max_depth_below_surface_bottom_A": -1.4,
                "surface_new_bond_count": 0,
                "surface_lost_bond_count": 0,
            },
            "primary_parity_included": True,
            "audit_membership_codes": (),
        },
    )
    fingerprint = atoms_fingerprint(atoms)
    return ReconstructedAdsorptionFrame(
        initial_structure=initial,
        selected_structure=selected,
        adsorbate="H",
        surface_id="surface1",
        source="heuristic",
        config_idx=0,
        frame_index=0,
        source_row_index=1,
        row_name="row-1",
        shard=0,
        trajectory_campaign="",
        n_frames=2,
        n_steps=1,
        in_db_position=0,
        is_fallback=False,
        is_screened_out=False,
        source_anomaly_raw="0",
        adsorbate_smiles="[H]",
        source_pbc=(True, True, False),
        tag_source="static_structure",
        trajectory_file_path="/archive/traj_H.parquet",
        trajectory_file_size=123,
        trajectory_file_mtime_ns=456,
        trajectory_file_num_rows=10,
        trajectory_file_num_row_groups=2,
        trajectory_schema_text_sha256="1" * 64,
        static_structure_file_path="/archive/static.parquet",
        static_structure_file_size=321,
        static_structure_file_mtime_ns=654,
        static_structure_file_num_rows=4,
        static_structure_file_num_row_groups=1,
        static_structure_schema_text_sha256="2" * 64,
        initial_content_sha256=fingerprint,
        selected_content_sha256=fingerprint,
    )



def test_create_bundle_reuses_reference_pool_without_recalculating(tmp_path, monkeypatch) -> None:
    """고정 SevenNet pool의 부분집합만 골라 Git 기반 VASP bundle을 만든다."""

    config = TowerVaspConfig.from_yaml_paths()
    frame = _selected_frame()
    structures, prepared_rows = (
        energy_force_run.build_energy_force_comparison_structures((frame,), config)
    )
    structure = structures[0]
    calculation_id = make_calculation_id(
        structure.structure_id,
        CalculationTask.SINGLE_POINT_WITH_FORCES,
        energy_force_run.ENERGY_FORCE_VALIDATION_CASE_ID,
        config.energy_force.sevennet_method_id,
        config.calculation.single_point.with_forces_protocol_id,
    )
    result = SinglePointResult(
        calculation_id=calculation_id,
        run_id=make_run_id(calculation_id, 1),
        structure_id=structure.structure_id,
        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
        purpose=CalculationPurpose.ADSORPTION,
        case_id=energy_force_run.ENERGY_FORCE_VALIDATION_CASE_ID,
        method_id=config.energy_force.sevennet_method_id,
        protocol_id=config.calculation.single_point.with_forces_protocol_id,
        status=RunStatus.SUCCESS,
        natoms=len(structure),
        energy_eV=-10.0,
        forces_eV_A=np.zeros((len(structure), 3)),
        mobility_mask=np.ones(len(structure), dtype=bool),
        profile_id="fake-profile",
        profile_validation_status="test",
        requested_batch_size=1,
        actual_batch_size=1,
        method_registry_sha256=config.method_registry.source_sha256,
        batch_profile_sha256=config.batch_profiles.source_sha256,
        model_artifact_id="fake-model",
        model_artifact_sha256="a" * 64,
    )

    pool = tmp_path / "reference_pool"
    pool_repository = VaspValidationRepository.create_new(pool)
    shutil.copyfile(
        config.energy_force.source_path,
        pool / "configs/energy_force.yaml",
    )
    pool_repository.write_prepared_frames("reference-pool", prepared_rows)
    result_part = pool_repository.write_sevennet_results(
        "gpu-shard-000",
        energy_force_run.build_sevennet_result_rows(
            (result,),
            config.energy_force.campaign_id,
        ),
    )
    write_atomic_yaml(
        pool / "provenance/gpu-shard-000.yaml",
        {
            "schema_version": 1,
            "shard_index": 0,
            "shard_count": 1,
            "frame_count": 1,
            "completed_at_utc": "2026-08-13T00:00:00+00:00",
            "part_sha256": file_sha256(result_part),
        },
        replace_existing=False,
    )
    write_atomic_yaml(
        pool / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": "reference-pool",
            "validation_type": "energy_force_reference_pool",
            "status": "prepared",
            "reference_datapoints_per_adsorbate": {"H": 1},
            "prepared_frame_count": 1,
            "source_tree_sha256": "b" * 64,
        },
        replace_existing=False,
    )
    original_pool_manifest_hash = file_sha256(pool / "manifest.yaml")

    config_path = tmp_path / "bundle.yaml"
    write_atomic_yaml(
        config_path,
        {
            "schema_version": 2,
            "campaign_id": "energy-force-pilot-test",
            "input": {"reference_pool_directory": str(pool)},
            "selection": {
                "datapoints_per_adsorbate": {"H": 1},
                "selection_seed": 20260813,
                "frame_ids_path": None,
            },
            "nurion": {
                "config_path": str(config.nurion.source_path),
                "worker_queues": [
                    {"queue_name": "flat", "maximum_active_worker_jobs": 2}
                ],
                "maximum_tasks_per_worker": 10,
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

    bundle = energy_force_run.create_energy_force_vasp_bundle(
        config_path=config_path
    )
    campaign = tmp_path / "runs/energy-force-pilot-test"
    assert bundle == tmp_path / "outgoing/energy-force-pilot-test.tgz"
    assert file_sha256(pool / "manifest.yaml") == original_pool_manifest_hash
    assert not (campaign / "package").exists()

    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text())
    assert manifest["counts"] == {
        "prepared_frames": 1,
        "sevennet_results": 1,
        "vasp_tasks": 1,
    }
    assert manifest["campaign_id"] == "energy-force-pilot-test"
    assert manifest["arcas_source"]["commit"] == "1" * 40
    repository = VaspValidationRepository.open_existing(campaign)
    prepared = repository.read_prepared_frames().to_pylist()[0]
    task = repository.read_tasks().to_pylist()[0]
    assert prepared["campaign_id"] == "energy-force-pilot-test"
    assert prepared["source_pbc"] == [True, True, False]
    assert prepared["comparison_pbc"] == [True, True, True]
    assert prepared["source_to_comparison_cell_basis_permutation"] == [1, 0, 2]
    assert prepared["source_selected_positions_A"] == prepared["comparison_positions_A"]
    assert task["input_part_reference"].startswith("inputs/prepared_frames/")

    extracted_parent = tmp_path / "extracted"
    extracted_parent.mkdir()
    extracted = extract_nurion_bundle(bundle, extracted_parent)
    assert (extracted / "checksums.sha256").is_file()
    assert (extracted / "configs/bundle_config.yaml").is_file()
