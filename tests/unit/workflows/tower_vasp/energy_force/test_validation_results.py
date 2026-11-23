from __future__ import annotations

import shutil

import yaml

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.energy_force.validation_results import (
    finalize_energy_force_validation,
)
from arcas.workflows.tower_vasp.engine.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


def test_finalize_joins_metrics_plots_and_is_idempotent(tmp_path) -> None:
    """성공 한 건을 E0 기준 pair/metric/plot/result bundle로 한 번만 고정한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    repository = VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": config.energy_force.campaign_id,
            "arcas_source": {
                "commit": "1" * 40,
                "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
                "worktree_clean": True,
                "source_tree_sha256": "2" * 64,
            },
        },
        replace_existing=False,
    )
    for name, source in {
        "energy_force.yaml": config.energy_force.source_path,
        "hpc_template.yaml": config.hpc.source_path,
        "vasp_protocol.yaml": config.vasp_protocol.source_path,
        "execution.yaml": config.calculation_source_path,
        "anomalies.yaml": config.anomaly_source_path,
        "calculation_methods.yaml": config.method_registry.source_path,
        "execution_batch_profiles.yaml": config.batch_profiles.path,
    }.items():
        shutil.copyfile(source, campaign / "configs" / name)
    write_atomic_yaml(
        campaign / "configs/bundle_config.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    for name in ("arcas_git.yaml", "reference_pool.yaml", "input_hashes.yaml"):
        write_atomic_yaml(
            campaign / "provenance" / name,
            {"schema_version": 1},
            replace_existing=False,
        )

    frame_id = "frame-1"
    task_id = "frame-1__single_point_with_forces__energy-force-validation__oc20-d3__oc20-rpbe-d3-static-v1"
    task_row = {
        "campaign_id": config.energy_force.campaign_id,
        "task_id": task_id,
        "run_id": f"{task_id}__r01",
        "frame_id": frame_id,
        "vasp_protocol_id": config.vasp_protocol.protocol_id,
        "attempt": 1,
        "input_part_reference": (
            "inputs/prepared_frames/part-prepare.parquet#frame_id=frame-1"
        ),
    }
    frame_row = {
        "campaign_id": config.energy_force.campaign_id,
        "frame_id": frame_id,
        "surface_id": "surface-1",
        "adsorbate": "H",
        "source": "heuristic",
        "config_idx": 0,
        "frame_index": 0,
        "source_row_index": 0,
        "row_name": "row",
        "shard": 0,
        "trajectory_campaign": "",
        "n_frames": 1,
        "n_steps": 0,
        "in_db_position": 0,
        "is_fallback": False,
        "is_screened_out": False,
        "source_anomaly_raw": "0",
        "selected_anomaly_primary_code": 0,
        "selected_anomaly_detected_codes": [],
        "audit_membership_codes": [],
        "primary_parity_included": True,
        "surface_reference": "initial_adsorbate_slab",
        "initial_adsorbate_bond_count": 0,
        "broken_adsorbate_bond_count": 0,
        "adsorbate_min_height_from_surface_top_A": 1.0,
        "adsorbate_max_depth_below_surface_bottom_A": -1.0,
        "surface_new_bond_count": 0,
        "surface_lost_bond_count": 0,
        "tag_source": "static_structure",
        "adsorbate_smiles": "[H]",
        "atomic_numbers": [29, 1],
        "atom_indices": [0, 1],
        "tags": [1, 2],
        "initial_positions_A": [0.0, 0.0, 2.0, 0.0, 0.0, 3.0],
        "source_selected_positions_A": [0.0, 0.0, 2.0, 0.0, 0.0, 3.0],
        "comparison_positions_A": [0.0, 0.0, 2.0, 0.0, 0.0, 3.0],
        "source_cell_A": [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 20.0],
        "comparison_cell_A": [4.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 20.0],
        "source_pbc": [True, True, False],
        "comparison_pbc": [True, True, True],
        "source_to_comparison_cell_basis_permutation": [0, 1, 2],
        "trajectory_file_path": "/source/trajectory.parquet",
        "trajectory_file_size": 1,
        "trajectory_file_mtime_ns": 2,
        "trajectory_file_num_rows": 1,
        "trajectory_file_num_row_groups": 1,
        "trajectory_schema_text_sha256": "7" * 64,
        "static_structure_file_path": "/source/static.parquet",
        "static_structure_file_size": 1,
        "static_structure_file_mtime_ns": 2,
        "static_structure_file_num_rows": 1,
        "static_structure_file_num_row_groups": 1,
        "static_structure_schema_text_sha256": "8" * 64,
        "initial_content_sha256": "a" * 64,
        "source_selected_content_sha256": "b" * 64,
        "comparison_content_sha256": "c" * 64,
    }
    sevennet_row = {
        "campaign_id": config.energy_force.campaign_id,
        "frame_id": frame_id,
        "calculation_id": "sevennet-calculation",
        "run_id": "sevennet-run",
        "structure_id": frame_id,
        "task": "single_point_with_forces",
        "purpose": "adsorption",
        "case_id": "energy-force-validation",
        "method_id": "oc20-d3",
        "protocol_id": config.calculation.single_point.with_forces_protocol_id,
        "status": "success",
        "natoms": 2,
        "energy_eV": -9.0,
        "forces_eV_A": [1.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        "mobility_mask": [True, True],
        "profile_id": "test",
        "profile_validation_status": "test",
        "requested_batch_size": 1,
        "actual_batch_size": 1,
        "method_registry_sha256": "d" * 64,
        "batch_profile_sha256": "e" * 64,
        "model_artifact_id": "model",
        "model_artifact_sha256": "f" * 64,
    }
    vasp_row = {
        "campaign_id": config.energy_force.campaign_id,
        "task_id": task_id,
        "run_id": f"{task_id}__r01",
        "frame_id": frame_id,
        "attempt": 1,
        "worker_id": "worker",
        "scheduler_job_id": "pbs",
        "queue_name": "flat",
        "compute_architecture": "knl",
        "node_count": 1,
        "ranks_per_node": 64,
        "threads_per_rank": 1,
        "mpi_ranks": 64,
        "compute_node_names": ["node-1"],
        "status": "success",
        "vasp_e0_eV": -10.0,
        "vasp_free_energy_eV": -10.1,
        "vasp_e0_minus_free_energy_eV": 0.1,
        "forces_poscar_order_eV_A": [0.0, 1.0, 0.0, 0.0, 2.0, 0.0],
        "forces_arcas_order_eV_A": [0.0, 1.0, 0.0, 0.0, 2.0, 0.0],
        "poscar_to_arcas_atom_index": [0, 1],
        "arcas_to_poscar_atom_index": [0, 1],
        "source_to_comparison_cell_basis_permutation": [0, 1, 2],
        "electronic_converged": True,
        "normal_termination": True,
        "electronic_step_count": 1,
        "vasp_version": "vasp.6.4.3",
        "return_code": 0,
        "walltime_s": 1.0,
        "outcar_maximum_memory_kB": 1000.0,
        "vasp_mpi_rank0_memory_kB": 900.0,
        "poscar_sha256": "1" * 64,
        "incar_sha256": "2" * 64,
        "kpoints_sha256": "3" * 64,
        "potcar_sha256": "4" * 64,
        "potcar_component_symbols": ["Cu", "H"],
        "potcar_component_variants": ["Cu", "H"],
        "potcar_component_titles": ["Cu", "H"],
        "potcar_component_sha256": ["5" * 64, "6" * 64],
        "kpoint_grid": [2, 2, 1],
        "kpoint_centering": "Monkhorst-Pack",
        "vasp_binary_variant": "standard",
        "artifact_path": "artifacts/task",
    }
    repository.write_prepared_frames("prepare", [frame_row])
    repository.write_sevennet_results("prepare", [sevennet_row])
    repository.write_tasks("prepare", [task_row])
    repository.write_vasp_result_part("run", vasp_row)
    artifact = campaign / "artifacts/task"
    artifact.mkdir()
    (artifact / "artifact_metadata.yaml").write_text("schema_version: 1\n")
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.hpc.worker["queue_state_shard_count"]),
    )
    reference = TowerVaspTaskReference(
        task_id=task_id,
        frame_id=frame_id,
        vasp_protocol_id=config.vasp_protocol.protocol_id,
        attempt=1,
        input_part_reference=task_row["input_part_reference"],
    )
    queue.register([reference])
    claimed = queue.claim("worker")
    assert claimed == reference
    queue.mark_done(reference, "worker")

    result_bundle = finalize_energy_force_validation(campaign, config)
    assert result_bundle.is_file()
    assert finalize_energy_force_validation(campaign, config) == result_bundle
    pair = repository.read_energy_force_pairs().to_pylist()[0]
    assert pair["sevennet_energy_per_atom_eV"] == -4.5
    assert pair["vasp_e0_per_atom_eV"] == -5.0
    assert pair["energy_per_atom_error_sevennet_minus_vasp_e0_eV"] == 0.5
    metrics = repository.read_energy_force_metrics().to_pylist()
    per_atom_mae = next(
        row
        for row in metrics
        if row["metric_name"] == "energy_per_atom_mae_eV" and row["group_key"] == "all"
    )
    assert per_atom_mae["value"] == 0.5
    assert per_atom_mae["unit"] == "eV/atom"
    force_component_mae = next(
        row
        for row in metrics
        if row["metric_name"] == "force_component_mae_eV_A"
        and row["group_key"] == "all"
    )
    force_vector_mean = next(
        row
        for row in metrics
        if row["metric_name"] == "force_vector_error_norm_mean_eV_A"
        and row["group_key"] == "all"
    )
    force_direction_mean = next(
        row
        for row in metrics
        if row["metric_name"] == "force_direction_cosine_mean"
        and row["group_key"] == "all"
    )
    # component metric은 두 원자의 xyz 6개, vector metric은 원자 2개를 분모로 씁니다.
    assert force_component_mae["n"] == 6
    assert force_vector_mean["n"] == 2
    assert force_direction_mean["n"] == 2
    assert not (campaign / "reports/energy_total_parity.png").exists()
    assert (campaign / "reports/energy_per_atom_parity.png").is_file()
    assert (campaign / "reports/force_component_parity.png").is_file()
    summary = yaml.safe_load((campaign / "reports/summary.yaml").read_text())
    assert summary["successful_task_count"] == 1
    # 중립 컬럼이 흡착 계보에서 무엇을 담는지 summary가 명시하는 계약을 고정한다.
    assert summary["structure_ref_holds"] == "surface_id"
    assert summary["group_label_holds"] == "adsorbate"
