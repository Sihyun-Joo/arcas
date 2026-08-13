from __future__ import annotations

from pathlib import Path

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
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.adsorption_trajectory_repository import (
    ReconstructedAdsorptionFrame,
)
from arcas.structures.base import AtomicStructure
import arcas.workflows.tower_vasp.energy_force_run as energy_force_run
from arcas.workflows.tower_vasp.tower_vasp_bundle import extract_nurion_bundle
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig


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


def test_prepare_writes_common_ttt_input_and_verified_bundle(tmp_path, monkeypatch) -> None:
    """GPU/DB 없이 prepare가 비교 입력·ID·snapshot·tgz를 끝까지 고정한다."""

    config = TowerVaspConfig.from_yaml_paths()
    frame = _selected_frame()

    class FakeSourceRepository:
        def __init__(self, *args, **kwargs) -> None:
            pass

    class FakeExecutor:
        def __init__(self, method_id, **kwargs) -> None:
            self.method_id = method_id

        def single_point_with_forces(
            self, structures, *, purpose, mobility, case_ids, run_numbers
        ):
            assert purpose == "adsorption"
            assert mobility == "all"
            assert all(tuple(structure.to_atoms(copy=False).pbc) == (True, True, True) for structure in structures)
            rows = []
            for structure in structures:
                calculation_id = make_calculation_id(
                    structure.structure_id,
                    CalculationTask.SINGLE_POINT_WITH_FORCES,
                    case_ids,
                    self.method_id,
                    config.calculation.single_point.with_forces_protocol_id,
                )
                rows.append(
                    SinglePointResult(
                        calculation_id=calculation_id,
                        run_id=make_run_id(calculation_id, run_numbers),
                        structure_id=structure.structure_id,
                        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
                        purpose=CalculationPurpose.ADSORPTION,
                        case_id=case_ids,
                        method_id=self.method_id,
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
                )
            return rows

        def close(self) -> None:
            pass

    def fake_sampling(*args, **kwargs):
        return (frame,), {
            "rng_bit_generator": "PCG64",
            "selected_unique_frame_count": 1,
            "selected_data_points": 1,
            "unique_scf_task_count": 1,
        }

    def fake_wheel(directory: Path) -> Path:
        wheel = directory / "arcas-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"exact-test-wheel")
        return wheel

    monkeypatch.setattr(
        energy_force_run,
        "AdsorptionTrajectoryRepository",
        FakeSourceRepository,
    )
    monkeypatch.setattr(energy_force_run, "CalculationExecutor", FakeExecutor)
    monkeypatch.setattr(energy_force_run, "select_energy_force_frames", fake_sampling)
    monkeypatch.setattr(energy_force_run, "_build_exact_wheel", fake_wheel)

    campaign = tmp_path / "campaign"
    bundle = energy_force_run.prepare_energy_force_validation(
        campaign,
        tower_config=config,
    )

    assert bundle == tmp_path / "campaign.tgz"
    manifest = yaml.safe_load((campaign / "manifest.yaml").read_text())
    assert manifest["counts"] == {
        "prepared_frames": 1,
        "sevennet_results": 1,
        "vasp_tasks": 1,
    }
    prepared = energy_force_run.VaspValidationRepository.open_existing(
        campaign
    ).read_prepared_frames().to_pylist()[0]
    assert prepared["source_pbc"] == [True, True, False]
    assert prepared["comparison_pbc"] == [True, True, True]
    assert prepared["source_to_comparison_cell_basis_permutation"] == [1, 0, 2]
    assert prepared["source_selected_positions_A"] == prepared["comparison_positions_A"]

    extracted_parent = tmp_path / "extracted"
    extracted_parent.mkdir()
    extracted = extract_nurion_bundle(bundle, extracted_parent)
    assert (extracted / "checksums.sha256").is_file()
