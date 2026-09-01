from __future__ import annotations

import os

import numpy as np
import pytest
from ase import Atoms

from arcas.calculations.vasp.vasp_inputs import build_potcar_snapshot
from arcas.calculations.vasp.vasp_results import VaspInputRecord, VaspProcessResult
from arcas.storage import atoms_fingerprint, write_atomic_yaml
from arcas.storage.adsorption_traj_repository import (
    ReconstructedAdsorptionFrame,
)
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.energy_force.preparation import (
    build_energy_force_comparison_structures,
    build_vasp_task_rows,
)
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.for_nurion.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)
import arcas.workflows.tower_vasp.for_nurion.worker as tower_vasp_worker


def _frame() -> ReconstructedAdsorptionFrame:
    atoms = Atoms(
        ["O", "Cu", "H"],
        positions=[[0.2, 0.3, 2.0], [1.2, 1.3, 2.0], [0.8, 0.9, 3.4]],
        cell=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=[True, True, False],
        tags=[1, 1, 2],
    )
    atoms.new_array("atom_index", np.arange(3, dtype=np.int64))
    frame_id = "surface1__ads-H__src-random__cfg-001__frame-0002"
    initial = AtomicStructure(atoms)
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
        source="random",
        config_idx=1,
        frame_index=2,
        source_row_index=2,
        row_name="row",
        shard=0,
        trajectory_campaign="",
        n_frames=3,
        n_steps=2,
        in_db_position=0,
        is_fallback=False,
        is_screened_out=False,
        source_anomaly_raw="0",
        adsorbate_smiles="[H]",
        source_pbc=(True, True, False),
        tag_source="static_structure",
        trajectory_file_path="/source/traj.parquet",
        trajectory_file_size=1,
        trajectory_file_mtime_ns=2,
        trajectory_file_num_rows=3,
        trajectory_file_num_row_groups=1,
        trajectory_schema_text_sha256="1" * 64,
        static_structure_file_path="/source/static.parquet",
        static_structure_file_size=2,
        static_structure_file_mtime_ns=3,
        static_structure_file_num_rows=1,
        static_structure_file_num_row_groups=1,
        static_structure_schema_text_sha256="2" * 64,
        initial_content_sha256=fingerprint,
        selected_content_sha256=fingerprint,
    )


def _fake_potcar(root, variant: str) -> None:
    directory = root / variant
    directory.mkdir(parents=True)
    (directory / "POTCAR").write_text(
        f"TITEL = PAW_PBE {variant} test\ncomponent-{variant}\n"
    )


def test_effective_timeout_distinguishes_task_limit_from_worker_deadline() -> None:
    """PBS 잔여시간 제한만 infrastructure timeout으로 표시한다."""

    assert tower_vasp_worker._effective_vasp_timeout_s(
        21600,
        900,
        None,
        now_epoch_s=1000,
    ) == (21600, False)
    assert tower_vasp_worker._effective_vasp_timeout_s(
        21600,
        900,
        8000,
        now_epoch_s=1000,
    ) == (6100, True)


def test_worker_restores_force_order_and_commits_terminal_result(
    tmp_path, monkeypatch
) -> None:
    """fake VASP 한 건으로 input sort→force inverse→artifact→queue done을 검증한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = tmp_path / "campaign"
    repository = VaspValidationRepository.create_new(
        campaign, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        campaign / "manifest.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    structures, frame_rows = build_energy_force_comparison_structures(
        (_frame(),),
        config,
    )
    task_rows = build_vasp_task_rows(structures, config)
    repository.write_prepared_frames("prepare", frame_rows)
    repository.write_tasks("prepare", task_rows)
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.nurion.worker["queue_state_shard_count"]),
    )
    task = task_rows[0]
    queue.register(
        [
            TowerVaspTaskReference(
                task_id=task["task_id"],
                frame_id=task["frame_id"],
                vasp_protocol_id=task["vasp_protocol_id"],
                attempt=task["attempt"],
                input_part_reference=task["input_part_reference"],
            )
        ]
    )

    potcar_root = tmp_path / "potcars"
    for variant in ("Cu", "H", "O"):
        _fake_potcar(potcar_root, variant)
    snapshot = build_potcar_snapshot(
        ["O", "Cu", "H"],
        config.vasp_protocol,
        potcar_root=potcar_root,
    )
    write_atomic_yaml(
        campaign / "provenance/potcar_snapshot.yaml",
        snapshot,
        replace_existing=False,
    )
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {
            "schema_version": 2,
            "mpi_launcher": "/usr/bin/true",
            "vasp_binaries": {
                "standard": {"path": "/usr/bin/true", "sha256": "0" * 64},
                "gamma": {"path": "/usr/bin/false", "sha256": "1" * 64},
            },
            "potcar_root": str(potcar_root),
            "arcas_source_directory": str(tmp_path / "source"),
            "mpi_arguments": ["-np", "{mpi_ranks}", "{vasp_binary}"],
        },
        replace_existing=False,
    )

    observed: dict[str, tuple[str, ...]] = {}

    def fake_runner(command, directory, **kwargs):
        observed["command"] = tuple(command)
        # POSCAR 순서는 Cu, H, O이며 각 행 force 첫 성분을 10, 20, 30으로 둡니다.
        (directory / "OSZICAR").write_text("1 F= -2.1 E0= -2.0\n")
        (directory / "OUTCAR").write_text(
            "vasp.6.4.3\n"
            "aborting loop because EDIFF is reached\n"
            " TOTAL-FORCE (eV/Angst)\n"
            " --------------------------------\n"
            " 0 0 0 10 1 1\n"
            " 0 0 0 20 2 2\n"
            " 0 0 0 30 3 3\n"
            " General timing and accounting informations for this job:\n"
        )
        (directory / "vasp.stdout").write_text("ok\n")
        (directory / "vasp.stderr").write_text("")
        return VaspProcessResult(
            return_code=0,
            started_at_utc="2026-01-01T00:00:00+00:00",
            finished_at_utc="2026-01-01T00:00:01+00:00",
            walltime_s=1.0,
            stdout_path=str(directory / "vasp.stdout"),
            stderr_path=str(directory / "vasp.stderr"),
        )

    monkeypatch.setattr(tower_vasp_worker, "run_vasp_single_point", fake_runner)
    monkeypatch.setattr(
        tower_vasp_worker,
        "verify_arcas_source_snapshot",
        lambda _path: {},
    )
    monkeypatch.setenv("ARCAS_TOWER_VASP_MPI_RANKS", "4")
    monkeypatch.delenv("ARCAS_TOWER_VASP_DEADLINE_EPOCH_S", raising=False)
    tower_vasp_worker.run_tower_vasp_worker(campaign, "worker-1", config)

    result = repository.read_vasp_results().to_pylist()[0]
    np.testing.assert_allclose(
        np.asarray(result["forces_poscar_order_eV_A"]).reshape(-1, 3)[:, 0],
        [10.0, 20.0, 30.0],
    )
    # 원래 ARCAS 순서 O, Cu, H로 정확히 되돌아옵니다.
    np.testing.assert_allclose(
        np.asarray(result["forces_arcas_order_eV_A"]).reshape(-1, 3)[:, 0],
        [30.0, 10.0, 20.0],
    )
    assert queue.counts()["done"] == 1
    # 표면 frame은 (k,k,1) grid라 Γ-only가 아니므로 standard 실행파일로 간다.
    assert observed["command"][-1] == "/usr/bin/true"
    assert result["vasp_binary_variant"] == "standard"
    assert result["kpoint_grid"] == [10, 10, 1]
    assert result["kpoint_centering"] == "Monkhorst-Pack"
    artifact = campaign / result["artifact_path"]
    assert (artifact / "OUTCAR.gz").is_file()
    assert not (artifact / "POTCAR").exists()


def _input_record(is_gamma_only: bool) -> VaspInputRecord:
    """binary 선택에 필요한 필드만 의미 있는 최소 VaspInputRecord를 만든다."""

    return VaspInputRecord(
        protocol_id="p",
        poscar_to_arcas_atom_index=(0,),
        arcas_to_poscar_atom_index=(0,),
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
        atomic_numbers_vasp=(1,),
        chemical_symbols_vasp=("H",),
        potcar_component_symbols=("H",),
        potcar_component_variants=("",),
        potcar_component_titles=("PAW_PBE H",),
        potcar_component_sha256=("0" * 64,),
        kpoint_grid=(1, 1, 1) if is_gamma_only else (3, 3, 3),
        kpoint_centering="Gamma",
        is_gamma_only=is_gamma_only,
        poscar_sha256="a",
        incar_sha256="b",
        kpoints_sha256="c",
        potcar_sha256="d",
    )


def test_worker_routes_gamma_only_inputs_to_the_gamma_binary() -> None:
    """Γ-only 입력만 gamma 실행파일로 가고, 그 외(3×3×3 Gamma-centered 포함)는 standard다."""

    snapshot = {
        "mpi_launcher": "/usr/bin/env",
        "mpi_arguments": ["-np", "{mpi_ranks}", "{vasp_binary}"],
        "vasp_binaries": {
            "standard": {"path": "/opt/vasp/vasp_std", "sha256": "0" * 64},
            "gamma": {"path": "/opt/vasp/vasp_gam", "sha256": "1" * 64},
        },
    }
    gamma = tower_vasp_worker._vasp_binary_variant(_input_record(True))
    standard = tower_vasp_worker._vasp_binary_variant(_input_record(False))
    assert (gamma, standard) == ("gamma", "standard")
    assert tower_vasp_worker._vasp_command(snapshot, 4, gamma) == (
        "/usr/bin/env", "-np", "4", "/opt/vasp/vasp_gam"
    )
    assert tower_vasp_worker._vasp_command(snapshot, 4, standard)[-1] == "/opt/vasp/vasp_std"
    with pytest.raises(ValueError, match="variant 'ncl'"):
        tower_vasp_worker._vasp_command(snapshot, 4, "ncl")
