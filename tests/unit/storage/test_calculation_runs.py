from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from arcas.calculations import CalculationMethodRegistry
from arcas.calculations import (
    CalculationPurpose,
    CalculationTask,
    RelaxationResult,
    RunStatus,
    CalculationConfig,
    SinglePointResult,
    TrajectoryFrame,
    make_calculation_id,
    make_run_id,
)
from arcas.storage import CalculationRunRepository
from arcas.structures.base import AtomicStructure


def _config() -> CalculationConfig:
    config = CalculationConfig.from_yaml()
    return replace(
        config,
        execution=replace(
            config.execution,
            device="cpu",
            flash_tp_enabled=False,
        ),
    )


def _single_point(*, persistent: bool = True) -> SinglePointResult:
    calculation_id = make_calculation_id(
        "surface-1",
        CalculationTask.SINGLE_POINT_WITH_FORCES,
        "clean",
        "rpbe",
        "single-point-with-forces-v1",
    )
    return SinglePointResult(
        calculation_id=calculation_id if persistent else None,
        run_id=make_run_id(calculation_id, 1) if persistent else None,
        structure_id="surface-1" if persistent else None,
        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
        purpose=CalculationPurpose.ADSORPTION,
        case_id="clean",
        method_id="rpbe",
        protocol_id="single-point-with-forces-v1",
        status=RunStatus.SUCCESS,
        natoms=2,
        energy_eV=-2.5,
        forces_eV_A=np.arange(6, dtype=float).reshape(2, 3),
        mobility_mask=np.array([False, True]),
        profile_id="test-profile",
        profile_validation_status="initial_unvalidated",
        requested_batch_size=4,
        actual_batch_size=2,
        method_registry_sha256="b" * 64,
        batch_profile_sha256="c" * 64,
        model_artifact_id="sevennet_omni",
        model_artifact_sha256="d" * 64,
    )


def _relaxation() -> tuple[RelaxationResult, AtomicStructure]:
    initial_atoms = Atoms(
        "H2",
        positions=[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cell=np.eye(3) * 10.0,
        pbc=True,
        tags=[0, 2],
    )
    initial = AtomicStructure(initial_atoms, structure_id="ads-h")
    final_atoms = initial_atoms.copy()
    final_atoms.positions[1, 0] = 0.0
    calculation_id = make_calculation_id(
        "ads-h",
        CalculationTask.RELAXATION,
        "H-s01",
        "rpbe",
        "fixed-cell-bfgs-v1",
    )
    frames = (
        TrajectoryFrame(
            step=0,
            energy_eV=2.5,
            positions_A=initial_atoms.positions,
            cell_A=initial_atoms.cell.array,
            forces_eV_A=-initial_atoms.positions,
        ),
        TrajectoryFrame(
            step=1,
            energy_eV=0.5,
            positions_A=final_atoms.positions,
            cell_A=final_atoms.cell.array,
            forces_eV_A=-final_atoms.positions,
        ),
    )
    result = RelaxationResult(
        calculation_id=calculation_id,
        run_id=make_run_id(calculation_id, 1),
        structure_id="ads-h",
        purpose=CalculationPurpose.ADSORPTION,
        case_id="H-s01",
        method_id="rpbe",
        protocol_id="fixed-cell-bfgs-v1",
        status=RunStatus.SUCCESS,
        converged=True,
        n_steps=1,
        final_energy_eV=0.5,
        final_fmax_eV_A=0.0,
        final_atoms=final_atoms,
        final_forces_eV_A=-final_atoms.positions,
        mobility_mask=np.array([False, True]),
        trajectory=frames,
        method_registry_sha256="b" * 64,
        model_artifact_id="sevennet_omni",
        model_artifact_sha256="d" * 64,
    )
    return result, initial


def test_repository_round_trips_raw_forces_mask_and_trajectory(tmp_path) -> None:
    repository = CalculationRunRepository(tmp_path / "runs", create=True)
    method = CalculationMethodRegistry.from_yaml().get("rpbe")
    relaxation, initial = _relaxation()
    single = _single_point()

    calculation_path, trajectory_path = repository.write_batch(
        "batch001",
        [single, relaxation],
        method=method,
        config=_config(),
    )

    assert calculation_path.is_file()
    assert trajectory_path is not None and trajectory_path.is_file()

    stored_single = repository.get(single.run_id)
    assert np.array_equal(stored_single.raw_forces_eV_A, single.forces_eV_A)
    assert np.array_equal(stored_single.mobility_mask, [False, True])
    assert stored_single.trajectory == ()

    stored_relaxation = repository.get(relaxation.run_id)
    assert len(stored_relaxation.trajectory) == 2
    assert stored_relaxation.trajectory[-1].step == 1
    assert np.array_equal(
        stored_relaxation.trajectory[-1].forces_eV_A,
        relaxation.final_forces_eV_A,
    )
    restored = stored_relaxation.restore_final_atoms(initial)
    assert np.array_equal(restored.positions, relaxation.final_atoms.positions)
    assert np.array_equal(restored.get_tags(), initial.to_atoms().get_tags())


def test_repository_requires_centrally_assigned_run_id(tmp_path) -> None:
    repository = CalculationRunRepository(tmp_path / "runs", create=True)
    method = CalculationMethodRegistry.from_yaml().get("rpbe")

    with pytest.raises(ValueError, match="externally assigned run_number"):
        repository.write_batch(
            "memory-result",
            [_single_point(persistent=False)],
            method=method,
            config=_config(),
        )


def test_repository_does_not_overwrite_part_or_run_id(tmp_path) -> None:
    repository = CalculationRunRepository(tmp_path / "runs", create=True)
    method = CalculationMethodRegistry.from_yaml().get("rpbe")
    result = _single_point()
    repository.write_batch("batch001", [result], method=method, config=_config())

    with pytest.raises(FileExistsError):
        repository.write_batch("batch001", [result], method=method, config=_config())
    with pytest.raises(ValueError, match="already exist"):
        repository.write_batch("batch002", [result], method=method, config=_config())
