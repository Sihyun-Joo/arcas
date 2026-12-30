from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from arcas.calculations import (
    CalculationConfig,
    CalculationExecutor,
    CalculationMethodRegistry,
    RunStatus,
    make_calculation_id,
    make_run_id,
    resolve_mobility_mask,
)
from arcas.structures.base import AtomicStructure


class HarmonicCalculator(Calculator):
    """A small CPU test potential that minimizes at the origin."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = np.asarray(atoms.positions, dtype=float)
        self.results = {
            "energy": 0.5 * float(np.sum(positions**2)),
            "forces": -positions.copy(),
        }


class FakeBackend:
    """A backend for verifying executor grouping and result contracts without GPU dependency."""

    model_artifact_id = "sevennet_omni"
    model_artifact_sha256 = "a" * 64

    def __init__(self, *, oom_once: bool = False) -> None:
        self.oom_once = oom_once
        self.calls: list[tuple[str, int, int]] = []
        self.closed = False

    def energies(self, atoms_list, *, batch_size: int):
        self.calls.append(("energy", batch_size, len(atoms_list)))
        if self.oom_once:
            self.oom_once = False
            raise RuntimeError("CUDA out of memory")
        return [float(np.sum(atoms.numbers)) for atoms in atoms_list]

    def energies_and_forces(self, atoms_list, *, batch_size: int):
        self.calls.append(("force", batch_size, len(atoms_list)))
        return [
            (
                float(np.sum(atoms.numbers)),
                np.arange(len(atoms) * 3, dtype=float).reshape(len(atoms), 3),
            )
            for atoms in atoms_list
        ]

    def ase_calculator(self):
        return HarmonicCalculator()

    def recover_after_oom(self) -> None:
        self.calls.append(("recover", 0, 0))

    def close(self) -> None:
        self.closed = True


def _cpu_config(
    *,
    batch_size: int = 1,
    max_steps: int = 100,
    fmax: float = 0.03,
    trajectory_interval: int = 1,
) -> CalculationConfig:
    """Replace only the fields required for CPU test from the basic YAML with immutable values."""

    config = CalculationConfig.from_yaml()
    return replace(
        config,
        execution=replace(
            config.execution,
            device="cpu",
            flash_tp_enabled=False,
            cpu_batch_size=batch_size,
        ),
        relaxation=replace(
            config.relaxation,
            max_steps=max_steps,
            fmax_eV_A=fmax,
            trajectory_interval=trajectory_interval,
        ),
    )


def _structure(structure_id: str, *, n: int = 2) -> AtomicStructure:
    atoms = Atoms(
        "H" * n,
        positions=np.arange(n * 3, dtype=float).reshape(n, 3) * 0.1,
        cell=np.eye(3) * 20.0,
        pbc=True,
        tags=np.zeros(n, dtype=int),
    )
    return AtomicStructure(atoms, structure_id=structure_id)


def _executor(backend: FakeBackend, config: CalculationConfig) -> CalculationExecutor:
    return CalculationExecutor(
        "oc20",
        config=config,
        method_registry=CalculationMethodRegistry.from_yaml(),
        backend=backend,
    )


def test_energy_only_preserves_input_order_and_full_task_id() -> None:
    backend = FakeBackend()
    executor = _executor(backend, _cpu_config(batch_size=4))
    inputs = [_structure("s2", n=2), _structure("s1", n=1)]

    results = executor.single_point_without_forces(
        inputs,
        purpose=["gamma", "bulk_reference"],
        case_ids=["clean", "bulk"],
        run_numbers=[2, 1],
    )

    assert [result.structure_id for result in results] == ["s2", "s1"]
    assert [result.energy_eV for result in results] == [2.0, 1.0]
    assert [result.purpose.value for result in results] == ["gamma", "bulk_reference"]
    assert results[0].task.value == "single_point_without_forces"
    assert "single_point_without_forces" in results[0].calculation_id
    assert results[0].run_id.endswith("__r02")
    assert results[0].forces_eV_A is None
    assert backend.calls == [("energy", 4, 2)]


def test_oom_retry_halves_batch_and_records_actual_value() -> None:
    backend = FakeBackend(oom_once=True)
    executor = _executor(backend, _cpu_config(batch_size=8))

    result = executor.single_point_without_forces([_structure("s1")], purpose="gamma")[
        0
    ]

    assert result.requested_batch_size == 8
    assert result.actual_batch_size == 4
    assert backend.calls == [
        ("energy", 8, 1),
        ("recover", 0, 0),
        ("energy", 4, 1),
    ]


def test_executor_rejects_runtime_gpu_name_that_does_not_match_profile() -> None:
    """Verify the actual GPU reported by the backend in addition to the gpu_profile_id in config."""

    backend = FakeBackend()
    backend.gpu_name = "Some Other GPU"
    executor = _executor(backend, CalculationConfig.from_yaml())

    with pytest.raises(RuntimeError, match="runtime GPU does not match"):
        executor.single_point_without_forces([_structure("s1")], purpose="gamma")


def test_with_forces_keeps_raw_forces_and_separate_mobility_mask() -> None:
    backend = FakeBackend()
    executor = _executor(backend, _cpu_config(batch_size=3))
    atoms = Atoms(
        "CuOH",
        positions=[[0, 0, 0], [0, 0, 1], [0, 0, 2]],
        cell=np.eye(3) * 20.0,
        pbc=True,
        tags=[0, 1, 2],
    )
    structure = AtomicStructure(atoms, structure_id="ads-1")

    result = executor.single_point_with_forces(
        [structure],
        purpose="adsorption",
        mobility="surface_and_adsorbate",
    )[0]

    assert np.array_equal(result.mobility_mask, [False, True, True])
    assert np.array_equal(
        result.forces_eV_A,
        np.arange(9, dtype=float).reshape(3, 3),
    )
    assert result.forces_eV_A.flags.writeable is False
    assert result.mobility_mask.flags.writeable is False


def test_mobility_policies_use_tags_without_changing_them() -> None:
    atoms = Atoms(
        "H3",
        positions=np.zeros((3, 3)),
        cell=np.eye(3) * 10.0,
        pbc=True,
        tags=[0, 1, 2],
    )
    structure = AtomicStructure(atoms)

    assert np.array_equal(resolve_mobility_mask(structure, "all"), [1, 1, 1])
    assert np.array_equal(resolve_mobility_mask(structure, "surface_only"), [0, 1, 0])
    assert np.array_equal(resolve_mobility_mask(structure, "adsorbate_only"), [0, 0, 1])
    assert np.array_equal(structure.to_atoms().get_tags(), [0, 1, 2])


def test_relaxation_moves_only_mobile_atoms_and_records_every_step_raw_force() -> None:
    backend = FakeBackend()
    executor = _executor(backend, _cpu_config())
    atoms = Atoms(
        "H2",
        positions=[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cell=np.eye(3) * 20.0,
        pbc=True,
        tags=[0, 2],
    )
    structure = AtomicStructure(atoms, structure_id="ads-h")

    result = executor.relaxation(
        structure,
        purpose="adsorption",
        mobility="adsorbate_only",
        case_id="H-s01",
        run_number=1,
    )

    assert result.status is RunStatus.SUCCESS
    assert result.converged is True
    assert np.array_equal(result.mobility_mask, [False, True])
    assert result.final_atoms.positions[0, 0] == 1.0
    assert abs(result.final_atoms.positions[1, 0]) <= 0.03
    assert np.array_equal(result.final_atoms.cell.array, atoms.cell.array)
    assert result.trajectory[0].step == 0
    assert result.trajectory[-1].step == result.n_steps
    assert len(result.trajectory) == result.n_steps + 1
    # The force of the first fixed atom stores the raw value -1 instead of being overwritten
    # with 0.
    assert result.trajectory[-1].forces_eV_A[0, 0] == pytest.approx(-1.0)
    assert result.run_id.endswith("__r01")


def test_relaxation_max_steps_is_unconverged_not_failed() -> None:
    backend = FakeBackend()
    executor = _executor(
        backend,
        _cpu_config(max_steps=1, fmax=1.0e-8),
    )
    atoms = Atoms(
        "H",
        positions=[[10.0, 0.0, 0.0]],
        cell=np.eye(3) * 30.0,
        pbc=True,
        tags=[0],
    )

    result = executor.relaxation(
        AtomicStructure(atoms), purpose="bulk_reference", mobility="all"
    )

    assert result.status is RunStatus.UNCONVERGED
    assert result.converged is False
    assert result.n_steps == 1


def test_identifier_helpers_use_full_task_name_and_external_run_number() -> None:
    calculation_id = make_calculation_id(
        "surface-1",
        "single_point_with_forces",
        "clean",
        "oc20",
        "single-point-with-forces-v1",
    )

    assert calculation_id == (
        "surface-1__single_point_with_forces__clean__oc20__single-point-with-forces-v1"
    )
    assert make_run_id(calculation_id, 3).endswith("__r03")
