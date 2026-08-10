"""계산 실행 결과와 relaxation frame의 명시적 자료구조."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from ase import Atoms

from arcas.calculations.calculation_identifiers import (
    CalculationPurpose,
    CalculationTask,
)


class RunStatus(str, Enum):
    """정상 완료와 max_steps 미수렴을 구분하는 run 상태."""

    SUCCESS = "success"
    UNCONVERGED = "unconverged"


def _readonly_array(values, *, dtype=None) -> np.ndarray:
    """결과 내부 배열이 호출자에 의해 바뀌지 않도록 읽기 전용 복사한다."""

    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class SinglePointResult:
    """구조 하나의 energy와 선택적인 전체 원자 raw force."""

    calculation_id: str | None
    run_id: str | None
    structure_id: str | None
    task: CalculationTask
    purpose: CalculationPurpose
    case_id: str
    method_id: str
    protocol_id: str
    status: RunStatus
    natoms: int
    energy_eV: float
    forces_eV_A: np.ndarray | None
    mobility_mask: np.ndarray | None
    profile_id: str | None
    profile_validation_status: str | None
    requested_batch_size: int
    actual_batch_size: int
    method_registry_sha256: str
    batch_profile_sha256: str | None
    model_artifact_id: str
    model_artifact_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.task, CalculationTask):
            raise TypeError("single-point task must be CalculationTask")
        if not isinstance(self.purpose, CalculationPurpose):
            raise TypeError("single-point purpose must be CalculationPurpose")
        if self.natoms < 1:
            raise ValueError("single-point natoms must be positive")
        if not np.isfinite(self.energy_eV):
            raise ValueError("single-point energy must be finite")
        if self.requested_batch_size < 1 or self.actual_batch_size < 1:
            raise ValueError("single-point batch sizes must be positive")
        if self.forces_eV_A is None:
            if self.task is not CalculationTask.SINGLE_POINT_WITHOUT_FORCES:
                raise ValueError("with-forces result requires forces_eV_A")
            if self.mobility_mask is not None:
                raise ValueError("without-forces result cannot contain mobility_mask")
        else:
            forces = _readonly_array(self.forces_eV_A, dtype=float)
            if forces.ndim != 2 or forces.shape[1] != 3 or not np.isfinite(forces).all():
                raise ValueError("forces_eV_A must have finite shape (natoms, 3)")
            mask = _readonly_array(self.mobility_mask, dtype=bool)
            if mask.shape != (forces.shape[0],):
                raise ValueError("mobility_mask length must equal force atom count")
            if forces.shape[0] != self.natoms:
                raise ValueError("force atom count must equal natoms")
            object.__setattr__(self, "forces_eV_A", forces)
            object.__setattr__(self, "mobility_mask", mask)


@dataclass(frozen=True, slots=True)
class TrajectoryFrame:
    """relaxation 한 step의 좌표, cell, energy와 전체 원자 raw force."""

    step: int
    energy_eV: float
    positions_A: np.ndarray
    cell_A: np.ndarray
    forces_eV_A: np.ndarray

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("trajectory step cannot be negative")
        if not np.isfinite(self.energy_eV):
            raise ValueError("trajectory energy must be finite")
        positions = _readonly_array(self.positions_A, dtype=float)
        cell = _readonly_array(self.cell_A, dtype=float)
        forces = _readonly_array(self.forces_eV_A, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("trajectory positions must have shape (natoms, 3)")
        if forces.shape != positions.shape:
            raise ValueError("trajectory forces must match positions shape")
        if cell.shape != (3, 3):
            raise ValueError("trajectory cell must have shape (3, 3)")
        if not (
            np.isfinite(positions).all()
            and np.isfinite(cell).all()
            and np.isfinite(forces).all()
        ):
            raise ValueError("trajectory arrays must be finite")
        object.__setattr__(self, "positions_A", positions)
        object.__setattr__(self, "cell_A", cell)
        object.__setattr__(self, "forces_eV_A", forces)


@dataclass(frozen=True, slots=True)
class RelaxationResult:
    """고정 cell relaxation의 최종 구조와 재현 가능한 step 기록."""

    calculation_id: str | None
    run_id: str | None
    structure_id: str | None
    purpose: CalculationPurpose
    case_id: str
    method_id: str
    protocol_id: str
    status: RunStatus
    converged: bool
    n_steps: int
    final_energy_eV: float
    final_fmax_eV_A: float
    final_atoms: Atoms
    final_forces_eV_A: np.ndarray
    mobility_mask: np.ndarray
    trajectory: tuple[TrajectoryFrame, ...]
    method_registry_sha256: str
    model_artifact_id: str
    model_artifact_sha256: str

    task: CalculationTask = CalculationTask.RELAXATION

    def __post_init__(self) -> None:
        if not isinstance(self.purpose, CalculationPurpose):
            raise TypeError("relaxation purpose must be CalculationPurpose")
        if self.converged is not (self.status is RunStatus.SUCCESS):
            raise ValueError("relaxation converged flag and status disagree")
        if self.n_steps < 0:
            raise ValueError("relaxation n_steps cannot be negative")
        if not np.isfinite(self.final_energy_eV):
            raise ValueError("final energy must be finite")
        if not np.isfinite(self.final_fmax_eV_A):
            raise ValueError("final fmax must be finite")
        atoms = self.final_atoms.copy()
        forces = _readonly_array(self.final_forces_eV_A, dtype=float)
        mask = _readonly_array(self.mobility_mask, dtype=bool)
        if forces.shape != (len(atoms), 3):
            raise ValueError("final force shape must be (natoms, 3)")
        if mask.shape != (len(atoms),):
            raise ValueError("mobility mask length must equal final atom count")
        if not self.trajectory:
            raise ValueError("relaxation result requires at least the initial frame")
        if self.trajectory[0].step != 0:
            raise ValueError("relaxation trajectory must start at step 0")
        if self.trajectory[-1].step != self.n_steps:
            raise ValueError("relaxation trajectory must include the final step")
        object.__setattr__(self, "final_atoms", atoms)
        object.__setattr__(self, "final_forces_eV_A", forces)
        object.__setattr__(self, "mobility_mask", mask)

    def metadata_dict(self) -> dict[str, Any]:
        """Parquet calculation/run row로 옮길 수 있는 scalar metadata를 반환한다."""

        return {
            "calculation_id": self.calculation_id,
            "run_id": self.run_id,
            "structure_id": self.structure_id,
            "task": self.task.value,
            "purpose": self.purpose.value,
            "case_id": self.case_id,
            "method_id": self.method_id,
            "protocol_id": self.protocol_id,
            "status": self.status.value,
            "converged": self.converged,
            "n_steps": self.n_steps,
            "final_energy_eV": self.final_energy_eV,
            "final_fmax_eV_A": self.final_fmax_eV_A,
            "model_artifact_id": self.model_artifact_id,
            "model_artifact_sha256": self.model_artifact_sha256,
        }
