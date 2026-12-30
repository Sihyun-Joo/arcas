"""Explicitly represents optimizer checkpoint of a generation identical to NEB results."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from ase import Atoms


def _readonly(values, dtype=None):
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True)
class NEBCheckpoint:
    """A class that stores complete evaluation coordinates and MDMin states to prevent step mixing."""

    band_positions_A: np.ndarray
    cell_A: np.ndarray
    pbc: np.ndarray
    numbers: np.ndarray
    mobility_mask: np.ndarray
    stage_index: int
    stage_id: str
    stage_step: int
    global_step: int
    velocity: np.ndarray | None
    dt: float
    physics_signature: str
    ase_version: str
    stage_complete: bool = False
    energies_eV: np.ndarray | None = None
    raw_forces_eV_A: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "band_positions_A",
            "cell_A",
            "velocity",
            "energies_eV",
            "raw_forces_eV_A",
        ):
            val = getattr(self, name)
            if val is not None:
                val = _readonly(val, float)
                if not np.isfinite(val).all():
                    raise ValueError(f"checkpoint {name} must be finite")
                object.__setattr__(self, name, val)
        for name, typ in (("numbers", int), ("pbc", bool), ("mobility_mask", bool)):
            object.__setattr__(self, name, _readonly(getattr(self, name), typ))
        pos = self.band_positions_A
        if pos.ndim != 3 or pos.shape[2] != 3 or pos.shape[0] < 3:
            raise ValueError("checkpoint band shape must be (images, atoms, 3)")
        if (self.energies_eV is None) != (self.raw_forces_eV_A is None):
            raise ValueError(
                "checkpoint physical energies and raw forces must be supplied together"
            )
        if self.energies_eV is not None and self.energies_eV.shape != (pos.shape[0],):
            raise ValueError("checkpoint physical energy shape mismatch")
        if self.raw_forces_eV_A is not None and self.raw_forces_eV_A.shape != pos.shape:
            raise ValueError("checkpoint raw force shape mismatch")
        if (
            self.numbers.shape != (pos.shape[1],)
            or self.mobility_mask.shape != self.numbers.shape
        ):
            raise ValueError("checkpoint atom metadata shape mismatch")
        if self.cell_A.shape != (3, 3) or self.pbc.shape != (3,):
            raise ValueError("checkpoint cell/PBC shape mismatch")
        if self.velocity is not None and self.velocity.shape != (
            (pos.shape[0] - 2) * pos.shape[1] * 3,
        ):
            raise ValueError(
                "checkpoint velocity does not match MDMin degrees of freedom"
            )
        if any(
            type(value) is not int
            for value in (self.stage_index, self.stage_step, self.global_step)
        ):
            raise ValueError("checkpoint counters must be integers")
        if type(self.stage_complete) is not bool:
            raise ValueError("checkpoint stage_complete must be boolean")
        if self.stage_step > 0 and self.velocity is None:
            raise ValueError("a completed MDMin step requires velocity state")
        if min(self.stage_index, self.stage_step, self.global_step) < 0:
            raise ValueError("checkpoint counters cannot be negative")
        if not np.isfinite(self.dt) or self.dt <= 0 or not self.physics_signature:
            raise ValueError("checkpoint needs positive dt and physics signature")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Convert to a pickled-free numeric array or list."""
        return {
            f.name: (
                getattr(self, f.name).tolist()
                if isinstance(getattr(self, f.name), np.ndarray)
                else getattr(self, f.name)
            )
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "NEBCheckpoint":
        return cls(**values)


@dataclass(frozen=True, slots=True)
class NEBSnapshot:
    """Evaluation of the same generation across the entire image. IDPP and physical quantities are
    separate fields.

    NaN in the endpoint of NEB projected forces indicates absence, not a missing physical force.
    """

    stage_id: str
    stage_type: str
    stage_step: int
    global_step: int
    positions_A: np.ndarray
    cell_A: np.ndarray
    pbc: np.ndarray
    numbers: np.ndarray
    mobility_mask: np.ndarray
    energies_eV: np.ndarray | None = None
    raw_forces_eV_A: np.ndarray | None = None
    neb_forces_eV_A: np.ndarray | None = None
    residual_eV_A: float | None = None
    idpp_objectives: np.ndarray | None = None
    idpp_gradients: np.ndarray | None = None
    climbing_image_index: int | None = None
    checkpoint: NEBCheckpoint | None = None
    event: str = "step"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "positions_A",
            "cell_A",
            "energies_eV",
            "raw_forces_eV_A",
            "neb_forces_eV_A",
            "idpp_objectives",
            "idpp_gradients",
        ):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, _readonly(val, float))
        for name, typ in (("pbc", bool), ("numbers", int), ("mobility_mask", bool)):
            object.__setattr__(self, name, _readonly(getattr(self, name), typ))
        p = self.positions_A
        if p.ndim != 3 or p.shape[2] != 3 or not np.isfinite(p).all():
            raise ValueError("snapshot requires finite (images,atoms,3) coordinates")
        if self.cell_A.shape != (3, 3) or not np.isfinite(self.cell_A).all():
            raise ValueError("snapshot cell must be finite 3x3")
        if (
            self.numbers.shape != (p.shape[1],)
            or self.mobility_mask.shape != self.numbers.shape
        ):
            raise ValueError("snapshot atom arrays mismatch")
        for name in ("energies_eV", "idpp_objectives"):
            val = getattr(self, name)
            if val is not None and (
                val.shape != (p.shape[0],) or not np.isfinite(val).all()
            ):
                raise ValueError(f"{name} must be finite for the whole band")
        for name in ("raw_forces_eV_A", "idpp_gradients"):
            val = getattr(self, name)
            if val is not None and (val.shape != p.shape or not np.isfinite(val).all()):
                raise ValueError(f"{name} must match full band shape and be finite")
        if self.neb_forces_eV_A is not None:
            f = self.neb_forces_eV_A
            if f.shape != p.shape or not np.isfinite(f[1:-1]).all():
                raise ValueError("projected NEB internal forces must be finite")
        if self.residual_eV_A is not None and not np.isfinite(self.residual_eV_A):
            raise ValueError("snapshot residual must be finite")
        object.__setattr__(self, "metadata", deepcopy(self.metadata))


@dataclass(frozen=True, slots=True)
class NEBResult:
    """Memory results that do not confuse numerical termination with reaction identity or saddle point
    determination.
    """

    final_images: tuple[Atoms, ...] = ()
    final_snapshot: NEBSnapshot | None = None
    execution_status: str = "failed"
    numerical_status: str = "not_evaluated"
    endpoint_status: str = "not_evaluated"
    termination_reason: str = ""
    failure_stage: str | None = None
    stage_results: tuple[dict[str, Any], ...] = ()
    total_steps: int = 0
    provenance: dict[str, Any] = field(default_factory=dict)
    input_metadata: dict[str, Any] = field(default_factory=dict)
    checkpoint: NEBCheckpoint | None = None

    @property
    def converged(self) -> bool:
        return self.numerical_status == "converged"

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "execution_status": self.execution_status,
            "numerical_status": self.numerical_status,
            "endpoint_status": self.endpoint_status,
            "termination_reason": self.termination_reason,
            "failure_stage": self.failure_stage,
            "stage_results": list(self.stage_results),
            "total_steps": self.total_steps,
            "provenance": dict(self.provenance),
            "input_metadata": dict(self.input_metadata),
        }
