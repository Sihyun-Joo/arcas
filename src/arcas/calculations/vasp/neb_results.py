"""Immutable evaluation of native band. Barrier arithmetic is handled by properties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arcas.calculations.vasp.vasp_results import IonicFrame, VaspInputRecord


@dataclass(frozen=True, slots=True)
class BandInput:
    """Common mapping and input identity with POSCAR hash for each image.

    Inputs, behavior and results
    ----------------------------
    This serves as evidence that the specified POSCAR order is applied consistently across all
    images, verifying the storage hierarchy.
    """

    record: VaspInputRecord
    image_hashes: tuple[str, ...]
    atom_ids: tuple[str, ...]
    consumed_steps: int
    remaining_steps: int
    incar: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BandFrame:
    """Native ionic index-defined charge image evaluation.

    Notes
    -----
    The ends are separate DFT endpoint tasks and are distinct from the motive iteration of
    moving images.
    """

    step: int
    images: tuple[IonicFrame, ...]
    endpoint_refs: tuple[str, str]


@dataclass(frozen=True, slots=True)
class StageResult:
    """Stage termination fact and common final frame; separated from success determination."""

    frame: BandFrame
    numerical_converged: bool
    normal_termination: bool
    step_limit_reached: bool
    consumed_steps: int
    residual_eV_A: float | None
    climber_index: int | None
    evidence: tuple[str, ...]
    source_hashes: tuple[tuple[str, str], ...]
    frames: tuple[BandFrame, ...] = ()
    residual_history: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True, slots=True)
class BandCheck:
    """Numerical and geometric verification results. Reaction identity is determined separately by the
    adsorption policy.
    """

    valid: bool
    needs_force_validation: bool
    reasons: tuple[str, ...]
    peak_indices: tuple[int, ...]
    raw_peak_force_eV_A: float | None
    endpoint_forces_eV_A: tuple[float | None, float | None]
