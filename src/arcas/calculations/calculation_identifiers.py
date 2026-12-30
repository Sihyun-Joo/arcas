"""Computation identity — the type of calculation performed, its purpose, and its ID.

``CalculationTask`` (what is executed) and ``CalculationPurpose`` (for what purpose) serve as
the fundamental building blocks and identifiers used throughout the package, hence they are
placed here rather than in batch settings.
"""

from __future__ import annotations

import re
from enum import Enum


class CalculationTask(str, Enum):
    """Full name of the ARCAS basic calculation executor."""

    SINGLE_POINT_WITHOUT_FORCES = "single_point_without_forces"
    SINGLE_POINT_WITH_FORCES = "single_point_with_forces"
    RELAXATION = "relaxation"
    NUDGED_ELASTIC_BAND = "nudged_elastic_band"


class CalculationPurpose(str, Enum):
    """A physical application of computed values. Wulff is a subsequent analysis of gamma results."""

    BULK_REFERENCE = "bulk_reference"
    GAMMA = "gamma"
    ADSORPTION = "adsorption"
    REACTION_PATH = "reaction_path"


_FIELD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_field(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not _FIELD.fullmatch(value):
        raise ValueError(
            f"{name} must start with a letter/number and contain only "
            f"letters, numbers, '.', '_' or '-': {value!r}"
        )
    return value


def make_calculation_id(
    structure_id: str,
    task: CalculationTask | str,
    case_id: str,
    method_id: str,
    protocol_id: str,
) -> str:
    """Return a calculation ID connected by ``__`` from five meaningful fields.

    The string is not used as the sole source of information in the database. The storage layer
    must also preserve the five fields as separate columns.
    """

    parts = (
        _validate_field("structure_id", structure_id),
        CalculationTask(task).value,
        _validate_field("case_id", case_id),
        _validate_field("method_id", method_id),
        _validate_field("protocol_id", protocol_id),
    )
    return "__".join(parts)


def make_run_id(calculation_id: str, run_number: int) -> str:
    """Append the 1-based attempt number assigned by the central registry to ``__r01``."""

    if not isinstance(calculation_id, str) or not calculation_id:
        raise ValueError("calculation_id cannot be empty")
    if (
        not isinstance(run_number, int)
        or isinstance(run_number, bool)
        or run_number < 1
    ):
        raise ValueError("run_number must be a positive integer")
    return f"{calculation_id}__r{run_number:02d}"
