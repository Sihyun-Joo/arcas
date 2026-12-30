"""A generic orchestration for relaxing multiple structures under the same mobility policy and
storing the results.

Dependency rules
----------------
This module specifies only "which structure to relax in what order". Batch size, OOM retry, and
BFGS details are handled by :mod:`arcas.calculations`, while result interpretation is managed by
:mod:`arcas.properties` and domain-specific workflows. Terms such as adsorption or gamma are not
included here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.calculations import CalculationExecutor, RelaxationResult
from arcas.storage import CalculationRunRepository
from arcas.structures.base import AtomicStructure


@dataclass(frozen=True, slots=True)
class RelaxationBatchResult:
    """A relaxation bundle's result and failure record.

    Leaves failed structures silently in ``failures`` without blocking subsequent structure
    calculations.
    """

    results: tuple[RelaxationResult, ...]
    failures: tuple[tuple[str, str], ...]

    @property
    def converged_count(self) -> int:
        """Return the number of structures that pass the ``fmax`` criterion."""

        return sum(1 for item in self.results if item.converged)


def relax_structures(
    structures: Sequence[AtomicStructure],
    *,
    executor: CalculationExecutor,
    purpose: str,
    case_ids: Sequence[str],
    run_numbers: Sequence[int | None],
    mobility: str | None = None,
    repository: CalculationRunRepository | None = None,
    part_name: str | None = None,
) -> RelaxationBatchResult:
    """Relax each structure in the list and optionally save it to a Parquet part.

    Parameters
    ----------
    structures
        List of ARCAS structures to be relaxed.
    executor
        A :class:`CalculationExecutor` instantiated once at startup; not recreated within the
        function, so the model is reused.
    purpose
        One of 'bulk_reference', 'gamma', or 'adsorption'.
    case_ids, run_numbers
        Case ID and run number with the same length as the structure. The run number is
        pre-assigned by the central registry.
    mobility
        Adsorbate-only mobility policy. If None, uses the YAML default value.
    repository
        The :class:`CalculationRunRepository` to save results. If ``None``, results are not
        saved.
    part_name
        Name of the part to be saved. If ``repository`` is provided, it must also be given.

    Returns
    -------
    List of successful :class:`RelaxationResult` objects and a list of ``(case_id, error
    message)`` failed cases.
    """

    if len(case_ids) != len(structures) or len(run_numbers) != len(structures):
        raise ValueError("case_ids and run_numbers must match the structure count")
    if repository is not None and not part_name:
        raise ValueError("part_name is required when a repository is supplied")

    results: list[RelaxationResult] = []
    failures: list[tuple[str, str]] = []
    for structure, case_id, run_number in zip(structures, case_ids, run_numbers):
        try:
            results.append(
                executor.relaxation(
                    structure,
                    purpose=purpose,
                    mobility=mobility,
                    case_id=case_id,
                    run_number=run_number,
                )
            )
        except (
            Exception
        ) as exc:  # Failure in one structure does not propagate to block the rest.
            failures.append((str(case_id), f"{type(exc).__name__}: {exc}"))

    if repository is not None and results:
        repository.write_batch(
            str(part_name),
            results,
            method=executor.method,
            config=executor.config,
        )
    return RelaxationBatchResult(results=tuple(results), failures=tuple(failures))
