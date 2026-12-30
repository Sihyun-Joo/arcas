"""Computes stability (energy above hull) of a bulk structure relative to the convex hull.

```text
Bulk
 → Calculate the total energy on the PBE scale (SevenNet mpa modality).
 → Fetch reference phases for every subsystem of the chemical system.
 → Construct the convex hull and compute energy above hull.
 → Store the bulk_stability stage.
```

Why the ``mpa`` method is required
----------------------------------
The hull reference (default: `assets/databases/bulk/hull_reference_lemat/` folder's
`reference.csv`, 5.15 million entries; legacy parquet is also read) is the **PBE(+U) DFT**
energy from LeMat-Bulk. Since the hull and the target structure must be at the same theoretical
level, SevenNet must use the `mpa` mode trained on PBE; using the `oc20` mode trained on RPBE (=
`oc20`/`oc20-d3` method) causes misalignment between the hull and the reference, leading to
complete failure of EAH. This workflow raises an error if the functional in the method is not
`pbe` (i.e., the `mpa` method).

Accuracy
--------
LeMat bulk 250 measured (2026-08-06):

```text
E_mpa/atom − E_LeMAT-DFT/atom     Mean +0.0012 eV/atom, standard deviation 0.0106 eV/atom
```

SevenNet ``mpa`` reproduces LeMat DFT to within approximately 10 meV/atom, which represents the
lower bound of uncertainty in the calculated EAH. Furthermore, we verified that reconstructing
the hull from reference data alone can reproduce the stored ``e_above_hull`` with a 20/20 error
of zero.

Dependency rules
----------------
The hull construction and EAH formula are available only in :mod:`arcas.properties.stability`.
This module only specifies what to calculate and in what order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.calculations import CalculationExecutor
from arcas.properties import (
    EnergyAboveHull,
    PropertyConfig,
    calculate_energy_above_hull,
)
from arcas.storage import (
    CalculationRunRepository,
    HullReferenceRepository,
    PropertyRepository,
)
from arcas.structures import Bulk

#: Functional that matches the hull reference; rejects all others.
HULL_REFERENCE_FUNCTIONAL = "pbe"


@dataclass(frozen=True, slots=True)
class EnergyAboveHullRunResult:
    """Bulk single EAH calculation result and provenance."""

    bulk_id: str
    composition: str
    natoms: int
    energy_total_eV: float
    stability: EnergyAboveHull
    run_id: str | None
    protocol_id: str
    method_id: str
    reference_eah_eV_atom: float | None

    @property
    def e_above_hull_eV_atom(self) -> float:
        """Return the computed energy above hull (eV/atom)."""

        return self.stability.e_above_hull_eV_atom


def _require_pbe_scale(executor: CalculationExecutor) -> None:
    """Check whether the method aligns with the hull reference."""

    if executor.method.functional != HULL_REFERENCE_FUNCTIONAL:
        raise ValueError(
            f"energy above hull requires a {HULL_REFERENCE_FUNCTIONAL!r} method because the "
            "hull reference is PBE(+U) DFT, but the executor uses "
            f"{executor.method.method_id!r} (functional={executor.method.functional!r}, "
            f"modal={executor.method.modal!r}). Use the 'mpa' method (SevenNet mpa modal)."
        )


def run_energy_above_hull(
    bulks: Sequence[Bulk],
    *,
    executor: CalculationExecutor,
    hull_reference: HullReferenceRepository,
    property_repository: PropertyRepository | None = None,
    part_name: str | None = None,
    property_config: PropertyConfig | None = None,
    case_id: str = "bulk-stability",
    run_number: int = 1,
    calculation_repository: CalculationRunRepository | None = None,
    relax: bool = False,
) -> tuple[list[EnergyAboveHullRunResult], list[tuple[str, str]]]:
    """Compute the energy above hull for a bulk list and store it in the property stage.

    Parameters
    ----------
    bulks
        List of :class:`Bulk` objects with a ``bulk_id``.
    executor
        The :class:`CalculationExecutor` with ``functional='pbe'`` (= ``mpa`` method) is
        accepted; other methods are rejected.
    hull_reference
        A :class:`HullReferenceRepository` instantiated once at startup. It loads millions of
        rows into memory, so it is not recreated for each bulk.
    property_repository, part_name
        Repository to save results and part name. If None, results are not saved and only
        returned.
    property_config
        Immutable configuration containing stable or metastable energy thresholds.
    case_id, run_number
        Value to be used as the calculation/run ID.
    calculation_repository
        Raw calculation results are stored in this repository.
    relax
        If True, first relax the bulk before using its final energy; by default False performs a
        single-point calculation on the input structure. Since the hull reference uses the
        energy of a relaxed DFT structure, True is required if the input structure is not
        already relaxed.

    Returns
    -------
    (Tuple of successful results, Tuple of (bulk_id, error message) for failed entries). A
    failure in one bulk does not prevent others from succeeding.

    Raises
    ------
    Raises a ValueError immediately if the executor's functional is not ``pbe`` (i.e., not the
    ``mpa`` method), to prevent silent errors due to differing hulls and scales in the
    calculation results.
    """

    _require_pbe_scale(executor)
    if property_repository is not None and not part_name:
        raise ValueError("part_name is required when a property repository is supplied")

    analysis = property_config or PropertyConfig.from_yaml()
    targets: list[Bulk] = []
    failures: list[tuple[str, str]] = []
    for bulk in bulks:
        try:
            bulk.require_persistent_identity()
        except Exception as exc:
            failures.append(("<no bulk_id>", f"{type(exc).__name__}: {exc}"))
            continue
        targets.append(bulk)
    if not targets:
        return [], failures

    if relax:
        raw_results = [
            executor.relaxation(
                bulk,
                purpose="bulk_reference",
                mobility="all",
                case_id=case_id,
                run_number=run_number,
            )
            for bulk in targets
        ]
        energies = [float(item.final_energy_eV) for item in raw_results]
    else:
        raw_results = executor.single_point_without_forces(
            targets,
            purpose="bulk_reference",
            case_ids=case_id,
            run_numbers=run_number,
        )
        energies = [float(item.energy_eV) for item in raw_results]

    results: list[EnergyAboveHullRunResult] = []
    rows: list[dict[str, object]] = []
    for bulk, raw, energy_total in zip(targets, raw_results, energies):
        bulk_id = str(bulk.bulk_id)
        atoms = bulk.to_atoms(copy=False)
        natoms = len(atoms)
        composition = atoms.get_chemical_formula(mode="metal", empirical=False)
        elements = sorted(set(atoms.get_chemical_symbols()))

        missing = hull_reference.missing_elemental_references(elements)
        if missing:
            failures.append(
                (
                    bulk_id,
                    f"hull reference has no elemental phase for {list(missing)}; "
                    "energy above hull is undefined for this chemical system",
                )
            )
            continue

        entries = hull_reference.entries_for_elements(elements)
        try:
            stability = calculate_energy_above_hull(
                composition=composition,
                energy_per_atom_eV=energy_total / natoms,
                reference_entries=entries,
                config=analysis.stability,
            )
        except Exception as exc:
            failures.append((bulk_id, f"{type(exc).__name__}: {exc}"))
            continue

        stored = hull_reference.get(bulk_id)
        reference_eah = None if stored is None else stored.e_above_hull_eVA
        results.append(
            EnergyAboveHullRunResult(
                bulk_id=bulk_id,
                composition=composition,
                natoms=natoms,
                energy_total_eV=energy_total,
                stability=stability,
                run_id=raw.run_id,
                protocol_id=raw.protocol_id,
                method_id=executor.method.method_id,
                reference_eah_eV_atom=reference_eah,
            )
        )
        rows.append(
            {
                "bulk_id": bulk_id,
                "composition": composition,
                "natoms": natoms,
                "E_total_eV": energy_total,
                "E_per_atom_eV": stability.energy_per_atom_eV,
                "hull_energy_per_atom_eV": stability.hull_energy_per_atom_eV,
                "eah_eV_atom": stability.e_above_hull_eV_atom,
                "reference_hull_delta_eV_atom": (
                    stability.reference_hull_delta_eV_atom
                ),
                "is_new_stable_phase": stability.is_new_stable_phase,
                "is_stable": stability.is_stable,
                "is_metastable": stability.is_metastable,
                "n_reference_entries": stability.n_reference_entries,
                "hull_reference_id": str(hull_reference.reference_id),
                "method_id": executor.method.method_id,
                "protocol_id": raw.protocol_id,
                "run_id": raw.run_id,
                "reference_eah_eV_atom": reference_eah,
            }
        )

    if property_repository is not None and rows:
        property_repository.write_stage("bulk_stability", str(part_name), rows)
    if calculation_repository is not None and raw_results:
        calculation_repository.write_batch(
            str(part_name or case_id),
            raw_results,
            method=executor.method,
            config=executor.config,
        )
    return results, failures
