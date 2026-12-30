"""End-to-end orchestration to attach an adsorbate to a slab and achieve the lowest adsorption
energy.

Legacy implementation
---------------------
This workflow preserves the order of sampling, relaxation, validation and selection used in the
original adsorption calculations.

```text
Slab + Adsorbate + (n_heuristic, n_random)
 → Generate heuristic and random Delaunay sites    (adsorption.sites)
 → Place the binding atom and rotate in a 20° cone (adsorption.placement)
 → Select distinct configurations using SOAP      (adsorption.sampling)
 → Compute the clean slab reference once and reuse it.
 → Relax each configuration.
 → Assign anomaly codes 0–4.                      (adsorption.anomalies)
 → Select the lowest E_ads after excluding anomalies. (adsorption.adsorption_results)
 → Store adsorption results.                         (storage.property_repository)
```

Behavior shared with the legacy implementation
----------------------------------------------
- ``E_slab`` is a **single-point calculation without relaxation**. It was computed this way in
  the legacy code and the existing DB's ``E_ads`` was derived from this value.
- E_slab and E_adsorbate are computed once per slab/adsorbate and reused across all
  configurations.
- best is the configuration with the minimum ``E_ads`` among anomaly codes 1-4 excluded, and if
  no candidate exists, it remains ``None`` without replacing with an anomaly structure.
- A clean Slab maintains mixed PBC of `[T,T,T]`, while an AdsorbateSlab maintains `[T,T,F]`, and
  the bias in the `E_ads` parameter from paired audits was approximately 0.049 eV across 32
  structures, intentionally preserved for reproducibility of previous results. The
  `pbc_convention` column is recorded truthfully upon storage.

Two mobility policies
---------------------
```text
adsorbate_only         Move only atoms with tag=2 (legacy default).
                       Compute one clean slab energy and place adsorbates on the original slab.
surface_and_adsorbate  Move atoms with tags 1 and 2.
                       Relax the clean slab with surface_only first.
                       Place adsorbates on the relaxed slab.
```

The reason for first relaxing the clean slab in ``surface_and_adsorbate`` is twofold. First, the
two terms in ``E_ads = E_adslab - E_slab - E_ref`` must be relaxed with the same degrees of
freedom to avoid mixing surface relaxation energy into ``E_ads``. Second, placing an adsorbate
on a non-relaxed surface causes large surface movements in the first step, rendering the
adsorption geometry meaningless.

ARCAS extensions
----------------
- In the case where a clean slab is relaxed, its final structure is also used as a reference for
  anomaly code 4 (surface reconstruction); legacy did not have code 4 itself.
- All random numbers derive from ``base_seed`` and can be regenerated as provenance for each
  configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import yaml
from ase import Atoms
from ase import __version__ as ase_version

from arcas.adsorption import (
    AdsorptionConfig,
    AdsorptionConfigurationResult,
    SamplingStatus,
    evaluate_relaxed_adsorption_configuration,
    sample_soap_distinct_adsorbate_slabs,
    select_best_adsorption_configuration,
)
from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.adsorption.anomalies import DESORPTION_RULE
from arcas.calculations import CalculationExecutor, RelaxationResult
from arcas.storage import (
    LEGACY_MIXED_PBC,
    CalculationRunRepository,
    PropertyRepository,
)
from arcas.storage.adsorbate_reference_repository import (
    AdsorbateReferenceEnergyRepository,
)
from arcas.structures import Slab

#: Supported adsorbate relaxation mobility. Other values are blocked with an error.
ADSORBATE_ONLY = "adsorbate_only"
SURFACE_AND_ADSORBATE = "surface_and_adsorbate"
SUPPORTED_ADSORPTION_MOBILITIES = (ADSORBATE_ONLY, SURFACE_AND_ADSORBATE)


@dataclass(frozen=True, slots=True)
class CleanSlabReference:
    """A value computed once per slab for all configurations to be reused.

    Varying content based on mobility.

    ``adsorbate_only`` (legacy default)
        ``energy_eV`` is a single-point value without relaxation, and ``placement_slab`` is the
        input slab unchanged. ``relaxed_atoms`` is None.

    ``surface_and_adsorbate``
        First relax the slab with `surface_only`, where `energy_eV` is the final energy and
        `placement_slab` is the **relaxed-coordinate slab**. The adsorbate is placed on this
        relaxed slab. The two terms of `E_ads` must share the same degrees of freedom to avoid
        mixing the surface relaxation energy into `E_ads`.

    Regardless of the case, `relaxed_atoms` is also used as a reference for anomaly code 4
    (surface reconstruction).
    """

    slab: Slab
    energy_eV: float
    run_id: str | None
    mobility: str = ADSORBATE_ONLY
    placement_slab: Slab | None = None
    relaxed_atoms: Atoms | None = None
    relaxed_run_id: str | None = None

    @property
    def slab_for_placement(self) -> Slab:
        """Slab on which to place the adsorbate. Use relaxed coordinates if the substrate was relaxed."""

        return self.placement_slab or self.slab


@dataclass(frozen=True, slots=True)
class AdsorptionConfigurationRecord:
    """A relaxation result and judgment for a single configuration."""

    configuration_id: str
    source: str
    config_index: int
    relaxation: RelaxationResult
    evaluation: AdsorptionConfigurationResult
    soap_fallback_without_dedup: bool


@dataclass(frozen=True, slots=True)
class AdsorptionRunResult:
    """Result of a slab plus adsorbate system."""

    surface_id: str
    adsorbate_label: str
    slab_energy_eV: float
    adsorbate_reference_energy_eV: float
    configurations: tuple[AdsorptionConfigurationRecord, ...]
    best: AdsorptionConfigurationResult | None
    n_heuristic_candidates: int
    n_random_candidates: int
    failures: tuple[tuple[str, str], ...]
    # Even with the same relaxation settings, different anomaly scaling factors lead to
    # different best configurations and are therefore preserved separately.
    anomaly_config: AdsorptionAnomalyConfig | None = None

    @property
    def n_anomalous(self) -> int:
        """Return the number of configurations excluded by anomaly code 1-4."""

        return sum(1 for item in self.configurations if item.evaluation.is_anomalous)

    @property
    def best_energy_eV(self) -> float | None:
        """Return the lowest ``E_ads`` in the normal configuration, or ``None`` if it does not exist."""

        return None if self.best is None else self.best.adsorption_energy_eV


def _relaxed_copy(slab: Slab, relaxed_atoms: Atoms) -> Slab:
    """Create a new Slab with relaxed coordinates, preserving the tag, cell, and provenance."""

    atoms = slab.to_atoms()
    atoms.set_positions(relaxed_atoms.positions.copy())
    return Slab(
        atoms,
        purpose=slab.purpose,
        surface_id=slab.surface_id,
        parent_structure_id=slab.parent_structure_id,
        repeat=slab.repeat,
        vacuum_A=slab.vacuum_A,
        metadata={**dict(slab.metadata), "clean_slab_relaxed": True},
        structure_config=slab.structure_config,
    )


def prepare_clean_slab_reference(
    slab: Slab,
    *,
    executor: CalculationExecutor,
    mobility: str = ADSORBATE_ONLY,
    case_id: str = "adsorption-clean",
    run_number: int = 1,
    relaxed_case_id: str = "adsorption-clean-relaxed",
    clean_slab_relax_mobility: str = "surface_only",
) -> CleanSlabReference:
    """Compute the slab's reference energy once and ensure all configurations use it.

    Parameters
    ----------
    slab
        Adsorption slab before adsorbate attachment.
    executor
        A :class:`CalculationExecutor` instantiated once at the start of execution.
    mobility
        Policy for atoms to move during subsequent adsorption relaxation. Either
        ``adsorbate_only`` or ``surface_and_adsorbate``. This value determines how the clean
        slab is prepared.
    case_id, run_number
        Value to be used for a single-point calculation/run ID.
    relaxed_case_id
        Case ID for the cleaned slab relaxation result.
    clean_slab_relax_mobility
        When ``surface_and_adsorbate`` is specified, the policy for moving atoms on a clean
        slab. Since there is no adsorbate, the default is ``surface_only``.

    Behavior
    --------
    ```text
    adsorbate_only          One single-point calculation.    placement_slab = input Slab
    surface_and_adsorbate   surface_only relaxation. placement_slab = relaxed Slab
    ```

    The reason for first relaxing the clean slab in ``surface_and_adsorbate`` is twofold. First,
    the two terms in ``E_ads = E_adslab - E_slab - E_ref`` must be relaxed with the same degrees
    of freedom to avoid mixing the surface relaxation energy into ``E_ads``. Second, placing the
    adsorbate on a non-relaxed surface causes large initial surface movements that render the
    adsorption geometry meaningless.

    Returns
    -------
    :class:`CleanSlabReference`.
    """

    if mobility not in SUPPORTED_ADSORPTION_MOBILITIES:
        raise ValueError(
            f"mobility must be one of {SUPPORTED_ADSORPTION_MOBILITIES}, got {mobility!r}"
        )

    if mobility == ADSORBATE_ONLY:
        # Legacy path. Does not move the surface, so single-point calculation suffices without
        # relaxation.
        single_point = executor.single_point_without_forces(
            [slab],
            purpose="adsorption",
            case_ids=case_id,
            run_numbers=run_number,
        )[0]
        return CleanSlabReference(
            slab=slab,
            energy_eV=float(single_point.energy_eV),
            run_id=single_point.run_id,
            mobility=mobility,
            placement_slab=None,
            relaxed_atoms=None,
            relaxed_run_id=None,
        )

    relaxed = executor.relaxation(
        slab,
        purpose="adsorption",
        mobility=clean_slab_relax_mobility,
        case_id=relaxed_case_id,
        run_number=run_number,
    )
    return CleanSlabReference(
        slab=slab,
        energy_eV=float(relaxed.final_energy_eV),
        run_id=relaxed.run_id,
        mobility=mobility,
        placement_slab=_relaxed_copy(slab, relaxed.final_atoms),
        relaxed_atoms=relaxed.final_atoms,
        relaxed_run_id=relaxed.run_id,
    )


def run_adsorption(
    slab: Slab,
    adsorbate: Adsorbate,
    *,
    executor: CalculationExecutor,
    n_heuristic: int,
    n_random: int,
    base_seed: int,
    adsorbate_label: str,
    clean_slab: CleanSlabReference | None = None,
    adsorption_config: AdsorptionConfig | None = None,
    reference_repository: AdsorbateReferenceEnergyRepository | None = None,
    case_id_prefix: str | None = None,
    run_number: int = 1,
    mobility: str = "adsorbate_only",
    require_converged: bool = False,
    calculation_repository: CalculationRunRepository | None = None,
    part_name: str | None = None,
) -> AdsorptionRunResult:
    """Compute the adsorption energy for a slab and an adsorbate end-to-end.

    Parameters
    ----------
    slab
        Adsorption slab with a surface tag (0/1) already assigned.
    adsorbate
        Attach an :class:`Adsorbate`.
    executor
        A :class:`CalculationExecutor` instantiated once at the start of execution.
    n_heuristic, n_random
        Target number of heuristic/random configuration to keep after SOAP dedup.
    base_seed
        Root seed for all random numbers. A child seed is derived for each configuration.
    adsorbate_label
        Short names such as ``H``/``O``/``OH``/``OOH`` used for property columns and case IDs.
    clean_slab
        A pre-computed :class:`CleanSlabReference`. If None, compute it here. When attaching
        multiple adsorbates to the same slab, create it once externally and reuse it.
    adsorption_config
        Immutable settings read once at startup.
    reference_repository
        Energy storage based on adsorbate reference energy. Reads default lookup if None.
    case_id_prefix
        Prefix of case ID. If None, uses adsorbate_label.
    run_number
        The run number for all calculations. Assigned by the central registry in advance.
    mobility
        Policy for atoms to move during adsorption relaxation.

        ```text
        adsorbate_only         Move only atoms with tag=2 (legacy default).
                               Compute one clean slab energy and place adsorbates on the original slab.
        surface_and_adsorbate  Move atoms with tags 1 and 2.
                               Relax the clean slab using surface_only,
                               then place the adsorbate on the relaxed slab.
        ```
    require_converged
        If True, excludes non-converged configurations at max-step from the best candidate.
        Legacy and current user policy is False.
    calculation_repository, part_name
        Path to store the raw relaxation results and the part name.

    Returns
    -------
    :class:`AdsorptionRunResult`. Failed configurations are not silently discarded but remain in
    the ``failures`` list.

    Raises
    ------
    A ``ValueError`` is raised if the required element for ``adsorbate_reference_set_id`` is not
    found, without attempting to substitute with another value.
    """

    if slab.surface_id is None:
        raise ValueError("Slab must have a surface_id to record adsorption properties")
    if calculation_repository is not None and not part_name:
        raise ValueError("part_name is required when a repository is supplied")

    if mobility not in SUPPORTED_ADSORPTION_MOBILITIES:
        raise ValueError(
            f"mobility must be one of {SUPPORTED_ADSORPTION_MOBILITIES}, got {mobility!r}"
        )

    config = adsorption_config or AdsorptionConfig.from_yaml()
    if config.anomalies is None:
        raise ValueError(
            "archival snapshot has no anomaly settings; supply explicit settings for evaluation"
        )
    config.anomalies.require_contact_multiplier()
    references = reference_repository or AdsorbateReferenceEnergyRepository()
    reference = references.get_for_method(executor.method, adsorbate)
    prefix = case_id_prefix or adsorbate_label

    resolved_clean = clean_slab or prepare_clean_slab_reference(
        slab,
        executor=executor,
        mobility=mobility,
        run_number=run_number,
    )
    if resolved_clean.mobility != mobility:
        raise ValueError(
            "the supplied CleanSlabReference was prepared for mobility "
            f"{resolved_clean.mobility!r} but this run requests {mobility!r}; "
            "prepare one reference per mobility policy"
        )

    # On the relaxed slab, place the adsorbate on the surface.
    placement_slab = resolved_clean.slab_for_placement

    selection = sample_soap_distinct_adsorbate_slabs(
        placement_slab,
        adsorbate,
        n_heuristic=n_heuristic,
        n_random=n_random,
        base_seed=base_seed,
        config=config,
    )

    records: list[AdsorptionConfigurationRecord] = []
    relaxations: list[RelaxationResult] = []
    failures: list[tuple[str, str]] = [
        (
            str(item.configuration_id or item.site_id),
            f"{item.failure_type}: {item.failure_message}",
        )
        for item in selection.configurations
        if item.status is not SamplingStatus.SUCCESS
    ]

    successes = [
        item
        for item in selection.configurations
        if item.status is SamplingStatus.SUCCESS and item.adsorbate_slab is not None
    ]
    for index, item in enumerate(successes):
        configuration_id = str(item.configuration_id)
        case_id = f"{prefix}-{item.selection_method}-{index:02d}"
        try:
            relaxed = executor.relaxation(
                item.adsorbate_slab,
                purpose="adsorption",
                mobility=mobility,
                case_id=case_id,
                run_number=run_number,
            )
            evaluation = evaluate_relaxed_adsorption_configuration(
                configuration_id,
                item.adsorbate_slab.to_atoms(copy=False),
                relaxed.final_atoms,
                adslab_energy_eV=relaxed.final_energy_eV,
                slab_energy_eV=resolved_clean.energy_eV,
                adsorbate_reference_energy_eV=reference.total_energy_eV,
                converged=bool(relaxed.converged),
                reference_slab_atoms=resolved_clean.relaxed_atoms,
                anomaly_config=config.anomalies,
            )
        except (
            Exception
        ) as exc:  # A failed configuration does not prevent recording the rest.
            failures.append((configuration_id, f"{type(exc).__name__}: {exc}"))
            continue
        relaxations.append(relaxed)
        records.append(
            AdsorptionConfigurationRecord(
                configuration_id=configuration_id,
                source=item.selection_method,
                config_index=index,
                relaxation=relaxed,
                evaluation=evaluation,
                soap_fallback_without_dedup=bool(item.soap_fallback_without_dedup),
            )
        )

    best = select_best_adsorption_configuration(
        [item.evaluation for item in records],
        require_converged=require_converged,
    )

    if calculation_repository is not None and relaxations:
        calculation_repository.write_batch(
            str(part_name),
            relaxations,
            method=executor.method,
            config=executor.config,
        )

    return AdsorptionRunResult(
        surface_id=str(slab.surface_id),
        adsorbate_label=adsorbate_label,
        slab_energy_eV=resolved_clean.energy_eV,
        adsorbate_reference_energy_eV=float(reference.total_energy_eV),
        configurations=tuple(records),
        best=best,
        n_heuristic_candidates=int(selection.n_heuristic_candidates),
        n_random_candidates=int(selection.n_random_candidates),
        failures=tuple(failures),
        anomaly_config=config.anomalies,
    )


def build_adsorption_rows(
    result: AdsorptionRunResult,
    *,
    bulk_id: str,
    miller: str,
    adsorbate: Adsorbate,
    method_id: str,
    adsorbate_reference_set_id: str,
    pbc_convention: str = LEGACY_MIXED_PBC,
) -> list[dict[str, object]]:
    """Convert a :class:`AdsorptionRunResult` into a long row format for the ``adsorption`` stage.

    Each configuration corresponds to one row. Unlike the legacy format, columns are not
    expanded per adsorbate, so adding new adsorbates does not alter the storage schema. To
    convert to the wide format, use
    :meth:`arcas.storage.PropertyRepository.build_adsorption_table`.
    """

    best_id = None if result.best is None else result.best.configuration_id
    rows: list[dict[str, object]] = []
    for record in result.configurations:
        evaluation = record.evaluation
        rows.append(
            {
                "surface_id": result.surface_id,
                "bulk_id": bulk_id,
                "miller": miller,
                "adsorbate_id": result.adsorbate_label,
                "adsorbate_smiles": adsorbate.smiles,
                "configuration_id": record.configuration_id,
                "source": record.source,
                "config_index": record.config_index,
                "E_adslab_eV": float(record.relaxation.final_energy_eV),
                "E_slab_eV": result.slab_energy_eV,
                "E_adsorbate_ref_eV": result.adsorbate_reference_energy_eV,
                "E_ads_eV": float(evaluation.adsorption_energy_eV),
                "converged": bool(evaluation.converged),
                "primary_anomaly_code": int(evaluation.anomaly.primary_code),
                "detected_anomaly_codes": [
                    int(code) for code in evaluation.anomaly.detected_codes
                ],
                "is_best": record.configuration_id == best_id,
                "soap_fallback_without_dedup": record.soap_fallback_without_dedup,
                "method_id": method_id,
                "protocol_id": record.relaxation.protocol_id,
                "run_id": record.relaxation.run_id,
                "adsorbate_reference_set_id": adsorbate_reference_set_id,
                "pbc_convention": pbc_convention,
            }
        )
    return rows


def store_adsorption_results(
    results: Sequence[AdsorptionRunResult],
    *,
    property_repository: PropertyRepository,
    part_name: str,
    bulk_id: str,
    miller: str,
    adsorbates: dict[str, Adsorbate],
    method_id: str,
    adsorbate_reference_set_id: str,
    pbc_convention: str = LEGACY_MIXED_PBC,
) -> int:
    """Store the results of the same anomaly setting in one property part and return the number of
    rows.

    The actual used settings, rules ID, and ASE version are recorded together in the part
    metadata. A ValueError is raised if no settings are provided or if different results are
    mixed; existing parts are not overwritten.
    """

    rows: list[dict[str, object]] = []
    anomaly_config: AdsorptionAnomalyConfig | None = None
    for result in results:
        if not result.configurations:
            continue
        if result.anomaly_config is None:
            raise ValueError(
                "adsorption results lack the anomaly settings used for evaluation"
            )
        result.anomaly_config.require_contact_multiplier()
        if anomaly_config is not None and result.anomaly_config != anomaly_config:
            raise ValueError(
                "different anomaly settings must be stored in separate property parts"
            )
        anomaly_config = result.anomaly_config
        rows.extend(
            build_adsorption_rows(
                result,
                bulk_id=bulk_id,
                miller=miller,
                adsorbate=adsorbates[result.adsorbate_label],
                method_id=method_id,
                adsorbate_reference_set_id=adsorbate_reference_set_id,
                pbc_convention=pbc_convention,
            )
        )
    if not rows:
        return 0
    # Stores atomically applied settings for all rows of the same part without increasing the
    # number of columns.
    property_repository.write_stage(
        "adsorption",
        part_name,
        rows,
        metadata={
            b"arcas_adsorption_anomaly_config_yaml": yaml.safe_dump(
                anomaly_config.to_dict(), sort_keys=True, allow_unicode=True
            ).encode("utf-8"),
            b"arcas_desorption_rule": DESORPTION_RULE.encode("ascii"),
            b"arcas_ase_version": ase_version.encode("ascii"),
        },
    )
    return len(rows)
