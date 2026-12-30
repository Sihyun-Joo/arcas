"""Calculates the γ values for all possible Miller × termination combinations of a bulk structure.

Directly migrated the process of creating the legacy `gamma_all.parquet` into a workflow.

```text
Bulk
 → Enumerate symmetry-distinct Miller indices.      (structures.millers)
 → Build an OrientedBulk per orientation.            (Bulk.orient)
 → Enumerate every termination per OrientedBulk.     (structures.terminations)
 → Build a gamma slab per termination using c_z.     (SlabUnit.build_slab)
 → Compute one bulk energy and the energy of each slab.
 → Calculate γ.                                     (properties.gamma)
 → Store the surface_energy stage.
 → Rank terminations per orientation and store the surface_ranking stage.
```

Optional relaxation
-------------------
```text
relax=False (default) → single_point_without_forces   No relaxation or forces
relax=True            → relaxation                    Fixed-cell ASE BFGS
```

The ``relax=False`` approach follows a fast path similar to legacy gamma production. The γ
obtained with ``relax=True`` represents a relaxed surface energy with different physical
meaning, so the two results should not be mixed in the same property part.

Dependency rules
----------------
The γ formula is available only in :func:`arcas.properties.gamma.calculate_surface_energy`. This
module specifies what calculations to perform and in what order, but does not directly implement
physical formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.calculations import (
    CalculationExecutor,
    RelaxationResult,
    SinglePointResult,
)
from arcas.properties import (
    PropertyConfig,
    SurfaceEnergy,
    calculate_surface_energy,
    representative_order_key,
)
from arcas.storage import CalculationRunRepository, PropertyRepository
from arcas.structures import (
    Bulk,
    Slab,
    SlabPurpose,
    StructureConfig,
    enumerate_symmetrically_distinct_millers,
    miller_text,
    miller_token,
)
from arcas.structures.terminations import build_terminations


@dataclass(frozen=True, slots=True)
class GammaSurface:
    """A termination structure's configuration with γ calculation and provenance."""

    surface_id: str
    bulk_id: str
    miller: tuple[int, int, int]
    t_idx: int
    shift: float
    slab: Slab


@dataclass(frozen=True, slots=True)
class SurfaceEnergyRunResult:
    """Summary of γ calculation results for a bulk."""

    bulk_id: str
    surfaces: tuple[GammaSurface, ...]
    energies: dict[str, SurfaceEnergy]
    failures: tuple[tuple[str, str], ...]

    @property
    def surface_ids(self) -> tuple[str, ...]:
        """Return a sorted list of surface_id values for which γ has been computed."""

        return tuple(sorted(self.energies))


def _final_energy_eV(result: SinglePointResult | RelaxationResult) -> float:
    """Extract the final energy from both single-point and relaxation results using the same method.

    ``SinglePointResult`` uses the field name ``energy_eV``, while ``RelaxationResult`` uses
    ``final_energy_eV``; this here absorbs both cases to avoid the caller having to handle them
    separately.
    """

    if isinstance(result, RelaxationResult):
        return float(result.final_energy_eV)
    return float(result.energy_eV)


def _relaxed_bulk(bulk: Bulk, result: RelaxationResult) -> Bulk:
    """Create a new Bulk with the final coordinates from relaxation.

    Parameters
    ----------
    bulk
        Relaxed bulk. Inherits identity and settings unchanged.
    result
        Result after relaxation of the bulk.

    Behavior
    --------
    The reference structure used to cut the slab must match the structure that defined the
    reference energy; thus, the bulk is reconstructed in relaxed coordinates. Relaxation fixes
    the cell, so only the coordinates are shifted while preserving the original cell and atomic
    order to prevent minor lattice fluctuations caused by floating-point reconstruction.

    Keeping ``bulk_id`` preserves ``surface_id`` through relaxation. Separate property paths for
    relaxed and unrelaxed surface energies allow direct comparison without overwriting results.

    Maintains standardization. This field indicates how the cell was standardized, as relaxation
    does not alter the cell. The fact of relaxation is recorded in the metadata.

    Returns
    -------
    A new :class:`Bulk` with relaxed coordinates.
    """

    atoms = bulk.to_atoms()
    atoms.set_positions(result.final_atoms.positions.copy())
    return Bulk(
        atoms,
        bulk_id=bulk.bulk_id,
        cell_type=bulk.cell_type,
        cell_type_source=bulk.cell_type_source,
        standardization=bulk.standardization,
        metadata={
            **dict(bulk.metadata),
            "bulk_relaxed": True,
            "bulk_relaxation_run_id": result.run_id,
            "bulk_relaxation_n_steps": result.n_steps,
        },
        structure_config=bulk.structure_config,
    )


def enumerate_gamma_surfaces(
    bulk: Bulk,
    *,
    property_config: PropertyConfig,
    structure_config: StructureConfig | None = None,
    millers: Sequence[tuple[int, int, int]] | None = None,
) -> tuple[tuple[GammaSurface, ...], tuple[tuple[str, str], ...]]:
    """Generate a gamma slab by slicing the bulk into all possible Miller × termination combinations.

    Parameters
    ----------
    bulk
        Bulk from ARCAS with a bulk_id: :class:`Bulk`.
    property_config
        Read the max Miller index and Miller equivalence tolerance setting.
    structure_config
        Configuration containing slab length/vacuum settings. Uses bulk settings if None.
    millers
        A directly specified list of Miller indices. If None, enumerates symmetrically distinct
        Miller indices.

    Returns
    -------
    (Tuple of GammaSurface, list of (target, error message) failures). A failure in one Miller
    does not prevent other Millers from succeeding.
    """

    bulk.require_persistent_identity()
    resolved_config = structure_config or bulk.structure_config
    candidates = (
        tuple(tuple(int(value) for value in item) for item in millers)
        if millers is not None
        else enumerate_symmetrically_distinct_millers(
            bulk,
            max_index=property_config.wulff.max_miller_index,
            equivalence_tolerance=property_config.wulff.miller_equivalence_tolerance,
        )
    )

    surfaces: list[GammaSurface] = []
    failures: list[tuple[str, str]] = []
    for miller in candidates:
        label = miller_token(miller)
        try:
            oriented = bulk.orient(miller)
            generated = build_terminations(oriented)
        except Exception as exc:
            failures.append((label, f"{type(exc).__name__}: {exc}"))
            continue
        for slab_unit in generated.slab_units:
            try:
                slab = slab_unit.build_slab(
                    SlabPurpose.GAMMA,
                    resolved_config.slab,
                    resolved_config.surface_tagging,
                )
            except Exception as exc:
                failures.append(
                    (str(slab_unit.surface_id), f"{type(exc).__name__}: {exc}")
                )
                continue
            surfaces.append(
                GammaSurface(
                    surface_id=str(slab_unit.surface_id),
                    bulk_id=str(bulk.bulk_id),
                    miller=tuple(int(value) for value in slab_unit.miller),
                    t_idx=int(slab_unit.t_idx),
                    shift=float(slab_unit.shift),
                    slab=slab,
                )
            )
    return tuple(surfaces), tuple(failures)


def run_surface_energy(
    bulk: Bulk,
    *,
    executor: CalculationExecutor,
    property_repository: PropertyRepository,
    part_name: str,
    property_config: PropertyConfig | None = None,
    structure_config: StructureConfig | None = None,
    millers: Sequence[tuple[int, int, int]] | None = None,
    relax: bool = False,
    relax_mobility: str = "surface_only",
    bulk_case_id: str = "gamma-bulk",
    slab_case_id: str = "gamma-slab",
    run_number: int = 1,
    calculation_repository: CalculationRunRepository | None = None,
    write_ranking: bool = True,
) -> SurfaceEnergyRunResult:
    """Compute the properties for all terminations γ and store them in the property stage.

    Parameters
    ----------
    bulk
        A :class:`Bulk` that has a ``bulk_id``.
    executor
        A :class:`CalculationExecutor` instantiated once at the start of execution.
    property_repository
        A :class:`PropertyRepository` to store γ and rank.
    part_name
        Name of the new part. If a part with the same name already exists, it is not overwritten
        and an error is raised.
    property_config, structure_config
        Immutable settings read once at startup.
    millers
        Directly specified list of Miller indices. If None, all are enumerated.
    relax
        If ``False`` (default), energy is calculated only using ``single_point_without_forces``
        without relaxation, following the legacy gamma production path. If ``True``, the bulk
        and each gamma slab are relaxed using ASE BFGS, and γ is calculated using the final
        energies obtained from the relaxation.
    relax_mobility
        When `relax=True`, the atom movement policy within a slab. The default `surface_only`
        moves only atoms with tag=1. To relax all atoms, use `all`. Always use `all` for bulk.
    bulk_case_id, slab_case_id, run_number
        Value to be used as the calculation/run ID.
    calculation_repository
        Raw calculation results are saved to this repository. If ``None``, only properties are
        saved.
    write_ranking
        If True, also saves the minimum γ and best termination within the same Miller index.

    Returns
    -------
    :class:`SurfaceEnergyRunResult`. Targets for which γ calculation fails remain in
    ``failures``.

    Choosing a runner
    -----------------
    ```text
    relax=False  → single_point_without_forces   No forces (legacy γ workflow)
    relax=True   → relaxation                    Fixed-cell ASE BFGS
    ```

    The single-point calculation with forces (`single_point_with_forces`) is not required for γ
    calculation and thus is not used in this workflow.

    Execution order with ``relax=True``
    -----------------------------------
    ```text
    ① Relax the bulk to obtain reference energy E_bulk and the relaxed Bulk.
    ② Cut the slabs from the relaxed Bulk produced in step ①.
    ③ Slab relaxation                  →  E_slab
    ```

    ② must come after ① because the γ expression represents the difference between the two
    energies.

    ```text
    gamma = (E_slab - N_slab * E_bulk_per_atom) / (n_surfaces * area)
    ```

    When cutting a slab from the bulk before relaxation, the internal atomic arrangement of the
    slab remains that of the unreaxed bulk, with the reference energy γ set to the relaxed bulk
    value. This leads to the mixing of surface-independent internal relaxation energy γ,
    introducing an artificial dependence of γ on slab thickness, especially as the number of
    atoms increases.

    Notes
    -----
    The number of z-periodic repetitions for the gamma slab is based on the normal height `c_z`
    corresponding to adsorption (changed on 2026-08-06). It differs from the legacy
    `slab_gamma_v4` criterion based on `|c|`, and thus direct comparison with legacy values is
    not performed.

    Bulk relaxation fixes the cell, leaving the lattice unchanged while only altering atomic
    positions; although the positions change, the symmetry recognized by spglib may differ,
    leading to different Miller index listings before and after relaxation—this is not an error
    but a reflection of the actual symmetry of the relaxed structure.

    The γ obtained with ``relax=True`` is the relaxed surface energy and thus has different
    physical meaning compared to the result with ``relax=False``. Do not mix and store these
    results in the same property stage; instead, keep them separate under distinct roots or
    parts.
    """

    analysis = property_config or PropertyConfig.from_yaml()

    if relax:
        # γ is the energy difference between slab and bulk, so both structures must share the
        # same atomic arrangement. Thus, the bulk is relaxed first, and the slab is cut from the
        # relaxed bulk. Since the bulk serves as the reference energy, all atoms in the bulk are
        # always relaxed.
        bulk_result = executor.relaxation(
            bulk,
            purpose="bulk_reference",
            mobility="all",
            case_id=bulk_case_id,
            run_number=run_number,
        )
        gamma_bulk = _relaxed_bulk(bulk, bulk_result)
    else:
        gamma_bulk = bulk

    surfaces, failures = enumerate_gamma_surfaces(
        gamma_bulk,
        property_config=analysis,
        structure_config=structure_config,
        millers=millers,
    )
    if not surfaces:
        # Failures are not silently hidden; causes are exposed as-is.
        raise ValueError(
            f"no gamma surface was generated for bulk {bulk.bulk_id!r}; "
            f"failures={failures[:3]}"
        )

    if relax:
        slab_results = [
            executor.relaxation(
                surface.slab,
                purpose="gamma",
                mobility=relax_mobility,
                case_id=slab_case_id,
                run_number=run_number,
            )
            for surface in surfaces
        ]
    else:
        # A fast path similar to legacy gamma production. Since relaxation is absent, forces are
        # unnecessary.
        bulk_result = executor.single_point_without_forces(
            [gamma_bulk],
            purpose="bulk_reference",
            case_ids=bulk_case_id,
            run_numbers=run_number,
        )[0]
        slab_results = executor.single_point_without_forces(
            [surface.slab for surface in surfaces],
            purpose="gamma",
            case_ids=slab_case_id,
            run_numbers=run_number,
        )

    bulk_natoms = len(gamma_bulk.to_atoms(copy=False))
    energies: dict[str, SurfaceEnergy] = {}
    rows: list[dict[str, object]] = []
    failure_list = list(failures)
    for surface, slab_result in zip(surfaces, slab_results):
        try:
            surface_energy = calculate_surface_energy(
                bulk_energy_eV=_final_energy_eV(bulk_result),
                bulk_natoms=bulk_natoms,
                slab_energy_eV=_final_energy_eV(slab_result),
                slab_atoms=surface.slab.to_atoms(copy=False),
                config=analysis.gamma,
            )
        except Exception as exc:
            failure_list.append((surface.surface_id, f"{type(exc).__name__}: {exc}"))
            continue
        energies[surface.surface_id] = surface_energy
        rows.append(
            {
                "surface_id": surface.surface_id,
                "bulk_id": surface.bulk_id,
                "miller": miller_text(surface.miller),
                "t_idx": surface.t_idx,
                "shift": surface.shift,
                "E_bulk_per_atom_eV": surface_energy.E_bulk_per_atom_eV,
                "E_slab_eV": surface_energy.E_slab_eV,
                "slab_natoms": surface_energy.slab_natoms,
                "area_A2": surface_energy.area_A2,
                "gamma": surface_energy.gamma,
                "method_id": executor.method.method_id,
                "protocol_id": slab_result.protocol_id,
                "bulk_run_id": bulk_result.run_id,
                "slab_run_id": slab_result.run_id,
            }
        )

    if not rows:
        raise ValueError(f"every gamma calculation failed for bulk {bulk.bulk_id!r}")
    property_repository.write_stage("surface_energy", part_name, rows)

    if calculation_repository is not None:
        calculation_repository.write_batch(
            part_name,
            [bulk_result, *slab_results],
            method=executor.method,
            config=executor.config,
        )

    if write_ranking:
        property_repository.write_stage(
            "surface_ranking",
            part_name,
            build_surface_ranking_rows(rows, property_config=analysis),
        )

    return SurfaceEnergyRunResult(
        bulk_id=str(bulk.bulk_id),
        surfaces=surfaces,
        energies=energies,
        failures=tuple(failure_list),
    )


def build_surface_ranking_rows(
    surface_energy_rows: Sequence[dict[str, object]],
    *,
    property_config: PropertyConfig | None = None,
) -> list[dict[str, object]]:
    """Compute the minimum γ and determine the best termination within the same (bulk, Miller) space.

    Parameters
    ----------
    surface_energy_rows
        List of rows in the same format as used in the ``surface_energy`` stage.
    property_config
        Read the tolerance for equal values. If None, use the default YAML.

    Returns
    -------
    List of rows usable directly in the ``surface_ranking`` stage.

    Behavior
    --------
    The representative selection rule is defined solely in
    :func:`arcas.properties.wulff.representative_order_key`. The Wulff (L5) method uses the same
    key, so ``gamma_min_in_miller`` and the γ value assigned by Wulff to that Miller index are
    always identical.

    ``is_best_termination`` sets all ties to True. If the γ difference is within
    ``tie_tolerance_J_m2``, the values are physically indistinguishable, so selecting one as
    True depends on floating-point ordering. The representative chosen as a sort key only
    determines ``gamma_min_in_miller`` and is considered within tolerance.

    ``gamma_min_in_miller`` retains negative values as-is since it is computed directly;
    negative γ values in bulk are filtered out in the Wulff construction when
    ``wulff_ok=False``.

    Notes
    -----
    This aggregation requires all terminations of a given Miller index to be present; if only
    some are computed and saved, the ``is_best_termination`` value may change when additional
    terminations are later added. To safely handle partial runs, set ``write_ranking=False`` and
    recalculate after all terminations are complete.
    """

    tie_tolerance = (
        property_config or PropertyConfig.from_yaml()
    ).wulff.tie_tolerance_J_m2

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in surface_energy_rows:
        key = (str(row["bulk_id"]), str(row["miller"]))
        grouped.setdefault(key, []).append(row)

    def _order_key(item: dict[str, object]) -> tuple[float, int, str]:
        return representative_order_key(
            gamma=float(item["gamma"]),
            t_idx=int(item["t_idx"]),
            surface_id=str(item["surface_id"]),
        )

    output: list[dict[str, object]] = []
    for (bulk_id, miller), group in grouped.items():
        gamma_min = float(min(group, key=_order_key)["gamma"])
        for item in group:
            output.append(
                {
                    "surface_id": item["surface_id"],
                    "bulk_id": bulk_id,
                    "miller": miller,
                    "gamma_min_in_miller": gamma_min,
                    "is_best_termination": (
                        float(item["gamma"]) - gamma_min <= tie_tolerance
                    ),
                }
            )
    return output
