"""Stores and combines properties derived from calculations step-by-step for retrieval.

Separating the stages
---------------------
The columns of the legacy `property_stability.parquet` cannot be filled sequentially; instead, a
dependency chain exists where later steps require the aggregation of multiple previous steps.

```text
L0  Structure only                surface_id, bulk_id, miller, area_A2
L1  One bulk single point         E_bulk_per_atom_eV
L2  One single point per slab     E_slab_eV
L3  Combine L1 and L2             gamma = (E_slab - N*E_bulk_per_atom) / (2*area)
L4  Group by (bulk, miller)       gamma_min_in_miller, is_best_termination
L5  Wulff shape for one bulk      wulff_ok, gamma_hull, is_miller_on_wulff, ...
```

When repeatedly overwriting a single wide table, lost updates occur when multiple shards
simultaneously update during the processing of 2.6 million rows. Therefore, we use an
append-only dataset per stage, and join them during retrieval. Columns from uncomputed stages
result in join misses and are automatically set to ``NaN``/``null``. Only the missing stages
need to be re-executed later, filling in the missing columns, while previously computed values
are never recomputed.

```text
<property_root>/
├── surface_energy/   part-*.parquet   L1–L3       key = surface_id        (legacy gamma_all)
├── surface_ranking/   part-*.parquet   L4      key = surface_id
├── bulk_stability/   part-*.parquet   independent key = bulk_id           (legacy eah_eV_atom)
├── bulk_wulff/       part-*.parquet   L5          key = bulk_id           (legacy bulk_wulff)
└── adsorption/       part-*.parquet   independent key = configuration_id  (long format)
```

bulk_stability and adsorption are independent of the surface slab and can be performed
separately without waiting for the previous step.

Why only adsorption uses long format
------------------------------------
The legacy `property_adsorption.parquet` has 28 columns (4 adsorbate types × 7 fields), so each
additional adsorbate increases the column count by 7. Thus, data is stored in long format with
one row per configuration, and converted to wide format when needed via
:meth:`PropertyRepository.build_adsorption_table`. The remaining three stages naturally use
narrow wide formats since their column count is fixed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import pyarrow as pa

from arcas.storage.parquet_parts import part_paths, read_dataset, write_part

if TYPE_CHECKING:  # Setting type needed only at lookup time. Does not create import cycles during execution.
    from arcas.properties import PropertyConfig

PROPERTY_SCHEMA_VERSION = 2

#: stage name → subdirectory name. Use this order directly in querying/aggregation.
STAGE_NAMES = (
    "surface_energy",
    "surface_ranking",
    "bulk_stability",
    "bulk_wulff",
    "adsorption",
)

#: PBC contract for adsorption configuration. Legacy mixed clean slab TTT/adslab TTF, and ARCAS
#: retains the original DB reproduction (decided 2026-08-06). The E_ads bias from the paired
#: audit on 32 structures averaged approximately 0.049 eV.
LEGACY_MIXED_PBC = "legacy_mixed_ttf_adslab_ttt_slab"


def _surface_energy_schema() -> pa.Schema:
    """Return a schema (L1~L3) containing the surface γ and the two energies of the material."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("t_idx", pa.int32()),
            ("shift", pa.float64()),
            ("E_bulk_per_atom_eV", pa.float64()),
            ("E_slab_eV", pa.float64()),
            ("slab_natoms", pa.int32()),
            ("area_A2", pa.float64()),
            ("gamma", pa.float64()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("bulk_run_id", pa.string()),
            ("slab_run_id", pa.string()),
        ]
    )


def _surface_ranking_schema() -> pa.Schema:
    """Return a schema (L4) that ranks termination orders within the same (bulk, miller) space."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("gamma_min_in_miller", pa.float64()),
            ("is_best_termination", pa.bool_()),
        ]
    )


def _bulk_stability_schema() -> pa.Schema:
    """Return a schema that measures the stability of a bulk relative to a convex hull.

    Independent of the surface chain (L1~L5). Calculation is possible with only the bulk
    structure and corresponds to the `eah_eV_atom` column in the legacy
    `property_stability.parquet` file.
    """

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("bulk_id", pa.string()),
            ("composition", pa.string()),
            ("natoms", pa.int32()),
            ("E_total_eV", pa.float64()),
            ("E_per_atom_eV", pa.float64()),
            ("hull_energy_per_atom_eV", pa.float64()),
            ("eah_eV_atom", pa.float64()),
            # Signed difference from the existing reference hull. A negative value indicates a
            # new stable phase candidate.
            ("reference_hull_delta_eV_atom", pa.float64()),
            ("is_new_stable_phase", pa.bool_()),
            ("is_stable", pa.bool_()),
            ("is_metastable", pa.bool_()),
            ("n_reference_entries", pa.int32()),
            ("hull_reference_id", pa.string()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("run_id", pa.string()),
            # Retains DFT values for the same bulk_id in the reference table to allow
            # comparison.
            ("reference_eah_eV_atom", pa.float64()),
        ]
    )


def _bulk_wulff_schema() -> pa.Schema:
    """Return a schema (L5) containing one Wulff scalar and stable/unstable raw column.

    Column names and formats follow the legacy `bulk_wulff.parquet` exactly.
    """

    string_list = pa.list_(pa.string())
    float_list = pa.list_(pa.float64())
    # A Miller index can have multiple equal terminations, thus forming a nested list similar to
    # legacy.
    nested_int_list = pa.list_(pa.list_(pa.int64()))
    nested_float_list = pa.list_(pa.list_(pa.float64()))
    nested_string_list = pa.list_(pa.list_(pa.string()))
    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("bulk_id", pa.string()),
            ("spacegroup", pa.int64()),
            ("wulff_ok", pa.bool_()),
            ("fail_reason", pa.string()),
            # Whether any facet has γ < 0. Based solely on observed facts without inferring
            # causes.
            ("is_negative_gamma_in_bulk", pa.bool_()),
            ("n_millers", pa.int64()),
            ("n_millers_invalid", pa.int64()),
            ("n_stable", pa.int64()),
            ("gamma_min", pa.float64()),
            ("gamma_cutoff", pa.float64()),
            ("weighted_gamma", pa.float64()),
            ("wulff_volume", pa.float64()),
            ("wulff_surface_area", pa.float64()),
            ("effective_radius", pa.float64()),
            ("shape_factor", pa.float64()),
            ("anisotropy", pa.float64()),
            ("wulff_metastable_volume_ratio", pa.float64()),
            ("stable_miller", string_list),
            ("stable_gamma", float_list),
            ("stable_gamma_hull", float_list),
            ("stable_gamma_hull_neighbors", float_list),
            ("stable_area", float_list),
            ("stable_term_idx", nested_int_list),
            ("stable_shift", nested_float_list),
            ("stable_surface_id", nested_string_list),
            ("unstable_miller", string_list),
            ("unstable_gamma", float_list),
            ("unstable_gamma_hull", float_list),
            # The value is equal to ``unstable_gamma_hull`` (omitting absent facets does not
            # change the polyhedron). Although it is an identity, leaving the space allows the
            # stage reader to discover this fact on its own; thus, it is filled in. Legacy v5
            # had 30 lines; we now have 31 lines (2026-08-10).
            ("unstable_gamma_hull_neighbors", float_list),
            ("unstable_term_idx", nested_int_list),
            ("unstable_shift", nested_float_list),
            ("unstable_surface_id", nested_string_list),
            ("method_id", pa.string()),
        ]
    )


def _adsorption_schema() -> pa.Schema:
    """Return a long schema where each row represents one adsorption configuration."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("adsorbate_id", pa.string()),
            ("adsorbate_smiles", pa.string()),
            ("configuration_id", pa.string()),
            ("source", pa.string()),
            ("config_index", pa.int32()),
            ("E_adslab_eV", pa.float64()),
            ("E_slab_eV", pa.float64()),
            ("E_adsorbate_ref_eV", pa.float64()),
            ("E_ads_eV", pa.float64()),
            ("converged", pa.bool_()),
            ("primary_anomaly_code", pa.int16()),
            ("detected_anomaly_codes", pa.list_(pa.int16())),
            ("is_best", pa.bool_()),
            ("soap_fallback_without_dedup", pa.bool_()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("run_id", pa.string()),
            ("adsorbate_reference_set_id", pa.string()),
            # It retains the fact that the results combine legacy clean slab TTT and adslab TTF
            # configurations.
            ("pbc_convention", pa.string()),
        ]
    )


_STAGE_SCHEMAS = {
    "surface_energy": _surface_energy_schema,
    "surface_ranking": _surface_ranking_schema,
    "bulk_stability": _bulk_stability_schema,
    "bulk_wulff": _bulk_wulff_schema,
    "adsorption": _adsorption_schema,
}

#: Stage-wise primary key. Used for joining with `missing_stages`.
_STAGE_KEYS = {
    "surface_energy": "surface_id",
    "surface_ranking": "surface_id",
    "bulk_stability": "bulk_id",
    "bulk_wulff": "bulk_id",
    "adsorption": "configuration_id",
}


@dataclass(frozen=True, slots=True)
class StageCoverage:
    """A summary of how full a stage is."""

    stage: str
    n_rows: int
    n_keys: int
    n_parts: int


class PropertyRepository:
    """A stage dataset manager for material properties that combines datasets and identifies missing
    components.

    Parameters
    ----------
    root
        Top-level directory containing the property dataset.
    create
        If True, creates directories for missing sub-stages. Default is False.

    Notes
    -----
    This class performs no calculations; it merely stores and retrieves values received from the
    workflow layer, returning the corresponding stage upon query.
    """

    def __init__(self, root: str | Path, *, create: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            for stage in STAGE_NAMES:
                (self.root / stage).mkdir(exist_ok=True)
        if not self.root.is_dir():
            raise FileNotFoundError(f"property root does not exist: {self.root}")

    # Path

    def stage_dir(self, stage: str) -> Path:
        """Return the path to the subdirectory corresponding to the stage name."""

        if stage not in _STAGE_SCHEMAS:
            raise ValueError(f"unknown property stage: {stage!r}")
        return self.root / stage

    def stage_parts(self, stage: str) -> tuple[Path, ...]:
        """Return a list of ``part-*.parquet`` files within stage."""

        return part_paths(self.stage_dir(stage))

    # Write

    def write_stage(
        self,
        stage: str,
        part_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        metadata: Mapping[bytes, bytes] | None = None,
    ) -> Path:
        """Add a new part atomically to a stage.

        Parameters
        ----------
        stage
            One of: 'surface_energy', 'surface_ranking', 'bulk_wulff', 'adsorption'
        part_name
            The name portion of ``part-<name>.parquet``. Raises an error if a name with the same
            value already exists.
        rows
            List of dictionaries containing columns from the stage schema.
        metadata
            Record of execution settings provided by the workflow. storage does not interpret
            physical meaning but keeps related data and settings together in the same part to
            prevent separate commits of data and configuration.

        Returns
        -------
        Path to the recorded part file.
        """

        schema = _STAGE_SCHEMAS[stage]() if stage in _STAGE_SCHEMAS else None
        if schema is None:
            raise ValueError(f"unknown property stage: {stage!r}")
        if not rows:
            raise ValueError(f"cannot write an empty {stage} part")
        directory = self.stage_dir(stage)
        directory.mkdir(parents=True, exist_ok=True)

        prepared = [
            {
                **{name: None for name in schema.names},
                "schema_version": PROPERTY_SCHEMA_VERSION,
                **dict(row),
            }
            for row in rows
        ]
        unexpected = set(prepared[0]) - set(schema.names)
        if unexpected:
            raise ValueError(f"unknown {stage} columns: {sorted(unexpected)}")
        key = _STAGE_KEYS[stage]
        keys = [row[key] for row in prepared]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{stage} part contains duplicate {key} values")

        table = pa.Table.from_pylist(prepared, schema=schema.with_metadata(metadata))
        return write_part(table, directory, part_name)

    # Read

    def read_stage(self, stage: str) -> pa.Table:
        """Merge stages to read data. Retrieve individual execution metadata from each part.

        Arrow concat appends the metadata of the first part to the final result, so it must be
        removed. A concatenated table with parts of different scales should not appear as if it
        has been evaluated at the scale of the first part.
        """

        schema = _STAGE_SCHEMAS[stage]() if stage in _STAGE_SCHEMAS else None
        if schema is None:
            raise ValueError(f"unknown property stage: {stage!r}")
        return read_dataset(
            self.stage_dir(stage), schema=schema
        ).replace_schema_metadata(None)

    def coverage(self) -> dict[str, StageCoverage]:
        """Summarize the number of rows per stage, the number of unique keys, and the number of parts."""

        summary: dict[str, StageCoverage] = {}
        for stage in STAGE_NAMES:
            table = self.read_stage(stage)
            key = _STAGE_KEYS[stage]
            n_keys = len(set(table.column(key).to_pylist())) if table.num_rows else 0
            summary[stage] = StageCoverage(
                stage=stage,
                n_rows=table.num_rows,
                n_keys=n_keys,
                n_parts=len(self.stage_parts(stage)),
            )
        return summary

    def missing_stages(self) -> dict[str, int]:
        """Count the number of keys present in surface_energy but absent in each stage.

        Returns
        -------
        Number of keys that have not yet been computed, such as `{"surface_ranking": 12034,
        "bulk_wulff": 340}`. Stages with a value of 0 are not included. Only re-run the stages
        listed here; previously computed results are not re-calculated.
        """

        base = self.read_stage("surface_energy")
        if base.num_rows == 0:
            return {}
        surface_ids = set(base.column("surface_id").to_pylist())
        bulk_ids = set(base.column("bulk_id").to_pylist())

        missing: dict[str, int] = {}
        ranking = self.read_stage("surface_ranking")
        done = (
            set(ranking.column("surface_id").to_pylist()) if ranking.num_rows else set()
        )
        if remaining := len(surface_ids - done):
            missing["surface_ranking"] = remaining

        stability = self.read_stage("bulk_stability")
        done = (
            set(stability.column("bulk_id").to_pylist())
            if stability.num_rows
            else set()
        )
        if remaining := len(bulk_ids - done):
            missing["bulk_stability"] = remaining

        wulff = self.read_stage("bulk_wulff")
        done = set(wulff.column("bulk_id").to_pylist()) if wulff.num_rows else set()
        if remaining := len(bulk_ids - done):
            missing["bulk_wulff"] = remaining
        return missing

    def known_surface_ids(self) -> frozenset[str]:
        """Return the set of surface_id whose γ has already been computed."""

        table = self.read_stage("surface_energy")
        if table.num_rows == 0:
            return frozenset()
        return frozenset(table.column("surface_id").to_pylist())

    def missing_gamma(self, surface_ids: Iterable[str]) -> tuple[str, ...]:
        """Sort and return the requested surface by adding missing γ values.

        Used to report what is missing rather than guiding the user to "go compute".
        """

        known = self.known_surface_ids()
        return tuple(sorted(set(surface_ids) - known))

    # Merge

    def _wulff_by_miller_table(self) -> pa.Table:
        """Parse the Miller list column of ``bulk_wulff`` (bulk_id, miller) one row at a time.

        Behavior
        --------
        ``bulk_wulff`` has one bulk per row with Miller indices listed in a list column.
        ``surface_energy`` has one surface per row, so it must be flattened by Miller indices to
        join. The flattening rule itself is defined only in
        :func:`arcas.properties.flatten_by_miller`, and here we only convert the result into a
        table format.

        When Bulk has wulff_ok=False and the Miller list is empty, no rows are generated,
        resulting in null values in a left join, which naturally separates "a Wulff was
        constructed but this facet does not exist" from "no Wulff was constructed at all".
        """

        from arcas.properties import flatten_by_miller

        table = self.read_stage("bulk_wulff")
        bulk_ids: list[str] = []
        millers: list[str] = []
        on_wulff: list[bool] = []
        hulls: list[float] = []
        neighbors: list[float | None] = []
        areas: list[float] = []
        for row in table.to_pylist():
            for miller, values in flatten_by_miller(row).items():
                bulk_ids.append(str(row["bulk_id"]))
                millers.append(miller)
                on_wulff.append(bool(values["is_miller_on_wulff"]))
                hulls.append(values["gamma_hull_in_miller"])
                neighbors.append(values["gamma_hull_neighbors_in_miller"])
                areas.append(values["wulff_area_ratio_in_miller"])
        return pa.table(
            {
                "bulk_id": pa.array(bulk_ids, type=pa.string()),
                "miller": pa.array(millers, type=pa.string()),
                "is_miller_on_wulff": pa.array(on_wulff, type=pa.bool_()),
                "gamma_hull_in_miller": pa.array(hulls, type=pa.float64()),
                "gamma_hull_neighbors_in_miller": pa.array(
                    neighbors, type=pa.float64()
                ),
                "wulff_area_ratio_in_miller": pa.array(areas, type=pa.float64()),
            }
        )

    def build_stability_table(
        self,
        *,
        property_config: "PropertyConfig | None" = None,
    ) -> pa.Table:
        """Join the stage with the legacy ``property_stability`` dataset using a left join to combine the
        data into a unified format.

        Parameters
        ----------
        property_config
            Read the tolerance to be used for judging whether a surface is on Wulff. If None,
            uses the default from YAML.

        Behavior
        --------
        The reference is ``surface_energy``; columns of uncomputed stages result in join misses
        and remain as ``null`` (floating-point values are read as ``NaN`` during query). This is
        an advantage of stage-separated storage since no separate filling logic is required.

        ``eah_eV_atom`` is produced in the ``bulk_stability`` stage, which is filled by
        :func:`arcas.workflows.energy_above_hull_run.run_energy_above_hull`.

        Three measures of distance from the hull
        ----------------------------------------
        ```text
        gah_termination   Penalty relative to the best termination at this orientation (≥ 0)
        gah_miller        Reduction in γ needed to expose this orientation on the Wulff shape (≥ 0)
        gamma_above_hull  Sum of both penalties. Zero for a favored termination on the Wulff shape.
        ```

        The three values are stored exactly as-is, without any tolerance; tolerance is only used
        when evaluating ``is_surface_on_wulff``, so recalculating the original values is
        unnecessary even if the reference later changes.

        gah_termination is computed without Wulff construction and thus is filled even in Bulk
        with wulff_ok=False. The remaining two values and Wulff-derived columns become null.

        Dependencies
        ------------
        This method does not define the physical quantities directly; the definition of the
        three values is solely defined in :func:`arcas.properties.surface_hull_distances`, where
        it is only called here.
        """

        from arcas.properties import (
            PropertyConfig,
            is_surface_on_wulff,
            surface_hull_distances,
        )

        base = self.read_stage("surface_energy")
        if base.num_rows == 0:
            return base

        ranking = self.read_stage("surface_ranking").drop_columns(
            ["schema_version", "bulk_id", "miller"]
        )
        joined = base.join(ranking, keys="surface_id", join_type="left outer")

        stability = self.read_stage("bulk_stability").select(
            ["bulk_id", "eah_eV_atom", "is_stable", "is_metastable"]
        )
        joined = joined.join(stability, keys="bulk_id", join_type="left outer")

        wulff = self.read_stage("bulk_wulff").select(
            [
                "bulk_id",
                "wulff_ok",
                "fail_reason",
                "is_negative_gamma_in_bulk",
                "gamma_min",
                "gamma_cutoff",
                "weighted_gamma",
            ]
        )
        joined = joined.join(wulff, keys="bulk_id", join_type="left outer")
        joined = joined.join(
            self._wulff_by_miller_table(),
            keys=["bulk_id", "miller"],
            join_type="left outer",
        )

        gamma = joined.column("gamma").to_numpy(zero_copy_only=False).astype(float)
        gamma_min = (
            joined.column("gamma_min_in_miller")
            .to_numpy(zero_copy_only=False)
            .astype(float)
        )
        neighbors = (
            joined.column("gamma_hull_neighbors_in_miller")
            .to_numpy(zero_copy_only=False)
            .astype(float)
        )
        termination, miller_term, above_hull = surface_hull_distances(
            gamma=gamma,
            gamma_min_in_miller=gamma_min,
            gamma_hull_neighbors=neighbors,
        )
        tolerance = (
            property_config or PropertyConfig.from_yaml()
        ).wulff.on_wulff_tolerance_J_m2
        joined = joined.append_column(
            "gah_termination", pa.array(termination, type=pa.float64())
        )
        joined = joined.append_column(
            "gah_miller", pa.array(miller_term, type=pa.float64())
        )
        joined = joined.append_column(
            "gamma_above_hull", pa.array(above_hull, type=pa.float64())
        )
        joined = joined.append_column(
            "is_surface_on_wulff",
            pa.array(
                is_surface_on_wulff(above_hull, tolerance=tolerance),
                type=pa.bool_(),
            ),
        )
        return joined.sort_by([("bulk_id", "ascending"), ("surface_id", "ascending")])

    def build_adsorption_table(
        self,
        adsorbates: Sequence[str] | None = None,
    ) -> pa.Table:
        """Convert a long adsorption dataset into legacy ``property_adsorption`` wide format.

        Parameters
        ----------
        adsorbates
            Order of adsorbate names to be unfolded along the column. If None, uses
            lexicographic order of stored adsorbate_id.

        Returns
        -------
        One row corresponds to a surface, and each adsorbate species is assigned to a row.
        Table with 7 columns: ``E_ads_best_<X>``, ``E_ads_<X>``, ``converged_<X>``,
        ``anomaly_<X>``, ``n_valid_<X>``, ``is_best_<X>``, ``source_<X>``

        Notes
        -----
        The storage format is long; this function is a convenience converter for lookup. The
        adsorbate can extend, but the stored schema remains unchanged.
        """

        table = self.read_stage("adsorption")
        if table.num_rows == 0:
            return table

        rows = table.to_pylist()
        labels = (
            tuple(adsorbates)
            if adsorbates is not None
            else tuple(sorted({str(row["adsorbate_id"]) for row in rows}))
        )

        surfaces: dict[str, dict[str, Any]] = {}
        for row in rows:
            surface_id = str(row["surface_id"])
            record = surfaces.setdefault(
                surface_id,
                {
                    "surface_id": surface_id,
                    "bulk_id": row["bulk_id"],
                    "miller": row["miller"],
                },
            )
            label = str(row["adsorbate_id"])
            if label not in labels:
                continue
            record.setdefault(f"_rows_{label}", []).append(row)

        output: list[dict[str, Any]] = []
        for surface_id in sorted(surfaces):
            record = surfaces[surface_id]
            flat: dict[str, Any] = {
                "surface_id": record["surface_id"],
                "bulk_id": record["bulk_id"],
                "miller": record["miller"],
            }
            for label in labels:
                group = sorted(
                    record.get(f"_rows_{label}", []),
                    key=lambda item: (str(item["source"]), int(item["config_index"])),
                )
                energies = [float(item["E_ads_eV"]) for item in group]
                anomalies = [int(item["primary_anomaly_code"]) for item in group]
                best = [item for item in group if bool(item["is_best"])]
                flat[f"E_ads_best_{label}"] = (
                    float(best[0]["E_ads_eV"]) if best else math.nan
                )
                flat[f"E_ads_{label}"] = energies
                flat[f"converged_{label}"] = [
                    int(bool(item["converged"])) for item in group
                ]
                flat[f"anomaly_{label}"] = anomalies
                flat[f"n_valid_{label}"] = float(
                    sum(1 for code in anomalies if code == 0)
                )
                flat[f"is_best_{label}"] = [bool(item["is_best"]) for item in group]
                flat[f"source_{label}"] = [str(item["source"]) for item in group]
            output.append(flat)
        return pa.Table.from_pylist(output)

    # legacy export

    def export_gamma_all(self, path: str | Path) -> Path:
        """Export the surface_energy stage like the legacy gamma_all.parquet."""

        table = self.read_stage("surface_energy")
        return self._write_export(table, path)

    def export_bulk_wulff(self, path: str | Path) -> Path:
        """Export the ``bulk_wulff`` stage like the legacy ``bulk_wulff.parquet``."""

        return self._write_export(self.read_stage("bulk_wulff"), path)

    def export_stability(self, path: str | Path) -> Path:
        """Return a combined stability table in the same format as the legacy
        ``property_stability.parquet``.
        """

        return self._write_export(self.build_stability_table(), path)

    def export_adsorption(
        self,
        path: str | Path,
        adsorbates: Sequence[str] | None = None,
    ) -> Path:
        """Export the wide conversion results in the same format as legacy ``property_adsorption.parquet``."""

        return self._write_export(self.build_adsorption_table(adsorbates), path)

    @staticmethod
    def _write_export(table: pa.Table, path: str | Path) -> Path:
        """Record a single file atomistically. Unlike a dataset part, it can be overwritten."""

        import pyarrow.parquet as pq

        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        pq.write_table(table, temporary, compression="snappy")
        temporary.replace(target)
        return target
