"""Saves calculation/run metadata and raw-force trajectories partitioned into Parquet files.

Why trajectories share this module instead of using ``trajectories.py``
-----------------------------------------------------------------------
write_batch records both the calculation and trajectory parts as a single unit because it
jointly checks the existence of both paths, writes each to a temporary file, and renames them
together; splitting the repository into two would result in states like "calculation saved but
trajectory failed," requiring an additional layer to synchronize the two repositories. StoredRun
also carries both run metadata and frames, using them both in restore_final_atoms(). Thus, the
loss of atomic consistency was deemed greater than the benefits of file separation (2026-08-06).

Revisit this choice if trajectories are partitioned by anything other than shard. For example,
the older database split them by adsorbate into ``traj_H.parquet`` and ``traj_OH.parquet``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from arcas.calculations import (
    CalculationConfig,
    CalculationMethod,
    RelaxationResult,
    SinglePointResult,
    TrajectoryFrame,
)
from arcas.storage.parquet_parts import (
    part_paths,
    validate_part_name,
    write_temp_table,
)
from arcas.structures.base import AtomicStructure

CALCULATION_SCHEMA_VERSION = 1
TRAJECTORY_SCHEMA_VERSION = 1


def _calculation_schema() -> pa.Schema:
    """Return a Parquet schema with one row per calculation."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("calculation_id", pa.string()),
            ("run_id", pa.string()),
            ("structure_id", pa.string()),
            ("task", pa.string()),
            ("purpose", pa.string()),
            ("case_id", pa.string()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("status", pa.string()),
            ("converged", pa.bool_()),
            ("n_steps", pa.int32()),
            ("n_frames", pa.int32()),
            ("natoms", pa.int32()),
            ("energy_eV", pa.float64()),
            ("fmax_eV_A", pa.float64()),
            ("raw_forces_eV_A_flat", pa.list_(pa.float64())),
            ("mobility_mask", pa.list_(pa.bool_())),
            ("profile_id", pa.string()),
            ("profile_validation_status", pa.string()),
            ("requested_batch_size", pa.int32()),
            ("actual_batch_size", pa.int32()),
            ("method_registry_sha256", pa.string()),
            ("batch_profile_sha256", pa.string()),
            ("model_artifact_id", pa.string()),
            ("model_artifact_sha256", pa.string()),
        ]
    )


def _trajectory_schema() -> pa.Schema:
    """Return a Parquet schema with one row per relaxation frame."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("calculation_id", pa.string()),
            ("run_id", pa.string()),
            ("structure_id", pa.string()),
            ("step", pa.int32()),
            ("natoms", pa.int32()),
            ("energy_eV", pa.float64()),
            ("positions_A_flat", pa.list_(pa.float64())),
            ("cell_A_flat", pa.list_(pa.float64())),
            ("raw_forces_eV_A_flat", pa.list_(pa.float64())),
        ]
    )


def _flat(values: np.ndarray) -> list[float]:
    """Convert a NumPy array to a row-major float list suitable for a PyArrow list column."""

    return np.asarray(values, dtype=float).reshape(-1).tolist()


def _calculation_row(result: SinglePointResult | RelaxationResult) -> dict[str, Any]:
    """Convert a memory result into a flat calculation row."""

    if result.calculation_id is None or result.run_id is None:
        raise ValueError(
            "persistent Calculation/Run requires structure_id and an externally "
            "assigned run_number"
        )
    if isinstance(result, SinglePointResult):
        forces = result.forces_eV_A
        mask = result.mobility_mask
        return {
            "schema_version": CALCULATION_SCHEMA_VERSION,
            "calculation_id": result.calculation_id,
            "run_id": result.run_id,
            "structure_id": result.structure_id,
            "task": result.task.value,
            "purpose": result.purpose.value,
            "case_id": result.case_id,
            "method_id": result.method_id,
            "protocol_id": result.protocol_id,
            "status": result.status.value,
            "converged": None,
            "n_steps": 0,
            "n_frames": 0,
            "natoms": result.natoms,
            "energy_eV": result.energy_eV,
            "fmax_eV_A": None,
            "raw_forces_eV_A_flat": None if forces is None else _flat(forces),
            "mobility_mask": None if mask is None else mask.tolist(),
            "profile_id": result.profile_id,
            "profile_validation_status": result.profile_validation_status,
            "requested_batch_size": result.requested_batch_size,
            "actual_batch_size": result.actual_batch_size,
            "method_registry_sha256": result.method_registry_sha256,
            "batch_profile_sha256": result.batch_profile_sha256,
            "model_artifact_id": result.model_artifact_id,
            "model_artifact_sha256": result.model_artifact_sha256,
        }
    return {
        "schema_version": CALCULATION_SCHEMA_VERSION,
        "calculation_id": result.calculation_id,
        "run_id": result.run_id,
        "structure_id": result.structure_id,
        "task": result.task.value,
        "purpose": result.purpose.value,
        "case_id": result.case_id,
        "method_id": result.method_id,
        "protocol_id": result.protocol_id,
        "status": result.status.value,
        "converged": result.converged,
        "n_steps": result.n_steps,
        "n_frames": len(result.trajectory),
        "natoms": len(result.final_atoms),
        "energy_eV": result.final_energy_eV,
        "fmax_eV_A": result.final_fmax_eV_A,
        "raw_forces_eV_A_flat": _flat(result.final_forces_eV_A),
        "mobility_mask": result.mobility_mask.tolist(),
        "profile_id": None,
        "profile_validation_status": None,
        "requested_batch_size": None,
        "actual_batch_size": None,
        "method_registry_sha256": result.method_registry_sha256,
        "batch_profile_sha256": None,
        "model_artifact_id": result.model_artifact_id,
        "model_artifact_sha256": result.model_artifact_sha256,
    }


def _trajectory_rows(result: RelaxationResult) -> list[dict[str, Any]]:
    """Convert relaxation trajectory into a flat row per frame."""

    assert result.calculation_id is not None and result.run_id is not None
    return [
        {
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "calculation_id": result.calculation_id,
            "run_id": result.run_id,
            "structure_id": result.structure_id,
            "step": frame.step,
            "natoms": len(result.final_atoms),
            "energy_eV": frame.energy_eV,
            "positions_A_flat": _flat(frame.positions_A),
            "cell_A_flat": _flat(frame.cell_A),
            "raw_forces_eV_A_flat": _flat(frame.forces_eV_A),
        }
        for frame in result.trajectory
    ]


def _part_metadata(
    *,
    part_name: str,
    method: CalculationMethod,
    config: CalculationConfig,
) -> dict[bytes, bytes]:
    """Convert a YAML snapshot into Parquet part key-value metadata."""

    return {
        b"arcas_part_name": part_name.encode("utf-8"),
        b"arcas_calculation_method_yaml": yaml.safe_dump(
            method.to_dict(), sort_keys=True, allow_unicode=True
        ).encode("utf-8"),
        b"arcas_calculation_config_yaml": yaml.safe_dump(
            config.to_dict(), sort_keys=True, allow_unicode=True
        ).encode("utf-8"),
    }


@dataclass(frozen=True, slots=True)
class StoredRun:
    """Saved run metadata, final raw force/mask and trajectory."""

    metadata: Mapping[str, Any]
    raw_forces_eV_A: np.ndarray | None
    mobility_mask: np.ndarray | None
    trajectory: tuple[TrajectoryFrame, ...]

    def restore_final_atoms(self, initial_structure: AtomicStructure):
        """Return ASE Atoms with the coordinates and cell from the last frame applied to the original input
        structure.
        """

        if not isinstance(initial_structure, AtomicStructure):
            raise TypeError("initial_structure must be an ARCAS AtomicStructure")
        expected_id = self.metadata.get("structure_id")
        if expected_id is not None and initial_structure.structure_id != expected_id:
            raise ValueError(
                f"initial structure ID mismatch: {initial_structure.structure_id!r} "
                f"!= {expected_id!r}"
            )
        if not self.trajectory:
            raise ValueError("single-point run has no relaxed final structure")
        final = self.trajectory[-1]
        atoms = initial_structure.to_atoms()
        if len(atoms) != len(final.positions_A):
            raise ValueError("initial structure atom count does not match trajectory")
        atoms.set_cell(final.cell_A, scale_atoms=False)
        atoms.set_positions(final.positions_A)
        return atoms


class CalculationRunRepository:
    """A repository for managing calculation and trajectory Parquet parts.

    ``write_batch`` does not overwrite existing parts or run IDs. Results with ``run_id=None``
    cannot be persisted, as the campaign's central registry must first assign a run number.
    """

    def __init__(self, root: str | Path, *, create: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        if self.root.exists() and not self.root.is_dir():
            raise NotADirectoryError(self.root)
        if not self.root.exists():
            if not create:
                raise FileNotFoundError(self.root)
            if not self.root.parent.is_dir():
                raise FileNotFoundError(self.root.parent)
            self.root.mkdir()
        self.calculations_dir = self.root / "calculations"
        self.trajectories_dir = self.root / "trajectories"
        if create:
            self.calculations_dir.mkdir(exist_ok=True)
            self.trajectories_dir.mkdir(exist_ok=True)
        if not self.calculations_dir.is_dir() or not self.trajectories_dir.is_dir():
            raise FileNotFoundError(
                "calculation repository requires calculations/ and trajectories/"
            )

    def calculation_parts(self) -> tuple[Path, ...]:
        return part_paths(self.calculations_dir)

    def trajectory_parts(self) -> tuple[Path, ...]:
        return part_paths(self.trajectories_dir)

    def _existing_run_ids(self) -> set[str]:
        identifiers: set[str] = set()
        for path in self.calculation_parts():
            identifiers.update(
                pq.read_table(path, columns=["run_id"]).column("run_id").to_pylist()
            )
        return identifiers

    def write_batch(
        self,
        part_name: str,
        results: Iterable[SinglePointResult | RelaxationResult],
        *,
        method: CalculationMethod,
        config: CalculationConfig,
    ) -> tuple[Path, Path | None]:
        """Record the computation results as a new calculation/trajectory part atomically."""

        validate_part_name(part_name)
        calculation_path = self.calculations_dir / f"part-{part_name}.parquet"
        trajectory_path = self.trajectories_dir / f"part-{part_name}.parquet"
        if calculation_path.exists() or trajectory_path.exists():
            raise FileExistsError(f"calculation part already exists: {part_name}")

        items = tuple(results)
        if not items:
            raise ValueError("cannot write an empty calculation batch")
        if any(item.method_id != method.method_id for item in items):
            raise ValueError("all results must match the supplied CalculationMethod")
        rows = [_calculation_row(item) for item in items]
        run_ids = [str(row["run_id"]) for row in rows]
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("calculation batch contains duplicate run IDs")
        overlap = sorted(set(run_ids).intersection(self._existing_run_ids()))
        if overlap:
            raise ValueError(f"run IDs already exist: {overlap[:5]}")

        trajectory_rows = [
            row
            for item in items
            if isinstance(item, RelaxationResult)
            for row in _trajectory_rows(item)
        ]
        metadata = _part_metadata(part_name=part_name, method=method, config=config)
        calculation_table = pa.Table.from_pylist(
            rows,
            schema=_calculation_schema().with_metadata(metadata),
        )
        trajectory_table = None
        if trajectory_rows:
            trajectory_table = pa.Table.from_pylist(
                trajectory_rows,
                schema=_trajectory_schema().with_metadata(metadata),
            )

        calculation_temp = write_temp_table(calculation_table, self.calculations_dir)
        trajectory_temp = None
        try:
            if trajectory_table is not None:
                trajectory_temp = write_temp_table(
                    trajectory_table,
                    self.trajectories_dir,
                )
            if trajectory_temp is not None:
                os.replace(trajectory_temp, trajectory_path)
                trajectory_temp = None
            os.replace(calculation_temp, calculation_path)
        except Exception:
            calculation_temp.unlink(missing_ok=True)
            if trajectory_temp is not None:
                trajectory_temp.unlink(missing_ok=True)
            # If the computation metadata is not committed, remove the orphan trajectory as
            # well.
            if not calculation_path.exists():
                trajectory_path.unlink(missing_ok=True)
            raise
        return calculation_path, trajectory_path if trajectory_rows else None

    def get(self, run_id: str) -> StoredRun:
        """Restore the metadata, raw force/mask, and trajectory for a single run ID."""

        found: list[dict[str, Any]] = []
        for path in self.calculation_parts():
            table = pq.read_table(path)
            for row in table.to_pylist():
                if row["run_id"] == run_id:
                    found.append(row)
        if not found:
            raise KeyError(f"unknown run_id {run_id!r}")
        if len(found) != 1:
            raise RuntimeError(f"duplicate persisted run_id {run_id!r}")
        row = found[0]
        natoms = int(row["natoms"])
        raw = row["raw_forces_eV_A_flat"]
        mask_values = row["mobility_mask"]
        raw_forces = (
            None if raw is None else np.asarray(raw, dtype=float).reshape(natoms, 3)
        )
        mask = (
            None
            if mask_values is None
            else np.asarray(mask_values, dtype=bool).reshape(natoms)
        )
        if raw_forces is not None:
            raw_forces.setflags(write=False)
        if mask is not None:
            mask.setflags(write=False)

        trajectory_rows: list[dict[str, Any]] = []
        for path in self.trajectory_parts():
            table = pq.read_table(path)
            trajectory_rows.extend(
                row for row in table.to_pylist() if row["run_id"] == run_id
            )
        trajectory_rows.sort(key=lambda item: int(item["step"]))
        frames = tuple(
            TrajectoryFrame(
                step=int(frame["step"]),
                energy_eV=float(frame["energy_eV"]),
                positions_A=np.asarray(frame["positions_A_flat"], dtype=float).reshape(
                    natoms, 3
                ),
                cell_A=np.asarray(frame["cell_A_flat"], dtype=float).reshape(3, 3),
                forces_eV_A=np.asarray(
                    frame["raw_forces_eV_A_flat"], dtype=float
                ).reshape(natoms, 3),
            )
            for frame in trajectory_rows
        )
        if len(frames) != int(row["n_frames"]):
            raise RuntimeError(
                f"trajectory frame count mismatch for run {run_id!r}: "
                f"metadata={row['n_frames']}, stored={len(frames)}"
            )
        return StoredRun(
            metadata=MappingProxyType(dict(row)),
            raw_forces_eV_A=raw_forces,
            mobility_mask=mask,
            trajectory=frames,
        )
