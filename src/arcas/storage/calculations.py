"""Calculation/Run metadata와 raw-force trajectory를 partitioned Parquet로 저장한다."""

from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from arcas.calculators import CalculationMethod
from arcas.simulations import (
    RelaxationResult,
    SimulationConfig,
    SinglePointResult,
    TrajectoryFrame,
)
from arcas.structures.base import AtomicStructure


CALCULATION_SCHEMA_VERSION = 1
TRAJECTORY_SCHEMA_VERSION = 1
_PART_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _calculation_schema() -> pa.Schema:
    """Calculation 하나당 한 row인 고정 Parquet schema를 반환한다."""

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
    """Relaxation frame 하나당 한 row인 Parquet schema를 반환한다."""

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
    """NumPy 배열을 PyArrow list column용 row-major float list로 만든다."""

    return np.asarray(values, dtype=float).reshape(-1).tolist()


def _calculation_row(result: SinglePointResult | RelaxationResult) -> dict[str, Any]:
    """메모리 결과 하나를 flat calculation row로 변환한다."""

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
    """Relaxation trajectory를 frame별 flat row로 변환한다."""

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
    config: SimulationConfig,
) -> dict[bytes, bytes]:
    """YAML snapshot을 Parquet part의 key-value metadata로 만든다."""

    return {
        b"arcas_part_name": part_name.encode("utf-8"),
        b"arcas_calculation_method_yaml": yaml.safe_dump(
            method.to_dict(), sort_keys=True, allow_unicode=True
        ).encode("utf-8"),
        b"arcas_simulation_config_yaml": yaml.safe_dump(
            config.to_dict(), sort_keys=True, allow_unicode=True
        ).encode("utf-8"),
    }


def _write_temp_table(table: pa.Table, directory: Path) -> Path:
    """목표 directory 안에 임시 Parquet를 쓰고 다시 읽어 schema/row 수를 검증한다."""

    handle = tempfile.NamedTemporaryFile(
        prefix=".arcas-",
        suffix=".parquet.tmp",
        dir=directory,
        delete=False,
    )
    path = Path(handle.name)
    handle.close()
    try:
        pq.write_table(table, path, compression="snappy")
        checked = pq.read_table(path)
        if checked.schema.remove_metadata() != table.schema.remove_metadata():
            raise RuntimeError("temporary Parquet schema changed during round trip")
        if checked.num_rows != table.num_rows:
            raise RuntimeError("temporary Parquet row count changed during round trip")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


@dataclass(frozen=True, slots=True)
class StoredRun:
    """저장된 run metadata, 최종 raw force/mask와 trajectory."""

    metadata: Mapping[str, Any]
    raw_forces_eV_A: np.ndarray | None
    mobility_mask: np.ndarray | None
    trajectory: tuple[TrajectoryFrame, ...]

    def restore_final_atoms(self, initial_structure: AtomicStructure):
        """원본 입력 구조에 마지막 frame의 좌표/cell을 적용한 ASE Atoms를 반환한다."""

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
    """Calculation과 trajectory Parquet part를 함께 관리하는 repository.

    ``write_batch``는 기존 part나 run ID를 덮어쓰지 않습니다. 메모리 시험처럼
    ``run_id=None``인 결과는 영속 저장할 수 없으며, campaign의 중앙 registry가 먼저
    run 번호를 할당해야 합니다.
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
        return tuple(sorted(self.calculations_dir.glob("part-*.parquet")))

    def trajectory_parts(self) -> tuple[Path, ...]:
        return tuple(sorted(self.trajectories_dir.glob("part-*.parquet")))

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
        config: SimulationConfig,
    ) -> tuple[Path, Path | None]:
        """계산 결과 묶음을 새 calculation/trajectory part로 원자적으로 기록한다."""

        if not _PART_NAME.fullmatch(part_name):
            raise ValueError("part_name contains unsupported filename characters")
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

        calculation_temp = _write_temp_table(calculation_table, self.calculations_dir)
        trajectory_temp = None
        try:
            if trajectory_table is not None:
                trajectory_temp = _write_temp_table(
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
            # 계산 metadata가 commit되지 않았다면 orphan trajectory도 제거합니다.
            if not calculation_path.exists():
                trajectory_path.unlink(missing_ok=True)
            raise
        return calculation_path, trajectory_path if trajectory_rows else None

    def get(self, run_id: str) -> StoredRun:
        """run ID 하나의 metadata, raw force/mask와 trajectory를 복원한다."""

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
            None
            if raw is None
            else np.asarray(raw, dtype=float).reshape(natoms, 3)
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
