"""Determines the exact number of GPU batches or workers matching the atomic count through accurate
profiling.

This module contains only the batch partitioning policy. The terms ``CalculationTask`` and
``CalculationPurpose`` are part of the vocabulary used across the package and are defined in
:mod:`arcas.calculations.calculation_identifiers`.
"""

from __future__ import annotations

import sysconfig
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from arcas.calculations.calculation_identifiers import CalculationTask
from arcas.config import file_sha256, load_yaml_mapping


def default_execution_profile_path() -> Path:
    """Return the default execution lookup path for development repositories or wheel data."""

    project_path = (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "lookups"
        / "execution_batch_profiles.yaml"
    )
    if project_path.is_file():
        return project_path
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "arcas"
        / "assets"
        / "lookups"
        / "execution_batch_profiles.yaml"
    )


@dataclass(frozen=True, slots=True)
class BatchBucket:
    """Atomic number upper limit and a positive integer value for the interval."""

    max_natoms_inclusive: int | None
    value: int

    def __post_init__(self) -> None:
        if self.max_natoms_inclusive is not None and self.max_natoms_inclusive < 1:
            raise ValueError("max_natoms_inclusive must be positive or null")
        if self.value < 1:
            raise ValueError("batch/worker value must be positive")


@dataclass(frozen=True, slots=True)
class ExecutionBatchProfile:
    """GPU-method-task combination's atomic number lookup table."""

    profile_id: str
    gpu_profile_id: str
    gpu_name: str
    nominal_vram_GB: int
    model_artifact_id: str
    modal: str | None
    flash_tp_enabled: bool
    method_id: str
    task: CalculationTask
    execution_unit: str
    validation_status: str
    provenance: str
    mps_enabled: bool | None
    buckets: tuple[BatchBucket, ...]

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("profile_id cannot be empty")
        if not self.buckets:
            raise ValueError("execution profile requires at least one bucket")
        finite = [
            bucket.max_natoms_inclusive
            for bucket in self.buckets
            if bucket.max_natoms_inclusive is not None
        ]
        if finite != sorted(finite) or len(set(finite)) != len(finite):
            raise ValueError("profile bucket upper bounds must be unique and ascending")
        if self.buckets[-1].max_natoms_inclusive is not None:
            raise ValueError("profile final bucket must have a null upper bound")
        if any(bucket.max_natoms_inclusive is None for bucket in self.buckets[:-1]):
            raise ValueError("only the final profile bucket may have a null bound")

    def value_for(self, natoms: int) -> int:
        """Return the batch/worker value of the first interval containing positive atom count."""

        if not isinstance(natoms, int) or isinstance(natoms, bool) or natoms < 1:
            raise ValueError("natoms must be a positive integer")
        for bucket in self.buckets:
            if (
                bucket.max_natoms_inclusive is None
                or natoms <= bucket.max_natoms_inclusive
            ):
                return bucket.value
        raise AssertionError("validated execution profile has no tail bucket")

    def bucket_index_for(self, natoms: int) -> int:
        """Return a 0-based bucket index to be used with grouping while preserving input order."""

        if not isinstance(natoms, int) or isinstance(natoms, bool) or natoms < 1:
            raise ValueError("natoms must be a positive integer")
        for index, bucket in enumerate(self.buckets):
            if (
                bucket.max_natoms_inclusive is None
                or natoms <= bucket.max_natoms_inclusive
            ):
                return index
        raise AssertionError("validated execution profile has no tail bucket")


class ExecutionBatchProfileRegistry:
    """Returns an exact-match profile by reading a YAML file once.

    If any of GPU, model, modal, FlashTP, method, or task differs, it will not select a similar
    table instead. Relaxation must also match exactly whether MPS is applied.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            default_execution_profile_path()
            if path is None
            else Path(path).expanduser().resolve()
        )
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.source_sha256 = file_sha256(self.path)
        self._profiles = MappingProxyType(self._load())

    def _load(self) -> dict[str, ExecutionBatchProfile]:
        document = load_yaml_mapping(self.path)
        if document.get("schema_version") != 1:
            raise ValueError(
                "unsupported execution profile schema_version: "
                f"{document.get('schema_version')!r}"
            )
        hardware = document.get("hardware")
        raw_profiles = document.get("profiles")
        if not isinstance(hardware, dict):
            raise ValueError("execution profile YAML requires hardware mapping")
        if not isinstance(raw_profiles, list) or not raw_profiles:
            raise ValueError("execution profile YAML requires non-empty profiles list")
        policy = document.get("selection_policy")
        if (
            not isinstance(policy, dict)
            or policy.get("allow_implicit_fallback") is not False
        ):
            raise ValueError("execution profile YAML must disable implicit fallback")

        parsed: dict[str, ExecutionBatchProfile] = {}
        for raw in raw_profiles:
            if not isinstance(raw, dict):
                raise ValueError("each execution profile must be a mapping")
            raw_buckets = raw.get("buckets")
            if not isinstance(raw_buckets, list) or not raw_buckets:
                raise ValueError("each execution profile requires buckets")
            buckets = tuple(
                BatchBucket(
                    max_natoms_inclusive=(
                        None
                        if item["max_natoms_inclusive"] is None
                        else int(item["max_natoms_inclusive"])
                    ),
                    value=int(item["value"]),
                )
                for item in raw_buckets
            )
            profile = ExecutionBatchProfile(
                profile_id=str(raw["profile_id"]),
                gpu_profile_id=str(hardware["gpu_profile_id"]),
                gpu_name=str(hardware["gpu_name"]),
                nominal_vram_GB=int(hardware["nominal_vram_GB"]),
                # A profile may override the default model for this device.
                model_artifact_id=str(
                    raw.get("model_artifact_id", hardware["model_artifact_id"])
                ),
                # An explicit null selects a single-modality model. An omitted
                # key inherits the default modality for this hardware profile.
                modal=(
                    None
                    if ("modal" in raw and raw["modal"] is None)
                    else str(raw.get("modal", hardware["modal"]))
                ),
                flash_tp_enabled=bool(hardware["flash_tp_enabled"]),
                method_id=str(raw["method_id"]),
                task=CalculationTask(str(raw["task"])),
                execution_unit=str(raw["execution_unit"]),
                validation_status=str(raw["validation_status"]),
                provenance=str(raw["provenance"]),
                mps_enabled=raw.get("mps_enabled"),
                buckets=buckets,
            )
            if profile.profile_id in parsed:
                raise ValueError(
                    f"duplicate execution profile_id: {profile.profile_id}"
                )
            parsed[profile.profile_id] = profile
        return parsed

    @property
    def ids(self) -> tuple[str, ...]:
        """Return the profile ID in ascending order."""

        return tuple(sorted(self._profiles))

    def resolve(
        self,
        *,
        gpu_profile_id: str,
        model_artifact_id: str,
        modal: str | None,
        flash_tp_enabled: bool,
        method_id: str,
        task: CalculationTask | str,
        mps_enabled: bool | None = None,
    ) -> ExecutionBatchProfile:
        """Return a unique profile for all exactly identical execution conditions."""

        requested_task = CalculationTask(task)
        matches = []
        for profile in self._profiles.values():
            common_match = (
                profile.gpu_profile_id == gpu_profile_id
                and profile.model_artifact_id == model_artifact_id
                and profile.modal == modal
                and profile.flash_tp_enabled is bool(flash_tp_enabled)
                and profile.method_id == method_id
                and profile.task is requested_task
            )
            if not common_match:
                continue
            if (
                requested_task is CalculationTask.RELAXATION
                and profile.mps_enabled is not mps_enabled
            ):
                continue
            matches.append(profile)
        if not matches:
            raise KeyError(
                "no exact execution profile for "
                f"gpu={gpu_profile_id!r}, model={model_artifact_id!r}, "
                f"modal={modal!r}, flash={bool(flash_tp_enabled)!r}, "
                f"method={method_id!r}, task={requested_task.value!r}, "
                f"mps={mps_enabled!r}"
            )
        if len(matches) != 1:
            raise ValueError(
                "execution profile lookup is ambiguous: "
                f"{[profile.profile_id for profile in matches]}"
            )
        return matches[0]
