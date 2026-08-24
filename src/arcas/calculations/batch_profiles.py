"""원자 수에 맞는 GPU batch 또는 worker 개수를 정확한 profile로 조회한다.

이 모듈은 batch 분할 정책만 담는다. ``CalculationTask``/``CalculationPurpose`` 는 패키지
전체가 쓰는 어휘라 :mod:`arcas.calculations.calculation_identifiers` 에 있다.
"""

from __future__ import annotations

import sysconfig
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from arcas.calculations.calculation_identifiers import CalculationTask
from arcas.config import file_sha256, load_yaml_mapping


def default_execution_profile_path() -> Path:
    """개발 저장소 또는 wheel data의 기본 execution lookup 경로를 반환한다."""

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
    """원자 수 상한과 해당 구간에서 사용할 양의 정수값 하나."""

    max_natoms_inclusive: int | None
    value: int

    def __post_init__(self) -> None:
        if self.max_natoms_inclusive is not None and self.max_natoms_inclusive < 1:
            raise ValueError("max_natoms_inclusive must be positive or null")
        if self.value < 1:
            raise ValueError("batch/worker value must be positive")


@dataclass(frozen=True, slots=True)
class ExecutionBatchProfile:
    """GPU·method·task 조합 하나의 원자수 lookup table."""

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
        if any(
            bucket.max_natoms_inclusive is None for bucket in self.buckets[:-1]
        ):
            raise ValueError("only the final profile bucket may have a null bound")

    def value_for(self, natoms: int) -> int:
        """양의 원자 수가 속한 첫 구간의 batch/worker 값을 반환한다."""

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
        """입력 순서를 보존한 grouping에 사용할 0-based bucket index를 반환한다."""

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
    """lookup YAML을 한 번 읽고 exact-match profile만 반환한다.

    GPU, model, modal, FlashTP, method와 task 중 하나라도 다르면 비슷한 표를 대신
    고르지 않습니다. relaxation은 MPS 여부도 정확히 일치해야 합니다.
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
        if not isinstance(policy, dict) or policy.get("allow_implicit_fallback") is not False:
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
                # zero(SevenNet-0)처럼 hardware 기본 모델이 아닌 profile은 자기 모델을
                # 명시한다. 없으면 hardware 기본값을 쓴다.
                model_artifact_id=str(
                    raw.get("model_artifact_id", hardware["model_artifact_id"])
                ),
                # method 마다 modal 이 다를 수 있다(예: mpa method -> mpa modal).
                # 여기서 null은 mps_enabled의 null("모름")과 달리 "단일-모달 모델"이라는
                # 확정값이므로 str()로 감싸 "None" 문자열로 바꾸면 안 된다 (HEC 계획서
                # 결정 14-④). profile이 명시하면 그 값을, 없으면 hardware 기본값을 쓴다.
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
                raise ValueError(f"duplicate execution profile_id: {profile.profile_id}")
            parsed[profile.profile_id] = profile
        return parsed

    @property
    def ids(self) -> tuple[str, ...]:
        """등록 profile ID를 오름차순으로 반환한다."""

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
        """모든 실행 조건이 정확히 같은 유일한 profile을 반환한다."""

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
