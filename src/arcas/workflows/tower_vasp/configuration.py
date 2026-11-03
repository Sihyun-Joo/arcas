"""Tower VASP가 실행 시작 시 한 번 읽는 immutable configuration."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.calculations.batch_profiles import ExecutionBatchProfileRegistry
from arcas.calculations.calculation_config import CalculationConfig
from arcas.calculations.registry import CalculationMethod, CalculationMethodRegistry
from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
from arcas.config import (
    config_root,
    default_config_path,
    file_sha256,
    load_yaml_mapping,
)

_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _immutable_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    """중첩 mapping/list까지 MappingProxyType/tuple로 고정한다."""

    frozen: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Mapping):
            frozen[str(key)] = _immutable_mapping(value)
        elif isinstance(value, list):
            frozen[str(key)] = tuple(
                _immutable_mapping(item) if isinstance(item, Mapping) else item
                for item in value
            )
        else:
            frozen[str(key)] = value
    return MappingProxyType(frozen)


def _plain_value(value: Any) -> Any:
    """immutable nested 값의 독립 YAML/manifest용 복사본을 만든다."""

    if isinstance(value, Mapping):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _pbc_tuple(value: Any, name: str) -> tuple[bool, bool, bool]:
    """YAML PBC list를 정확한 bool 3-tuple로 검사한다."""

    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three booleans")
    if any(not isinstance(item, bool) for item in value):
        raise TypeError(f"{name} must contain booleans")
    return tuple(value)  # type: ignore[return-value]


def _optional_axis_limits(
    value: Any,
    name: str,
) -> tuple[float, float] | None:
    """YAML의 선택적 parity 공통축 범위를 유한한 ``(minimum, maximum)``으로 고정한다."""

    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be null or contain [minimum, maximum]")
    if any(isinstance(item, bool) for item in value):
        raise TypeError(f"{name} values must be numbers, not booleans")
    lower, upper = (float(item) for item in value)
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError(f"{name} requires finite minimum < maximum")
    return lower, upper


def _axis_limit_variants(
    value: Any,
    name: str,
) -> tuple[tuple[float, float] | None, ...]:
    """YAML의 ``[null, [min, max]]``를 중복 없는 immutable 축 variant로 고정한다."""

    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must contain one or more axis variants")
    variants = tuple(
        _optional_axis_limits(item, f"{name}[{index}]")
        for index, item in enumerate(value)
    )
    if len(variants) != len(set(variants)):
        raise ValueError(f"{name} contains duplicate axis variants")
    return variants


def walltime_seconds(value: str) -> int:
    """scheduler walltime ``HH:MM:SS``를 관계 검사용 초로 바꾼다 (PBS·Slurm 공통 표기)."""

    parts = str(value).split(":")
    if len(parts) != 3:
        raise ValueError(f"walltime must use HH:MM:SS: {value!r}")
    try:
        hours, minutes, seconds = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"walltime contains non-integer fields: {value!r}") from exc
    if hours < 0 or minutes not in range(60) or seconds not in range(60):
        raise ValueError(f"invalid walltime: {value!r}")
    total = hours * 3600 + minutes * 60 + seconds
    if total <= 0:
        raise ValueError("walltime must be positive")
    return total


@dataclass(frozen=True, slots=True)
class EnergyForceReportConfig:
    """Parity plot의 재현 가능한 표현 설정.

    이 값들은 물리량 계산에는 관여하지 않고 figure 크기·DPI·점 표현과 축의 최소 범위만
    정합니다. plotting package는 report 함수 안에서만 지연 import합니다.
    """

    figure_width_in: float
    figure_height_in: float
    dpi: int
    marker_size_pt2: float
    marker_alpha: float
    axis_padding_fraction: float
    minimum_energy_per_atom_axis_span_eV: float
    minimum_force_axis_span_eV_A: float
    maximum_force_plot_points_per_tag: int

    def __post_init__(self) -> None:
        """그림 크기·투명도·axis 범위 설정이 유효한지 검사한다."""

        positive = (
            self.figure_width_in,
            self.figure_height_in,
            self.marker_size_pt2,
            self.minimum_energy_per_atom_axis_span_eV,
            self.minimum_force_axis_span_eV_A,
        )
        if min(positive) <= 0 or self.dpi < 1:
            raise ValueError("report dimensions, spans and DPI must be positive")
        if not 0 < self.marker_alpha <= 1:
            raise ValueError("marker_alpha must be in (0, 1]")
        if not 0 <= self.axis_padding_fraction <= 1:
            raise ValueError("axis_padding_fraction must be in [0, 1]")
        if self.maximum_force_plot_points_per_tag < 1:
            raise ValueError("maximum_force_plot_points_per_tag must be positive")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "EnergyForceReportConfig":
        """동일 report mapping을 campaign finalize와 subset export가 중복 없이 읽는다."""

        if not isinstance(values, Mapping):
            raise TypeError("energy-force report settings must be a mapping")
        return cls(**dict(values))


@dataclass(frozen=True, slots=True)
class EnergyForceValidationConfig:
    """Energy-force 검증 campaign의 구조 source 갈래와 SevenNet–VASP 비교 정책.

    입력값
    ------
    ``source.type``이 구조의 출처 갈래를 정합니다 (HEC 계획서 결정 13).

    - ``adsorption_trajectory``: DB_v5 흡착 trajectory에서 frame을 표집하는 기존 경로.
    - ``structure_db``: ASE 구조 DB의 전 row를 사용하는 bulk 경로(HEC). pool 단계
      표본 추출이 없으므로 sampling/reading 절 자체를 갖지 않고, 그룹 표본 선택은
      bundle 단계(``selection.datapoints_per_group``)의 책임입니다.

    기능
    ----
    campaign 중 바뀌면 안 되는 선택 정책을 한 번 검증해 전체 prepare에 전달합니다.
    갈래에 속하지 않는 절·필드가 YAML에 있으면 조용히 무시하지 않고 거부합니다.
    """

    campaign_id: str
    source_type: str
    # --- adsorption_trajectory 갈래 필드 (structure_db에서는 존재 금지) ---
    static_structure_path: Path | None
    trajectory_paths: Mapping[str, Path]
    campaign_tags_path: Path | None
    base_seed: int | None
    datapoints_per_adsorbate: Mapping[str, int]
    maximum_cached_row_groups: int | None
    maximum_row_group_uncompressed_bytes: int | None
    # --- structure_db 갈래 필드 (adsorption_trajectory에서는 존재 금지) ---
    structure_db_path: Path | None
    # DB row의 kvp에서 frame ID·구조 hash·그룹 라벨·저장 energy를 읽을 키 이름들.
    # HEC 전용 키 이름이 코드에 박히지 않도록 전부 YAML이 선언한다 (대원칙 [3]).
    frame_id_key: str | None
    structure_hash_key: str | None
    source_label_key: str | None
    stored_energy_key: str | None
    # 재계산 SevenNet energy와 DB 저장 스칼라의 전수 대조 허용오차. 목적은 구조
    # 매핑·checkpoint 착오 적발이며(착오면 수 eV 어긋남), fp 비결정성 여유만 둔다.
    stored_energy_tolerance_eV: float | None
    source_labels: tuple[str, ...]
    # --- 공통 ---
    source_pbc: tuple[bool, bool, bool]
    sevennet_method_id: str
    vasp_protocol_id: str
    # 이 campaign이 사용할 VASP protocol YAML. campaign/pool snapshot 안에서는 관례
    # 파일명 vasp_protocol.yaml이 우선하므로 값은 개발 환경의 기본 위치를 가리킨다.
    vasp_protocol_config: str
    comparison_pbc: tuple[bool, bool, bool]
    force_direction_min_norm_eV_A: float
    report: EnergyForceReportConfig
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        """공통 비교 정책을 검사한 뒤 source 갈래별 필수·금지 필드를 검사한다."""

        if not _ID_PATTERN.fullmatch(self.campaign_id):
            raise ValueError("campaign_id contains unsupported characters")
        if self.comparison_pbc != (True, True, True):
            raise ValueError(
                "the first parity protocol requires comparison pbc=[T,T,T]"
            )
        if self.force_direction_min_norm_eV_A <= 0:
            raise ValueError("force direction norm threshold must be positive")
        if not self.sevennet_method_id.strip() or not self.vasp_protocol_id.strip():
            raise ValueError("comparison method/protocol IDs cannot be empty")
        if not str(self.vasp_protocol_config).strip():
            raise ValueError("comparison.vasp_protocol_config cannot be empty")
        if self.source_type == "adsorption_trajectory":
            self._validate_adsorption_trajectory_source()
        elif self.source_type == "structure_db":
            self._validate_structure_db_source()
        else:
            raise ValueError(f"unsupported source.type: {self.source_type!r}")

    def _validate_adsorption_trajectory_source(self) -> None:
        """기존 DB_v5 trajectory 갈래의 계약을 현행 그대로 검사한다."""

        forbidden = {
            "structure_db_path": self.structure_db_path,
            "frame_id_key": self.frame_id_key,
            "structure_hash_key": self.structure_hash_key,
            "source_label_key": self.source_label_key,
            "stored_energy_key": self.stored_energy_key,
            "stored_energy_tolerance_eV": self.stored_energy_tolerance_eV,
        }
        wrong = sorted(name for name, value in forbidden.items() if value is not None)
        if wrong or self.source_labels:
            raise ValueError(
                "adsorption_trajectory source cannot carry structure_db fields: "
                f"{wrong or ['source_labels']}"
            )
        if self.static_structure_path is None or self.base_seed is None:
            raise ValueError(
                "adsorption_trajectory source requires static_structure_path and base_seed"
            )
        trajectories = dict(self.trajectory_paths)
        targets = {
            str(label): int(count)
            for label, count in self.datapoints_per_adsorbate.items()
        }
        if not targets:
            raise ValueError("datapoints_per_adsorbate must be a non-empty mapping")
        if any(not label.strip() for label in targets):
            raise ValueError("adsorbate labels cannot be empty")
        missing_trajectories = sorted(set(targets).difference(trajectories))
        if missing_trajectories:
            raise ValueError(
                "trajectory_paths is missing requested adsorbates: "
                f"{missing_trajectories}"
            )
        if min(targets.values()) < 1:
            raise ValueError("datapoints_per_adsorbate values must be positive")
        if (
            self.maximum_cached_row_groups is None
            or self.maximum_row_group_uncompressed_bytes is None
            or min(
                self.maximum_cached_row_groups,
                self.maximum_row_group_uncompressed_bytes,
            )
            < 1
        ):
            raise ValueError("Parquet reading limits must be positive")
        if self.source_pbc != (True, True, False):
            raise ValueError("the first DB_v5 adapter requires source_pbc=[T,T,F]")
        object.__setattr__(self, "trajectory_paths", MappingProxyType(trajectories))
        object.__setattr__(self, "datapoints_per_adsorbate", MappingProxyType(targets))

    def _validate_structure_db_source(self) -> None:
        """bulk 구조 DB 갈래의 필수 필드와 TTT 계약을 검사한다."""

        forbidden = {
            "static_structure_path": self.static_structure_path,
            "campaign_tags_path": self.campaign_tags_path,
            "base_seed": self.base_seed,
            "maximum_cached_row_groups": self.maximum_cached_row_groups,
            "maximum_row_group_uncompressed_bytes": (
                self.maximum_row_group_uncompressed_bytes
            ),
        }
        wrong = sorted(name for name, value in forbidden.items() if value is not None)
        if wrong or dict(self.trajectory_paths) or dict(self.datapoints_per_adsorbate):
            raise ValueError(
                "structure_db source cannot carry adsorption_trajectory fields: "
                f"{wrong or ['trajectory_paths/datapoints_per_adsorbate']}"
            )
        if self.structure_db_path is None:
            raise ValueError("structure_db source requires db_path")
        for name, value in (
            ("frame_id_key", self.frame_id_key),
            ("structure_hash_key", self.structure_hash_key),
            ("source_label_key", self.source_label_key),
            ("stored_energy_key", self.stored_energy_key),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"structure_db source requires non-empty {name}")
        tolerance = self.stored_energy_tolerance_eV
        if (
            tolerance is None
            or isinstance(tolerance, bool)
            or not math.isfinite(float(tolerance))
            or float(tolerance) <= 0
        ):
            raise ValueError(
                "stored_energy_tolerance_eV must be a positive finite number"
            )
        labels = tuple(str(value) for value in self.source_labels)
        if not labels or any(not value.strip() for value in labels):
            raise ValueError("structure_db source requires non-empty source_labels")
        if len(labels) != len(set(labels)):
            raise ValueError("source_labels cannot contain duplicates")
        # bulk 입력 구조는 3차원 주기 그대로가 비교 대상이므로 TTT를 요구한다.
        if self.source_pbc != (True, True, True):
            raise ValueError("structure_db source requires source_pbc=[T,T,T]")
        object.__setattr__(self, "source_labels", labels)
        object.__setattr__(self, "trajectory_paths", MappingProxyType({}))
        object.__setattr__(self, "datapoints_per_adsorbate", MappingProxyType({}))

    def resolved_vasp_protocol_path(self) -> Path:
        """이 campaign의 VASP protocol YAML 경로를 결정론적 2단계 규칙으로 해석한다.

        1순위는 energy_force.yaml 옆의 관례 파일 ``vasp_protocol.yaml``이다 — campaign과
        pool snapshot이 저장소 상태와 무관하게 자기완결이 되게 한다. 없으면 선언된
        ``vasp_protocol_config``를 절대경로 또는 기본 config root 기준으로 해석한다.
        잘못된 파일을 집더라도 로드된 protocol_id와 ``vasp_protocol_id`` 교차검증이
        이어서 거부하므로 조용히 다른 protocol로 실행되는 일은 없다.
        """

        sibling = self.source_path.parent / "vasp_protocol.yaml"
        if sibling.is_file():
            return sibling
        candidate = Path(self.vasp_protocol_config).expanduser()
        if candidate.is_absolute():
            return candidate
        return default_config_path(self.vasp_protocol_config)

    @property
    def adsorbates(self) -> tuple[str, ...]:
        """흡착 갈래의 YAML target mapping에 기록된 흡착종을 안정적인 순서로 반환한다."""

        return tuple(sorted(self.datapoints_per_adsorbate))

    @property
    def group_labels(self) -> tuple[str, ...]:
        """metric·plot 그룹 라벨을 갈래와 무관한 하나의 이름으로 반환한다.

        흡착 갈래는 흡착종 목록, bulk 갈래는 선언된 source_labels다. finalize가 이
        property만 보게 하여 그룹 개념의 소유처를 config 한 곳으로 만든다.
        """

        if self.source_type == "structure_db":
            return tuple(sorted(self.source_labels))
        return self.adsorbates

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "EnergyForceValidationConfig":
        """기본 또는 사용자 energy-force YAML을 갈래별 필수 절과 함께 읽는다."""

        source_path = (
            default_config_path("workflows/tower_vasp/energy_force.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source_path)
        if document.get("schema_version") != 3:
            raise ValueError("unsupported energy-force config schema_version")
        source_section = document.get("source")
        if not isinstance(source_section, dict):
            raise ValueError("energy-force YAML requires mapping section 'source'")
        source_type = str(source_section.get("type", ""))
        # 미지 type이 기본 갈래로 조용히 흘러가면 "sampling 절 없음" 같은 엉뚱한 오류가
        # 되므로, 갈래 결정 전에 여기서 즉시 거부한다.
        if source_type not in ("adsorption_trajectory", "structure_db"):
            raise ValueError(f"unsupported source.type: {source_type!r}")
        common_sections = ("comparison", "metrics", "report")
        if source_type == "structure_db":
            required_sections = common_sections
            forbidden_sections = ("sampling", "reading")
        else:
            required_sections = ("sampling", "reading", *common_sections)
            forbidden_sections = ()
        sections: dict[str, dict[str, Any]] = {"source": dict(source_section)}
        for name in required_sections:
            raw = document.get(name)
            if not isinstance(raw, dict):
                raise ValueError(f"energy-force YAML requires mapping section {name!r}")
            sections[name] = dict(raw)
        present_forbidden = [name for name in forbidden_sections if name in document]
        if present_forbidden:
            raise ValueError(
                f"structure_db source does not take sections: {present_forbidden}"
            )
        report = EnergyForceReportConfig.from_mapping(sections["report"])
        comparison = sections["comparison"]
        common_arguments = dict(
            campaign_id=str(document["campaign_id"]),
            source_type=source_type,
            sevennet_method_id=str(comparison["sevennet_method_id"]),
            vasp_protocol_id=str(comparison["vasp_protocol_id"]),
            vasp_protocol_config=str(comparison["vasp_protocol_config"]),
            comparison_pbc=_pbc_tuple(comparison["pbc"], "comparison.pbc"),
            force_direction_min_norm_eV_A=float(
                sections["metrics"]["force_direction_min_norm_eV_A"]
            ),
            report=report,
            source_path=source_path,
            source_sha256=file_sha256(source_path),
        )
        if source_type == "structure_db":
            return cls(
                **common_arguments,
                static_structure_path=None,
                trajectory_paths={},
                campaign_tags_path=None,
                base_seed=None,
                datapoints_per_adsorbate={},
                maximum_cached_row_groups=None,
                maximum_row_group_uncompressed_bytes=None,
                structure_db_path=Path(str(sections["source"]["db_path"])).expanduser(),
                frame_id_key=str(sections["source"]["frame_id_key"]),
                structure_hash_key=str(sections["source"]["structure_hash_key"]),
                source_label_key=str(sections["source"]["source_label_key"]),
                stored_energy_key=str(sections["source"]["stored_energy_key"]),
                stored_energy_tolerance_eV=float(
                    sections["source"]["stored_energy_tolerance_eV"]
                ),
                source_labels=tuple(
                    str(value) for value in sections["source"]["source_labels"]
                ),
                source_pbc=_pbc_tuple(sections["source"]["source_pbc"], "source_pbc"),
            )
        trajectories = sections["source"].get("trajectory_paths")
        if not isinstance(trajectories, dict):
            raise ValueError("source.trajectory_paths must be a mapping")
        targets = sections["sampling"].get("datapoints_per_adsorbate")
        if not isinstance(targets, dict):
            raise ValueError("sampling.datapoints_per_adsorbate must be a mapping")
        tags = sections["source"].get("campaign_tags_path")
        return cls(
            **common_arguments,
            static_structure_path=Path(
                sections["source"]["static_structure_path"]
            ).expanduser(),
            trajectory_paths={
                str(label): Path(path_value).expanduser()
                for label, path_value in trajectories.items()
            },
            campaign_tags_path=None if tags is None else Path(tags).expanduser(),
            base_seed=int(sections["sampling"]["base_seed"]),
            datapoints_per_adsorbate={
                str(label): int(count) for label, count in targets.items()
            },
            maximum_cached_row_groups=int(
                sections["reading"]["maximum_cached_row_groups"]
            ),
            maximum_row_group_uncompressed_bytes=int(
                sections["reading"]["maximum_row_group_uncompressed_bytes"]
            ),
            structure_db_path=None,
            frame_id_key=None,
            structure_hash_key=None,
            source_label_key=None,
            stored_energy_key=None,
            stored_energy_tolerance_eV=None,
            source_labels=(),
            source_pbc=_pbc_tuple(sections["source"]["source_pbc"], "source_pbc"),
        )

    def to_dict(self) -> dict[str, Any]:
        """bundle manifest에 넣을 plain dictionary snapshot을 반환한다."""

        if self.source_type == "structure_db":
            source: dict[str, Any] = {
                "type": self.source_type,
                "db_path": str(self.structure_db_path),
                "frame_id_key": self.frame_id_key,
                "structure_hash_key": self.structure_hash_key,
                "source_label_key": self.source_label_key,
                "stored_energy_key": self.stored_energy_key,
                "stored_energy_tolerance_eV": self.stored_energy_tolerance_eV,
                "source_labels": list(self.source_labels),
                "source_pbc": list(self.source_pbc),
            }
            optional_sections: dict[str, Any] = {}
        else:
            source = {
                "type": self.source_type,
                "static_structure_path": str(self.static_structure_path),
                "trajectory_paths": {
                    label: str(path) for label, path in self.trajectory_paths.items()
                },
                "campaign_tags_path": (
                    None
                    if self.campaign_tags_path is None
                    else str(self.campaign_tags_path)
                ),
                "source_pbc": list(self.source_pbc),
            }
            optional_sections = {
                "sampling": {
                    "base_seed": self.base_seed,
                    "datapoints_per_adsorbate": dict(self.datapoints_per_adsorbate),
                },
                "reading": {
                    "maximum_cached_row_groups": self.maximum_cached_row_groups,
                    "maximum_row_group_uncompressed_bytes": (
                        self.maximum_row_group_uncompressed_bytes
                    ),
                },
            }
        return {
            "schema_version": 3,
            "campaign_id": self.campaign_id,
            "source": source,
            **optional_sections,
            "comparison": {
                "sevennet_method_id": self.sevennet_method_id,
                "vasp_protocol_id": self.vasp_protocol_id,
                "vasp_protocol_config": self.vasp_protocol_config,
                "pbc": list(self.comparison_pbc),
            },
            "metrics": {
                "force_direction_min_norm_eV_A": self.force_direction_min_norm_eV_A
            },
            "report": {
                name: getattr(self.report, name)
                for name in self.report.__dataclass_fields__
            },
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class EnergyForceSubsetConfig:
    """완료된 Tower VASP pair에서 재현 가능한 결과 부분집합을 내보내는 설정.

    입력값
    ------
    result_directory, output_directory
        checksum이 있는 읽기 전용 원본 result와 새 파생 결과 경로입니다.
    structures_per_group, random_seed
        그룹 라벨(흡착 계보는 흡착종, bulk 계보는 source_label)별 구조 수와 기존
        seeded selector에 전달할 seed입니다.
    energy_per_atom_axis_limits_eV, force_component_axis_limits_eV_A
        각 항목은 하나 이상의 축 variant입니다. ``None``은 자동축, 두 값은 x/y에 함께
        적용할 parity 공통축이며 variant마다 별도 PNG를 만듭니다.

    기능
    ----
    물리 계산값은 바꾸지 않고 표본 선택과 그림 표현만 고정합니다. 수동축 범위 밖 값도
    CSV와 MAE/RMSE에는 남기며 plot metadata에서 잘린 개수를 별도로 기록합니다.
    """

    source_path: Path
    result_directory: Path
    structures_per_group: Mapping[str, int]
    random_seed: int
    energy_per_atom_axis_limits_eV: tuple[tuple[float, float] | None, ...]
    force_component_axis_limits_eV_A: tuple[tuple[float, float] | None, ...]
    output_directory: Path

    def __post_init__(self) -> None:
        """입력 result와 출력 경로를 분리하고 표본·축 설정을 immutable하게 검증한다."""

        if not self.source_path.is_file():
            raise FileNotFoundError(self.source_path)
        if not self.result_directory.is_dir():
            raise FileNotFoundError(self.result_directory)
        if self.output_directory.exists():
            raise FileExistsError(self.output_directory)
        if (
            self.output_directory == self.result_directory
            or self.output_directory.is_relative_to(self.result_directory)
        ):
            raise ValueError(
                "subset output_directory must stay outside the source result"
            )
        if self.random_seed < 0:
            raise ValueError("random_seed cannot be negative")
        targets = {
            str(label): int(count) for label, count in self.structures_per_group.items()
        }
        if not targets or any(not label.strip() for label in targets):
            raise ValueError("structures_per_group requires non-empty labels")
        if min(targets.values()) < 1:
            raise ValueError("structures_per_group values must be positive")
        object.__setattr__(self, "structures_per_group", MappingProxyType(targets))
        object.__setattr__(
            self,
            "energy_per_atom_axis_limits_eV",
            _axis_limit_variants(
                self.energy_per_atom_axis_limits_eV,
                "plot.energy_per_atom_axis_limits_eV",
            ),
        )
        object.__setattr__(
            self,
            "force_component_axis_limits_eV_A",
            _axis_limit_variants(
                self.force_component_axis_limits_eV_A,
                "plot.force_component_axis_limits_eV_A",
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EnergyForceSubsetConfig":
        """workspace subset YAML의 상대경로를 YAML 위치 기준으로 한 번 해석한다."""

        source = Path(path).expanduser().resolve()
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 3:
            raise ValueError("unsupported energy-force subset schema_version")
        sections: dict[str, dict[str, Any]] = {}
        for name in ("source", "sampling", "plot", "output"):
            value = document.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"subset YAML requires mapping section {name!r}")
            sections[name] = dict(value)
        targets = sections["sampling"].get("structures_per_group")
        if not isinstance(targets, dict):
            raise ValueError("sampling.structures_per_group must be a mapping")

        def resolved_path(section: str, key: str) -> Path:
            """빈 경로를 거부하고 상대경로를 subset YAML 옆에서 해석한다."""

            raw = sections[section].get(key)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{section}.{key} must be a non-empty path string")
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = source.parent / candidate
            return candidate.resolve()

        seed_value = sections["sampling"].get("random_seed")
        if isinstance(seed_value, bool) or not isinstance(seed_value, int):
            raise TypeError("sampling.random_seed must be an integer")
        return cls(
            source_path=source,
            result_directory=resolved_path("source", "result_directory"),
            structures_per_group={
                str(label): int(count) for label, count in targets.items()
            },
            random_seed=seed_value,
            energy_per_atom_axis_limits_eV=_axis_limit_variants(
                sections["plot"].get("energy_per_atom_axis_limits_eV"),
                "plot.energy_per_atom_axis_limits_eV",
            ),
            force_component_axis_limits_eV_A=_axis_limit_variants(
                sections["plot"].get("force_component_axis_limits_eV_A"),
                "plot.force_component_axis_limits_eV_A",
            ),
            output_directory=resolved_path("output", "directory"),
        )

    def to_dict(self) -> dict[str, Any]:
        """metadata에 그대로 기록할 직렬화 가능한 subset 설정을 반환한다."""

        return {
            "schema_version": 3,
            "source": {"result_directory": str(self.result_directory)},
            "sampling": {
                "structures_per_group": dict(self.structures_per_group),
                "random_seed": self.random_seed,
            },
            "plot": {
                "energy_per_atom_axis_limits_eV": [
                    None if limits is None else list(limits)
                    for limits in self.energy_per_atom_axis_limits_eV
                ],
                "force_component_axis_limits_eV_A": [
                    None if limits is None else list(limits)
                    for limits in self.force_component_axis_limits_eV_A
                ],
            },
            "output": {"directory": str(self.output_directory)},
            "source_path": str(self.source_path),
            "source_sha256": file_sha256(self.source_path),
        }


@dataclass(frozen=True, slots=True)
class EnergyForceVaspBundleConfig:
    """완성된 SevenNet ReferencePool에서 VASP bundle을 만드는 campaign 설정.

    입력값
    ------
    campaign_id
        Pilot/production처럼 이번 VASP campaign을 구분하는 사람이 읽을 수 있는 ID입니다.
    reference_pool_directory
        이미 SevenNet energy와 전체 원자 force 계산이 끝난 read-only ReferencePool입니다.
    datapoints_per_group, selection_seed
        그룹 라벨(흡착종 또는 source_label)별 VASP 표본 수와 그 부분집합을 재현할
        seed입니다.
    local_run_directory, outgoing_directory
        현재 서버에 남길 campaign directory와 누리온으로 보낼 tgz의 상위 경로입니다.

    기능
    ----
    물리 설정을 복사하지 않고, 이번 campaign에서 사용자가 바꿀 수 있는 선택·경로만 한 번
    읽어 수정 불가능하게 고정합니다. VASP/SevenNet 물리 설정은 ReferencePool과 ARCAS의 정식
    설정 파일에서 별도로 검증합니다.
    """

    source_path: Path
    campaign_id: str
    reference_pool_directory: Path
    # 같은 pool에서 VASP protocol만 다른 campaign(예: ISPIN=2 paired 대조)을 만들 때
    # pool snapshot의 protocol을 대체할 YAML. null이면 pool의 선언을 그대로 쓴다.
    vasp_protocol_config: Path | None
    datapoints_per_group: Mapping[str, int]
    selection_seed: int
    frame_ids_path: Path | None
    prepared_frames_per_part: int
    local_run_directory: Path
    outgoing_directory: Path

    def __post_init__(self) -> None:
        """ID·표본 수·필수 입력 경로를 bundle 작성 전에 검사한다."""

        if not _ID_PATTERN.fullmatch(self.campaign_id):
            raise ValueError("campaign_id contains unsupported characters")
        targets = {
            str(label): int(count) for label, count in self.datapoints_per_group.items()
        }
        if not targets or any(not label.strip() for label in targets):
            raise ValueError("datapoints_per_group requires non-empty labels")
        if min(targets.values()) < 1:
            raise ValueError("datapoints_per_group values must be positive")
        if self.selection_seed < 0:
            raise ValueError("selection_seed cannot be negative")
        if self.frame_ids_path is not None and not self.frame_ids_path.is_file():
            raise FileNotFoundError(self.frame_ids_path)
        if (
            self.vasp_protocol_config is not None
            and not self.vasp_protocol_config.is_file()
        ):
            raise FileNotFoundError(self.vasp_protocol_config)
        if not self.source_path.is_file():
            raise FileNotFoundError(self.source_path)
        if not self.reference_pool_directory.is_dir():
            raise FileNotFoundError(self.reference_pool_directory)
        if self.prepared_frames_per_part < 1:
            raise ValueError("prepared_frames_per_part must be positive")
        object.__setattr__(self, "datapoints_per_group", MappingProxyType(targets))

    @property
    def campaign_directory(self) -> Path:
        """현재 서버에서 audit 가능한 campaign directory의 최종 경로를 반환한다."""

        return self.local_run_directory / self.campaign_id

    @property
    def bundle_path(self) -> Path:
        """누리온으로 전달할 최종 tgz 경로를 반환한다."""

        return self.outgoing_directory / f"{self.campaign_id}.tgz"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EnergyForceVaspBundleConfig":
        """사용자 bundle YAML을 읽고 상대경로는 YAML 위치 기준으로 해석한다."""

        source = Path(path).expanduser().resolve()
        document = load_yaml_mapping(source)
        # schema 4 (2026-08-18): selection.datapoints_per_adsorbate가 그룹 중립적인
        # datapoints_per_group이 되었다. 흡착 어휘가 bulk campaign YAML로 새는 것을 막는다.
        if document.get("schema_version") != 4:
            raise ValueError("unsupported energy-force VASP bundle schema_version")
        sections: dict[str, dict[str, Any]] = {}
        for name in ("input", "selection", "storage", "output"):
            value = document.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"bundle YAML requires mapping section {name!r}")
            sections[name] = dict(value)
        targets = sections["selection"].get("datapoints_per_group")
        if not isinstance(targets, dict):
            raise ValueError("selection.datapoints_per_group must be a mapping")

        def resolved_path(section: str, key: str) -> Path:
            """빈 문자열을 거부하고 상대경로를 bundle YAML 옆에서 해석한다."""

            raw = sections[section].get(key)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{section}.{key} must be a non-empty path string")
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = source.parent / candidate
            return candidate.resolve()

        protocol_value = sections["input"].get("vasp_protocol_config")
        if protocol_value is None:
            protocol_override = None
        elif isinstance(protocol_value, str) and protocol_value.strip():
            candidate = Path(protocol_value).expanduser()
            protocol_override = (
                candidate if candidate.is_absolute() else source.parent / candidate
            ).resolve()
        else:
            raise ValueError("input.vasp_protocol_config must be null or a path string")

        frame_ids_value = sections["selection"].get("frame_ids_path")
        if frame_ids_value is None:
            frame_ids_path = None
        elif isinstance(frame_ids_value, str) and frame_ids_value.strip():
            candidate = Path(frame_ids_value).expanduser()
            frame_ids_path = (
                candidate if candidate.is_absolute() else source.parent / candidate
            ).resolve()
        else:
            raise ValueError("selection.frame_ids_path must be null or a path string")

        return cls(
            source_path=source,
            campaign_id=str(document["campaign_id"]),
            reference_pool_directory=resolved_path("input", "reference_pool_directory"),
            vasp_protocol_config=protocol_override,
            datapoints_per_group={
                str(label): int(count) for label, count in targets.items()
            },
            selection_seed=int(sections["selection"]["selection_seed"]),
            frame_ids_path=frame_ids_path,
            prepared_frames_per_part=int(
                sections["storage"]["prepared_frames_per_part"]
            ),
            local_run_directory=resolved_path("output", "local_run_directory"),
            outgoing_directory=resolved_path("output", "outgoing_directory"),
        )

    def to_dict(self) -> dict[str, Any]:
        """manifest와 snapshot에 쓸 직렬화 가능한 설정 복사본을 반환한다."""

        return {
            "schema_version": 4,
            "campaign_id": self.campaign_id,
            "input": {
                "reference_pool_directory": str(self.reference_pool_directory),
                "vasp_protocol_config": (
                    None
                    if self.vasp_protocol_config is None
                    else str(self.vasp_protocol_config)
                ),
            },
            "selection": {
                "datapoints_per_group": dict(self.datapoints_per_group),
                "selection_seed": self.selection_seed,
                "frame_ids_path": (
                    None if self.frame_ids_path is None else str(self.frame_ids_path)
                ),
            },
            "storage": {
                "prepared_frames_per_part": self.prepared_frames_per_part,
            },
            "output": {
                "local_run_directory": str(self.local_run_directory),
                "outgoing_directory": str(self.outgoing_directory),
            },
            "source_path": str(self.source_path),
            "source_sha256": file_sha256(self.source_path),
        }


# worker가 task 입력의 Γ-only 여부로 고르는 VASP 실행파일 variant. 이름은 VASP 배포의
# vasp_std/vasp_gam에 대응한다. 순서는 YAML·snapshot 직렬화 순서다.
VASP_BINARY_VARIANTS: tuple[str, ...] = ("standard", "gamma")
# provenance/runtime_snapshot.yaml의 schema. preflight(submission)가 쓰고 worker가 읽는다.
# schema 3 (2026-11-03): queue별 runtime(python/launcher/VASP sha256)을 ``queues:`` 아래 둔다.
RUNTIME_SNAPSHOT_SCHEMA_VERSION = 3


def runtime_for_queue(
    snapshot: Mapping[str, Any], queue_name: str | None
) -> dict[str, Any]:
    """campaign runtime snapshot에서 해당 queue의 실행 환경을 top-level에 합친 view를 만든다.

    worker/NEB 실행부는 ``vasp_binaries``·``mpi_launcher``·``mpi_arguments``·``python_executable``을
    top-level 키로 읽으므로, ``queues.<name>``의 값을 그 위에 얹어 돌려준다. queue 항목이 없으면
    (단위시험의 축약 snapshot) snapshot을 그대로 복사한다.
    """

    merged = dict(snapshot)
    queues = snapshot.get("queues")
    if isinstance(queues, Mapping) and queue_name is not None:
        if queue_name not in queues:
            raise ValueError(f"runtime snapshot has no queue {queue_name!r}")
        merged.update(dict(queues[queue_name]))
    merged["queue_name"] = queue_name
    return merged


#: queue 자원 키 (schema 7). PBS는 ``select/ncpus/mpiprocs/ompthreads/place``로,
#: Slurm은 ``--nodes/--ntasks-per-node/--cpus-per-task/--gres/--exclusive``로 각 adapter가 옮긴다.
QUEUE_RESOURCE_KEYS: tuple[str, ...] = (
    "nodes",
    "cpus_per_node",
    "ranks_per_node",
    "cpus_per_rank",
    "threads_per_rank",
)

#: queue 절의 필수 키. 값이 없는 선택 항목(``gres``·``submit_host``·``placement``)도 명시적으로
#: ``null``을 적어야 한다 — 빠진 키와 "없음"을 구분하기 위해서다.
QUEUE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "enabled",
        "architecture",
        *QUEUE_RESOURCE_KEYS,
        "gres",
        "exclusive",
        "submit_host",
        "placement",
        "walltime",
        "maximum_queued_jobs_per_user",
        "maximum_running_jobs_per_user",
    }
)

#: queue별로 override할 수 있는 runtime 키. ``runtime:`` 절의 같은 키가 기본값이다.
QUEUE_RUNTIME_KEYS: tuple[str, ...] = (
    "python_executable",
    "mpi_launcher",
    "mpi_arguments",
    "vasp_binary_environment_variables",
    "shell_prelude",
)

#: scheduler 절의 공통 키. ``kind``별 전용 값은 같은 이름의 하위 mapping(``pbs:``/``slurm:``)에 둔다.
SCHEDULER_COMMON_KEYS: frozenset[str] = frozenset(
    {
        "kind",
        "controller_job_name_prefix",
        "worker_job_name_prefix",
        "job_name_maximum_length",
        "core_dump_limit_blocks",
    }
)

#: 지원하는 scheduler 종류와 ``scheduler.<kind>`` 하위 mapping의 필수 키.
SCHEDULER_KIND_KEYS: Mapping[str, frozenset[str]] = {
    "pbs": frozenset({"account"}),
    "slurm": frozenset({"comment", "submit_directory_roots", "proctrack_type"}),
}

HPC_CONFIG_SCHEMA_VERSION = 8
# neb_runtime.resources_by_queue.<queue> 안의 선택 키. endpoint 완화·force validation처럼 구조 하나가
# allocation 전체 rank를 쓰는 task에만 덮어쓰는 NCORE/KPAR. (한강 GPU 빌드는 8 rank·KPAR=1로 구조 하나를
# band 분산하면 CUDA illegal address로 죽지만 band 단계는 image당 1 rank라 KPAR=1이어야 한다, 2026-11-03.)
SINGLE_STRUCTURE_RESOURCES_KEY = "single_structure"


def _split_single_structure_resources(
    queue_name: str, resources: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """queue 자원을 band용 기본값과 단일 구조용(기본값 위에 override를 덮은 완성본)으로 나눈다."""

    band = {
        key: value
        for key, value in resources.items()
        if key != SINGLE_STRUCTURE_RESOURCES_KEY
    }
    override = resources.get(SINGLE_STRUCTURE_RESOURCES_KEY)
    if override is None:
        return band, dict(band)
    if not isinstance(override, Mapping):
        raise TypeError(
            f"neb_runtime.resources_by_queue.{queue_name}."
            f"{SINGLE_STRUCTURE_RESOURCES_KEY} must be a mapping"
        )
    return band, {**band, **override}


def _resolve_queue_runtime(
    defaults: Mapping[str, Any], override: Mapping[str, Any] | None, name: str
) -> dict[str, Any]:
    """``runtime:`` 기본값 위에 queue의 ``runtime:`` override를 얹어 검증한다."""

    if override is not None and not isinstance(override, Mapping):
        raise TypeError(f"queue {name!r} runtime override must be a mapping")
    unknown = set(override or {}) - set(QUEUE_RUNTIME_KEYS)
    if unknown:
        raise ValueError(f"queue {name!r} runtime has unknown keys {sorted(unknown)}")
    resolved = {key: defaults[key] for key in QUEUE_RUNTIME_KEYS if key in defaults}
    resolved.update(dict(override or {}))
    missing = [key for key in QUEUE_RUNTIME_KEYS if key not in resolved]
    if missing:
        raise ValueError(f"queue {name!r} runtime is missing {missing}")
    python = Path(str(resolved["python_executable"]))
    launcher = Path(str(resolved["mpi_launcher"]))
    if not python.is_absolute() or not launcher.is_absolute():
        raise ValueError(
            f"queue {name!r} Python and MPI launcher must be absolute paths"
        )
    # VASP 실행파일은 variant별로 하나씩이다: standard(vasp_std)와 gamma(vasp_gam).
    # 어느 쪽을 쓸지는 task 입력이 Γ-only인지로 worker가 정하므로 둘 다 미리 고정한다.
    binaries = resolved["vasp_binary_environment_variables"]
    if not isinstance(binaries, Mapping) or set(binaries) != set(VASP_BINARY_VARIANTS):
        raise ValueError(
            f"queue {name!r} vasp_binary_environment_variables must map exactly "
            f"{list(VASP_BINARY_VARIANTS)} to environment variable names"
        )
    names = [str(binaries[variant]) for variant in VASP_BINARY_VARIANTS]
    if any(not value.isidentifier() for value in names) or len(set(names)) != len(
        names
    ):
        raise ValueError(
            f"queue {name!r} vasp_binary_environment_variables must be distinct "
            "environment variable names"
        )
    resolved["vasp_binary_environment_variables"] = {
        variant: str(binaries[variant]) for variant in VASP_BINARY_VARIANTS
    }
    mpi_arguments = resolved["mpi_arguments"]
    if not isinstance(mpi_arguments, (list, tuple)) or not mpi_arguments:
        raise ValueError(f"queue {name!r} mpi_arguments must be a non-empty token list")
    if "{mpi_ranks}" not in mpi_arguments or "{vasp_binary}" not in mpi_arguments:
        raise ValueError(
            f"queue {name!r} mpi_arguments require {{mpi_ranks}} and {{vasp_binary}} tokens"
        )
    resolved["mpi_arguments"] = [str(token) for token in mpi_arguments]
    prelude = resolved["shell_prelude"]
    if not isinstance(prelude, (list, tuple)) or any(
        not isinstance(line, str) or "\n" in line for line in prelude
    ):
        raise ValueError(f"queue {name!r} shell_prelude must be a list of shell lines")
    resolved["shell_prelude"] = [str(line) for line in prelude]
    return resolved


def _check_resource_block(values: Mapping[str, Any], label: str) -> None:
    """queue/controller 공통 자원 키의 형식과 관계를 검사한다."""

    integers = {key: values.get(key) for key in QUEUE_RESOURCE_KEYS}
    if any(type(value) is not int for value in integers.values()):
        raise TypeError(
            f"{label} resource fields {list(QUEUE_RESOURCE_KEYS)} must be integers"
        )
    if min(integers.values()) < 1:
        raise ValueError(f"{label} resource fields must be positive")
    if (
        integers["ranks_per_node"] * integers["cpus_per_rank"]
        > integers["cpus_per_node"]
    ):
        raise ValueError(
            f"{label} ranks_per_node x cpus_per_rank exceeds cpus_per_node"
        )
    if not isinstance(values.get("exclusive"), bool):
        raise TypeError(f"{label} exclusive must be boolean")
    gres = values.get("gres")
    if gres is not None and (not isinstance(gres, str) or not gres.strip()):
        raise ValueError(f"{label} gres must be null or a nonempty string")
    placement = values.get("placement")
    if placement is not None and (
        not isinstance(placement, str) or not placement.strip() or "\n" in placement
    ):
        raise ValueError(f"{label} placement must be null or a nonempty string")


@dataclass(frozen=True, slots=True)
class HpcConfig:
    """HPC site의 runtime, scheduler, lease와 artifact 정책의 immutable 설정 (schema 8).

    현재 서버에서는 경로 문법과 값 관계만 검사합니다. Python/VASP/POTCAR의 실제 존재와
    version은 제출 preflight에서 확인해야 합니다.

    구조
    ----
    ```text
    site            scheduler adapter 패키지 이름 (for_<site>)
    scheduler       kind(pbs|slurm), job name 규칙, kind별 전용 값(pbs.account / slurm.comment …)
    runtime         potcar_root_environment_variable + queue runtime 기본값
    queues.<name>   자원(nodes, cpus_per_node, ranks_per_node, cpus_per_rank, threads_per_rank,
                    gres, exclusive, placement), submit_host, 사용자 한도, runtime override
    controller      controller job 자원 + queue_priority/self_reserve/lease/polling
    worker          queue_plan(queue별 campaign 상한) + lease/timeout/정체 감지/retry
    neb_runtime     native NEB 전용. resources_by_queue가 queue별 NCORE/KPAR
    ```
    """

    policy_snapshot_date: str
    runtime: Mapping[str, Any]
    scheduler: Mapping[str, Any]
    controller: Mapping[str, Any]
    worker: Mapping[str, Any]
    queues: Mapping[str, Any]
    artifacts: Mapping[str, Any]
    bundle_validation: Mapping[str, Any]
    source_path: Path
    source_sha256: str
    site: str
    neb: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """HPC runtime/scheduler/lease/resource 값을 immutable하게 고정하고 검증한다."""

        if not isinstance(self.site, str) or not self.site.isidentifier():
            raise ValueError(
                "HPC site must be a Python identifier (for_<site> package)"
            )
        runtime = dict(self.runtime)
        scheduler = dict(self.scheduler)
        controller = dict(self.controller)
        worker = dict(self.worker)
        queues = {str(name): dict(values) for name, values in self.queues.items()}
        artifacts = dict(self.artifacts)
        bundle = dict(self.bundle_validation)
        if self.neb is not None:
            # 신규 native runtime은 bool/NaN을 자원 수로 받지 않는다.
            integer_sections = {
                "controller": (
                    controller,
                    (
                        *QUEUE_RESOURCE_KEYS,
                        "self_reserve",
                        "polling_interval_s",
                        "lease_s",
                        "resubmit_margin_s",
                        "submission_recovery_grace_s",
                        "submission_recovery_polling_s",
                        "maximum_automatic_restarts",
                    ),
                ),
                "worker": (
                    worker,
                    (
                        "lease_s",
                        "heartbeat_s",
                        "maximum_calculation_attempts",
                        "maximum_infrastructure_retries",
                        "maximum_tasks_per_worker",
                        "minimum_remaining_walltime_s",
                        "worker_walltime_reserve_s",
                        "task_timeout_s",
                        "progress_stall_timeout_s",
                        "process_polling_interval_s",
                        "process_termination_grace_s",
                        "queue_state_shard_count",
                    ),
                ),
            }
            for section, (mapping, names) in integer_sections.items():
                if any(type(mapping.get(name)) is not int for name in names):
                    raise TypeError(
                        f"native {section} resource/time fields must be integers"
                    )
            for name, queue in queues.items():
                if any(
                    type(queue.get(key)) is not int
                    for key in (
                        *QUEUE_RESOURCE_KEYS,
                        "maximum_queued_jobs_per_user",
                        "maximum_running_jobs_per_user",
                    )
                ):
                    raise TypeError(
                        f"native queue {name} resource fields must be integers"
                    )

        # --- scheduler ---------------------------------------------------------
        kind = scheduler.get("kind")
        if kind not in SCHEDULER_KIND_KEYS:
            raise ValueError(
                f"scheduler.kind must be one of {sorted(SCHEDULER_KIND_KEYS)}: {kind!r}"
            )
        allowed_scheduler = SCHEDULER_COMMON_KEYS | {kind}
        if set(scheduler) != allowed_scheduler:
            raise ValueError(
                "scheduler keys differ from the supported contract: "
                f"missing={sorted(allowed_scheduler - set(scheduler))}, "
                f"unexpected={sorted(set(scheduler) - allowed_scheduler)}"
            )
        kind_values = scheduler.get(kind)
        if not isinstance(kind_values, Mapping) or set(kind_values) != set(
            SCHEDULER_KIND_KEYS[kind]
        ):
            raise ValueError(
                f"scheduler.{kind} must hold exactly {sorted(SCHEDULER_KIND_KEYS[kind])}"
            )
        for key in ("controller_job_name_prefix", "worker_job_name_prefix"):
            if not str(scheduler.get(key, "")).strip():
                raise ValueError(f"scheduler.{key} cannot be empty")
        if int(scheduler.get("job_name_maximum_length", 0)) < 1:
            raise ValueError("scheduler job-name maximum length must be positive")
        if int(scheduler.get("core_dump_limit_blocks", -1)) < 0:
            raise ValueError("scheduler core-dump limit must be zero or positive")
        if kind == "pbs" and not str(kind_values.get("account", "")).strip():
            raise ValueError("PBS account cannot be empty")
        if kind == "slurm":
            if not str(kind_values.get("comment", "")).strip():
                raise ValueError("Slurm comment cannot be empty")
            roots = kind_values.get("submit_directory_roots")
            if not isinstance(roots, (list, tuple)) or not roots:
                raise ValueError("Slurm submit_directory_roots must be a nonempty list")
            if not str(kind_values.get("proctrack_type", "")).strip():
                raise ValueError("Slurm proctrack_type cannot be empty")
        scheduler[kind] = dict(kind_values)

        # --- runtime 기본값 -----------------------------------------------------
        if not str(runtime.get("potcar_root_environment_variable", "")).isidentifier():
            raise ValueError(
                "runtime potcar_root_environment_variable must be an environment variable name"
            )
        unknown_runtime = set(runtime) - {
            "potcar_root_environment_variable",
            *QUEUE_RUNTIME_KEYS,
        }
        if unknown_runtime:
            raise ValueError(f"runtime has unknown keys {sorted(unknown_runtime)}")

        # --- controller ----------------------------------------------------------
        controller_walltime = walltime_seconds(str(controller["walltime"]))
        _check_resource_block(controller, "controller")
        if int(controller["resubmit_margin_s"]) >= controller_walltime:
            raise ValueError("controller resubmit margin must be shorter than walltime")
        if int(controller["lease_s"]) <= int(controller["polling_interval_s"]):
            raise ValueError("controller lease must exceed its polling interval")
        if int(controller.get("maximum_automatic_restarts", -1)) < 0:
            raise ValueError("controller automatic restart limit cannot be negative")

        # --- worker ----------------------------------------------------------------
        if int(worker["lease_s"]) <= int(worker["heartbeat_s"]):
            raise ValueError("worker lease must exceed heartbeat interval")
        positive_worker = (
            "maximum_calculation_attempts",
            "maximum_infrastructure_retries",
            "maximum_tasks_per_worker",
            "minimum_remaining_walltime_s",
            "worker_walltime_reserve_s",
            "task_timeout_s",
            "progress_stall_timeout_s",
            "process_polling_interval_s",
            "process_termination_grace_s",
            "queue_state_shard_count",
        )
        if any(int(worker[name]) < 1 for name in positive_worker):
            raise ValueError("worker limits and time values must be positive")
        # 정체 감지는 polling마다 확인하므로 polling보다 길고, 전체 제한보다는 짧아야 뜻이 있다.
        if not (
            int(worker["process_polling_interval_s"])
            < int(worker["progress_stall_timeout_s"])
            < int(worker["task_timeout_s"])
        ):
            raise ValueError(
                "worker progress stall timeout must lie between the process polling "
                "interval and task_timeout_s"
            )
        if int(worker["worker_walltime_reserve_s"]) >= int(
            worker["minimum_remaining_walltime_s"]
        ):
            raise ValueError(
                "worker walltime reserve must be shorter than minimum remaining time"
            )

        # --- queues ----------------------------------------------------------------
        controller_queues = tuple(controller.get("queue_priority", ()))
        if not controller_queues:
            raise ValueError("controller requires queue_priority")
        queue_runtimes: dict[str, dict[str, Any]] = {}
        for name, queue in queues.items():
            allowed = QUEUE_REQUIRED_KEYS | {"runtime"}
            missing = sorted(QUEUE_REQUIRED_KEYS.difference(queue))
            if missing:
                raise ValueError(f"queue {name!r} is missing {missing}")
            unexpected = sorted(set(queue) - allowed)
            if unexpected:
                raise ValueError(f"queue {name!r} has unknown keys {unexpected}")
            if not isinstance(queue["enabled"], bool):
                raise TypeError(f"queue {name!r} enabled must be boolean")
            if not str(queue["architecture"]).strip():
                raise ValueError(f"queue {name!r} architecture cannot be empty")
            _check_resource_block(queue, f"queue {name!r}")
            limits = (
                int(queue["maximum_queued_jobs_per_user"]),
                int(queue["maximum_running_jobs_per_user"]),
            )
            if min(limits) < 1:
                raise ValueError(f"queue {name!r} user limits must be positive")
            if limits[1] > limits[0]:
                raise ValueError(f"queue {name!r} running limit exceeds queued limit")
            host = queue["submit_host"]
            if host is not None and (not isinstance(host, str) or not host.strip()):
                raise ValueError(
                    f"queue {name!r} submit_host must be null or a hostname"
                )
            if kind == "pbs" and host is not None:
                raise ValueError(f"PBS queue {name!r} cannot set submit_host")
            if kind == "slurm" and int(queue["nodes"]) > 1 and not queue["exclusive"]:
                raise ValueError(
                    f"Slurm queue {name!r} needs exclusive for multi-node jobs"
                )
            queue_walltime = walltime_seconds(str(queue["walltime"]))
            if int(worker["minimum_remaining_walltime_s"]) >= queue_walltime:
                raise ValueError(
                    f"worker minimum remaining time must be below queue {name!r} walltime"
                )
            queue_runtimes[name] = _resolve_queue_runtime(
                runtime, queue.get("runtime"), name
            )
            queue["runtime"] = queue_runtimes[name]
        for name in controller_queues:
            if name not in queues or not bool(queues[name]["enabled"]):
                raise ValueError(
                    f"controller candidate queue is missing or disabled: {name}"
                )
            if controller_walltime > walltime_seconds(str(queues[name]["walltime"])):
                raise ValueError(
                    f"controller walltime exceeds queue {name!r} maximum walltime"
                )
        queue_plan = worker.get("queue_plan")
        if not isinstance(queue_plan, (list, tuple)) or not queue_plan:
            raise ValueError("worker.queue_plan must be a non-empty list")
        planned_names = []
        for item in queue_plan:
            if not isinstance(item, Mapping) or set(item) != {
                "queue_name",
                "maximum_active_worker_jobs",
            }:
                raise ValueError("worker.queue_plan contains an invalid item")
            name = str(item["queue_name"])
            if name not in queues or not bool(queues[name]["enabled"]):
                raise ValueError(f"worker queue is missing or disabled: {name}")
            maximum_jobs = int(item["maximum_active_worker_jobs"])
            if maximum_jobs < 1 or maximum_jobs > int(
                queues[name]["maximum_queued_jobs_per_user"]
            ):
                raise ValueError(
                    f"worker queue {name!r} campaign limit is outside the user queued limit"
                )
            planned_names.append(name)
        if len(planned_names) != len(set(planned_names)):
            raise ValueError("worker.queue_plan contains duplicate queues")

        # --- bundle / artifacts -------------------------------------------------------
        if (
            int(bundle.get("maximum_archive_members", 0)) < 1
            or int(bundle.get("maximum_uncompressed_bytes", 0)) < 1
        ):
            raise ValueError("bundle archive limits must be positive")
        artifact_names = {
            "keep_successful_inputs",
            "keep_successful_light_outputs",
            "gzip_outcar",
            "gzip_vasprun_xml",
            "gzip_compression_level",
            "maximum_retained_stdout_bytes",
            "retained_stdout_head_bytes",
            "retained_stdout_tail_bytes",
            "delete_failed_stdout_after_audit",
            "delete_failed_work_directory_after_audit",
            "remove_successful_work_directory",
            "tasks_per_archive",
            "remove_wavecar_after_success",
            "remove_chgcar_after_success",
        }
        if set(artifacts) != artifact_names:
            raise ValueError(
                "artifacts keys differ from the supported contract: "
                f"missing={sorted(artifact_names.difference(artifacts))}, "
                f"unexpected={sorted(set(artifacts).difference(artifact_names))}"
            )
        if not 1 <= int(artifacts.get("gzip_compression_level", 0)) <= 9:
            raise ValueError("gzip compression level must be between 1 and 9")
        if int(artifacts.get("tasks_per_archive", 0)) < 1:
            raise ValueError("artifacts.tasks_per_archive must be positive")
        boolean_artifacts = (
            "keep_successful_inputs",
            "keep_successful_light_outputs",
            "gzip_outcar",
            "gzip_vasprun_xml",
            "delete_failed_stdout_after_audit",
            "delete_failed_work_directory_after_audit",
            "remove_successful_work_directory",
            "remove_wavecar_after_success",
            "remove_chgcar_after_success",
        )
        for name in boolean_artifacts:
            if not isinstance(artifacts.get(name), bool):
                raise TypeError(f"artifacts.{name} must be boolean")
        if (
            artifacts["delete_failed_stdout_after_audit"]
            and artifacts["delete_failed_work_directory_after_audit"]
        ):
            raise ValueError("choose only one failed-artifact deletion policy")
        stdout_maximum = int(artifacts.get("maximum_retained_stdout_bytes", 0))
        stdout_head = int(artifacts.get("retained_stdout_head_bytes", 0))
        stdout_tail = int(artifacts.get("retained_stdout_tail_bytes", 0))
        if (
            min(stdout_maximum, stdout_head, stdout_tail) < 1
            or stdout_head + stdout_tail >= stdout_maximum
        ):
            raise ValueError(
                "retained stdout head+tail must fit below the configured maximum"
            )
        object.__setattr__(self, "runtime", _immutable_mapping(runtime))
        object.__setattr__(self, "scheduler", _immutable_mapping(scheduler))
        object.__setattr__(self, "controller", _immutable_mapping(controller))
        object.__setattr__(self, "worker", _immutable_mapping(worker))
        object.__setattr__(self, "queues", _immutable_mapping(queues))
        object.__setattr__(self, "artifacts", _immutable_mapping(artifacts))
        object.__setattr__(self, "bundle_validation", _immutable_mapping(bundle))

        # --- neb_runtime ---------------------------------------------------------------
        if self.neb is not None:
            values = dict(self.neb)
            allowed = {
                "maximum_active_band_jobs",
                "band_task_granularity",
                "require_verified_vtst",
                "maximum_calculation_attempts",
                "maximum_infrastructure_retries",
                "maximum_same_failure_retries_without_diagnosis",
                "retain_committed_bands",
                "remove_successful_work_directory",
                "resources_by_queue",
                "capability_manifest",
            }
            if set(values) != allowed:
                raise ValueError("neb_runtime keys differ from the supported contract")
            for key in (
                "maximum_active_band_jobs",
                "maximum_calculation_attempts",
                "maximum_infrastructure_retries",
            ):
                if (
                    not isinstance(values[key], int)
                    or isinstance(values[key], bool)
                    or values[key] < 1
                ):
                    raise ValueError(f"neb_runtime.{key} must be positive integer")
            # queue 회수와 native worker가 서로 다른 retry 예산을 쓰지 못하게 합니다.
            for key in (
                "maximum_calculation_attempts",
                "maximum_infrastructure_retries",
            ):
                if values[key] != worker[key]:
                    raise ValueError(f"neb_runtime.{key} must equal worker.{key}")
            if (
                values["band_task_granularity"] != "stage"
                or values["require_verified_vtst"] is not True
            ):
                raise ValueError("native band requires stage tasks and verified VTST")
            if (
                values["retain_committed_bands"] is not True
                or values["remove_successful_work_directory"] is not False
            ):
                raise ValueError("native NEB artifacts must be retained")
            if (
                type(values["maximum_same_failure_retries_without_diagnosis"])
                is not int
                or values["maximum_same_failure_retries_without_diagnosis"] != 0
            ):
                raise ValueError("unchanged scientific failures cannot be retried")
            by_queue = values["resources_by_queue"]
            if not isinstance(by_queue, Mapping):
                raise TypeError("neb_runtime.resources_by_queue must be a mapping")
            enabled_names = {name for name, queue in queues.items() if queue["enabled"]}
            if set(by_queue) != enabled_names:
                raise ValueError(
                    "neb_runtime.resources_by_queue must name exactly the enabled queues: "
                    f"expected={sorted(enabled_names)}, got={sorted(by_queue)}"
                )
            from arcas.calculations.vasp.neb_config import rank_layout

            for name, resources in by_queue.items():
                if not isinstance(resources, Mapping):
                    raise TypeError(
                        f"neb_runtime.resources_by_queue.{name} must be a mapping"
                    )
                queue = queues[name]
                total_ranks = int(queue["nodes"]) * int(queue["ranks_per_node"])
                band, single = _split_single_structure_resources(name, resources)
                rank_layout(total_ranks, None, band)
                rank_layout(total_ranks, None, single)
            capability = values["capability_manifest"]
            if capability is not None and (
                not isinstance(capability, str) or not capability.strip()
            ):
                raise ValueError(
                    "capability_manifest must be null or a nonempty path string"
                )
            if any(
                artifacts[name]
                for name in (
                    "remove_successful_work_directory",
                    "remove_wavecar_after_success",
                    "remove_chgcar_after_success",
                    "delete_failed_work_directory_after_audit",
                    "delete_failed_stdout_after_audit",
                )
            ):
                raise ValueError(
                    "native NEB input/output/restart artifacts cannot be deleted"
                )
            object.__setattr__(self, "neb", _immutable_mapping(values))

    @property
    def kind(self) -> str:
        """``scheduler.kind`` (``pbs`` / ``slurm``). adapter의 ``kind``와 같아야 한다."""

        return str(self.scheduler["kind"])

    def queue_runtime(self, queue_name: str) -> Mapping[str, Any]:
        """``runtime:`` 기본값과 queue override를 합친 해당 queue의 실행 환경을 반환한다."""

        return self.queues[queue_name]["runtime"]

    def neb_resources(
        self, queue_name: str, *, single_structure: bool = False
    ) -> Mapping[str, Any]:
        """native NEB의 queue별 ``NCORE``/``KPAR``를 반환한다. 비활성 queue는 오류다.

        ``single_structure=True``면 ``single_structure`` override를 덮은 값(endpoint 완화·force
        validation용)이고, 기본은 band 단계용이다."""

        if self.neb is None:
            raise ValueError("neb_runtime is not configured")
        try:
            resources = self.neb["resources_by_queue"][queue_name]
        except KeyError as exc:
            raise ValueError(
                f"neb_runtime.resources_by_queue has no entry for queue {queue_name!r}"
            ) from exc
        band, single = _split_single_structure_resources(queue_name, resources)
        return single if single_structure else band

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "HpcConfig":
        """기본 또는 사용자 HPC YAML을 한 번 읽고 관계까지 검사한다.

        schema 7 (2026-11-03): ``site``/``scheduler`` 절과 queue별 runtime. schema 8 (2026-11-03):
        ``worker.progress_stall_timeout_s`` 추가(출력 정체 감지). 옛 schema(5·6·7)는 자동 변환하지
        않고 거부한다 — 같은 YAML이 코드 버전에 따라 다르게 읽히면 안 되고, 옛 campaign은 그 시점
        commit으로만 복구하기 때문이다.
        """

        source = (
            default_config_path("workflows/tower_vasp/nurion.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if (
            type(document.get("schema_version")) is not int
            or document["schema_version"] != HPC_CONFIG_SCHEMA_VERSION
        ):
            raise ValueError(
                "unsupported HPC config schema_version "
                f"(expected {HPC_CONFIG_SCHEMA_VERSION})"
            )
        expected = {
            "schema_version",
            "site",
            "policy_snapshot_date",
            "runtime",
            "scheduler",
            "controller",
            "worker",
            "queues",
            "artifacts",
            "bundle_validation",
            "neb_runtime",
            "source_path",
            "source_sha256",
        }
        if set(document) - expected:
            raise ValueError(
                f"unknown HPC schema {HPC_CONFIG_SCHEMA_VERSION} keys: "
                f"{sorted(set(document) - expected)}"
            )
        if "neb_runtime" in document and not isinstance(document["neb_runtime"], dict):
            raise ValueError("neb_runtime must be a mapping")
        sections = {}
        for name in (
            "runtime",
            "scheduler",
            "controller",
            "worker",
            "queues",
            "artifacts",
            "bundle_validation",
        ):
            value = document.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"HPC YAML requires mapping section {name!r}")
            sections[name] = value
        if "site" not in document:
            raise ValueError("HPC YAML requires site")
        return cls(
            policy_snapshot_date=str(document["policy_snapshot_date"]),
            source_path=source,
            source_sha256=file_sha256(source),
            neb=document.get("neb_runtime"),
            site=str(document["site"]),
            **sections,
        )

    def to_dict(self) -> dict[str, Any]:
        """bundle에 저장할 plain dictionary snapshot을 반환한다."""

        return {
            "schema_version": HPC_CONFIG_SCHEMA_VERSION,
            "site": self.site,
            **({"neb_runtime": _plain_value(self.neb)} if self.neb is not None else {}),
            "policy_snapshot_date": self.policy_snapshot_date,
            "runtime": _plain_value(self.runtime),
            "scheduler": _plain_value(self.scheduler),
            "controller": _plain_value(self.controller),
            "worker": _plain_value(self.worker),
            "queues": _plain_value(self.queues),
            "artifacts": _plain_value(self.artifacts),
            "bundle_validation": _plain_value(self.bundle_validation),
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class TowerVaspCampaignConfig:
    """Tower VASP의 계산 목적과 구조 part 정책만 담는 범용 설정.

    입력값
    ------
    campaign_id, calculation_type, method_id, vasp_protocol_id
        누리온 task 전체가 공유하는 campaign·계산 방법·VASP protocol 신원입니다.
    prepared_structures_per_part
        one-pass 구조 iterable을 나눠 저장할 Parquet part 행 수입니다. 기존 energy-force
        production의 100행 정책을 이름만 일반화하며, 사용자가 YAML에서 바꿀 수 있습니다.

    기능
    ----
    energy-force 표본 정책과 무관하게 controller·worker가 필요한 공통 신원을 한 번 검증합니다.
    기존 manifest schema 1은 :meth:`from_energy_force`로 메모리 안 compatibility 설정을 만들며
    원본 campaign 파일을 변경하지 않습니다.
    """

    campaign_id: str
    calculation_type: str
    method_id: str
    vasp_protocol_id: str
    prepared_structures_per_part: int | None
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        """실행 ID와 새 generic campaign의 part 크기를 생성 시점에 검사한다."""

        for name, value in (
            ("campaign_id", self.campaign_id),
            ("calculation_type", self.calculation_type),
            ("method_id", self.method_id),
            ("vasp_protocol_id", self.vasp_protocol_id),
        ):
            if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
                raise ValueError(f"{name} contains unsupported characters")
        if self.calculation_type not in {
            "vasp_single_point",
            "energy_force_validation",
            "vasp_neb",
        }:
            raise ValueError(
                f"unsupported Tower VASP calculation_type: {self.calculation_type!r}"
            )
        if self.calculation_type == "vasp_single_point":
            if (
                not isinstance(self.prepared_structures_per_part, int)
                or isinstance(self.prepared_structures_per_part, bool)
                or self.prepared_structures_per_part < 1
            ):
                raise ValueError(
                    "vasp_single_point campaign requires positive "
                    "prepared_structures_per_part"
                )
        elif self.prepared_structures_per_part is not None:
            raise ValueError(
                "legacy energy-force compatibility campaign does not own generic part size"
            )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TowerVaspCampaignConfig":
        """schema 1 campaign YAML을 불필요한 선택 항목 없이 정확히 읽는다."""

        source = Path(path).expanduser().resolve()
        document = load_yaml_mapping(source)
        expected = {
            "schema_version",
            "campaign_id",
            "calculation_type",
            "method_id",
            "vasp_protocol_id",
            "storage",
        }
        if document.get("schema_version") != 1 or set(document) != expected:
            raise ValueError(
                "Tower VASP campaign schema 1 keys differ from the supported contract"
            )
        if document["calculation_type"] != "vasp_single_point":
            raise ValueError(
                "Tower VASP campaign YAML supports only calculation_type="
                "'vasp_single_point'; energy-force uses its compatibility loader"
            )
        storage = document["storage"]
        if not isinstance(storage, dict) or set(storage) != {
            "prepared_structures_per_part"
        }:
            raise ValueError(
                "Tower VASP campaign storage requires only prepared_structures_per_part"
            )
        return cls(
            campaign_id=str(document["campaign_id"]),
            calculation_type=str(document["calculation_type"]),
            method_id=str(document["method_id"]),
            vasp_protocol_id=str(document["vasp_protocol_id"]),
            prepared_structures_per_part=int(storage["prepared_structures_per_part"]),
            source_path=source,
            source_sha256=file_sha256(source),
        )

    @classmethod
    def from_energy_force(
        cls,
        energy_force: EnergyForceValidationConfig,
    ) -> "TowerVaspCampaignConfig":
        """옛 energy-force YAML의 공통 신원을 파일 변경 없이 범용 view로 만든다."""

        return cls(
            campaign_id=energy_force.campaign_id,
            calculation_type="energy_force_validation",
            method_id=energy_force.sevennet_method_id,
            vasp_protocol_id=energy_force.vasp_protocol_id,
            prepared_structures_per_part=None,
            source_path=energy_force.source_path,
            source_sha256=energy_force.source_sha256,
        )

    def resolved_vasp_protocol_path(self) -> Path:
        """campaign 옆 snapshot 또는 package protocol ID의 유일한 YAML을 찾는다."""

        sibling = self.source_path.parent / "vasp_protocol.yaml"
        if sibling.is_file():
            return sibling
        matches = []
        for candidate in sorted((config_root() / "calculations/vasp").glob("*.yaml")):
            document = load_yaml_mapping(candidate)
            if str(document.get("protocol_id", "")) == self.vasp_protocol_id:
                matches.append(candidate.resolve())
        if len(matches) != 1:
            raise ValueError(
                f"VASP protocol ID {self.vasp_protocol_id!r} requires exactly one "
                f"package YAML; found={len(matches)}"
            )
        return matches[0]


@dataclass(frozen=True, slots=True)
class EnergyForceWorkflowConfig:
    """energy-force validation만 사용하는 설정을 한 덩어리로 보관한다.

    generic VASP single-point가 adsorption anomaly나 SevenNet GPU batch 설정까지 읽는
    의존성 누수를 막으면서, energy-force 경로에서는 네 설정이 항상 함께 존재하도록 합니다.
    """

    validation: EnergyForceValidationConfig
    calculation: CalculationConfig
    anomaly: AdsorptionAnomalyConfig
    batch_profiles: ExecutionBatchProfileRegistry
    calculation_source_path: Path
    calculation_source_sha256: str
    anomaly_source_path: Path
    anomaly_source_sha256: str


@dataclass(frozen=True, slots=True)
class TowerVaspConfig:
    """Tower VASP 두 서버 단계가 공유하는 immutable root 설정.

    공통 campaign/Nurion/VASP/method source를 실행 시작 시 한 번만 읽고,
    method/protocol/PBC/PBS 조합을 교차 검증합니다. energy-force campaign일 때만 별도 child가
    SevenNet/anomaly/batch source를 추가로 소유합니다. 하위 함수에는 이 큰 객체 대신 필요한
    child config만 전달합니다.
    """

    campaign: TowerVaspCampaignConfig
    hpc: HpcConfig
    vasp_protocol: VaspProtocolConfig
    method_registry: CalculationMethodRegistry
    energy_force_workflow: EnergyForceWorkflowConfig | None
    neb: NebCampaign | None = None

    def __post_init__(self) -> None:
        """SevenNet method와 VASP protocol 및 queue NCORE 조합을 교차 검증한다."""

        method = self.method
        if method.method_id != self.vasp_protocol.method_id:
            raise ValueError("campaign and VASP protocol method_id do not match")
        if self.campaign.vasp_protocol_id != self.vasp_protocol.protocol_id:
            raise ValueError("campaign VASP protocol ID does not match loaded protocol")
        if self.calculation_type != "vasp_neb" and self.neb is not None:
            raise ValueError("non-NEB campaign cannot include native NEB config")
        if self.calculation_type == "vasp_single_point":
            if self.energy_force_workflow is not None:
                raise ValueError(
                    "generic single-point campaign cannot include "
                    "EnergyForceWorkflowConfig"
                )
        elif self.calculation_type == "vasp_neb":
            if self.neb is None or self.energy_force_workflow is not None:
                raise ValueError("native NEB requires its own workflow config")
        elif self.energy_force_workflow is None:
            raise ValueError("energy-force campaign requires EnergyForceWorkflowConfig")
        if self.energy_force_workflow is not None:
            energy_force = self.energy_force_workflow.validation
            if energy_force.campaign_id != self.campaign.campaign_id:
                raise ValueError(
                    "energy-force campaign ID does not match campaign config"
                )
            if energy_force.sevennet_method_id != self.campaign.method_id:
                raise ValueError(
                    "energy-force method ID does not match campaign config"
                )
            if energy_force.vasp_protocol_id != self.campaign.vasp_protocol_id:
                raise ValueError(
                    "energy-force protocol ID does not match campaign config"
                )
        contract = self.vasp_protocol.contract
        # 물리 요구조건은 protocol별 하드코딩이 아니라 protocol_type 계약이 소유한다.
        if (
            method.functional != contract.required_method_functional
            or method.dispersion != contract.required_method_dispersion
        ):
            raise ValueError(
                f"method {method.method_id!r} (functional={method.functional!r}, "
                f"dispersion={method.dispersion!r}) does not satisfy protocol_type "
                f"{self.vasp_protocol.protocol_type!r}"
            )
        if self.neb is not None:
            from arcas.calculations.vasp.neb_config import rank_layout

            if self.hpc.neb is None:
                raise ValueError("native NEB requires neb_runtime")
            for name, queue in self.hpc.queues.items():
                if queue["enabled"]:
                    rank_layout(
                        int(queue["nodes"]) * int(queue["ranks_per_node"]),
                        self.neb.band.n_images_total,
                        self.hpc.neb_resources(name),
                    )
            return
        ncore = int(self.vasp_protocol.incar["NCORE"])
        # KPAR가 없는 protocol은 k-point pool이 1개인 것과 같으므로 기존 검증과 동일하다.
        kpar = int(self.vasp_protocol.incar.get("KPAR", 1))
        for name, queue in self.hpc.queues.items():
            if not queue["enabled"]:
                continue
            mpi_ranks = int(queue["nodes"]) * int(queue["ranks_per_node"])
            if mpi_ranks % kpar != 0:
                raise ValueError(
                    f"enabled queue {name!r} MPI ranks={mpi_ranks} is not divisible by KPAR={kpar}"
                )
            ranks_per_kpar_pool = mpi_ranks // kpar
            if ranks_per_kpar_pool % ncore != 0:
                raise ValueError(
                    f"enabled queue {name!r} ranks per KPAR pool={ranks_per_kpar_pool} "
                    f"is not divisible by NCORE={ncore}"
                )

    @property
    def campaign_id(self) -> str:
        """runtime이 workflow별 child config 없이 읽을 campaign ID를 반환한다."""

        return self.campaign.campaign_id

    @property
    def calculation_type(self) -> str:
        """entrypoint가 허용된 finalize 경로를 고를 계산 종류를 반환한다."""

        return self.campaign.calculation_type

    @property
    def method(self) -> CalculationMethod:
        """campaign method ID를 registry의 검증된 객체로 한 번 해석한다."""

        return self.method_registry.get(self.campaign.method_id)

    @property
    def energy_force(self) -> EnergyForceValidationConfig:
        """energy-force 경로에서 검증된 validation child config를 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no energy-force config")
        return self.energy_force_workflow.validation

    @property
    def calculation(self) -> CalculationConfig:
        """energy-force 경로에서만 사용하는 SevenNet 실행 설정을 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no calculation config")
        return self.energy_force_workflow.calculation

    @property
    def anomaly(self) -> AdsorptionAnomalyConfig:
        """energy-force trajectory 분류에만 필요한 anomaly 설정을 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no anomaly config")
        return self.energy_force_workflow.anomaly

    @property
    def batch_profiles(self) -> ExecutionBatchProfileRegistry:
        """energy-force SevenNet reference 계산의 batch profile registry를 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no batch profiles")
        return self.energy_force_workflow.batch_profiles

    @property
    def calculation_source_path(self) -> Path:
        """energy-force execution YAML의 검증된 원본 경로를 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no calculation source")
        return self.energy_force_workflow.calculation_source_path

    @property
    def anomaly_source_path(self) -> Path:
        """energy-force anomaly YAML의 검증된 원본 경로를 반환한다."""

        if self.energy_force_workflow is None:
            raise ValueError("generic Tower VASP campaign has no anomaly source")
        return self.energy_force_workflow.anomaly_source_path

    @classmethod
    def from_yaml_paths(
        cls,
        *,
        campaign_config_path: str | Path | None = None,
        energy_force_config_path: str | Path | None = None,
        hpc_config_path: str | Path | None = None,
        vasp_protocol_config_path: str | Path | None = None,
        calculation_config_path: str | Path | None = None,
        anomaly_config_path: str | Path | None = None,
        method_registry_path: str | Path | None = None,
        batch_profile_path: str | Path | None = None,
    ) -> "TowerVaspConfig":
        """campaign 종류가 실제 사용하는 설정 source만 한 번씩 읽는다.

        generic single-point는 VASP protocol과 method만 필요합니다. energy-force가 아닌데
        anomaly/SevenNet 실행 설정까지 읽으면 설치와 bundle이 불필요한 기능에 결합되므로,
        해당 설정은 energy-force child config를 만들 때만 해석합니다.
        """

        if campaign_config_path is not None:
            raw = load_yaml_mapping(campaign_config_path)
            if raw.get("calculation_type") == "neb":
                if any(
                    value is not None
                    for value in (
                        energy_force_config_path,
                        calculation_config_path,
                        anomaly_config_path,
                        batch_profile_path,
                    )
                ):
                    raise ValueError(
                        "native NEB cannot include energy-force-only config paths"
                    )
                return _load_neb(
                    campaign_config_path,
                    hpc_path=hpc_config_path,
                    protocol_path=vasp_protocol_config_path,
                    methods_path=method_registry_path,
                )
        if campaign_config_path is None:
            energy_force = EnergyForceValidationConfig.from_yaml(
                energy_force_config_path
            )
            campaign = TowerVaspCampaignConfig.from_energy_force(energy_force)
        else:
            campaign = TowerVaspCampaignConfig.from_yaml(campaign_config_path)
            if energy_force_config_path is not None:
                raise ValueError(
                    "generic campaign cannot include an energy-force config"
                )
            energy_force = None
        # protocol 경로를 명시하지 않으면 새 campaign ID 또는 옛 energy-force 선언이
        # 어느 protocol YAML을 읽을지 결정한다. snapshot 관례 파일은 두 경로 모두 우선한다.
        vasp_protocol_source = (
            (
                campaign.resolved_vasp_protocol_path()
                if campaign_config_path is not None
                else energy_force.resolved_vasp_protocol_path()
            )
            if vasp_protocol_config_path is None
            else Path(vasp_protocol_config_path).expanduser().resolve()
        )
        workflow = None
        if energy_force is not None:
            calculation_source = (
                default_config_path("calculations/execution.yaml")
                if calculation_config_path is None
                else Path(calculation_config_path).expanduser().resolve()
            )
            anomaly_source = (
                default_config_path("adsorption/anomalies.yaml")
                if anomaly_config_path is None
                else Path(anomaly_config_path).expanduser().resolve()
            )
            workflow = EnergyForceWorkflowConfig(
                validation=energy_force,
                calculation=CalculationConfig.from_yaml(calculation_source),
                anomaly=AdsorptionAnomalyConfig.from_yaml(anomaly_source),
                batch_profiles=ExecutionBatchProfileRegistry(batch_profile_path),
                calculation_source_path=calculation_source,
                calculation_source_sha256=file_sha256(calculation_source),
                anomaly_source_path=anomaly_source,
                anomaly_source_sha256=file_sha256(anomaly_source),
            )
        elif any(
            value is not None
            for value in (
                calculation_config_path,
                anomaly_config_path,
                batch_profile_path,
            )
        ):
            raise ValueError(
                "generic campaign cannot include energy-force execution, anomaly, "
                "or batch-profile configs"
            )
        return cls(
            campaign=campaign,
            hpc=HpcConfig.from_yaml(hpc_config_path),
            vasp_protocol=VaspProtocolConfig.from_yaml(vasp_protocol_source),
            method_registry=CalculationMethodRegistry.from_yaml(method_registry_path),
            energy_force_workflow=workflow,
        )


def load_campaign_tower_vasp_config(
    campaign_directory: str | Path,
    *,
    hpc_config_path: str | Path | None = None,
) -> TowerVaspConfig:
    """campaign에 고정된 계산 설정과 지정 runtime 정책을 한 번 읽는다.

    PBS generation은 환경변수로 자기 누리온 YAML을 명시합니다. 수동 복구 준비 단계는
    ``hpc_config_path``를 직접 넘겨 live shell 환경과 무관하게 같은 loader를 재사용합니다.
    """

    campaign = Path(campaign_directory).expanduser().resolve()
    configured = (
        os.environ.get("ARCAS_TOWER_VASP_HPC_CONFIG")
        if hpc_config_path is None
        else str(hpc_config_path)
    )
    hpc_path = (
        campaign / "runtime/hpc.yaml"
        if configured is None
        else Path(configured).expanduser().resolve()
    )
    if not hpc_path.is_relative_to(campaign):
        raise ValueError(
            "campaign Nurion config must stay inside the campaign directory"
        )
    config_directory = campaign / "configs"
    manifest = load_yaml_mapping(campaign / "manifest.yaml")
    manifest_schema = manifest.get("schema_version")
    if manifest_schema == 3 and manifest.get("calculation_type") == "vasp_neb":
        return _load_neb(
            config_directory / "campaign.yaml",
            hpc_path=hpc_path,
            protocol_path=config_directory / "vasp_protocol.yaml",
            methods_path=config_directory / "calculation_methods.yaml",
        )
    if manifest_schema not in (1, 2):
        raise ValueError("unsupported Tower VASP manifest schema_version")
    energy_force_snapshot = config_directory / "energy_force.yaml"
    if manifest_schema == 1 and not energy_force_snapshot.is_file():
        raise FileNotFoundError(energy_force_snapshot)
    campaign_snapshot = config_directory / "campaign.yaml"
    if manifest_schema == 2 and not campaign_snapshot.is_file():
        raise FileNotFoundError(campaign_snapshot)
    protocol_snapshot = config_directory / "vasp_protocol.yaml"
    if not protocol_snapshot.is_file():
        # 2026-08-18 이전 campaign은 protocol snapshot을 원본 파일명으로 저장했다.
        protocol_snapshot = config_directory / "oc20_rpbe_d3_static.yaml"
    return TowerVaspConfig.from_yaml_paths(
        campaign_config_path=(None if manifest_schema == 1 else campaign_snapshot),
        energy_force_config_path=(
            energy_force_snapshot if energy_force_snapshot.is_file() else None
        ),
        hpc_config_path=hpc_path,
        vasp_protocol_config_path=protocol_snapshot,
        calculation_config_path=(
            config_directory / "execution.yaml" if manifest_schema == 1 else None
        ),
        anomaly_config_path=(
            config_directory / "anomalies.yaml" if manifest_schema == 1 else None
        ),
        method_registry_path=config_directory / "calculation_methods.yaml",
        batch_profile_path=(
            config_directory / "execution_batch_profiles.yaml"
            if manifest_schema == 1
            else None
        ),
    )


def load_campaign_runtime_snapshot(
    campaign_directory: str | Path,
    *,
    runtime_snapshot_path: str | Path | None = None,
    hpc_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """현재 PBS generation이 명시한 runtime snapshot을 campaign 안에서 읽는다."""

    campaign = Path(campaign_directory).expanduser().resolve()
    configured = (
        os.environ.get("ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT")
        if runtime_snapshot_path is None
        else str(runtime_snapshot_path)
    )
    path = (
        campaign / "provenance/runtime_snapshot.yaml"
        if configured is None
        else Path(configured).expanduser().resolve()
    )
    if not path.is_relative_to(campaign) or not path.is_file():
        raise FileNotFoundError(path)
    document = load_yaml_mapping(path)
    # snapshot schema 2 (2026-08-26): 단일 vasp_binary 대신 variant별 vasp_binaries.
    if document.get("schema_version") != RUNTIME_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(f"invalid Tower VASP runtime snapshot: {path}")
    configured_nurion_value = (
        os.environ.get(
            "ARCAS_TOWER_VASP_HPC_CONFIG",
            str(campaign / "runtime/hpc.yaml"),
        )
        if hpc_config_path is None
        else str(hpc_config_path)
    )
    configured_nurion = Path(configured_nurion_value).expanduser().resolve()
    if not configured_nurion.is_relative_to(campaign):
        raise ValueError(
            "campaign Nurion config must stay inside the campaign directory"
        )
    return {
        **document,
        "runtime_snapshot_path": str(path),
        "hpc_config_path": str(configured_nurion),
    }


@dataclass(frozen=True, slots=True)
class ParentBand:
    """입력값: repository와 immutable commit의 검증 가능한 참조.

    기능: 전체 YAML hash 대신 물리/구조 identity를 비교할 부모를 고정한다.
    오류: 불완전하거나 경로처럼 생긴 commit ID는 허용하지 않는다.
    """

    repository: Path
    commit_id: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        """직접 생성한 부모 참조도 YAML 참조와 같은 불변 신원을 요구한다."""
        if not isinstance(self.repository, Path) or not self.repository.is_absolute():
            raise ValueError("parent repository must be an absolute Path")
        if not isinstance(self.commit_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", self.commit_id
        ):
            raise ValueError("invalid parent commit ID")
        if not isinstance(self.manifest_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.manifest_sha256
        ):
            raise ValueError("invalid parent manifest hash")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], base: Path) -> "ParentBand":
        if not isinstance(values, Mapping) or set(values) != {
            "repository",
            "commit_id",
            "manifest_sha256",
        }:
            raise ValueError(
                "parent_band requires repository, commit_id, manifest_sha256"
            )
        if any(
            not isinstance(values[key], str) or not values[key].strip()
            for key in ("repository", "commit_id", "manifest_sha256")
        ):
            raise ValueError("parent_band values must be nonempty strings")
        commit = values["commit_id"]
        digest = values["manifest_sha256"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", commit) or not re.fullmatch(
            r"[0-9a-f]{64}", digest
        ):
            raise ValueError("invalid parent commit identity")
        path = Path(str(values["repository"])).expanduser()
        return cls(
            (base / path).resolve() if not path.is_absolute() else path.resolve(),
            commit,
            digest,
        )


def _merge_neb(
    defaults: Mapping[str, Any], values: Mapping[str, Any], prefix: str = ""
) -> dict:
    """설정 오타가 default로 덮여 계산 조건을 몰래 바꾸지 않도록 leaf까지 검증한다."""
    if not isinstance(values, Mapping):
        raise TypeError(f"{prefix or 'NEB config'} must be a mapping")
    unknown = set(values) - set(defaults)
    if unknown:
        raise ValueError(f"unknown NEB config keys at {prefix}: {sorted(unknown)}")
    result = {}
    for key, value in defaults.items():
        if key not in values:
            result[key] = _plain_value(value)
        elif isinstance(value, Mapping):
            result[key] = _merge_neb(value, values[key], f"{prefix}.{key}")
        else:
            result[key] = _plain_value(values[key])
    return result


@dataclass(frozen=True, slots=True)
class NebCampaign:
    """입력값: 승인한 native NEB campaign과 고정한 source 경로.

    기능: backend-neutral geometry/IDPP 설정을 읽되 SevenNet 실행기를 만들지 않는다.
    반환값: runtime, 물리, 단계, 분석 identity를 분리해 전달하는 immutable 설정.
    """

    source_path: Path
    source_sha256: str
    document: Mapping[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "NebCampaign":
        source = Path(path).expanduser().resolve()
        raw = load_yaml_mapping(source)
        defaults = load_yaml_mapping(
            default_config_path("workflows/tower_vasp/neb.yaml")
        )
        values = _merge_neb(defaults, raw)
        if (
            type(values["schema_version"]) is not int
            or values["schema_version"] != 1
            or values["calculation_type"] != "neb"
        ):
            raise ValueError(
                "native NEB requires schema_version=1 and calculation_type=neb"
            )
        if not isinstance(values["campaign_id"], str) or not _ID_PATTERN.fullmatch(
            values["campaign_id"]
        ):
            raise ValueError("invalid NEB campaign ID")
        calc = values["calculation"]
        if (
            calc["backend"] != "vasp_vtst"
            or calc["endpoint_policy"] != "require_converged"
        ):
            raise ValueError(
                "native NEB requires vasp_vtst and require_converged endpoints"
            )
        if not isinstance(calc["surface_relaxation"]["enabled"], bool):
            raise TypeError("surface_relaxation.enabled must be boolean")
        if calc["mobility"] != "from_manifest" or calc["neb"]["cell_policy"] != "fixed":
            raise ValueError(
                "native NEB requires explicit manifest mobility and fixed cell"
            )
        if calc["endpoints"]["optimizer"] != "conjugate_gradient":
            raise ValueError("unsupported endpoint optimizer")
        for name in ("relaxation_enabled",):
            if not isinstance(calc["endpoints"][name], bool):
                raise TypeError(f"{name} must be boolean")
        if calc["neb"]["seed_policy"] not in {
            "regenerate_idpp_from_dft_endpoints",
            "require_exact_dft_endpoints",
        }:
            raise ValueError("unsupported seed policy")
        interp = calc["neb"]["interpolation"]
        if interp["method"] not in {"idpp", "linear"}:
            raise ValueError("unsupported interpolation method")
        for name in ("apply_to_supplied_seed", "mic"):
            if not isinstance(interp[name], bool):
                raise TypeError(f"interpolation.{name} must be boolean")
        ordinary, climbing = calc["neb"]["ordinary"], calc["neb"]["climbing"]
        if not ordinary["enabled"] and not climbing["enabled"]:
            raise ValueError("at least one NEB stage must be enabled")
        parent = values["parent_band"]
        if parent is not None:
            ParentBand.from_mapping(parent, source.parent)
            if ordinary["enabled"]:
                raise ValueError("external parent and ordinary stage are ambiguous")
        elif not ordinary["enabled"]:
            raise ValueError("CI-only requires a committed ordinary parent")
        for key, value in values["validation"].items():
            if key.endswith(("_A", "_eV")) and value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"validation.{key} must be finite and positive")
        for name in ("trajectory_interval_steps", "checkpoint_interval_steps"):
            value = values["outputs"][name]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"outputs.{name} must be a positive integer")
        formats = values["outputs"]["plot_formats"]
        if (
            not isinstance(formats, list)
            or not formats
            or any(x not in {"png", "svg"} for x in formats)
        ):
            raise ValueError("plot_formats supports png and svg")
        if values["analysis"]["primary_energy_kind"] != "free_energy_eV":
            raise ValueError("native optimized band uses F; report E0 separately")
        if (
            values["restart"]["policy"] != "committed_band_warm_start"
            or values["restart"]["allow_changed_physics"] is not False
        ):
            raise ValueError("unsupported native restart/physics policy")
        if values["restart"]["unknown_budget_policy"] != "block":
            raise ValueError("unknown native budget must block automatic restart")
        if values["validation"]["final_force_evidence"] != "raw_or_matched_static":
            raise ValueError("unsupported force evidence policy")
        # 기존 core의 수치를 읽기만 하며 native용 fake NEBConfig를 만들지 않는다.
        neutral = load_yaml_mapping(default_config_path("calculations/neb.yaml"))
        geometry = neutral.get("neb", neutral.get("calculation", neutral))
        if "n_images_total" not in geometry:
            geometry = neutral
        for key in (
            "duplicate_tolerance_A",
            "periodic_branch_tolerance_A",
            "periodic_policy",
        ):
            if values["validation"][key] is None:
                values["validation"][key] = geometry[key]
        stage = geometry.get("idpp", neutral.get("idpp", {}))
        for key in ("dt", "maxstep_A", "method_name"):
            if interp[key] is None:
                interp[key] = geometry["method"] if key == "method_name" else stage[key]
        for key in ("source",):
            if not isinstance(values[key], Mapping):
                raise TypeError(f"{key} must be a mapping")
        if values["source"]["type"] != "endpoint_manifest":
            raise ValueError("source.type must be endpoint_manifest")
        from arcas.calculations.vasp.neb_config import BandConfig

        BandConfig.from_mapping(values)
        source_values = values["source"]
        if source_values["manifest"] is not None and (
            not isinstance(source_values["manifest"], str)
            or not source_values["manifest"].strip()
        ):
            raise ValueError("source.manifest must be null or a nonempty path string")
        elements = source_values["elements"]
        if (
            not isinstance(elements, list)
            or any(not isinstance(x, str) or not x.strip() for x in elements)
            or len(set(elements)) != len(elements)
        ):
            raise ValueError("source.elements must contain distinct nonempty strings")
        for name, value in (
            (
                "require_reaction_identity",
                values["validation"]["require_reaction_identity"],
            ),
            (
                "free_energy_diagram.enabled",
                values["outputs"]["free_energy_diagram"]["enabled"],
            ),
            (
                "reuse_complete_wavecar_if_compatible",
                values["restart"]["reuse_complete_wavecar_if_compatible"],
            ),
            (
                "reuse_complete_chgcar_if_compatible",
                values["restart"]["reuse_complete_chgcar_if_compatible"],
            ),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be boolean")
        if any(
            values["restart"][key]
            for key in (
                "reuse_complete_wavecar_if_compatible",
                "reuse_complete_chgcar_if_compatible",
            )
        ):
            raise ValueError(
                "native v1 supports coordinate warm starts, not automatic electronic restart-file reuse"
            )
        if values["outputs"]["free_energy_diagram"]["enabled"]:
            raise ValueError(
                "automatic CHE diagram requires external free-energy references; use plot_diagram explicitly"
            )
        if not values["validation"]["require_reaction_identity"]:
            raise ValueError("native NEB requires reaction identity validation")
        if values["validation"]["raw_force_thresholds"] != "from_stage_fmax":
            raise ValueError("raw force thresholds must come from stage fmax")
        if values["validation"]["raw_force_source"] != "unknown":
            raise ValueError(
                "raw_force_source must be unknown; verified binary capability owns force provenance"
            )
        if values["outputs"]["always_save_initial_stage_final_and_final"] is not True:
            raise ValueError("initial/stage/final bands must always be saved")
        if (
            values["outputs"]["path_plot"] != "actual_images"
            or values["outputs"]["free_energy_diagram"]["ts_connector"]
            != "quadratic_arch"
        ):
            raise ValueError("unsupported path/TS plot mode")
        kinds = values["analysis"]["also_report_energy_kinds"]
        if kinds != ["e0_energy_eV"]:
            raise ValueError(
                "native v1 requires also_report_energy_kinds: [e0_energy_eV]"
            )
        difference = values["analysis"][
            "maximum_barrier_energy_convention_difference_eV"
        ]
        if (
            isinstance(difference, bool)
            or not isinstance(difference, (int, float))
            or not math.isfinite(difference)
            or difference <= 0
        ):
            raise ValueError("energy convention threshold must be positive and finite")
        rules = values["validation"]["reaction_rules_config"]
        if rules is not None and (not isinstance(rules, str) or not rules.strip()):
            raise ValueError(
                "reaction_rules_config must be null or a nonempty path string"
            )
        campaign = cls(source, file_sha256(source), _immutable_mapping(values))
        campaign.geometry()
        campaign.idpp()
        return campaign

    def resolve(self, value: str | Path) -> Path:
        """상대 경로가 실행 CWD에 따라 바뀌지 않도록 YAML 위치에서 해석한다."""
        path = Path(value).expanduser()
        return (
            (self.source_path.parent / path).resolve()
            if not path.is_absolute()
            else path.resolve()
        )

    @property
    def parent(self) -> ParentBand | None:
        values = self.document["parent_band"]
        return (
            None
            if values is None
            else ParentBand.from_mapping(values, self.source_path.parent)
        )

    @property
    def band(self):
        from arcas.calculations.vasp.neb_config import BandConfig

        return BandConfig.from_mapping(self.document)

    def geometry(self):
        from arcas.calculations.neb.configuration import BandConfig

        values = self.document["validation"]
        return BandConfig(
            n_images_total=self.band.n_images_total,
            cell_tolerance_A=values["cell_tolerance_A"],
            position_tolerance_A=values["fixed_position_tolerance_A"],
            duplicate_tolerance_A=values["duplicate_tolerance_A"],
            periodic_branch_tolerance_A=values["periodic_branch_tolerance_A"],
            periodic_policy=values["periodic_policy"],
        )

    def idpp(self):
        from arcas.calculations.neb.configuration import IDPPConfig

        values = self.document["calculation"]["neb"]["interpolation"]
        return IDPPConfig(
            values["method_name"],
            self.band.spring,
            values["fmax_eV_A"],
            values["max_steps"],
            values["dt"],
            values["maxstep_A"],
            values["mic"],
        )

    def protocol_path(self) -> Path:
        value = self.document["calculation"]["vasp_protocol_config"]
        return (
            default_config_path("calculations/vasp/oc20_rpbe_d3_neb.yaml")
            if value is None
            else self.resolve(value)
        )


def _load_neb(path, *, hpc_path=None, protocol_path=None, methods_path=None):
    """기존 Tower root를 재사용하여 NEB가 두 번째 scheduler를 만들지 않게 한다."""
    neb = NebCampaign.from_yaml(path)
    protocol = VaspProtocolConfig.from_yaml(protocol_path or neb.protocol_path())
    if protocol.protocol_type != "oc20-rpbe-d3-neb":
        raise ValueError("native NEB requires a native electronic protocol")
    # source_path/SHA는 전자 protocol 원본의 증명이며 resolved tolerance의 원본은
    # 별도로 보존하는 campaign YAML입니다. 수치를 writer마다 다시 해석하지 않습니다.
    protocol = replace(
        protocol,
        poscar_roundtrip_tolerance_A=neb.document["validation"][
            "poscar_roundtrip_tolerance_A"
        ],
    )
    campaign = TowerVaspCampaignConfig(
        campaign_id=neb.document["campaign_id"],
        calculation_type="vasp_neb",
        method_id=neb.document["calculation"]["method_id"],
        vasp_protocol_id=protocol.protocol_id,
        prepared_structures_per_part=None,
        source_path=neb.source_path,
        source_sha256=neb.source_sha256,
    )
    hpc = HpcConfig.from_yaml(
        hpc_path or default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    if hpc.neb is None:
        raise ValueError("native NEB requires a dedicated neb_runtime section")
    return TowerVaspConfig(
        campaign,
        hpc,
        protocol,
        CalculationMethodRegistry.from_yaml(methods_path),
        None,
        neb,
    )
