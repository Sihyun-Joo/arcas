"""흡착 site 탐색과 단일 배치가 공유하는 읽기 전용 YAML 설정."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Mapping


def _yaml_section(path: Path, section: str) -> Mapping[str, Any]:
    """YAML 하나를 읽고 요청한 최상위 section만 반환한다.

    입력값은 YAML 경로와 section 이름이고, 출력은 해당 section의 mapping입니다.
    section이 없거나 dictionary가 아니면 잘못된 설정을 조용히 사용하지 않고
    ``ValueError``를 냅니다.
    """

    from arcas.config import load_yaml_mapping

    document = load_yaml_mapping(path)
    values = document.get(section)
    if not isinstance(values, dict):
        raise ValueError(f"YAML must contain a {section!r} mapping: {path}")
    return values


@dataclass(frozen=True, slots=True)
class SiteConfig:
    """Site 탐색 알고리즘의 수치 옵션.

    모든 값은 ``configs/adsorption/sites.yaml``에서 읽으며 객체 생성 후 바꿀 수
    없습니다. 거리 tolerance의 단위는 Å, ``wrap_epsilon_frac``은 무차원입니다.
    """

    random_oversampling_factor: float
    inplane_vector_tolerance_A: float
    coordinate_match_tolerance_A: float
    wrap_epsilon_frac: float
    central_cell_tolerance_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SiteConfig":
        """YAML을 한 번 읽어 immutable site 설정을 반환한다.

        ``path=None``이면 ARCAS 기본 ``configs/adsorption/sites.yaml``을 읽습니다.
        사용자 경로를 넘기면 같은 schema의 다른 설정을 사용할 수 있습니다.
        """

        from arcas.config import default_config_path

        source = (
            default_config_path("adsorption/sites.yaml") if path is None else Path(path)
        )
        values = _yaml_section(source, "sites")
        return cls(
            random_oversampling_factor=float(values["random_oversampling_factor"]),
            inplane_vector_tolerance_A=float(values["inplane_vector_tolerance_A"]),
            coordinate_match_tolerance_A=float(values["coordinate_match_tolerance_A"]),
            wrap_epsilon_frac=float(values["wrap_epsilon_frac"]),
            central_cell_tolerance_A=float(values["central_cell_tolerance_A"]),
        )

    def __post_init__(self) -> None:
        """표집 배수와 모든 tolerance가 양수인지 자동 검사한다."""

        if self.random_oversampling_factor <= 0.0:
            raise ValueError("random_oversampling_factor must be positive")
        tolerances = (
            self.inplane_vector_tolerance_A,
            self.coordinate_match_tolerance_A,
            self.wrap_epsilon_frac,
            self.central_cell_tolerance_A,
        )
        if min(tolerances) <= 0.0:
            raise ValueError("site tolerances must be positive")


@dataclass(frozen=True, slots=True)
class PlacementConfig:
    """흡착종 한 개를 site 한 곳에 배치할 때 사용하는 설정."""

    interstitial_gap_A: float
    min_vacuum_after_adsorption_A: float
    heuristic_tilt_cone_deg: float
    normal_magnitude_tolerance_A2: float
    unit_vector_tolerance: float
    fsolve_initial_guess_multiplier: float
    fsolve_xtol: float
    fsolve_max_evaluations: int
    geometry_tolerance_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "PlacementConfig":
        """YAML을 한 번 읽어 immutable placement 설정을 반환한다.

        입력 ``path``를 생략하면 기본 placement YAML을 사용합니다. 반환 객체를
        여러 site 배치에 반복해서 전달하면 각 함수가 YAML을 다시 읽지 않습니다.
        """

        from arcas.config import default_config_path

        source = (
            default_config_path("adsorption/placement.yaml")
            if path is None
            else Path(path)
        )
        values = _yaml_section(source, "placement")
        return cls(
            interstitial_gap_A=float(values["interstitial_gap_A"]),
            min_vacuum_after_adsorption_A=float(
                values["min_vacuum_after_adsorption_A"]
            ),
            heuristic_tilt_cone_deg=float(values["heuristic_tilt_cone_deg"]),
            normal_magnitude_tolerance_A2=float(
                values["normal_magnitude_tolerance_A2"]
            ),
            unit_vector_tolerance=float(values["unit_vector_tolerance"]),
            fsolve_initial_guess_multiplier=float(
                values["fsolve_initial_guess_multiplier"]
            ),
            fsolve_xtol=float(values["fsolve_xtol"]),
            fsolve_max_evaluations=int(values["fsolve_max_evaluations"]),
            geometry_tolerance_A=float(values["geometry_tolerance_A"]),
        )

    def __post_init__(self) -> None:
        """거리·수치 옵션과 각도 범위를 자동 검사한다."""

        if self.interstitial_gap_A < 0.0:
            raise ValueError("interstitial_gap_A cannot be negative")
        positive = (
            self.min_vacuum_after_adsorption_A,
            self.normal_magnitude_tolerance_A2,
            self.unit_vector_tolerance,
            self.fsolve_initial_guess_multiplier,
            self.fsolve_xtol,
            self.geometry_tolerance_A,
        )
        if min(positive) <= 0.0:
            raise ValueError("placement lengths and solver settings must be positive")
        if not 0.0 <= self.heuristic_tilt_cone_deg <= 180.0:
            raise ValueError("heuristic_tilt_cone_deg must be between 0 and 180")
        if self.fsolve_max_evaluations < 1:
            raise ValueError("fsolve_max_evaluations must be positive")


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """여러 site와 augmentation을 순회하는 상위 sampling 설정."""

    num_random_sites: int
    num_augmentations_per_site: int
    soap_cosine_distance_threshold: float
    soap_cutoff_A: float
    soap_radial_basis_size: int
    soap_max_angular_degree: int
    soap_random_pool_factor: int
    soap_max_random_pool_tries: int
    soap_vector_norm_epsilon: float
    soap_allow_count_fallback: bool

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SamplingConfig":
        """sampling YAML을 한 번 읽어 immutable 설정을 반환한다."""

        from arcas.config import default_config_path

        source = (
            default_config_path("adsorption/sampling.yaml")
            if path is None
            else Path(path)
        )
        values = _yaml_section(source, "sampling")
        return cls(
            num_random_sites=int(values["num_random_sites"]),
            num_augmentations_per_site=int(values["num_augmentations_per_site"]),
            soap_cosine_distance_threshold=float(
                values["soap_cosine_distance_threshold"]
            ),
            soap_cutoff_A=float(values["soap_cutoff_A"]),
            soap_radial_basis_size=int(values["soap_radial_basis_size"]),
            soap_max_angular_degree=int(values["soap_max_angular_degree"]),
            soap_random_pool_factor=int(values["soap_random_pool_factor"]),
            soap_max_random_pool_tries=int(values["soap_max_random_pool_tries"]),
            soap_vector_norm_epsilon=float(values["soap_vector_norm_epsilon"]),
            soap_allow_count_fallback=bool(values["soap_allow_count_fallback"]),
        )

    def __post_init__(self) -> None:
        """site 수와 augmentation 수가 모두 양의 정수인지 검사한다."""

        if self.num_random_sites < 1:
            raise ValueError("num_random_sites must be positive")
        if self.num_augmentations_per_site < 1:
            raise ValueError("num_augmentations_per_site must be positive")
        if self.soap_cosine_distance_threshold < 0.0:
            raise ValueError("SOAP cosine distance threshold cannot be negative")
        if self.soap_cutoff_A <= 0.0 or self.soap_vector_norm_epsilon <= 0.0:
            raise ValueError("SOAP cutoff and vector epsilon must be positive")
        if self.soap_radial_basis_size < 1 or self.soap_max_angular_degree < 0:
            raise ValueError("SOAP basis sizes must be non-negative and non-empty")
        if self.soap_random_pool_factor < 1 or self.soap_max_random_pool_tries < 1:
            raise ValueError("SOAP random-pool controls must be positive integers")


@dataclass(frozen=True, slots=True)
class AdsorptionValidationConfig:
    """배치 후 geometry 및 저장 전 재생성 검증 설정."""

    clearance_tolerance_A: float
    periodic_image_tolerance_A: float
    verify_exact_rebuild_before_persist: bool

    @classmethod
    def from_yaml(
        cls,
        path: str | Path | None = None,
    ) -> "AdsorptionValidationConfig":
        """validation YAML을 한 번 읽어 immutable 설정을 반환한다."""

        from arcas.config import default_config_path

        source = (
            default_config_path("adsorption/adsorption_validation.yaml")
            if path is None
            else Path(path)
        )
        values = _yaml_section(source, "adsorption_validation")
        return cls(
            clearance_tolerance_A=float(values["clearance_tolerance_A"]),
            periodic_image_tolerance_A=float(values["periodic_image_tolerance_A"]),
            verify_exact_rebuild_before_persist=bool(
                values["verify_exact_rebuild_before_persist"]
            ),
        )

    def __post_init__(self) -> None:
        """두 Cartesian tolerance가 양수인지 검사한다."""

        if (
            min(
                self.clearance_tolerance_A,
                self.periodic_image_tolerance_A,
            )
            <= 0.0
        ):
            raise ValueError("adsorption validation tolerances must be positive")


@dataclass(frozen=True, slots=True)
class AdsorptionAnomalyConfig:
    """흡착 relaxation 뒤의 anomaly 판정에 쓰는 읽기 전용 설정.

    code 2는 거리/공유결합 반지름 합을 사용하며 ``*_multiplier``는 무차원입니다.
    구 ``desorption_height_A``는 과거 구조 복원용으로만 보존합니다. 이 값이 있는
    설정으로 새 판정을 실행하지 않아 과거의 Å 값을 배율로 오해하는 일을 막습니다.
    """

    initial_bond_cutoff_multiplier: float
    dissociation_break_multiplier: float
    desorption_contact_multiplier: float | None
    intercalation_depth_A: float
    surface_reconstruction_cutoff_multiplier: float
    neighborlist_skin_A: float
    desorption_height_A: float | None = None

    @classmethod
    def from_yaml(
        cls,
        path: str | Path | None = None,
    ) -> "AdsorptionAnomalyConfig":
        """anomaly YAML을 한 번 읽어 immutable 설정을 반환한다.

        ``path=None``이면 ``configs/adsorption/anomalies.yaml``을 사용합니다. 실행
        시작 시 한 번 만든 객체를 모든 configuration 판정에 반복해서 전달합니다.
        """

        from arcas.config import default_config_path

        source = (
            default_config_path("adsorption/anomalies.yaml")
            if path is None
            else Path(path)
        )
        return cls.from_dict(_yaml_section(source, "anomalies"))

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AdsorptionAnomalyConfig":
        """YAML/snapshot의 신·구 필드를 구분한다. 수치 검증은 생성자에만 맡긴다."""

        data = dict(values)
        current = "desorption_contact_multiplier" in data
        legacy = "desorption_height_A" in data
        if current == legacy:
            raise ValueError(
                "provide desorption_contact_multiplier or archival desorption_height_A, "
                "not both or neither"
            )
        if legacy:
            data["desorption_contact_multiplier"] = None
        required = {field.name for field in fields(cls)} - {"desorption_height_A"}
        missing = sorted(required.difference(data))
        if missing:
            raise ValueError(f"missing adsorption anomaly fields: {missing}")
        return cls(**data)

    def __post_init__(self) -> None:
        """거리와 multiplier가 물리적으로 사용할 수 있는 범위인지 검사한다."""

        if (self.desorption_contact_multiplier is None) == (
            self.desorption_height_A is None
        ):
            raise ValueError(
                "exactly one of desorption_contact_multiplier and archival "
                "desorption_height_A must have a value"
            )
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name in {
                "desorption_contact_multiplier",
                "desorption_height_A",
            }:
                continue  # 위에서 검사한 사용하지 않는 신·구 탈착 필드만 비어 있을 수 있다.
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise ValueError(f"{field.name} must be a finite number")
            if value < 0.0 or (value == 0.0 and field.name != "neighborlist_skin_A"):
                raise ValueError(f"{field.name} is outside its allowed range")

    def require_contact_multiplier(self) -> float:
        """읽기는 허용한 구설정이 새 평가에 조용히 적용되는 것을 차단한다."""

        if self.desorption_contact_multiplier is None:
            raise ValueError(
                "desorption_height_A is archival only; supply an explicit "
                "desorption_contact_multiplier for a new evaluation"
            )
        return float(self.desorption_contact_multiplier)

    def to_dict(self) -> dict[str, Any]:
        """사용한 탈착 필드만 기록해 높이 값과 무차원 배율이 섞이지 않게 한다."""

        return {
            name: float(value)
            for name, value in asdict(self).items()
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class BondPolicy:
    """입력값: 원자 UID 쌍과 FS fragment의 명시적 반응 규칙.

    기능: 일반 anomaly의 정의를 바꾸지 않고 허용한 결합 변화만 승인한다.
    주의: 수치 문턱은 AdsorptionAnomalyConfig가 소유하며 정책은 화학종 이름을 모른다.
    """

    allowed_breaks: tuple[tuple[str, str], ...] = ()
    allowed_forms: tuple[tuple[str, str], ...] = ()
    required_bonds: tuple[tuple[str, str], ...] = ()
    forbidden_bonds: tuple[tuple[str, str], ...] = ()
    fragments: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "allowed_breaks",
            "allowed_forms",
            "required_bonds",
            "forbidden_bonds",
        ):
            pairs = []
            for pair in getattr(self, name):
                if (
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or any(not isinstance(x, str) or not x.strip() for x in pair)
                    or pair[0] == pair[1]
                ):
                    raise ValueError(
                        f"{name} requires distinct nonempty string UID pairs"
                    )
                pairs.append(tuple(sorted(pair)))
            if len(set(pairs)) != len(pairs):
                raise ValueError(f"duplicate UID pairs in {name}")
            object.__setattr__(self, name, tuple(pairs))
        if any(not isinstance(group, (tuple, list)) for group in self.fragments):
            raise ValueError("fragments require a sequence of UID groups")
        groups = tuple(tuple(group) for group in self.fragments)
        flattened = [uid for group in groups for uid in group]
        if (
            any(not group for group in groups)
            or any(not isinstance(uid, str) or not uid.strip() for uid in flattened)
            or len(set(flattened)) != len(flattened)
        ):
            raise ValueError("fragments must contain distinct nonempty string UIDs")
        object.__setattr__(self, "fragments", groups)
        if set(self.allowed_breaks) & (
            set(self.allowed_forms) | set(self.required_bonds)
        ):
            raise ValueError("allowed_breaks conflict with forms/required bonds")
        if set(self.forbidden_bonds) & (
            set(self.allowed_forms)
            | set(self.required_bonds)
            | set(self.allowed_breaks)
        ):
            raise ValueError("forbidden bonds conflict with reaction/required bonds")
        if set(self.allowed_forms) & set(self.required_bonds):
            raise ValueError("newly formed bonds cannot be required in all states")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "BondPolicy":
        """YAML의 unknown 필드와 잘못된 UID 형식을 조용히 허용하지 않는다."""
        if not isinstance(values, Mapping):
            raise TypeError("bond policy must be a mapping")
        return cls(**dict(values))

    def to_dict(self) -> dict[str, Any]:
        """정책 원문과 같은 UID 배열을 provenance로 남긴다."""
        return {
            key: [list(item) for item in value] for key, value in asdict(self).items()
        }


@dataclass(frozen=True, slots=True)
class AdsorptionConfig:
    """실행 시작 시 한 번 읽어 전체 adsorption 파이프라인에 전달할 설정."""

    sites: SiteConfig
    placement: PlacementConfig
    sampling: SamplingConfig
    validation: AdsorptionValidationConfig
    anomalies: AdsorptionAnomalyConfig | None

    @classmethod
    def from_yaml(cls, root: str | Path | None = None) -> "AdsorptionConfig":
        """``configs`` 루트에서 adsorption YAML들을 각각 한 번 읽는다.

        입력 ``root``는 ``adsorption/``을 포함하는 설정 루트입니다. 출력은 중첩된
        frozen dataclass라 실행 도중 값이 우연히 바뀌지 않습니다.
        """

        from arcas.config import config_root

        base = config_root() if root is None else Path(root)
        adsorption = base / "adsorption"
        return cls(
            sites=SiteConfig.from_yaml(adsorption / "sites.yaml"),
            placement=PlacementConfig.from_yaml(adsorption / "placement.yaml"),
            sampling=SamplingConfig.from_yaml(adsorption / "sampling.yaml"),
            validation=AdsorptionValidationConfig.from_yaml(
                adsorption / "adsorption_validation.yaml"
            ),
            anomalies=AdsorptionAnomalyConfig.from_yaml(adsorption / "anomalies.yaml"),
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AdsorptionConfig":
        """manifest의 config snapshot에서 같은 immutable 설정을 복원한다.

        완전한 snapshot은 현재 YAML 없이 읽습니다. v2에 없던 SOAP 값만 필요한 경우
        보충하고, 기록되지 않은 anomaly는 None으로 남겨 과거 판정 기준을 추정하지 않습니다.
        """

        required = {"sites", "placement", "sampling", "validation"}
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(
                f"adsorption config snapshot is missing sections: {missing}"
            )
        sampling_values = dict(values["sampling"])
        if {field.name for field in fields(SamplingConfig)}.difference(sampling_values):
            sampling_values = {**asdict(SamplingConfig.from_yaml()), **sampling_values}
        anomaly_values = values.get("anomalies")
        return cls(
            sites=SiteConfig(**dict(values["sites"])),
            placement=PlacementConfig(**dict(values["placement"])),
            sampling=SamplingConfig(**sampling_values),
            validation=AdsorptionValidationConfig(**dict(values["validation"])),
            anomalies=(
                None
                if anomaly_values is None
                else AdsorptionAnomalyConfig.from_dict(anomaly_values)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Parquet metadata에 저장 가능한 plain dictionary snapshot을 반환한다."""

        result = asdict(self)
        if self.anomalies is None:
            result.pop("anomalies")
        else:
            result["anomalies"] = self.anomalies.to_dict()
        return result
