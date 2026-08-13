"""표면에너지와 Wulff 정책을 YAML에서 한 번 읽는 immutable 설정."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arcas.config import default_config_path, load_yaml_mapping


@dataclass(frozen=True, slots=True)
class GammaConfig:
    """대칭 Slab 표면에너지 식과 단위변환 설정."""

    surfaces_per_slab: int
    eV_A2_to_J_m2: float

    def __post_init__(self) -> None:
        if self.surfaces_per_slab < 1:
            raise ValueError("surfaces_per_slab must be positive")
        if self.eV_A2_to_J_m2 <= 0.0:
            raise ValueError("eV_A2_to_J_m2 must be positive")


@dataclass(frozen=True, slots=True)
class WulffConfig:
    """Miller 열거, 동률 표기와 Wulff 수치 판정 설정.

    주의
    ----
    대표 γ 를 걸러내는 최소 문턱값은 없다. γ < 0 은 개별 값을 버리는 대신 그 Bulk 전체의
    Wulff 를 만들지 않는 것으로 처리하며, 그 판정은 설정이 아니라 물리 규칙이므로
    :mod:`arcas.properties.wulff` 에 고정되어 있다.
    """

    max_miller_index: int
    miller_equivalence_tolerance: float
    reciprocal_symmetry_symprec: float
    tie_tolerance_J_m2: float
    on_wulff_tolerance_J_m2: float
    stable_area_fraction_tolerance: float
    area_fraction_sum_min: float
    area_fraction_sum_max: float
    r_trigonal_spacegroups: tuple[int, ...]
    rhombohedral_length_tolerance_A: float
    conventional_to_primitive_matrix: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.max_miller_index < 1:
            raise ValueError("max_miller_index must be positive")
        positive = (
            self.miller_equivalence_tolerance,
            self.reciprocal_symmetry_symprec,
            self.tie_tolerance_J_m2,
            self.on_wulff_tolerance_J_m2,
            self.stable_area_fraction_tolerance,
            self.rhombohedral_length_tolerance_A,
        )
        if min(positive) <= 0.0:
            raise ValueError("Wulff tolerances must be positive")
        if not 0.0 < self.area_fraction_sum_min < self.area_fraction_sum_max:
            raise ValueError("invalid Wulff area-fraction sum bounds")
        if not self.r_trigonal_spacegroups:
            raise ValueError("r_trigonal_spacegroups cannot be empty")
        matrix = np.asarray(self.conventional_to_primitive_matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("conventional_to_primitive_matrix must be finite 3x3")

    @property
    def transformation_matrix(self) -> np.ndarray:
        """R-trigonal 변환행렬을 새 NumPy 배열로 반환합니다."""

        return np.asarray(self.conventional_to_primitive_matrix, dtype=float)


@dataclass(frozen=True, slots=True)
class StabilityConfig:
    """bulk energy-above-hull 판정 문턱값.

    입력값
    ------
    stable_threshold_eV_atom
        이 값 이하의 ``e_above_hull``을 안정으로 본다. 수치 잡음만 허용하는 작은 값이다.
    metastable_threshold_eV_atom
        이 값 이하를 준안정으로 본다. 문헌에서 흔히 쓰는 0.1 eV/atom이 기본값이다.

    주의
    ----
    hull reference(PBE DFT)와 SevenNet ``mpa``의 눈금 차이는 실측 표준편차 0.0106 eV/atom
    이다. 문턱값이 그보다 작으면 판정이 계산 잡음에 좌우된다.
    """

    stable_threshold_eV_atom: float
    metastable_threshold_eV_atom: float

    def __post_init__(self) -> None:
        if self.stable_threshold_eV_atom < 0.0:
            raise ValueError("stable_threshold_eV_atom must not be negative")
        if self.metastable_threshold_eV_atom < self.stable_threshold_eV_atom:
            raise ValueError(
                "metastable_threshold_eV_atom must not be smaller than "
                "stable_threshold_eV_atom"
            )


@dataclass(frozen=True, slots=True)
class PropertyConfig:
    """한 실행 전체에 전달할 gamma/Wulff/stability 설정 묶음."""

    gamma: GammaConfig
    wulff: WulffConfig
    stability: StabilityConfig

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "PropertyConfig":
        """기본 ``configs/properties/gamma_wulff.yaml`` 또는 지정 파일을 읽습니다."""

        source = (
            default_config_path("properties/gamma_wulff.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError("unsupported analysis config schema_version")
        gamma_values = document.get("gamma")
        wulff_values = document.get("wulff")
        stability_values = document.get("stability")
        if (
            not isinstance(gamma_values, dict)
            or not isinstance(wulff_values, dict)
            or not isinstance(stability_values, dict)
        ):
            raise ValueError(
                "analysis YAML requires gamma, wulff and stability mappings"
            )
        wulff_values = dict(wulff_values)
        wulff_values["r_trigonal_spacegroups"] = tuple(
            int(value) for value in wulff_values["r_trigonal_spacegroups"]
        )
        wulff_values["conventional_to_primitive_matrix"] = tuple(
            tuple(float(value) for value in row)
            for row in wulff_values["conventional_to_primitive_matrix"]
        )
        return cls(
            gamma=GammaConfig(**gamma_values),
            wulff=WulffConfig(**wulff_values),
            stability=StabilityConfig(**dict(stability_values)),
        )
