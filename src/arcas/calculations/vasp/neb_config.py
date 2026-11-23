"""Native VASP stage 설정. 물리 수치는 campaign YAML만 소유한다."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from arcas.config.loader import load_yaml_mapping

_IOPT = {"quick_min": 3, "fire": 7}


def _positive(value: Any, name: str) -> float:
    """bool·비유한 수를 물리 수치로 받아들이지 않기 위한 공통 검사."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _integer(value: Any, name: str, minimum: int) -> int:
    """YAML 정수를 float/bool에서 암묵 변환하지 않는다."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    """오타나 이중 소유 태그를 조용히 버리지 않는다."""
    if set(data) != expected:
        raise ValueError(
            f"{name} keys: missing={sorted(expected - set(data))}, unknown={sorted(set(data) - expected)}"
        )


@dataclass(frozen=True, slots=True)
class StageConfig:
    """ordinary/CI 공통 optimizer 예산. enabled 변경은 물리 설정 변경이 아니다."""

    enabled: bool
    fmax: float
    max_steps: int
    optimizer: str
    timestep: float
    maxmove: float

    def __post_init__(self) -> None:
        """유효 범위와 지원된 native optimizer만 허용한다."""
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        _positive(self.fmax, "fmax")
        _integer(self.max_steps, "max_steps", 1)
        if self.optimizer not in _IOPT:
            raise ValueError(f"unsupported native optimizer: {self.optimizer}")
        _positive(self.timestep, "timestep")
        _positive(self.maxmove, "maxmove")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "StageConfig":
        """계획서 단위 필드명을 짧은 typed 속성으로 해석한다."""
        _keys(
            data,
            {
                "enabled",
                "fmax_eV_A",
                "max_steps",
                "optimizer",
                "optimizer_parameters",
                "max_move_A",
            },
            "stage",
        )
        parameters = data["optimizer_parameters"]
        if not isinstance(parameters, Mapping):
            raise TypeError("optimizer_parameters must be mapping")
        _keys(parameters, {"TIMESTEP"}, "optimizer_parameters")
        return cls(
            data["enabled"],
            data["fmax_eV_A"],
            data["max_steps"],
            str(data["optimizer"]),
            parameters["TIMESTEP"],
            data["max_move_A"],
        )

    def incar(
        self, *, n_images_total: int, spring: float, climbing: bool, consumed_steps: int
    ) -> dict[str, Any]:
        """총예산에서 소비량을 빼 native attempt 입력만 파생한다.

        오류/주의
        ---------
        예산을 다 쓴 stage는 새 NSW로 반복하지 않습니다. 이 값은 ASE optimizer state가 아닙니다.
        """
        _integer(n_images_total, "n_images_total", 3)
        _integer(consumed_steps, "consumed_steps", 0)
        _positive(spring, "spring")
        remaining = self.max_steps - consumed_steps
        if remaining <= 0:
            raise ValueError("stage budget exhausted")
        if not self.enabled:
            raise ValueError("cannot render disabled stage")
        return {
            "IMAGES": n_images_total - 2,
            "LCLIMB": bool(climbing),
            "ICHAIN": 0,
            "IBRION": 3,
            "POTIM": 0,
            "ISIF": 2,
            "IOPT": _IOPT[self.optimizer],
            "SPRING": -spring,
            "EDIFFG": -self.fmax,
            "NSW": remaining,
            "TIMESTEP": self.timestep,
            "MAXMOVE": self.maxmove,
        }


@dataclass(frozen=True, slots=True)
class BandConfig:
    """계산 계층의 band 수치 계약. repository·PBS 정보는 받지 않는다."""

    n_images_total: int
    spring: float
    ordinary: StageConfig
    climbing: StageConfig
    endpoint_fmax: float
    endpoint_max_steps: int
    endpoint_potim: float
    cell_tolerance_A: float
    fixed_tolerance_A: float
    collision_fraction: float
    max_displacement_A: float
    energy_tie_eV: float
    raw_force_source: str
    matched_energy_tolerance_eV: float
    native_output_position_tolerance_A: float
    native_unwrap_maximum_displacement_A: float
    # IS→FS mobile 원자 변위가 이 값을 넘으면 준비 단계에서 경고만 한다(장벽 밴드에 표면 이동이 섞이는 신호).
    # None은 키가 없는 옛 campaign(2026-11-08 이전 pin)으로, 경고를 끄되 기록은 남긴다.
    endpoint_displacement_warning_A: float | None

    def __post_init__(self) -> None:
        """모호하거나 무한한 campaign을 실행 전에 거부한다."""
        _integer(self.n_images_total, "n_images_total", 3)
        _integer(self.endpoint_max_steps, "endpoint_max_steps", 1)
        if not isinstance(self.ordinary, StageConfig) or not isinstance(
            self.climbing, StageConfig
        ):
            raise TypeError("ordinary/climbing must be StageConfig")
        if not (self.ordinary.enabled or self.climbing.enabled):
            raise ValueError("at least one NEB stage must be enabled")
        for name in (
            "spring",
            "endpoint_fmax",
            "endpoint_potim",
            "cell_tolerance_A",
            "fixed_tolerance_A",
            "collision_fraction",
            "max_displacement_A",
            "energy_tie_eV",
        ):
            _positive(getattr(self, name), name)
        _positive(self.matched_energy_tolerance_eV, "matched_energy_tolerance_eV")
        _positive(
            self.native_output_position_tolerance_A,
            "native_output_position_tolerance_A",
        )
        _positive(
            self.native_unwrap_maximum_displacement_A,
            "native_unwrap_maximum_displacement_A",
        )
        if self.endpoint_displacement_warning_A is not None:
            _positive(
                self.endpoint_displacement_warning_A, "endpoint_displacement_warning_A"
            )
        if self.raw_force_source != "raw_or_matched_static":
            raise ValueError("final_force_evidence must be raw_or_matched_static")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "BandConfig":
        """평탄한 계산 전용 설정을 검증한다. workflow가 campaign을 이 형태로 resolve한다."""
        if "calculation" in data:
            calculation = data["calculation"]
            neb = calculation["neb"]
            endpoints = calculation["endpoints"]
            validation = data["validation"]
            data = {
                "n_images_total": neb["n_images_total"],
                "spring": neb["spring_eV_A2"],
                "ordinary": neb["ordinary"],
                "climbing": neb["climbing"],
                "endpoint_fmax": endpoints["fmax_eV_A"],
                "endpoint_max_steps": endpoints["max_steps"],
                "endpoint_potim": endpoints["optimizer_parameters"]["POTIM"],
                "cell_tolerance_A": validation["cell_tolerance_A"],
                "fixed_tolerance_A": validation["fixed_position_tolerance_A"],
                "collision_fraction": validation[
                    "minimum_pair_distance_fraction_of_covalent_sum"
                ],
                "max_displacement_A": validation[
                    "maximum_adjacent_mobile_displacement_A"
                ],
                "energy_tie_eV": validation["energy_order_tolerance_eV"],
                "raw_force_source": validation["final_force_evidence"],
                "matched_energy_tolerance_eV": validation[
                    "matched_energy_tolerance_eV"
                ],
                "native_output_position_tolerance_A": validation[
                    "native_output_position_tolerance_A"
                ],
                "native_unwrap_maximum_displacement_A": validation[
                    "native_unwrap_maximum_displacement_A"
                ],
                # 옛 campaign의 pin된 YAML에는 이 키가 없다. 재개 호환을 위해 없으면 None(경고 끔).
                "endpoint_displacement_warning_A": validation.get(
                    "maximum_endpoint_mobile_displacement_A"
                ),
            }
        names = set(cls.__dataclass_fields__)
        _keys(data, names, "band")
        values = dict(data)
        for name in ("ordinary", "climbing"):
            if isinstance(values[name], Mapping):
                values[name] = StageConfig.from_mapping(values[name])
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BandConfig":
        """수치 중복 default 없이 계산 전용 YAML을 읽는다."""
        return cls.from_mapping(load_yaml_mapping(path))


def rank_layout(
    total_ranks: int, n_images_total: int | None, resources: Mapping[str, int]
) -> dict[str, int]:
    """이미지 MPI 분할과 NCORE/NPAR/KPAR 모순을 제출 전에 검사한다."""
    _integer(total_ranks, "total_ranks", 1)
    if n_images_total is not None:
        _integer(n_images_total, "n_images_total", 3)
    if set(resources) - {"NCORE", "KPAR", "NPAR"}:
        raise ValueError("only NCORE/KPAR/NPAR are runtime tags")
    if "NCORE" in resources and "NPAR" in resources:
        raise ValueError("NCORE and NPAR cannot both own rank layout")
    for key, value in resources.items():
        _integer(value, key, 1)
    moving = 1 if n_images_total is None else n_images_total - 2
    if total_ranks % moving:
        raise ValueError("total ranks are not divisible by moving image count")
    per_image = total_ranks // moving
    kpar = resources.get("KPAR", 1)
    if per_image % kpar:
        raise ValueError("KPAR does not divide ranks per image")
    group = per_image // kpar
    for key in ("NCORE", "NPAR"):
        if group % resources.get(key, 1):
            raise ValueError(f"{key} does not divide image/kpoint ranks")
    return dict(resources)
