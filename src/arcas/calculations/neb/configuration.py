"""NEB 수치 설정은 YAML에서 읽고 실행 중에는 변경하지 않는다."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from arcas.config.checksums import file_sha256
from arcas.config.loader import default_config_path, load_yaml_mapping


def _positive(value, name: str, *, integer: bool = False) -> None:
    """bool과 NaN을 수치 설정으로 잘못 허용하지 않는다."""
    if isinstance(value, bool) or (integer and not isinstance(value, int)):
        raise ValueError(
            f"{name} must be a positive {'integer' if integer else 'number'}"
        )
    if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True, slots=True)
class NEBStageConfig:
    """입력값: MDMin 단계 설정. 기능: 숨은 ASE 기본값을 배제한다."""

    stage_id: str
    stage_type: str
    fmax_eV_A: float
    max_steps: int
    dt: float
    maxstep_A: float

    def __post_init__(self) -> None:
        if not self.stage_id or self.stage_type not in {"idpp", "ordinary", "climbing"}:
            raise ValueError("stage requires an ID and supported stage_type")
        if not self.stage_id.replace("_", "").replace("-", "").isalnum():
            raise ValueError("stage_id must be a safe alphanumeric token")
        for key in ("fmax_eV_A", "dt", "maxstep_A"):
            _positive(getattr(self, key), key)
        _positive(self.max_steps, "max_steps", integer=True)


@dataclass(frozen=True, slots=True)
class BandConfig:
    """입력값: backend와 무관한 고정-cell band 계약.

    기능: native VASP가 SevenNet 전자상태 제한과 optimizer 설정을 빌리지 않게 한다.
    반환값: 입력 준비/검증이 공유하는 immutable 수치 설정.
    """

    n_images_total: int
    cell_tolerance_A: float
    position_tolerance_A: float
    duplicate_tolerance_A: float
    periodic_branch_tolerance_A: float
    periodic_policy: str

    def __post_init__(self) -> None:
        _positive(self.n_images_total, "n_images_total", integer=True)
        if self.n_images_total < 3:
            raise ValueError("band requires at least three total images")
        for name in (
            "cell_tolerance_A",
            "position_tolerance_A",
            "duplicate_tolerance_A",
            "periodic_branch_tolerance_A",
        ):
            _positive(getattr(self, name), name)
        if self.periodic_policy not in {"explicit", "per_atom_mic"}:
            raise ValueError("unsupported periodic_policy")

    @classmethod
    def from_neb(cls, config: "NEBConfig") -> "BandConfig":
        """기존 YAML 값을 그대로 옮겨 기본 수치나 물리 정책을 바꾸지 않는다."""
        return cls(**{key: getattr(config, key) for key in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class IDPPConfig:
    """입력값: IDPP에 필요한 명시적 수치만 받는 중립 설정.

    주의: IDPP 목적함수는 물리 에너지가 아니며 electronic calculator를 요구하지 않는다.
    """

    method: str
    spring_eV_A2: float
    fmax_eV_A: float
    max_steps: int
    dt: float
    maxstep_A: float
    mic: bool

    def __post_init__(self) -> None:
        if self.method not in {"improvedtangent", "aseneb"}:
            raise ValueError("unsupported IDPP NEB method")
        for name in ("spring_eV_A2", "fmax_eV_A", "dt", "maxstep_A"):
            _positive(getattr(self, name), name)
        _positive(self.max_steps, "max_steps", integer=True)
        if not isinstance(self.mic, bool):
            raise ValueError("IDPP mic must be boolean")

    @classmethod
    def from_neb(cls, config: "NEBConfig") -> "IDPPConfig":
        """기존 IDPP YAML을 같은 MDMin 수치로 전달한다."""
        stage = config.idpp
        return cls(
            config.method,
            config.spring_eV_A2,
            stage.fmax_eV_A,
            stage.max_steps,
            stage.dt,
            stage.maxstep_A,
            config.idpp_mic,
        )


@dataclass(frozen=True, slots=True)
class NEBConfig:
    """입력값: 별도 NEB YAML. 반환값: immutable 수치·저장주기 계약.

    주의: 전위·spin 제어와 endpoint 자동 relaxation은 이 설정의 역할이 아니다.
    """

    protocol_id: str
    n_images_total: int
    method: str
    spring_eV_A2: float
    endpoint_fmax_eV_A: float
    cell_tolerance_A: float
    position_tolerance_A: float
    duplicate_tolerance_A: float
    periodic_branch_tolerance_A: float
    evaluation_energy_tolerance_eV: float
    evaluation_force_tolerance_eV_A: float
    periodic_policy: str
    idpp_enabled: bool
    idpp_on_seed: bool
    idpp_mic: bool
    continue_on_step_limit: bool
    trajectory_interval_steps: int
    checkpoint_interval_steps: int
    idpp: NEBStageConfig
    stages: tuple[NEBStageConfig, ...]
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            raise ValueError("protocol_id cannot be empty")
        _positive(self.n_images_total, "n_images_total", integer=True)
        if self.n_images_total < 3:
            raise ValueError("NEB requires at least three total images")
        if self.method not in {"improvedtangent", "aseneb"}:
            raise ValueError("v1 supports improvedtangent or aseneb")
        for name in (
            "spring_eV_A2",
            "endpoint_fmax_eV_A",
            "cell_tolerance_A",
            "position_tolerance_A",
            "duplicate_tolerance_A",
            "periodic_branch_tolerance_A",
            "evaluation_energy_tolerance_eV",
            "evaluation_force_tolerance_eV_A",
        ):
            _positive(getattr(self, name), name)
        for name in ("trajectory_interval_steps", "checkpoint_interval_steps"):
            _positive(getattr(self, name), name, integer=True)
        for name in (
            "idpp_enabled",
            "idpp_on_seed",
            "idpp_mic",
            "continue_on_step_limit",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.periodic_policy not in {"explicit", "per_atom_mic"}:
            raise ValueError("unsupported periodic_policy")
        object.__setattr__(self, "stages", tuple(self.stages))
        if self.idpp.stage_type != "idpp" or not self.stages:
            raise ValueError("one IDPP profile and physical stages are required")
        if self.stages[0].stage_type != "ordinary":
            raise ValueError("the first physical stage must be ordinary")
        if any(s.stage_type != "climbing" for s in self.stages[1:]):
            raise ValueError("only climbing stages may follow ordinary")
        ids = [self.idpp.stage_id] + [s.stage_id for s in self.stages]
        if len(set(ids)) != len(ids):
            raise ValueError("stage_id values must be unique")

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "NEBConfig":
        """YAML은 호출 시작에 한 번만 읽으며 unknown key는 거부한다."""
        source = (
            default_config_path("calculations/neb.yaml") if path is None else Path(path)
        )
        data = load_yaml_mapping(source)
        data.update(
            source_path=str(source.resolve()), source_sha256=file_sha256(source)
        )
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "NEBConfig":
        data = dict(values)
        version = data.pop("schema_version", 1)
        if type(version) is not int or version != 1:
            raise ValueError("unsupported NEB configuration schema_version")
        data["idpp"] = NEBStageConfig(**dict(data["idpp"]))
        data["stages"] = tuple(NEBStageConfig(**dict(x)) for x in data["stages"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, **asdict(self)}
