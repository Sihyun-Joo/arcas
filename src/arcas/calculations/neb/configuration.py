"""NEB numerical settings are read from YAML and are not modified during execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from arcas.config.checksums import file_sha256
from arcas.config.loader import default_config_path, load_yaml_mapping


def _positive(value, name: str, *, integer: bool = False) -> None:
    """Do not allow bool or NaN as numerical inputs."""
    if isinstance(value, bool) or (integer and not isinstance(value, int)):
        raise ValueError(
            f"{name} must be a positive {'integer' if integer else 'number'}"
        )
    if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True, slots=True)
class NEBStageConfig:
    """MDMin step setup to exclude hidden ASE defaults."""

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
    """Fixed-cell band contract independent of backend.

    Function: Prevents native VASP from using SevenNet's electronic state constraints and
    optimizer settings. Returns: immutable numerical settings shared between input preparation
    and validation.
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
        """Preserve the existing YAML values unchanged without modifying default values or physical
        policies.
        """
        return cls(**{key: getattr(config, key) for key in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class IDPPConfig:
    """A neutral setup that accepts only explicit numerical values required for IDPP.

    Note: The IDPP objective function is not a physical energy and does not require an
    electronic calculator.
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
        """Pass the existing IDPP YAML with the same MDMin numerical values."""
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
    """Input: separate NEB YAML. Output: immutable numerical and save interval agreement.

    Note: This setting does not handle electrostatic potential or spin control, nor endpoint
    automatic relaxation.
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
        """Read YAML once at function call start and reject unknown keys."""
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
