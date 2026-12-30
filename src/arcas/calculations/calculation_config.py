"""A read-only YAML configuration shared among three computing engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from arcas.config import default_config_path, load_yaml_mapping


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Equipment, FlashTP, CPU batch, and OOM retry settings.

    This object can be created even in environments where the calculator is not yet installed.
    The actual presence of CUDA is checked when the SevenNet backend is constructed.
    """

    device: str
    gpu_profile_id: str
    flash_tp_enabled: bool
    cpu_batch_size: int
    oom_retry_enabled: bool
    oom_batch_reduction_factor: int
    oom_min_batch_size: int

    def __post_init__(self) -> None:
        """Validate the supported equipment string and positive integer batch value."""

        if self.device != "cpu" and not (
            self.device == "cuda" or self.device.startswith("cuda:")
        ):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")
        if self.device == "cpu" and self.flash_tp_enabled:
            raise ValueError("FlashTP requires an explicit CUDA device")
        if not self.gpu_profile_id.strip():
            raise ValueError("gpu_profile_id cannot be empty")
        if self.cpu_batch_size < 1:
            raise ValueError("cpu_batch_size must be positive")
        if self.oom_batch_reduction_factor < 2:
            raise ValueError("oom_batch_reduction_factor must be at least 2")
        if self.oom_min_batch_size < 1:
            raise ValueError("oom_min_batch_size must be positive")


@dataclass(frozen=True, slots=True)
class SinglePointConfig:
    """A human-readable protocol ID for two single-point calculations."""

    without_forces_protocol_id: str
    with_forces_protocol_id: str

    def __post_init__(self) -> None:
        if not self.without_forces_protocol_id.strip():
            raise ValueError("without_forces_protocol_id cannot be empty")
        if not self.with_forces_protocol_id.strip():
            raise ValueError("with_forces_protocol_id cannot be empty")


@dataclass(frozen=True, slots=True)
class RelaxationConfig:
    """Fixed cell ASE BFGS relaxation setup.

    `fmax_eV_A` is the maximum force threshold for convergence applied only to movable atoms,
    and `trajectory_interval` is the trajectory saving interval per optimizer step.
    """

    protocol_id: str
    optimizer: str
    fmax_eV_A: float
    max_steps: int
    maxstep_A: float
    alpha_eV_A2: float
    trajectory_interval: int
    default_mobility: str

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            raise ValueError("relaxation protocol_id cannot be empty")
        # Only one legacy optimizer has been verified so far; other optimizers will be added
        # when actually needed, along with trajectory/convergence regression tests.
        if self.optimizer != "BFGS":
            raise ValueError("only optimizer='BFGS' is currently supported")
        if self.fmax_eV_A <= 0.0:
            raise ValueError("fmax_eV_A must be positive")
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.maxstep_A <= 0.0:
            raise ValueError("maxstep_A must be positive")
        if self.alpha_eV_A2 <= 0.0:
            raise ValueError("alpha_eV_A2 must be positive")
        if self.trajectory_interval < 1:
            raise ValueError("trajectory_interval must be positive")
        allowed = {
            "none",
            "adsorbate_only",
            "surface_only",
            "surface_and_adsorbate",
            "all",
            "custom",
        }
        if self.default_mobility not in allowed:
            raise ValueError(
                f"unknown default_mobility {self.default_mobility!r}; "
                f"available={tuple(sorted(allowed))}"
            )


@dataclass(frozen=True, slots=True)
class CalculationConfig:
    """A shared global configuration read once at execution start for all three calculation paths."""

    execution: ExecutionConfig
    single_point: SinglePointConfig
    relaxation: RelaxationConfig

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "CalculationConfig":
        """Convert basic or user-defined execution YAML into an immutable configuration.

        If the `path` input is omitted, it reads `configs/calculations/execution.yaml`. The YAML
        is loaded once here, and a returned object is passed to each batch/structure
        calculation.
        """

        source = (
            default_config_path("calculations/execution.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError(
                "unsupported simulation config schema_version: "
                f"{document.get('schema_version')!r}"
            )
        sections = {}
        for name in ("execution", "single_point", "relaxation"):
            value = document.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"simulation YAML requires mapping section {name!r}")
            sections[name] = dict(value)
        return cls(
            execution=ExecutionConfig(**sections["execution"]),
            single_point=SinglePointConfig(**sections["single_point"]),
            relaxation=RelaxationConfig(**sections["relaxation"]),
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CalculationConfig":
        """Restore a configuration snapshot from stored config to recover the same immutable object."""

        required = {"execution", "single_point", "relaxation"}
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(f"simulation config snapshot is missing: {missing}")
        return cls(
            execution=ExecutionConfig(**dict(values["execution"])),
            single_point=SinglePointConfig(**dict(values["single_point"])),
            relaxation=RelaxationConfig(**dict(values["relaxation"])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary to be included in Calculation/Run provenance."""

        return asdict(self)
