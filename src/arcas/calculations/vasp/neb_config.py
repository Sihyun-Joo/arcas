"""Native VASP stage setup. Physical values are owned only by the campaign YAML."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from arcas.config.loader import load_yaml_mapping

_IOPT = {"quick_min": 3, "fire": 7}


def _positive(value: Any, name: str) -> float:
    """Validate whether a given value is not accepted as a physical quantity for non-physical numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return float(value)


def _integer(value: Any, name: str, minimum: int) -> int:
    """Do not implicitly convert YAML integers from float/bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    """Do not silently discard typo or double ownership tags."""
    if set(data) != expected:
        raise ValueError(
            f"{name} keys: missing={sorted(expected - set(data))}, unknown={sorted(set(data) - expected)}"
        )


@dataclass(frozen=True, slots=True)
class StageConfig:
    """Common optimizer budget for ordinary/CI. Changes to enabled do not constitute physical setup
    changes.
    """

    enabled: bool
    fmax: float
    max_steps: int
    optimizer: str
    timestep: float
    maxmove: float

    def __post_init__(self) -> None:
        """Allow only within valid ranges and supported native optimizers."""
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
        """Expose the NEB configuration fields through typed properties."""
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
        """Compute the native attempt by subtracting the consumption from the total budget.

        Errors and notes
        ----------------
        Stages that have exhausted their budget are not repeated with a new NSW. This value is
        not an ASE optimizer state.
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
    """Numerical settings for an NEB band, independent of the storage and scheduling layers."""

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
    # If the IS→FS mobile atom displacement exceeds this value, a warning is issued during the
    # preparation stage (indicating mixing of surface motion with the barrier band). None
    # indicates the old campaign without a key (prior to pin 2026-11-08), which disables
    # warnings but retains records.
    endpoint_displacement_warning_A: float | None

    def __post_init__(self) -> None:
        """Reject campaigns that are ambiguous or infinite."""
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
        """Validate flat computation-specific settings. The workflow resolves the campaign into this form."""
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
                # Previous campaign's pinned YAML does not have this key. For backward
                # compatibility, if missing, set to None (suppress warning).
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
        """Read a dedicated YAML for numerical duplication calculation without default."""
        return cls.from_mapping(load_yaml_mapping(path))


def rank_layout(
    total_ranks: int, n_images_total: int | None, resources: Mapping[str, int]
) -> dict[str, int]:
    """Check for contradictions between image MPI partitioning and NCORE/NPAR/KPAR before submission."""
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
