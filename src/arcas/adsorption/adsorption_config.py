"""Read-only YAML configuration shared between adsorption site exploration and a single slab setup."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, Mapping


def _yaml_section(path: Path, section: str) -> Mapping[str, Any]:
    """Return a requested top-level section from a YAML file.

    The input consists of a YAML path and a section name, and the output is the mapping of the
    specified section. If the section does not exist or is not a dictionary, a ValueError is
    raised instead of silently using incorrect settings.
    """

    from arcas.config import load_yaml_mapping

    document = load_yaml_mapping(path)
    values = document.get(section)
    if not isinstance(values, dict):
        raise ValueError(f"YAML must contain a {section!r} mapping: {path}")
    return values


@dataclass(frozen=True, slots=True)
class SiteConfig:
    """Numerical options for site search algorithm.

    All values are read from ``configs/adsorption/sites.yaml`` and cannot be modified after
    object creation. The distance tolerance is in Å, and ``wrap_epsilon_frac`` is dimensionless.
    """

    random_oversampling_factor: float
    inplane_vector_tolerance_A: float
    coordinate_match_tolerance_A: float
    wrap_epsilon_frac: float
    central_cell_tolerance_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SiteConfig":
        """Return a immutable site configuration by reading YAML once.

        If ``path=None``, reads the ARCAS default ``configs/adsorption/sites.yaml``. Providing a
        user-defined path allows using a different configuration with the same schema.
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
        """Check that both the sampling interval and all tolerances are positive."""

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
    """A configuration for placing a single adsorbate at a site."""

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
        """Return a immutable placement configuration by reading YAML once.

        If the `path` input is omitted, the default placement YAML is used. When the returned
        object is passed repeatedly to multiple site configurations, each function does not
        re-read the YAML.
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
        """Check the distance, numerical options, and angle range automatically."""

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
    """A top-level sampling setup that iterates over multiple sites and augmentations."""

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
        """Return a immutable configuration from a single YAML read."""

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
        """Verify that both the site number and augmentation number are positive integers."""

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
    """Post-configuration geometry and pre-save regeneration verification setup."""

    clearance_tolerance_A: float
    periodic_image_tolerance_A: float
    verify_exact_rebuild_before_persist: bool

    @classmethod
    def from_yaml(
        cls,
        path: str | Path | None = None,
    ) -> "AdsorptionValidationConfig":
        """Return a immutable configuration from a single validation YAML read."""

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
        """Check that both Cartesian tolerances are positive."""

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
    """Read-only settings for anomaly detection after adsorption relaxation.

    Code 2 uses the sum of distance/share-bond radius; `*_multiplier` is dimensionless. The
    structure `desorption_height_A` is preserved solely for past structure recovery. Executing a
    new evaluation with a setting containing this value prevents misinterpretation of past Å
    values as a scaling factor.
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
        """Return a immutable configuration from a single anomaly YAML read.

        If `path` is None, it uses `configs/adsorption/anomalies.yaml`. A single object created
        at startup is passed repeatedly to all configuration evaluations.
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
        """Distinguish between new and old fields in a YAML/snapshot. Numerical verification is delegated
        to the constructor.
        """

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
        """Check whether the distance and multiplier are within physically usable ranges."""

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
                continue  # Only the unused old-to-new detachment fields checked above can be empty.
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise ValueError(f"{field.name} must be a finite number")
            if value < 0.0 or (value == 0.0 and field.name != "neighborlist_skin_A"):
                raise ValueError(f"{field.name} is outside its allowed range")

    def require_contact_multiplier(self) -> float:
        """Prevent silent application of a read-allowed configuration to a new evaluation."""

        if self.desorption_contact_multiplier is None:
            raise ValueError(
                "desorption_height_A is archival only; supply an explicit "
                "desorption_contact_multiplier for a new evaluation"
            )
        return float(self.desorption_contact_multiplier)

    def to_dict(self) -> dict[str, Any]:
        """Record only the adsorption/desorption fields used to prevent height values and dimensionless
        scaling factors from being mixed.
        """

        return {
            name: float(value)
            for name, value in asdict(self).items()
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class BondPolicy:
    """Atomic UID pairs and explicit reaction rules for an FS fragment.

    Function: Allows only bond changes while preserving the original definition of anomaly;
    note: the numerical threshold is owned by AdsorptionAnomalyConfig and the policy is unaware
    of chemical species names.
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
        """Reject unknown fields in YAML and invalid UID formats silently."""
        if not isinstance(values, Mapping):
            raise TypeError("bond policy must be a mapping")
        return cls(**dict(values))

    def to_dict(self) -> dict[str, Any]:
        """Record the provenance with a UID array identical to the original policy."""
        return {
            key: [list(item) for item in value] for key, value in asdict(self).items()
        }


@dataclass(frozen=True, slots=True)
class AdsorptionConfig:
    """Initial configuration read at execution start and passed to the entire adsorption pipeline."""

    sites: SiteConfig
    placement: PlacementConfig
    sampling: SamplingConfig
    validation: AdsorptionValidationConfig
    anomalies: AdsorptionAnomalyConfig | None

    @classmethod
    def from_yaml(cls, root: str | Path | None = None) -> "AdsorptionConfig":
        """Read each adsorption YAML file once from the configs root.

        The input ``root`` is a configuration root containing ``adsorption/``. The output is a
        nested frozen dataclass, ensuring values do not accidentally change during execution.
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
        """Restore the immutable settings from the config snapshot of manifest.

        A complete snapshot is read without relying on current YAML. Only SOAP values that were
        absent in v2 are supplemented, and unrecorded anomalies remain as None, without
        inferring past judgment criteria.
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
        """Return a plain dictionary snapshot storable in Parquet metadata."""

        result = asdict(self)
        if self.anomalies is None:
            result.pop("anomalies")
        else:
            result["anomalies"] = self.anomalies.to_dict()
        return result
