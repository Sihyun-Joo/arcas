"""Immutable structure setup sharing a single read from bulk to slab.

Dependencies of this leaf module in ``structures``
--------------------------------------------------
This module collects all ``*Config`` dataclasses from ``structures`` in a single place. It does
not import any modules from the same package, ensuring that other modules always depend on
``settings`` in a single direction.

```text
structure_config.py             ← Leaf module independent of the other structure modules
   ↑        ↑        ↑
bulk   builders   tagging   terminations   canonicalize   structure_validation ...
```

When used together in a module that uses the Config class, it causes a circular import between
`settings ↔ that module`, leading to a blurred hierarchy. On 2026-08-06, `SlabBuildConfig`
(builders), `BulkConfig` (bulk), `TerminationConfig` (terminations), and `SurfaceTaggingConfig`
(tagging) were moved here.

Rule: A new ``*Config`` must be added to this file. ``tests/unit/structures/test_layering.py``
automatically enforces this rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping


def _section(path: Path, name: str) -> Mapping[str, Any]:
    from arcas.config import load_yaml_mapping

    document = load_yaml_mapping(path)
    values = document.get(name)
    if not isinstance(values, dict):
        raise ValueError(f"YAML must contain a {name!r} mapping: {path}")
    return values


@dataclass(frozen=True, slots=True)
class StructureValidationConfig:
    """Common geometry validation and numerical zero detection settings."""

    zero_length_A: float
    zero_volume_A3: float
    canonical_frame_tolerance_A: float
    duplicate_atom_tolerance_A: float
    lattice_determinant_tolerance: float
    #: Ratio of allowed empty space between the slab ceiling and the top atom relative to `c_z`.
    #: For a central cut, this is half the gap, so the upper limit is 0.5.
    max_top_gap_fraction: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "StructureValidationConfig":
        from arcas.config import default_config_path

        source = (
            default_config_path("structures/structure_validation.yaml")
            if path is None
            else Path(path)
        )
        values = _section(source, "structure_validation")
        return cls(
            **{field: float(values[field]) for field in cls.__dataclass_fields__}
        )

    def __post_init__(self) -> None:
        positive = (
            self.zero_length_A,
            self.zero_volume_A3,
            self.canonical_frame_tolerance_A,
            self.duplicate_atom_tolerance_A,
            self.lattice_determinant_tolerance,
        )
        if min(positive) <= 0.0:
            raise ValueError("validation tolerances must be positive")


@dataclass(frozen=True, slots=True)
class OrientationConfig:
    """Miller orientation, reduction, and canonical origin setup."""

    canonicalize_c_origin: bool
    max_normal_search: int
    c_origin_decimals: int
    inplane_candidate_decimals: int
    c_candidate_decimals: int
    same_plane_tolerance_frac: float
    translation_tolerance_frac: float
    c_alignment_tolerance_frac: float
    c_boundary_tolerance_frac: float
    site_dedup_tolerance_frac: float
    zero_vector_tolerance_A: float
    independence_sine_tolerance: float
    gauss_max_iterations: int
    gauss_improvement_tolerance_A: float
    density_relative_tolerance: float
    density_absolute_tolerance: float
    surface_normal_tolerance_deg: float
    matrix_allclose_rtol: float
    matrix_allclose_atol_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "OrientationConfig":
        from arcas.config import default_config_path

        source = (
            default_config_path("structures/orientation.yaml")
            if path is None
            else Path(path)
        )
        values = _section(source, "orientation")
        return cls(
            canonicalize_c_origin=bool(values["canonicalize_c_origin"]),
            max_normal_search=int(values["max_normal_search"]),
            c_origin_decimals=int(values["c_origin_decimals"]),
            inplane_candidate_decimals=int(values["inplane_candidate_decimals"]),
            c_candidate_decimals=int(values["c_candidate_decimals"]),
            same_plane_tolerance_frac=float(values["same_plane_tolerance_frac"]),
            translation_tolerance_frac=float(values["translation_tolerance_frac"]),
            c_alignment_tolerance_frac=float(values["c_alignment_tolerance_frac"]),
            c_boundary_tolerance_frac=float(values["c_boundary_tolerance_frac"]),
            site_dedup_tolerance_frac=float(values["site_dedup_tolerance_frac"]),
            zero_vector_tolerance_A=float(values["zero_vector_tolerance_A"]),
            independence_sine_tolerance=float(values["independence_sine_tolerance"]),
            gauss_max_iterations=int(values["gauss_max_iterations"]),
            gauss_improvement_tolerance_A=float(
                values["gauss_improvement_tolerance_A"]
            ),
            density_relative_tolerance=float(values["density_relative_tolerance"]),
            density_absolute_tolerance=float(values["density_absolute_tolerance"]),
            surface_normal_tolerance_deg=float(values["surface_normal_tolerance_deg"]),
            matrix_allclose_rtol=float(values["matrix_allclose_rtol"]),
            matrix_allclose_atol_A=float(values["matrix_allclose_atol_A"]),
        )

    def __post_init__(self) -> None:
        if self.max_normal_search < 1 or self.gauss_max_iterations < 1:
            raise ValueError("orientation search and iteration counts must be positive")
        if (
            min(
                self.c_origin_decimals,
                self.inplane_candidate_decimals,
                self.c_candidate_decimals,
            )
            < 1
        ):
            raise ValueError("orientation decimal settings must be positive")
        tolerances = (
            self.same_plane_tolerance_frac,
            self.translation_tolerance_frac,
            self.c_alignment_tolerance_frac,
            self.c_boundary_tolerance_frac,
            self.site_dedup_tolerance_frac,
            self.zero_vector_tolerance_A,
            self.independence_sine_tolerance,
            self.gauss_improvement_tolerance_A,
            self.density_relative_tolerance,
            self.density_absolute_tolerance,
            self.surface_normal_tolerance_deg,
            self.matrix_allclose_rtol,
            self.matrix_allclose_atol_A,
        )
        if min(tolerances) <= 0.0:
            raise ValueError("orientation tolerances must be positive")


@dataclass(frozen=True, slots=True)
class IdentityConfig:
    """Deterministic atom UID sorting and string format configuration."""

    atom_order_decimals: int
    atom_uid_serial_width: int

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "IdentityConfig":
        from arcas.config import default_config_path

        source = (
            default_config_path("structures/identity.yaml")
            if path is None
            else Path(path)
        )
        values = _section(source, "identity")
        return cls(
            atom_order_decimals=int(values["atom_order_decimals"]),
            atom_uid_serial_width=int(values["atom_uid_serial_width"]),
        )

    def __post_init__(self) -> None:
        if self.atom_order_decimals < 1 or self.atom_uid_serial_width < 1:
            raise ValueError("identity decimal and width settings must be positive")


@dataclass(frozen=True, slots=True)
class SlabBuildConfig:
    """Length setting used to convert a SlabUnit into a Slab.

    Parameters
    ----------
    min_ab_A
        The minimum lengths that the a and b axes of an adsorption slab should have. Units are
        Å. Does not apply to gamma slabs. Default YAML value is 8 Å.
    min_thickness_A
        Minimum thickness of the slab atomic layer excluding vacuum. Unit: Å. Default YAML
        value: 10 Å.
    vacuum_A
        The total z-vacuum to be included between periodic images. Unit: Å. Default YAML value
        is 15 Å.

    This object is immutable once created.
    """

    min_ab_A: float
    min_thickness_A: float
    vacuum_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SlabBuildConfig":
        """Create a slab length object from a YAML file.

        Parameters
        ----------
        path
            Path to user's YAML file. If ``None``, reads ``configs/structures/slab.yaml``.

        Behavior
        --------
        Reads and converts ``min_ab_A``, ``min_thickness_A``, and ``vacuum_A`` from the ``slab``
        item in YAML to floats. The source code does not redundantly store these three
        fundamental numbers.

        Returns
        -------
        A new :class:`SlabBuildConfig` containing YAML values.

        Raises
        ------
        A clear error occurs if the file or required key is missing or its value is not a
        number.
        """

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/slab.yaml") if path is None else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("slab")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'slab' mapping: {source}")

        required = ("min_ab_A", "min_thickness_A", "vacuum_A")
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing slab config keys {missing}: {source}")

        try:
            return cls(**{key: float(values[key]) for key in required})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Slab length values must be numbers: {source}") from exc

    def __post_init__(self) -> None:
        """Check that all three length options are positive.

        This method is not callable by the user. It is automatically called by Python
        immediately after a ``SlabBuildConfig(...)`` object is created.
        """

        if self.min_ab_A <= 0.0:
            raise ValueError("min_ab_A must be positive")
        if self.min_thickness_A <= 0.0:
            raise ValueError("min_thickness_A must be positive")
        if self.vacuum_A <= 0.0:
            raise ValueError("vacuum_A must be positive")


@dataclass(frozen=True, slots=True)
class BulkConfig:
    """Configuration for bulk validation and symmetry analysis.

    All ARCAS space-group checks use the Cartesian tolerance ``symprec_A`` in Å and the
    lattice-angle tolerance ``angle_tolerance_deg`` in degrees.
    """

    symprec_A: float
    angle_tolerance_deg: float
    allow_missing_bulk_id_in_memory: bool
    require_bulk_id_on_persist: bool
    invalid_pbc: str

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "BulkConfig":
        """Read settings from ``configs/structures/bulk.yaml``."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/bulk.yaml") if path is None else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("bulk")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'bulk' mapping: {source}")
        required = (
            "symprec_A",
            "angle_tolerance_deg",
            "allow_missing_bulk_id_in_memory",
            "require_bulk_id_on_persist",
            "invalid_pbc",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing bulk config keys {missing}: {source}")
        return cls(
            symprec_A=float(values["symprec_A"]),
            angle_tolerance_deg=float(values["angle_tolerance_deg"]),
            allow_missing_bulk_id_in_memory=bool(
                values["allow_missing_bulk_id_in_memory"]
            ),
            require_bulk_id_on_persist=bool(values["require_bulk_id_on_persist"]),
            invalid_pbc=str(values["invalid_pbc"]),
        )

    def __post_init__(self) -> None:
        if self.symprec_A <= 0.0:
            raise ValueError("symprec_A must be positive")
        if self.angle_tolerance_deg <= 0.0:
            raise ValueError("angle_tolerance_deg must be positive")
        if self.invalid_pbc != "raise":
            raise ValueError(
                "the current Bulk contract only supports invalid_pbc='raise'"
            )


@dataclass(frozen=True, slots=True)
class TerminationConfig:
    """Termination candidate merging and accurate overlap detection setup."""

    height_tolerance_A: float
    grouping: str
    ranking_decimals: int
    equivalence_decimals: int
    top_endpoint_tolerance_A: float
    #: Name of the rule that determines where to cut. See
    #: :mod:`arcas.structures.termination_strategies`.
    scan: str
    #: Tolerance per rule (Å). Meaning varies by rule and is not combined into a single value.
    scan_tolerance_A: "MappingProxyType[str, float]"
    #: Number of decimal places to round before considering different atomic heights.
    height_decimals: int
    #: Termination prefix for surface_id. Use ``c`` as default to distinguish from legacy ``t``.
    surface_id_token: str

    @property
    def active_scan_tolerance_A(self) -> float:
        """Return the tolerance of the currently selected ``scan``."""

        try:
            return float(self.scan_tolerance_A[self.scan])
        except KeyError:
            raise ValueError(
                f"scan_tolerance_A has no entry for scan={self.scan!r}"
            ) from None

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "TerminationConfig":
        """Read the settings from ``configs/structures/termination.yaml``."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/termination.yaml")
            if path is None
            else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("termination")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'termination' mapping: {source}")
        required = (
            "height_tolerance_A",
            "grouping",
            "ranking_decimals",
            "equivalence_decimals",
            "top_endpoint_tolerance_A",
            "scan",
            "scan_tolerance_A",
            "height_decimals",
            "surface_id_token",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing termination config keys {missing}: {source}")
        tolerances = values["scan_tolerance_A"]
        if not isinstance(tolerances, dict):
            raise ValueError(f"scan_tolerance_A must be a mapping: {source}")
        return cls(
            height_tolerance_A=float(values["height_tolerance_A"]),
            grouping=str(values["grouping"]),
            ranking_decimals=int(values["ranking_decimals"]),
            equivalence_decimals=int(values["equivalence_decimals"]),
            top_endpoint_tolerance_A=float(values["top_endpoint_tolerance_A"]),
            scan=str(values["scan"]),
            scan_tolerance_A=MappingProxyType(
                {str(k): float(v) for k, v in tolerances.items()}
            ),
            height_decimals=int(values["height_decimals"]),
            surface_id_token=str(values["surface_id_token"]),
        )

    def __post_init__(self) -> None:
        if self.height_tolerance_A < 0.0:
            raise ValueError("height_tolerance_A cannot be negative")
        if self.grouping != "greedy_from_top_representative":
            raise ValueError(
                "the current termination contract requires "
                "grouping='greedy_from_top_representative'"
            )
        if min(self.ranking_decimals, self.equivalence_decimals) < 6:
            raise ValueError("termination decimal settings must be at least 6")
        if self.top_endpoint_tolerance_A <= 0.0:
            raise ValueError("top_endpoint_tolerance_A must be positive")
        # ⚠️ This module does not verify whether a rule name exists in the registry because it
        # must not import any content from the structures package's **leaf**
        # (tests/unit/structures/test_layering.py enforces this). Name resolution is handled by
        # arcas.structures.termination_strategies.resolve_scan.
        if not self.scan:
            raise ValueError("termination scan name cannot be empty")
        if self.scan not in self.scan_tolerance_A:
            raise ValueError(f"scan_tolerance_A has no entry for scan={self.scan!r}")
        if any(value < 0.0 for value in self.scan_tolerance_A.values()):
            raise ValueError("scan_tolerance_A values cannot be negative")
        if self.height_decimals < 6:
            raise ValueError("height_decimals must be at least 6")
        if not self.surface_id_token.isalpha():
            raise ValueError("surface_id_token must be alphabetic")


@dataclass(frozen=True, slots=True)
class EquivalenceConfig:
    """Tolerance for physical equivalence judgment between two surface structures.

    This module is used for comparing two already-existing structures rather than for creating
    new ones, so it is not included in a :class:`StructureConfig` bundle. The provenance
    snapshot stored in the structure database should only record "how this structure was
    created," and must not change when the comparison criteria change.
    """

    position_tolerance_A: float
    cell_tolerance_A: float
    identical_tolerance_A: float
    degenerate_area_tolerance_A2: float
    inplane_gram_tolerance_A2: float
    inplane_transform_range: int

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "EquivalenceConfig":
        """Read settings from ``configs/structures/equivalence.yaml``."""

        from arcas.config import default_config_path

        source = (
            default_config_path("structures/equivalence.yaml")
            if path is None
            else Path(path)
        )
        values = _section(source, "equivalence")
        missing = [key for key in cls.__dataclass_fields__ if key not in values]
        if missing:
            raise ValueError(f"Missing equivalence config keys {missing}: {source}")
        # inplane_transform_range is an integer. The rest are all length/width tolerance values.
        return cls(
            **{
                field: (
                    int(values[field])
                    if field == "inplane_transform_range"
                    else float(values[field])
                )
                for field in cls.__dataclass_fields__
            }
        )

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.identical_tolerance_A > self.position_tolerance_A:
            # `identical` is a stricter ladder tier than `material_equivalent`. If the tolerance
            # is reversed, it leads to a contradictory judgment of "completely the same but
            # physically different".
            raise ValueError(
                "identical_tolerance_A must not exceed position_tolerance_A"
            )


@dataclass(frozen=True, slots=True)
class SurfaceSidePolicy:
    """A surface orientation for tagging within a slab purpose."""

    enabled: bool
    tag_top: bool
    tag_bottom: bool


@dataclass(frozen=True, slots=True)
class SurfaceTaggingConfig:
    """Top/bottom Cartesian height range and direction setup by purpose."""

    strategy: str
    surface_height_A: float
    purposes: Mapping[str, SurfaceSidePolicy]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SurfaceTaggingConfig":
        """Read ``configs/structures/surface_tagging.yaml``."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/surface_tagging.yaml")
            if path is None
            else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("surface_tagging")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'surface_tagging' mapping: {source}")
        purpose_values = values.get("purposes")
        if not isinstance(purpose_values, dict):
            raise ValueError(f"surface_tagging.purposes must be a mapping: {source}")
        policies: dict[str, SurfaceSidePolicy] = {}
        for purpose in ("adsorption", "gamma"):
            policy = purpose_values.get(purpose)
            if not isinstance(policy, dict):
                raise ValueError(
                    f"missing surface tagging purpose {purpose!r}: {source}"
                )
            policies[purpose] = SurfaceSidePolicy(
                enabled=bool(policy["enabled"]),
                tag_top=bool(policy["tag_top"]),
                tag_bottom=bool(policy["tag_bottom"]),
            )
        return cls(
            strategy=str(values["strategy"]),
            surface_height_A=float(values["surface_height_A"]),
            purposes=MappingProxyType(policies),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "purposes", MappingProxyType(dict(self.purposes)))
        if self.strategy != "top_height":
            raise ValueError("the structure contract requires strategy='top_height'")
        if self.surface_height_A <= 0.0:
            raise ValueError("surface_height_A must be positive")

    def policy_for(self, purpose: str) -> SurfaceSidePolicy:
        """Return either ``adsorption`` or ``gamma`` independent directional policy."""

        try:
            return self.purposes[purpose]
        except KeyError as exc:
            raise ValueError(f"unknown slab purpose for tagging: {purpose!r}") from exc


@dataclass(frozen=True, slots=True)
class StructureConfig:
    """A read-only settings bundle shared by the entire ``Bulk → Slab`` pipeline."""

    bulk: BulkConfig
    validation: StructureValidationConfig
    orientation: OrientationConfig
    identity: IdentityConfig
    termination: TerminationConfig
    slab: SlabBuildConfig
    surface_tagging: SurfaceTaggingConfig

    @classmethod
    def from_yaml(cls, root: str | Path | None = None) -> "StructureConfig":
        """Read each YAML in the settings directory exactly once when execution starts."""

        from arcas.config import config_root

        base = config_root() if root is None else Path(root)
        structures = base / "structures"
        return cls(
            bulk=BulkConfig.from_yaml(structures / "bulk.yaml"),
            validation=StructureValidationConfig.from_yaml(
                structures / "structure_validation.yaml"
            ),
            orientation=OrientationConfig.from_yaml(structures / "orientation.yaml"),
            identity=IdentityConfig.from_yaml(structures / "identity.yaml"),
            termination=TerminationConfig.from_yaml(structures / "termination.yaml"),
            slab=SlabBuildConfig.from_yaml(structures / "slab.yaml"),
            surface_tagging=SurfaceTaggingConfig.from_yaml(
                structures / "surface_tagging.yaml"
            ),
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "StructureConfig":
        """Restore the immutable configuration from a snapshot."""

        required = {
            "bulk",
            "validation",
            "orientation",
            "identity",
            "termination",
            "slab",
            "surface_tagging",
        }
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(
                f"structure config snapshot is missing sections: {missing}"
            )

        tagging_values = dict(values["surface_tagging"])
        purpose_values = tagging_values.pop("purposes")
        purposes = MappingProxyType(
            {
                str(name): SurfaceSidePolicy(**dict(policy))
                for name, policy in purpose_values.items()
            }
        )
        return cls(
            bulk=BulkConfig(**dict(values["bulk"])),
            validation=StructureValidationConfig(**dict(values["validation"])),
            orientation=OrientationConfig(**dict(values["orientation"])),
            identity=IdentityConfig(**dict(values["identity"])),
            termination=TerminationConfig(**dict(values["termination"])),
            slab=SlabBuildConfig(**dict(values["slab"])),
            surface_tagging=SurfaceTaggingConfig(
                **tagging_values,
                purposes=purposes,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict snapshot that can be stored in provenance."""

        from dataclasses import fields

        def plain(value: Any) -> Any:
            if hasattr(value, "__dataclass_fields__"):
                return {
                    field.name: plain(getattr(value, field.name))
                    for field in fields(value)
                }
            if isinstance(value, Mapping):
                return {str(key): plain(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return [plain(item) for item in value]
            return value

        return plain(self)


# --------------------------------------------------------------------------- flake·particle·assembly
# The following three settings are not included in a ``StructureConfig`` bundle; including them
# would cause the existing provenance snapshot (``StructureConfig.from_dict``) to require a new
# section, preventing access to past records. Each builder reads them separately via
# ``from_yaml()``.

SLICE_ALIGNMENTS = ("translate", "common_axis")


def _config_values(
    path: str | Path | None, relative: str, section: str
) -> tuple[Mapping[str, Any], Path]:
    from arcas.config import default_config_path

    source = default_config_path(relative) if path is None else Path(path)
    return _section(source, section), source


def _numbers(
    values: Mapping[str, Any], keys: tuple[str, ...], source: Path
) -> dict[str, float]:
    missing = [key for key in keys if key not in values]
    if missing:
        raise ValueError(f"Missing config keys {missing}: {source}")
    try:
        return {key: float(values[key]) for key in keys}
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"config values {list(keys)} must be numbers: {source}"
        ) from exc


def _require_positive(config: Any, names: tuple[str, ...]) -> None:
    for name in names:
        if getattr(config, name) <= 0.0:
            raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class FlakeConfig:
    """Tolerances and default values used when cutting a finite-size flake from a SlabUnit.

    Parameters
    ----------
    translation_symprec_A
        Length tolerance (in Å) for finding pure translational (including centering) within
        SlabUnit. Defines the thickness in periodic slice units. Set smaller than bulk space
        group symmetry information to avoid capturing false translations in similarly symmetric
        structures.
    boundary_tolerance_fraction
        Boundary margin = this value × reference element nearest distance. Prevents atoms from
        being lost at the boundary due to lattice distortion.
    bond_scale
        ASE natural cutoff factor. Used for coordination number and van der Waals layer
        connectivity determination.
    max_unit_radius_A
        Upper limit of center-atom distance in unit cell (Å). If exceeded, the unit cell is
        considered non-physical and an error is raised.
    box_vacuum_A
        The total margin (in Å) outside the atomic range for a free flake box.
    edge_neighbor_factor
        Edge detection for Miller indices: neighboring if the distance between center of same
        slice unit < this value × nearest-neighbor distance.
    symmetry_tolerance_A
        Tolerance for determining rotational symmetry of atomic arrangement
        (atomic_rotational_order) in Å.
    slice_alignment
        Rule for centering the shape of multiple slices (default of ``build_flake``).
        ``"translate"`` (YAML default): slice k has the same shape as slice 0, translated by k·t
        along the periodic direction (slices are congruent, axes are tilted). ``"common_axis"``:
        all slices are cut along the same axis (maintains axial symmetry around the axis, number
        of slices may vary per slice).
    """

    translation_symprec_A: float
    boundary_tolerance_fraction: float
    bond_scale: float
    max_unit_radius_A: float
    box_vacuum_A: float
    edge_neighbor_factor: float
    symmetry_tolerance_A: float
    slice_alignment: str

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "FlakeConfig":
        """Read the ``flake`` item from ``configs/structures/flake.yaml``."""

        values, source = _config_values(path, "structures/flake.yaml", "flake")
        numbers = _numbers(
            values,
            (
                "translation_symprec_A",
                "boundary_tolerance_fraction",
                "bond_scale",
                "max_unit_radius_A",
                "box_vacuum_A",
                "edge_neighbor_factor",
                "symmetry_tolerance_A",
            ),
            source,
        )
        if "slice_alignment" not in values:
            raise ValueError(f"Missing config keys ['slice_alignment']: {source}")
        return cls(**numbers, slice_alignment=str(values["slice_alignment"]))

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "translation_symprec_A",
                "bond_scale",
                "max_unit_radius_A",
                "box_vacuum_A",
                "edge_neighbor_factor",
                "symmetry_tolerance_A",
            ),
        )
        if not 0.0 <= self.boundary_tolerance_fraction < 0.5:
            raise ValueError("boundary_tolerance_fraction must be in [0, 0.5)")
        if self.slice_alignment not in SLICE_ALIGNMENTS:
            raise ValueError(f"slice_alignment must be one of {SLICE_ALIGNMENTS}")


@dataclass(frozen=True, slots=True)
class ParticleConfig:
    """Settings for cutting particles (spheres, polyhedra, Wulff) in bulk.

    The spatial group tolerance when unfolding symmetric equivalent planes is defined by ARCAS
    common :class:`BulkConfig`.

    Parameters
    ----------
    plane_gap_tolerance_A
        Minimum gap (Å) recognized as a "gap" when moving the face position to the center of the
        interatomic gap between atomic planes.
    facet_tolerance_A
        Face atom determination: Counts atoms within a distance (Å) from the outermost atom in
        the direction of the face normal and assigns them to face atoms. Used for selecting the
        primary contact face (the largest face).
    reach_margin_A
        When creating a corner point, add extra space (Å) outside the circumradius to prevent
        atoms from escaping even if the facet is pushed outward due to facet positioning
        adjustment.
    bond_scale, max_unit_radius_A, box_vacuum_A
        Equivalent to :class:`FlakeConfig`.
    snap_planes
        If True, each facet is shifted to the center of the nearest atomic plane, resulting in a
        complete atomic plane termination.
    """

    plane_gap_tolerance_A: float
    facet_tolerance_A: float
    reach_margin_A: float
    bond_scale: float
    max_unit_radius_A: float
    box_vacuum_A: float
    snap_planes: bool

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ParticleConfig":
        """Read the ``particle`` item from ``configs/structures/particle.yaml``."""

        values, source = _config_values(path, "structures/particle.yaml", "particle")
        numbers = _numbers(
            values,
            (
                "plane_gap_tolerance_A",
                "facet_tolerance_A",
                "reach_margin_A",
                "bond_scale",
                "max_unit_radius_A",
                "box_vacuum_A",
            ),
            source,
        )
        if "snap_planes" not in values:
            raise ValueError(f"Missing config keys ['snap_planes']: {source}")
        if not isinstance(
            values["snap_planes"], bool
        ):  # Prevents equivalent to bool("false") == True.
            raise ValueError(
                f"config value snap_planes must be true or false: {source}"
            )
        return cls(**numbers, snap_planes=values["snap_planes"])

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "plane_gap_tolerance_A",
                "facet_tolerance_A",
                "bond_scale",
                "max_unit_radius_A",
                "box_vacuum_A",
            ),
        )
        if self.reach_margin_A < 0.0:
            raise ValueError("reach_margin_A must be non-negative")


@dataclass(frozen=True, slots=True)
class AssemblyConfig:
    """Default values and tolerances for placing flake·particle·slab on a slab.

    Parameters
    ----------
    default_gap_A
        Minimum atomic distance (Å) when neither height nor spacing is specified in
        ``Placement``.
    interface_tolerance_A
        "Surface atoms" = atoms within a distance (Å) from the bottom surface (the slab is the
        top surface) at the z-end. Used for reference point selection and average surface
        height.
    image_gap_A
        Minimum spacing between the uploaded finite structure and its facet-periodic image (Å).
        Guaranteed for all rotation angles.
    vacuum_A
        The full vacuum in the z-direction of the assembled cell (in Å).
    max_strain
        Maximum allowed perimeter (dimensionless, 0.03 = 3%) in slab_on_slab.
    max_area_A2
        Maximum area (Å²) for slab-on-slab supercell exploration.
    max_rotation_deg
        Upper limit of additional rotation introduced by lattice matching deformation in
        slab_on_slab (°).
    symmetry_tolerance_A
        Atomic position tolerance (Å) for slab rotational symmetry judgment and flake candidate
        duplication detection.
    """

    default_gap_A: float
    interface_tolerance_A: float
    image_gap_A: float
    vacuum_A: float
    max_strain: float
    max_area_A2: float
    max_rotation_deg: float
    symmetry_tolerance_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "AssemblyConfig":
        """Read the assembly item from configs/structures/assembly.yaml."""

        values, source = _config_values(path, "structures/assembly.yaml", "assembly")
        keys = (
            "default_gap_A",
            "interface_tolerance_A",
            "image_gap_A",
            "vacuum_A",
            "max_strain",
            "max_area_A2",
            "max_rotation_deg",
            "symmetry_tolerance_A",
        )
        return cls(**_numbers(values, keys, source))

    def __post_init__(self) -> None:
        _require_positive(
            self,
            (
                "default_gap_A",
                "interface_tolerance_A",
                "vacuum_A",
                "max_strain",
                "max_area_A2",
                "symmetry_tolerance_A",
            ),
        )
        if self.image_gap_A < 0.0 or self.max_rotation_deg < 0.0:
            raise ValueError("image_gap_A and max_rotation_deg must be non-negative")
