"""Immutable YAML configuration and protocol_type validation contract for the Static VASP protocol."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.config import default_config_path, file_sha256, load_yaml_mapping

# Lexicon for validating the "value form" of INCAR tags. Unlike physical constants, this
# provides schema information (what type of value each tag expects), defined as module constants
# rather than YAML. The actual set of allowed tags is defined by each protocol_type contract,
# and this table is used solely for type checking of registered tags.
_INCAR_TAG_VALUE_KINDS: Mapping[str, str] = MappingProxyType(
    {
        "IBRION": "integer",
        "NSW": "integer",
        "ISIF": "integer",
        "ISPIN": "positive_integer",
        "ISYM": "integer",
        "LREAL": "text",
        "EDIFFG": "number",
        "SYMPREC": "positive_number",
        "ENCUT": "positive_number",
        "LAECHG": "boolean",
        "LWAVE": "boolean",
        "LCHARG": "boolean",
        "LASPH": "boolean",
        "NCORE": "positive_integer",
        "KPAR": "positive_integer",
        "GGA": "text",
        "IVDW": "positive_integer",
        "NELM": "positive_integer",
        "NELMIN": "positive_integer",
        "EDIFF": "positive_number",
        "ISMEAR": "integer",
        "SIGMA": "positive_number",
        "ALGO": "text",
        "PREC": "text",
        "ICHARG": "integer",
        "LMAXMIX": "positive_integer",
        "SYSTEM": "text",
    }
)


@dataclass(frozen=True, slots=True)
class VaspProtocolTypeContract:
    """A declaration of the INCAR tags and physical constants required by a protocol_type.

    Behavior
    --------
    The validation loop in :class:`VaspProtocolConfig` uses this record to check each protocol.
    To add a protocol family, supply an entry in ``_PROTOCOL_TYPE_CONTRACTS`` and a protocol
    YAML file.

    Notes
    -----
    Allowed tags are exactly those in ``required_incar_tags`` (exact set). Tags not in the
    contract are either typos or unverified settings and are rejected rather than silently
    passed.
    """

    required_incar_tags: frozenset[str]
    fixed_incar_values: Mapping[str, Any]
    # Leave the name of the physical contract in violation messages so users can determine which
    # calculation series rules they've violated based solely on the error message.
    physics_label: str
    required_method_functional: str
    required_method_dispersion: str | None
    potcar_family: str
    potcar_setup_profile: str
    # If true, it rejects elements not present in the variant element list without silently
    # passing them through using bare names. This prevents elements outside the list from being
    # calculated with different POTCAR files in MP-like profiles.
    require_potcar_variant_listing: bool
    # Record the KPOINTS generation method. OC20 uses length_density, while MPtrj follows the
    # reciprocal density rule in MPRelaxSet.
    kpoints_generation_method: str
    # For length_density, surface mode fixes the z grid and applies the formula to a and b.
    # Isotropic mode applies it to all three axes. Both slabs and bulk structures can have three
    # periodic axes, so the protocol must specify the mode.
    kpoints_grid_mode: str | None


_PROTOCOL_TYPE_CONTRACTS: Mapping[str, VaspProtocolTypeContract] = MappingProxyType(
    {
        # Adsorption series: SevenNet OC20 modal with aligned RPBE-D3(BJ) static surface
        # calculation. Existing "first protocol dedicated" hard-coded guard is preserved as-is,
        # fixing the acceptance/rejection behavior of the adsorption path in characterization
        # tests.
        "oc20-rpbe-d3-static": VaspProtocolTypeContract(
            required_incar_tags=frozenset(
                {
                    "IBRION",
                    "NSW",
                    "ISIF",
                    "ISPIN",
                    "ISYM",
                    "LREAL",
                    "EDIFFG",
                    "SYMPREC",
                    "ENCUT",
                    "LAECHG",
                    "LWAVE",
                    "NCORE",
                    "GGA",
                    "IVDW",
                    "NELM",
                    "EDIFF",
                }
            ),
            fixed_incar_values=MappingProxyType(
                {"IBRION": -1, "NSW": 0, "ISIF": 0, "GGA": "RP", "IVDW": 12}
            ),
            physics_label="RPBE-D3(BJ) static",
            required_method_functional="rpbe",
            required_method_dispersion="d3",
            potcar_family="PBE",
            potcar_setup_profile="minimal",
            require_potcar_variant_listing=False,
            kpoints_generation_method="length_density",
            kpoints_grid_mode="surface",
        ),
        # Owns only the NEB electronic Hamiltonian. The ionic/rank tag is rendered separately
        # per step and runtime, so it does not relax the existing static exact-set agreement.
        "oc20-rpbe-d3-neb": VaspProtocolTypeContract(
            required_incar_tags=frozenset(
                {
                    "ISPIN",
                    "ISYM",
                    "LREAL",
                    "SYMPREC",
                    "ENCUT",
                    "LAECHG",
                    "LWAVE",
                    "LCHARG",
                    "GGA",
                    "IVDW",
                    "NELM",
                    "EDIFF",
                    "ISMEAR",
                    "SIGMA",
                    "PREC",
                    "ALGO",
                    "LASPH",
                }
            ),
            fixed_incar_values=MappingProxyType({"GGA": "RP", "IVDW": 12}),
            physics_label="RPBE-D3(BJ) native fixed-cell NEB",
            required_method_functional="rpbe",
            required_method_dispersion="d3",
            potcar_family="PBE",
            potcar_setup_profile="minimal",
            require_potcar_variant_listing=False,
            kpoints_generation_method="length_density",
            kpoints_grid_mode="surface",
        ),
        # The static bulk protocol matches SevenNet-0 training on MPtrj. Follow MPRelaxSet when
        # selecting k-points. Allow either spin setting so each protocol can specify its own
        # ISPIN.
        "mptrj-pbe-static": VaspProtocolTypeContract(
            required_incar_tags=frozenset(
                {
                    "SYSTEM",
                    "GGA",
                    "ENCUT",
                    "PREC",
                    "ALGO",
                    "EDIFF",
                    "ISMEAR",
                    "SIGMA",
                    "ISPIN",
                    "ISYM",
                    "LREAL",
                    "LASPH",
                    "LWAVE",
                    "LCHARG",
                    "ICHARG",
                    "NELM",
                    "NELMIN",
                    "NSW",
                    "IBRION",
                    "ISIF",
                    "LMAXMIX",
                    "NCORE",
                    "KPAR",
                }
            ),
            # IVDW is not in the required set and the tag set is exact, so dispersion tags
            # cannot be present in the structure—because SevenNet-0 uses uncorrected MPtrj
            # training.
            fixed_incar_values=MappingProxyType(
                {"IBRION": -1, "NSW": 0, "ISIF": 2, "GGA": "PE"}
            ),
            physics_label="MPtrj-aligned PBE static",
            required_method_functional="pbe",
            required_method_dispersion=None,
            potcar_family="PBE",
            potcar_setup_profile="mp_like",
            require_potcar_variant_listing=True,
            kpoints_generation_method="pymatgen_reciprocal_density",
            kpoints_grid_mode=None,
        ),
    }
)

# If a tag registered in the contract is missing from the type vocabulary, this would be a
# programming error and is therefore blocked at import time.
for _contract_name, _contract in _PROTOCOL_TYPE_CONTRACTS.items():
    _unregistered = sorted(
        _contract.required_incar_tags.difference(_INCAR_TAG_VALUE_KINDS)
    )
    if _unregistered:
        raise RuntimeError(
            f"protocol_type {_contract_name!r} uses INCAR tags without a value kind: "
            f"{_unregistered}"
        )


@dataclass(frozen=True, slots=True)
class LengthDensityKpoints:
    """KPOINTS policy for length density formula (OC20 lineage).

    Behavior
    --------
    Applies the formula ``k_i = max(minimum_grid, round(density_multiplier / ‖a_i‖∞))``
    according to the axis policy (``grid_mode``): the surface fixes the vacuum axis z to
    ``z_grid`` and uses the formula isotropically for all three axes. The formula and constants
    remain unchanged from the legacy OC20 surface formula, and centering is always
    Monkhorst-Pack.

    Raises
    ------
    Non-negative density/grid; unsupported norm/centering; z_grid conflicting with axis policy
    is rejected upon generation.
    """

    density_multiplier: float
    vector_norm: str
    minimum_grid: int
    grid_mode: str
    z_grid: int | None
    centering: str

    generation_method = "length_density"

    def __post_init__(self) -> None:
        """Verify the consistency between formula constants and axis policies."""

        if self.density_multiplier <= 0:
            raise ValueError("KPOINTS density multiplier must be positive")
        if self.vector_norm != "infinity":
            raise ValueError("only KPOINTS vector_norm='infinity' is supported")
        if self.minimum_grid < 1:
            raise ValueError("KPOINTS grid values must be positive")
        if self.grid_mode == "surface":
            # Surface contraction: The vacuum direction is not part of the density formula
            # target, so the grid must be explicitly fixed.
            if not isinstance(self.z_grid, int) or self.z_grid < 1:
                raise ValueError("surface KPOINTS require a positive integer z_grid")
        elif self.grid_mode == "isotropic":
            # Bulk contract: applying the same formula to z leads to a silent contradiction in
            # the remaining z_grid.
            if self.z_grid is not None:
                raise ValueError("isotropic KPOINTS must not declare z_grid")
        else:
            raise ValueError(f"unsupported KPOINTS grid_mode: {self.grid_mode!r}")
        if self.centering != "Monkhorst-Pack":
            raise ValueError("only Monkhorst-Pack KPOINTS are supported")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary with the same structure as YAML kpoints."""

        return {
            "generation_method": self.generation_method,
            "density_multiplier": self.density_multiplier,
            "vector_norm": self.vector_norm,
            "minimum_grid": self.minimum_grid,
            "grid_mode": self.grid_mode,
            "z_grid": self.z_grid,
            "centering": self.centering,
        }


@dataclass(frozen=True, slots=True)
class ReciprocalDensityKpoints:
    """A KPOINTS policy using the reciprocal density rule of pymatgen MPRelaxSet (MPtrj lineage).

    Behavior
    --------
    The grid and centering (Gamma/Monkhorst-Pack) are determined by
    ``Kpoints.automatic_density_by_vol``. ARCAS does not re-define the rules because it must
    match MP in all aspects—floor boundaries, Gamma transitions for odd grids, and
    hexagonal/face-centered lattice identification—otherwise it would not learn the same k-point
    configuration as the PES. Changes in pymatgen version fix the unit test.
    """

    reciprocal_density: float

    generation_method = "pymatgen_reciprocal_density"

    def __post_init__(self) -> None:
        """Density must be positive."""

        if self.reciprocal_density <= 0:
            raise ValueError("KPOINTS reciprocal_density must be positive")

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary with the same structure as YAML kpoints."""

        return {
            "generation_method": self.generation_method,
            "reciprocal_density": self.reciprocal_density,
        }


_KPOINTS_POLICIES: Mapping[str, type] = MappingProxyType(
    {
        LengthDensityKpoints.generation_method: LengthDensityKpoints,
        ReciprocalDensityKpoints.generation_method: ReciprocalDensityKpoints,
    }
)


def _kpoints_from_mapping(section: Mapping[str, Any]) -> Any:
    """Generate a YAML kpoints section using the policy object pointed to by generation_method.

    Fields from two schemas are not mixed into a single structure; instead, only the fields
    specific to each method are received—exact set checking ensures old schema fields are
    preserved and silently ignored.
    """

    method = section.get("generation_method")
    policy = _KPOINTS_POLICIES.get(str(method))
    if policy is None:
        raise ValueError(
            f"unsupported KPOINTS generation_method: {method!r} "
            f"(supported: {sorted(_KPOINTS_POLICIES)})"
        )
    if policy is LengthDensityKpoints:
        expected = {
            "generation_method",
            "density_multiplier",
            "vector_norm",
            "minimum_grid",
            "grid_mode",
            "z_grid",
            "centering",
        }
        optional = {"z_grid"}
    else:
        expected = {"generation_method", "reciprocal_density"}
        optional = set()
    present = set(section)
    unexpected = sorted(present.difference(expected))
    missing = sorted(expected.difference(present).difference(optional))
    if unexpected or missing:
        raise ValueError(
            f"KPOINTS section for {method!r} has unexpected keys {unexpected} "
            f"or missing keys {missing}"
        )
    if policy is LengthDensityKpoints:
        return LengthDensityKpoints(
            density_multiplier=float(section["density_multiplier"]),
            vector_norm=str(section["vector_norm"]),
            minimum_grid=int(section["minimum_grid"]),
            grid_mode=str(section["grid_mode"]),
            z_grid=None if section.get("z_grid") is None else int(section["z_grid"]),
            centering=str(section["centering"]),
        )
    return ReciprocalDensityKpoints(
        reciprocal_density=float(section["reciprocal_density"])
    )


def _validate_incar_value(tag: str, value: Any, kind: str) -> None:
    """Validate the value of a registered tag according to a tag-independent common rule."""

    if kind == "boolean":
        if not isinstance(value, bool):
            raise TypeError(f"INCAR {tag} must be a boolean")
        return
    if kind == "text":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"INCAR {tag} must be non-empty text")
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"INCAR {tag} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"INCAR {tag} must be finite")
    if kind in {"integer", "positive_integer"} and not isinstance(value, int):
        raise TypeError(f"INCAR {tag} must be an integer")
    if kind == "positive_integer" and value < 1:
        raise ValueError(f"INCAR {tag} must be a positive integer")
    if kind == "positive_number" and value <= 0:
        raise ValueError(f"INCAR {tag} must be positive")


@dataclass(frozen=True, slots=True)
class VaspProtocolConfig:
    """A physical and numerical agreement for a static VASP calculation.

    Parameters
    ----------
    Each field is read from :meth:`from_yaml` in a versioned protocol YAML.

    Behavior
    --------
    Store INCAR, KPOINTS, POTCAR variants and validation tolerances in one immutable object. The
    ``protocol_type`` declared in YAML selects a :class:`VaspProtocolTypeContract` that controls
    the allowed tags and required physical settings. Compute resources and trajectory sampling
    are configured separately.

    Raises
    ------
    Protocols with unspecified protocol_type, INCAR tags outside the contract, violations of
    fixed values, or invalid numbers and POTCAR profiles differing from the contract are
    immediately rejected upon generation.

    Notes
    -----
    The renderer only writes tags that actually exist in the ``incar`` file. It does not add
    Python defaults such as KPAR or LCHARG.
    """

    protocol_id: str
    protocol_type: str
    method_id: str
    incar: Mapping[str, Any]
    # KPOINTS policy object allowed by the contract (LengthDensityKpoints or
    # ReciprocalDensityKpoints). Numerical verification for each policy is performed by the
    # object itself.
    kpoints: LengthDensityKpoints | ReciprocalDensityKpoints
    potcar_family: str
    potcar_setup_profile: str
    potcar_element_variants: Mapping[str, str]
    minimum_abs_cell_volume_A3: float
    poscar_roundtrip_tolerance_A: float
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        """Validate the protocol type and numerical range immediately upon creation."""

        if not self.protocol_id.strip() or not self.method_id.strip():
            raise ValueError("VASP protocol_id and method_id cannot be empty")
        contract = _PROTOCOL_TYPE_CONTRACTS.get(self.protocol_type)
        if contract is None:
            raise ValueError(
                f"unknown VASP protocol_type: {self.protocol_type!r} "
                f"(supported: {sorted(_PROTOCOL_TYPE_CONTRACTS)})"
            )
        incar = dict(self.incar)
        unknown = sorted(set(incar).difference(contract.required_incar_tags))
        if unknown:
            raise ValueError(
                f"unsupported INCAR tags for protocol_type "
                f"{self.protocol_type!r}: {unknown}"
            )
        missing = sorted(contract.required_incar_tags.difference(incar))
        if missing:
            raise ValueError(f"VASP protocol is missing required INCAR tags: {missing}")
        for tag, expected in contract.fixed_incar_values.items():
            if incar[tag] != expected:
                raise ValueError(
                    f"INCAR {tag}={incar[tag]!r} violates the {contract.physics_label} "
                    f"contract of protocol_type {self.protocol_type!r} "
                    f"(expected {expected!r})"
                )
        for tag, value in incar.items():
            _validate_incar_value(tag, value, _INCAR_TAG_VALUE_KINDS[tag])
        if not isinstance(self.kpoints, tuple(_KPOINTS_POLICIES.values())):
            raise TypeError("kpoints must be a KPOINTS policy object")
        if self.kpoints.generation_method != contract.kpoints_generation_method:
            raise ValueError(
                f"protocol_type {self.protocol_type!r} requires KPOINTS "
                f"generation_method={contract.kpoints_generation_method!r}"
            )
        if (
            isinstance(self.kpoints, LengthDensityKpoints)
            and self.kpoints.grid_mode != contract.kpoints_grid_mode
        ):
            raise ValueError(
                f"protocol_type {self.protocol_type!r} requires KPOINTS "
                f"grid_mode={contract.kpoints_grid_mode!r}"
            )
        if (
            self.potcar_family != contract.potcar_family
            or self.potcar_setup_profile != contract.potcar_setup_profile
        ):
            raise ValueError(
                f"protocol_type {self.protocol_type!r} requires the "
                f"{contract.potcar_family}/{contract.potcar_setup_profile} "
                "POTCAR profile"
            )
        if self.minimum_abs_cell_volume_A3 <= 0:
            raise ValueError("minimum_abs_cell_volume_A3 must be positive")
        if self.poscar_roundtrip_tolerance_A <= 0:
            raise ValueError("poscar_roundtrip_tolerance_A must be positive")
        variants = dict(self.potcar_element_variants)
        if any(
            not symbol or not isinstance(suffix, str)
            for symbol, suffix in variants.items()
        ):
            raise ValueError(
                "POTCAR element variants must be non-empty symbol/string pairs"
            )
        object.__setattr__(self, "incar", MappingProxyType(incar))
        object.__setattr__(self, "potcar_element_variants", MappingProxyType(variants))

    @property
    def contract(self) -> VaspProtocolTypeContract:
        """Return the verification contract declared by this protocol.

        Keep the physical requirements here so that method and protocol validation share the
        same rules.
        """

        return _PROTOCOL_TYPE_CONTRACTS[self.protocol_type]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "VaspProtocolConfig":
        """Return an immutable protocol from reading either a basic or user-provided YAML."""

        source = (
            default_config_path("calculations/vasp/oc20_rpbe_d3_static.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        # Schema 3 (2026-08-26): The kpoints section now declares policy-specific generation
        # methods under generation_method. The previous schema rejected automatic conversion
        # without explicit policy—specifically to prevent different k-point sets from arising
        # under the same protocol_id.
        if document.get("schema_version") != 3:
            raise ValueError(
                "unsupported VASP protocol schema_version: "
                f"{document.get('schema_version')!r}"
            )
        for section in ("incar", "kpoints", "potcar", "input_validation"):
            if not isinstance(document.get(section), dict):
                raise ValueError(f"VASP protocol requires mapping section {section!r}")
        kpoints = dict(document["kpoints"])
        potcar = dict(document["potcar"])
        validation = dict(document["input_validation"])
        variants = potcar.get("element_variants")
        if not isinstance(variants, dict):
            raise ValueError("VASP POTCAR section requires element_variants mapping")
        return cls(
            protocol_id=str(document["protocol_id"]),
            protocol_type=str(document["protocol_type"]),
            method_id=str(document["method_id"]),
            incar={str(key).upper(): value for key, value in document["incar"].items()},
            kpoints=_kpoints_from_mapping(kpoints),
            potcar_family=str(potcar["family"]),
            potcar_setup_profile=str(potcar["setup_profile"]),
            potcar_element_variants={
                str(key): str(value) for key, value in variants.items()
            },
            minimum_abs_cell_volume_A3=float(validation["minimum_abs_cell_volume_A3"]),
            poscar_roundtrip_tolerance_A=float(
                validation["poscar_roundtrip_tolerance_A"]
            ),
            source_path=source,
            source_sha256=file_sha256(source),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a independent plain dictionary to be stored in manifest."""

        return {
            "schema_version": 3,
            "protocol_id": self.protocol_id,
            "protocol_type": self.protocol_type,
            "method_id": self.method_id,
            "incar": dict(self.incar),
            "kpoints": self.kpoints.to_dict(),
            "potcar": {
                "family": self.potcar_family,
                "setup_profile": self.potcar_setup_profile,
                "element_variants": dict(self.potcar_element_variants),
            },
            "input_validation": {
                "minimum_abs_cell_volume_A3": self.minimum_abs_cell_volume_A3,
                "poscar_roundtrip_tolerance_A": self.poscar_roundtrip_tolerance_A,
            },
            "source_path": str(self.source_path),
            "source_sha256": self.source_sha256,
        }
