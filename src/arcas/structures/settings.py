"""Bulk부터 Slab까지 한 번만 읽어 공유하는 immutable 구조 설정."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING


def _section(path: Path, name: str) -> Mapping[str, Any]:
    from arcas.config import load_yaml_mapping

    document = load_yaml_mapping(path)
    values = document.get(name)
    if not isinstance(values, dict):
        raise ValueError(f"YAML must contain a {name!r} mapping: {path}")
    return values


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    """공통 geometry validation과 수치적 0 판정 설정."""

    zero_length_A: float
    zero_volume_A3: float
    canonical_frame_tolerance_A: float
    duplicate_atom_tolerance_A: float
    lattice_determinant_tolerance: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ValidationConfig":
        from arcas.config import default_config_path

        source = default_config_path("structures/validation.yaml") if path is None else Path(path)
        values = _section(source, "validation")
        return cls(**{field: float(values[field]) for field in cls.__dataclass_fields__})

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
    """Miller orientation, reduction과 canonical origin 설정."""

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

        source = default_config_path("structures/orientation.yaml") if path is None else Path(path)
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
            gauss_improvement_tolerance_A=float(values["gauss_improvement_tolerance_A"]),
            density_relative_tolerance=float(values["density_relative_tolerance"]),
            density_absolute_tolerance=float(values["density_absolute_tolerance"]),
            surface_normal_tolerance_deg=float(values["surface_normal_tolerance_deg"]),
            matrix_allclose_rtol=float(values["matrix_allclose_rtol"]),
            matrix_allclose_atol_A=float(values["matrix_allclose_atol_A"]),
        )

    def __post_init__(self) -> None:
        if self.max_normal_search < 1 or self.gauss_max_iterations < 1:
            raise ValueError("orientation search and iteration counts must be positive")
        if min(self.c_origin_decimals, self.inplane_candidate_decimals, self.c_candidate_decimals) < 1:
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
    """결정론적 atom UID 정렬과 문자열 형식 설정."""

    atom_order_decimals: int
    atom_uid_serial_width: int

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "IdentityConfig":
        from arcas.config import default_config_path

        source = default_config_path("structures/identity.yaml") if path is None else Path(path)
        values = _section(source, "identity")
        return cls(
            atom_order_decimals=int(values["atom_order_decimals"]),
            atom_uid_serial_width=int(values["atom_uid_serial_width"]),
        )

    def __post_init__(self) -> None:
        if self.atom_order_decimals < 1 or self.atom_uid_serial_width < 1:
            raise ValueError("identity decimal and width settings must be positive")


@dataclass(frozen=True, slots=True)
class StructureConfig:
    """전체 ``Bulk → Slab`` 파이프라인이 공유하는 읽기 전용 설정 묶음."""

    bulk: "BulkConfig"
    validation: ValidationConfig
    orientation: OrientationConfig
    identity: IdentityConfig
    termination: "TerminationConfig"
    slab: "SlabBuildConfig"
    surface_tagging: "SurfaceTaggingConfig"

    @classmethod
    def from_yaml(cls, root: str | Path | None = None) -> "StructureConfig":
        """설정 디렉터리의 YAML들을 실행 시작 시 각각 한 번만 읽는다."""

        from arcas.config import config_root
        from arcas.structures.bulk import BulkConfig
        from arcas.structures.builders import SlabBuildConfig
        from arcas.structures.tagging import SurfaceTaggingConfig
        from arcas.structures.terminations import TerminationConfig

        base = config_root() if root is None else Path(root)
        structures = base / "structures"
        return cls(
            bulk=BulkConfig.from_yaml(structures / "bulk.yaml"),
            validation=ValidationConfig.from_yaml(structures / "validation.yaml"),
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
        """``to_dict`` snapshot에서 동일한 immutable 설정을 복원한다."""

        from types import MappingProxyType

        from arcas.structures.bulk import BulkConfig
        from arcas.structures.builders import SlabBuildConfig
        from arcas.structures.tagging import (
            SurfaceSidePolicy,
            SurfaceTaggingConfig,
        )
        from arcas.structures.terminations import TerminationConfig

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
            raise ValueError(f"structure config snapshot is missing sections: {missing}")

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
            validation=ValidationConfig(**dict(values["validation"])),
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
        """저장 provenance에 넣을 수 있는 plain dict snapshot을 반환한다."""

        from dataclasses import fields

        def plain(value: Any) -> Any:
            if hasattr(value, "__dataclass_fields__"):
                return {field.name: plain(getattr(value, field.name)) for field in fields(value)}
            if isinstance(value, Mapping):
                return {str(key): plain(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return [plain(item) for item in value]
            return value

        return plain(self)


if TYPE_CHECKING:
    from arcas.structures.bulk import BulkConfig
    from arcas.structures.builders import SlabBuildConfig
    from arcas.structures.tagging import SurfaceTaggingConfig
    from arcas.structures.terminations import TerminationConfig
