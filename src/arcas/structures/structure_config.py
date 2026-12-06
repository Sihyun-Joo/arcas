"""Bulk부터 Slab까지 한 번만 읽어 공유하는 immutable 구조 설정.

계층 규칙 — 이 모듈은 ``structures`` 패키지의 **leaf** 다
--------------------------------------------------------
``structures`` 안의 모든 ``*Config`` dataclass를 여기 한 곳에 모은다. 이 모듈은 같은 패키지의
어떤 모듈도 import하지 않으므로, 나머지 모듈은 항상 한 방향으로만 ``settings``를 의존한다.

```text
structure_config.py             ← 여기. 아무것도 import 하지 않는다
   ↑        ↑        ↑
bulk   builders   tagging   terminations   canonicalize   structure_validation ...
```

config 클래스를 사용하는 모듈에 함께 두면 ``settings ↔ 그 모듈``이 서로를 지연 import 하게
되어 계층이 흐려진다. 2026-08-06에 ``SlabBuildConfig``(builders), ``BulkConfig``(bulk),
``TerminationConfig``(terminations), ``SurfaceTaggingConfig``(tagging)를 이리로 옮겼다.

**규칙: 새 ``*Config``는 반드시 이 파일에 추가한다.** ``tests/unit/structures/test_layering.py``가
이 규칙을 자동으로 검사한다.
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
    """공통 geometry validation과 수치적 0 판정 설정."""

    zero_length_A: float
    zero_volume_A3: float
    canonical_frame_tolerance_A: float
    duplicate_atom_tolerance_A: float
    lattice_determinant_tolerance: float
    #: SlabUnit 천장과 맨 위 원자 사이에 허용하는 빈 공간의 ``c_z`` 대비 비율.
    #: 중점 cut 은 틈의 절반만큼 비므로 상한이 0.5 다.
    max_top_gap_fraction: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "StructureValidationConfig":
        from arcas.config import default_config_path

        source = default_config_path("structures/structure_validation.yaml") if path is None else Path(path)
        values = _section(source, "structure_validation")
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
class SlabBuildConfig:
    """SlabUnit을 Slab으로 만들 때 사용하는 길이 설정.

    입력값
    ------
    min_ab_A
        adsorption slab의 a와 b가 각각 가져야 하는 최소 길이. 단위는 Å.
        gamma slab에는 적용하지 않는다. 기본 YAML 값은 8 Å.
    min_thickness_A
        vacuum을 제외한 slab 원자층의 최소 두께. 단위는 Å. 기본 YAML 값은 10 Å.
    vacuum_A
        periodic image 사이에 확보할 전체 z-vacuum. 단위는 Å. 기본 YAML 값은 15 Å.

    이 객체는 한 번 생성한 뒤 값을 바꿀 수 없다.
    """

    min_ab_A: float
    min_thickness_A: float
    vacuum_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SlabBuildConfig":
        """YAML 파일에서 Slab 길이 설정을 읽어 객체를 만든다.

        입력값
        ------
        path
            사용자 YAML 파일 경로. ``None``이면
            ``configs/structures/slab.yaml``을 읽습니다.

        기능
        ----
        YAML의 ``slab`` 항목에서 ``min_ab_A``, ``min_thickness_A``, ``vacuum_A``를
        읽고 실수로 변환합니다. src 코드에는 이 세 기본 숫자를 중복 저장하지 않습니다.

        반환값
        ------
        YAML 값이 들어 있는 새 :class:`SlabBuildConfig`.

        오류
        ----
        파일이나 필수 key가 없거나 값이 숫자가 아니면 명확한 오류가 발생합니다.
        """

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/slab.yaml")
            if path is None
            else Path(path)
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
        """세 길이 옵션이 모두 양수인지 자동으로 검사한다.

        사용자가 직접 호출하는 메소드는 아니다. ``SlabBuildConfig(...)``가 만들어진
        직후 Python이 자동으로 호출한다.
        """

        if self.min_ab_A <= 0.0:
            raise ValueError("min_ab_A must be positive")
        if self.min_thickness_A <= 0.0:
            raise ValueError("min_thickness_A must be positive")
        if self.vacuum_A <= 0.0:
            raise ValueError("vacuum_A must be positive")



@dataclass(frozen=True, slots=True)
class BulkConfig:
    """Bulk validation과 symmetry 분석에 사용하는 설정.

    ``symprec_A``는 Cartesian 길이(Å), ``angle_tolerance_deg``는 격자각(degree)의
    허용 오차다. 두 값은 모든 ARCAS space-group 판정에 함께 전달된다.
    """

    symprec_A: float
    angle_tolerance_deg: float
    allow_missing_bulk_id_in_memory: bool
    require_bulk_id_on_persist: bool
    invalid_pbc: str

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "BulkConfig":
        """``configs/structures/bulk.yaml``에서 설정을 읽는다."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = default_config_path("structures/bulk.yaml") if path is None else Path(path)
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
            raise ValueError("the current Bulk contract only supports invalid_pbc='raise'")



@dataclass(frozen=True, slots=True)
class TerminationConfig:
    """termination 후보 병합과 정확한 중복 판정 설정."""

    height_tolerance_A: float
    grouping: str
    ranking_decimals: int
    equivalence_decimals: int
    top_endpoint_tolerance_A: float
    #: 어디서 자를지 정하는 규칙 이름. ``arcas.structures.termination_strategies`` 참조.
    scan: str
    #: 규칙별 tolerance(Å). 규칙마다 뜻이 달라 하나로 합치지 않는다.
    scan_tolerance_A: "MappingProxyType[str, float]"
    #: 서로 다른 원자 높이로 인정하기 전에 반올림할 자릿수.
    height_decimals: int
    #: surface_id 의 termination 접두어. legacy ``t`` 와 구분하려고 기본은 ``c``.
    surface_id_token: str

    @property
    def active_scan_tolerance_A(self) -> float:
        """지금 고른 ``scan`` 의 tolerance."""

        try:
            return float(self.scan_tolerance_A[self.scan])
        except KeyError:
            raise ValueError(
                f"scan_tolerance_A has no entry for scan={self.scan!r}"
            ) from None

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "TerminationConfig":
        """``configs/structures/termination.yaml``에서 설정을 읽는다."""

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
        # ⚠️ 규칙 이름이 registry 에 있는지는 여기서 확인하지 않는다. 이 모듈은 structures
        # 패키지의 **leaf** 라 아무것도 import 하면 안 되기 때문이다
        # (tests/unit/structures/test_layering.py 가 강제한다).
        # 이름 확인은 arcas.structures.termination_strategies.resolve_scan 이 한다.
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
    """두 표면 구조의 물리적 동등성 판정에 쓰는 허용 오차.

    :mod:`arcas.structures.equivalence`가 사용한다. **구조를 만드는 설정이 아니라 이미 만들어진
    구조 둘을 비교하는 설정**이므로 :class:`StructureConfig` 묶음에는 넣지 않는다. 구조 DB에
    저장되는 provenance snapshot은 "이 구조가 어떻게 만들어졌는가"만 담아야 하고, 비교 기준이
    바뀌었다고 해서 기존 구조의 snapshot이 달라지면 안 되기 때문이다.
    """

    position_tolerance_A: float
    cell_tolerance_A: float
    identical_tolerance_A: float
    degenerate_area_tolerance_A2: float
    inplane_gram_tolerance_A2: float
    inplane_transform_range: int

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "EquivalenceConfig":
        """``configs/structures/equivalence.yaml``에서 설정을 읽는다."""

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
        # inplane_transform_range 만 정수다. 나머지는 전부 길이/넓이 허용오차다.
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
            # `identical`은 `material_equivalent`보다 엄격한 사다리 윗칸이다. 허용 오차가
            # 역전되면 "완전히 같지만 물리적으로는 다르다"는 모순된 판정이 나온다.
            raise ValueError(
                "identical_tolerance_A must not exceed position_tolerance_A"
            )


@dataclass(frozen=True, slots=True)
class SurfaceSidePolicy:
    """하나의 Slab purpose에서 tagging할 surface 방향."""

    enabled: bool
    tag_top: bool
    tag_bottom: bool


@dataclass(frozen=True, slots=True)
class SurfaceTaggingConfig:
    """상단/하단 Cartesian 높이 범위와 purpose별 방향 설정."""

    strategy: str
    surface_height_A: float
    purposes: Mapping[str, SurfaceSidePolicy]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SurfaceTaggingConfig":
        """``configs/structures/surface_tagging.yaml``을 읽는다."""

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
                raise ValueError(f"missing surface tagging purpose {purpose!r}: {source}")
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
        """``adsorption`` 또는 ``gamma``의 독립적인 방향 정책을 반환한다."""

        try:
            return self.purposes[purpose]
        except KeyError as exc:
            raise ValueError(f"unknown slab purpose for tagging: {purpose!r}") from exc


@dataclass(frozen=True, slots=True)
class StructureConfig:
    """전체 ``Bulk → Slab`` 파이프라인이 공유하는 읽기 전용 설정 묶음."""

    bulk: BulkConfig
    validation: StructureValidationConfig
    orientation: OrientationConfig
    identity: IdentityConfig
    termination: TerminationConfig
    slab: SlabBuildConfig
    surface_tagging: SurfaceTaggingConfig

    @classmethod
    def from_yaml(cls, root: str | Path | None = None) -> "StructureConfig":
        """설정 디렉터리의 YAML들을 실행 시작 시 각각 한 번만 읽는다."""

        from arcas.config import config_root

        base = config_root() if root is None else Path(root)
        structures = base / "structures"
        return cls(
            bulk=BulkConfig.from_yaml(structures / "bulk.yaml"),
            validation=StructureValidationConfig.from_yaml(structures / "structure_validation.yaml"),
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


# --------------------------------------------------------------------------- flake·particle·assembly
# 아래 세 설정은 ``StructureConfig`` 묶음에 넣지 않는다. 묶음에 넣으면 기존 provenance snapshot
# (``StructureConfig.from_dict``)이 새 section을 요구해 과거 기록을 읽지 못하게 된다.
# 각 builder가 필요할 때 ``from_yaml()``로 따로 읽는다.

SLICE_ALIGNMENTS = ("translate", "common_axis")


def _config_values(path: str | Path | None, relative: str, section: str) -> tuple[Mapping[str, Any], Path]:
    from arcas.config import default_config_path

    source = default_config_path(relative) if path is None else Path(path)
    return _section(source, section), source


def _numbers(values: Mapping[str, Any], keys: tuple[str, ...], source: Path) -> dict[str, float]:
    missing = [key for key in keys if key not in values]
    if missing:
        raise ValueError(f"Missing config keys {missing}: {source}")
    try:
        return {key: float(values[key]) for key in keys}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"config values {list(keys)} must be numbers: {source}") from exc


def _require_positive(config: Any, names: tuple[str, ...]) -> None:
    for name in names:
        if getattr(config, name) <= 0.0:
            raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class FlakeConfig:
    """SlabUnit에서 유한 크기 flake를 자를 때 쓰는 허용오차와 기본값.

    입력값
    ------
    translation_symprec_A
        SlabUnit 안의 순수 병진(centering 포함)을 찾는 길이 허용오차(Å). 두께 단위인 주기 slice를 정한다.
        유사 대칭 구조에서 가짜 병진을 잡지 않도록 bulk 공간군 판정보다 작게 둔다.
    boundary_tolerance_fraction
        모양 경계 여유 = 이 값 × 기준 원소 최근접 거리. 격자 찌그러짐 때문에 경계 위 원자가 빠지는 것을 막는다.
    bond_scale
        ASE natural cutoff 배율. 배위수·vdW 층 연결 판정에 쓴다.
    max_unit_radius_A
        화학식 단위 묶음에서 단위 중심-구성 원자 거리 상한(Å). 넘으면 묶음이 물리적이지 않아 오류를 낸다.
    box_vacuum_A
        자유 flake 상자에서 원자 범위 바깥에 둘 전체 여유(Å).
    edge_neighbor_factor
        모양 지표의 가장자리 판정: 같은 slice 단위 중심 사이 거리 < 이 값 × 최근접 거리면 이웃.
    symmetry_tolerance_A
        flake 원자 배치의 회전 대칭(``atomic_rotational_order``) 판정 허용오차(Å).
    slice_alignment
        여러 slice의 모양 중심 규칙(``build_flake``의 기본값). ``"translate"``(YAML 기본): slice k는
        slice 0을 주기 병진 k·t만큼 옮긴 것과 같은 모양(slice끼리 합동, 축은 비스듬히 기운다).
        ``"common_axis"``: 모든 slice가 같은 축을 중심으로 잘린다(축 둘레 대칭 유지, slice마다 개수는
        다를 수 있음).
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
        """``configs/structures/flake.yaml``의 ``flake`` 항목을 읽는다."""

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
    """Bulk에서 입자(구, 다면체, Wulff)를 자를 때 쓰는 설정.

    대칭 동등면을 펼칠 때의 공간군 허용오차는 ARCAS 공통 :class:`BulkConfig`를 쓴다.

    입력값
    ------
    plane_gap_tolerance_A
        면 위치를 원자면 사이 틈 가운데로 옮길 때 "틈"으로 인정하는 최소 간격(Å).
    facet_tolerance_A
        면 원자 판정: 그 면 법선 방향으로 가장 바깥 원자에서 이 거리(Å) 안의 원자를 그 면 위 원자로 센다.
        기본 접촉면(가장 넓은 면) 선택에 쓴다.
    reach_margin_A
        자를 점을 만들 때 외접 반지름 바깥으로 더 둘 여유(Å). 면 위치 맞춤으로 면이 바깥으로 밀려도 원자가
        빠지지 않게 한다.
    bond_scale, max_unit_radius_A, box_vacuum_A
        :class:`FlakeConfig`와 같은 뜻.
    snap_planes
        ``True``면 각 면을 가장 가까운 원자면 틈 가운데로 옮겨 완전한 원자면으로 끝나게 한다.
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
        """``configs/structures/particle.yaml``의 ``particle`` 항목을 읽는다."""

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
        if not isinstance(values["snap_planes"], bool):  # bool("false") == True 같은 실수를 막는다
            raise ValueError(f"config value snap_planes must be true or false: {source}")
        return cls(**numbers, snap_planes=values["snap_planes"])

    def __post_init__(self) -> None:
        _require_positive(
            self,
            ("plane_gap_tolerance_A", "facet_tolerance_A", "bond_scale", "max_unit_radius_A", "box_vacuum_A"),
        )
        if self.reach_margin_A < 0.0:
            raise ValueError("reach_margin_A must be non-negative")


@dataclass(frozen=True, slots=True)
class AssemblyConfig:
    """flake·입자·slab을 slab 위에 올릴 때 쓰는 기본값과 허용오차.

    입력값
    ------
    default_gap_A
        ``Placement``에 높이나 간격을 주지 않았을 때 쓰는 최소 원자 간 거리(Å).
    interface_tolerance_A
        "계면 원자" = 아랫면(기판은 윗면) 끝 z에서 이 거리(Å) 안의 원자. 기준점 선택과 평균면 높이에 쓴다.
    image_gap_A
        올린 유한 구조와 그 면내 주기 image 사이 최소 간격(Å). 모든 회전각에서 보장한다.
    vacuum_A
        조립 결과 cell의 z 방향 전체 vacuum(Å).
    max_strain
        slab_on_slab에서 허용하는 최대 주변형(무차원, 0.03 = 3%).
    max_area_A2
        slab_on_slab supercell 탐색의 최대 면적(Å²).
    max_rotation_deg
        slab_on_slab에서 격자 맞춤 변형이 추가로 만드는 회전의 허용 상한(°).
    symmetry_tolerance_A
        기판 회전 대칭 판정과 flake 후보 중복 판정의 원자 위치 허용오차(Å).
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
        """``configs/structures/assembly.yaml``의 ``assembly`` 항목을 읽는다."""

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
