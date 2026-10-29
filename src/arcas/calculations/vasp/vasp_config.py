"""Static VASP protocol의 immutable YAML 설정과 protocol_type 검증 계약."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.config import default_config_path, file_sha256, load_yaml_mapping

# INCAR 태그별 "값의 형태" 검증 어휘입니다. 물리 상수가 아니라 스키마 정보(어떤 태그가
# 어떤 타입의 값을 갖는가)이므로 YAML이 아니라 모듈 상수로 둡니다. 실제로 허용되는 태그
# 집합은 각 protocol_type 계약이 정하며, 이 표는 등록된 태그의 타입 검사에만 쓰입니다.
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
    """protocol_type 하나가 요구하는 INCAR 태그 집합과 물리 고정값의 선언.

    기능
    ----
    검증 루프는 :class:`VaspProtocolConfig` 한 곳에만 두고, protocol_type별 차이는 이
    선언 데이터로만 표현합니다. 새 계산 계열을 추가할 때 검증 코드를 복제하지 않고
    ``_PROTOCOL_TYPE_CONTRACTS``에 계약 한 항목과 protocol YAML 한 장만 더하기 위한
    구조입니다 (2026-08-18 HEC 계획서 §4.1).

    주의
    ----
    허용 태그는 ``required_incar_tags``가 전부입니다(exact set). 계약에 없는 태그는
    오타이거나 미검토 설정이므로 조용히 통과시키지 않고 거부합니다.
    """

    required_incar_tags: frozenset[str]
    fixed_incar_values: Mapping[str, Any]
    # 고정값 위반 메시지에 물리 계약의 이름을 남겨, 사용자가 어느 계산 계열의 규칙에
    # 걸렸는지 오류 문장만 보고 알 수 있게 합니다.
    physics_label: str
    required_method_functional: str
    required_method_dispersion: str | None
    potcar_family: str
    potcar_setup_profile: str
    # True이면 계약 원소 variant 표에 없는 원소를 bare 이름으로 조용히 통과시키지 않고
    # 거부한다. MP-like profile에서 목록 밖 원소가 MP와 다른 POTCAR로 계산되는 것을 막는다.
    require_potcar_variant_listing: bool
    # KPOINTS 생성 방법은 계보의 일부다. OC20 계보는 길이 밀도 공식(length_density),
    # MPtrj 계보는 pymatgen MPRelaxSet의 reciprocal density 규칙을 그대로 쓴다 —
    # SevenNet-0의 학습 PES(MPtrj)와 같은 k-point를 얻으려면 같은 규칙이어야 하기
    # 때문이다 (2026-08-26 결정, HEC 계획서 결정 17).
    kpoints_generation_method: str
    # length_density 전용: "surface"는 a,b에만 공식·z 고정, "isotropic"은 3축 공식.
    # 비교 구조의 PBC가 slab/bulk 모두 TTT라 구조에서 자동 판별할 수 없으므로 계약이
    # 명시 선언한다. reciprocal density 규칙은 축 정책이 없으므로 None이다.
    kpoints_grid_mode: str | None


_PROTOCOL_TYPE_CONTRACTS: Mapping[str, VaspProtocolTypeContract] = MappingProxyType(
    {
        # 흡착 계열: SevenNet OC20 modal과 정렬된 RPBE-D3(BJ) static 표면 계산.
        # 기존 "첫 protocol 전용" 하드코딩 가드를 그대로 옮긴 것으로, 흡착 경로의
        # 수용·거부 동작은 characterization test가 무수정으로 고정한다.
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
        # NEB 전자 Hamiltonian만 소유합니다. ionic/rank 태그는 단계와 runtime이
        # 따로 렌더링하므로 기존 static의 exact-set 계약을 완화하지 않습니다.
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
        # HEC bulk 계열: SevenNet-0(MPtrj 학습)과 정렬된 PBE static bulk 계산.
        # MPRelaxSet과의 대조·의도적 편차는 HEC 계획서 §1.3에 실측 기록되어 있다.
        # k-point는 MPRelaxSet 규칙 그대로 — 큰 셀(HEC216 18.18 Å)은 Γ가 된다.
        # ISPIN은 ispin1/ispin2 protocol이 서로 다르게 갖는 값이므로 고정하지 않는다.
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
            # IVDW가 required 집합에 없고 태그 집합이 exact이므로 dispersion 태그는
            # 구조적으로 들어올 수 없다 — SevenNet-0가 무보정 MPtrj 학습이기 때문이다.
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

# 계약에 등록된 태그가 타입 어휘에 빠져 있으면 프로그래밍 오류이므로 import 시점에 막는다.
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
    """길이 밀도 공식의 KPOINTS 정책 (OC20 계보).

    기능
    ----
    ``k_i = max(minimum_grid, round(density_multiplier / ‖a_i‖∞))``를 축 정책
    (``grid_mode``)에 따라 적용합니다. surface는 진공 축 z를 ``z_grid``로 고정하고
    isotropic은 세 축 모두 공식을 씁니다. 공식·상수는 legacy OC20 표면식 그대로이며
    centering은 항상 Monkhorst-Pack입니다.

    오류
    ----
    비양수 밀도·grid, 미지원 norm/centering, 축 정책과 모순되는 z_grid는 생성 즉시 거부합니다.
    """

    density_multiplier: float
    vector_norm: str
    minimum_grid: int
    grid_mode: str
    z_grid: int | None
    centering: str

    generation_method = "length_density"

    def __post_init__(self) -> None:
        """공식 상수와 축 정책의 정합성을 검사한다."""

        if self.density_multiplier <= 0:
            raise ValueError("KPOINTS density multiplier must be positive")
        if self.vector_norm != "infinity":
            raise ValueError("only KPOINTS vector_norm='infinity' is supported")
        if self.minimum_grid < 1:
            raise ValueError("KPOINTS grid values must be positive")
        if self.grid_mode == "surface":
            # 표면 계약: 진공 축은 밀도 공식 대상이 아니므로 고정 grid를 명시해야 한다.
            if not isinstance(self.z_grid, int) or self.z_grid < 1:
                raise ValueError("surface KPOINTS require a positive integer z_grid")
        elif self.grid_mode == "isotropic":
            # bulk 계약: z에도 같은 공식을 적용하므로 남은 z_grid는 조용한 모순이 된다.
            if self.z_grid is not None:
                raise ValueError("isotropic KPOINTS must not declare z_grid")
        else:
            raise ValueError(f"unsupported KPOINTS grid_mode: {self.grid_mode!r}")
        if self.centering != "Monkhorst-Pack":
            raise ValueError("only Monkhorst-Pack KPOINTS are supported")

    def to_dict(self) -> dict[str, Any]:
        """YAML kpoints 절과 같은 모양의 plain dictionary를 반환한다."""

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
    """pymatgen MPRelaxSet의 reciprocal density 규칙을 쓰는 KPOINTS 정책 (MPtrj 계보).

    기능
    ----
    grid와 centering(Gamma/Monkhorst-Pack)을 ``Kpoints.automatic_density_by_vol``이
    결정합니다. 규칙을 ARCAS가 다시 쓰지 않는 이유는 floor 경계·홀수 grid의 Gamma
    전환·hexagonal/face-centered 판정까지 MP와 한 치도 다르지 않아야 학습 PES와
    같은 k-point가 되기 때문입니다. pymatgen 버전 변화는 단위시험이 고정합니다.
    """

    reciprocal_density: float

    generation_method = "pymatgen_reciprocal_density"

    def __post_init__(self) -> None:
        """밀도는 양수여야 한다."""

        if self.reciprocal_density <= 0:
            raise ValueError("KPOINTS reciprocal_density must be positive")

    def to_dict(self) -> dict[str, Any]:
        """YAML kpoints 절과 같은 모양의 plain dictionary를 반환한다."""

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
    """YAML kpoints 절을 generation_method가 가리키는 정책 객체로 만든다.

    두 계보의 필드를 한 구조에 섞어 표현하지 않고, 방법별로 정확히 그 방법의 필드만
    받는다 — 옛 스키마 필드가 남아 조용히 무시되는 일을 막기 위해 exact set으로 검사한다.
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
    """등록된 태그 하나의 값 형태를 계약과 무관한 공통 규칙으로 검사한다."""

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
    """한 static VASP 계산의 물리·수치 계약.

    입력값
    ------
    각 필드는 :meth:`from_yaml`이 versioned protocol YAML에서 읽습니다.

    기능
    ----
    INCAR, KPOINTS, POTCAR variant와 입력 검증 tolerance를 수정 불가능한 한 객체로
    묶습니다. 어떤 태그·물리 고정값이 유효한지는 YAML이 선언한 ``protocol_type``의
    계약(:class:`VaspProtocolTypeContract`)이 정합니다. PBS 자원이나 trajectory
    sampling 값은 포함하지 않습니다.

    오류
    ----
    미지 protocol_type, 계약 밖 INCAR 태그, 계약 고정값 위반, 비정상 수치 또는
    계약과 다른 POTCAR profile은 생성 즉시 거부합니다.

    주의
    ----
    renderer는 ``incar``에 실제로 존재하는 tag만 씁니다. KPAR/LCHARG 등을 Python
    default로 더하지 않습니다.
    """

    protocol_id: str
    protocol_type: str
    method_id: str
    incar: Mapping[str, Any]
    # 계약이 허용한 생성 방법의 KPOINTS 정책 객체 (LengthDensityKpoints 또는
    # ReciprocalDensityKpoints). 정책별 수치 검증은 각 객체가 스스로 한다.
    kpoints: LengthDensityKpoints | ReciprocalDensityKpoints
    potcar_family: str
    potcar_setup_profile: str
    potcar_element_variants: Mapping[str, str]
    minimum_abs_cell_volume_A3: float
    poscar_roundtrip_tolerance_A: float
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        """protocol_type 계약과 수치 범위를 생성 즉시 검사한다."""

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
        """이 protocol이 선언한 검증 계약을 반환한다.

        method↔protocol 교차검증(TowerVaspConfig)이 물리 요구조건을 protocol별
        하드코딩 대신 여기서 조회하게 하여 규칙의 소유처를 한 곳으로 만든다.
        """

        return _PROTOCOL_TYPE_CONTRACTS[self.protocol_type]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "VaspProtocolConfig":
        """기본 또는 사용자 YAML을 한 번 읽어 immutable protocol을 반환한다."""

        source = (
            default_config_path("calculations/vasp/oc20_rpbe_d3_static.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        # schema 3 (2026-08-26): kpoints 절이 generation_method로 계보별 정책을 선언한다.
        # 옛 schema는 자동 변환 없이 거부한다 — 같은 protocol_id로 다른 k-point가 나오는
        # 일을 막기 위해서다.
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
        """manifest에 저장할 독립 plain dictionary를 반환한다."""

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
