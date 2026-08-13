"""OC20 정렬 static VASP protocol의 immutable YAML 설정."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.config import default_config_path, file_sha256, load_yaml_mapping


_SUPPORTED_INCAR_TAGS = frozenset(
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
)


@dataclass(frozen=True, slots=True)
class VaspProtocolConfig:
    """한 static VASP 계산의 물리·수치 계약.

    입력값
    ------
    각 필드는 :meth:`from_yaml`이 versioned protocol YAML에서 읽습니다.

    기능
    ----
    INCAR, KPOINTS, POTCAR variant와 입력 검증 tolerance를 수정 불가능한 한 객체로
    묶습니다. PBS 자원이나 trajectory sampling 값은 포함하지 않습니다.

    반환값
    ------
    이 class 자체가 하위 VASP 함수에 전달되는 설정입니다.

    오류
    ----
    현재 지원하지 않는 VASP mode/tag, 비양수 수치 또는 RPBE-D3 static 계약과 맞지
    않는 값은 생성 즉시 거부합니다.

    주의
    ----
    renderer는 ``incar``에 실제로 존재하는 tag만 씁니다. KPAR/LCHARG 등을 Python
    default로 더하지 않습니다.
    """

    protocol_id: str
    method_id: str
    incar: Mapping[str, Any]
    kpoint_density_multiplier: float
    kpoint_vector_norm: str
    kpoint_minimum_grid: int
    kpoint_z_grid: int
    kpoint_centering: str
    potcar_family: str
    potcar_setup_profile: str
    potcar_element_variants: Mapping[str, str]
    minimum_abs_cell_volume_A3: float
    poscar_roundtrip_tolerance_A: float
    source_path: Path
    source_sha256: str

    def __post_init__(self) -> None:
        """지원하는 static RPBE-D3 protocol과 수치 범위를 생성 즉시 검사한다."""

        if not self.protocol_id.strip() or not self.method_id.strip():
            raise ValueError("VASP protocol_id and method_id cannot be empty")
        incar = dict(self.incar)
        unknown = sorted(set(incar).difference(_SUPPORTED_INCAR_TAGS))
        if unknown:
            raise ValueError(f"unsupported INCAR tags: {unknown}")
        if set(incar) != _SUPPORTED_INCAR_TAGS:
            missing = sorted(_SUPPORTED_INCAR_TAGS.difference(incar))
            raise ValueError(f"VASP protocol is missing required INCAR tags: {missing}")
        if incar["IBRION"] != -1 or incar["NSW"] != 0 or incar["ISIF"] != 0:
            raise ValueError("the first VASP protocol only supports a static calculation")
        if incar["GGA"] != "RP" or incar["IVDW"] != 12:
            raise ValueError("the first VASP protocol only supports RPBE-D3(BJ)")
        for name in ("ENCUT", "SYMPREC", "NELM", "EDIFF", "NCORE"):
            value = incar[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"INCAR {name} must be positive")
        if not isinstance(incar["LAECHG"], bool) or not isinstance(incar["LWAVE"], bool):
            raise TypeError("INCAR LAECHG and LWAVE must be booleans")
        if self.kpoint_density_multiplier <= 0:
            raise ValueError("KPOINTS density multiplier must be positive")
        if self.kpoint_vector_norm != "infinity":
            raise ValueError("only KPOINTS vector_norm='infinity' is supported")
        if self.kpoint_minimum_grid < 1 or self.kpoint_z_grid < 1:
            raise ValueError("KPOINTS grid values must be positive")
        if self.kpoint_centering != "Monkhorst-Pack":
            raise ValueError("only Monkhorst-Pack KPOINTS are supported")
        if self.potcar_family != "PBE" or self.potcar_setup_profile != "minimal":
            raise ValueError("only the OC20 PBE/minimal POTCAR profile is supported")
        if self.minimum_abs_cell_volume_A3 <= 0:
            raise ValueError("minimum_abs_cell_volume_A3 must be positive")
        if self.poscar_roundtrip_tolerance_A <= 0:
            raise ValueError("poscar_roundtrip_tolerance_A must be positive")
        variants = dict(self.potcar_element_variants)
        if any(not symbol or not isinstance(suffix, str) for symbol, suffix in variants.items()):
            raise ValueError("POTCAR element variants must be non-empty symbol/string pairs")
        object.__setattr__(self, "incar", MappingProxyType(incar))
        object.__setattr__(self, "potcar_element_variants", MappingProxyType(variants))

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "VaspProtocolConfig":
        """기본 또는 사용자 YAML을 한 번 읽어 immutable protocol을 반환한다."""

        source = (
            default_config_path("calculations/vasp/oc20_rpbe_d3_static.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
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
            method_id=str(document["method_id"]),
            incar={str(key).upper(): value for key, value in document["incar"].items()},
            kpoint_density_multiplier=float(kpoints["density_multiplier"]),
            kpoint_vector_norm=str(kpoints["vector_norm"]),
            kpoint_minimum_grid=int(kpoints["minimum_grid"]),
            kpoint_z_grid=int(kpoints["z_grid"]),
            kpoint_centering=str(kpoints["centering"]),
            potcar_family=str(potcar["family"]),
            potcar_setup_profile=str(potcar["setup_profile"]),
            potcar_element_variants={str(key): str(value) for key, value in variants.items()},
            minimum_abs_cell_volume_A3=float(validation["minimum_abs_cell_volume_A3"]),
            poscar_roundtrip_tolerance_A=float(validation["poscar_roundtrip_tolerance_A"]),
            source_path=source,
            source_sha256=file_sha256(source),
        )

    def to_dict(self) -> dict[str, Any]:
        """manifest에 저장할 독립 plain dictionary를 반환한다."""

        return {
            "schema_version": 1,
            "protocol_id": self.protocol_id,
            "method_id": self.method_id,
            "incar": dict(self.incar),
            "kpoints": {
                "density_multiplier": self.kpoint_density_multiplier,
                "vector_norm": self.kpoint_vector_norm,
                "minimum_grid": self.kpoint_minimum_grid,
                "z_grid": self.kpoint_z_grid,
                "centering": self.kpoint_centering,
            },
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
