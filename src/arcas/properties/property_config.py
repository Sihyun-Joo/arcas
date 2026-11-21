"""표면에너지와 Wulff 정책을 YAML에서 한 번 읽는 immutable 설정."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arcas.config import default_config_path, load_yaml_mapping


@dataclass(frozen=True, slots=True)
class AdsorbateFreeEnergyCorrections:
    """한 조건에서 H/O/OH/OOH에 적용할 자유에너지 보정값.

    필드 이름을 소문자로 두는 이유는 Python 변수명 규칙을 따르기 위해서다. YAML과 결과
    문서에서는 촉매 분야에서 익숙한 ``H``, ``O``, ``OH``, ``OOH`` 표기를 그대로 쓴다.
    """

    h_eV: float
    o_eV: float
    oh_eV: float
    ooh_eV: float

    def __post_init__(self) -> None:
        values = (self.h_eV, self.o_eV, self.oh_eV, self.ooh_eV)
        if not np.isfinite(np.asarray(values, dtype=float)).all():
            raise ValueError("adsorbate free-energy corrections must all be finite")

    def as_dict(self) -> dict[str, float]:
        """흡착종 표기를 보존한 독립 dictionary를 반환한다."""

        return {
            "H": float(self.h_eV),
            "O": float(self.o_eV),
            "OH": float(self.oh_eV),
            "OOH": float(self.ooh_eV),
        }


@dataclass(frozen=True, slots=True)
class ElectrocatalysisConfig:
    """HER/OER/ORR 자유에너지와 volcano 한계선을 위한 읽기 전용 물리 설정.

    이 설정은 gamma/Wulff용 :class:`PropertyConfig`와 독립적이다. electrocatalysis만 실행할
    때 관계없는 Miller·Wulff 설정까지 읽게 만들지 않기 위해 두 설정 묶음을 결합하지 않는다.
    그림 스타일은 이 설정이 모른다(2026-11-21 schema 4). 그림 값은
    ``arcas.plots.plot_config``와 ``configs/plots/electrocatalysis.yaml``이 소유한다.
    """

    correction_source: str
    her_equilibrium_potential_V: float
    oer_orr_equilibrium_potential_V: float
    solv: AdsorbateFreeEnergyCorrections
    nonsolv: AdsorbateFreeEnergyCorrections
    free_energy_sum_tolerance_eV: float
    ooh_oh_scaling_eV: float
    scaling_source: str

    def __post_init__(self) -> None:
        for name in ("correction_source", "scaling_source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} cannot be empty")
        potentials = (
            self.her_equilibrium_potential_V,
            self.oer_orr_equilibrium_potential_V,
        )
        if not np.isfinite(np.asarray(potentials, dtype=float)).all():
            raise ValueError("equilibrium potentials must be finite")
        if self.oer_orr_equilibrium_potential_V <= 0.0:
            raise ValueError("oer_orr equilibrium potential must be positive")
        if (
            not np.isfinite(self.free_energy_sum_tolerance_eV)
            or self.free_energy_sum_tolerance_eV <= 0.0
        ):
            raise ValueError("free_energy_sum_tolerance_eV must be positive")
        if (
            isinstance(self.ooh_oh_scaling_eV, bool)
            or not np.isfinite(self.ooh_oh_scaling_eV)
            or self.ooh_oh_scaling_eV <= 0.0
        ):
            raise ValueError("ooh_oh_scaling_eV must be finite and positive")

    def corrections(self, name: str) -> AdsorbateFreeEnergyCorrections:
        """``solv`` 또는 ``nonsolv`` 보정값을 이름으로 반환한다."""

        if name == "solv":
            return self.solv
        if name == "nonsolv":
            return self.nonsolv
        raise ValueError("correction name must be 'solv' or 'nonsolv'")

    def equilibrium_potential(self, reaction: str) -> float:
        """반응별 평형전위(V)를 반환한다. 그림과 volcano가 같은 값을 쓰게 하는 단일 출처다."""

        if reaction == "her":
            return float(self.her_equilibrium_potential_V)
        if reaction in {"oer", "orr"}:
            return float(self.oer_orr_equilibrium_potential_V)
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ElectrocatalysisConfig":
        """기본 ``electrocatalysis.yaml`` 또는 지정한 YAML을 한 번 읽는다.

        입력값
        ------
        path
            별도 설정 경로. ``None``이면 패키지 기본 설정을 사용한다.

        반환값
        ------
        한 실행 전체에 전달할 immutable :class:`ElectrocatalysisConfig`.

        오류
        ----
        schema, 조건 이름 또는 흡착종 이름이 계약과 다르면 즉시 중단한다. 알 수 없는 키를
        무시하면 오타 난 보정값이 적용되지 않은 채 계산될 수 있기 때문이다.

        주의
        ----
        schema 3(그림 ``diagram`` 절 포함) 파일도 읽는다. 과거 campaign snapshot을 재현하기
        위해서다. 이때 ``diagram`` 절은 mapping인지만 확인하고 물리 설정에는 쓰지 않으며,
        schema 3에 없던 volcano scaling 값은 패키지 기본 YAML의 값을 쓴다.
        """

        source = (
            default_config_path("properties/electrocatalysis.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        schema = document.get("schema_version")
        if schema == 3:
            if set(document) != {"schema_version", "electrocatalysis", "diagram"}:
                raise ValueError(
                    "electrocatalysis schema 3 requires electrocatalysis and diagram"
                )
            if not isinstance(document["diagram"], dict):
                raise ValueError("electrocatalysis schema 3 diagram must be a mapping")
        elif schema == 4:
            if set(document) != {"schema_version", "electrocatalysis"}:
                raise ValueError(
                    "electrocatalysis schema 4 requires exactly electrocatalysis"
                )
        else:
            raise ValueError("unsupported electrocatalysis config schema_version")

        values = document.get("electrocatalysis")
        if not isinstance(values, dict):
            raise ValueError(
                "electrocatalysis YAML requires an electrocatalysis mapping"
            )
        expected_value_keys = {
            "correction_source",
            "equilibrium_potentials_V",
            "free_energy_corrections_eV",
            "free_energy_sum_tolerance_eV",
        }
        if schema == 4:
            expected_value_keys.add("volcano_scaling")
        if set(values) != expected_value_keys:
            raise ValueError(
                "electrocatalysis mapping has missing or unexpected settings: "
                f"{sorted(set(values) ^ expected_value_keys)}"
            )
        if not isinstance(values["correction_source"], str):
            raise ValueError("correction_source must be a string")
        potentials = values.get("equilibrium_potentials_V")
        correction_sets = values.get("free_energy_corrections_eV")
        if not isinstance(potentials, dict) or set(potentials) != {"her", "oer_orr"}:
            raise ValueError(
                "equilibrium_potentials_V requires exactly her and oer_orr"
            )
        if not isinstance(correction_sets, dict) or set(correction_sets) != {
            "solv",
            "nonsolv",
        }:
            raise ValueError(
                "free_energy_corrections_eV requires exactly solv and nonsolv"
            )
        if schema == 4:
            scaling = values["volcano_scaling"]
        else:
            # schema 3에는 scaling 값이 없었다. 숫자를 코드에 다시 쓰지 않고 기본 YAML에서 읽는다.
            default = load_yaml_mapping(
                default_config_path("properties/electrocatalysis.yaml")
            )
            scaling = default["electrocatalysis"]["volcano_scaling"]
        if not isinstance(scaling, dict) or set(scaling) != {
            "ooh_minus_oh_eV",
            "source",
        }:
            raise ValueError(
                "volcano_scaling requires exactly ooh_minus_oh_eV and source"
            )

        def parse_corrections(name: str) -> AdsorbateFreeEnergyCorrections:
            raw = correction_sets[name]
            if not isinstance(raw, dict) or set(raw) != {"H", "O", "OH", "OOH"}:
                raise ValueError(f"{name} corrections require exactly H, O, OH and OOH")
            return AdsorbateFreeEnergyCorrections(
                h_eV=float(raw["H"]),
                o_eV=float(raw["O"]),
                oh_eV=float(raw["OH"]),
                ooh_eV=float(raw["OOH"]),
            )

        return cls(
            correction_source=str(values["correction_source"]),
            her_equilibrium_potential_V=float(potentials["her"]),
            oer_orr_equilibrium_potential_V=float(potentials["oer_orr"]),
            solv=parse_corrections("solv"),
            nonsolv=parse_corrections("nonsolv"),
            free_energy_sum_tolerance_eV=float(values["free_energy_sum_tolerance_eV"]),
            ooh_oh_scaling_eV=float(scaling["ooh_minus_oh_eV"]),
            scaling_source=str(scaling["source"]),
        )


@dataclass(frozen=True, slots=True)
class GammaConfig:
    """대칭 Slab 표면에너지 식과 단위변환 설정."""

    surfaces_per_slab: int
    eV_A2_to_J_m2: float

    def __post_init__(self) -> None:
        if self.surfaces_per_slab < 1:
            raise ValueError("surfaces_per_slab must be positive")
        if self.eV_A2_to_J_m2 <= 0.0:
            raise ValueError("eV_A2_to_J_m2 must be positive")


@dataclass(frozen=True, slots=True)
class WulffConfig:
    """Miller 열거, 동률 표기와 Wulff 수치 판정 설정.

    주의
    ----
    대표 γ 를 걸러내는 최소 문턱값은 없다. γ < 0 은 개별 값을 버리는 대신 그 Bulk 전체의
    Wulff 를 만들지 않는 것으로 처리하며, 그 판정은 설정이 아니라 물리 규칙이므로
    :mod:`arcas.properties.wulff` 에 고정되어 있다.
    """

    max_miller_index: int
    miller_equivalence_tolerance: float
    reciprocal_symmetry_symprec: float
    tie_tolerance_J_m2: float
    on_wulff_tolerance_J_m2: float
    stable_area_fraction_tolerance: float
    area_fraction_sum_min: float
    area_fraction_sum_max: float
    r_trigonal_spacegroups: tuple[int, ...]
    rhombohedral_length_tolerance_A: float
    conventional_to_primitive_matrix: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if self.max_miller_index < 1:
            raise ValueError("max_miller_index must be positive")
        positive = (
            self.miller_equivalence_tolerance,
            self.reciprocal_symmetry_symprec,
            self.tie_tolerance_J_m2,
            self.on_wulff_tolerance_J_m2,
            self.stable_area_fraction_tolerance,
            self.rhombohedral_length_tolerance_A,
        )
        if min(positive) <= 0.0:
            raise ValueError("Wulff tolerances must be positive")
        if not 0.0 < self.area_fraction_sum_min < self.area_fraction_sum_max:
            raise ValueError("invalid Wulff area-fraction sum bounds")
        if not self.r_trigonal_spacegroups:
            raise ValueError("r_trigonal_spacegroups cannot be empty")
        matrix = np.asarray(self.conventional_to_primitive_matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("conventional_to_primitive_matrix must be finite 3x3")

    @property
    def transformation_matrix(self) -> np.ndarray:
        """R-trigonal 변환행렬을 새 NumPy 배열로 반환합니다."""

        return np.asarray(self.conventional_to_primitive_matrix, dtype=float)


@dataclass(frozen=True, slots=True)
class StabilityConfig:
    """bulk energy-above-hull 판정 문턱값.

    입력값
    ------
    stable_threshold_eV_atom
        이 값 이하의 ``e_above_hull``을 안정으로 본다. 수치 잡음만 허용하는 작은 값이다.
    metastable_threshold_eV_atom
        이 값 이하를 준안정으로 본다. 문헌에서 흔히 쓰는 0.1 eV/atom이 기본값이다.

    주의
    ----
    hull reference(PBE DFT)와 SevenNet ``mpa``의 눈금 차이는 실측 표준편차 0.0106 eV/atom
    이다. 문턱값이 그보다 작으면 판정이 계산 잡음에 좌우된다.
    """

    stable_threshold_eV_atom: float
    metastable_threshold_eV_atom: float

    def __post_init__(self) -> None:
        if self.stable_threshold_eV_atom < 0.0:
            raise ValueError("stable_threshold_eV_atom must not be negative")
        if self.metastable_threshold_eV_atom < self.stable_threshold_eV_atom:
            raise ValueError(
                "metastable_threshold_eV_atom must not be smaller than "
                "stable_threshold_eV_atom"
            )


@dataclass(frozen=True, slots=True)
class PropertyConfig:
    """한 실행 전체에 전달할 gamma/Wulff/stability 설정 묶음."""

    gamma: GammaConfig
    wulff: WulffConfig
    stability: StabilityConfig

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "PropertyConfig":
        """기본 ``configs/properties/gamma_wulff.yaml`` 또는 지정 파일을 읽습니다."""

        source = (
            default_config_path("properties/gamma_wulff.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError("unsupported analysis config schema_version")
        gamma_values = document.get("gamma")
        wulff_values = document.get("wulff")
        stability_values = document.get("stability")
        if (
            not isinstance(gamma_values, dict)
            or not isinstance(wulff_values, dict)
            or not isinstance(stability_values, dict)
        ):
            raise ValueError(
                "analysis YAML requires gamma, wulff and stability mappings"
            )
        wulff_values = dict(wulff_values)
        wulff_values["r_trigonal_spacegroups"] = tuple(
            int(value) for value in wulff_values["r_trigonal_spacegroups"]
        )
        wulff_values["conventional_to_primitive_matrix"] = tuple(
            tuple(float(value) for value in row)
            for row in wulff_values["conventional_to_primitive_matrix"]
        )
        return cls(
            gamma=GammaConfig(**gamma_values),
            wulff=WulffConfig(**wulff_values),
            stability=StabilityConfig(**dict(stability_values)),
        )


#: schema 1 ``plot`` 절의 그림 스타일 key. 지금은 ``configs/plots/reaction_path.yaml``이 소유한다.
#: 과거 campaign snapshot과 NEB manifest를 다시 읽을 수 있도록 이 key들은 받아서 버린다.
_LEGACY_REACTION_PATH_STYLE_KEYS = frozenset(
    {
        "figure_size_inches",
        "dpi",
        "font_size",
        "legend_font_size",
        "line_width",
        "marker_size",
        "path_color",
        "maximum_color",
        "grid_alpha",
        "diagram_plateau_width",
        "diagram_curve_points",
        "diagram_line_style",
        "diagram_vertical_margin",
    }
)

#: 반응 경로 그림을 저장할 수 있는 형식. 실제 그림 저장은 ``arcas.plots.sheet``가 한다.
_REACTION_PATH_PLOT_FORMATS = frozenset({"png", "pdf", "svg"})


@dataclass(frozen=True, slots=True)
class ReactionPathConfig:
    """원자 보존 경로의 peak 판정과 파생 그림을 만들지 여부만 정하는 독립 설정.

    계산 엔진의 힘 수렴 문턱과 에너지 peak 동률 문턱은 의미가 다르므로 이 설정을
    NEB 수치 설정과 결합하지 않는다. ``plot_enabled``와 ``plot_formats``는 workflow가 그림을
    저장할지와 어떤 형식으로 저장할지를 정한다. 그림 스타일은 이 설정이 모른다(schema 2).
    source hash는 원본 YAML, to_dict는 유효값을 남긴다.
    """

    peak_energy_tolerance_eV: float
    plot_enabled: bool
    plot_formats: tuple[str, ...]
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        value = self.peak_energy_tolerance_eV
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("peak_energy_tolerance_eV must be finite and positive")
        if not isinstance(self.plot_enabled, bool):
            raise ValueError("plot_enabled must be boolean")
        if (
            not isinstance(self.plot_formats, (list, tuple))
            or not self.plot_formats
            or any(
                not isinstance(item, str) or item not in _REACTION_PATH_PLOT_FORMATS
                for item in self.plot_formats
            )
            or len(set(self.plot_formats)) != len(self.plot_formats)
        ):
            raise ValueError("plot_formats must contain unique png/pdf/svg entries")
        # YAML list를 immutable tuple로 정규화해야 실행 도중 설정이 바뀌지 않는다.
        object.__setattr__(self, "plot_formats", tuple(self.plot_formats))

    def to_dict(self) -> dict:
        """원본 파일 정보와 유효 설정을 YAML/JSON 호환값으로 반환한다."""
        from dataclasses import asdict

        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, values: dict) -> "ReactionPathConfig":
        """:meth:`to_dict` 결과(과거 NEB manifest 포함)에서 설정을 복원한다.

        2026-11-21 이전 manifest에는 그림 스타일 field가 함께 저장되어 있다. 그 값은
        ``plots`` 설정이 대신 소유하므로 알려진 이름만 버리고, 모르는 key는 거부한다.
        """
        known = {"peak_energy_tolerance_eV", "plot_enabled", "plot_formats"}
        known |= {"source_path", "source_sha256"}
        unknown = set(values) - known - _LEGACY_REACTION_PATH_STYLE_KEYS
        if unknown:
            raise ValueError(f"unknown reaction path config fields: {sorted(unknown)}")
        return cls(**{key: values[key] for key in known if key in values})

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ReactionPathConfig":
        """기본 reaction_path.yaml 또는 사용자가 지정한 설정을 한 번 읽는다.

        오류
        ----
        오타가 기본값으로 묻히지 않도록 알 수 없는 키와 누락된 키를 모두 거부한다.

        주의
        ----
        schema 1(그림 스타일 포함) 파일도 읽는다. 배포된 campaign snapshot을 재현하기
        위해서다. 스타일 key는 이름만 확인하고 버린다.
        """
        from arcas.config.checksums import file_sha256

        source = (
            default_config_path("properties/reaction_path.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if set(document) != {"schema_version", "reaction_path", "plot"}:
            raise ValueError(
                "reaction_path YAML requires schema_version, reaction_path and plot"
            )
        schema = document["schema_version"]
        if type(schema) is not int or schema not in (1, 2):
            raise ValueError("unsupported reaction_path config schema_version")
        analysis, plot = document["reaction_path"], document["plot"]
        if not isinstance(analysis, dict) or set(analysis) != {
            "peak_energy_tolerance_eV"
        }:
            raise ValueError("reaction_path requires exactly peak_energy_tolerance_eV")
        expected_plot = {"enabled", "formats"}
        if schema == 1:
            expected_plot |= _LEGACY_REACTION_PATH_STYLE_KEYS
        if not isinstance(plot, dict) or set(plot) != expected_plot:
            raise ValueError("plot has missing or unexpected settings")
        return cls(
            peak_energy_tolerance_eV=analysis["peak_energy_tolerance_eV"],
            plot_enabled=plot["enabled"],
            plot_formats=plot["formats"],
            source_path=str(source.resolve()),
            source_sha256=file_sha256(source),
        )


@dataclass(frozen=True, slots=True)
class ElectronicStructureConfig:
    """DOS·band 해석의 수치 기준(band gap 판정 허용오차, band center 적분 구간)."""

    fermi_tolerance_eV: float
    band_center_window_eV: tuple[float, float] | None
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        value = self.fermi_tolerance_eV
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError("fermi_tolerance_eV must be finite and positive")
        window = self.band_center_window_eV
        if window is not None:
            if (
                len(window) != 2
                or not np.isfinite(np.asarray(window, dtype=float)).all()
                or window[0] >= window[1]
            ):
                raise ValueError(
                    "band_center_window_eV must be [low, high] with low < high"
                )
            object.__setattr__(
                self, "band_center_window_eV", (float(window[0]), float(window[1]))
            )

    def to_dict(self) -> dict:
        """출처 기록용 유효 설정."""
        window = self.band_center_window_eV
        return {
            "fermi_tolerance_eV": self.fermi_tolerance_eV,
            "band_center_window_eV": None if window is None else list(window),
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ElectronicStructureConfig":
        """기본 ``electronic_structure.yaml`` 또는 지정한 YAML을 한 번 읽는다.

        오류
        ----
        알 수 없는 key와 누락된 key를 모두 거부한다.
        """
        from arcas.config.checksums import file_sha256

        source = (
            default_config_path("properties/electronic_structure.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if set(document) != {"schema_version", "electronic_structure"}:
            raise ValueError(
                "electronic_structure YAML requires schema_version and electronic_structure"
            )
        if document["schema_version"] != 1:
            raise ValueError("unsupported electronic_structure config schema_version")
        values = document["electronic_structure"]
        expected = {"fermi_tolerance_eV", "band_center_window_eV"}
        if not isinstance(values, dict) or set(values) != expected:
            raise ValueError("electronic_structure has missing or unexpected settings")
        return cls(**values, source_path=str(source), source_sha256=file_sha256(source))
