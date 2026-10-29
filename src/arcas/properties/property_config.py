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
    """HER/OER/ORR 자유에너지와 3×2 diagram을 위한 읽기 전용 설정.

    이 설정은 gamma/Wulff용 :class:`PropertyConfig`와 독립적이다. electrocatalysis만 실행할
    때 관계없는 Miller·Wulff 설정까지 읽게 만들지 않기 위해 두 설정 묶음을 결합하지 않는다.
    """

    correction_source: str
    her_equilibrium_potential_V: float
    oer_orr_equilibrium_potential_V: float
    solv: AdsorbateFreeEnergyCorrections
    nonsolv: AdsorbateFreeEnergyCorrections
    free_energy_sum_tolerance_eV: float
    figure_size_inches: tuple[float, float]
    dpi: int
    font_size: float
    legend_font_size: float
    legend_anchor: tuple[float, float]
    plot_area_top: float
    state_width_fraction: float
    annotation_margin_fraction: float
    her_annotation_location: str
    oer_annotation_location: str
    orr_annotation_location: str
    show_pds_arrow: bool
    pds_arrow_color: str
    pds_arrow_line_width: float
    pds_arrow_head_size: float
    show_zero_potential: bool
    show_equilibrium_potential: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.correction_source, str)
            or not self.correction_source.strip()
        ):
            raise ValueError("correction_source cannot be empty")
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
            len(self.figure_size_inches) != 2
            or not np.isfinite(np.asarray(self.figure_size_inches, dtype=float)).all()
            or min(self.figure_size_inches) <= 0.0
        ):
            raise ValueError(
                "figure_size_inches must contain two positive finite values"
            )
        if self.dpi < 1:
            raise ValueError("diagram dpi must be positive")
        font_sizes = (self.font_size, self.legend_font_size)
        if (
            not np.isfinite(np.asarray(font_sizes, dtype=float)).all()
            or min(font_sizes) <= 0.0
        ):
            raise ValueError("diagram font sizes must be positive and finite")
        if (
            len(self.legend_anchor) != 2
            or not np.isfinite(np.asarray(self.legend_anchor, dtype=float)).all()
        ):
            raise ValueError("legend_anchor must contain two finite values")
        if not 0.0 < self.plot_area_top < 1.0:
            raise ValueError("plot_area_top must be between 0 and 1")
        if not 0.0 < self.state_width_fraction < 1.0:
            raise ValueError("state_width_fraction must be between 0 and 1")
        if (
            not np.isfinite(self.annotation_margin_fraction)
            or not 0.0 <= self.annotation_margin_fraction < 0.5
        ):
            raise ValueError(
                "annotation_margin_fraction must be finite and in [0, 0.5)"
            )
        allowed_annotation_locations = {"upper_left", "lower_left"}
        annotation_locations = (
            self.her_annotation_location,
            self.oer_annotation_location,
            self.orr_annotation_location,
        )
        if any(
            location not in allowed_annotation_locations
            for location in annotation_locations
        ):
            raise ValueError(
                "annotation locations must be 'upper_left' or 'lower_left'"
            )
        if not isinstance(self.show_pds_arrow, bool):
            raise ValueError("show_pds_arrow must be boolean")
        if (
            not isinstance(self.pds_arrow_color, str)
            or not self.pds_arrow_color.strip()
        ):
            raise ValueError("pds_arrow_color cannot be empty")
        pds_arrow_sizes = (
            self.pds_arrow_line_width,
            self.pds_arrow_head_size,
        )
        if (
            not np.isfinite(np.asarray(pds_arrow_sizes, dtype=float)).all()
            or min(pds_arrow_sizes) <= 0.0
        ):
            raise ValueError("PDS arrow line width and head size must be positive")
        if not (self.show_zero_potential or self.show_equilibrium_potential):
            raise ValueError("diagram must show at least one potential")

    def corrections(self, name: str) -> AdsorbateFreeEnergyCorrections:
        """``solv`` 또는 ``nonsolv`` 보정값을 이름으로 반환한다."""

        if name == "solv":
            return self.solv
        if name == "nonsolv":
            return self.nonsolv
        raise ValueError("correction name must be 'solv' or 'nonsolv'")

    def annotation_location(self, reaction: str) -> str:
        """반응별 결과 설명문의 패널 내 위치를 반환한다.

        ORR처럼 아래로 진행하는 경로와 OER처럼 위로 진행하는 경로에 같은 위치를 강제하면
        설명문이 자유에너지선을 가릴 수 있으므로 반응 행마다 위치를 독립적으로 관리한다.
        """

        if reaction == "her":
            return self.her_annotation_location
        if reaction == "oer":
            return self.oer_annotation_location
        if reaction == "orr":
            return self.orr_annotation_location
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
        """

        source = (
            default_config_path("properties/electrocatalysis.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 3:
            raise ValueError("unsupported electrocatalysis config schema_version")

        values = document.get("electrocatalysis")
        diagram = document.get("diagram")
        if not isinstance(values, dict) or not isinstance(diagram, dict):
            raise ValueError(
                "electrocatalysis YAML requires electrocatalysis and diagram mappings"
            )
        expected_value_keys = {
            "correction_source",
            "equilibrium_potentials_V",
            "free_energy_corrections_eV",
            "free_energy_sum_tolerance_eV",
        }
        expected_diagram_keys = {
            "figure_size_inches",
            "dpi",
            "font_size",
            "legend_font_size",
            "legend_anchor",
            "plot_area_top",
            "state_width_fraction",
            "annotation_margin_fraction",
            "annotation_locations",
            "pds_arrow",
            "show_zero_potential",
            "show_equilibrium_potential",
        }
        if set(values) != expected_value_keys:
            raise ValueError(
                "electrocatalysis mapping has missing or unexpected settings: "
                f"{sorted(set(values) ^ expected_value_keys)}"
            )
        if set(diagram) != expected_diagram_keys:
            raise ValueError(
                "diagram mapping has missing or unexpected settings: "
                f"{sorted(set(diagram) ^ expected_diagram_keys)}"
            )
        if not isinstance(values["correction_source"], str):
            raise ValueError("correction_source must be a string")
        if not isinstance(diagram["dpi"], int) or isinstance(diagram["dpi"], bool):
            raise ValueError("diagram.dpi must be an integer")
        if not all(
            isinstance(diagram[key], bool)
            for key in ("show_zero_potential", "show_equilibrium_potential")
        ):
            raise ValueError("diagram potential switches must be boolean")
        potentials = values.get("equilibrium_potentials_V")
        correction_sets = values.get("free_energy_corrections_eV")
        annotation_locations = diagram.get("annotation_locations")
        pds_arrow = diagram.get("pds_arrow")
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
        if (
            not isinstance(annotation_locations, dict)
            or set(annotation_locations) != {"her", "oer", "orr"}
            or not all(
                isinstance(location, str) for location in annotation_locations.values()
            )
        ):
            raise ValueError(
                "diagram.annotation_locations requires exactly string values for "
                "her, oer and orr"
            )
        if not isinstance(pds_arrow, dict) or set(pds_arrow) != {
            "show",
            "color",
            "line_width",
            "head_size",
        }:
            raise ValueError(
                "diagram.pds_arrow requires exactly show, color, line_width and head_size"
            )
        if not isinstance(pds_arrow["show"], bool):
            raise ValueError("diagram.pds_arrow.show must be boolean")
        if not isinstance(pds_arrow["color"], str):
            raise ValueError("diagram.pds_arrow.color must be a string")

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

        figure_size = diagram.get("figure_size_inches")
        if not isinstance(figure_size, (list, tuple)) or len(figure_size) != 2:
            raise ValueError("diagram.figure_size_inches requires exactly two values")
        legend_anchor = diagram.get("legend_anchor")
        if not isinstance(legend_anchor, (list, tuple)) or len(legend_anchor) != 2:
            raise ValueError("diagram.legend_anchor requires exactly two values")

        return cls(
            correction_source=str(values["correction_source"]),
            her_equilibrium_potential_V=float(potentials["her"]),
            oer_orr_equilibrium_potential_V=float(potentials["oer_orr"]),
            solv=parse_corrections("solv"),
            nonsolv=parse_corrections("nonsolv"),
            free_energy_sum_tolerance_eV=float(values["free_energy_sum_tolerance_eV"]),
            figure_size_inches=(float(figure_size[0]), float(figure_size[1])),
            dpi=diagram["dpi"],
            font_size=float(diagram["font_size"]),
            legend_font_size=float(diagram["legend_font_size"]),
            legend_anchor=(float(legend_anchor[0]), float(legend_anchor[1])),
            plot_area_top=float(diagram["plot_area_top"]),
            state_width_fraction=float(diagram["state_width_fraction"]),
            annotation_margin_fraction=float(diagram["annotation_margin_fraction"]),
            her_annotation_location=annotation_locations["her"],
            oer_annotation_location=annotation_locations["oer"],
            orr_annotation_location=annotation_locations["orr"],
            show_pds_arrow=pds_arrow["show"],
            pds_arrow_color=pds_arrow["color"],
            pds_arrow_line_width=float(pds_arrow["line_width"]),
            pds_arrow_head_size=float(pds_arrow["head_size"]),
            show_zero_potential=diagram["show_zero_potential"],
            show_equilibrium_potential=diagram["show_equilibrium_potential"],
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


@dataclass(frozen=True, slots=True)
class ReactionPathConfig:
    """원자 보존 경로의 peak 판정과 파생 그림에만 사용하는 독립 설정.

    계산 엔진의 힘 수렴 문턱과 에너지 peak 동률 문턱은 의미가 다르므로 이 설정을
    NEB 수치 설정과 결합하지 않는다. source hash는 원본 YAML, to_dict는 유효값을 남긴다.
    """

    peak_energy_tolerance_eV: float
    plot_enabled: bool
    plot_formats: tuple[str, ...]
    figure_size_inches: tuple[float, float]
    dpi: int
    font_size: float
    legend_font_size: float
    line_width: float
    marker_size: float
    path_color: str
    maximum_color: str
    grid_alpha: float
    diagram_plateau_width: float
    diagram_curve_points: int
    diagram_line_style: str
    diagram_vertical_margin: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        positive = {
            "peak_energy_tolerance_eV": self.peak_energy_tolerance_eV,
            "font_size": self.font_size,
            "legend_font_size": self.legend_font_size,
            "line_width": self.line_width,
            "marker_size": self.marker_size,
        }
        for name, value in positive.items():
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.plot_enabled, bool):
            raise ValueError("plot_enabled must be boolean")
        if (
            not isinstance(self.plot_formats, (list, tuple))
            or not self.plot_formats
            or any(
                not isinstance(value, str) or value not in {"png", "svg"}
                for value in self.plot_formats
            )
            or len(set(self.plot_formats)) != len(self.plot_formats)
        ):
            raise ValueError("plot_formats must contain unique png/svg entries")
        if (
            not isinstance(self.figure_size_inches, (list, tuple))
            or len(self.figure_size_inches) != 2
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                for value in self.figure_size_inches
            )
            or not np.isfinite(np.asarray(self.figure_size_inches, dtype=float)).all()
            or min(self.figure_size_inches) <= 0
        ):
            raise ValueError(
                "figure_size_inches must contain two positive finite values"
            )
        if isinstance(self.dpi, bool) or not isinstance(self.dpi, int) or self.dpi < 1:
            raise ValueError("dpi must be a positive integer")
        if (
            isinstance(self.grid_alpha, (bool, np.bool_))
            or not isinstance(self.grid_alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(self.grid_alpha)
            or not 0 <= self.grid_alpha <= 1
        ):
            raise ValueError("grid_alpha must be finite and between zero and one")
        if (
            isinstance(self.diagram_plateau_width, bool)
            or not isinstance(self.diagram_plateau_width, (int, float))
            or not np.isfinite(self.diagram_plateau_width)
            or not 0 < self.diagram_plateau_width < 1
        ):
            raise ValueError("diagram_plateau_width must be between zero and one")
        if (
            type(self.diagram_curve_points) is not int
            or self.diagram_curve_points < 3
            or self.diagram_curve_points % 2 != 1
        ):
            raise ValueError("diagram_curve_points must be an odd integer >= 3")
        if (
            isinstance(self.diagram_vertical_margin, bool)
            or not isinstance(self.diagram_vertical_margin, (int, float))
            or not np.isfinite(self.diagram_vertical_margin)
            or not 0 < self.diagram_vertical_margin < 1
        ):
            raise ValueError("diagram_vertical_margin must be between zero and one")
        if self.diagram_line_style not in {"-", "--", ":", "-."}:
            raise ValueError("unsupported diagram_line_style")
        for name in ("path_color", "maximum_color"):
            if (
                not isinstance(getattr(self, name), str)
                or not getattr(self, name).strip()
            ):
                raise ValueError(f"{name} must be a nonempty string")
        # YAML list를 immutable tuple로 정규화해야 실행 도중 설정이 바뀌지 않는다.
        object.__setattr__(self, "plot_formats", tuple(self.plot_formats))
        object.__setattr__(self, "figure_size_inches", tuple(self.figure_size_inches))

    def to_dict(self) -> dict:
        """원본 파일 정보와 유효 설정을 YAML/JSON 호환값으로 반환한다."""
        from dataclasses import asdict

        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ReactionPathConfig":
        """기본 reaction_path.yaml 또는 사용자가 지정한 설정을 한 번 읽는다.

        오류
        ----
        오타가 기본값으로 묻히지 않도록 알 수 없는 키와 누락된 키를 모두 거부한다.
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
        if (
            type(document["schema_version"]) is not int
            or document["schema_version"] != 1
        ):
            raise ValueError("unsupported reaction_path config schema_version")
        analysis, plot = document["reaction_path"], document["plot"]
        if not isinstance(analysis, dict) or set(analysis) != {
            "peak_energy_tolerance_eV"
        }:
            raise ValueError("reaction_path requires exactly peak_energy_tolerance_eV")
        expected_plot = {
            "enabled",
            "formats",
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
        if not isinstance(plot, dict) or set(plot) != expected_plot:
            raise ValueError("plot has missing or unexpected settings")
        values = dict(plot)
        values["plot_enabled"] = values.pop("enabled")
        values["plot_formats"] = values.pop("formats")
        return cls(
            **analysis,
            **values,
            source_path=str(source.resolve()),
            source_sha256=file_sha256(source),
        )
