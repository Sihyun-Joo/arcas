"""Immutable plot styling configuration loaded once from YAML for the ``plots`` module.

The *Config dataclass in the plots module is defined solely in this file (following rules like
structures.structure_config). This module is a leaf and does not import other modules within the
same package nor matplotlib, enabling configuration validation even in environments without a
plotting library.

Physical settings (corrections, tolerances, etc.) are not defined here; they belong to the
``properties`` settings.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from arcas.config import default_config_path, file_sha256, load_yaml_mapping

#: Supported file formats. png is raster, pdf and svg are vector formats that include fonts.
_SUPPORTED_FORMATS = frozenset({"png", "pdf", "svg"})

#: Mapping (section, key) in ``configs/plots/sheet.yaml`` to ``SheetConfig`` field name. YAML
#: groups settings hierarchically for human readability, while code accesses them via flat
#: fields. This table establishes the correspondence between both formats, enabling unified
#: validation of missing/incorrect keys and field population.
_SHEET_YAML_FIELDS: dict[str, dict[str, str]] = {
    "font": {
        "family": "font_family",
        "files": "font_files",
        "size_pt": "font_size_pt",
        "label_pt": "label_size_pt",
        "tick_pt": "tick_size_pt",
        "legend_pt": "legend_size_pt",
        "panel_label_pt": "panel_label_size_pt",
    },
    "sheet": {
        "single_mm": "single_width_mm",
        "double_mm": "double_width_mm",
        "panel_aspect": "panel_aspect",
    },
    "axes": {
        "spine_width": "spine_width",
        "tick_length": "tick_length",
        "minor_tick_length": "minor_tick_length",
        "tick_pad": "tick_pad",
        "label_pad": "label_pad",
    },
    "lines": {
        "width": "line_width",
        "marker": "marker",
        "marker_size": "marker_size",
        "band_alpha": "band_alpha",
    },
    "colors": {
        "primary": "primary_color",
        "categorical": "categorical_colors",
        "sequential_cmap": "sequential_cmap",
    },
    "legend": {
        "frameon": "legend_frameon",
        "handle_length": "legend_handle_length",
        "border_pad": "legend_border_pad",
    },
    "panel_label": {"offset": "panel_label_offset"},
    "output": {
        "formats": "formats",
        "dpi": "raster_dpi",
        "pad_inches": "pad_inches",
    },
}


#: Matplotlib line styles supported by ARCAS. Use solid lines by default.
_LINE_STYLES = frozenset({"-", "--", ":", "-."})

#: Explanation location within the reaction diagram panel.
_ANNOTATION_LOCATIONS = frozenset({"upper_left", "lower_left"})


def _is_real(value: Any) -> bool:
    """Determine if a value is a finite float excluding boolean; YAML's ``true`` is not considered
    finite.
    """
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _require_positive(name: str, value: Any) -> None:
    if not _is_real(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _require_nonnegative(name: str, value: Any) -> None:
    if not _is_real(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _require_text(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")


def _require_fraction(name: str, value: Any) -> None:
    """Verify that the ratio is between 0 and 1 (excluding the endpoints)."""
    if not _is_real(value) or not 0 < value < 1:
        raise ValueError(f"{name} must be between zero and one")


def _require_width(name: str, value: Any) -> None:
    """Return the sheet width as either ``single`` or ``double`` or a numeric value in mm
    (:func:`arcas.plots.sheet.new_sheet`).
    """
    if value in ("single", "double"):
        return
    if not _is_real(value) or value <= 0:
        raise ValueError(
            f"{name} must be 'single', 'double' or a positive length in mm"
        )


def _require_line_style(name: str, value: Any) -> None:
    if value not in _LINE_STYLES:
        raise ValueError(f"{name} must be one of {sorted(_LINE_STYLES)}")


def _require_pair(name: str, value: Any) -> tuple[float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(_is_real(item) for item in value)
    ):
        raise ValueError(f"{name} must contain two finite numbers")
    return (float(value[0]), float(value[1]))


def _plain_dict(config: Any) -> dict[str, Any]:
    """Convert the configuration dataclass to a YAML/JSON-compatible dict for provenance recording."""
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in asdict(config).items()
    }


def _load_section(
    cls: type,
    relative_path: str,
    path: str | Path | None,
    section: str,
    sections: frozenset[str],
) -> Any:
    """Read one cell from a YAML file by figure type and create a settings object.

    Set YAML key names to match dataclass field names to enable missing/typos key checking and
    object creation via a single field list. Only verify names across different sections of the
    same file.

    Raises
    ------
    Raises ValueError if the schema is not 1, contains an unknown section, or the section's key
    differs from the field.
    """
    source = (
        default_config_path(relative_path)
        if path is None
        else Path(path).expanduser().resolve()
    )
    document = load_yaml_mapping(source)
    expected = {"schema_version", *sections}
    if set(document) != expected:
        raise ValueError(
            f"{relative_path} has missing or unexpected sections: "
            f"{sorted(set(document) ^ expected)}"
        )
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError(f"unsupported {relative_path} schema_version")
    mapping = document[section]
    names = {item.name for item in fields(cls)} - {"source_path", "source_sha256"}
    if not isinstance(mapping, dict) or set(mapping) != names:
        missing = sorted(names - set(mapping or {}))
        unexpected = sorted(set(mapping or {}) - names)
        raise ValueError(
            f"{relative_path} section {section!r} has missing or unexpected keys: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return cls(**mapping, source_path=str(source), source_sha256=file_sha256(source))


def _require_text_sequence(name: str, value: Any, *, allow_empty: bool) -> None:
    if (
        not isinstance(value, (list, tuple))
        or (not value and not allow_empty)
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{name} must be a list of nonempty strings")


@dataclass(frozen=True, slots=True)
class SheetConfig:
    """Shared sheet style for all ARCAS plots (font, size, axes, color, file format).

    Related figures share a single configuration for consistent type sizes. Names indicate units
    in mm, pt or inches. Both ``panel_aspect`` and ``band_alpha`` are dimensionless.
    """

    font_family: str
    font_files: tuple[str, ...]
    font_size_pt: float
    label_size_pt: float
    tick_size_pt: float
    legend_size_pt: float
    panel_label_size_pt: float
    ink_color: str
    single_width_mm: float
    double_width_mm: float
    panel_aspect: float
    spine_width: float
    tick_length: float
    minor_tick_length: float
    tick_pad: float
    label_pad: float
    line_width: float
    marker: str
    marker_size: float
    band_alpha: float
    primary_color: str
    categorical_colors: tuple[str, ...]
    sequential_cmap: str
    legend_frameon: bool
    legend_handle_length: float
    legend_border_pad: float
    panel_label_offset: tuple[float, float]
    formats: tuple[str, ...]
    raster_dpi: int
    pad_inches: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "font_size_pt",
            "label_size_pt",
            "tick_size_pt",
            "legend_size_pt",
            "panel_label_size_pt",
            "single_width_mm",
            "double_width_mm",
            "panel_aspect",
            "spine_width",
            "tick_length",
            "minor_tick_length",
            "line_width",
            "marker_size",
            "legend_handle_length",
        ):
            _require_positive(name, getattr(self, name))
        for name in ("tick_pad", "label_pad", "legend_border_pad", "pad_inches"):
            _require_nonnegative(name, getattr(self, name))
        for name in (
            "font_family",
            "ink_color",
            "marker",
            "primary_color",
            "sequential_cmap",
        ):
            _require_text(name, getattr(self, name))
        # An empty list selects the system font family directly.
        _require_text_sequence("font_files", self.font_files, allow_empty=True)
        _require_text_sequence(
            "categorical_colors", self.categorical_colors, allow_empty=False
        )
        if not _is_real(self.band_alpha) or not 0 <= self.band_alpha <= 1:
            raise ValueError("band_alpha must be between zero and one")
        if not isinstance(self.legend_frameon, bool):
            raise ValueError("legend_frameon must be boolean")
        if (
            not isinstance(self.panel_label_offset, (list, tuple))
            or len(self.panel_label_offset) != 2
            or not all(_is_real(value) for value in self.panel_label_offset)
        ):
            raise ValueError("panel_label_offset must contain two finite numbers")
        if (
            not isinstance(self.formats, (list, tuple))
            or not self.formats
            or any(value not in _SUPPORTED_FORMATS for value in self.formats)
            or len(set(self.formats)) != len(self.formats)
        ):
            raise ValueError("formats must contain unique png/pdf/svg entries")
        if type(self.raster_dpi) is not int or self.raster_dpi < 1:
            raise ValueError("raster_dpi must be a positive integer")
        # Convert YAML list to immutable tuple so settings don't change during plotting.
        for name in ("font_files", "categorical_colors", "formats"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(
            self,
            "panel_label_offset",
            tuple(float(value) for value in self.panel_label_offset),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the original file information and the actual applied settings as YAML/JSON-compatible
        values.
        """
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SheetConfig":
        """Read the basic ``configs/plots/sheet.yaml`` or the specified YAML once.

        Parameters
        ----------
        path
            Path to the YAML file to read. If ``None``, reads ARCAS default settings.

        Returns
        -------
        :class:`SheetConfig` that records the original path and SHA-256.

        Raises
        ------
        Rejects unknown keys and missing keys with a ValueError, and also rejects unsupported
        ``schema_version``.
        """
        source = (
            default_config_path("plots/sheet.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        expected = {"schema_version", "ink_color", *_SHEET_YAML_FIELDS}
        if set(document) != expected:
            raise ValueError(
                "sheet YAML has missing or unexpected sections: "
                f"missing={sorted(expected - set(document))}, "
                f"unexpected={sorted(set(document) - expected)}"
            )
        if (
            type(document["schema_version"]) is not int
            or document["schema_version"] != 1
        ):
            raise ValueError("unsupported sheet config schema_version")
        # Resolve the family before saving the settings so the provenance
        # records the font used on this machine. Existing files without a
        # fallback retain the original strict font selection.
        fallback = None
        if isinstance(document["font"], dict) and "fallback_family" in document["font"]:
            fallback = document["font"].pop("fallback_family")
            _require_text("font.fallback_family", fallback)
        values: dict[str, Any] = {"ink_color": document["ink_color"]}
        for section, field_map in _SHEET_YAML_FIELDS.items():
            mapping = document[section]
            if not isinstance(mapping, dict) or set(mapping) != set(field_map):
                raise ValueError(
                    f"sheet YAML section {section!r} requires exactly {sorted(field_map)}"
                )
            for key, field_name in field_map.items():
                values[field_name] = mapping[key]
        if fallback is not None:
            _require_text("font_family", values["font_family"])
            files = values["font_files"]
            _require_text_sequence("font_files", files, allow_empty=True)
            if files and not any(Path(f).expanduser().is_file() for f in files):
                values["font_family"] = fallback
        return cls(
            **values,
            source_path=str(source),
            source_sha256=file_sha256(source),
        )


_ELECTROCATALYSIS_SECTIONS = frozenset({"free_energy_diagram", "volcano"})


@dataclass(frozen=True, slots=True)
class FreeEnergyDiagramConfig:
    """Free energy diagram for HER/OER/ORR (reaction path × solv/nonsolv thermodynamics) plot-specific
    value.

    Equilibrium potentials and other physical values are owned by the ``ElectrocatalysisConfig``
    in ``properties``.
    """

    width: str | float
    row_height_mm: float
    state_width_fraction: float
    state_line_width: float
    vertical_margin: float
    connector_line_width: float
    connector_line_style: str
    zero_potential_color: str
    equilibrium_potential_color: str
    pds_arrow_show: bool
    pds_arrow_color: str
    pds_arrow_line_width: float
    pds_arrow_head_size: float
    show_zero_potential: bool
    show_equilibrium_potential: bool
    show_overpotential: bool
    annotation_margin_fraction: float
    her_annotation_location: str
    oer_annotation_location: str
    orr_annotation_location: str
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        for name in (
            "row_height_mm",
            "state_line_width",
            "connector_line_width",
            "pds_arrow_line_width",
            "pds_arrow_head_size",
        ):
            _require_positive(name, getattr(self, name))
        _require_fraction("state_width_fraction", self.state_width_fraction)
        _require_fraction("vertical_margin", self.vertical_margin)
        _require_line_style("connector_line_style", self.connector_line_style)
        for name in (
            "zero_potential_color",
            "equilibrium_potential_color",
            "pds_arrow_color",
        ):
            _require_text(name, getattr(self, name))
        for name in (
            "pds_arrow_show",
            "show_zero_potential",
            "show_equilibrium_potential",
            "show_overpotential",
        ):
            _require_bool(name, getattr(self, name))
        if not (self.show_zero_potential or self.show_equilibrium_potential):
            raise ValueError("diagram must show at least one potential")
        if (
            not _is_real(self.annotation_margin_fraction)
            or not 0 <= self.annotation_margin_fraction < 0.5
        ):
            raise ValueError("annotation_margin_fraction must be in [0, 0.5)")
        for reaction in ("her", "oer", "orr"):
            if self.annotation_location(reaction) not in _ANNOTATION_LOCATIONS:
                raise ValueError(
                    "annotation locations must be 'upper_left' or 'lower_left'"
                )

    def annotation_location(self, reaction: str) -> str:
        """Place reaction description text below to avoid obstructing the pathway, such as in ORR."""
        if reaction not in ("her", "oer", "orr"):
            raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
        return getattr(self, f"{reaction}_annotation_location")

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "FreeEnergyDiagramConfig":
        """Read the free_energy_diagram section of ``configs/plots/electrocatalysis.yaml``."""
        return _load_section(
            cls,
            "plots/electrocatalysis.yaml",
            path,
            "free_energy_diagram",
            _ELECTROCATALYSIS_SECTIONS,
        )


@dataclass(frozen=True, slots=True)
class VolcanoConfig:
    """Volcano plot (catalyst site + scaling relation limit line) specific value."""

    width: str | float
    height_mm: float
    line_points: int
    descriptor_padding_eV: float
    line_color: str
    point_color: str
    label_points: bool
    label_offset_points: tuple[float, float]
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        if type(self.line_points) is not int or self.line_points < 3:
            raise ValueError("line_points must be an integer >= 3")
        _require_nonnegative("descriptor_padding_eV", self.descriptor_padding_eV)
        _require_text("line_color", self.line_color)
        _require_text("point_color", self.point_color)
        _require_bool("label_points", self.label_points)
        object.__setattr__(
            self,
            "label_offset_points",
            _require_pair("label_offset_points", self.label_offset_points),
        )

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "VolcanoConfig":
        """Read ``configs/plots/electrocatalysis.yaml``'s ``volcano`` section."""
        return _load_section(
            cls,
            "plots/electrocatalysis.yaml",
            path,
            "volcano",
            _ELECTROCATALYSIS_SECTIONS,
        )


@dataclass(frozen=True, slots=True)
class ReactionPathPlotConfig:
    """NEB path, convergence, and reaction energy diagram plot-specific value.

    The peak equality threshold and whether to save the plot are owned by ``properties``'
    ``ReactionPathConfig``.
    """

    width: str | float
    height_mm: float
    path_color: str
    maximum_color: str
    reference_line_style: str
    reference_line_width: float
    diagram_plateau_width: float
    diagram_curve_points: int
    diagram_line_style: str
    diagram_vertical_margin: float
    annotate_transition_states: bool
    transition_state_label_format: str
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        _require_positive("reference_line_width", self.reference_line_width)
        for name in ("path_color", "maximum_color", "transition_state_label_format"):
            _require_text(name, getattr(self, name))
        _require_line_style("reference_line_style", self.reference_line_style)
        _require_line_style("diagram_line_style", self.diagram_line_style)
        _require_fraction("diagram_plateau_width", self.diagram_plateau_width)
        _require_fraction("diagram_vertical_margin", self.diagram_vertical_margin)
        if (
            type(self.diagram_curve_points) is not int
            or self.diagram_curve_points < 3
            or self.diagram_curve_points % 2 != 1
        ):
            raise ValueError("diagram_curve_points must be an odd integer >= 3")
        _require_bool("annotate_transition_states", self.annotate_transition_states)
        try:
            self.transition_state_label_format.format(0.0)
        except (IndexError, KeyError, ValueError) as exc:
            raise ValueError(
                "transition_state_label_format must format one number"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ReactionPathPlotConfig":
        """Read ``configs/plots/reaction_path.yaml``'s ``reaction_path`` section."""
        return _load_section(
            cls,
            "plots/reaction_path.yaml",
            path,
            "reaction_path",
            frozenset({"reaction_path"}),
        )


#: Frame name. ``b_edge`` computes the azimuth in the b-vector direction, while ``custom`` is
#: used as-is.
_VIEW_FRAMES = frozenset({"b_edge", "custom"})

#: Rendering mode. 'light' uses matplotlib vector projection, 'webgl' uses SCALAR Crystal
#: Toolkit capture.
RENDER_MODES = ("light", "webgl")


@dataclass(frozen=True, slots=True)
class ViewSpec:
    """A camera viewpoint for a single structural role (orthographic).

    If ``surface`` is True, only the a·b fractional coordinates are included, and neighbors in
    the c coordinate and c direction periodicity are not affected.
    """

    elevation_deg: float
    frame: str
    azimuth_deg: float
    yaw_deg: float
    surface: bool

    def __post_init__(self) -> None:
        if not _is_real(self.elevation_deg) or not 0 <= self.elevation_deg <= 90:
            raise ValueError("elevation_deg must be between 0 and 90")
        if self.frame not in _VIEW_FRAMES:
            raise ValueError(f"frame must be one of {sorted(_VIEW_FRAMES)}")
        for name in ("azimuth_deg", "yaw_deg"):
            if not _is_real(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        _require_bool("surface", self.surface)


@dataclass(frozen=True, slots=True)
class RenderConfig:
    """Atomic structure rendering style. light and webgl modes share the same rule for size, color, and
    style.
    """

    default_mode: str
    width: str | float
    height_mm: float
    display_radius_A: float
    bond_radius_A: float
    color_scheme: str
    show_cell: bool
    cell_color: str
    cell_line_width: float
    cell_radius_A: float | None
    show_bonds: bool
    show_outside_atoms: bool
    bond_cutoff_scale: float
    atom_edge_darken: float
    atom_edge_width: float
    show_legend: bool
    wrap_tolerance: float
    show_boundary_atoms: bool
    boundary_atom_tolerance: float
    views: dict[str, ViewSpec]
    webgl_python: str | None
    webgl_port: int
    webgl_timeout_s: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.default_mode not in RENDER_MODES:
            raise ValueError(f"default_mode must be one of {RENDER_MODES}")
        _require_width("width", self.width)
        for name in (
            "height_mm",
            "display_radius_A",
            "bond_radius_A",
            "cell_line_width",
            "bond_cutoff_scale",
            "atom_edge_width",
            "wrap_tolerance",
            "webgl_timeout_s",
        ):
            _require_positive(name, getattr(self, name))
        _require_fraction("atom_edge_darken", self.atom_edge_darken)
        if self.color_scheme not in ("VESTA", "Jmol"):
            raise ValueError("color_scheme must be 'VESTA' or 'Jmol'")
        _require_text("cell_color", self.cell_color)
        if self.cell_radius_A is not None:
            _require_positive("cell_radius_A", self.cell_radius_A)
        for name in (
            "show_cell",
            "show_bonds",
            "show_outside_atoms",
            "show_legend",
            "show_boundary_atoms",
        ):
            _require_bool(name, getattr(self, name))
        # A atom should not be present at both the 0 and 1 sides if it is less than 0.5 (the
        # replication direction is fixed to one).
        if (
            not _is_real(self.boundary_atom_tolerance)
            or not 0 < self.boundary_atom_tolerance < 0.5
        ):
            raise ValueError("boundary_atom_tolerance must be in (0, 0.5)")
        if not self.views or not all(
            isinstance(view, ViewSpec) for view in self.views.values()
        ):
            raise ValueError("views must map role names to ViewSpec")
        if self.webgl_python is not None:
            _require_text("webgl_python", self.webgl_python)
        if type(self.webgl_port) is not int or not 1024 <= self.webgl_port <= 65535:
            raise ValueError("webgl_port must be an integer in [1024, 65535]")
        object.__setattr__(self, "views", dict(self.views))

    def view(self, role: str) -> ViewSpec:
        """Return the structural role name at a given point. Do not estimate unknown roles and raise an
        error.
        """
        if role not in self.views:
            raise ValueError(
                f"unknown structure role {role!r}; known: {sorted(self.views)}"
            )
        return self.views[role]

    def to_dict(self) -> dict[str, Any]:
        values = _plain_dict(self)
        values["views"] = {role: asdict(view) for role, view in self.views.items()}
        return values

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "RenderConfig":
        """Read ``configs/plots/render.yaml``.

        Raises
        ------
        Missing or incorrect keys, typos, or invalid time values raise a ``ValueError``.
        """
        source = (
            default_config_path("plots/render.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        expected = {"schema_version", "render", "views", "webgl"}
        if set(document) != expected:
            raise ValueError(
                "render YAML has missing or unexpected sections: "
                f"{sorted(set(document) ^ expected)}"
            )
        if (
            type(document["schema_version"]) is not int
            or document["schema_version"] != 1
        ):
            raise ValueError("unsupported render config schema_version")
        render, views, webgl = document["render"], document["views"], document["webgl"]
        names = {item.name for item in fields(cls)} - {
            "views",
            "webgl_python",
            "webgl_port",
            "webgl_timeout_s",
            "source_path",
            "source_sha256",
        }
        if not isinstance(render, dict) or set(render) != names:
            raise ValueError(
                "render section has missing or unexpected keys: "
                f"{sorted(set(render or {}) ^ names)}"
            )
        view_keys = {item.name for item in fields(ViewSpec)}
        if not isinstance(views, dict) or not all(
            isinstance(value, dict) and set(value) == view_keys
            for value in views.values()
        ):
            raise ValueError(f"each view requires exactly {sorted(view_keys)}")
        if not isinstance(webgl, dict) or set(webgl) != {"python", "port", "timeout_s"}:
            raise ValueError(
                "webgl section requires exactly python, port and timeout_s"
            )
        return cls(
            **render,
            views={role: ViewSpec(**value) for role, value in views.items()},
            webgl_python=webgl["python"],
            webgl_port=webgl["port"],
            webgl_timeout_s=webgl["timeout_s"],
            source_path=str(source),
            source_sha256=file_sha256(source),
        )


_ELECTRONIC_SECTIONS = frozenset({"dos", "band_structure", "dos_stack"})

#: Name of the reserved curve meaning total DOS in stacked pDOS panels.
TOTAL_DOS_CURVE = "total"

#: Panel title position.
_TITLE_LOCATIONS = frozenset({"upper_left", "upper_right"})


def _require_window(name: str, value: Any) -> tuple[float, float]:
    low, high = _require_pair(name, value)
    if low >= high:
        raise ValueError(f"{name} must be [low, high] with low < high")
    return (low, high)


@dataclass(frozen=True, slots=True)
class DosPlotConfig:
    """DOS and pDOS plot-specific values."""

    width: str | float
    height_mm: float
    energy_window_eV: tuple[float, float]
    total_color: str
    total_fill_alpha: float
    fermi_line_style: str
    fermi_line_width: float
    spin_down_negative: bool
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        _require_positive("fermi_line_width", self.fermi_line_width)
        _require_text("total_color", self.total_color)
        _require_line_style("fermi_line_style", self.fermi_line_style)
        _require_bool("spin_down_negative", self.spin_down_negative)
        if not _is_real(self.total_fill_alpha) or not 0 <= self.total_fill_alpha <= 1:
            raise ValueError("total_fill_alpha must be between zero and one")
        object.__setattr__(
            self,
            "energy_window_eV",
            _require_window("energy_window_eV", self.energy_window_eV),
        )

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "DosPlotConfig":
        """Read the ``dos`` section of ``configs/plots/electronic_structure.yaml``."""
        return _load_section(
            cls, "plots/electronic_structure.yaml", path, "dos", _ELECTRONIC_SECTIONS
        )


@dataclass(frozen=True, slots=True)
class BandStructurePlotConfig:
    """Band structure and DOS plot-specific values."""

    width: str | float
    height_mm: float
    energy_window_eV: tuple[float, float]
    band_color: str
    spin_down_color: str
    kpath_line_width: float
    fermi_line_style: str
    fermi_line_width: float
    side_dos_width_ratio: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        for name in ("height_mm", "kpath_line_width", "fermi_line_width"):
            _require_positive(name, getattr(self, name))
        for name in ("band_color", "spin_down_color"):
            _require_text(name, getattr(self, name))
        _require_line_style("fermi_line_style", self.fermi_line_style)
        _require_positive("side_dos_width_ratio", self.side_dos_width_ratio)
        object.__setattr__(
            self,
            "energy_window_eV",
            _require_window("energy_window_eV", self.energy_window_eV),
        )

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "BandStructurePlotConfig":
        """Read the band_structure section of configs/plots/electronic_structure.yaml."""
        return _load_section(
            cls,
            "plots/electronic_structure.yaml",
            path,
            "band_structure",
            _ELECTRONIC_SECTIONS,
        )


_CHARGE_SECTIONS = frozenset({"bader", "profile", "isosurface"})


@dataclass(frozen=True, slots=True)
class BaderPlotConfig:
    """Bader charge-annotated atomic structure plot value."""

    width: str | float
    height_mm: float
    colormap: str
    charge_limit_e: float | None
    colorbar_width_ratio: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        _require_text("colormap", self.colormap)
        if self.charge_limit_e is not None:
            _require_positive("charge_limit_e", self.charge_limit_e)
        _require_positive("colorbar_width_ratio", self.colorbar_width_ratio)

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "BaderPlotConfig":
        """Read the ``bader`` section of ``configs/plots/charge.yaml``."""
        return _load_section(cls, "plots/charge.yaml", path, "bader", _CHARGE_SECTIONS)


@dataclass(frozen=True, slots=True)
class ChargeProfilePlotConfig:
    """Special values for planar integrals Δρ(z) and accumulated Δq(z)."""

    width: str | float
    height_mm: float
    line_color: str
    zero_line_style: str
    zero_line_width: float
    show_atom_layers: bool
    layer_line_color: str
    layer_line_width: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        for name in ("height_mm", "zero_line_width", "layer_line_width"):
            _require_positive(name, getattr(self, name))
        for name in ("line_color", "layer_line_color"):
            _require_text(name, getattr(self, name))
        _require_line_style("zero_line_style", self.zero_line_style)
        _require_bool("show_atom_layers", self.show_atom_layers)

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ChargeProfilePlotConfig":
        """Read the profile section of ``configs/plots/charge.yaml``."""
        return _load_section(
            cls, "plots/charge.yaml", path, "profile", _CHARGE_SECTIONS
        )


@dataclass(frozen=True, slots=True)
class IsosurfaceConfig:
    """Delta rho isosurface (CDD) overlay value on atomic structure."""

    width: str | float
    height_mm: float
    iso_value_e_per_A3: float
    positive_color: str
    negative_color: str
    alpha: float
    step_size: int
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        _require_positive("iso_value_e_per_A3", self.iso_value_e_per_A3)
        for name in ("positive_color", "negative_color"):
            _require_text(name, getattr(self, name))
        _require_fraction("alpha", self.alpha)
        if type(self.step_size) is not int or self.step_size < 1:
            raise ValueError("step_size must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "IsosurfaceConfig":
        """Read the isosurface section from ``configs/plots/charge.yaml``."""
        return _load_section(
            cls, "plots/charge.yaml", path, "isosurface", _CHARGE_SECTIONS
        )


@dataclass(frozen=True, slots=True)
class DosPanelSpec:
    """A stacked pDOS panel: a title and the curves drawn within it.

    Attributes
    ----------
    title
        Name to use inside the panel. Matplotlib-friendly (e.g., ``$\\mathrm{O^{III}}$ (p)``).
    curves
        Name of the band curve. Either the name of the group in ``properties.summarize_dos`` or
        refers to the total DOS.
        ``"total"``(:data:`TOTAL_DOS_CURVE`).
    colors
        Color for each curve. If empty, uses the sheet palette order. The number of items
        matches ``curves``, and setting an item to ``None`` assigns the palette color only to
        that curve.
    """

    title: str
    curves: tuple[str, ...]
    colors: tuple[str | None, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise ValueError("panel title must be a string")
        _require_text_sequence("curves", self.curves, allow_empty=False)
        object.__setattr__(self, "curves", tuple(self.curves))
        colors = tuple(self.colors or ())
        if colors and len(colors) != len(self.curves):
            raise ValueError("panel colors must match curves one to one")
        if any(color is not None and not isinstance(color, str) for color in colors):
            raise ValueError("panel colors must be color strings or null")
        object.__setattr__(self, "colors", colors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "curves": list(self.curves),
            "colors": list(self.colors),
        }


@dataclass(frozen=True, slots=True)
class DosStackPlotConfig:
    """Stacked pDOS plot (top: Total, below: element and atom panels)."""

    width: str | float
    panel_height_mm: float
    total_height_ratio: float
    energy_window_eV: tuple[float, float]
    total_color: str
    total_fill_alpha: float
    fermi_line_style: str
    fermi_line_width: float
    spin_down_negative: bool
    independent_y: bool
    y_margin_fraction: float
    show_y_ticks: bool
    y_label: str
    panel_spacing: float
    title_location: str
    title_margin_fraction: float
    show_curve_legend: bool
    legend_location: str
    legend_one_row: bool
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_text("legend_location", self.legend_location)
        _require_bool("legend_one_row", self.legend_one_row)
        for name in ("panel_height_mm", "total_height_ratio", "fermi_line_width"):
            _require_positive(name, getattr(self, name))
        for name in ("panel_spacing", "y_margin_fraction"):
            _require_nonnegative(name, getattr(self, name))
        _require_text("total_color", self.total_color)
        _require_line_style("fermi_line_style", self.fermi_line_style)
        for name in (
            "spin_down_negative",
            "independent_y",
            "show_y_ticks",
            "show_curve_legend",
        ):
            _require_bool(name, getattr(self, name))
        if not _is_real(self.total_fill_alpha) or not 0 <= self.total_fill_alpha <= 1:
            raise ValueError("total_fill_alpha must be between zero and one")
        if not isinstance(self.y_label, str):
            raise ValueError("y_label must be a string")
        if self.title_location not in _TITLE_LOCATIONS:
            raise ValueError(
                f"title_location must be one of {sorted(_TITLE_LOCATIONS)}"
            )
        if (
            not _is_real(self.title_margin_fraction)
            or not 0 <= self.title_margin_fraction < 0.5
        ):
            raise ValueError("title_margin_fraction must be in [0, 0.5)")
        object.__setattr__(
            self,
            "energy_window_eV",
            _require_window("energy_window_eV", self.energy_window_eV),
        )

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "DosStackPlotConfig":
        """Read the ``dos_stack`` section of ``configs/plots/electronic_structure.yaml``."""
        return _load_section(
            cls,
            "plots/electronic_structure.yaml",
            path,
            "dos_stack",
            _ELECTRONIC_SECTIONS,
        )


#: Wulff diagram projection method.
_WULFF_PROJECTIONS = frozenset({"orthographic", "perspective"})

#: Wulff facet coloring scheme.
_WULFF_COLOR_MODES = frozenset({"family", "gamma"})


def _require_vector(name: str, value: Any) -> tuple[float, float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or not all(_is_real(item) for item in value)
        or not any(value)
    ):
        raise ValueError(f"{name} must contain three finite numbers, not all zero")
    return tuple(float(item) for item in value)


def _require_unit(name: str, value: Any) -> None:
    if not _is_real(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")


@dataclass(frozen=True, slots=True)
class WulffPlotConfig:
    """Wulff particle diagram settings for viewpoint, perspective, lighting, shadows, and color."""

    width: str | float
    height_mm: float
    view_direction: tuple[float, float, float] | None
    up_direction: tuple[float, float, float]
    elevation_deg: float
    azimuth_deg: float
    roll_deg: float
    projection: str
    perspective_distance: float
    light_direction: tuple[float, float, float]
    ambient: float
    diffuse: float
    specular: float
    shininess: float
    color_mode: str
    family_colors: dict[str, str]
    gamma_colormap: str
    edge_color: str
    edge_width: float
    shadow: bool
    shadow_color: str
    shadow_alpha: float
    shadow_softness: float
    shadow_layers: int
    shadow_gap: float
    show_legend: bool
    legend_location: str
    label_facets: bool
    label_min_screen_fraction: float
    margin_fraction: float
    source_path: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _require_width("width", self.width)
        _require_positive("height_mm", self.height_mm)
        if self.view_direction is not None:
            object.__setattr__(
                self,
                "view_direction",
                _require_vector("view_direction", self.view_direction),
            )
        for name in ("up_direction", "light_direction"):
            object.__setattr__(self, name, _require_vector(name, getattr(self, name)))
        if not _is_real(self.elevation_deg) or not -90 <= self.elevation_deg <= 90:
            raise ValueError("elevation_deg must be between -90 and 90")
        for name in ("azimuth_deg", "roll_deg"):
            if not _is_real(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.projection not in _WULFF_PROJECTIONS:
            raise ValueError(f"projection must be one of {sorted(_WULFF_PROJECTIONS)}")
        if not _is_real(self.perspective_distance) or self.perspective_distance <= 1:
            raise ValueError(
                "perspective_distance must exceed 1 (camera outside the particle)"
            )
        for name in ("ambient", "diffuse", "specular", "shadow_alpha"):
            _require_unit(name, getattr(self, name))
        for name in ("shininess", "edge_width", "shadow_softness", "shadow_gap"):
            _require_nonnegative(name, getattr(self, name))
        if self.color_mode not in _WULFF_COLOR_MODES:
            raise ValueError(f"color_mode must be one of {sorted(_WULFF_COLOR_MODES)}")
        if not isinstance(self.family_colors, dict) or not all(
            isinstance(key, str) and isinstance(color, str)
            for key, color in self.family_colors.items()
        ):
            raise ValueError("family_colors must map 'h,k,l' strings to color strings")
        object.__setattr__(self, "family_colors", dict(self.family_colors))
        for name in ("gamma_colormap", "edge_color", "shadow_color", "legend_location"):
            _require_text(name, getattr(self, name))
        if type(self.shadow_layers) is not int or self.shadow_layers < 1:
            raise ValueError("shadow_layers must be a positive integer")
        for name in ("shadow", "show_legend", "label_facets"):
            _require_bool(name, getattr(self, name))
        if not _is_real(self.margin_fraction) or not 0 <= self.margin_fraction < 0.5:
            raise ValueError("margin_fraction must be in [0, 0.5)")
        _require_unit("label_min_screen_fraction", self.label_min_screen_fraction)

    def to_dict(self) -> dict[str, Any]:
        return _plain_dict(self)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "WulffPlotConfig":
        """Read ``configs/plots/wulff.yaml``'s ``wulff`` section."""
        return _load_section(
            cls, "plots/wulff.yaml", path, "wulff", frozenset({"wulff"})
        )
