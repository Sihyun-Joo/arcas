"""Immutable configuration read once from YAML containing surface energies and Wulff construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arcas.config import default_config_path, load_yaml_mapping


@dataclass(frozen=True, slots=True)
class AdsorbateFreeEnergyCorrections:
    """Free energy correction value applicable to H/O/OH/OOH under a given condition.

    Field names are lowercase to comply with Python variable naming conventions. In YAML and
    output documents, catalyst field notation such as ``H``, ``O``, ``OH``, ``OOH`` is preserved
    as commonly used in the catalysis field.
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
        """Return a independent dictionary preserving the adsorbate notation."""

        return {
            "H": float(self.h_eV),
            "O": float(self.o_eV),
            "OH": float(self.oh_eV),
            "OOH": float(self.ooh_eV),
        }


@dataclass(frozen=True, slots=True)
class ElectrocatalysisConfig:
    """Read-only physical setup for HER/OER/ORR free energies and volcano plots.

    This configuration is independent of the gamma/Wulff :class:`PropertyConfig`. The two
    configuration bundles are not combined to avoid loading irrelevant Miller-Wulff settings
    when only electrocatalysis is executed. Plot styling is not governed by this setting
    (2026-11-21 schema 4); plot values are owned by ``arcas.plots.plot_config`` and
    ``configs/plots/electrocatalysis.yaml``.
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
        """Return the solv or nonsolv correction value by name."""

        if name == "solv":
            return self.solv
        if name == "nonsolv":
            return self.nonsolv
        raise ValueError("correction name must be 'solv' or 'nonsolv'")

    def equilibrium_potential(self, reaction: str) -> float:
        """Return the equilibrium potential (V) for each reaction. It serves as a single source that
        ensures consistency with the plot and volcano diagram.
        """

        if reaction == "her":
            return float(self.her_equilibrium_potential_V)
        if reaction in {"oer", "orr"}:
            return float(self.oer_orr_equilibrium_potential_V)
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ElectrocatalysisConfig":
        """Read the basic ``electrocatalysis.yaml`` or the specified YAML once.

        Parameters
        ----------
        path
            Optional custom path. If ``None``, uses the package's default settings.

        Returns
        -------
        An immutable :class:`ElectrocatalysisConfig` to be passed throughout a single execution.

        Raises
        ------
        Immediately aborts if the schema, condition name, or adsorbate name differs from the
        contract. Ignoring unknown keys may result in calculations being performed without
        proper correction for typos.

        Notes
        -----
        Also reads schema 3 (including the ``diagram`` section) files to reproduce past campaign
        snapshots. The ``diagram`` section is only verified as a mapping and is not used for
        physical settings; volcano scaling values not present in schema 3 use the default values
        from the package's base YAML.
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
            # Schema 3 did not have scaling values; they are now read from the base YAML instead
            # of being hardcoded in the code.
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
    """Symmetric slab surface energy formula and unit conversion setup."""

    surfaces_per_slab: int
    eV_A2_to_J_m2: float

    def __post_init__(self) -> None:
        if self.surfaces_per_slab < 1:
            raise ValueError("surfaces_per_slab must be positive")
        if self.eV_A2_to_J_m2 <= 0.0:
            raise ValueError("eV_A2_to_J_m2 must be positive")


@dataclass(frozen=True, slots=True)
class WulffConfig:
    """Miller indexing, equal representation, and Wulff construction setting.

    Notes
    -----
    There is no minimum threshold value to filter out representative γ values; when γ < 0, it is
    interpreted as not forming the bulk Wulff construction, governed by a physical rule rather
    than a configurable setting and thus fixed in :mod:`arcas.properties.wulff`.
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
        """Return a new NumPy array containing the R-trigonal transformation matrix."""

        return np.asarray(self.conventional_to_primitive_matrix, dtype=float)


@dataclass(frozen=True, slots=True)
class StabilityConfig:
    """Bulk energy-above-hull threshold for stability assessment.

    Parameters
    ----------
    stable_threshold_eV_atom
        Considers a value below this ``e_above_hull`` as stable. A small value allowing only
        numerical noise.
    metastable_threshold_eV_atom
        This value is considered as a threshold for metastability. The default value, commonly
        used in literature, is 0.1 eV/atom.

    Notes
    -----
    The difference between the hull reference (PBE DFT) and SevenNet's ``mpa`` is 0.0106
    eV/atom, the measured standard deviation; decisions below this threshold are dominated by
    computational noise.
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
    """A bundle of gamma/Wulff/stability settings to be passed throughout a single execution."""

    gamma: GammaConfig
    wulff: WulffConfig
    stability: StabilityConfig

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "PropertyConfig":
        """Read the basic ``configs/properties/gamma_wulff.yaml`` or specified file."""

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


#: schema 1 `plot` section's plot style key. Currently owned by
#: `configs/plots/reaction_path.yaml`. These keys are retained to allow re-reading of past
#: campaign snapshots and NEB manifests.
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

#: Format in which reaction pathway plots can be saved. Actual plot saving is performed by
#: ``arcas.plots.sheet``.
_REACTION_PATH_PLOT_FORMATS = frozenset({"png", "pdf", "svg"})


@dataclass(frozen=True, slots=True)
class ReactionPathConfig:
    """A standalone setting that determines whether to perform peak detection and generate derived
    plots for atomic conservation paths.

    The force convergence threshold and energy peak threshold of the computational engine have
    different meanings, so these settings are not combined with NEB numerical settings.
    `plot_enabled` and `plot_formats` determine whether and in what format the workflow saves
    plots. Plot style is not defined by these settings (schema 2). source hash refers to the
    original YAML, and to_dict preserves valid values.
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
        # Normalize YAML list to immutable tuple to prevent configuration changes during
        # execution.
        object.__setattr__(self, "plot_formats", tuple(self.plot_formats))

    def to_dict(self) -> dict:
        """Return original file information and valid settings as YAML/JSON-compatible values."""
        from dataclasses import asdict

        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, values: dict) -> "ReactionPathConfig":
        """Return the settings from the :meth:`to_dict` result (including past NEB manifest) period.

        Prior to 2026-11-21, the plot style field was stored in the manifest. However, this
        value is now owned by the ``plots`` configuration, so only known names are retained and
        unknown keys are rejected.
        """
        known = {"peak_energy_tolerance_eV", "plot_enabled", "plot_formats"}
        known |= {"source_path", "source_sha256"}
        unknown = set(values) - known - _LEGACY_REACTION_PATH_STYLE_KEYS
        if unknown:
            raise ValueError(f"unknown reaction path config fields: {sorted(unknown)}")
        return cls(**{key: values[key] for key in known if key in values})

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ReactionPathConfig":
        """Read the basic reaction_path.yaml or user-specified settings once.

        Raises
        ------
        Rejects both unknown and missing keys to ensure that typos are not silently accepted as
        default values.

        Notes
        -----
        Also reads schema 1 (including figure style) files to reproduce deployed campaign
        snapshots. The style key is only checked for name and then discarded.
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
    """Numerical criteria for DOS-band interpretation (band gap determination tolerance, band center
    integration interval).
    """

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
        """Record the source with valid settings."""
        window = self.band_center_window_eV
        return {
            "fermi_tolerance_eV": self.fermi_tolerance_eV,
            "band_center_window_eV": None if window is None else list(window),
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ElectronicStructureConfig":
        """Read the basic ``electronic_structure.yaml`` or the specified YAML once.

        Raises
        ------
        Rejects both unknown and missing keys.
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
