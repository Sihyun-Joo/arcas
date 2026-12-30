"""Generates DOS, pDOS, and band structure results and plots from VASP output.

```text
VASP directory (prefer vasprun.xml, otherwise use DOSCAR/EIGENVAL, POSCAR, KPOINTS and E_F from OUTCAR)
 → calculations.vasp.electronic_parser   Read files into numeric arrays.
 → properties.electronic_structure       Align to E_F, sum projections and compute band centers and gaps.
 → plots.electronic_structure            Draw the plots.
 → dos_summary.yaml or band_summary.yaml and the corresponding plot
```

This workflow defines only the order of read, calculate, plot, and save steps. The physical
expressions are specified in ``properties``, and the file formats are specified in
``calculations``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from arcas.calculations.vasp.electronic_parser import (
    read_doscar,
    read_eigenval,
    read_fermi_energy,
    read_vasprun_bands,
    read_vasprun_dos,
)
from arcas.calculations.vasp.vasp_results import VaspDosData
from arcas.plots.electronic_structure import (
    plot_band_structure,
    plot_dos,
    plot_dos_stack,
)
from arcas.plots.plot_config import (
    TOTAL_DOS_CURVE,
    BandStructurePlotConfig,
    DosPanelSpec,
    DosPlotConfig,
    DosStackPlotConfig,
    SheetConfig,
)
from arcas.plots.sheet import save_sheet
from arcas.properties.electronic_structure import (
    BandStructureSummary,
    DosSelection,
    DosSummary,
    element_channel_groups,
    summarize_band_structure,
    summarize_dos,
)
from arcas.properties.property_config import ElectronicStructureConfig
from arcas.storage.atomic_documents import write_atomic_yaml


def _structure_file(directory: Path) -> Path:
    """Write a structure file reading atomic order and inverse lattice. First write the structure
    (CONTCAR) after calculation.
    """
    for name in ("CONTCAR", "POSCAR"):
        if (directory / name).is_file() and (directory / name).stat().st_size > 0:
            return directory / name
    raise FileNotFoundError(f"no CONTCAR or POSCAR in {directory}")


def _read_dos(source: str | Path) -> VaspDosData:
    """Read DOS from a directory or file. If vasprun.xml exists, write it."""
    path = Path(source).expanduser().resolve()
    if path.is_file():
        if path.name.startswith("vasprun"):
            return read_vasprun_dos(path)
        return read_doscar(path, _structure_file(path.parent))
    if (path / "vasprun.xml").is_file():
        return read_vasprun_dos(path / "vasprun.xml")
    if (path / "DOSCAR").is_file():
        return read_doscar(path / "DOSCAR", _structure_file(path))
    raise FileNotFoundError(f"no vasprun.xml or DOSCAR in {path}")


def _scf_fermi(source: str | Path) -> float:
    """Return the Fermi level from SCF calculation. If OUTCAR exists, read it; otherwise, read
    vasprun.xml.
    """
    path = Path(source).expanduser().resolve()
    if path.is_file():
        return (
            read_vasprun_dos(path).fermi_eV
            if path.name.startswith("vasprun")
            else read_fermi_energy(path)
        )
    if (path / "OUTCAR").is_file():
        return read_fermi_energy(path / "OUTCAR")
    if (path / "vasprun.xml").is_file():
        return read_vasprun_dos(path / "vasprun.xml").fermi_eV
    raise FileNotFoundError(f"no OUTCAR or vasprun.xml in {path}")


def _selections(groups) -> dict[str, DosSelection]:
    """Convert the group given as a dict to a :class:`DosSelection`."""
    return {
        name: value if isinstance(value, DosSelection) else DosSelection(**value)
        for name, value in (groups or {}).items()
    }


def _prepare_output(directory: str | Path, names: list[str]) -> Path:
    output = Path(directory).expanduser().resolve()
    existing = [name for name in names if (output / name).exists()]
    if existing:
        raise FileExistsError(f"electronic structure output already exists: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    return output


#: DOS plot arrangement. single means one panel, stack means panels stacked vertically (Total +
#: element/atom group).
DOS_LAYOUTS = ("single", "stack")


def _selection_record(selection: DosSelection) -> dict:
    """Select content to be saved in the summary YAML. Summing over multiple orbitals is specified as a
    list.
    """
    orbital = selection.orbital
    return {
        "elements": list(selection.elements),
        "atoms": list(selection.atoms),
        "orbital": list(orbital) if isinstance(orbital, tuple) else orbital,
        "per_atom": selection.per_atom,
    }


def run_dos(
    source: str | Path,
    *,
    output_directory: str | Path,
    groups: Mapping[str, DosSelection | Mapping] | None = None,
    layout: str = "single",
    panels: Sequence[DosPanelSpec | Mapping] | None = None,
    fermi_source: str | Path | None = None,
    config: ElectronicStructureConfig | None = None,
    plot_config: DosPlotConfig | None = None,
    stack_config: DosStackPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> DosSummary:
    """Read DOS and pDOS, summarize, and save the results as YAML and plots.

    Parameters
    ----------
    source
        VASP calculation directory, ``vasprun.xml`` or ``DOSCAR``.
    groups
        Curve name → atom/orbital selection. Example: ``{"Ce 4f": {"elements": ["Ce"],
        "orbital": "f"}}``, ``{"O(12) p": {"atoms": [12], "orbital": "p"}}``. Projected DOS
        (LORBIT ≥ 10) must be enabled.
    layout
        `single` (one panel, `dos.*`) or `stack` (panels stacked vertically, `dos_stack.*`)
    panels
        When ``stack`` is specified, the panel from top to bottom (:class:`DosPanelSpec` or a
        dict with the same key); if omitted, it is automatically created. If ``groups`` is not
        provided, it includes Total + element-specific panels (s, p, d, f curves of each
        element, excluding channels with zero DOS); if ``groups`` is provided, it includes Total
        + one panel per group.
    fermi_source
        When retrieving E_F from another calculation (OUTCAR or vasprun.xml); if None, use the
        E_F from that calculation.

    Returns
    -------
    A :class:`DosSummary` identical to the saved one.

    Raises
    ------
    If the result file already exists, it is not overwritten and the process stops. Unknown
    ``layout`` or curve names raise a ``ValueError``.
    """
    if layout not in DOS_LAYOUTS:
        raise ValueError(f"layout must be one of {DOS_LAYOUTS}")
    if panels is not None and layout != "stack":
        raise ValueError("panels are only used with layout='stack'")
    config = config or ElectronicStructureConfig.from_yaml()
    output = _prepare_output(output_directory, ["dos_summary.yaml"])
    data = _read_dos(source)
    fermi = data.fermi_eV if fermi_source is None else _scf_fermi(fermi_source)
    selections = _selections(groups)
    if layout == "stack" and panels is None:
        if selections:
            panels = [DosPanelSpec("Total", (TOTAL_DOS_CURVE,))] + [
                DosPanelSpec(name, (name,)) for name in selections
            ]
        else:
            if data.projected_dos is None:
                raise ValueError("automatic element panels need projected DOS (LORBIT)")
            by_element = element_channel_groups(
                data.symbols, data.orbital_labels, projected_dos=data.projected_dos
            )
            panels = [DosPanelSpec("Total", (TOTAL_DOS_CURVE,))]
            for element, element_groups in by_element.items():
                if element_groups:
                    selections.update(element_groups)
                    panels.append(DosPanelSpec(element, tuple(element_groups)))
    summary = summarize_dos(
        data.energies_eV,
        data.total_dos,
        fermi,
        projected_dos=data.projected_dos,
        orbital_labels=data.orbital_labels,
        symbols=data.symbols,
        groups=selections,
        config=config,
    )
    provenance = {
        "workflow": "arcas.workflows.electronic_structure_run.run_dos",
        "source_files": data.source_files,
        "fermi_source": None if fermi_source is None else str(fermi_source),
        "electronic_structure_config": config.to_dict(),
        "layout": layout,
        "groups": {name: _selection_record(sel) for name, sel in selections.items()},
    }
    if layout == "single":
        plot_config = plot_config or DosPlotConfig.from_yaml()
        provenance["dos_plot_config"] = plot_config.to_dict()
        sheet = plot_dos(summary, config=plot_config, sheet_config=sheet_config)
        stem = "dos"
    else:
        stack_config = stack_config or DosStackPlotConfig.from_yaml()
        provenance["dos_stack_plot_config"] = stack_config.to_dict()
        sheet = plot_dos_stack(
            summary, panels, config=stack_config, sheet_config=sheet_config
        )
        provenance["panels"] = sheet.metadata["panels"]
        stem = "dos_stack"
    save_sheet(sheet, output, stem, provenance=provenance)
    write_atomic_yaml(
        output / "dos_summary.yaml",
        {
            "schema_version": 1,
            "fermi_eV": summary.fermi_eV,
            "spin_polarized": summary.spin_polarized,
            "band_centers_eV": summary.band_centers_eV,
            "groups": provenance["groups"],
            "provenance": provenance,
        },
        replace_existing=False,
    )
    return summary


def run_band_structure(
    band_source: str | Path,
    *,
    scf_source: str | Path,
    output_directory: str | Path,
    kpoints: str | Path | None = None,
    dos_source: str | Path | None = None,
    groups: Mapping[str, DosSelection | Mapping] | None = None,
    config: ElectronicStructureConfig | None = None,
    plot_config: BandStructurePlotConfig | None = None,
    dos_plot_config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> BandStructureSummary:
    """Align non-SCF band calculations with SCF E_F and save the summarized YAML and plot.

    Parameters
    ----------
    band_source
        Directory from a non-SCF (ICHARG = 11) calculation run with line-mode KPOINTS or
        `vasprun.xml`.
    scf_source
        SCF calculation for the same structure (OUTCAR or vasprun.xml). The reference energy at
        0 eV is read here. This is required to avoid silently using the E_F from band
        calculations.
    kpoints
        Read the line-mode KPOINTS file containing high-symmetry point names. If None, use
        ``band_source/KPOINTS``.
    dos_source, groups
        Attach the DOS aligned to the SCF E_F on the right panel for the surface.

    Raises
    ------
    Does not overwrite existing result files and stops.
    """
    config = config or ElectronicStructureConfig.from_yaml()
    output = _prepare_output(output_directory, ["band_summary.yaml"])
    path = Path(band_source).expanduser().resolve()
    directory = path if path.is_dir() else path.parent
    kpoints_path = Path(kpoints) if kpoints is not None else directory / "KPOINTS"
    kpoints_path = kpoints_path if kpoints_path.is_file() else None
    fermi = _scf_fermi(scf_source)
    vasprun = path if path.is_file() else directory / "vasprun.xml"
    if vasprun.is_file():
        data = read_vasprun_bands(vasprun, kpoints_path)
    else:
        nscf_fermi = (
            read_fermi_energy(directory / "OUTCAR")
            if (directory / "OUTCAR").is_file()
            else fermi
        )
        data = read_eigenval(
            directory / "EIGENVAL",
            _structure_file(directory),
            kpoints_path,
            fermi_eV=nscf_fermi,
        )
    bands = summarize_band_structure(
        data.kpoints_frac,
        data.reciprocal_lattice,
        data.eigenvalues_eV,
        fermi,
        labels=data.labels,
        config=config,
    )
    dos = None
    sources = dict(data.source_files)
    if dos_source is not None:
        dos_data = _read_dos(dos_source)
        sources.update(dos_data.source_files)
        dos = summarize_dos(
            dos_data.energies_eV,
            dos_data.total_dos,
            fermi,
            projected_dos=dos_data.projected_dos,
            orbital_labels=dos_data.orbital_labels,
            symbols=dos_data.symbols,
            groups=_selections(groups),
            config=config,
        )
    plot_config = plot_config or BandStructurePlotConfig.from_yaml()
    provenance = {
        "workflow": "arcas.workflows.electronic_structure_run.run_band_structure",
        "source_files": sources,
        "scf_source": str(scf_source),
        "band_calculation_fermi_eV": data.fermi_eV,
        "electronic_structure_config": config.to_dict(),
        "band_plot_config": plot_config.to_dict(),
    }
    save_sheet(
        plot_band_structure(
            bands,
            dos,
            config=plot_config,
            dos_config=dos_plot_config,
            sheet_config=sheet_config,
        ),
        output,
        "band_structure",
        provenance=provenance,
    )
    write_atomic_yaml(
        output / "band_summary.yaml",
        {
            "schema_version": 1,
            "scf_fermi_eV": fermi,
            "band_calculation_fermi_eV": data.fermi_eV,
            "band_gap_eV": bands.band_gap_eV,
            "is_metal": bands.is_metal,
            "is_direct": bands.is_direct,
            "vbm_minus_fermi_eV": bands.vbm_eV,
            "cbm_minus_fermi_eV": bands.cbm_eV,
            "ticks": [[position, label] for position, label in bands.ticks],
            "provenance": provenance,
        },
        replace_existing=False,
    )
    return bands
