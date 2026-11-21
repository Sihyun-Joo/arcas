"""VASP 출력에서 DOS·pDOS·band structure 결과와 그림을 만든다.

```text
VASP 디렉터리 (vasprun.xml 우선, 없으면 DOSCAR/EIGENVAL + POSCAR + KPOINTS, OUTCAR는 E_F)
 → calculations.vasp.electronic_parser   파일 → 숫자 배열
 → properties.electronic_structure        E − E_F 정렬, 합산, band center, gap
 → plots.electronic_structure             그림
 → dos_summary.yaml / band_summary.yaml + 그림 sheet
```

이 workflow는 읽기·계산·그림·저장 순서만 정한다. 물리식은 ``properties``에, 파일 형식은
``calculations``에만 있다.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from arcas.calculations.vasp.electronic_parser import (
    read_doscar,
    read_eigenval,
    read_fermi_energy,
    read_vasprun_bands,
    read_vasprun_dos,
)
from arcas.calculations.vasp.vasp_results import VaspDosData
from arcas.plots.electronic_structure import plot_band_structure, plot_dos
from arcas.plots.plot_config import (
    BandStructurePlotConfig,
    DosPlotConfig,
    SheetConfig,
)
from arcas.plots.sheet import save_sheet
from arcas.properties.electronic_structure import (
    BandStructureSummary,
    DosSelection,
    DosSummary,
    summarize_band_structure,
    summarize_dos,
)
from arcas.properties.property_config import ElectronicStructureConfig
from arcas.storage.atomic_documents import write_atomic_yaml


def _structure_file(directory: Path) -> Path:
    """원소 순서·역격자를 읽을 구조 파일. 계산 후 구조(CONTCAR)를 먼저 쓴다."""
    for name in ("CONTCAR", "POSCAR"):
        if (directory / name).is_file() and (directory / name).stat().st_size > 0:
            return directory / name
    raise FileNotFoundError(f"no CONTCAR or POSCAR in {directory}")


def _read_dos(source: str | Path) -> VaspDosData:
    """디렉터리나 파일에서 DOS를 읽는다. vasprun.xml이 있으면 그것을 쓴다."""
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
    """SCF 계산의 Fermi level. OUTCAR가 있으면 그것을, 없으면 vasprun.xml을 읽는다."""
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
    """사용자가 dict로 준 그룹도 :class:`DosSelection`으로 바꾼다."""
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


def run_dos(
    source: str | Path,
    *,
    output_directory: str | Path,
    groups: Mapping[str, DosSelection | Mapping] | None = None,
    fermi_source: str | Path | None = None,
    config: ElectronicStructureConfig | None = None,
    plot_config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> DosSummary:
    """DOS·pDOS를 읽어 요약 YAML과 그림을 저장한다.

    입력값
    ------
    source
        VASP 계산 디렉터리, ``vasprun.xml`` 또는 ``DOSCAR``.
    groups
        범례 이름 → 원자·궤도 선택. 예: ``{"Ce 4f": {"elements": ["Ce"], "orbital": "f"}}``.
        투영 DOS(LORBIT ≥ 10)가 있어야 한다.
    fermi_source
        E_F를 다른 계산(OUTCAR·vasprun.xml)에서 가져올 때. ``None``이면 그 계산의 E_F.

    반환값
    ------
    저장한 것과 같은 :class:`DosSummary`.

    오류
    ----
    결과 파일이 이미 있으면 덮어쓰지 않고 멈춘다.
    """
    config = config or ElectronicStructureConfig.from_yaml()
    output = _prepare_output(output_directory, ["dos_summary.yaml"])
    data = _read_dos(source)
    fermi = data.fermi_eV if fermi_source is None else _scf_fermi(fermi_source)
    summary = summarize_dos(
        data.energies_eV,
        data.total_dos,
        fermi,
        projected_dos=data.projected_dos,
        orbital_labels=data.orbital_labels,
        symbols=data.symbols,
        groups=_selections(groups),
        config=config,
    )
    plot_config = plot_config or DosPlotConfig.from_yaml()
    provenance = {
        "workflow": "arcas.workflows.electronic_structure_run.run_dos",
        "source_files": data.source_files,
        "fermi_source": None if fermi_source is None else str(fermi_source),
        "electronic_structure_config": config.to_dict(),
        "dos_plot_config": plot_config.to_dict(),
    }
    save_sheet(
        plot_dos(summary, config=plot_config, sheet_config=sheet_config),
        output,
        "dos",
        provenance=provenance,
    )
    write_atomic_yaml(
        output / "dos_summary.yaml",
        {
            "schema_version": 1,
            "fermi_eV": summary.fermi_eV,
            "spin_polarized": summary.spin_polarized,
            "band_centers_eV": summary.band_centers_eV,
            "groups": {
                name: {
                    "elements": list(selection.elements),
                    "atoms": list(selection.atoms),
                    "orbital": selection.orbital,
                }
                for name, selection in _selections(groups).items()
            },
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
    """non-SCF band 계산을 SCF E_F로 정렬해 요약 YAML과 그림을 저장한다.

    입력값
    ------
    band_source
        line-mode KPOINTS로 돌린 non-SCF(ICHARG = 11) 계산 디렉터리 또는 ``vasprun.xml``.
    scf_source
        같은 구조의 SCF 계산(OUTCAR 또는 vasprun.xml). 0 eV 기준을 여기서 읽는다. 생략할 수
        없다. band 계산의 E_F를 조용히 쓰지 않기 위해서다.
    kpoints
        고대칭점 이름을 읽을 line-mode KPOINTS. ``None``이면 ``band_source/KPOINTS``.
    dos_source, groups
        주면 SCF E_F로 정렬한 DOS를 오른쪽 패널에 붙인다.

    오류
    ----
    결과 파일이 이미 있으면 덮어쓰지 않고 멈춘다.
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
