"""Checks the entire electronic structure layer using synthesized VASP output (DOSCAR, LORBIT
11·ISPIN 2, line-mode EIGENVAL).

parser (file → array) → properties (sorting, aggregation, gap) → plots → workflow saving:
compares manually constructed values with those that maintain the same numerical consistency.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from arcas.calculations.vasp.electronic_parser import (
    read_doscar,
    read_eigenval,
    read_fermi_energy,
)
from arcas.properties.electronic_structure import (
    DosSelection,
    band_center,
    kpath_distances,
    summarize_band_structure,
    summarize_dos,
)
from arcas.properties.property_config import ElectronicStructureConfig

_POSCAR = """Ce O test
1.0
3.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 3.0
Ce O
1 1
Direct
0.0 0.0 0.0
0.5 0.5 0.5
"""

_FERMI = 1.0
_ENERGIES = np.linspace(-4.0, 4.0, 41)


def _gauss(center, width=0.5):
    return np.exp(-((_ENERGIES - center) ** 2) / (2 * width**2))


def _write_doscar(path):
    """Set LORBIT=11, ISPIN=2 for two atoms. Place an energy cutoff of E_F − 1 eV only in the Ce f_3
    channel.
    """
    lines = ["   2   2   1   0"] + ["  header"] * 4
    lines.append(f"  4.0 -4.0 {len(_ENERGIES)} {_FERMI} 1.0")
    for energy in _ENERGIES:
        lines.append(f"{energy} 1.0 0.5 0.0 0.0")
    for atom in range(2):
        lines.append(f"  4.0 -4.0 {len(_ENERGIES)} {_FERMI} 1.0")
        for index, energy in enumerate(_ENERGIES):
            values = np.zeros((16, 2))
            if atom == 0:
                values[9, 0] = _gauss(_FERMI - 1.0)[index]  # f_3 up
                values[9, 1] = 0.5 * _gauss(_FERMI - 1.0)[index]  # f_3 down
            else:
                values[1, 0] = 0.2  # O py up
            lines.append(f"{energy} " + " ".join(f"{v:.8f}" for v in values.ravel()))
    path.write_text("\n".join(lines) + "\n")


def _write_bands(directory):
    """Determine the Γ–X–M line-mode with 4-point spacing, valence band maximum at −0.5 eV (Γ),
    conduction band minimum at +1.0 eV (X): indirect band gap of 1.5 eV.
    """
    kpoints = (
        "line\n4\nLine-mode\nreciprocal\n"
        "0 0 0 ! GAMMA\n0.5 0 0 ! X\n\n0.5 0 0 ! X\n0.5 0.5 0 ! M\n"
    )
    (directory / "KPOINTS").write_text(kpoints)
    path = [np.array([t * 0.5, 0, 0]) for t in np.linspace(0, 1, 4)]
    path += [np.array([0.5, t * 0.5, 0]) for t in np.linspace(0, 1, 4)]
    valence = [-0.5, -0.8, -1.0, -1.2, -1.2, -1.3, -1.4, -1.5]
    conduction = [2.0, 1.7, 1.3, 1.0, 1.0, 1.2, 1.4, 1.6]
    lines = ["    2    2    1    1"] + ["  header"] * 4
    lines.append(f"  8  {len(path)}  2")
    for k, (point, v, c) in enumerate(zip(path, valence, conduction, strict=True)):
        lines.append("")
        lines.append(f"  {point[0]} {point[1]} {point[2]} 0.1")
        lines.append(f"    1 {v + _FERMI} 1.0")
        lines.append(f"    2 {c + _FERMI} 0.0")
    (directory / "EIGENVAL").write_text("\n".join(lines) + "\n")
    (directory / "POSCAR").write_text(_POSCAR)
    (directory / "OUTCAR").write_text(f" E-fermi :   {_FERMI + 0.3}   XC(G=0)\n")


@pytest.fixture
def config():
    return ElectronicStructureConfig.from_yaml()


def test_doscar_lorbit11_spin_layout(tmp_path):
    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    data = read_doscar(tmp_path / "DOSCAR", tmp_path / "POSCAR")
    assert data.symbols == ("Ce", "O")
    assert data.total_dos.shape == (2, len(_ENERGIES))
    assert data.projected_dos.shape == (2, 2, 16, len(_ENERGIES))
    assert data.orbital_labels[9] == "f_3"
    f_up = data.projected_dos[0, 0, 9]
    # The synthesized file uses only eight significant digits, so rounding is allowed up to that
    # precision.
    assert data.projected_dos[0, 1, 9] == pytest.approx(0.5 * f_up, abs=1e-8)
    assert data.fermi_eV == _FERMI


def test_dos_summary_alignment_groups_and_band_center(tmp_path, config):
    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    data = read_doscar(tmp_path / "DOSCAR", tmp_path / "POSCAR")
    summary = summarize_dos(
        data.energies_eV,
        data.total_dos,
        data.fermi_eV,
        projected_dos=data.projected_dos,
        orbital_labels=data.orbital_labels,
        symbols=data.symbols,
        groups={
            "Ce 4f": DosSelection(elements=("Ce",), orbital="f"),
            "O p": DosSelection(atoms=(1,), orbital="p"),
        },
        config=config,
    )
    assert summary.energies_eV == pytest.approx(_ENERGIES - _FERMI)
    assert summary.spin_polarized
    # The ridge was set at E_F − 1 eV, resulting in a first moment of −1 eV.
    assert summary.band_centers_eV["Ce 4f"] == pytest.approx(-1.0, abs=1e-3)
    assert summary.projections["O p"][0] == pytest.approx(np.full(len(_ENERGIES), 0.2))
    with pytest.raises(ValueError, match="not in projections"):
        summarize_dos(
            data.energies_eV,
            data.total_dos,
            data.fermi_eV,
            projected_dos=data.projected_dos,
            orbital_labels=("s", "p", "d"),
            symbols=data.symbols,
            groups={"x": DosSelection(orbital="f")},
            config=config,
        )
    with pytest.raises(ValueError, match="LORBIT"):
        summarize_dos(
            data.energies_eV,
            data.total_dos,
            data.fermi_eV,
            groups={"x": DosSelection()},
            config=config,
        )


def test_band_center_window_and_zero_density():
    energies = np.linspace(-2, 2, 401)
    density = np.exp(-((energies + 1.0) ** 2) / 0.02) + np.exp(
        -((energies - 1.0) ** 2) / 0.02
    )
    assert band_center(energies, density) == pytest.approx(0.0, abs=1e-6)
    assert band_center(energies, density, window=(-2.0, 0.0)) == pytest.approx(
        -1.0, abs=1e-3
    )
    with pytest.raises(ValueError, match="undefined"):
        band_center(energies, np.zeros_like(energies))


def test_band_gap_uses_scf_fermi_and_kpath(tmp_path, config):
    _write_bands(tmp_path)
    nscf_fermi = read_fermi_energy(tmp_path / "OUTCAR")
    data = read_eigenval(
        tmp_path / "EIGENVAL",
        tmp_path / "POSCAR",
        tmp_path / "KPOINTS",
        fermi_eV=nscf_fermi,
    )
    assert data.labels == ((0, "GAMMA"), (3, "X"), (4, "X"), (7, "M"))
    bands = summarize_band_structure(
        data.kpoints_frac,
        data.reciprocal_lattice,
        data.eigenvalues_eV,
        _FERMI,
        labels=data.labels,
        config=config,
    )
    assert bands.band_gap_eV == pytest.approx(1.5)
    assert bands.vbm_eV == pytest.approx(-0.5)
    assert bands.is_direct is False
    assert [label for _, label in bands.ticks] == ["GAMMA", "X", "M"]
    # Γ–X distance = 0.5 |b1| = 0.5 · 2π/3 Å⁻¹. The distance does not increase even if X appears
    # twice.
    assert bands.ticks[1][0] == pytest.approx(0.5 * 2 * np.pi / 3)
    # If the end of one segment (B) differs from the start of the next segment (C)
    # (discontinuity B|C), the distance is not added. The distance of a segment (A→B) with only
    # two points is added as is.
    jump = kpath_distances(
        np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]]),
        np.eye(3),
        ((0, "A"), (1, "B"), (2, "C"), (3, "D")),
    )
    assert jump == pytest.approx([0.0, 0.5, 0.5, 1.0])


def test_workflows_write_summaries_and_sheets(tmp_path, font_ready):
    from arcas.workflows.electronic_structure_run import run_band_structure, run_dos

    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    groups = {"Ce 4f": {"elements": ["Ce"], "orbital": "f"}}
    run_dos(tmp_path, output_directory=tmp_path / "dos", groups=groups)
    document = yaml.safe_load((tmp_path / "dos" / "dos_summary.yaml").read_text())
    assert document["band_centers_eV"]["Ce 4f"] == pytest.approx(-1.0, abs=1e-3)
    assert (tmp_path / "dos" / "dos.png").is_file()
    with pytest.raises(FileExistsError):
        run_dos(tmp_path, output_directory=tmp_path / "dos")

    band_dir = tmp_path / "band"
    band_dir.mkdir()
    _write_bands(band_dir)
    scf = tmp_path / "scf"
    scf.mkdir()
    (scf / "OUTCAR").write_text(f" E-fermi :   {_FERMI}   XC(G=0)\n")
    bands = run_band_structure(
        band_dir,
        scf_source=scf,
        output_directory=tmp_path / "band_out",
        dos_source=tmp_path,
        groups=groups,
    )
    summary = yaml.safe_load((tmp_path / "band_out" / "band_summary.yaml").read_text())
    assert summary["band_gap_eV"] == pytest.approx(1.5)
    # SCF converged at E_F(1.0) and band calculation only records its own E_F(1.3).
    assert summary["scf_fermi_eV"] == pytest.approx(1.0)
    assert summary["band_calculation_fermi_eV"] == pytest.approx(1.3)
    assert bands.ticks[0][1] == "GAMMA"


def test_selection_sums_orbitals_and_normalizes_per_atom(tmp_path, config):
    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    data = read_doscar(tmp_path / "DOSCAR", tmp_path / "POSCAR")
    summary = summarize_dos(
        data.energies_eV,
        data.total_dos,
        data.fermi_eV,
        projected_dos=data.projected_dos,
        orbital_labels=data.orbital_labels,
        symbols=data.symbols,
        groups={
            "all p+f": DosSelection(orbital=("p", "f")),
            "all p+f per atom": DosSelection(orbital=["p", "f"], per_atom=True),
            "O f": DosSelection(elements=("O",), orbital="f"),
        },
        config=config,
    )
    summed = summary.projections["all p+f"]
    assert summary.projections["all p+f per atom"] == pytest.approx(summed / 2)
    # The O channel is zero, so the band center is not defined.
    assert summary.band_centers_eV["O f"] is None
    with pytest.raises(ValueError, match="per_atom"):
        DosSelection(per_atom=1)


def test_element_channel_groups_skip_empty_channels(tmp_path):
    from arcas.properties.electronic_structure import element_channel_groups

    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    data = read_doscar(tmp_path / "DOSCAR", tmp_path / "POSCAR")
    groups = element_channel_groups(
        data.symbols, data.orbital_labels, projected_dos=data.projected_dos
    )
    # The generated file contains values only for Ce f and O p.
    assert {el: list(g) for el, g in groups.items()} == {
        "Ce": ["Ce f"],
        "O": ["O p"],
    }
    every = element_channel_groups(data.symbols, data.orbital_labels, elements=["O"])
    assert list(every["O"]) == ["O s", "O p", "O d", "O f"]
    with pytest.raises(ValueError, match="not in the structure"):
        element_channel_groups(data.symbols, data.orbital_labels, elements=["Cu"])
    with pytest.raises(ValueError, match="channels not in projections"):
        element_channel_groups(data.symbols, ("s", "p"), channels=["d"])


def test_stacked_dos_layouts(tmp_path, font_ready):
    from arcas.workflows.electronic_structure_run import run_dos

    (tmp_path / "POSCAR").write_text(_POSCAR)
    _write_doscar(tmp_path / "DOSCAR")
    # Auto: Total + Element panel (only channels with values)
    run_dos(tmp_path, output_directory=tmp_path / "auto", layout="stack")
    record = yaml.safe_load((tmp_path / "auto" / "dos_summary.yaml").read_text())
    titles = [panel["title"] for panel in record["provenance"]["panels"]]
    assert titles == ["Total", "Ce", "O"]
    assert (tmp_path / "auto" / "dos_stack.png").is_file()

    # Customization: atomic number, multi-orbital summation, color specification, reuse of
    # identical curves
    run_dos(
        tmp_path,
        output_directory=tmp_path / "custom",
        layout="stack",
        groups={
            "Ce(0) d+f": {"atoms": [0], "orbital": ["d", "f"]},
            "O(1) p": {"atoms": [1], "orbital": "p"},
        },
        panels=[
            {"title": "Total", "curves": ["total"]},
            {
                "title": r"$\mathrm{Ce^{II}}$ (d, f)",
                "curves": ["Ce(0) d+f", "total"],
                "colors": ["#D55E00", None],
            },
            {"title": r"$\mathrm{O^{I}}$ (p)", "curves": ["O(1) p"]},
        ],
    )
    table = (tmp_path / "custom" / "dos_stack.csv").read_text().splitlines()[0]
    assert "Ce(0) d+f_up" in table and "O(1) p_down" in table
    with pytest.raises(ValueError, match="unknown curves"):
        run_dos(
            tmp_path,
            output_directory=tmp_path / "bad",
            layout="stack",
            panels=[{"title": "x", "curves": ["nope"]}],
        )
    with pytest.raises(ValueError, match="only used with layout='stack'"):
        run_dos(tmp_path, output_directory=tmp_path / "bad2", panels=[])
