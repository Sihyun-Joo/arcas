"""Reads VASP DOS and band outputs (vasprun.xml, DOSCAR, EIGENVAL, OUTCAR, KPOINTS) into numeric
arrays.

This module only handles file formats. Physical interpretations such as Fermi level alignment,
element-orbital summation, band gap, and d-band center are performed by
:mod:`arcas.properties.electronic_structure`.

Input selection
---------------
- Basic: ``vasprun.xml`` (pymatgen ``Vasprun``). Contains total DOS, LORBIT-projected DOS,
  eigenvalues, and Fermi level in a single file.
- Replace: ``DOSCAR`` (+ element order using POSCAR/CONTCAR), ``EIGENVAL`` (+ reciprocal lattice
  using POSCAR, name using KPOINTS), ``OUTCAR`` (only Fermi level).
- The OUTCAR alone is insufficient to plot the DOS; projected DOS (pDOS) is only available when
  INCAR specifies ``LORBIT = 10`` (l) or ``11`` (lm).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from arcas.calculations.vasp.vasp_results import VaspBandData, VaspDosData
from arcas.config.checksums import file_sha256

#: VASP lm projection order (matches pymatgen ``Orbital`` names).
_LM_LABELS = (
    "s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2",
    "f_3", "f_2", "f_1", "f0", "f1", "f2", "f3",
)  # fmt: skip

#: Number of orbital states (per spin) in the atomic block of DOSCAR → orbital name. LORBIT 10
#: gives l, LORBIT 11 gives lm decomposition.
_DOSCAR_ORBITALS = {
    3: ("s", "p", "d"),
    4: ("s", "p", "d", "f"),
    9: _LM_LABELS[:9],
    16: _LM_LABELS,
}

_FERMI = re.compile(r"E-fermi\s*:\s*([-+0-9.Ee]+)")


def read_fermi_energy(outcar: str | Path) -> float:
    """Read the last ``E-fermi`` value (eV) from OUTCAR.

    Raises
    ------
    Raises ``ValueError`` if no value is provided. Does not interpolate or assume any other
    value.
    """
    value = None
    with Path(outcar).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _FERMI.search(line)
            if match:
                value = float(match.group(1))
    if value is None:
        raise ValueError(f"no E-fermi line in {outcar}")
    return value


def read_vasprun_dos(vasprun: str | Path) -> VaspDosData:
    """Read total DOS and (if present) atomic-orbital-resolved DOS from ``vasprun.xml``.

    Returns
    -------
    :class:`VaspDosData`. Calculations without LORBIT have None for ``projected_dos``.
    """
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.vasp import Vasprun

    path = Path(vasprun).expanduser().resolve()
    run = Vasprun(str(path), parse_potcar_file=False, parse_eigen=False)
    spins = [Spin.up, Spin.down] if run.is_spin else [Spin.up]
    total = np.array([run.tdos.densities[spin] for spin in spins], dtype=float)
    projected = None
    labels: tuple[str, ...] = ()
    if run.pdos:
        labels = tuple(str(orbital) for orbital in run.pdos[0])
        projected = np.array(
            [
                [[atom[orbital][spin] for orbital in atom] for spin in spins]
                for atom in run.pdos
            ],
            dtype=float,
        )
    return VaspDosData(
        energies_eV=np.asarray(run.tdos.energies, dtype=float),
        total_dos=total,
        projected_dos=projected,
        orbital_labels=labels,
        symbols=tuple(str(site.specie) for site in run.final_structure),
        fermi_eV=float(run.efermi),
        source_files={str(path): file_sha256(path)},
    )


def _poscar_symbols(poscar: Path) -> tuple[str, ...]:
    from pymatgen.io.vasp import Poscar

    structure = Poscar.from_file(str(poscar), check_for_potcar=False).structure
    return tuple(str(site.specie) for site in structure)


def read_doscar(doscar: str | Path, poscar: str | Path) -> VaspDosData:
    """Read the DOS from DOSCAR and the elemental-order POSCAR (or CONTCAR).

    Behavior
    --------
    After the header lines, read the total DOS block and, if present, the atomic block.
    Determine ISPIN and LORBIT (l or lm decomposition) from the number of columns in the atomic
    block. For ISPIN=2, the up/down columns alternate in order.

    Raises
    ------
    Raises a ``ValueError`` if the number of atoms differs from that in the POSCAR or if the
    thermal displacement factors cannot be parsed.
    """
    doscar_path = Path(doscar).expanduser().resolve()
    poscar_path = Path(poscar).expanduser().resolve()
    lines = doscar_path.read_text(encoding="utf-8", errors="replace").splitlines()
    natoms = int(lines[0].split()[0])
    header = lines[5].split()
    points, fermi = int(header[2]), float(header[3])
    total_block = np.array(
        [line.split() for line in lines[6 : 6 + points]], dtype=float
    )
    # Total DOS: ISPIN=1 → E, DOS, integral / ISPIN=2 → E, up, down, integral up, integral down
    spin_count = 2 if total_block.shape[1] == 5 else 1
    energies = total_block[:, 0]
    total = total_block[:, 1 : 1 + spin_count].T
    symbols = _poscar_symbols(poscar_path)
    if len(symbols) != natoms:
        raise ValueError("DOSCAR atom count disagrees with POSCAR")
    projected = None
    labels: tuple[str, ...] = ()
    start = 6 + points
    if len(lines) > start + 1:
        blocks = []
        for atom in range(natoms):
            first = start + atom * (points + 1) + 1
            block = np.array(
                [line.split() for line in lines[first : first + points]], dtype=float
            )
            blocks.append(block[:, 1:])
        columns = blocks[0].shape[1] // spin_count
        if (
            columns not in _DOSCAR_ORBITALS
            or columns * spin_count != blocks[0].shape[1]
        ):
            raise ValueError(
                f"cannot interpret {blocks[0].shape[1]} DOSCAR projection columns"
            )
        labels = _DOSCAR_ORBITALS[columns]
        # (atom, n, orbital*spin) → (atom, spin, orbital, n). For ISPIN=2, orbitals are ordered
        # as orb_up, orb_down.
        stacked = np.stack(blocks).reshape(natoms, points, columns, spin_count)
        projected = stacked.transpose(0, 3, 2, 1)
    return VaspDosData(
        energies_eV=energies,
        total_dos=total,
        projected_dos=projected,
        orbital_labels=labels,
        symbols=symbols,
        fermi_eV=fermi,
        source_files={
            str(doscar_path): file_sha256(doscar_path),
            str(poscar_path): file_sha256(poscar_path),
        },
    )


def _line_mode_labels(kpoints: Path | None, count: int) -> tuple[tuple[int, str], ...]:
    """Label the high-symmetry k-point names in line-mode KPOINTS with the band calculation k-number.

    Line mode fills each segment's endpoints with ``division_count`` density, so the k index of
    the i-th endpoint is segment number × division_count (for endpoints) or segment number − 1
    (for starting points).
    """
    if kpoints is None:
        return ()
    from pymatgen.io.vasp import Kpoints

    data = Kpoints.from_file(str(kpoints))
    if data.style.name.lower() != "line_mode":
        return ()
    divisions = int(data.num_kpts)
    labels = []
    for index, label in enumerate(data.labels):
        segment, end = divmod(index, 2)
        k_index = segment * divisions + (divisions - 1 if end else 0)
        if label is not None and k_index < count:
            labels.append((k_index, str(label).strip()))
    return tuple(labels)


def read_vasprun_bands(
    vasprun: str | Path, kpoints: str | Path | None = None
) -> VaspBandData:
    """Read k-points, eigenvalues, and reciprocal lattice from ``vasprun.xml`` and assign high-symmetry
    k-point labels from KPOINTS if provided.
    """
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.vasp import Vasprun

    path = Path(vasprun).expanduser().resolve()
    # efermi is located in the DOS section of vasprun, so parse_dos is not disabled.
    run = Vasprun(str(path), parse_potcar_file=False)
    spins = [Spin.up, Spin.down] if run.is_spin else [Spin.up]
    eigenvalues = np.array(
        [run.eigenvalues[spin][:, :, 0] for spin in spins], dtype=float
    )
    kpoints_path = None if kpoints is None else Path(kpoints).expanduser().resolve()
    sources = {str(path): file_sha256(path)}
    if kpoints_path is not None:
        sources[str(kpoints_path)] = file_sha256(kpoints_path)
    return VaspBandData(
        kpoints_frac=np.asarray(run.actual_kpoints, dtype=float),
        reciprocal_lattice=np.asarray(
            run.final_structure.lattice.reciprocal_lattice.matrix, dtype=float
        ),
        eigenvalues_eV=eigenvalues,
        labels=_line_mode_labels(kpoints_path, eigenvalues.shape[1]),
        fermi_eV=float(run.efermi),
        source_files=sources,
    )


def read_eigenval(
    eigenval: str | Path,
    poscar: str | Path,
    kpoints: str | Path | None = None,
    *,
    fermi_eV: float,
) -> VaspBandData:
    """Read band eigenvalues from the ``EIGENVAL`` and POSCAR files for the reciprocal lattice.

    Parameters
    ----------
    fermi_eV
        EIGENVAL does not contain the Fermi level, so the caller reads it from OUTCAR and other
        files.
    """
    from pymatgen.io.vasp import Poscar

    eigenval_path = Path(eigenval).expanduser().resolve()
    poscar_path = Path(poscar).expanduser().resolve()
    lines = eigenval_path.read_text(encoding="utf-8", errors="replace").splitlines()
    spin_count = int(lines[0].split()[3])
    _, nkpts, nbands = (int(value) for value in lines[5].split()[:3])
    kpoints_frac = np.zeros((nkpts, 3))
    eigenvalues = np.zeros((spin_count, nkpts, nbands))
    cursor = 6
    for k in range(nkpts):
        cursor += 1  # Blank line
        kpoints_frac[k] = [float(value) for value in lines[cursor].split()[:3]]
        cursor += 1
        for band in range(nbands):
            values = lines[cursor + band].split()
            # ISPIN=1: spin-up electron occupancy; ISPIN=2: spin-up electron occupancy,
            # spin-down electron occupancy
            eigenvalues[:, k, band] = [
                float(values[1 + spin]) for spin in range(spin_count)
            ]
        cursor += nbands
    structure = Poscar.from_file(str(poscar_path), check_for_potcar=False).structure
    kpoints_path = None if kpoints is None else Path(kpoints).expanduser().resolve()
    sources = {
        str(eigenval_path): file_sha256(eigenval_path),
        str(poscar_path): file_sha256(poscar_path),
    }
    if kpoints_path is not None:
        sources[str(kpoints_path)] = file_sha256(kpoints_path)
    return VaspBandData(
        kpoints_frac=kpoints_frac,
        reciprocal_lattice=np.asarray(structure.lattice.reciprocal_lattice.matrix),
        eigenvalues_eV=eigenvalues,
        labels=_line_mode_labels(kpoints_path, nkpts),
        fermi_eV=float(fermi_eV),
        source_files=sources,
    )
