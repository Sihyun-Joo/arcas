"""VASP DOS·band 출력(vasprun.xml, DOSCAR, EIGENVAL, OUTCAR, KPOINTS)을 숫자 배열로 읽는다.

이 모듈은 파일 형식만 안다. Fermi level 정렬, 원소·궤도 합산, band gap, d-band center 같은 물리
해석은 :mod:`arcas.properties.electronic_structure`가 한다.

입력 선택
---------
- 기본: ``vasprun.xml``(pymatgen ``Vasprun``). 총 DOS, LORBIT 투영 DOS, 고유값, Fermi level이
  한 파일에 있다.
- 대체: ``DOSCAR``(+ 원소 순서용 POSCAR/CONTCAR), ``EIGENVAL``(+ 역격자용 POSCAR, 이름용
  KPOINTS), ``OUTCAR``(Fermi level만).
- OUTCAR만으로는 DOS를 그릴 수 없다. 투영 DOS(pDOS)는 INCAR ``LORBIT = 10``(l) 또는 ``11``(lm)
  계산에서만 나온다.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from arcas.calculations.vasp.vasp_results import VaspBandData, VaspDosData
from arcas.config.checksums import file_sha256

#: VASP lm 투영 순서(pymatgen ``Orbital`` 이름과 같다).
_LM_LABELS = (
    "s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "dx2",
    "f_3", "f_2", "f_1", "f0", "f1", "f2", "f3",
)  # fmt: skip

#: DOSCAR 원자 block의 궤도 열 개수(spin 하나당) → 궤도 이름. LORBIT 10은 l, 11은 lm 분해다.
_DOSCAR_ORBITALS = {
    3: ("s", "p", "d"),
    4: ("s", "p", "d", "f"),
    9: _LM_LABELS[:9],
    16: _LM_LABELS,
}

_FERMI = re.compile(r"E-fermi\s*:\s*([-+0-9.Ee]+)")


def read_fermi_energy(outcar: str | Path) -> float:
    """OUTCAR의 마지막 ``E-fermi`` 값(eV)을 읽는다.

    오류
    ----
    값이 없으면 ``ValueError``. 다른 값으로 추정하지 않는다.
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
    """``vasprun.xml``에서 총 DOS와(있으면) 원자·궤도별 DOS를 읽는다.

    반환값
    ------
    :class:`VaspDosData`. LORBIT이 없던 계산은 ``projected_dos``가 ``None``이다.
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
    """``DOSCAR``와 원소 순서용 POSCAR(또는 CONTCAR)에서 DOS를 읽는다.

    기능
    ----
    헤더 6줄 다음의 총 DOS block과, 있으면 원자별 block을 읽는다. 원자 block의 열 수로 ISPIN과
    LORBIT(l 또는 lm 분해)을 판별한다. ISPIN=2의 up/down 열이 번갈아 나오는 순서를 따른다.

    오류
    ----
    원자 수가 POSCAR와 다르거나 열 수를 해석할 수 없으면 ``ValueError``.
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
    # 총 DOS 열: ISPIN=1 → E, DOS, 적분 / ISPIN=2 → E, up, down, 적분 up, 적분 down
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
        # (atom, n, orbital*spin) → (atom, spin, orbital, n). ISPIN=2는 orb_up, orb_down 순서다.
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
    """line-mode KPOINTS의 고대칭점 이름을 band 계산의 k 번호에 붙인다.

    line mode는 각 구간의 끝점을 ``분할 수``만큼 촘촘히 채우므로 i번째 끝점의 k 번호는
    구간 번호 × 분할 수(끝점) 또는 그 −1(시작점)이다.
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
    """``vasprun.xml``에서 k점·고유값·역격자를 읽고, 주어지면 KPOINTS에서 고대칭점 이름을 붙인다."""
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.vasp import Vasprun

    path = Path(vasprun).expanduser().resolve()
    # efermi는 vasprun의 DOS 절에 있으므로 parse_dos를 끄지 않는다.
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
    """``EIGENVAL``과 역격자용 POSCAR에서 band 고유값을 읽는다.

    입력값
    ------
    fermi_eV
        EIGENVAL에는 Fermi level이 없으므로 호출자가 OUTCAR 등에서 읽어 넘긴다.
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
        cursor += 1  # 빈 줄
        kpoints_frac[k] = [float(value) for value in lines[cursor].split()[:3]]
        cursor += 1
        for band in range(nbands):
            values = lines[cursor + band].split()
            # ISPIN=1: 번호 E 점유 / ISPIN=2: 번호 E_up E_down 점유_up 점유_down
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
