"""Reads Bader `ACF.dat`, CHGCAR-type charge density, and ZVAL from OUTCAR/POTCAR as numbers.

Pure charge q = ZVAL − N, charge density difference Δρ, and plane integral have physical
interpretations handled by :mod:`arcas.properties.charge`. Large CHGCAR files should not be
committed to the repository.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from arcas.calculations.vasp.vasp_results import BaderData, VaspVolumetricData
from arcas.config.checksums import file_sha256

_ACF_ROW = re.compile(r"^\s*\d+\s+")
_ACF_TOTAL = re.compile(r"NUMBER OF ELECTRONS\s*:\s*([-+0-9.Ee]+)")
_TITEL = re.compile(r"TITEL\s*=\s*\S+\s+(\S+)")
_ZVAL = re.compile(r"ZVAL\s*=\s*([-+0-9.Ee]+)")


def read_bader_acf(acf: str | Path) -> BaderData:
    """Read atomic electron count, volume, and minimum distance from ``ACF.dat`` in atomic order.

    Raises
    ------
    Raises a ValueError if there are no atomic rows or if the atom indices are not consecutive
    starting from 1.
    """
    path = Path(acf).expanduser().resolve()
    rows, total = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _ACF_TOTAL.search(line)
        if match:
            total = float(match.group(1))
        elif _ACF_ROW.match(line):
            rows.append([float(value) for value in line.split()])
    if not rows:
        raise ValueError(f"no atom rows in {path}")
    table = np.asarray(rows)
    if not np.array_equal(table[:, 0], np.arange(1, len(table) + 1)):
        raise ValueError("ACF.dat atom numbers must run 1..N in order")
    # Temperature: number, X, Y, Z, CHARGE, MIN DIST, ATOMIC VOL
    return BaderData(
        electron_counts=table[:, 4],
        atomic_volumes=table[:, 6],
        minimum_distances=table[:, 5],
        total_electrons=total,
        source_files={str(path): file_sha256(path)},
    )


def read_valence_electrons(outcar_or_potcar: str | Path) -> dict[str, float]:
    """Read the valence electron count per element from the ``TITEL`` and ``ZVAL`` lines of OUTCAR or
    POTCAR.

    Returns
    -------
    Element symbol → ZVAL. POTCAR variant names like ``Ce_3`` are shortened to the element
    symbol (``Ce``).

    Raises
    ------
    The number of TITEL entries does not match the number of ZVAL entries, or different ZVALs
    are assigned to the same element, raises a ValueError.
    """
    path = Path(outcar_or_potcar).expanduser().resolve()
    titles, zvals = [], []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            title = _TITEL.search(line)
            if title:
                titles.append(re.split(r"[_.]", title.group(1))[0])
                continue
            zval = _ZVAL.search(line)
            # OUTCAR writes ZVAL once per POTCAR header (POMASS =...; ZVAL =...) and again in
            # the subsequent summary; only the first ZVAL following TITEL is taken as the
            # POTCAR's value.
            if zval and len(zvals) < len(titles):
                zvals.append(float(zval.group(1)))
    if not titles or len(titles) != len(zvals):
        raise ValueError(f"cannot pair TITEL and ZVAL lines in {path}")
    result: dict[str, float] = {}
    for element, value in zip(titles, zvals, strict=True):
        if element in result and result[element] != value:
            raise ValueError(f"conflicting ZVAL for {element} in {path}")
        result[element] = value
    return result


def read_charge_density(chgcar: str | Path) -> VaspVolumetricData:
    """Read the total electron density and structure from CHGCAR (or equivalent AECCAR·CHG).

    Behavior
    --------
    VASP stores ρ×V_cell, so it is divided by the cell volume to convert to e/Å³. The spin
    density (magnetization) block is not read.
    """
    from pymatgen.io.vasp import Chgcar

    path = Path(chgcar).expanduser().resolve()
    data = Chgcar.from_file(str(path))
    structure = data.structure
    return VaspVolumetricData(
        density=np.asarray(data.data["total"], dtype=float) / structure.volume,
        cell_A=np.asarray(structure.lattice.matrix, dtype=float),
        symbols=tuple(str(site.specie) for site in structure),
        positions_A=np.asarray(structure.cart_coords, dtype=float),
        source_files={str(path): file_sha256(path)},
    )
