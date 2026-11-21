"""Bader ``ACF.dat``, CHGCAR류 전하밀도, OUTCAR/POTCAR의 ZVAL을 숫자로 읽는다.

순전하 q = ZVAL − N, 전하밀도 차이 Δρ, 평면 적분 같은 물리 해석은
:mod:`arcas.properties.charge`가 한다. 큰 CHGCAR 파일은 저장소에 커밋하지 않는다.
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
    """``ACF.dat``의 원자별 전자 수·부피·최소 거리를 원자 순서대로 읽는다.

    오류
    ----
    원자 행이 없거나 번호가 1부터 연속하지 않으면 ``ValueError``.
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
    # 열: 번호, X, Y, Z, CHARGE, MIN DIST, ATOMIC VOL
    return BaderData(
        electron_counts=table[:, 4],
        atomic_volumes=table[:, 6],
        minimum_distances=table[:, 5],
        total_electrons=total,
        source_files={str(path): file_sha256(path)},
    )


def read_valence_electrons(outcar_or_potcar: str | Path) -> dict[str, float]:
    """OUTCAR 또는 POTCAR의 ``TITEL``·``ZVAL`` 줄에서 원소별 valence 전자 수를 읽는다.

    반환값
    ------
    원소 기호 → ZVAL. ``Ce_3`` 같은 POTCAR 변형 이름은 원소 기호(``Ce``)로 줄인다.

    오류
    ----
    TITEL과 ZVAL 개수가 맞지 않거나, 같은 원소에 다른 ZVAL이 있으면 ``ValueError``.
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
            # OUTCAR는 POTCAR 머리(POMASS =...; ZVAL =...)마다 한 번, 뒤 요약에서 또 한 번
            # ZVAL을 쓴다. TITEL 바로 뒤의 첫 ZVAL만 그 POTCAR의 값으로 쓴다.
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
    """CHGCAR(또는 같은 형식의 AECCAR·CHG)의 총 전자밀도와 구조를 읽는다.

    기능
    ----
    VASP는 ρ×V_cell을 저장하므로 cell 부피로 나눠 e/Å³로 바꾼다. spin 밀도(magnetization)
    블록은 읽지 않는다.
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
