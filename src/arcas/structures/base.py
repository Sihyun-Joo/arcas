"""ARCAS의 모든 원자구조 객체가 공통으로 사용하는 기본 기능."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from ase import Atoms
from ase.io import write


# --------------------------------------------------------------------------- 원소 치환 공통 도우미
def composition_of(symbols) -> dict[str, int]:
    """원소별 개수(plain ``str`` key, 알파벳 순)."""

    unique, counts = np.unique(np.asarray(symbols, dtype=str), return_counts=True)
    return {str(s): int(c) for s, c in zip(unique, counts, strict=True)}


def replace_symbols(
    atoms: Atoms, symbols, metadata: Mapping[str, Any], update: Mapping[str, Any] | None
) -> tuple[Atoms, dict]:
    """원소만 바꾼 ``Atoms``와, ``composition``을 다시 계산한 metadata(``with_symbols`` 공통 도우미).

    입력값
    ------
    atoms
        원래 원자(복사해서 쓴다).
    symbols
        원자 순서대로 새 원소 기호.
    metadata, update
        원래 metadata와 그 위에 덮어쓸 항목(``None`` 가능).

    반환값
    ------
    ``(새 Atoms, 새 metadata dict)``. 위치·원자 배열·cell은 그대로다. metadata에 ``composition``이 있으면
    다시 계산한다.

    오류
    ----
    ``symbols`` 길이가 원자 수와 다르면 ``ValueError``.
    """

    symbols = [str(s) for s in symbols]
    if len(symbols) != len(atoms):
        raise ValueError("symbols must have one entry per atom")
    new = atoms.copy()
    new.set_chemical_symbols(symbols)
    merged = dict(metadata)
    merged.update(update or {})
    if "composition" in merged:
        merged["composition"] = composition_of(symbols)
    return new, merged


class AtomicStructure:
    """ASE ``Atoms``를 안전하게 감싸는 ARCAS 원자구조 기본 클래스.

    입력받은 ``Atoms``는 내부에서 복사한다. 따라서 ARCAS 객체를 생성해도 사용자가
    전달한 원본 ``Atoms``는 바뀌지 않는다. 외부 ASE 코드에서 구조를 사용하려면
    :meth:`to_atoms`를 호출한다.
    """

    structure_type = "atomic_structure"

    def __init__(
        self,
        atoms: Atoms,
        *,
        structure_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """공통 원자구조 객체를 만든다.

        입력값
        ------
        atoms
            저장할 ASE ``Atoms`` 객체. 내부에 복사본을 저장한다.
        structure_id
            구조의 ID. 아직 ID가 결정되지 않았다면 ``None``을 사용할 수 있다.
        metadata
            구조에 함께 보관할 추가 정보. 예: Miller index, 부모 ID, 생성 규칙.

        오류
        ----
        ``atoms``가 ASE ``Atoms``가 아니거나 원자가 하나도 없으면 오류가 발생한다.
        """

        if not isinstance(atoms, Atoms):
            raise TypeError(f"atoms must be ase.Atoms, got {type(atoms).__name__}")
        if len(atoms) == 0:
            raise ValueError("an ARCAS structure cannot be empty")

        self._atoms = atoms.copy()
        self.structure_id = structure_id
        self.metadata = MappingProxyType(dict(metadata or {}))

    def __len__(self) -> int:
        """구조에 들어 있는 전체 원자 수를 반환한다."""

        return len(self._atoms)

    @property
    def natoms(self) -> int:
        """구조의 전체 원자 수를 반환한다. ``len(structure)``와 같은 값이다."""

        return len(self)

    def to_atoms(self, *, copy: bool = True) -> Atoms:
        """ARCAS 구조를 ASE ``Atoms``로 꺼낸다.

        입력값
        ------
        copy
            ``True``이면 안전한 복사본을 반환한다. 기본값이며 일반 사용자는 이 값을
            유지하면 된다. ``False``이면 내부 객체 자체를 반환하므로, 이를 수정하면
            ARCAS 객체도 함께 바뀔 수 있다.

        반환값
        ------
        ASE ``Atoms`` 객체.
        """

        return self._atoms.copy() if copy else self._atoms

    def validate(self) -> None:
        """구조가 최소 공통 조건을 만족하는지 검사한다.

        기능
        ----
        원자가 존재하는지, cell이 3차원인지 검사한다. 문제가 없으면 아무 값도
        반환하지 않는다. 문제가 있으면 ``ValueError``가 발생한다.
        """

        if len(self._atoms) == 0:
            raise ValueError("structure contains no atoms")
        if self._atoms.cell.rank != 3:
            raise ValueError("structure cell must have rank 3")

    def write_vasp(
        self,
        path: str | Path,
        *,
        direct: bool = True,
        sort: bool = True,
    ) -> Path:
        """구조를 VASP 5 형식으로 저장한다.

        입력값
        ------
        path
            저장할 경로. 확장자가 없으면 자동으로 ``.vasp``를 붙인다.
        direct
            ``True``이면 fractional 좌표(Direct)를 쓴다. ``False``이면 Cartesian
            좌표를 쓴다. 기본값은 ``True``다.
        sort
            ``True``이면 같은 원소가 한 block에 모이도록 **출력용 복사본만**
            정렬한다. 기본값은 ``True``다. 내부 ARCAS/ASE 객체의 원자 순서와
            ``atom_uid``는 바뀌지 않는다.

        반환값
        ------
        실제로 저장된 파일의 ``Path``.

        주의
        ----
        부모 디렉터리는 자동으로 만들지 않는다. 잘못된 경로를 조용히 생성하지 않기
        위한 정책이다.
        """

        output = Path(path)
        if not output.suffix:
            output = output.with_suffix(".vasp")
        atoms_to_write = self._atoms
        if sort:
            atoms_to_write = self._atoms[list(self.vasp_atom_order())]

        write(
            output,
            atoms_to_write,
            format="vasp",
            direct=direct,
            sort=False,
            vasp5=True,
        )
        return output

    def vasp_atom_order(self) -> tuple[int, ...]:
        """VASP 출력에서 사용할 원자 index 순서를 계산한다.

        기능
        ----
        원소 기호를 알파벳 오름차순으로 묶고, 같은 원소 안에서는 현재 원자 순서를
        그대로 보존한다. 예를 들어 내부 순서가 ``O, Cu, O, Cu``이면 반환값은
        ``(1, 3, 0, 2)``이고 POSCAR에는 ``Cu, Cu, O, O`` 순서로 기록된다.

        반환값
        ------
        내부 원자 index를 POSCAR 순서로 나열한 tuple. simulation 저장 계층은 이
        값과 그 역순서를 run metadata에 기록해야 VASP force를 원래 atom UID에
        정확히 다시 연결할 수 있다.

        주의
        ----
        이 메소드는 구조를 수정하지 않는다. ASE의 일반 ``sort=True``에 맡기지 않고
        여기서 순서를 명시하는 이유는 같은 원소 안의 순서까지 안정적으로 보존하기
        위해서다.
        """

        symbols = np.asarray(self._atoms.get_chemical_symbols(), dtype=object)
        return tuple(sorted(range(len(symbols)), key=lambda index: (symbols[index], index)))

    def to_vasp(
        self,
        path: str | Path,
        *,
        direct: bool = True,
        sort: bool = True,
    ) -> Path:
        """구조를 VASP 파일로 저장한다.

        :meth:`write_vasp`와 완전히 같은 기능을 하는 짧은 별칭이다. 입력값과 반환값도
        동일하다.
        """

        return self.write_vasp(path, direct=direct, sort=sort)
