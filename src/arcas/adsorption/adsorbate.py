"""Slab에 놓기 전의 독립적인 Adsorbate 구조 객체."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from ase import Atoms


class Adsorbate:
    """흡착종 구조, SMILES와 결합 가능 원자 index를 함께 보관한다.

    입력값
    ------
    atoms
        흡착종 하나의 ASE ``Atoms``. 입력 객체는 수정하지 않고 복사해 보관합니다.
    binding_indices
        heuristic 배치에서 surface site에 놓을 수 있는 흡착종 원자 index들입니다.
        random Delaunay의 COM 배치에서는 사용하지 않지만, 같은 Adsorbate를 heuristic
        배치에도 쓸 수 있도록 항상 명시합니다.
    smiles
        사람이 흡착종을 식별할 SMILES. 메모리 시험 구조는 ``None``도 허용합니다.
    reaction_string
        기준 반응을 설명하는 문자열입니다. 숫자 reference energy는 이 객체에
        저장하지 않습니다.
    adsorbate_id
        asset DB의 정수 ID. DB 밖에서 직접 만든 구조는 ``None``을 사용할 수 있습니다.

    주의
    ----
    기준 에너지는 ``CalculationMethod``에 연결된 reference set에서만 읽습니다.
    ``Adsorbate``에는 ``E_ref``나 ``E_adsorbate`` 필드가 의도적으로 없습니다.
    """

    def __init__(
        self,
        atoms: Atoms,
        *,
        binding_indices: Iterable[int],
        smiles: str | None = None,
        reaction_string: str | None = None,
        adsorbate_id: int | None = None,
    ) -> None:
        if not isinstance(atoms, Atoms):
            raise TypeError(f"atoms must be ase.Atoms, got {type(atoms).__name__}")
        if len(atoms) == 0:
            raise ValueError("an Adsorbate cannot be empty")
        if not np.isfinite(atoms.positions).all():
            raise ValueError("adsorbate positions must be finite")

        indices = tuple(int(index) for index in binding_indices)
        if not indices:
            raise ValueError("binding_indices must contain at least one atom index")
        if len(set(indices)) != len(indices):
            raise ValueError("binding_indices cannot contain duplicates")
        if min(indices) < 0 or max(indices) >= len(atoms):
            raise ValueError(
                f"binding index must be between 0 and {len(atoms) - 1}: {indices}"
            )
        if smiles is not None and not isinstance(smiles, str):
            raise TypeError("smiles must be a string or None")
        if reaction_string is not None and not isinstance(reaction_string, str):
            raise TypeError("reaction_string must be a string or None")

        self._atoms = atoms.copy()
        self.binding_indices = indices
        self.smiles = smiles
        self.reaction_string = reaction_string
        self.adsorbate_id = None if adsorbate_id is None else int(adsorbate_id)

    def __len__(self) -> int:
        """흡착종의 원자 수를 반환한다."""

        return len(self._atoms)

    def to_atoms(self, *, copy: bool = True) -> Atoms:
        """흡착종을 ASE ``Atoms``로 반환한다.

        ``copy=True``가 기본이며 반환 구조를 수정해도 Adsorbate 원본은 바뀌지
        않습니다. 내부 성능 경로에서만 ``copy=False``를 사용해야 합니다.
        """

        return self._atoms.copy() if copy else self._atoms

    def __repr__(self) -> str:
        """formula와 SMILES를 포함한 짧은 확인용 문자열을 반환한다."""

        formula = self._atoms.get_chemical_formula()
        suffix = "" if self.smiles is None else f", smiles={self.smiles!r}"
        return f"Adsorbate({formula!r}{suffix})"
