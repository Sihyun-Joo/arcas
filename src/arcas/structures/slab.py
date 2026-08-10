"""Tiling과 vacuum 적용이 끝난 최종 surface slab 객체."""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure


class SlabPurpose(str, Enum):
    """Slab을 어떤 계산에 사용할지 나타내는 옵션.

    ``ADSORPTION``은 x/y/z tiling을 모두 수행한다. ``GAMMA``는 x/y tiling 없이
    z 방향만 반복한다.
    """

    ADSORPTION = "adsorption"
    GAMMA = "gamma"


class Slab(AtomicStructure):
    """Tiling과 vacuum이 적용되고 x/y/z PBC가 모두 켜진 표면 구조."""

    structure_type = "slab"

    def __init__(
        self,
        atoms: Atoms,
        *,
        purpose: SlabPurpose | str,
        surface_id: str | None = None,
        parent_structure_id: str | None = None,
        repeat: tuple[int, int, int] = (1, 1, 1),
        vacuum_A: float,
        metadata: Mapping[str, Any] | None = None,
        structure_config: "StructureConfig | None" = None,
        check: bool = True,
    ) -> None:
        """Slab 객체를 만든다.

        입력값
        ------
        atoms
            tiling과 vacuum 적용이 끝난 ASE ``Atoms``.
        purpose
            ``"adsorption"`` 또는 ``"gamma"``. ``SlabPurpose`` enum도 가능하다.
        surface_id
            이 slab이 나타내는 surface ID.
        parent_structure_id
            부모 PrimitivePlane의 ID.
        repeat
            부모를 a/b/c 방향으로 각각 몇 번 반복했는지 나타내는 ``(nx, ny, nz)``.
        vacuum_A
            z 방향에 추가한 전체 vacuum 크기. 단위는 Å.
        metadata
            bulk ID, Miller index, shift처럼 함께 보존할 추가 정보.
        check
            ``True``이면 생성 즉시 cell과 PBC를 검사한다.
        """

        if structure_config is None:
            from arcas.structures.structure_config import StructureConfig

            structure_config = StructureConfig.from_yaml()
        self.structure_config = structure_config
        super().__init__(atoms, structure_id=surface_id, metadata=metadata)
        self.purpose = SlabPurpose(purpose)
        self.surface_id = surface_id
        self.parent_structure_id = parent_structure_id
        self.repeat = tuple(int(value) for value in repeat)
        self.vacuum_A = float(vacuum_A)

        if len(self.repeat) != 3 or min(self.repeat) < 1:
            raise ValueError("repeat must contain three positive integers")
        if self.vacuum_A <= 0.0:
            raise ValueError("vacuum_A must be positive")
        if check:
            self.validate()

    def validate(self) -> None:
        """Slab의 공통 구조 조건과 x/y/z PBC가 모두 켜졌는지 검사한다.

        문제가 없으면 아무 값도 반환하지 않는다. 문제가 있으면 ``ValueError``가
        발생한다.
        """

        super().validate()
        if not np.all(self._atoms.pbc):
            raise ValueError("a slab must have PBC enabled in x, y, and z")


if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureConfig
