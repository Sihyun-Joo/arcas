"""유한 크기 2차원 조각(flake) 구조 객체."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, composition_of, replace_symbols
from arcas.structures.formula_units import UNIT_ARRAY, UNIT_CENTER_ARRAY

#: flake 원자 배열 이름. builder가 만들고 배치·치환·지표 함수가 읽는다.
SLICE_ARRAY = "slice_index"
LAYER_ARRAY = "layer_index"


class Flake(AtomicStructure):
    """SlabUnit에서 잘라 낸 유한 크기 flake. 진공 상자 안에 있고 x/y/z PBC는 켠다.

    좌표 규약
    ---------
    - z는 원래 표면 법선이다. 가장 아래 slice(``slice_index == 0``)가 계면(아랫면)이다.
    - ``axis_xy``는 계면 slice(층 모드면 계면 층)의 모양 중심 xy(상자 좌표, Å)다. 배치에서
      ``anchor_overlayer="axis"``가 쓴다.
    - ``axis_index``는 계면 slice(층 모드면 계면 층)의 기준 원소 원자 중 축에 가장 가까운 원자다.
      ``center_offset_frac``가 0이고 ``slice_alignment="translate"``이거나 뒤집지 않았으면 정확히 축 위에 있다
      (``common_axis`` + ``flip``이면 계면 slice가 원래 맨 위 slice라 t의 면내 성분만큼 벗어날 수 있다).
    - ``frame_cell``은 원 SlabUnit의 a, b와 주기 slice 병진 t를 flake 좌표계로 옮긴 ``(3, 3)``이다.
    - ``conventional_cell``(있으면)은 작업 conventional a, b, c(같은 좌표계)로 ``[uvw]`` 방향 지정에 쓴다.
    - ``flip=True``로 만든 flake는 x축 둘레 180° 회전이 위 값에 모두 반영되어 있다.

    원자 배열
    ---------
    ``slice_index``(계면 0), ``unit_index``, ``is_unit_center``, (``layer_index``), (``parent_atom_uid``).
    """

    structure_type = "flake"

    def __init__(
        self,
        atoms: Atoms,
        *,
        frame_cell: np.ndarray,
        axis_xy: Sequence[float],
        axis_index: int,
        conventional_cell: np.ndarray | None = None,
        flake_id: str | None = None,
        surface_id: str | None = None,
        bulk_id: str | None = None,
        oriented_bulk_id: str | None = None,
        miller: tuple[int, int, int] | None = None,
        t_idx: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        check: bool = True,
    ) -> None:
        """Flake 객체를 만든다. 인자는 클래스 docstring의 좌표 규약을 따른다.

        ``surface_id``, ``bulk_id``, ``oriented_bulk_id``, ``miller``, ``t_idx``는 부모 SlabUnit 계보다.
        ``flake_id``는 영속 ID 규칙이 정해지기 전에는 ``None``이다.
        """

        super().__init__(atoms, structure_id=flake_id, metadata=metadata)
        self.flake_id = flake_id
        self.surface_id = surface_id
        self.bulk_id = bulk_id
        self.oriented_bulk_id = oriented_bulk_id
        self.miller = tuple(int(v) for v in miller) if miller is not None else None
        self.t_idx = t_idx
        self.frame_cell = np.array(frame_cell, dtype=float).reshape(3, 3)
        self.conventional_cell = (
            None if conventional_cell is None else np.array(conventional_cell, dtype=float).reshape(3, 3)
        )
        self.axis_xy = np.array(axis_xy, dtype=float).reshape(2)
        self.axis_index = int(axis_index)
        if check:
            self.validate()

    def validate(self) -> None:
        """공통 검사에 더해 PBC, 필수 배열, 축 원자 index를 검사한다."""

        super().validate()
        atoms = self._atoms
        if not np.all(atoms.pbc):
            raise ValueError("a flake is stored in a vacuum box with PBC enabled in x, y, and z")
        for name in (SLICE_ARRAY, UNIT_ARRAY, UNIT_CENTER_ARRAY):
            if name not in atoms.arrays:
                raise ValueError(f"flake atoms must carry the {name!r} array")
        if not 0 <= self.axis_index < len(atoms):
            raise ValueError("axis_index is out of range")

    @property
    def composition(self) -> dict[str, int]:
        """원소별 개수."""

        return composition_of(self._atoms.get_chemical_symbols())

    def with_symbols(
        self, symbols: Sequence[str], *, metadata_update: Mapping[str, Any] | None = None
    ) -> "Flake":
        """원소만 바꾼 새 Flake(치환용). 위치·배열·좌표계·계보는 그대로다."""

        atoms, metadata = replace_symbols(self._atoms, symbols, self.metadata, metadata_update)
        return Flake(
            atoms,
            frame_cell=self.frame_cell,
            axis_xy=self.axis_xy,
            axis_index=self.axis_index,
            conventional_cell=self.conventional_cell,
            surface_id=self.surface_id,
            bulk_id=self.bulk_id,
            oriented_bulk_id=self.oriented_bulk_id,
            miller=self.miller,
            t_idx=self.t_idx,
            metadata=metadata,
        )
