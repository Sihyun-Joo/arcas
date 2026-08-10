"""Miller 배향, 최소단위 reduction과 canonicalization이 끝난 주기 구조."""

from __future__ import annotations

from typing import Any, Mapping, TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure
from arcas.structures.structure_identifiers import normalize_miller


class OrientedBulk(AtomicStructure):
    """하나의 canonical Miller 면을 담당하는 최소 주기 bulk."""

    structure_type = "oriented_bulk"

    def __init__(
        self,
        atoms: Atoms,
        *,
        bulk_id: str | None,
        oriented_bulk_id: str | None,
        miller: tuple[int, int, int],
        lattice_transform: np.ndarray,
        reduction_transform: np.ndarray,
        cartesian_rotation: np.ndarray,
        c_origin_shift: float,
        working_bulk: "Bulk | None" = None,
        metadata: Mapping[str, Any] | None = None,
        structure_config: "StructureConfig | None" = None,
        check: bool = True,
    ) -> None:
        """OrientedBulk 객체를 만든다.

        입력값
        ------
        atoms
            x/y/z PBC가 모두 켜진 canonical ASE ``Atoms``.
        bulk_id
            최초 입력 Bulk의 ID. 메모리 시험에서는 ``None`` 가능.
        oriented_bulk_id
            ``{bulk_id}_{hkl}`` ID. 값을 주려면 ``bulk_id``가 필요하다.
        miller
            conventional standard working Bulk 기준 Miller index.
        lattice_transform
            working Bulk를 Miller-oriented supercell로 만든 정수 3×3 행렬.
        reduction_transform
            oriented supercell을 최소단위 cell로 줄인 3×3 행렬.
        cartesian_rotation
            reduced cell을 ARCAS canonical frame으로 돌린 순수 회전행렬.
        c_origin_shift
            canonical c-origin을 만들기 위해 뺀 부모 fractional c 값.
        working_bulk
            Miller 기준 conventional standard Bulk. 직렬화 metadata가 아니라
            부모 좌표 계보를 확인할 때 사용하는 메모리 참조다.
        """

        if structure_config is None:
            from arcas.structures.structure_config import StructureConfig

            structure_config = StructureConfig.from_yaml()
        self.structure_config = structure_config
        if oriented_bulk_id is not None and bulk_id is None:
            raise ValueError("bulk_id is required when assigning oriented_bulk_id")
        matrices = {
            "lattice_transform": lattice_transform,
            "reduction_transform": reduction_transform,
            "cartesian_rotation": cartesian_rotation,
        }
        normalized_matrices: dict[str, np.ndarray] = {}
        for name, value in matrices.items():
            matrix = np.asarray(value)
            if matrix.shape != (3, 3):
                raise ValueError(f"{name} must have shape (3, 3)")
            normalized_matrices[name] = matrix.copy()

        combined_metadata = dict(metadata or {})
        combined_metadata.update(
            {
                "bulk_id": bulk_id,
                "oriented_bulk_id": oriented_bulk_id,
                "miller": normalize_miller(miller),
                "c_origin_shift": float(c_origin_shift) % 1.0,
            }
        )
        super().__init__(atoms, structure_id=oriented_bulk_id, metadata=combined_metadata)
        self.bulk_id = bulk_id
        self.oriented_bulk_id = oriented_bulk_id
        self.miller = normalize_miller(miller)
        self.lattice_transform = normalized_matrices["lattice_transform"].astype(int)
        self.reduction_transform = normalized_matrices["reduction_transform"].astype(float)
        self.cartesian_rotation = normalized_matrices["cartesian_rotation"].astype(float)
        self.c_origin_shift = float(c_origin_shift) % 1.0
        self._working_bulk = working_bulk
        if check:
            self.validate()

    @property
    def working_bulk(self) -> "Bulk | None":
        """Miller 기준 conventional standard Bulk를 반환한다."""

        return self._working_bulk

    def validate(self, *, tolerance_A: float | None = None) -> None:
        """OrientedBulk의 canonical cell과 3D PBC를 검사한다."""

        super().validate()
        if tolerance_A is None:
            tolerance_A = self.structure_config.validation.canonical_frame_tolerance_A
        cell = np.asarray(self._atoms.cell.array, dtype=float)
        if not np.array_equal(np.asarray(self._atoms.pbc, dtype=bool), [True, True, True]):
            raise ValueError("an OrientedBulk must have PBC=[True, True, True]")
        if abs(cell[0, 1]) > tolerance_A or abs(cell[0, 2]) > tolerance_A:
            raise ValueError("OrientedBulk a must point along +x")
        if abs(cell[1, 2]) > tolerance_A or cell[1, 1] <= 0.0:
            raise ValueError("OrientedBulk b must lie in xy with b_y > 0")
        if cell[0, 0] <= 0.0 or cell[2, 2] <= 0.0:
            raise ValueError("OrientedBulk requires a_x > 0 and c_z > 0")

    def build_terminations(
        self,
        config: "TerminationConfig | None" = None,
    ) -> "TerminationGenerationResult":
        """현재 OrientedBulk에서 PrimitivePlane들을 생성한다 (t_idx는 조밀 순번 1..n)."""

        from arcas.structures.terminations import build_terminations

        return build_terminations(self, config=config)


if TYPE_CHECKING:
    from arcas.structures.bulk import Bulk
    from arcas.structures.terminations import TerminationGenerationResult
    from arcas.structures.structure_config import StructureConfig, TerminationConfig
