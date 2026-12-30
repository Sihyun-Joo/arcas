"""Periodic structure with Miller indices, reduced and canonicalized to minimal unit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure
from arcas.structures.structure_identifiers import normalize_miller


class OrientedBulk(AtomicStructure):
    """A minimal periodic bulk representing a single canonical Miller plane."""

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
        """Create an OrientedBulk object.

        Parameters
        ----------
        atoms
            Canonical ASE ``Atoms`` with all x/y/z periodic boundary conditions (PBC) enabled.
        bulk_id
            The ID of the initial bulk input. None is allowed during memory testing.
        oriented_bulk_id
            ID in the format ``{bulk_id}_{hkl}``. A value must be provided for ``bulk_id``.
        miller
            Conventional standard working bulk reference Miller index.
        lattice_transform
            Integer 3×3 matrix creating a bulk supercell oriented along Miller indices.
        reduction_transform
            3×3 matrix reducing an oriented supercell to its primitive cell.
        cartesian_rotation
            Pure rotation matrix that transforms the reduced cell into the ARCAS canonical
            frame.
        c_origin_shift
            Fractional c value removed to create a canonical c-origin.
        working_bulk
            Memory reference used when verifying the parent coordinate lineage instead of
            serializing metadata, following the Miller convention for bulk standard.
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
        super().__init__(
            atoms, structure_id=oriented_bulk_id, metadata=combined_metadata
        )
        self.bulk_id = bulk_id
        self.oriented_bulk_id = oriented_bulk_id
        self.miller = normalize_miller(miller)
        self.lattice_transform = normalized_matrices["lattice_transform"].astype(int)
        self.reduction_transform = normalized_matrices["reduction_transform"].astype(
            float
        )
        self.cartesian_rotation = normalized_matrices["cartesian_rotation"].astype(
            float
        )
        self.c_origin_shift = float(c_origin_shift) % 1.0
        self._working_bulk = working_bulk
        if check:
            self.validate()

    @property
    def working_bulk(self) -> "Bulk | None":
        """Return the conventional bulk standard based on Miller indices."""

        return self._working_bulk

    def validate(self, *, tolerance_A: float | None = None) -> None:
        """Check the canonical cell of OrientedBulk and 3D PBC."""

        super().validate()
        if tolerance_A is None:
            tolerance_A = self.structure_config.validation.canonical_frame_tolerance_A
        cell = np.asarray(self._atoms.cell.array, dtype=float)
        if not np.array_equal(
            np.asarray(self._atoms.pbc, dtype=bool), [True, True, True]
        ):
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
        """Generate SlabUnit objects in OrientedBulk (t_idx is the dense index 1..n)."""

        from arcas.structures.terminations import build_terminations

        return build_terminations(self, config=config)


if TYPE_CHECKING:
    from arcas.structures.bulk import Bulk
    from arcas.structures.structure_config import StructureConfig, TerminationConfig
    from arcas.structures.terminations import TerminationGenerationResult
