"""Final surface slab object after tiling and vacuum application."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, replace_symbols


class SlabPurpose(str, Enum):
    """Options for using a slab in a calculation.

    ``ADSORPTION`` performs tiling in all x/y/z directions. ``GAMMA`` performs tiling only in
    the z direction, without x/y tiling.
    """

    ADSORPTION = "adsorption"
    GAMMA = "gamma"


class Slab(AtomicStructure):
    """Tiled surface structure with vacuum and all x/y/z periodic boundary conditions."""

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
        """Create a Slab object.

        Parameters
        ----------
        atoms
            ASE ``Atoms`` after applying tiling and vacuum.
        purpose
            "adsorption" or "gamma". The SlabPurpose enum is also acceptable.
        surface_id
            The surface ID represented by this slab.
        parent_structure_id
            ID of the parent SlabUnit.
        repeat
            Tuple ``(nx, ny, nz)`` indicating how many times the parent was repeated in the
            a/b/c directions.
        vacuum_A
            The total vacuum size added in the z-direction. Unit is Å.
        metadata
            Additional information to be preserved together with bulk ID, Miller index, shift.
        check
            If True, the cell and periodic boundary conditions are checked immediately upon
            creation.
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
        """Check whether the slab's common structural conditions and x/y/z PBC are all enabled.

        Returns nothing if no error occurs; otherwise, a ``ValueError`` is raised.
        """

        super().validate()
        if not np.all(self._atoms.pbc):
            raise ValueError("a slab must have PBC enabled in x, y, and z")

    def with_symbols(
        self,
        symbols: Sequence[str],
        *,
        metadata_update: Mapping[str, Any] | None = None,
    ) -> "Slab":
        """Return a new Slab with only one element replaced (for substitution or doping).

        Parameters
        ----------
        symbols
            Atomic symbols in atomic order. The length must be equal to the number of atoms.
        metadata_update
            Items to overwrite in metadata (e.g., {"substitutions": [...]})

        Returns
        -------
        Creates a new :class:`Slab` with position, atomic arrangement (e.g., ``tags``,
        ``atom_uid``), cell, ``purpose``, parent ID (``parent_structure_id``), ``repeat``,
        ``vacuum_A``, and same settings; recalculates if metadata contains ``composition``.

        Notes
        -----
        If the element changes, a different structure results, so no ``surface_id`` is assigned
        (to avoid mixing with clean surfaces in the repository). The original surface ID is
        retained in ``metadata['parent_surface_id']``. This follows the same rule as flakes or
        particles with ``with_symbols`` and :func:`arcas.structures.slicing.slice_slab_unit`.

        Raises
        ------
        If the length of ``symbols`` is different from the number of atoms, a ``ValueError`` is
        raised.
        """

        atoms, metadata = replace_symbols(
            self._atoms, symbols, self.metadata, metadata_update
        )
        metadata["parent_surface_id"] = self.surface_id or self.metadata.get(
            "parent_surface_id"
        )
        return Slab(
            atoms,
            purpose=self.purpose,
            surface_id=None,
            parent_structure_id=self.parent_structure_id,
            repeat=self.repeat,
            vacuum_A=self.vacuum_A,
            metadata=metadata,
            structure_config=self.structure_config,
        )


if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureConfig
