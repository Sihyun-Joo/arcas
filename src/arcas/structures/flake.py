"""A finite-size 2D flake structure object."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, composition_of, replace_symbols
from arcas.structures.formula_units import UNIT_ARRAY, UNIT_CENTER_ARRAY

#: Flake atomic arrangement name. Builder creates and places it; substitution and indicator
#: functions read it.
SLICE_ARRAY = "slice_index"
LAYER_ARRAY = "layer_index"


class Flake(AtomicStructure):
    """A finite-size flake cut from a slab, confined within a vacuum box with x/y/z periodic boundary
    conditions enabled.

    Coordinate conventions
    ----------------------
    - z is the original surface normal; the lowest slice (``slice_index == 0``) corresponds to
      the interface (bottom face).
    - ``axis_xy`` is the center xy position (box coordinates, Å) of the interface slice (layer
      mode interface layer). Use ``anchor_overlayer="axis"`` in the placement.
    - ``axis_index`` refers to the reference atom within the interface slice (layer-mode
      interface layer) that is closest to the axis. It lies exactly on the axis if
      ``center_offset_frac`` is 0 and ``slice_alignment="translate"``, or if the slice has not
      been flipped; if ``common_axis`` is flipped, the interface slice may be offset by the
      in-plane component of t from the original top slice.
    - ``frame_cell`` is the ``(3, 3)`` in flake coordinates obtained by translating the periodic
      slice translations t of the slab's a, b lattice vectors from the SlabUnit.
    - ``conventional_cell`` (if present) is used to specify the ``[uvw]`` direction within the
      conventional a, b, c lattice coordinates in the same coordinate system.
    - Flakes created with ``flip=True`` have all values reflected under a 180° rotation around
      the x-axis.

    Per-atom arrays
    ---------------
    slice_index (facet 0), unit_index, is_unit_center, (layer_index), (parent_atom_uid)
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
        """Create a Flake object. The arguments follow the coordinate convention specified in the class
        docstring.

        ``surface_id``, ``bulk_id``, ``oriented_bulk_id``, ``miller``, ``t_idx`` are inherited
        from the parent SlabUnit; ``flake_id`` is None until a persistent ID rule is
        established.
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
            None
            if conventional_cell is None
            else np.array(conventional_cell, dtype=float).reshape(3, 3)
        )
        self.axis_xy = np.array(axis_xy, dtype=float).reshape(2)
        self.axis_index = int(axis_index)
        if check:
            self.validate()

    def validate(self) -> None:
        """Check for PBC, essential arrays, and axis atom indices."""

        super().validate()
        atoms = self._atoms
        if not np.all(atoms.pbc):
            raise ValueError(
                "a flake is stored in a vacuum box with PBC enabled in x, y, and z"
            )
        for name in (SLICE_ARRAY, UNIT_ARRAY, UNIT_CENTER_ARRAY):
            if name not in atoms.arrays:
                raise ValueError(f"flake atoms must carry the {name!r} array")
        if not 0 <= self.axis_index < len(atoms):
            raise ValueError("axis_index is out of range")

    @property
    def composition(self) -> dict[str, int]:
        """Return the count of each element."""

        return composition_of(self._atoms.get_chemical_symbols())

    def with_symbols(
        self,
        symbols: Sequence[str],
        *,
        metadata_update: Mapping[str, Any] | None = None,
    ) -> "Flake":
        """Return a new Flake with only the element changed. The position, arrangement, coordinate system,
        and lineage remain unchanged.
        """

        atoms, metadata = replace_symbols(
            self._atoms, symbols, self.metadata, metadata_update
        )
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
