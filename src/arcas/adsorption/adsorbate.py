"""Independent adsorbate structure object before placement on a slab."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from ase import Atoms


class Adsorbate:
    """Adsorbate structure and bonded atom indices alongside SMILES notation.

    Parameters
    ----------
    atoms
        A single adsorbate ASE :class:`Atoms`. The input object is copied and stored without
        modification.
    binding_indices
        List of adsorbate atom indices that can be placed on surface sites in heuristic packing.
        Not used in random Delaunay COM packing, but explicitly included to allow consistent
        usage with the same adsorbate in heuristic packing as well.
    smiles
        SMILES string identifying the adsorbate. Memory test structures may be None.
    reaction_string
        A string describing the reference reaction. The numerical reference energy is not stored
        in this object.
    adsorbate_id
        Integer ID of the asset DB. Structures directly created outside the DB can use None.

    Notes
    -----
    The reference energy is read only from the reference set associated with
    ``CalculationMethod``. The ``Adsorbate`` class intentionally does not include ``E_ref`` or
    ``E_adsorbate`` fields.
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
        """Return the number of adsorbate atoms."""

        return len(self._atoms)

    def to_atoms(self, *, copy: bool = True) -> Atoms:
        """Return the adsorbate as ASE Atoms.

        By default, ``copy=True``, so the original Adsorbate is not modified even if the return
        structure is changed. ``copy=False`` should only be used within internal performance
        paths.
        """

        return self._atoms.copy() if copy else self._atoms

    def __repr__(self) -> str:
        """Return a short confirmation string including formula and SMILES."""

        formula = self._atoms.get_chemical_formula()
        suffix = "" if self.smiles is None else f", smiles={self.smiles!r}"
        return f"Adsorbate({formula!r}{suffix})"
