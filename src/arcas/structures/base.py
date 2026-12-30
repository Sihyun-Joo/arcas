"""Basic functionalities commonly used by all atomic structure objects in ARCAS."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from ase import Atoms
from ase.io import write


# Element substitution common helper
def composition_of(symbols) -> dict[str, int]:
    """Return a count per element (plain ``str`` key, alphabetical order)."""

    unique, counts = np.unique(np.asarray(symbols, dtype=str), return_counts=True)
    return {str(s): int(c) for s, c in zip(unique, counts, strict=True)}


def replace_symbols(
    atoms: Atoms, symbols, metadata: Mapping[str, Any], update: Mapping[str, Any] | None
) -> tuple[Atoms, dict]:
    """Return a new ``Atoms`` object with elements changed and metadata recalculated from the updated
    ``composition`` (using the ``with_symbols`` helper).

    Parameters
    ----------
    atoms
        Original atom (copied here).
    symbols
        Atomic symbols in element order.
    metadata, update
        Original metadata and items to override on top of it (may be None).

    Returns
    -------
    Returns (new Atoms, new metadata dict). The positions, atomic array, and cell remain
    unchanged. If a 'composition' exists in the metadata, it is recomputed.

    Raises
    ------
    If the length of ``symbols`` is different from the number of atoms, a ``ValueError`` is
    raised.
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
    """A safe wrapper class for ASE Atoms in ARCAS atomic structure foundation.

    The input ``Atoms`` are copied internally. Thus, the original ``Atoms`` passed by the user
    remain unchanged. To use the structure from external ASE code, call :meth:`to_atoms`.
    """

    structure_type = "atomic_structure"

    def __init__(
        self,
        atoms: Atoms,
        *,
        structure_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a common atomic structure object.

        Parameters
        ----------
        atoms
            ASE ``Atoms`` object to be saved. A copy is stored internally.
        structure_id
            The ID of the structure. None can be used if the ID has not been determined yet.
        metadata
            Additional information to store alongside the structure. Examples: Miller index,
            parent ID, generation rule.

        Raises
        ------
        An error occurs if ``atoms`` is not an ASE ``Atoms`` object or if it contains no atoms.
        """

        if not isinstance(atoms, Atoms):
            raise TypeError(f"atoms must be ase.Atoms, got {type(atoms).__name__}")
        if len(atoms) == 0:
            raise ValueError("an ARCAS structure cannot be empty")

        self._atoms = atoms.copy()
        self.structure_id = structure_id
        self.metadata = MappingProxyType(dict(metadata or {}))

    def __len__(self) -> int:
        """Return the total number of atoms present in the structure."""

        return len(self._atoms)

    @property
    def natoms(self) -> int:
        """Return the total number of atoms in the structure. It is equal to ``len(structure)``."""

        return len(self)

    def to_atoms(self, *, copy: bool = True) -> Atoms:
        """Return the ARCAS structure as ASE Atoms.

        Parameters
        ----------
        copy
            If ``True``, returns a safe copy; this is the default and recommended value for
            general users. If ``False``, returns the internal object itself, so modifying it
            will also modify the ARCAS object.

        Returns
        -------
        ASE Atoms object.
        """

        return self._atoms.copy() if copy else self._atoms

    def validate(self) -> None:
        """Check whether the structure satisfies the minimum common conditions.

        Behavior
        --------
        Checks whether atoms exist and whether the cell is 3D; if no issues are found, it
        returns nothing; otherwise, a ValueError is raised.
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
        """Save the structure in VASP 5 format.

        Parameters
        ----------
        path
            Path to save. If no extension is provided, automatically appends ``.vasp``.
        direct
            If True, uses fractional coordinates (Direct); if False, uses Cartesian coordinates.
            The default is True.
        sort
            If True, only the output copy is sorted such that same elements gather in one block;
            the default is True. The atomic order and atom_uid in internal ARCAS/ASE objects
            remain unchanged.

        Returns
        -------
        The actual stored file's :class:`Path`.

        Notes
        -----
        The parent directory is not created automatically. This policy avoids silently creating
        invalid paths.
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
        """Compute the atomic index order to be used in VASP output.

        Behavior
        --------
        Groups element symbols in alphabetical order, preserving the original atomic order
        within each element. For example, given an internal order of ``O, Cu, O, Cu``, the
        returned values are ``(1, 3, 0, 2)``, and the POSCAR is recorded in the order ``Cu, Cu,
        O, O``.

        Returns
        -------
        A tuple listing the internal atom indices in POSCAR order. The simulation storage
        hierarchy must record both this value and its reverse order in run metadata to
        accurately reassociate VASP forces with the original atom UID.

        Notes
        -----
        This method does not modify the structure. The explicit specification of order here,
        rather than relying on ASE's general ``sort=True``, ensures stable preservation of order
        even within the same element.
        """

        symbols = np.asarray(self._atoms.get_chemical_symbols(), dtype=object)
        return tuple(
            sorted(range(len(symbols)), key=lambda index: (symbols[index], index))
        )

    def to_vasp(
        self,
        path: str | Path,
        *,
        direct: bool = True,
        sort: bool = True,
    ) -> Path:
        """Save the structure to a VASP file.

        A concise alias with the same functionality as :meth:`write_vasp`, having identical
        input and output values.
        """

        return self.write_vasp(path, direct=direct, sort=sort)
