"""Common functionality to identify ASE atomic arrangements using exact checksums for
reproducibility.

Three distinct notions of equivalence
-------------------------------------
| Tool | Question | Method |
|---|---|---|
| :func:`atoms_fingerprint` (this module) | Are the bytes identical? | SHA-256 checksum |
| :func:`arcas.structures.surfaces_equivalent` | Are the surfaces physically equivalent? | Canonicalization and atom matching |
| :mod:`arcas.adsorption.deduplication` | Are the adsorption geometries similar? | SOAP similarity |

This module is the first one. Different values are obtained even when only one atom order
changes. To check whether two structures are equivalent, this should not be used; instead, use
:func:`~arcas.structures.surfaces_equivalent`.
"""

from __future__ import annotations

import hashlib

import numpy as np
from ase import Atoms


def _update_array(digest: "hashlib._Hash", name: str, values: np.ndarray) -> None:
    """Append the array name, dtype, shape, and value in that order to the SHA-256 input."""

    array = np.asarray(values)
    digest.update(name.encode("utf-8"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.dtype.kind in {"O", "U", "S"}:
        # The tobytes() of an object array may include memory addresses, so directly inserting
        # string values and lengths ensures the same checksum regardless of the processing
        # environment.
        for value in array.reshape(-1):
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="little", signed=False))
            digest.update(encoded)
    else:
        digest.update(np.ascontiguousarray(array).tobytes())


def atoms_fingerprint(atoms: Atoms) -> str:
    """Return the SHA-256 of the ASE cell/PBC/atomic arrangement affecting structure reconstruction.

    This checksum is not a human-readable structure ID; it is internal integrity information
    used to verify that the parent slab and adsorbate provided by the user when reading the
    manifest exactly match the original objects at creation time.
    """

    if not isinstance(atoms, Atoms):
        raise TypeError("atoms must be ase.Atoms")
    digest = hashlib.sha256()
    _update_array(digest, "cell", np.asarray(atoms.cell.array))
    _update_array(digest, "pbc", np.asarray(atoms.pbc, dtype=bool))
    for name in sorted(atoms.arrays):
        _update_array(digest, name, atoms.arrays[name])
    return digest.hexdigest()
