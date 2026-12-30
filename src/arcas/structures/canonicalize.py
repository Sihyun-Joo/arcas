"""Pure transformation converting structure to ARCAS canonical coordinates.

This module handles only "how to fix the coordinate system". Forward transformations such as
iteration counting or slab generation are in :mod:`arcas.structures.builders`, contractual
checks are in :mod:`arcas.structures.structure_validation`, and inverse transformations and
round-trip verification are in :mod:`arcas.structures.transforms`.

ARCAS uses the following canonical surface frame.

```text
a   → +x direction
b   → xy plane (b_y > 0)
a×b → +z direction (surface normal)
c_z > 0
```

This module always returns a new object and does not modify any existing structure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def canonical_surface_frame_rotation(
    cell: np.ndarray,
    *,
    validation_config: "StructureValidationConfig | None" = None,
) -> np.ndarray:
    """Compute a rotation matrix that transforms an arbitrary surface cell into the ARCAS standard
    direction.

    Parameters
    ----------
    cell
        3x3 cell matrix. Each row corresponds to the a, b, c vectors.
    validation_config
        Numerical threshold to reject vectors of nearly zero length. If ``None``, defaults to
        reading from YAML.

    Behavior
    --------
    Rotates vector a in the +x direction and vector a × b in the +z direction such that b lies
    in the xy plane; this is a pure rotation that preserves length and angles.

    Returns
    -------
    A rotation matrix with shape (3, 3).

    Raises
    ------
    An error occurs if the cell shape is invalid or if a/b cannot form a surface plane.
    """

    if validation_config is None:
        from arcas.structures.structure_config import StructureValidationConfig

        validation_config = StructureValidationConfig.from_yaml()
    matrix = np.asarray(cell, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), got {matrix.shape}")

    a = matrix[0]
    normal = np.cross(matrix[0], matrix[1])
    a_norm = float(np.linalg.norm(a))
    normal_norm = float(np.linalg.norm(normal))
    if (
        a_norm < validation_config.zero_length_A
        or normal_norm < validation_config.zero_length_A
    ):
        raise ValueError("degenerate surface cell")

    e_x = a / a_norm
    e_z = normal / normal_norm
    e_y = np.cross(e_z, e_x)
    e_y /= float(np.linalg.norm(e_y))
    return np.stack([e_x, e_y, e_z], axis=0)


def rotate_atoms(atoms: Atoms, rotation: np.ndarray) -> Atoms:
    """Rotate both atomic coordinates and cell by the same rotation matrix.

    Parameters
    ----------
    atoms
        ASE Atoms to be rotated.
    rotation
        3x3 rotation matrix obtained from ``canonical_surface_frame_rotation``.

    Returns
    -------
    Rotated new ASE Atoms. The input atoms are not modified.
    """

    rotated = atoms.copy()
    rotated.set_cell((rotation @ rotated.cell.array.T).T)
    rotated.set_positions((rotation @ rotated.positions.T).T)
    return rotated


def canonicalize_slab_unit(
    atoms: Atoms,
    *,
    align_top: bool = True,
    validation_config: "StructureValidationConfig | None" = None,
) -> Atoms:
    """Convert a slab unit in an arbitrary direction to ARCAS canonical coordinates.

    Parameters
    ----------
    atoms
        ASE ``Atoms`` with unnormalized direction.
    align_top
        If True, the entire structure is translated parallelly so that the Cartesian
        z-coordinate of the topmost atom becomes c_z. The default is True. If False, only
        rotation occurs.
    validation_config
        Numerical reference passed directly to ``canonical_surface_frame_rotation``.

    Behavior
    --------
    Orient a along +x, b in the xy plane, and the surface normal along +z, ensuring c_z > 0.
    Finally, set PBC to [True, True, False].

    Returns
    -------
    A standardized new ASE :class:`Atoms`. The input structure remains unchanged.
    """

    output = rotate_atoms(
        atoms,
        canonical_surface_frame_rotation(
            atoms.cell.array,
            validation_config=validation_config,
        ),
    )
    if float(output.cell.array[2, 2]) < 0.0:
        cell = output.cell.array.copy()
        cell[2] *= -1.0
        output.set_cell(cell, scale_atoms=False)
    if align_top:
        z = output.positions[:, 2]
        output.positions[:, 2] += float(output.cell.array[2, 2]) - float(z.max())
    output.set_pbc([True, True, False])
    return output


def canonicalize_periodic_c_origin(
    atoms: Atoms,
    *,
    decimals: int | None = None,
    config: "OrientationConfig | None" = None,
) -> tuple[Atoms, float]:
    """Determine the origin of a periodic structure deterministically by parallel translation.

    Parameters
    ----------
    atoms
        ASE ``Atoms`` with periodicity in the c-direction.
    decimals
        The number of decimal places to round the candidate fractional c value. If None, uses
        the value of `c_origin_decimals` in YAML.
    config
        Reads a :class:`OrientationConfig` once at startup.

    Behavior
    --------
    Each atom's wrapped fractional c is used as a candidate origin. For each candidate, the
    relative fractional coordinates signature of all atoms is constructed, and the one with the
    lexicographically smallest signature is selected. The input atom array order is not changed.

    Returns
    -------
    Tuple of (normalized new Atoms, fractional c shift applied)
    """

    if config is None:
        from arcas.structures.structure_config import OrientationConfig

        config = OrientationConfig.from_yaml()
    resolved_decimals = config.c_origin_decimals if decimals is None else int(decimals)
    output = atoms.copy()
    fractional = output.get_scaled_positions(wrap=True)
    candidates = sorted(
        {round(float(value), resolved_decimals) for value in fractional[:, 2]}
    )
    if not candidates:
        raise ValueError("cannot canonicalize the origin of an empty structure")

    best_signature: tuple | None = None
    best_shift = 0.0
    numbers = output.numbers
    for shift in candidates:
        shifted_c = np.mod(fractional[:, 2] - shift, 1.0)
        endpoint_tolerance = 10 ** (-resolved_decimals)
        shifted_c[np.isclose(shifted_c, 1.0, atol=endpoint_tolerance, rtol=0.0)] = 0.0
        signature = tuple(
            sorted(
                (
                    int(numbers[index]),
                    round(float(fractional[index, 0]), resolved_decimals),
                    round(float(fractional[index, 1]), resolved_decimals),
                    round(float(shifted_c[index]), resolved_decimals),
                )
                for index in range(len(output))
            )
        )
        if best_signature is None or signature < best_signature:
            best_signature = signature
            best_shift = float(shift)

    fractional[:, 2] = np.mod(fractional[:, 2] - best_shift, 1.0)
    fractional[np.isclose(fractional, 1.0, atol=endpoint_tolerance, rtol=0.0)] = 0.0
    output.set_scaled_positions(fractional)
    output.wrap()
    return output, best_shift % 1.0


if TYPE_CHECKING:
    from arcas.structures.structure_config import (
        OrientationConfig,
        StructureValidationConfig,
    )
