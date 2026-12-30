"""Rules for generating human-readable structure IDs and atom UIDS."""

from __future__ import annotations

import math
from functools import reduce
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def normalize_miller(miller: tuple[int, int, int]) -> tuple[int, int, int]:
    """Normalize the Miller index to the shortest integer ratio with standard sign convention.

    Parameters
    ----------
    miller
        Three integers in the form of (h, k, l).

    Behavior
    --------
    Divide by the greatest common divisor of three components and make the first non-zero
    component positive. For example, (2, 2, 0) becomes (1, 1, 0), and (-1, 0, 1) becomes (1, 0,
    -1).

    Returns
    -------
    Normalized Miller index tuple.

    Raises
    ------
    (0, 0, 0) cannot define a facet and raises a ValueError.
    """

    if len(miller) != 3:
        raise ValueError("miller must contain exactly three integers")
    values = tuple(int(value) for value in miller)
    if not any(values):
        raise ValueError("miller=(0, 0, 0) does not define a surface")

    divisor = reduce(math.gcd, (abs(value) for value in values))
    reduced = tuple(value // divisor for value in values)
    first_nonzero = next(value for value in reduced if value != 0)
    if first_nonzero < 0:
        reduced = tuple(-value for value in reduced)
    return reduced


def miller_token(miller: tuple[int, int, int]) -> str:
    """Return the normalized Miller index in the form ``h1k0l-1``.

    Use when inserting into an ID string like ``surface_id``/``oriented_bulk_id``. Do not use
    parentheses or commas to ensure safety in paths and filenames.
    """

    h, k, ell = normalize_miller(miller)
    return f"h{h}k{k}l{ell}"


def miller_text(miller: tuple[int, int, int]) -> str:
    """Return the normalized Miller index in (1,0,-1) form.

    Legacy format of the ``miller`` column in ``gamma_all.parquet`` or ``bulk_wulff.parquet``.
    The storage columns use this format, while the ID string uses :func:`miller_token`.
    """

    h, k, ell = normalize_miller(miller)
    return f"({h},{k},{ell})"


def make_oriented_bulk_id(
    bulk_id: str | None,
    miller: tuple[int, int, int],
) -> str:
    """Create an OrientedBulk ID in the format ``{bulk_id}_{hkl}``.

    Abort with an error if no ``bulk_id`` is provided, as it is necessary to specify the source.
    """

    if not bulk_id:
        raise ValueError("bulk_id is required when assigning oriented_bulk_id")
    return f"{bulk_id}_{miller_token(miller)}"


def make_surface_id(
    bulk_id: str | None,
    miller: tuple[int, int, int],
    t_idx: int,
    *,
    token: str = "t",
) -> str:
    """Create ``{bulk_id}_{hkl}_{token}{t_idx}`` surface ID.

    Purpose of ``token``
    --------------------
    The legacy DB's ``t1``/``t2`` denotes "the nth choice among the two selected for that
    facet," and these surface_id values are already embedded throughout the training data,
    labels, and documentation. Reassigning ``t1`` to a new termination defined by a focused cut
    would result in the same string carrying two distinct meanings.

    Therefore, the new notation uses ``c`` (center cut) to avoid confusion with ``m`` (Miller).
    """

    if not bulk_id:
        raise ValueError("bulk_id is required when assigning surface_id")
    if t_idx < 1:
        raise ValueError("t_idx must start at 1")
    if not token or not token.isalpha():
        raise ValueError("surface_id token must be a non-empty alphabetic string")
    return f"{bulk_id}_{miller_token(miller)}_{token}{t_idx}"


def stable_atom_order(
    atoms: Atoms,
    *,
    config: "IdentityConfig | None" = None,
) -> tuple[int, ...]:
    """Compute a deterministic atomic arrangement from an element and wrapped fractional coordinates.

    This function does not reorder actual ``Atoms``. It should only be used when assigning
    stable UID serials.
    """

    if config is None:
        from arcas.structures.structure_config import IdentityConfig

        config = IdentityConfig.from_yaml()
    fractional = atoms.get_scaled_positions(wrap=True)
    numbers = atoms.numbers
    return tuple(
        sorted(
            range(len(atoms)),
            key=lambda index: (
                int(numbers[index]),
                round(float(fractional[index, 0]), config.atom_order_decimals),
                round(float(fractional[index, 1]), config.atom_order_decimals),
                round(float(fractional[index, 2]), config.atom_order_decimals),
                index,
            ),
        )
    )


def with_atom_uids(
    atoms: Atoms,
    namespace: str,
    *,
    config: "IdentityConfig | None" = None,
) -> Atoms:
    """Return a copy of the ASE atom array with the same atomic order, appended with the atom_uid.

    UIDs have the form ``{namespace}:a000001``. The function :func:`stable_atom_order` assigns
    the numbers. Store each UID at its original atom index.
    """

    if not namespace:
        raise ValueError("a non-empty namespace is required for persistent atom UIDs")
    if config is None:
        from arcas.structures.structure_config import IdentityConfig

        config = IdentityConfig.from_yaml()
    output = atoms.copy()
    serial_width = max(config.atom_uid_serial_width, len(str(len(output))))
    uid_width = len(namespace) + len(":a") + serial_width
    atom_uids = np.empty(len(output), dtype=f"U{uid_width}")
    for serial, atom_index in enumerate(
        stable_atom_order(output, config=config),
        start=1,
    ):
        serial_token = str(serial).zfill(config.atom_uid_serial_width)
        atom_uids[atom_index] = f"{namespace}:a{serial_token}"

    if "atom_uid" in output.arrays:
        del output.arrays["atom_uid"]
    output.new_array("atom_uid", atom_uids)
    return output


if TYPE_CHECKING:
    from arcas.structures.structure_config import IdentityConfig
