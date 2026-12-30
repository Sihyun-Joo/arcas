"""Random element substitution (doping, solid solution). Can accurately match group (layer) ratios."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure


def substitute_random(
    structure: AtomicStructure | Atoms,
    *,
    replace: str,
    by: str,
    fraction: float | None = None,
    count: int | None = None,
    seed: int,
    group_by: str | None = None,
    mask: np.ndarray | None = None,
) -> Any:
    """Replace a random subset of elements with another element.

    Parameters
    ----------
    structure
        Slab, Flake, Particle, Heterostructure (ARCAS structure with symbols) or ASE Atoms.
        Heterostructure maintains its composition even when rotated and reassembled, with
        elemental changes reflected in the constituent components.
    replace, by
        Element to be replaced and new element symbol.
    fraction, count
        Either the ratio (0–1) or the number of atoms to replace among the target atoms.
    seed
        Random seed (reproducibility). The same seed and the same structure yield the same
        configuration.
    group_by
        Name of atomic arrangement (e.g., ``"slice_index"``, ``"layer_index"``,
        ``"component"``). If specified, assigns floor(group_size × ratio) to each group, and
        distributes the remaining atoms one by one starting from the group with the smallest
        index (closest to the surface). If ``None``, selects uniformly across the entire system.
    mask
        Boolean array to narrow down the target (e.g., in Heterostructure where ``component ==
        1``).

    Returns
    -------
    A new structure of the same type as the input. ARCAS structure records this in
    ``metadata['substitutions']``. For ``Atoms``, it is recorded in
    ``atoms.info['substitutions']``.

    Raises
    ------
    Raises a ValueError if no target atom is specified, if the ratio or count is out of range,
    or if the `group_by` array is missing.
    """

    if (fraction is None) == (count is None):
        raise ValueError("give exactly one of fraction or count")
    if fraction is not None and not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    atoms = structure.copy() if isinstance(structure, Atoms) else structure.to_atoms()
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    candidates = symbols == replace
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(atoms),):
            raise ValueError("mask must have one entry per atom")
        candidates &= mask
    pool = np.flatnonzero(candidates)
    if len(pool) == 0:
        raise ValueError(f"no {replace!r} atom to substitute")
    # Rounding is ceiling at 0.5 (does not use bank rounding as in Python's round)
    total = (
        int(np.floor(float(fraction) * len(pool) + 0.5))
        if fraction is not None
        else int(count)
    )
    if not 0 <= total <= len(pool):
        raise ValueError(f"count must be between 0 and {len(pool)}")

    if group_by is None:
        groups = np.zeros(len(atoms), dtype=int)
    elif group_by in atoms.arrays:
        groups = np.asarray(atoms.arrays[group_by], dtype=int)
    else:
        raise ValueError(f"atoms have no {group_by!r} array")
    group_ids = sorted(set(groups[pool].tolist()))
    share = total / len(pool)
    quota = {
        g: int(np.floor(share * np.sum(groups[pool] == g) + 1e-9)) for g in group_ids
    }
    for g in (
        group_ids
    ):  # Remaining count: groups are processed in order of increasing number
        if sum(quota.values()) >= total:
            break
        if quota[g] < np.sum(groups[pool] == g):
            quota[g] += 1
    rng = np.random.default_rng(int(seed))
    chosen = []
    for g in group_ids:
        members = pool[groups[pool] == g]
        chosen.extend(rng.choice(members, quota[g], replace=False).tolist())
    symbols[np.array(chosen, dtype=int)] = by
    atoms.set_chemical_symbols(list(symbols))

    record = {
        "replace": replace,
        "by": by,
        "seed": int(seed),
        "count": int(total),
        "candidates": int(len(pool)),
        "group_by": group_by,
        "per_group": {int(g): int(quota[g]) for g in group_ids},
    }
    if isinstance(structure, Atoms):
        atoms.info["substitutions"] = [*structure.info.get("substitutions", []), record]
        return atoms
    if not hasattr(structure, "with_symbols"):
        raise TypeError(
            f"{type(structure).__name__} does not support substitution; pass structure.to_atoms() instead"
        )
    history = list(structure.metadata.get("substitutions", []))
    return structure.with_symbols(
        atoms.get_chemical_symbols(),
        metadata_update={"substitutions": [*history, record]},
    )
