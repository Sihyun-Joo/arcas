"""Reverse structure transformation and round-trip verification.

The :mod:`arcas.structures.builders` module handles forward transformation (SlabUnit → Slab),
and this module is responsible for the reverse direction and ensuring that "forward
transformation followed by exact reapplication" is accurately reversible.

Notes
-----
To recover a parent structure, look up the original using the ``parent_structure_id`` stored in
its provenance. This avoids reconstructing the parent from geometry.
"""

from __future__ import annotations

import math

from arcas.structures.builders import (
    adsorption_repeat,
    build_slab,
    gamma_repeat,
)
from arcas.structures.equivalence import SurfaceEquivalence, surfaces_equivalent
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import SlabBuildConfig


def reduce_slab_to_slab_unit(
    slab: Slab,
    parent: SlabUnit,
    *,
    config: SlabBuildConfig | None = None,
) -> SlabUnit:
    """Revert slab generation transformation to recover slab unit coordinates.

    Parameters
    ----------
    slab
        Slab created by ``build_slab`` for adsorption or gamma :class:`Slab`.
    parent
        Original parent: :class:`SlabUnit`. Serves as a reference for verifying and restoring
        the number of atoms, slab unit cell, and metadata.
    config
        Same settings used when creating the slab. Uses parent's settings if None.

    Behavior
    --------
    After verifying that the stored repeat matches the recalculated value from the settings, cut
    out only the first ``n_slab_unit`` atoms of the repeated slab and restore its top surface to
    ``z = c_z``.

    Returns
    -------
    A new :class:`SlabUnit` obtained by applying the inverse of a geometric transformation.
    """

    structure_cfg = parent.structure_config
    cfg = config or structure_cfg.slab
    validation_cfg = structure_cfg.validation
    slab_atoms = slab.to_atoms(copy=False)
    parent_atoms = parent.to_atoms(copy=False)
    expected_repeat = (
        adsorption_repeat(parent_atoms, cfg, validation_config=validation_cfg)
        if slab.purpose is SlabPurpose.ADSORPTION
        else gamma_repeat(parent_atoms, cfg, validation_config=validation_cfg)
    )
    if slab.repeat != expected_repeat:
        raise ValueError(
            f"stored repeat {slab.repeat} does not match expected {expected_repeat}"
        )

    n_total = math.prod(expected_repeat)
    if len(slab_atoms) % n_total:
        raise ValueError(
            f"slab atom count {len(slab_atoms)} is not divisible by repeat product {n_total}"
        )
    n_slab_unit = len(slab_atoms) // n_total
    if n_slab_unit != len(parent_atoms):
        raise ValueError(
            f"recovered slab-unit atom count {n_slab_unit} does not match parent {len(parent_atoms)}"
        )

    positions = slab_atoms.positions[:n_slab_unit].copy()
    slab_unit_cell = parent_atoms.cell.array.copy()
    dz = float(positions[:, 2].max()) - float(slab_unit_cell[2, 2])
    positions[:, 2] -= dz

    recovered = parent_atoms.copy()
    recovered.set_cell(slab_unit_cell, scale_atoms=False)
    recovered.set_positions(positions)
    recovered.set_pbc([True, True, False])

    return SlabUnit(
        recovered,
        surface_id=parent.surface_id,
        bulk_id=parent.bulk_id,
        oriented_bulk_id=parent.oriented_bulk_id,
        miller=parent.miller,
        t_idx=parent.t_idx,
        shift=parent.shift,
        metadata=parent.metadata,
        structure_config=structure_cfg,
    )


def round_trip_equivalence(
    slab_unit: SlabUnit,
    purpose: SlabPurpose | str = SlabPurpose.ADSORPTION,
    config: SlabBuildConfig | None = None,
) -> SurfaceEquivalence:
    """Determine whether a SlabUnit round-trip restores the original Slab.

    Parameters
    ----------
    slab_unit
        A :class:`SlabUnit` to be used for round-trip verification.
    purpose
        'adsorption' or 'gamma'. Default is 'adsorption'.
    config
        Slab generation settings. Uses default values if None.

    Returns
    -------
    :class:`~arcas.structures.equivalence.SurfaceEquivalence`. If the back-and-forth is perfect,
    ``identical`` is True; otherwise, ``reason`` indicates where the discrepancy occurs.

    Why :mod:`arcas.structures.equivalence` performs the comparison
    ---------------------------------------------------------------
    Previously, this function subtracted the coordinate array element-wise by component and
    returned ``max(abs(Δ))``. Two drawbacks existed.

    1. Large errors were reported even if the atomic order changed by one atom, despite the
       configuration being perfectly recoverable.
    2. Because we didn't know the in-plane periodicity, we regarded the atom bent to the
       opposite cell side as being "misplaced by the cell length".

    surfaces_equivalent handles both and further explains why they differ.
    """

    slab = build_slab(
        slab_unit,
        purpose=purpose,
        config=config,
        tag_surface=False,
    )
    recovered = reduce_slab_to_slab_unit(slab, slab_unit, config=config)
    return surfaces_equivalent(slab_unit, recovered)


def round_trip_error(
    slab_unit: SlabUnit,
    purpose: SlabPurpose | str = SlabPurpose.ADSORPTION,
    config: SlabBuildConfig | None = None,
) -> float:
    """Return the round-trip error as a single number (Å). Detailed diagnosis is available in
    :func:`round_trip_equivalence`.

    Returns
    -------
    The larger of the atomic displacement error and cell error. Closer to 0 indicates more
    accurately restored.
    """

    result = round_trip_equivalence(slab_unit, purpose, config)
    return max(result.mapping_error_A, result.full_cell_error_A)
