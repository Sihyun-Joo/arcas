"""Contract checks applied commonly across all structural stages.

This module checks whether a given structure satisfies predefined invariant conditions without
modifying or creating a new structure; if conditions are violated, it raises a ``ValueError``
explaining which constraint has been broken.

Adsorption configuration-specific checks (clearance, adsorbate periodic image, provenance
reconstruction) are separately defined in :mod:`arcas.adsorption.adsorption_validation`. The two
modules have different names and scopes and do not overlap in functionality.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms


def assert_canonical_slab_unit(
    atoms: Atoms,
    *,
    tolerance_A: float | None = None,
    validation_config: "StructureValidationConfig | None" = None,
) -> None:
    """Validate whether the ASE structure satisfies the SlabUnit canonical rules.

    Parameters
    ----------
    atoms
        Atoms to be checked in ASE.
    tolerance_A
        Small numerical tolerance allowed when comparing coordinates and cell. Units are Å; if
        None, uses YAML's `canonical_frame_tolerance_A`. This value is not the tolerance for
        merging termination atoms.
    validation_config
        Reads the :class:`StructureValidationConfig` once at startup.

    Checks
    ------
    - whether a is in the positive x direction or not
    - Whether b lies in the xy plane
    - Whether ``a_x``, ``b_y``, ``c_z`` are positive
    - Whether PBC is [True, True, False]
    - The topmost atom is below the ceiling z=c_z, and the empty space above it is within
      max_top_gap_fraction of c_z.

    Why the top boundary need not lie exactly at ``z=c_z`` (revised 2026-08-08)
    ---------------------------------------------------------------------------
    Previous agreements required the topmost atom to exactly reach the ceiling, a condition
    derived from the assumption of cutting across an atomic layer. The ``mid_gap``
    (:mod:`arcas.structures.termination_strategies`) strategy, which cuts midway between two
    layers, places the top atom halfway below the ceiling, thus failing the criterion—requiring
    at least 0.005 Å, while the tolerance is only 1e-8 Å.

    Cutting at the focus means the empty space above the ceiling is always half of the gap, and
    since the gap is at most ``c_z``, the empty space cannot exceed ``c_z/2``. This establishes
    the new upper bound. It remains a contractual violation for atoms to protrude above the
    ceiling.

    Returns
    -------
    Returns nothing if no error occurs; raises a ``ValueError`` if a violation occurs.
    """

    # Since tolerance_A is read during ceiling margin setup, passing it directly is
    # unnecessary—config is still required.
    if validation_config is None:
        from arcas.structures.structure_config import StructureValidationConfig

        validation_config = StructureValidationConfig.from_yaml()
    if tolerance_A is None:
        tolerance_A = validation_config.canonical_frame_tolerance_A
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if abs(cell[0, 1]) > tolerance_A or abs(cell[0, 2]) > tolerance_A:
        raise ValueError("slab-unit a vector must point along +x")
    if abs(cell[1, 2]) > tolerance_A:
        raise ValueError("slab-unit b vector must lie in the xy plane")
    if cell[0, 0] <= 0.0 or cell[1, 1] <= 0.0 or cell[2, 2] <= 0.0:
        raise ValueError("canonical cell requires a_x > 0, b_y > 0, and c_z > 0")
    if not np.array_equal(np.asarray(atoms.pbc, dtype=bool), [True, True, False]):
        raise ValueError("a slab unit must have PBC=[True, True, False]")
    top_gap = float(cell[2, 2]) - float(atoms.positions[:, 2].max())
    if top_gap < -tolerance_A:
        raise ValueError("no slab-unit atom may sit above the ceiling z=c_z")
    if (
        top_gap
        > validation_config.max_top_gap_fraction * float(cell[2, 2]) + tolerance_A
    ):
        raise ValueError(
            "the empty space above the top slab-unit atom exceeds "
            f"{validation_config.max_top_gap_fraction:.2f} x c_z"
        )


if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureValidationConfig
