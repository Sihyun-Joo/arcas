"""Build a slab by repeating a slab unit in the surface plane and along its normal.

The canonicalization and validation modules define the coordinate convention
and structural invariants. See ``transforms`` for inverse operations.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import (
    SlabBuildConfig,
    StructureValidationConfig,
    SurfaceTaggingConfig,
)
from arcas.structures.structure_validation import assert_canonical_slab_unit
from arcas.structures.tagging import tag_surface_atoms


def adsorption_repeat(
    atoms: Atoms,
    config: SlabBuildConfig | None = None,
    *,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[int, int, int]:
    """Compute the number of repetitions needed for an adsorption slab `(nx, ny, nz)`.

    Parameters
    ----------
    atoms
        Standardized SlabUnit as ASE ``Atoms``.
    config
        Minimum a/b length and slab thickness. Use default settings if None.

    Calculation
    -----------
    - ``nx = ceil(min_ab_A / |a|)``
    - ``ny = ceil(min_ab_A / |b|)``
    - ``nz = ceil(min_thickness_A / c_z)``

    z repetition uses the height in the normal direction, `c_z`, rather than `|c|`. This
    difference is important when the cell is tilted.

    Returns
    -------
    Three positive integers ``(nx, ny, nz)``.
    """

    cfg = config or SlabBuildConfig.from_yaml()
    if validation_config is None:
        validation_config = StructureValidationConfig.from_yaml()
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    a_len = float(np.linalg.norm(cell[0]))
    b_len = float(np.linalg.norm(cell[1]))
    c_height = abs(float(cell[2, 2]))
    if min(a_len, b_len, c_height) <= validation_config.zero_length_A:
        raise ValueError("degenerate slab-unit cell")

    return (
        max(1, int(math.ceil(cfg.min_ab_A / a_len))),
        max(1, int(math.ceil(cfg.min_ab_A / b_len))),
        max(1, int(math.ceil(cfg.min_thickness_A / c_height))),
    )


def gamma_repeat(
    atoms: Atoms,
    config: SlabBuildConfig | None = None,
    *,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[int, int, int]:
    """Compute the number of repetitions needed for a gamma slab `(1, 1, nz)`.

    Parameters
    ----------
    atoms
        Standardized SlabUnit as ASE ``Atoms``.
    config
        Minimum slab thickness. Uses default setting if None.

    Behavior
    --------
    Calculates thickness using the same surface-normal Cartesian height ``c_z`` as adsorption,
    differing only in the absence of periodicity along a/b directions.

    Why the thickness uses ``c_z`` instead of ``|c|`` (2026-08-06)
    --------------------------------------------------------------
    The legacy `slab_gamma_v4.db` used the length `|c|` of the slab unit cell c-vector. However,
    the actual slab thickness is the height `c_z` along the surface normal direction, and when
    the cell is tilted, `|c| > c_z`, so using `|c|` to define the repetition leads to a slab
    that is thinner than the target `min_thickness_A`. The user has decided to adopt a
    physically correct `c_z`-based thickness.

    Therefore, the ARCAS gamma slab is intentionally different from `slab_gamma_v4.db`. In a
    previous CPU audit, 12.5% (376 out of 3,000 samples) produced different repeat counts in
    `|c|` and `c_z`, leading to structural differences in atom count and gamma value compared to
    the legacy values. When comparing to legacy values, this difference must be considered
    first; byte compatibility is not a goal.

    Returns
    -------
    A tuple of three integers with shape (1, 1, nz).
    """

    cfg = config or SlabBuildConfig.from_yaml()
    if validation_config is None:
        validation_config = StructureValidationConfig.from_yaml()
    # legacy was |c| = norm(cell[2]); it is now replaced with the actual thickness, the normal
    # height c_z.
    c_height = abs(float(np.asarray(atoms.cell.array)[2, 2]))
    if c_height <= validation_config.zero_length_A:
        raise ValueError("degenerate slab-unit c vector")
    nz = max(1, int(math.ceil(cfg.min_thickness_A / c_height)))
    return (1, 1, nz)


def build_slab(
    slab_unit: SlabUnit,
    *,
    purpose: SlabPurpose | str,
    config: SlabBuildConfig | None = None,
    tagging_config: SurfaceTaggingConfig | None = None,
    tag_surface: bool = True,
    structure_config: "StructureConfig | None" = None,
) -> Slab:
    """Build a slab from a canonical slab unit.

    Parameters
    ----------
    slab_unit
        A :class:`SlabUnit` applying tiling and vacuum.
    purpose
        Specifies the slab purpose as either ``adsorption`` or ``gamma``. Can be given as a
        :func:`SlabPurpose` enum or string.
    config
        Minimum xy size, minimum thickness, and vacuum setting. Use default values if None.
    tagging_config
        Height rules and top/bottom tagging settings based on purpose for existing DB.
    tag_surface
        If True, assigns tag 0/1 immediately after slab generation. Use False only for internal
        purposes where the tag is unnecessary, such as mathematical self-validation.

    Behavior
    --------
    Adsorption repeats x/y/z, and gamma repeats only z; after both purposes complete, the c
    vector is set to a pure +z direction, and half of the total z-vacuum is added to both sides.

    Returns
    -------
    A new :class:`Slab` object. The input SlabUnit remains unchanged.
    """

    structure_cfg = structure_config or slab_unit.structure_config
    cfg = config or structure_cfg.slab
    tagging_cfg = tagging_config or structure_cfg.surface_tagging
    validation_cfg = structure_cfg.validation
    slab_purpose = SlabPurpose(purpose)
    term = slab_unit.to_atoms()
    assert_canonical_slab_unit(term, validation_config=validation_cfg)

    if slab_purpose is SlabPurpose.ADSORPTION:
        repeat = adsorption_repeat(
            term,
            cfg,
            validation_config=validation_cfg,
        )
        # Perform xy and z repetitions in two steps to preserve the atom block order in the
        # latest adsorption configuration. Performing repetition in one step may result in the
        # same surface but with a different atom index sequence.
        output = term.repeat((repeat[0], repeat[1], 1))
        if repeat[2] > 1:
            output = output.repeat((1, 1, repeat[2]))
    else:
        repeat = gamma_repeat(
            term,
            cfg,
            validation_config=validation_cfg,
        )
        output = term.repeat(repeat)

    z = output.positions[:, 2]
    cell = output.cell.array.copy()
    cell[2] = [0.0, 0.0, float(z.max() - z.min()) + cfg.vacuum_A]
    output.set_cell(cell, scale_atoms=False)
    output.center(axis=2)

    output.set_pbc(True)
    tagging_metadata: dict[str, object]
    if tag_surface:
        output, tagging_metadata = tag_surface_atoms(
            output,
            purpose=slab_purpose.value,
            config=tagging_cfg,
        )
    else:
        tagging_metadata = {"surface_tagging_applied": "not_requested"}
    output.info.update(
        {
            "structure_type": "slab",
            "slab_purpose": slab_purpose.value,
            "parent_structure_id": slab_unit.surface_id,
            "repeat": repeat,
            "vacuum_A": cfg.vacuum_A,
            **tagging_metadata,
        }
    )

    return Slab(
        output,
        purpose=slab_purpose,
        surface_id=slab_unit.surface_id,
        parent_structure_id=slab_unit.surface_id,
        repeat=repeat,
        vacuum_A=cfg.vacuum_A,
        metadata={
            "bulk_id": slab_unit.bulk_id,
            "oriented_bulk_id": slab_unit.oriented_bulk_id,
            "miller": slab_unit.miller,
            "t_idx": slab_unit.t_idx,
            "shift": slab_unit.shift,
            **tagging_metadata,
        },
        structure_config=structure_cfg,
    )


if TYPE_CHECKING:
    from arcas.structures.structure_config import StructureConfig
