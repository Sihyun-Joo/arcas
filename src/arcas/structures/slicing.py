"""A function that divides a SlabUnit into "periodic slice" units.

The c parameter in ARCAS OrientedBulk corresponds to a lattice vector close to the facet normal,
allowing multiple atomic layers to fit within a single SlabUnit (e.g., 3 layers for fcc(111),
3R-MoS₂, and o-HfO₂(111) trilayer). A periodic slice is the smallest translation within the
SlabUnit that minimizes the out-of-plane component, including centering. Slice boundaries are
defined by lattice translations within the SlabUnit's cut face, so changing the number of slices
does not affect termination or chemical stoichiometry.

Slice k = height (k·t_z, (k+1)·t_z]. Atoms located on the slicing plane (`layer_top`) belong to
the lower slice.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.formula_units import (
    PARENT_UID_ARRAY,
    bonded_components,
    pure_translations,
)
from arcas.structures.inplane_frames import pick_shortest, reduced_basis
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import FlakeConfig

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk

#: Fractional tolerance at slice boundaries. Keep atoms on the cutting plane from entering the
#: next slice.
_SLICE_EPS = 1e-6


def conventional_cell_in_frame(oriented_bulk: "OrientedBulk") -> np.ndarray:
    """Return a (3, 3) matrix transforming conventional bulk coordinates to the OrientedBulk (=
    SlabUnit) coordinate system.

    OrientedBulk creates the work bulk coordinates rotated by ``cartesian_rotation`` and applies
    the same rotation to the conventional cell. Used for specifying [uvw] direction.
    """

    working = oriented_bulk.working_bulk
    if working is None:
        raise ValueError("this OrientedBulk does not keep its working bulk")
    cell = np.asarray(working.to_atoms().cell.array, dtype=float)
    return (np.asarray(oriented_bulk.cartesian_rotation, dtype=float) @ cell.T).T


def _translations(slab_unit: SlabUnit, symprec_A: float) -> np.ndarray:
    """Translate the pure translational slab unit. The space group setting is modified only by the
    length tolerance from the bulk setting of SlabUnit.
    """

    config = replace(slab_unit.structure_config.bulk, symprec_A=float(symprec_A))
    return pure_translations(slab_unit.to_atoms(), config=config)


def periodic_slice_translation(
    slab_unit: SlabUnit, *, symprec_A: float
) -> tuple[np.ndarray, int]:
    """Return the number of slices in a SlabUnit given a periodic slice translation (t, in Å,
    orthogonal coordinates).

    Inputs: ``slab_unit``, tolerance for pure translational length ``symprec_A`` (Å,
    :attr:`FlakeConfig.translation_symprec_A`). Outputs: ``(t (3,), slice count)``. If no pure
    translation exists, t = SlabUnit c, slice count = 1. Error: if SlabUnit height is not an
    integer multiple of t height, raises ``ValueError``.
    """

    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    best = np.array([0.0, 0.0, 1.0])
    for translation in _translations(slab_unit, symprec_A):
        if _SLICE_EPS < translation[2] < best[2] - _SLICE_EPS:
            best = translation.copy()
    count = int(round(1.0 / best[2]))
    if not np.isclose(count * best[2], 1.0, atol=1e-4):
        raise ValueError(
            f"slab unit height is not an integer number of slices ({1.0 / best[2]:.4f})"
        )
    return best @ cell, count


def shortest_inplane_translation(
    slab_unit: SlabUnit, *, symprec_A: float
) -> np.ndarray:
    """Return the shortest in-plane xy (Å) lattice vector of the face-centered grid. If lengths are
    equal, return the one closer to +x (180° periodic).

    Even in bent structures, it specifies the lattice direction rather than atomic pairs, thus
    using the flake-shaped reference direction.
    """

    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    basis = reduced_basis(cell[:2, :2])
    centering = [
        (translation @ cell)[:2]
        for translation in _translations(slab_unit, symprec_A)
        if abs(translation[2]) < _SLICE_EPS
    ]
    # The shortest vector is always present in any small integer combination (plus in-plane
    # centering) of the reduced basis.
    return pick_shortest(
        [
            i * basis[0] + j * basis[1] + extra
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for extra in [np.zeros(2), *centering]
        ]
    )


def lowest_slice(
    slab_unit: SlabUnit, *, symprec_A: float
) -> tuple[np.ndarray, int, np.ndarray]:
    """Return the lowest periodic slice.

    Returns
    -------
    (t, number of slices in a SlabUnit, index of atoms in the lowest slice of SlabUnit)

    Raises
    ------
    Atoms must be within the slab height (unnormalized SlabUnit) or a ValueError is raised if
    the number of atoms varies across slices.
    """

    translation, per_unit = periodic_slice_translation(slab_unit, symprec_A=symprec_A)
    z = slab_unit.to_atoms().positions[:, 2]
    index = slice_index(z, float(translation[2]))
    if index.min() < 0 or index.max() >= per_unit:
        raise ValueError(
            "atoms lie outside the slab unit height; the slab unit is not canonical"
        )
    base = np.flatnonzero(index == 0)
    if len(z) != per_unit * len(base):
        raise ValueError("periodic slices do not contain equal atom counts")
    return translation, per_unit, base


def slice_index(z: np.ndarray, t_z: float) -> np.ndarray:
    """Return the slice number (0-based) containing the z-coordinate (in Å)."""

    return np.ceil(np.asarray(z, dtype=float) / float(t_z) - _SLICE_EPS).astype(int) - 1


def _stack_components(unit: Atoms, copies: int, bond_scale: float) -> int:
    """Return the number of coupled clusters in a slab with z-periodic boundary conditions, stacked
    'copies' times along the c-direction.
    """

    stack = unit.copy()
    stack.pbc = (True, True, False)
    return (
        int(
            bonded_components(stack.repeat((1, 1, copies)), bond_scale=bond_scale).max()
        )
        + 1
    )


def _reject_cut_layers(
    unit: Atoms, thin: Atoms, *, n_slices: int, per_unit: int, bond_scale: float
) -> None:
    """Raise a ValueError if a layer in a surface-parallel layered material is severed such that the
    cut surface is connected by a bond.

    Decision criteria
    -----------------
    Counts the number of combined clusters of slabs stacked 1, 2, or 3 layers thick.

    - The more layers stacked, the larger the aggregate (3 > 1), and the number of additional
      layers added equals (3 − 2).
    - If the surface is not terminated, the three-dimensional bonded crystal or the layer is
      either perpendicular or inclined to the surface; in such cases, any cut does not break
      bonds and thus is not checked (same as for bulk crystals).

    If layers are parallel, the number of layers per slice should be (number of layers / number
    of slices). If the new slab's chunk exceeds this, the cut face has sliced through the layers
    (leaving the sliced layers in two pieces).
    """

    one = _stack_components(unit, 1, bond_scale)
    two = _stack_components(unit, 2, bond_scale)
    three = _stack_components(unit, 3, bond_scale)
    layers_per_unit = three - two
    if three <= one or layers_per_unit <= 0 or layers_per_unit % per_unit:
        return
    expected = n_slices * (layers_per_unit // per_unit)
    found = int(bonded_components(thin, bond_scale=bond_scale).max()) + 1
    if found > expected:
        raise ValueError(
            f"the termination cuts through a bonded layer ({found} bonded pieces, expected {expected} whole layers); "
            "choose the termination that cuts in the vdW gap"
        )


def slice_slab_unit(
    slab_unit: SlabUnit, n_slices: int, *, config: FlakeConfig | None = None
) -> SlabUnit:
    """Create a new SlabUnit with a periodic slice of thickness n_slices and the same termination.

    Used for slab systems. With new c = ``n_slices × t`` (lattice translation), ``build_slab``
    correctly constructs the layered structure.

    Parameters
    ----------
    slab_unit
        A SlabUnit with a specified termination.
    n_slices
        Number of periodic slices (1 or greater).
    config
        :class:`FlakeConfig` (allowed strain tolerance, bond detection scaling factor). If
        ``None``, defaults to ``configs/structures/flake.yaml``.

    Returns
    -------
    New :class:`SlabUnit` (without ``surface_id``, note below).

    Raises
    ------
    ``n_slices < 1``. Cutting through a layer along a bond (e.g., terminating the S–Mo bond in
    3R-MoS₂) would result in an invalid slab configuration.
    Raises ``ValueError``. Checks only for layer-like materials parallel to the surface; does
    not check 3D bonded crystals or layers with stepped facets (:func:`_reject_cut_layers`).

    Notes
    -----
    - Single layers cannot be created for materials like 2H that have two layers per slice (use
      a bulk cell for the unit cell or set `thickness_unit="layer"` for a flake).
    - Since the atom UID lineage has changed, the new SlabUnit does not assign a surface_id. The
      parent retains `metadata['parent_surface_id']` and the atom array `parent_atom_uid`.
    """

    if n_slices < 1:
        raise ValueError("n_slices must be at least 1")
    cfg = config or FlakeConfig.from_yaml()
    translation, per_unit, base = lowest_slice(
        slab_unit, symprec_A=cfg.translation_symprec_A
    )
    atoms = slab_unit.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    thin = Atoms(
        numbers=np.tile(atoms.numbers[base], n_slices),
        positions=np.vstack(
            [atoms.positions[base] + k * translation for k in range(n_slices)]
        ),
        cell=[cell[0], cell[1], n_slices * translation],
        pbc=(True, True, False),
    )
    thin.set_tags(np.zeros(len(thin), dtype=int))
    _reject_cut_layers(
        atoms, thin, n_slices=n_slices, per_unit=per_unit, bond_scale=cfg.bond_scale
    )
    uids = atoms.arrays.get("atom_uid")
    if uids is not None:
        thin.new_array(PARENT_UID_ARRAY, np.tile(np.asarray(uids)[base], n_slices))
    metadata = dict(slab_unit.metadata)
    metadata.update(
        {
            "parent_surface_id": slab_unit.surface_id
            or slab_unit.metadata.get("parent_surface_id"),
            "n_slices": int(n_slices),
            "slices_per_unit": int(per_unit),
            "slice_translation_A": translation.tolist(),
        }
    )
    return SlabUnit(
        thin,
        surface_id=None,
        bulk_id=slab_unit.bulk_id,
        oriented_bulk_id=slab_unit.oriented_bulk_id,
        miller=slab_unit.miller,
        t_idx=slab_unit.t_idx,
        shift=slab_unit.shift,
        metadata=metadata,
        structure_config=slab_unit.structure_config,
    )
