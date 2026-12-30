"""Adds a flake, particle, or slab onto a substrate slab.

Placement sequence (:class:`~arcas.structures.heterostructure.Placement`)
-------------------------------------------------------------------------
```text
Select anchors on the bottom of the added structure and top of the substrate. Align the directions and rotate by rotation_deg about the vertical axis through the anchor.
→ Align the anchors vertically, apply the offset and set the height (height_A) or gap (gap_A).
→ Combine both structures in one cell and label atoms with the component array.
```

- Finite structures (flake, particle) are sized such that, at all rotational angles, the
  in-plane image is separated by at least ``image_gap_A`` from the substrate surface
  (automatically set if the substrate is given as SlabUnit, otherwise checked at the current
  angle).
- Distance calculation uses a KD-tree (scipy ``cKDTree``) with atoms folded into the reduced
  basis cell and checks all images within a search radius.
- After rotation, atoms are not wrapped inside the cell; only the rotation angle differs, but
  the atomic order remains the same.
- slab_on_slab finds a coincident supercell using
  :func:`~arcas.structures.coincidence.find_coincidence_cell` at a fixed rotation angle and
  divides the deformation according to ``strain_on``.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from ase import Atoms
from ase.build import make_supercell

from arcas.structures.base import AtomicStructure
from arcas.structures.coincidence import find_coincidence_cell, matrix_sqrt_2x2
from arcas.structures.flake import Flake
from arcas.structures.heterostructure import (
    COMPONENT_ARRAY,
    OVERLAYER,
    SOURCE_INDEX_ARRAY,
    SUBSTRATE,
    AssemblyKind,
    Heterostructure,
    Placement,
    structure_lineage,
)
from arcas.structures.inplane_frames import (
    angle_deg,
    reduced_basis,
    resolve_inplane_direction,
    rotation_matrix_z,
)
from arcas.structures.particle import Particle
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.slicing import conventional_cell_in_frame
from arcas.structures.structure_config import AssemblyConfig, SlabBuildConfig

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk

StrainOn = Literal["overlayer", "substrate", "both"]
#: Numerical tolerance for boundary detection of fractional coordinates (for floating-point
#: comparisons).
_FRAC_EPS = 1e-8
#: ASE physics array padded with zeros when present in only one component.
_PHYSICAL_ZERO_ARRAYS = frozenset({"initial_magmoms", "initial_charges", "momenta"})


# In-plane periodic distances are computed identically by shrinking both atom sets into the
# primitive cell (via parallel translation, preserving distance), adding ±n unit cells toward
# the substrate side, and then searching using a KD-tree. The value of n is set to cover the
# search radius (at least 2 cells: the minimum range to ensure coverage in the reduced cell,
# equivalent to :func:`~arcas.structures.inplane_frames.minimum_image_xy`).
def _fold_xy(points: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Return a copy of xy folded into the reduced basis cell [0, 1)²."""

    folded = np.array(points, dtype=float)
    frac = folded[:, :2] @ np.linalg.inv(basis)
    folded[:, :2] = (frac - np.floor(frac)) @ basis
    return folded


def _tiled(
    points: np.ndarray, cell2d: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Include all images whose atoms are within ``reach``(Å) of the folded atom position, the attached
    position shifted by ±n cells, and the original atom index of the image.
    """

    basis = reduced_basis(cell2d)
    folded = _fold_xy(points, basis)
    width = abs(float(np.linalg.det(basis))) / float(
        np.linalg.norm(basis, axis=1).max()
    )  # The smallest width of the cell
    n = max(2, int(np.ceil(reach / width)) + 1)
    steps = np.arange(-n, n + 1)
    shifts = np.array([i * basis[0] + j * basis[1] for i in steps for j in steps])
    tiled = (folded[None, :, :2] + shifts[:, None, :]).reshape(-1, 2)
    tiled = np.c_[tiled, np.tile(folded[:, 2], len(shifts))]
    return folded, tiled, np.tile(np.arange(len(points)), len(shifts))


def _min_distance(over: np.ndarray, sub: np.ndarray, cell2d: np.ndarray) -> float:
    """Return the minimum distance between two atom sets (including in-plane periodicity)."""

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    _, tiled, _ = _tiled(sub, cell2d, 0.0)
    distances, _ = cKDTree(tiled).query(_fold_xy(over, basis), k=1)
    return float(distances.min())


def _gap_shift(
    over: np.ndarray, sub: np.ndarray, cell2d: np.ndarray, gap: float
) -> float:
    """Translate the slab structure in the z-direction such that the shortest interatomic distance
    becomes exactly `gap`.

    For each pair (including all periodic images) with in-plane distance d_xy ≤ gap, compute the
    minimal vertical displacement (√(gap² − d_xy²)) that satisfies the required distance; if no
    such pair exists, place the lowest atom at a distance `gap` above the highest substrate
    atom.
    """

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    _, tiled, owner = _tiled(sub, cell2d, gap)
    folded = _fold_xy(over, basis)
    pairs = cKDTree(folded[:, :2]).sparse_distance_matrix(
        cKDTree(tiled[:, :2]), gap, output_type="ndarray"
    )
    if len(pairs) == 0:
        return float(sub[:, 2].max() + gap - over[:, 2].min())
    rows, cols, dxy = pairs["i"], pairs["j"], pairs["v"]
    vertical = np.sqrt(np.maximum(gap**2 - dxy**2, 0.0))
    return float(np.max(sub[owner[cols], 2] + vertical - over[rows, 2]))


def _image_clearance(over: np.ndarray, cell2d: np.ndarray) -> float:
    """Return the minimum atomic distance (exact value) between a finite structure and its facet
    periodic image.

    An image can be closer only when the move vector length is less than 2 × (xy radius) +
    minimum distance. First, obtain the upper bound of the minimum distance using the shortest
    move, then examine all moves in order of increasing length up to the number of cells (cell
    width based) that cover this length. Even when a long strip is placed within a small cell,
    distant images are not missed.
    """

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    radius = float(np.linalg.norm(over[:, :2] - over[:, :2].mean(axis=0), axis=1).max())
    tree = cKDTree(over)

    def clearance(shift: np.ndarray) -> float:
        distances, _ = tree.query(over + np.r_[shift, 0.0], k=1)
        return float(distances.min())

    best = clearance(basis[0])  # Upper bound
    width = abs(float(np.linalg.det(basis))) / float(
        np.linalg.norm(basis, axis=1).max()
    )
    n = int(np.ceil((2.0 * radius + best) / width)) + 1
    steps = range(-n, n + 1)
    shifts = sorted(
        (i * basis[0] + j * basis[1] for i in steps for j in steps if (i, j) != (0, 0)),
        key=lambda v: float(np.linalg.norm(v)),
    )
    for shift in shifts:
        if np.linalg.norm(shift) >= 2.0 * radius + best:
            break  # Since this is short, the rest are all longer.
        best = min(best, clearance(shift))
    return best


def _interface(positions: np.ndarray, *, side: str, tolerance: float) -> np.ndarray:
    """Return the atomic index at the specified surface side (side='bottom' or side='top') of a slab."""

    z = positions[:, 2]
    if side == "bottom":
        return np.flatnonzero(z <= z.min() + tolerance)
    return np.flatnonzero(z >= z.max() - tolerance)


# Slab size
def _slab_config_for_clearance(
    slab_unit: SlabUnit, length: float, base: SlabBuildConfig
) -> SlabBuildConfig:
    """Create a supercell with periodicity nx = ⌈min_ab/|a|⌉ such that the shortest vector of the
    resulting supercell has length at least `length`.
    ``min_ab_A``.
    """

    cell = np.asarray(slab_unit.to_atoms(copy=False).cell.array, dtype=float)
    a_len, b_len = float(np.linalg.norm(cell[0])), float(np.linalg.norm(cell[1]))
    candidate = max(base.min_ab_A, length)
    limit = (
        candidate + 4.0 * length + 10.0 * max(a_len, b_len)
    )  # Safety upper bound (there is no need to increase it further)
    while candidate <= limit:
        nx = max(1, int(np.ceil(candidate / a_len)))
        ny = max(1, int(np.ceil(candidate / b_len)))
        if (
            np.linalg.norm(
                reduced_basis(np.array([nx * cell[0, :2], ny * cell[1, :2]]))[0]
            )
            >= length
        ):
            return replace(base, min_ab_A=float(candidate))
        candidate += min(a_len, b_len)
    raise ValueError(
        "could not find a substrate repeat for the requested image clearance"
    )


def size_substrate(
    slab_unit: SlabUnit,
    overlayer_radius_A: float,
    *,
    slab_config: SlabBuildConfig | None = None,
    config: AssemblyConfig | None = None,
) -> Slab:
    """Return the smallest adsorption slab with a finite overlayer of radius overlayer_radius_A that
    remains at least image_gap_A away from any image, regardless of rotation angle.

    Condition: the shortest in-plane lattice vector of the supercell ≥ 2 × radius +
    ``image_gap_A``. Repetition follows the ARCAS adsorption rule verbatim, thus preserving the
    slab hierarchy. The radius is the xy distance from the rotation axis (origin) to the
    farthest atom (:func:`overlayer_radius`).

    Parameters
    ----------
    slab_unit
        Slab unit cell for surface calculations.
    overlayer_radius_A
        Rotation radius of the uplifted finite structure (Å).
    slab_config
        Set slab parameters such as thickness and vacuum. If None, uses
        ``slab_unit.structure_config.slab``. This function only modifies the in-plane minimum
        length.
    config
        :class:`AssemblyConfig`(``image_gap_A``): if ``None``, defaults to
        ``configs/structures/assembly.yaml``.

    Returns
    -------
    adsorption :class:`Slab`.

    Raises
    ------
    Raises a ``ValueError`` if the number of iterations cannot be found.
    """

    cfg = config or AssemblyConfig.from_yaml()
    base = slab_config or slab_unit.structure_config.slab
    length = 2.0 * float(overlayer_radius_A) + cfg.image_gap_A
    return slab_unit.build_slab(
        SlabPurpose.ADSORPTION,
        config=_slab_config_for_clearance(slab_unit, length, base),
    )


# Reference point and direction
def _anchor_point(
    atoms: Atoms,
    spec,
    *,
    tolerance_A: float,
    axis_xy: np.ndarray | None = None,
    axis_index: int | None = None,
) -> tuple[np.ndarray, int]:
    """Return a tuple of (reference point xy, reference atom index) where "axis" denotes the given axis
    (flake), "center" denotes the atom among the interface atoms closest to the xy center, and
    the integer is that atom's index.
    """

    if isinstance(spec, str) and spec == "axis":
        if axis_xy is None or axis_index is None:
            raise ValueError("anchor_overlayer='axis' needs a Flake")
        return np.asarray(axis_xy, dtype=float).copy(), int(axis_index)
    if isinstance(spec, str):
        bottom = _interface(atoms.positions, side="bottom", tolerance=tolerance_A)
        middle = atoms.positions[:, :2].mean(axis=0)
        index = int(
            bottom[
                np.argmin(np.linalg.norm(atoms.positions[bottom, :2] - middle, axis=1))
            ]
        )
    else:
        index = int(spec)
        if index >= len(atoms):
            raise ValueError("anchor_overlayer index is out of range")
    return atoms.positions[index, :2].copy(), index


def overlayer_anchor(
    structure: AtomicStructure, spec, *, tolerance_A: float
) -> tuple[np.ndarray, int]:
    """Return the anchor atom index (:class:`Placement` ``anchor_overlayer``) for the reference point
    (xy) of the overlaid structure.

    The "axis" refers to the central axis of the flake shape (not necessarily on an atom) and
    the reference atom is at "axis_index".
    """

    if isinstance(structure, Flake):
        return _anchor_point(
            structure.to_atoms(copy=False),
            spec,
            tolerance_A=tolerance_A,
            axis_xy=structure.axis_xy,
            axis_index=structure.axis_index,
        )
    return _anchor_point(structure.to_atoms(copy=False), spec, tolerance_A=tolerance_A)


def overlayer_radius(
    structure: AtomicStructure, placement: Placement, *, config: AssemblyConfig
) -> float:
    """Compute the xy distance (in Å) from the rotation axis (reference point) to the farthest atom.
    Used for slab size calculation.
    """

    pivot, _ = overlayer_anchor(
        structure, placement.anchor_overlayer, tolerance_A=config.interface_tolerance_A
    )
    positions = structure.to_atoms(copy=False).positions[:, :2]
    return float(np.linalg.norm(positions - pivot, axis=1).max())


def substrate_anchor(atoms: Atoms, spec, *, tolerance_A: float) -> int:
    """Return the atom index on the slab basis. "center": the atom among the top surface (within
    tolerance_A) closest to the cell center.

    Integer face: uses the atom index directly. Raises ``ValueError`` if the index is greater
    than or equal to the number of atoms.
    """

    if not isinstance(spec, str):
        if int(spec) >= len(atoms):
            raise ValueError("anchor_substrate index is out of range")
        return int(spec)
    top = _interface(atoms.positions, side="top", tolerance=tolerance_A)
    cell = np.asarray(atoms.cell.array, dtype=float)
    middle = (cell[0, :2] + cell[1, :2]) / 2.0
    return int(
        top[np.argmin(np.linalg.norm(atoms.positions[top, :2] - middle, axis=1))]
    )


def slab_frame(structure: Slab | SlabUnit) -> np.ndarray:
    """Return the unit cell of Slab/SlabUnit before face-centered repetition. For a slab, this is a/nx,
    b/ny.
    """

    cell = np.asarray(structure.to_atoms(copy=False).cell.array, dtype=float).copy()
    if isinstance(structure, Slab):
        cell[0] /= structure.repeat[0]
        cell[1] /= structure.repeat[1]
    return cell


def _frame(
    structure: AtomicStructure, oriented_bulk: "OrientedBulk | None"
) -> tuple[np.ndarray, np.ndarray | None]:
    """Specify the orientation (frame cell, conventional cell). Flake·Particle uses its own properties,
    while slab uses the unit cell and parent OrientedBulk.
    """

    if isinstance(structure, (Slab, SlabUnit)):
        conventional = (
            None if oriented_bulk is None else conventional_cell_in_frame(oriented_bulk)
        )
        return slab_frame(structure), conventional
    return structure.frame_cell, structure.conventional_cell


def _alignment_angle(
    placement: Placement,
    overlayer: AtomicStructure,
    substrate: AtomicStructure,
    *,
    overlayer_oriented_bulk: "OrientedBulk | None" = None,
    substrate_oriented_bulk: "OrientedBulk | None" = None,
) -> float:
    """Apply total rotation angle (°) to the aligned structure = alignment angle + ``rotation_deg``."""

    over_frame, over_conv = _frame(overlayer, overlayer_oriented_bulk)
    sub_frame, sub_conv = _frame(substrate, substrate_oriented_bulk)
    direction_over = resolve_inplane_direction(
        placement.align_overlayer, frame_cell=over_frame, conventional_cell=over_conv
    )
    direction_sub = resolve_inplane_direction(
        placement.align_substrate, frame_cell=sub_frame, conventional_cell=sub_conv
    )
    return (
        angle_deg(direction_sub)
        - angle_deg(direction_over)
        + float(placement.rotation_deg)
    )


# Assembly core
def _stack(
    substrate_atoms: Atoms,
    unit_cell2d: np.ndarray,
    overlayer_atoms: Atoms,
    *,
    pivot_xy: np.ndarray,
    pivot_index: int,
    sub_anchor: int,
    rotation: float,
    placement: Placement,
    config: AssemblyConfig,
    finite: bool,
) -> tuple[Atoms, dict[str, Any]]:
    """Assemble the structure and return the assembled configuration, including face-specific,
    in-plane, and height-tuned adjustments, along with the assembled unit cell.
    """

    sub = substrate_atoms
    cell = np.asarray(sub.cell.array, dtype=float)
    cell2d = cell[:2, :2]
    over = overlayer_atoms.positions.copy()
    pivot = np.r_[pivot_xy, 0.0]
    over = (over - pivot) @ rotation_matrix_z(rotation).T + pivot
    target = (
        sub.positions[sub_anchor, :2]
        + np.asarray(placement.offset_frac, dtype=float) @ unit_cell2d
        + np.asarray(placement.offset_xy_A, dtype=float)
    )
    over[:, :2] += target - np.asarray(pivot_xy, dtype=float)

    tol = config.interface_tolerance_A
    sub_top = _interface(sub.positions, side="top", tolerance=tol)
    if placement.height_A is not None:
        over_bottom = _interface(over, side="bottom", tolerance=tol)
        over[:, 2] += (
            sub.positions[sub_top, 2].mean()
            + placement.height_A
            - over[over_bottom, 2].mean()
        )
        rule = {"height_A": float(placement.height_A)}
    else:
        gap = placement.gap_A if placement.gap_A is not None else config.default_gap_A
        over[:, 2] += (
            sub.positions[:, 2].max() + gap - over[:, 2].min()
        )  # First, space them apart without overlapping
        over[:, 2] += _gap_shift(over, sub.positions, cell2d, gap)
        rule = {"gap_A": float(gap)}

    placed = overlayer_atoms.copy()
    placed.positions = over
    placed.set_tags(np.zeros(len(placed), dtype=int))
    if COMPONENT_ARRAY in placed.arrays:
        placed.arrays[COMPONENT_ARRAY] = np.full(len(placed), OVERLAYER, dtype=int)
    else:
        placed.new_array(COMPONENT_ARRAY, np.full(len(placed), OVERLAYER, dtype=int))
    if SOURCE_INDEX_ARRAY not in placed.arrays:
        placed.new_array(SOURCE_INDEX_ARRAY, np.arange(len(placed), dtype=int))
    base = sub.copy()
    if COMPONENT_ARRAY in base.arrays:
        base.arrays[COMPONENT_ARRAY] = np.full(len(base), SUBSTRATE, dtype=int)
    else:
        base.new_array(COMPONENT_ARRAY, np.full(len(base), SUBSTRATE, dtype=int))
    if SOURCE_INDEX_ARRAY not in base.arrays:
        base.new_array(SOURCE_INDEX_ARRAY, np.arange(len(base), dtype=int))
    combined = _combine(base, placed, cell=cell)
    spread = float(np.ptp(combined.positions[:, 2]))
    combined.positions[:, 2] += config.vacuum_A / 2.0 - combined.positions[:, 2].min()
    new_cell = cell.copy()
    new_cell[2] = [0.0, 0.0, spread + config.vacuum_A]
    combined.set_cell(new_cell, scale_atoms=False)
    combined.pbc = True

    n_sub = len(sub)
    sub_pos, over_pos = combined.positions[:n_sub], combined.positions[n_sub:]
    measured: dict[str, Any] = {
        **rule,
        "rotation_applied_deg": float(rotation),
        "measured_height_A": float(
            over_pos[_interface(over_pos, side="bottom", tolerance=tol), 2].mean()
            - sub_pos[_interface(sub_pos, side="top", tolerance=tol), 2].mean()
        ),
        "measured_min_distance_A": _min_distance(over_pos, sub_pos, cell2d),
        "anchor_overlayer_index": int(n_sub + pivot_index),
        "anchor_substrate_index": int(sub_anchor),
        "axis_xy_A": target.tolist(),
        "interface_tolerance_A": float(tol),
    }
    if finite:
        measured["image_clearance_A"] = _image_clearance(over_pos, cell2d)
    return combined, measured


def _plain_options(options: dict[str, Any]) -> dict[str, Any]:
    """Store the add_on parameter as a picklable plain value (setting objects as dict, OrientedBulk as
    ID).
    """

    plain: dict[str, Any] = {}
    for key, value in options.items():
        if value is None or isinstance(value, (bool, int, float, str)):
            plain[key] = value
        elif isinstance(value, tuple):
            plain[key] = list(value)
        elif hasattr(value, "__dataclass_fields__"):
            plain[key] = asdict(value)
        elif hasattr(value, "oriented_bulk_id"):
            plain[key] = {
                "oriented_bulk_id": value.oriented_bulk_id,
                "miller": list(value.miller),
            }
        else:
            plain[key] = repr(value)
    return plain


def _missing_values(reference: np.ndarray, count: int, name: str) -> np.ndarray:
    """Fill the atoms on one side of the array with those from the other side.

    Integers -1 (``tags`` is 0), bool ``False``, float NaN, string ``""``. These are markers
    indicating meaningless values and do not mix with meaningful values. Physical arrays used by
    ASE in calculations (``initial_magmoms``, ``initial_charges``, ``momenta``) are initialized
    to zero (NaN is not accepted as input to calculators). ``masses`` are filled by the caller
    with elemental masses.
    """

    shape = (count, *reference.shape[1:])
    kind = reference.dtype.kind
    if name in _PHYSICAL_ZERO_ARRAYS:
        return np.zeros(shape, dtype=reference.dtype)
    if kind == "b":
        return np.zeros(shape, dtype=bool)
    if kind in "iu":
        return np.full(
            shape,
            0 if name == "tags" else -1,
            dtype=reference.dtype if kind == "i" else int,
        )
    if kind == "f":
        return np.full(shape, np.nan, dtype=reference.dtype)
    return np.full(shape, "", dtype=reference.dtype if kind in "US" else object)


def _combine(substrate: Atoms, overlayer: Atoms, *, cell: np.ndarray) -> Atoms:
    """Combine two components while preserving both atomic species and atomic arrangements (slab →
    uplifted structure order).

    Arrays with values on only one side are filled with :func:`_missing_values`. If a structure
    has no ``atom_uid`` but has a ``parent_atom_uid``, the ``parent_atom_uid`` value is assigned
    to ``atom_uid`` (to enable tracing back to the parent atom).

    Note on lineage: slab atom ``atom_uid`` corresponds to the SlabUnit step, while
    ``parent_atom_uid`` corresponds to the OrientedBulk step UID. Flake atom ``atom_uid`` and
    ``parent_atom_uid`` both correspond to the parent SlabUnit step UID.
    """

    combined = Atoms(
        numbers=np.r_[substrate.numbers, overlayer.numbers],
        positions=np.vstack([substrate.positions, overlayer.positions]),
        cell=cell,
        pbc=True,
    )
    names = (set(substrate.arrays) | set(overlayer.arrays)) - {"numbers", "positions"}
    for name in sorted(names):
        lower, upper = substrate.arrays.get(name), overlayer.arrays.get(name)
        if (
            upper is None
            and name == "atom_uid"
            and "parent_atom_uid" in overlayer.arrays
        ):
            upper = overlayer.arrays["parent_atom_uid"]
        reference = lower if lower is not None else upper
        if name == "masses":  # Mass is filled with elemental masses
            from ase.data import atomic_masses

            lower = lower if lower is not None else atomic_masses[substrate.numbers]
            upper = upper if upper is not None else atomic_masses[overlayer.numbers]
        lower = (
            lower
            if lower is not None
            else _missing_values(reference, len(substrate), name)
        )
        upper = (
            upper
            if upper is not None
            else _missing_values(reference, len(overlayer), name)
        )
        if lower.dtype.kind in "USO" or upper.dtype.kind in "USO":
            values = np.concatenate([lower.astype(str), upper.astype(str)])
        else:
            values = np.concatenate([lower, upper])
        if name in combined.arrays:
            combined.arrays[name] = values
        else:
            combined.new_array(name, values)
    return combined


def _finite_overlayer(
    overlayer: Flake | Particle,
    substrate: Slab | SlabUnit,
    placement: Placement,
    *,
    kind: AssemblyKind,
    options: dict[str, Any],
    config: AssemblyConfig,
    extra_metadata: dict[str, Any] | None = None,
) -> Heterostructure:
    """Build a common pathway for finite structures resembling flakes."""

    tol = config.interface_tolerance_A
    pivot_xy, pivot_index = overlayer_anchor(
        overlayer, placement.anchor_overlayer, tolerance_A=tol
    )
    atoms = overlayer.to_atoms()
    radius = overlayer_radius(overlayer, placement, config=config)
    if isinstance(substrate, SlabUnit):
        slab = size_substrate(
            substrate, radius, slab_config=options.get("slab_config"), config=config
        )
    elif isinstance(substrate, Slab):
        slab = substrate
    else:
        raise TypeError("substrate must be an ARCAS Slab or SlabUnit")
    sub_atoms = slab.to_atoms()
    shortest = float(
        np.linalg.norm(
            reduced_basis(np.asarray(sub_atoms.cell.array, dtype=float)[:2, :2])[0]
        )
    )
    rotation = _alignment_angle(
        placement,
        overlayer,
        slab,
        substrate_oriented_bulk=options.get("substrate_oriented_bulk"),
    )
    combined, measured = _stack(
        sub_atoms,
        slab_frame(slab)[:2, :2],
        atoms,
        pivot_xy=pivot_xy,
        pivot_index=pivot_index,
        sub_anchor=substrate_anchor(
            sub_atoms, placement.anchor_substrate, tolerance_A=tol
        ),
        rotation=rotation,
        placement=placement,
        config=config,
        finite=True,
    )
    measured.update(
        {
            "overlayer_radius_A": radius,
            "substrate_shortest_vector_A": shortest,
            "rotation_safe_clearance_A": shortest - 2.0 * radius,
            "substrate_repeat": list(slab.repeat),
        }
    )
    if (
        options.get("check_images", True)
        and measured["image_clearance_A"] < config.image_gap_A
    ):
        raise ValueError(
            f"overlayer images are {measured['image_clearance_A']:.2f} Å apart (< image_gap_A "
            f"{config.image_gap_A:.2f} Å); pass the SlabUnit to size the substrate automatically, use a larger "
            "Slab, or set check_images=False"
        )
    return Heterostructure(
        combined,
        substrate=slab,
        overlayer=overlayer,
        placement=placement,
        kind=kind,
        config=config,
        options=options,
        metadata={
            "kind": kind.value,
            "placement": placement.to_dict(),
            "assembly": measured,
            "assembly_config": asdict(config),
            "substrate_lineage": structure_lineage(slab),
            "overlayer_lineage": structure_lineage(overlayer),
            "assembly_options": _plain_options(options),
            **(extra_metadata or {}),
        },
    )


# Public function
def add_on_flake_to_slab(
    flake: Flake,
    substrate: Slab | SlabUnit,
    placement: Placement | None = None,
    *,
    check_images: bool = True,
    slab_config: SlabBuildConfig | None = None,
    substrate_oriented_bulk: "OrientedBulk | None" = None,
    config: AssemblyConfig | None = None,
) -> Heterostructure:
    """Place a flake on the slab surface.

    Parameters
    ----------
    flake
        :class:`Flake`. The bottom face (:attr:`slice_index == 0`) faces the substrate.
    substrate
        :class:`Slab` or :class:`SlabUnit`. If :class:`SlabUnit`, the adsorption slab size is
        set such that the flake is separated from the image by at least ``image_gap_A`` across
        all rotation angles (:func:`size_substrate`).
    placement
        :class:`Placement`. If ``None``, uses default values (atoms aligned at center, lattice
        vectors parallel with shortest basis, rotation 0, default spacing).
    check_images
        If True, an error is raised when the distance between the in-plane image and the slab is
        less than image_gap_A.
    slab_config
        When creating a slab using SlabUnit, set the thickness and vacuum (``min_ab_A`` is
        automatically overridden).
    substrate_oriented_bulk
        Required when specifying `[uvw]` in `align_substrate` of the parent OrientedBulk.
    config
        :class:`AssemblyConfig`. If ``None``, defaults to ``configs/structures/assembly.yaml``.

    Returns
    -------
    :class:`Heterostructure` (``kind = flake_on_slab``).
    """

    if not isinstance(flake, Flake):
        raise TypeError("flake must be an ARCAS Flake")
    options = {
        "check_images": check_images,
        "slab_config": slab_config,
        "substrate_oriented_bulk": substrate_oriented_bulk,
    }
    return _finite_overlayer(
        flake,
        substrate,
        placement or Placement(),
        kind=AssemblyKind.FLAKE_ON_SLAB,
        options=options,
        config=config or AssemblyConfig.from_yaml(),
    )


def add_on_particle_to_slab(
    particle: Particle,
    substrate: Slab | SlabUnit,
    placement: Placement | None = None,
    *,
    contact_facet: tuple[int, int, int] | None = None,
    check_images: bool = True,
    slab_config: SlabBuildConfig | None = None,
    substrate_oriented_bulk: "OrientedBulk | None" = None,
    config: AssemblyConfig | None = None,
) -> Heterostructure:
    """Place the particle on the slab.

    Parameters
    ----------
    particle
        :class:`Particle`.
    contact_facet
        Miller indices of the facet facing the slab (based on the conventional cell). The
        particles are rotated so that the outer normal of the facet points in the −z direction.
        If None, the facet with the highest atomic density (:meth:`Particle.largest_facet`) is
        used. Spherical particles without a facet are not rotated.
    Remaining
        Similar to :func:`add_on_flake_to_slab`. The ``align_overlayer`` "a", "b", "shortest"
        refers to the reduced basis of the contact surface primitive lattice
        (:attr:`Particle.frame_cell`). The default "shortest" aligns only along atomic rows, so
        when the 2D lattice symmetry is higher than that of the 3D bulk (e.g., fcc(111) with
        6-fold vs. 3-fold), the orientation becomes parallel or bisecting depending on the
        contact facet. To specify the orientation, provide [u, v, w] on both sides (requires
        ``substrate_oriented_bulk``).

    Returns
    -------
    :class:`Heterostructure` (``kind = particle_on_slab``). The facet specified in
    ``metadata['contact_facet']`` is present.
    """

    if not isinstance(particle, Particle):
        raise TypeError("particle must be an ARCAS Particle")
    oriented = particle.oriented_for_contact(contact_facet)
    facet = oriented.metadata.get("contact_facet")
    options = {
        "check_images": check_images,
        "slab_config": slab_config,
        "substrate_oriented_bulk": substrate_oriented_bulk,
        "contact_facet": None if facet is None else tuple(facet),
    }
    return _finite_overlayer(
        oriented,
        substrate,
        placement or Placement(),
        kind=AssemblyKind.PARTICLE_ON_SLAB,
        options=options,
        config=config or AssemblyConfig.from_yaml(),
        extra_metadata={"contact_facet": facet},
    )


def place_on_slab(
    overlayer: Flake | Particle,
    substrate: Slab | SlabUnit,
    placement: Placement | None = None,
    **options: Any,
) -> Heterostructure:
    """Add a flake or particle to the appropriate add_on function based on its type.

    Inputs: ``overlayer`` (Flake or Particle), ``substrate`` (Slab or SlabUnit), ``placement``,
    ``options`` (keyword arguments of a generic function). Returns: :class:`Heterostructure`.
    Errors: ``TypeError`` if types differ, otherwise follows the generic function.
    """

    if isinstance(overlayer, Flake):
        return add_on_flake_to_slab(overlayer, substrate, placement, **options)
    if isinstance(overlayer, Particle):
        return add_on_particle_to_slab(overlayer, substrate, placement, **options)
    raise TypeError(
        "place_on_slab accepts a Flake or a Particle; use add_on_slab_to_slab for slabs"
    )


# --------------------------------------------------------------------------- slab_on_slab
def _unit_slab(structure: Slab | SlabUnit) -> tuple[Atoms, np.ndarray]:
    """Return the in-plane repeating unit (with same thickness and z, source_index = original structure
    index) and in-plane cell of a slab/slab unit.

    The z-direction is not treated periodically (PBC TTF) to prevent atomic layers from stacking
    along z when constructing a supercell.
    """

    atoms = structure.to_atoms()
    cell = slab_frame(structure)
    if isinstance(structure, SlabUnit):
        picked = np.arange(len(atoms))
    elif isinstance(structure, Slab):
        frac = atoms.positions[:, :2] @ np.linalg.inv(cell[:2, :2])
        frac = np.where(
            np.isclose(frac, np.round(frac), atol=_FRAC_EPS), np.round(frac), frac
        )
        picked = np.flatnonzero(np.all((frac >= 0.0) & (frac < 1.0), axis=1))
        if len(picked) * structure.repeat[0] * structure.repeat[1] != len(atoms):
            raise ValueError("could not extract one in-plane repeat unit from the slab")
    else:
        raise TypeError("slab_on_slab needs ARCAS Slab or SlabUnit inputs")
    unit = atoms[picked]
    unit.set_cell(cell, scale_atoms=False)
    unit.pbc = (True, True, False)
    unit.new_array(SOURCE_INDEX_ARRAY, picked.astype(int))
    return unit, cell[:2, :2].copy()


def _wrap_inplane(atoms: Atoms) -> None:
    """Place atoms within the slab's plane cell only (z remains unchanged, with in-place modification)."""

    cell2d = np.asarray(atoms.cell.array, dtype=float)[:2, :2]
    frac = atoms.positions[:, :2] @ np.linalg.inv(cell2d)
    frac = np.mod(frac, 1.0)
    frac = np.where(np.isclose(frac, 1.0, atol=_FRAC_EPS), 0.0, frac)
    atoms.positions[:, :2] = frac @ cell2d


def _deform(atoms: Atoms, matrix2d: np.ndarray, *, cell2d: np.ndarray) -> Atoms:
    """Apply a 2×2 distortion to the atoms in xy and set the in-plane cell to ``cell2d`` (z remains
    unchanged).
    """

    out = atoms.copy()
    out.positions[:, :2] = out.positions[:, :2] @ matrix2d.T
    cell = np.asarray(out.cell.array, dtype=float).copy()
    cell[0, :2], cell[1, :2] = cell2d[0], cell2d[1]
    out.set_cell(cell, scale_atoms=False)
    return out


def _supercell(unit: Atoms, matrix2d: np.ndarray) -> Atoms:
    """Create a supercell using a Miller-index matrix and wrap only in the face directions (c and z
    remain unchanged).
    """

    full = np.eye(3, dtype=int)
    full[:2, :2] = matrix2d
    out = make_supercell(unit, full, wrap=False)
    out.pbc = (True, True, False)
    _wrap_inplane(out)
    return out


def add_on_slab_to_slab(
    overlayer: Slab | SlabUnit,
    substrate: Slab | SlabUnit,
    placement: Placement | None = None,
    *,
    strain_on: StrainOn = "overlayer",
    max_strain: float | None = None,
    max_area_A2: float | None = None,
    max_rotation_deg: float | None = None,
    overlayer_oriented_bulk: "OrientedBulk | None" = None,
    substrate_oriented_bulk: "OrientedBulk | None" = None,
    config: AssemblyConfig | None = None,
) -> Heterostructure:
    """Build slabs periodically on top of other slabs (automatically search for commensurate
    supercells).

    Parameters
    ----------
    overlayer, substrate
        :class:`Slab` or :class:`SlabUnit`. The thickness is kept as input, and only the
        in-plane periodic unit is regenerated.
    placement
        Alignment, rotation (`rotation_deg`), reference point, and height. Finds the appropriate
        supercell at a fixed rotation angle.
    strain_on
        "overlayer": only the overlayer is relaxed, "substrate": only the substrate is relaxed,
        "both": the relaxation is split equally between the overlayer and substrate.
    max_strain, max_area_A2, max_rotation_deg
        Search limit. None means use the set value.
    overlayer_oriented_bulk, substrate_oriented_bulk
        The parent OrientedBulk required for each slab's [uvw] orientation.
    config
        :class:`AssemblyConfig`.

    Returns
    -------
    :class:`Heterostructure` (``kind = slab_on_slab``). The metadata includes the supercell
    matrix, surrounding shape, area, and actual effective rotation (``effective_rotation_deg`` =
    specified rotation + rotational component of customization).

    Raises
    ------
    Raises a ``ValueError`` if no valid supercell exists within the given constraints,
    indicating the least distorted candidate configuration.
    """

    cfg = config or AssemblyConfig.from_yaml()
    place = placement or Placement()
    if strain_on not in ("overlayer", "substrate", "both"):
        raise ValueError("strain_on must be 'overlayer', 'substrate' or 'both'")
    if isinstance(place.anchor_overlayer, str) and place.anchor_overlayer == "axis":
        raise ValueError("anchor_overlayer='axis' is only for flakes")
    limits = {
        "max_strain": cfg.max_strain if max_strain is None else float(max_strain),
        "max_area_A2": cfg.max_area_A2 if max_area_A2 is None else float(max_area_A2),
        "max_rotation_deg": cfg.max_rotation_deg
        if max_rotation_deg is None
        else float(max_rotation_deg),
    }
    sub_unit, sub2d = _unit_slab(substrate)
    over_unit, over2d = _unit_slab(overlayer)
    rotation = _alignment_angle(
        place,
        overlayer,
        substrate,
        overlayer_oriented_bulk=overlayer_oriented_bulk,
        substrate_oriented_bulk=substrate_oriented_bulk,
    )
    turn = rotation_matrix_z(rotation)
    match = find_coincidence_cell(sub2d, over2d @ turn[:2, :2].T, **limits)

    sub_super = _supercell(sub_unit, match.substrate_matrix)
    over_super = _supercell(over_unit, match.overlayer_matrix)
    over_super.positions = over_super.positions @ turn.T
    over_super.set_cell(
        np.asarray(over_super.cell.array, dtype=float) @ turn.T, scale_atoms=False
    )

    # Split the deformed F (top → bottom): G_o on top, G_s on bottom, G_o = F · G_s
    if strain_on == "overlayer":
        over_map, sub_map = match.deformation, np.eye(2)
    elif strain_on == "substrate":
        over_map, sub_map = np.eye(2), np.linalg.inv(match.deformation)
    else:
        half = matrix_sqrt_2x2(match.deformation)
        over_map, sub_map = half, np.linalg.inv(half)
    final2d = (match.substrate_matrix @ sub2d) @ sub_map.T
    sub_super = _deform(sub_super, sub_map, cell2d=final2d)
    over_super = _deform(over_super, over_map, cell2d=final2d)

    tol = cfg.interface_tolerance_A
    pivot_xy, pivot_index = _anchor_point(
        over_super, place.anchor_overlayer, tolerance_A=tol
    )
    combined, measured = _stack(
        sub_super,
        sub2d @ sub_map.T,
        over_super,
        pivot_xy=pivot_xy,
        pivot_index=pivot_index,
        sub_anchor=substrate_anchor(sub_super, place.anchor_substrate, tolerance_A=tol),
        rotation=0.0,
        placement=place,
        config=cfg,
        finite=False,
    )
    measured.update(
        {
            "rotation_applied_deg": float(rotation),
            "effective_rotation_deg": float(rotation + match.extra_rotation_deg),
            "substrate_matrix": match.substrate_matrix.tolist(),
            "overlayer_matrix": match.overlayer_matrix.tolist(),
            # Lattice mismatch: transformation from upper supercell → lower supercell; the
            # surrounding structure of F is unchanged regardless of direction of deformation.
            "principal_strains": match.principal_strains.tolist(),
            "max_abs_strain": match.max_abs_strain,
            # Actually, each component has a strain-induced deformation with a surrounding shape
            # (singular value − 1). If strain_on="substrate", the substrate side is F⁻¹.
            "overlayer_applied_strains": (
                np.sort(np.linalg.svd(over_map, compute_uv=False)) - 1.0
            ).tolist(),
            "substrate_applied_strains": (
                np.sort(np.linalg.svd(sub_map, compute_uv=False)) - 1.0
            ).tolist(),
            "extra_rotation_deg": match.extra_rotation_deg,
            "area_A2": match.area_A2,
            "strain_on": strain_on,
            **limits,
        }
    )
    options = {
        "strain_on": strain_on,
        **limits,
        "overlayer_oriented_bulk": overlayer_oriented_bulk,
        "substrate_oriented_bulk": substrate_oriented_bulk,
    }
    return Heterostructure(
        combined,
        substrate=substrate,
        overlayer=overlayer,
        placement=place,
        kind=AssemblyKind.SLAB_ON_SLAB,
        config=cfg,
        options=options,
        metadata={
            "kind": AssemblyKind.SLAB_ON_SLAB.value,
            "placement": place.to_dict(),
            "assembly": measured,
            "assembly_config": asdict(cfg),
            "substrate_lineage": structure_lineage(substrate),
            "overlayer_lineage": structure_lineage(overlayer),
            "assembly_options": _plain_options(options),
        },
    )


def rotate_overlayer(
    heterostructure: Heterostructure,
    *,
    by_deg: float | None = None,
    to_deg: float | None = None,
    **overrides: Any,
) -> Heterostructure:
    """Rotate the orientation of the built structure and reassemble it under the same conditions.

    Parameters
    ----------
    by_deg, to_deg
        One of two options. ``by_deg``: adds to the current ``rotation_deg``. ``to_deg``: sets
        ``rotation_deg`` to this value.
    overrides
        Provides updated keyword arguments only when the add_on function is called; otherwise,
        it retains the initial configuration (`config`) and parameters (`check_images`,
        `slab_config`, `strain_on`, search bounds, etc.) from the first assembly.

    Behavior
    --------
    Reassembles from scratch using saved components and a :class:`Placement`; height and spacing
    rules are realigned at the new angle. Substitutions reflected in the components are
    preserved. slab_on_slab finds a new compatible cell at the new angle.

    Raises
    ------
    If neither ``by_deg`` nor ``to_deg`` is provided, or if reconstructible substitutions (e.g.,
    in slab_on_slab supercell parts) are absent, a ``ValueError`` is raised.
    """

    if (by_deg is None) == (to_deg is None):
        raise ValueError("give exactly one of by_deg or to_deg")
    if heterostructure.metadata.get("components_stale"):
        raise ValueError(
            "this slab_on_slab structure was edited after assembly; rotate the components and substitute again"
        )
    current = heterostructure.placement.rotation_deg
    angle = float(to_deg) if to_deg is not None else current + float(by_deg)
    placement = replace(heterostructure.placement, rotation_deg=angle)
    options = {**heterostructure.options, **overrides}
    options.setdefault("config", heterostructure.config)
    kind = heterostructure.kind
    if kind is AssemblyKind.FLAKE_ON_SLAB:
        result = add_on_flake_to_slab(
            heterostructure.overlayer, heterostructure.substrate, placement, **options
        )
    elif kind is AssemblyKind.PARTICLE_ON_SLAB:
        result = add_on_particle_to_slab(
            heterostructure.overlayer, heterostructure.substrate, placement, **options
        )
    else:
        result = add_on_slab_to_slab(
            heterostructure.overlayer, heterostructure.substrate, placement, **options
        )
    history = heterostructure.metadata.get("substitutions")
    if history:
        return result.with_symbols(
            result.to_atoms().get_chemical_symbols(),
            metadata_update={"substitutions": history},
        )
    return result
