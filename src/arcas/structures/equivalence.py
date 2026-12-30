"""Determine whether two surface structures represent the same physical surface.

What this comparison tests
--------------------------
ARCAS has three tools that ask "are they equivalent," each posing a different question.
Confusion must be avoided.

| Tool | Question | Method |
|---|---|---|
| :func:`arcas.storage.atoms_fingerprint` | Are the bytes identical? | SHA-256 checksum |
| :func:`surfaces_equivalent` (this module) | Are the surfaces physically equivalent? | Canonicalization and atom matching |
| :func:`arcas.adsorption.deduplicate...` | Are the adsorption geometries similar? | SOAP similarity |

This module considers surface configurations equivalent by ignoring physical differences such as
atomic order, in-plane translations, and vacuum position, focusing only on the actual surface
structure.

Three levels of equivalence in one result
-----------------------------------------
"Same?" is not a simple yes-or-no question. Slabs with vacuum sizes of 15 Å and 20 Å represent
the same surface but different calculation cells. Thus, a decision is made once and all three
cells are returned, allowing the caller to select the one they need.

```text
identical             Same atom order as well     ← Verify exact reproduction
    ↑
cell_equivalent       Same cell, vacuum and PBC   ← Can calculation results be reused?
    ↑
material_equivalent   Same material in the slab   ← Are the surfaces equivalent?
```

If this field is true, the following field must also be true (structurally guaranteed).

Transformations considered equivalent
-------------------------------------
| Operation | Physical meaning | Default |
|---|---|---|
| Permute atoms | Change file order | Always ignored |
| Translate in plane | Periodicity along a and b | Always ignored |
| Translate along the normal | Arbitrary position in vacuum | Always ignored |
| Twofold rotation around the normal (uv → −uv) | Rotate by 180° about z | Ignored |
| **Flip the slab** | Exchange the top and bottom faces | **Disabled** (``allow_normal_reversal``) |
| **Reflect in plane** | Produce a mirror image (enantiomer) | **Disabled** (``allow_inplane_mirror``) |

The default disallows reversal because "which face is the top" directly determines the
adsorption result; γ (surface energy) is the average over both sides of a symmetric slab and
remains unchanged under reversal, so reversal of the γ label is only allowed when
``allow_normal_reversal=True``.

Flipping the slab also reverses in-plane handedness (corrected 2026-08-09)
--------------------------------------------------------------------------
Flipping a slab upside down corresponds to a **180° proper rotation around an in-plane axis**,
which not only inverts ``z → −z`` but also reverses the handedness of the in-plane coordinate
system.

```text
Physical flip  = (z → −z) together with in-plane det = −1  → total det = +1, proper
Reverse z only =  z → −z without in-plane reflection       → total det = −1, improper (horizontal mirror)
```

When ``reversed_normal`` is True, the in-plane integer transformation must also use ``det =
−1``; omitting this causes two structures describing the same facet from opposite sides to be
rejected with ``reason='cell'`` due to opposite Gram off-diagonal signs, even when their lattice
is identical; in practical comparisons between legacy ``primplane_lemat`` and ARCAS
``OrientedBulk``, approximately 10% of facets were affected, with |a|·|b|·area matching exactly
to machine precision, differing only in the interfacial angle (θ ↔ 180°−θ).

``allow_inplane_mirror=True`` is used when considering the structure up to an in-plane mirror
symmetry; while the energy remains invariant under reflection, the structure differs, so it is
disabled by default.

Alternative in-plane bases (added 2026-08-08)
---------------------------------------------
The same lattice can be represented as ``(a, b)`` or ``(a, a+b)``. Previously, we treated these
as different and returned ``reason='cell'`` with the note "add it when a real case arises." A
real case has now emerged—the operation of aligning the cell of the legacy
``primplane_lemat.db`` with that of ARCAS ``OrientedBulk`` to reassign γ labels.

Thus, instead of element-wise comparing the Gram matrix, it checks whether any integer
transformation exists.

```text
Find every integer matrix N with N · G_a · Nᵀ = G_b and det = ±1.
  N expresses basis b as integer combinations of basis a, so b_j = Σ_i N_ji a_i.
  The in-plane coordinates transform as uv_in_a = uv_b @ N.
```

Element-wise comparison fails because Gauss reduction may choose ``-b`` instead of ``b`` under
rotation, flipping the sign of the off-diagonal Gram matrix; identical lattices fail
element-wise comparison (empirical: 9 out of 80 random 3D rotations).

At this point, ``N = -I`` corresponds to the previous in-plane C2 rotation, so this extension
only makes the existing criterion stricter (more merging) without splitting it further.

Bulk(TTT) does not involve the "depth" concept, leading to a fundamentally different algorithm;
thus, it is not addressed here. Use pymatgen's ``StructureMatcher`` if needed.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.canonicalize import canonical_surface_frame_rotation
from arcas.structures.structure_config import (
    EquivalenceConfig,
    StructureValidationConfig,
)

#: The ``reason`` value indicating where on the ladder the blockage first occurred.
REASONS = (
    "atom_count",  # Number of atoms differs
    "composition",  # The elemental composition (or element+tag) is different.
    "cell",  # The in-plane cell is different — basis reselection also leads here
    "thickness",  # The material thickness is different.
    "positions",  # Cannot map atoms to each other
    "periodic_cell",  # The material composition is the same, but the calculation cell (vacuum/PBC) differs.
    "atom_order",  # The cell is identical in size but has a different atomic order.
)


@dataclass(frozen=True, slots=True)
class SurfaceEquivalence:
    """Comparison of two surface structures. Contains a ladder of three cells and the rationale for its
    classification.

    Levels of equivalence
    ---------------------
    Strictly strengthens in the order: ``material_equivalent`` → ``cell_equivalent`` →
    ``identical``, and if an upper condition is true, all lower ones must also be true. **Which
    condition is evaluated is explicitly chosen by the caller.** `__bool__` is not defined
    intentionally. Using `if result:` hides which condition is being checked in the code.

    Fields
    ------
    material_equivalent
        Ignore vacuum representation and ask whether the material is the same. This corresponds
        to "are the surfaces the same?"
    cell_equivalent
        Whether the calculated cell (including vacuum thickness and PBC) is identical. Criterion
        for reusing calculated results.
    identical
        Preserves atomic order exactly. For reproducibility verification of calculations.
    reason
        The first point where the ladder stalled (:data:`REASONS` entry). Returns ``None`` if
        all three are True.
    mapping_error_A
        The maximum distance among corresponding atom pairs. Larger values indicate different
        structures. If correspondence is impossible, ``inf``.
    cell_gram_error_A2
        Maximum error when comparing the in-plane cell via the Gram matrix (`ab @ ab.T`). Since
        the Gram matrix is rotation-invariant, it only checks whether the in-plane lattice is
        the same, independent of coordinate system choice.
    full_cell_error_A
        Maximum absolute component difference between the two cells in the canonical frame.
        Compare the original simulation cells regardless of the transformation used to match the
        atoms.
    vacuum_difference_A
        The vacuum thickness difference between two structures (c_z - material thickness). Shows
        the reason why the structure is material-equivalent but not cell-equivalent.
    normal_reversed, inplane_c2_applied
        Actual deformation applied to align b with a.
    permutation
        The i-th atom in ``b`` corresponds to the permutation[i]-th atom in ``a``. This can be
        used when transferring atomic properties (such as force, tag, magmom) between
        structures. If the correspondence fails, returns ``None``.
    """

    material_equivalent: bool
    cell_equivalent: bool
    identical: bool

    reason: str | None
    mapping_error_A: float
    cell_gram_error_A2: float
    full_cell_error_A: float
    vacuum_difference_A: float

    normal_reversed: bool
    inplane_c2_applied: bool
    permutation: tuple[int, ...] | None

    #: Integer transformation ``N`` that maps the contracted basis of b to that of a. Returns
    #: ``None`` if the mapping fails. ``inplane_c2_applied`` is a special case where ``N ==
    #: -I``.
    inplane_transform: tuple[tuple[int, int], tuple[int, int]] | None = None
    #: Whether the determinant of ``N`` is -1 (in-plane mirror). True only when
    #: ``allow_inplane_mirror=True``.
    inplane_mirrored: bool = False


def _as_atoms(structure: Any) -> Atoms:
    """Unify ARCAS structure objects and raw ``Atoms`` into ``Atoms``.

    Structures read from the legacy DB are raw ``Atoms`` objects, not ARCAS objects. Since
    legacy comparison is one of the main purposes of this function, it accepts both.
    """

    if isinstance(structure, Atoms):
        return structure
    to_atoms = getattr(structure, "to_atoms", None)
    if callable(to_atoms):
        return to_atoms(copy=False)
    raise TypeError(
        "expected an ase.Atoms or an ARCAS structure with .to_atoms(), got "
        f"{type(structure).__name__}"
    )


def _label_codes(
    a_atoms: Atoms,
    b_atoms: Atoms,
    *,
    match_tags: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert atoms of two structures to dense integer labels for comparison.

    If ``match_tags=True``, the pair (atomic number, tag) is treated as a single label. This is
    necessary when adsorbates like CO on a carbide surface cannot be distinguished from surface
    carbon atoms based on element alone.

    Combines two structures into a single encoding, ensuring the same code is always assigned to
    the same (atomic number, tag).
    """

    def raw(atoms: Atoms) -> np.ndarray:
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        if not match_tags:
            return numbers[:, None]
        tags = np.asarray(atoms.get_tags(), dtype=np.int64)
        return np.stack([numbers, tags], axis=1)

    a_raw, b_raw = raw(a_atoms), raw(b_atoms)
    _, codes = np.unique(
        np.concatenate([a_raw, b_raw], axis=0), axis=0, return_inverse=True
    )
    codes = np.asarray(codes, dtype=np.int64).reshape(-1)
    return codes[: len(a_raw)], codes[len(a_raw) :]


def gauss_reduce_2d(matrix: np.ndarray) -> np.ndarray:
    """Reduce the 2D basis using Lagrange-Gauss contraction (of the two shortest vectors).

    Although there are infinitely many bases that generate the same lattice, the reduced Gram
    matrix is unique up to sign and order. Thus, after reduction, integer transformations can be
    searched within a range of ±2.
    """

    matrix = np.asarray(matrix, dtype=np.float64)
    u, v = matrix[0].copy(), matrix[1].copy()
    if u @ u > v @ v:
        u, v = v, u
    for _ in range(100):
        mu = round(float(u @ v) / float(u @ u))
        v = v - mu * u
        if u @ u <= v @ v:
            break
        u, v = v, u
    return np.array([u, v])


@functools.lru_cache(maxsize=8)
def _unimodular_candidates(transform_range: int) -> np.ndarray:
    """Return all 2×2 integer matrices with det = ±1, independent of gram, and compute them once for
    reuse.
    """

    span = range(-transform_range, transform_range + 1)
    matrices = [
        np.array(values, dtype=np.float64).reshape(2, 2)
        for values in itertools.product(span, repeat=4)
    ]
    return np.array([m for m in matrices if abs(round(float(np.linalg.det(m)))) == 1])


def inplane_isomorphisms(
    gram: np.ndarray,
    target: np.ndarray,
    *,
    config: EquivalenceConfig,
    allow_mirror: bool,
) -> tuple[list[np.ndarray], float]:
    """Return the integer transformation matrix N such that N · gram · Nᵀ = target with minimal
    residual.

    Parameters
    ----------
    gram
        **Reference (a)** Gram matrix of the contracted basis.
    target
        Gram matrix of the abbreviated basis **b**.
    allow_mirror
        Allow reflection (det(N) = -1) within the plane? Plane reflections are improper
        operations in 3D and generate mirror images; by default, they are disallowed, and only
        allowed when the property value and mirror image are equivalent, such as in γ.

    Returns
    -------
    (N list, minimum residual Å²). If the list is empty, the two facet lattices are different.
    The residual is also returned to indicate how misaligned they are, even when the list is
    empty.

    Notes
    -----
    The direction can be easily misinterpreted. Since the convention is ``b_j = Σ_i N_ji a_i``,
    in-plane coordinate transformation is given by ``uv_in_a = uv_b @ N``, and the left-hand
    side of the length preservation condition is the Gram matrix of **a**. Conversely, in highly
    symmetric lattices like cubic systems, identical structures are erroneously treated as
    different.
    """

    candidates = _unimodular_candidates(config.inplane_transform_range)
    products = np.einsum("kij,jl,kml->kim", candidates, gram, candidates)
    residuals = np.abs(products - target).reshape(len(candidates), -1).max(axis=1)
    hits = np.flatnonzero(residuals <= config.inplane_gram_tolerance_A2)
    output = [candidates[index] for index in hits]
    if not allow_mirror:
        output = [m for m in output if round(float(np.linalg.det(m))) == 1]
    # Try the identity (det=+1) instead of mirror symmetry, as it is closer to the trivial case.
    # The decision order is irrelevant, but we avoid explicitly reporting a mirror match.
    output.sort(
        key=lambda m: (
            -round(float(np.linalg.det(m))),
            float(np.abs(m - np.eye(2)).sum()),
        )
    )
    return output, float(residuals.min(initial=float("inf")))


def _canonical_frame(
    atoms: Atoms,
    *,
    validation_config: StructureValidationConfig,
    config: EquivalenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate the structure to the ARCAS canonical surface frame and return the (cell, positions).

    ⚠️ Handle orientation first: :func:`canonical_surface_frame_rotation` rotates ``a × b`` to
    +z, so a cell with ``(a, b)`` reversed (i.e., ``c·(a × b) < 0``) is flipped upside down by
    rotation alone. No atoms move, and while the vector assigned to ``a`` may differ, the
    surface is still classified as a different facet.

    So before rotation, swap the names of ``a`` and ``b``. This is a pure label exchange that
    leaves the lattice and atoms unchanged, and the remaining basis degrees of freedom are
    absorbed by :func:`inplane_isomorphisms`.
    """

    matrix = np.asarray(atoms.cell.array, dtype=np.float64)
    if float(np.dot(matrix[2], np.cross(matrix[0], matrix[1]))) < 0.0:
        matrix = matrix[[1, 0, 2]]
    rotation = canonical_surface_frame_rotation(
        matrix,
        validation_config=validation_config,
    )
    cell = (rotation @ matrix.T).T
    positions = (rotation @ np.asarray(atoms.positions, dtype=np.float64).T).T
    if abs(float(np.linalg.det(cell[:2, :2]))) < config.degenerate_area_tolerance_A2:
        raise ValueError("degenerate in-plane surface cell: cannot compare surfaces")
    return cell, positions


@dataclass(frozen=True, slots=True)
class PreparedSurface:
    """Structure preserved until comparison; reused when comparing the same structure.

    Rationale
    ---------
    :func:`surfaces_equivalent` rotates both structures into a canonical frame and reduces the
    basis upon each call. Comparing N structures results in O(N^2) repeated calculations. When
    comparing all structures within a batch as in termination duplicate removal, a single
    comparison per structure is sufficient.

    Experimental (40 facets, 29.1 cuts): Each pair in `_canonical_frame` occurred twice,
    accounting for 14%, and `inplane_isomorphisms` accounted for 7%.
    """

    atoms: Atoms
    cell: np.ndarray
    positions: np.ndarray
    basis: np.ndarray
    gram: np.ndarray
    extents: "SurfaceExtents"
    #: Sorted by atomic depth from top to bottom in ascending order. Used for preliminary
    #: classification before precise comparison.
    #: (:func:`profiles_may_match`).
    depth_profile: np.ndarray


def prepare_surface(
    structure: Any,
    *,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> PreparedSurface:
    """Prepare a structure as a :class:`PreparedSurface` (canonical frame + reduced basis)."""

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    atoms = _as_atoms(structure)
    cell, positions = _canonical_frame(atoms, validation_config=validation, config=cfg)
    basis = gauss_reduce_2d(cell[:2, :2])
    heights = positions[:, 2] if len(positions) else np.zeros(0)
    return PreparedSurface(
        atoms=atoms,
        cell=cell,
        positions=positions,
        basis=basis,
        gram=basis @ basis.T,
        extents=_extents(cell, positions),
        depth_profile=np.sort(heights.max() - heights) if len(heights) else heights,
    )


def profiles_may_match(
    left: PreparedSurface,
    right: PreparedSurface,
    *,
    config: EquivalenceConfig,
    allow_normal_reversal: bool,
) -> bool:
    """Determine whether two structures may be equivalent by comparing atomic heights at a fraction of
    the cost.

    Why heights suffice
    -------------------
    Rotation into the canonical frame, integer changes of in-plane basis and in-plane
    translation all preserve heights along the surface normal. Reject the pair early if the
    height distributions disagree.

    Why rounded hash buckets are unreliable
    ---------------------------------------
    Because the tolerance crosses a rounding boundary: even identical structures can have slight
    height differences, and if that difference exceeds the boundary, they are classified as
    different structures (observed: 2 cases out of 1,989 classes). Thus, aligned arrays are
    directly compared within the tolerance range.

    Why sorted arrays can be compared element by element
    ----------------------------------------------------
    If atoms in two structures correspond in a 1:1 ratio within `position_tolerance_A`, then the
    aligned height array also lies element-wise within the tolerance (alignment is
    L∞-1-Lipschitz). Depth is defined as `ceiling - height`, and since ceiling-side errors are
    incurred once, the width is doubled.

    Parameters
    ----------
    left, right
        Two :class:`PreparedSurface` to compare.
    config
        Reads the ``position_tolerance_A`` here.
    allow_normal_reversal
        If true, also considers the flipped version of ``right`` in the up-down direction.

    Returns
    -------
    If ``False``, the two structures are **definitely different**. If ``True``, it does not mean
    they are equal—only that a detailed comparison is warranted, as in-plane arrangements are
    not reflected in height.
    """

    a, b = left.depth_profile, right.depth_profile
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    band = 2.0 * config.position_tolerance_A
    if float(np.abs(a - b).max()) <= band:
        return True
    if not allow_normal_reversal:
        return False
    # Reversing swaps "depth measured from ceiling" with "height measured from floor".
    flipped = right.extents.material_thickness_A - b[::-1]
    return float(np.abs(a - flipped).max()) <= band


@dataclass(frozen=True, slots=True)
class SurfaceExtents:
    """Dimensions of a surface structure along the normal in the canonical frame.

    material_thickness_A
        Distance along the normal direction from the lowest to the highest atom. The actual
        thickness occupied by the real material.
    cell_height_A
        The normal component of the c-vector, |c_z|, representing the height of the entire
        calculated cell.
    vacuum_A
        ``cell_height_A - material_thickness_A``. The remaining empty space above and below the
        material.
    """

    material_thickness_A: float
    cell_height_A: float
    vacuum_A: float


def surface_extents(
    structure: Any,
    *,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> SurfaceExtents:
    """Determine the material slab thickness and vacuum thickness.

    First rotates the system into the ARCAS canonical frame to obtain values independent of
    coordinate system. It is important to note that the magnitude of the cell vector |c| and the
    actual height c_z in a tilted cell are different—this function always measures the
    **height**.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    atoms = _as_atoms(structure)
    cell, positions = _canonical_frame(atoms, validation_config=validation, config=cfg)
    return _extents(cell, positions)


def _extents(cell: np.ndarray, positions: np.ndarray) -> SurfaceExtents:
    """Measure dimensions in the canonical frame without rotating the coordinates again."""

    thickness = float(np.ptp(positions[:, 2])) if len(positions) else 0.0
    height = abs(float(cell[2, 2]))
    return SurfaceExtents(
        material_thickness_A=thickness,
        cell_height_A=height,
        vacuum_A=height - thickness,
    )


def _integer_determinant(matrix: np.ndarray | None) -> int:
    """Return the determinant of a 2×2 integer transformation matrix. Since all components are
    integers, the value is exactly ``+1`` or ``-1``.

    None (no transformation = identity) is treated as +1.
    """

    if matrix is None:
        return 1
    return int(round(float(matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0])))


def _variant_coordinates(
    basis: np.ndarray,
    positions: np.ndarray,
    *,
    reversed_normal: bool,
    transform: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert canonical coordinates to in-plane fractional coordinates and depth below the surface.

    - ``basis`` is the reduced in-plane basis (2×2 Cartesian) of the structure. Since reduction
      is performed first, basis reselection does not mix with uv representation.
    - ``uv`` is wrapped to ``[0, 1)`` to reflect the periodicity of in-plane translations.
    - ``transform`` is an integer transformation ``N`` that maps the candidate's basis to the
      reference basis (``uv_in_a = uv_b @ N``). The reference side is set to ``None``. The old
      ``inplane_c2=True`` corresponds to ``N = -I``.
    - ``depth`` is the distance measured from the surface downward, a relative position based on
      the surface rather than an absolute vacuum position, so normal-direction translations are
      automatically ignored.
    - If ``reversed_normal`` is True, the slab is flipped from bottom to top, reversing the
      up-down orientation.
    """

    uv = positions[:, :2] @ np.linalg.inv(basis)
    if transform is not None:
        uv = uv @ transform
    uv = uv - np.floor(uv)
    z = positions[:, 2]
    depth = (z - float(z.min())) if reversed_normal else (float(z.max()) - z)
    return uv, depth


def _pair_distances(
    cand_uv: np.ndarray,
    cand_depth: np.ndarray,
    ref_uv: np.ndarray,
    ref_depth: np.ndarray,
    translation: np.ndarray,
    ref_ab: np.ndarray,
) -> np.ndarray:
    """Construct a candidate versus reference atomic distance matrix considering in-plane periodicity."""

    duv = cand_uv[:, None, :] + translation - ref_uv[None, :, :]
    duv -= np.round(duv)  # Selects the nearest periodic image
    dxy = duv @ ref_ab
    dd = cand_depth[:, None] - ref_depth[None, :]
    return np.sqrt(np.sum(dxy * dxy, axis=2) + dd * dd)


def _mapping_error(
    ref_codes: np.ndarray,
    ref_uv: np.ndarray,
    ref_depth: np.ndarray,
    ref_ab: np.ndarray,
    cand_codes: np.ndarray,
    cand_uv: np.ndarray,
    cand_depth: np.ndarray,
    *,
    tolerance: float,
) -> tuple[float, np.ndarray | None]:
    """Match atoms between two structures and return the corresponding pairs along with the worst-case
    distance.

    Tries the cheaper option first in two steps.

    1. **Order-preserving matching** — Assumes atomic order is already identical and only
       translates the first atom to align parallelly. O(N). Structural matches created
       internally in ARCAS typically end here.
    2. **Hungarian matching** — If one fails, it solves the optimal assignment element by
       element, where the anchor is chosen as the **rarest element**, since the number of
       possible translations to try is reduced to the count of that element.
    """

    if len(ref_codes) == 0:
        return 0.0, np.empty(0, dtype=np.int64)

    if np.array_equal(ref_codes, cand_codes):
        translation = ref_uv[0] - cand_uv[0]
        distances = _pair_distances(
            cand_uv, cand_depth, ref_uv, ref_depth, translation, ref_ab
        )
        ordered = float(np.diagonal(distances).max(initial=0.0))
        if ordered <= tolerance:
            return ordered, np.arange(len(ref_codes), dtype=np.int64)
    else:
        ordered = float("inf")

    species = np.unique(ref_codes)
    anchor_code = min(
        species, key=lambda code: int(np.count_nonzero(ref_codes == code))
    )
    candidate_anchor = int(np.flatnonzero(cand_codes == anchor_code)[0])

    best = ordered
    best_permutation: np.ndarray | None = (
        np.arange(len(ref_codes), dtype=np.int64) if np.isfinite(ordered) else None
    )
    from scipy.optimize import linear_sum_assignment

    for reference_anchor in np.flatnonzero(ref_codes == anchor_code):
        translation = ref_uv[reference_anchor] - cand_uv[candidate_anchor]
        permutation = np.empty(len(ref_codes), dtype=np.int64)
        worst = 0.0
        complete = True
        for code in species:
            ref_indices = np.flatnonzero(ref_codes == code)
            cand_indices = np.flatnonzero(cand_codes == code)
            distances = _pair_distances(
                cand_uv[cand_indices],
                cand_depth[cand_indices],
                ref_uv[ref_indices],
                ref_depth[ref_indices],
                translation,
                ref_ab,
            )
            rows, columns = linear_sum_assignment(distances)
            permutation[cand_indices[rows]] = ref_indices[columns]
            worst = max(worst, float(distances[rows, columns].max(initial=0.0)))
            if worst >= best:
                # Worse than the best so far. No need to optimize the remaining elements.
                complete = False
                break
        if complete and worst < best:
            best, best_permutation = worst, permutation
        if best <= tolerance:
            break
    return best, best_permutation


def surfaces_equivalent(
    a: Any,
    b: Any,
    *,
    allow_normal_reversal: bool = False,
    allow_inplane_mirror: bool = False,
    match_tags: bool = False,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> SurfaceEquivalence:
    """Determine whether two surface structures represent the same physical surface.

    Parameters
    ----------
    a, b
        Two structures to compare. Accepts ARCAS surface structure objects such as
        :class:`~arcas.structures.SlabUnit`, :class:`~arcas.structures.Slab`, or
        ``AdsorbateSlab``, or raw ``ase.Atoms``. **a is the reference and b is adjusted to match
        a.**
    allow_normal_reversal
        Whether to allow flipping up and down. Set to ``True`` only in γ comparisons. Default
        ``False`` preserves the ceiling (refer to the equivalence class table in the module
        docstring).
    allow_inplane_mirror
        Whether to consider mirror images (det(N) = -1) as the same surface; mirror images
        generate improper chiral surfaces in 3D and thus default to False. Face basis
        reselection (a↔b exchange, shear) is always allowed regardless of det = +1.
    match_tags
        Should both the element and the ASE tag be identical to consider atoms equivalent?
        Required for comparing AdsorbateSlab.
    config, validation_config
        Set tolerance. If None, reads from default YAML. It's faster to create once and pass it
        when comparing multiple pairs.

    Returns
    -------
    :class:`SurfaceEquivalence`. Encapsulates a ladder of three cells and the criteria for
    determination.

    Raises
    ------
    If the area of the in-plane cell is effectively zero, it is impossible to generate
    fractional coordinates, raising a ``ValueError``. This indicates "uncomparable input" rather
    than a different structure, so it is not suppressed in the verdict.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    return _compare(
        prepare_surface(a, config=cfg, validation_config=validation),
        prepare_surface(b, config=cfg, validation_config=validation),
        allow_normal_reversal=allow_normal_reversal,
        allow_inplane_mirror=allow_inplane_mirror,
        match_tags=match_tags,
        config=cfg,
    )


def _compare(
    a_prepared: PreparedSurface,
    b_prepared: PreparedSurface,
    *,
    allow_normal_reversal: bool,
    allow_inplane_mirror: bool,
    match_tags: bool,
    config: EquivalenceConfig,
    transforms: "list[np.ndarray] | None" = None,
    gram_residual: float | None = None,
) -> SurfaceEquivalence:
    """Compare two prepared structures — the core of :func:`surfaces_equivalent`.

    If ``transforms`` are provided, the in-plane integer transformation search is skipped
    because the structures within a batch share the same cell (e.g., multiple cuts from a single
    OrientedBulk), leading to identical search results each time.
    """

    cfg = config
    a_atoms, b_atoms = a_prepared.atoms, b_prepared.atoms

    def outcome(
        reason: str | None,
        *,
        material: bool = False,
        cell: bool = False,
        identical: bool = False,
        mapping_error: float = float("inf"),
        gram_error: float = float("inf"),
        cell_error: float = float("inf"),
        vacuum_difference: float = float("nan"),
        reversed_normal: bool = False,
        transform: np.ndarray | None = None,
        permutation: np.ndarray | None = None,
    ) -> SurfaceEquivalence:
        matrix = None if transform is None else np.asarray(transform, dtype=np.float64)
        return SurfaceEquivalence(
            material_equivalent=material,
            cell_equivalent=cell,
            identical=identical,
            reason=reason,
            mapping_error_A=mapping_error,
            cell_gram_error_A2=gram_error,
            full_cell_error_A=cell_error,
            vacuum_difference_A=vacuum_difference,
            normal_reversed=reversed_normal,
            # Previous vocabulary preservation: in-plane C2 rotation occurs when N = -I.
            inplane_c2_applied=bool(
                matrix is not None and np.array_equal(matrix, -np.eye(2))
            ),
            permutation=None
            if permutation is None
            else tuple(int(i) for i in permutation),
            inplane_transform=(
                None
                if matrix is None
                else tuple(tuple(int(v) for v in row) for row in matrix)
            ),
            # Is the full operation improper (mirror-like)? Flipping inherently introduces a
            # facet determinant of -1, so merely checking the determinant is insufficient; the
            # flip sign must be multiplied in.
            #   No flip + det=-1 → mirror image; flip + det=-1 → physical flip; no flip + det=+1
            #   → rotation; flip + det=+1 → mirror image
            inplane_mirrored=bool(
                matrix is not None
                and _integer_determinant(matrix) * (-1 if reversed_normal else 1) == -1
            ),
        )

    # 1. Low-cost barrier: atomic count and configuration
    if len(a_atoms) != len(b_atoms):
        return outcome("atom_count")
    a_codes, b_codes = _label_codes(a_atoms, b_atoms, match_tags=match_tags)
    if not np.array_equal(np.sort(a_codes), np.sort(b_codes)):
        return outcome("composition")

    # Compare the canonical frames and unit cells.
    a_cell, a_positions = a_prepared.cell, a_prepared.positions
    b_cell, b_positions = b_prepared.cell, b_prepared.positions
    a_basis, b_basis = a_prepared.basis, b_prepared.basis
    # Surface lattice comparison. Gram is rotation invariant but not basis invariant; thus, we
    # first reduce, and then absorb remaining sign and order degrees of freedom via integer
    # transformations.
    if transforms is None:
        transforms, gram_error = inplane_isomorphisms(
            a_prepared.gram,
            b_prepared.gram,
            config=cfg,
            # If inversion is allowed, a det=-1 transformation is also required because physical
            # inversion involves in-plane reflection (see module docstring). This is a separate
            # reason from mirror symmetry allowance.
            allow_mirror=allow_inplane_mirror or allow_normal_reversal,
        )
    else:
        gram_error = 0.0 if gram_residual is None else gram_residual
    full_cell_error = float(np.max(np.abs(a_cell - b_cell)))
    same_pbc = bool(np.array_equal(np.asarray(a_atoms.pbc), np.asarray(b_atoms.pbc)))

    a_extents, b_extents = a_prepared.extents, b_prepared.extents
    vacuum_difference = abs(a_extents.vacuum_A - b_extents.vacuum_A)

    if not transforms:
        return outcome(
            "cell",
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
        )
    if (
        abs(a_extents.material_thickness_A - b_extents.material_thickness_A)
        > cfg.position_tolerance_A
    ):
        return outcome(
            "thickness",
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
        )

    # Tries one deformation at a time to align atoms; deformations form the product set of (flip
    # up-down) × (integer in-plane transformation N), where N includes identity, previous
    # in-plane C2 rotation (-I), and basis reselection (a↔b exchange, shear).
    a_uv, a_depth = _variant_coordinates(a_basis, a_positions, reversed_normal=False)
    reversals: Sequence[bool] = (False, True) if allow_normal_reversal else (False,)

    best_error = float("inf")
    best: tuple[bool, np.ndarray | None, np.ndarray | None] = (False, None, None)
    for reversed_normal in reversals:
        # When inverted, the in-plane orientation also reverses, ensuring the overall
        # transformation is a proper rotation. This pair is only unpaired when mirror
        # reflections are allowed.
        required_determinant = -1 if reversed_normal else 1
        for transform in transforms:
            if (
                not allow_inplane_mirror
                and _integer_determinant(transform) != required_determinant
            ):
                continue
            b_uv, b_depth = _variant_coordinates(
                b_basis,
                b_positions,
                reversed_normal=reversed_normal,
                transform=transform,
            )
            error, permutation = _mapping_error(
                a_codes,
                a_uv,
                a_depth,
                a_basis,
                b_codes,
                b_uv,
                b_depth,
                tolerance=cfg.position_tolerance_A,
            )
            if error < best_error:
                best_error, best = error, (reversed_normal, transform, permutation)
            if best_error <= cfg.position_tolerance_A:
                break
        if best_error <= cfg.position_tolerance_A:
            break
    reversed_normal, transform, permutation = best

    material = best_error <= cfg.position_tolerance_A
    if not material:
        return outcome(
            "positions",
            mapping_error=best_error,
            gram_error=gram_error,
            cell_error=full_cell_error,
            vacuum_difference=vacuum_difference,
            reversed_normal=reversed_normal,
            transform=transform,
            permutation=permutation,
        )

    # Compare the simulation cells and atom order.
    # ─────────────────────────────────
    cell_equivalent = full_cell_error <= cfg.cell_tolerance_A and same_pbc
    identical = bool(
        cell_equivalent
        and permutation is not None
        and np.array_equal(permutation, np.arange(len(a_atoms)))
        and float(np.max(np.abs(a_positions - b_positions), initial=0.0))
        <= cfg.identical_tolerance_A
        and full_cell_error <= cfg.identical_tolerance_A
    )
    reason = (
        None
        if identical
        else ("periodic_cell" if not cell_equivalent else "atom_order")
    )
    return outcome(
        reason,
        material=True,
        cell=cell_equivalent,
        identical=identical,
        mapping_error=best_error,
        gram_error=gram_error,
        cell_error=full_cell_error,
        vacuum_difference=vacuum_difference,
        reversed_normal=reversed_normal,
        transform=transform,
        permutation=permutation,
    )


def deduplicate_surfaces(
    structures: "Sequence[Any]",
    *,
    allow_normal_reversal: bool = False,
    allow_inplane_mirror: bool = False,
    match_tags: bool = False,
    config: EquivalenceConfig | None = None,
    validation_config: StructureValidationConfig | None = None,
) -> tuple[list[int], dict[int, int]]:
    """Select only physically distinct structures.

    Parameters
    ----------
    structures
        Structures to be compared within the same group. Can be ``Atoms`` or ARCAS structure
        objects.

    Behavior
    --------
    Iterates over the structure from front to back, comparing each entry with existing
    representatives; if equivalent, assigns it to the representative, otherwise creates a new
    one. The determination is identical to :func:`surfaces_equivalent`—it calls the same
    ``_compare`` method.

    One-time work
    -------------
    - Canonicalize and reduce the basis once per structure (:class:`PreparedSurface`).
    - In-plane integer transformation search: **once per Gram pair**. The cuts of a single
      OrientedBulk all share the same cell and thus terminate once per group.

    Skipping redundant comparisons
    ------------------------------
    For each pair, first checks atomic heights using :func:`profiles_may_match`. If heights
    differ, the structures cannot be equivalent, and precise comparison is skipped. The judgment
    result remains unchanged, only the number of comparisons is reduced (measured: 22.7 → 6.3
    comparisons per facet).

    Returns
    -------
    (list of representative indices, {index: representative index}). A representative index is
    also assigned to itself.
    """

    cfg = config or EquivalenceConfig.from_yaml()
    validation = validation_config or StructureValidationConfig.from_yaml()
    prepared = [
        prepare_surface(structure, config=cfg, validation_config=validation)
        for structure in structures
    ]

    cache: dict[tuple, tuple[list[np.ndarray], float]] = {}

    def transforms_for(left: PreparedSurface, right: PreparedSurface):
        # Rounds grams to kilograms; if the weight mismatch occurs, it only retries once, which
        # is safe (the actual Gram value is always used for judgment).
        key = (
            tuple(np.round(left.gram, 9).ravel()),
            tuple(np.round(right.gram, 9).ravel()),
        )
        if key not in cache:
            cache[key] = inplane_isomorphisms(
                left.gram,
                right.gram,
                config=cfg,
                # Inversion involves facet reflection, so det=-1 transformation must also be
                # considered. Ultimately, `_compare` selects the appropriate det based on
                # whether inversion is applied.
                allow_mirror=allow_inplane_mirror or allow_normal_reversal,
            )
        return cache[key]

    representatives: list[int] = []
    owner: dict[int, int] = {}
    for index, candidate in enumerate(prepared):
        for kept in representatives:
            # Precise comparisons take milliseconds, while height pre-classification takes
            # microseconds. Definitely, removing other pairs first keeps the judgment unchanged
            # but reduces the number of comparisons per group.
            if not profiles_may_match(
                prepared[kept],
                candidate,
                config=cfg,
                allow_normal_reversal=allow_normal_reversal,
            ):
                continue
            transforms, residual = transforms_for(prepared[kept], candidate)
            if _compare(
                prepared[kept],
                candidate,
                allow_normal_reversal=allow_normal_reversal,
                allow_inplane_mirror=allow_inplane_mirror,
                match_tags=match_tags,
                config=cfg,
                transforms=transforms,
                gram_residual=residual,
            ).material_equivalent:
                owner[index] = kept
                break
        else:
            representatives.append(index)
            owner[index] = index
    return representatives, owner
