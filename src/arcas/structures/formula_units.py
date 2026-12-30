"""Engine used jointly by flake and particle builders for cutting finite structures.

Responsibilities
----------------
1. **Pure translation** — translational symmetry that overlaps with itself without rotation
   (including centering).
2. **Chemical formula unit grouping** — Periodic cell atoms are grouped as "unit-centered atom +
   constituent atoms". Cutting at the unit-centered position yields a composition that is an
   integer multiple of the bulk chemical formula, regardless of shape.
3. **Unit cell expansion** — places constituent atoms in the same relative position at each
   uniform unit cell center to form a finite structure.
4. **Composition tuning (trim)** — After cutting at the atomic level, removes remaining elements
   starting from those with the lowest coordination number.
5. Common utilities such as coordination number, bonding clusters, and vacuum boxes.

Term: "unit center" refers to one reference atom of the elemental species per chemical formula
unit. This is a distinct concept from the "anchor" point of a placement.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Literal

import numpy as np
from ase import Atoms
from ase.geometry import get_distances
from ase.neighborlist import natural_cutoffs, neighbor_list
from scipy.optimize import linear_sum_assignment

from arcas.structures.base import composition_of
from arcas.structures.structure_config import BulkConfig

#: Atom array name (common for flake and particle).
UNIT_ARRAY = "unit_index"
UNIT_CENTER_ARRAY = "is_unit_center"
PARENT_UID_ARRAY = "parent_atom_uid"

Stoichiometry = Literal["units", "trim", "none"]
#: Extra freedom (Å) in the periodic direction of the temporary cell. Used for neighbor search
#: and does not affect the resulting distances.
_CELL_MARGIN_A = 10.0
STOICHIOMETRY_MODES = ("units", "trim", "none")


# Common helper
def reduced_composition(symbols) -> dict[str, int]:
    """Return the integer ratio of elements divided by their greatest common divisor. Example: Zr4O8 →
    {O: 2, Zr: 1}.
    """

    counts = composition_of(symbols)
    divisor = 0
    for count in counts.values():
        divisor = gcd(divisor, count)
    return {s: c // divisor for s, c in counts.items()}


def unit_symbol_candidates(symbols) -> list[str]:
    """Return exactly one element per chemical formula unit (unit-cell centered candidate)."""

    counts = composition_of(symbols)
    units = 0
    for count in counts.values():
        units = gcd(units, count)
    return [s for s, c in counts.items() if c == units]


def reference_symbol(atoms: Atoms, requested: str | None = None) -> str:
    """Return a reference element defined by shape, spacing, and orientation.

    If `requested` is specified, use that element (must be present in the structure). Otherwise,
    use the element with the highest atomic number among one element per unit cell; if no such
    element exists, use the heaviest element.
    """

    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    if requested is not None:
        if requested not in set(symbols.tolist()):
            raise ValueError(f"{requested!r} is not in the structure")
        return requested
    z_of = {str(s): int(z) for s, z in zip(symbols, atoms.numbers, strict=True)}
    pool = unit_symbol_candidates(symbols) or sorted(z_of)
    return max(pool, key=lambda s: (z_of[s], s))


def box_in_vacuum(atoms: Atoms, vacuum_A: float) -> np.ndarray:
    """Enclose in a cubic box with atomic-scale size plus vacuum_A (total vacuum) and perform in-place
    correction.

    Inputs: a finite structure `atoms`, and total vacuum padding `vacuum_A` (Å, added equally on
    both sides). Outputs: the applied translation vector (Å). Periodic boundary conditions (PBC)
    are all enabled (per ARCAS structure object convention).
    """

    lo, hi = atoms.positions.min(axis=0), atoms.positions.max(axis=0)
    atoms.set_cell(np.diag(hi - lo + float(vacuum_A)))
    shift = float(vacuum_A) / 2.0 - lo
    atoms.translate(shift)
    atoms.pbc = True
    return shift


def coordination_numbers(atoms: Atoms, *, bond_scale: float) -> np.ndarray:
    """Return the number of neighbors per atom. Directions where ``atoms.pbc`` is enabled include
    periodic images.

    Neighbors are within the ASE natural cutoff (sum of covalent radii) multiplied by
    ``bond_scale``. Returns: ``(n,)`` integer array. Finite structures are processed with
    ``pbc`` off (structures enclosed in a box use PBC and may have images counted as neighbors
    if vacuum is too small).
    """

    work = _with_finite_cell(atoms)
    cutoffs = natural_cutoffs(work, mult=float(bond_scale))
    first = neighbor_list("i", work, cutoffs)
    return np.bincount(first, minlength=len(work))


def bonded_components(atoms: Atoms, *, bond_scale: float) -> np.ndarray:
    """Return the atom group number connected by bonds (grouped by average z-coordinate, lowest first,
    0, 1, …). Bonds exist along periodic directions.

    Bond identification is the same as :func:`coordination_numbers`. Returns: ``(n,)`` integer
    array. Used for vdW layer identification (flake ``layer`` thickness,
    :func:`~arcas.structures.slicing.slice_slab_unit` check).
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    work = _with_finite_cell(atoms)
    cutoffs = natural_cutoffs(work, mult=float(bond_scale))
    first, second = neighbor_list("ij", work, cutoffs)
    graph = coo_matrix(
        (np.ones(len(first)), (first, second)), shape=(len(work), len(work))
    )
    _, labels = connected_components(graph, directed=False)
    mean_z = {
        label: work.positions[labels == label, 2].mean()
        for label in set(labels.tolist())
    }
    order = {
        label: rank
        for rank, label in enumerate(sorted(mean_z, key=lambda k: (mean_z[k], k)))
    }
    return np.array([order[label] for label in labels], dtype=int)


def _with_finite_cell(atoms: Atoms) -> Atoms:
    """Insert a cell covering atomic range in the direction where the period has ended and move atoms
    into it, creating a copy (for ASE neighbor search efficiency).

    If atoms are outside the cell (negative coordinates), ASE neighbor search becomes hundreds
    of times slower. Translation is only by translation, so distances remain the same.
    """

    work = atoms.copy()
    cell = np.asarray(work.cell.array, dtype=float).copy()
    if len(work) == 0:
        return work
    span = np.ptp(work.positions, axis=0) + _CELL_MARGIN_A
    for axis in range(3):
        if not work.pbc[axis]:
            if np.linalg.norm(cell[axis]) < span[axis]:
                cell[axis] = np.eye(3)[axis] * span[axis]
            work.positions[:, axis] -= (
                work.positions[:, axis].min() - _CELL_MARGIN_A / 2.0
            )
    work.set_cell(cell, scale_atoms=False)
    return work


# Pure translational
def pure_translations(atoms: Atoms, *, config: BulkConfig) -> np.ndarray:
    """Return the fractional translation of a periodic structure that overlaps with itself without
    rotation, excluding lattice vectors and identity, as a component in [0, 1).

    Parameters
    ----------
    atoms
        Periodic structure. Even if it has a non-periodic direction, it is considered and
        analyzed as a 3D periodic system.
    config
        Allows space group tolerance (:class:`BulkConfig`). The caller only modifies the length
        tolerance in the structure configuration (e.g., ``slab_unit.structure_config.bulk``).
        Analysis uses the ARCAS common path
        :func:`arcas.structures.symmetry.make_spacegroup_analyzer`.

    Returns
    -------
    Translation of (n, 3) fractional translation. If not specified, (0, 3).

    Notes
    -----
    Does not account for charge or magnetic moment based on element alone; in structures where
    magnetic moments break translational symmetry, such as antiferromagnetic ordering, excessive
    translational symmetry is introduced compared to reality.
    """

    from pymatgen.io.ase import AseAtomsAdaptor

    from arcas.structures.symmetry import make_spacegroup_analyzer

    periodic = atoms.copy()
    periodic.pbc = True
    structure = AseAtomsAdaptor.get_structure(periodic)
    operations = make_spacegroup_analyzer(
        structure, config=config
    ).get_symmetry_operations(cartesian=False)
    out: list[np.ndarray] = []
    for operation in operations:
        if not np.allclose(operation.rotation_matrix, np.eye(3)):
            continue
        t = np.mod(operation.translation_vector, 1.0)
        t = np.where(np.isclose(t, 1.0, atol=1e-6), 0.0, t)
        if np.allclose(t, 0.0, atol=1e-6) or any(
            np.allclose(t, u, atol=1e-6) for u in out
        ):
            continue
        out.append(t)
    return np.array(out, dtype=float).reshape(-1, 3)


# Chemical formula unit
@dataclass(frozen=True)
class FormulaUnits:
    """A chemical formula unit of periodic cell atoms.

    Attributes
    ----------
    unit_symbol
        Unit-centered element (exactly one per unit cell).
    unit_of
        Atomic index of the center atom of a unit cell (based on input ``Atoms``). The unit cell
        center is itself.
    offset
        Per-atom vector from unit cell center to this atom (Å, minimum image).
    max_radius_A
        The maximum distance between atoms in the unit cell (Å).
    """

    unit_symbol: str
    unit_of: np.ndarray
    offset: np.ndarray
    max_radius_A: float

    @property
    def centers(self) -> np.ndarray:
        """Return the atom index centered at the unit cell in ascending order."""

        return np.flatnonzero(self.unit_of == np.arange(len(self.unit_of)))

    @classmethod
    def atomwise(cls, atoms: Atoms, unit_symbol: str) -> "FormulaUnits":
        """View atoms individually in a bundle (trim, none mode). Unit-centered = all atoms."""

        return cls(unit_symbol, np.arange(len(atoms)), np.zeros((len(atoms), 3)), 0.0)


def assign_formula_units(
    atoms: Atoms,
    *,
    groups: np.ndarray | None = None,
    unit_symbol: str | None = None,
    max_unit_radius_A: float,
) -> FormulaUnits:
    """Bundle periodic cell atoms into chemical formula units.

    Parameters
    ----------
    atoms
        Periodic cell. Directions where ``atoms.pbc`` is enabled compute distance using the
        minimum image convention.
    groups
        Atomic group number (e.g., vdW layer). Groups atoms only within the same group. If None,
        all atoms belong to a single group.
    unit_symbol
        Element at the unit cell center. If None, the element with the highest atomic number
        among the elements present per unit cell.
    max_unit_radius_A
        Maximum allowed distance from the unit cell center to constituent atoms (Å).

    Behavior
    --------
    For each element, find a one-to-one correspondence (Hungarian matching) between the position
    replicated (element count / unit count) times at the unit center and the minimal sum of
    distances among the element atoms, resulting in all units having the same composition.

    Raises
    ------
    The group is not stoichiometric, lacks one element per unit (e.g., Fe₃O₄), or the
    corresponding distance exceeds the upper limit.
    ``ValueError``.
    """

    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    group_ids = (
        np.zeros(len(atoms), dtype=int)
        if groups is None
        else np.asarray(groups, dtype=int)
    )
    overall = reduced_composition(symbols)
    unit_of = np.full(len(atoms), -1, dtype=int)
    offset = np.zeros((len(atoms), 3))
    chosen = unit_symbol
    for group in np.unique(group_ids):
        members = np.flatnonzero(group_ids == group)
        local = composition_of(symbols[members])
        if reduced_composition(symbols[members]) != overall:
            raise ValueError(
                f"group {int(group)} has composition {local}, not a multiple of the formula {overall}"
            )
        candidates = unit_symbol_candidates(symbols[members])
        if chosen is None:
            if not candidates:
                raise ValueError(
                    f"no element occurs exactly once per formula unit ({local}); use stoichiometry='trim'"
                )
            z_of = {str(s): int(z) for s, z in zip(symbols, atoms.numbers, strict=True)}
            chosen = max(candidates, key=lambda s: (z_of[s], s))
        elif chosen not in candidates:
            raise ValueError(
                f"unit_symbol {chosen!r} must occur exactly once per formula unit; candidates are {candidates}"
            )
        centers = members[symbols[members] == chosen]
        unit_of[centers] = centers
        for other in sorted(set(local) - {chosen}):
            targets = members[symbols[members] == other]
            slots = np.repeat(centers, len(targets) // len(centers))
            vectors, distances = get_distances(
                atoms.positions[slots],
                atoms.positions[targets],
                cell=atoms.cell,
                pbc=atoms.pbc,
            )
            row, col = linear_sum_assignment(distances)
            unit_of[targets[col]] = slots[row]
            offset[targets[col]] = vectors[row, col]
    radius = float(np.linalg.norm(offset, axis=1).max()) if len(atoms) else 0.0
    if radius > max_unit_radius_A:
        raise ValueError(
            f"formula-unit assignment reaches {radius:.2f} Å > max_unit_radius_A {max_unit_radius_A:.2f} Å; "
            "the unit is not local (often the termination cuts through a bonded layer). Choose another "
            "termination, use stoichiometry='trim', or choose unit_symbol explicitly"
        )
    return FormulaUnits(
        unit_symbol=str(chosen), unit_of=unit_of, offset=offset, max_radius_A=radius
    )


def expand_units(
    points: np.ndarray,
    owners: np.ndarray,
    units: FormulaUnits,
    numbers: np.ndarray,
    *,
    tags: dict[str, np.ndarray] | None = None,
) -> tuple[Atoms, np.ndarray]:
    """Place unit cells at each chosen unit-centered position to form a finite structure.

    Parameters
    ----------
    points
        Positions of atoms at the centered unit cell ``(n, 3)`` (including lattice image).
    owners
        Each point indicates which cell atom (unit cell centered) it belongs to ``(n,)``.
    units
        :class:`FormulaUnits`.
    numbers
        Atomic number of the cell atom.
    tags
        Additional integer array ``{name: (n,)}`` (e.g., slice number) attached to each point.
        Copied directly to the constituent atoms.

    Returns
    -------
    (Atoms, source). source is the atomic index within the unit cell (for tracking). It is
    attached to arrays unit_index, is_unit_center, and tags.
    """

    members_of = {int(c): np.flatnonzero(units.unit_of == c) for c in np.unique(owners)}
    out_numbers, out_positions, out_unit, out_center, out_source = [], [], [], [], []
    extra = {name: [] for name in (tags or {})}
    for unit, (point, owner) in enumerate(zip(points, owners, strict=True)):
        for member in members_of[int(owner)]:
            out_numbers.append(int(numbers[member]))
            out_positions.append(point + units.offset[member])
            out_unit.append(unit)
            out_center.append(bool(member == owner))
            out_source.append(int(member))
            for name in extra:
                extra[name].append(int(tags[name][unit]))
    atoms = Atoms(numbers=out_numbers, positions=np.array(out_positions).reshape(-1, 3))
    atoms.new_array(UNIT_ARRAY, np.array(out_unit, dtype=int))
    atoms.new_array(UNIT_CENTER_ARRAY, np.array(out_center, dtype=bool))
    for name, values in extra.items():
        atoms.new_array(name, np.array(values, dtype=int))
    return atoms, np.array(out_source, dtype=int)


#: Atomic arrangement not moved by truncating the structure: newly created ones (number and
#: position), meaning changes (surface tag, momentum), or renamed ones (atom_uid →
#: parent_atom_uid).
_NOT_CARRIED = frozenset(
    {"numbers", "positions", "tags", "momenta", "atom_uid", PARENT_UID_ARRAY}
)


def carry_arrays(target: Atoms, parent: Atoms, source: np.ndarray) -> None:
    """Cut the atomic arrangement of the parent supercell to form a new structure (in-place
    modification).

    Parameters
    ----------
    target
        Structure created using :func:`expand_units`.
    parent
        The parent cell referenced by atomic index ``source``.
    source
        ``target`` parent atom index per atom.

    Behavior
    --------
    The ``atom_uid`` (or ``parent_atom_uid`` of the parent) is transferred to
    ``parent_atom_uid``, and the remaining array attached to the atom is relocated with the same
    name. Surface ``tags`` and ``momenta`` are not moved.
    """

    uids = parent.arrays.get("atom_uid", parent.arrays.get(PARENT_UID_ARRAY))
    if uids is not None:
        target.new_array(PARENT_UID_ARRAY, np.asarray(uids)[source])
    for name, values in parent.arrays.items():
        if name not in _NOT_CARRIED and name not in target.arrays:
            target.new_array(name, np.asarray(values)[source])


# --------------------------------------------------------------------------- trim
def trim_to_stoichiometry(
    atoms: Atoms,
    composition: dict[str, int],
    *,
    center: np.ndarray,
    bond_scale: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Trim atoms to align the composition with an integer multiple of `composition`.

    Parameters
    ----------
    atoms
        A finite structure truncated at the atomic scale.
    composition
        Target stoichiometry (e.g., {"Zr": 1, "O": 2}).
    center
        Structure-centered (coordinates like ``atoms``). Length 2 means xy distance (flake),
        length 3 means 3D distance (particle).
    bond_scale
        Coordination number determination rate.

    Behavior
    --------
    Determine the maximum multiple k = min(count // ratio) and iteratively remove excess atoms
    one by one. The neighbor list is constructed once, and during removal, only the coordination
    number of each neighbor is decremented by one. Order of atom selection:

    1. Atoms with few neighbors that become isolated (coordination number reduced to 0) upon
       removal
    2. Atoms with low coordination number
    3. Atoms farther from the center
    4. atom with a large index

    If rule 1 is absent, the anions that were solely bound to the edge cations are left unbound
    when those cations are removed (e.g., 7 O anions in the o-ZrO₂(111) hexagon).

    Returns
    -------
    (bool mask of atoms to remove, number of atoms removed per element)

    Raises
    ------
    If the shape contains no target element or is smaller than a chemical formula unit, a
    ValueError is raised.

    Notes
    -----
    If the number of removed atoms is not a multiple of the shape's rotational symmetry order,
    the shape's symmetry is broken. The number of removed atoms should be recorded and
    displayed.
    """

    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    missing = sorted(set(composition) - set(symbols.tolist()))
    if missing:
        raise ValueError(f"cut region lost every atom of {missing}; enlarge the shape")
    multiple = min(int(np.sum(symbols == s)) // r for s, r in composition.items())
    if multiple < 1:
        raise ValueError("cut region is smaller than one formula unit")
    # Distance criterion is based on the original coordinates (_with_finite_cell translates
    # atoms for neighbor search)
    center = np.asarray(center, dtype=float)
    radial = np.linalg.norm(atoms.positions[:, : len(center)] - center, axis=1)
    work = atoms.copy()
    work.pbc = False
    work = _with_finite_cell(work)
    cutoffs = natural_cutoffs(work, mult=float(bond_scale))
    first, second = neighbor_list("ij", work, cutoffs)
    neighbors = [second[first == i] for i in range(len(work))]
    coordination = np.array([len(n) for n in neighbors])
    keep = np.ones(len(work), dtype=bool)
    # removing orphaning[i] = i results in the number of isolated neighbors (= number of
    # neighbors that have only one remaining neighbor, i)
    orphaning = np.zeros(len(work), dtype=int)
    for j in np.flatnonzero(coordination == 1):
        orphaning[neighbors[j][0]] += 1
    removed: dict[str, int] = {}
    for symbol, ratio in sorted(composition.items()):
        excess = int(np.sum(symbols == symbol)) - multiple * ratio
        removed[symbol] = excess
        for _ in range(excess):
            candidates = np.flatnonzero(keep & (symbols == symbol))
            order = np.lexsort(
                (
                    -candidates,
                    -radial[candidates],
                    coordination[candidates],
                    orphaning[candidates],
                )
            )
            victim = int(candidates[order[0]])
            if (
                coordination[victim] == 1
            ):  # Since the victim is removed, the last neighbor k no longer isolates the victim.
                k = neighbors[victim][keep[neighbors[victim]]][0]
                orphaning[k] -= 1
            keep[victim] = False
            for j in neighbors[victim]:
                if not keep[j]:
                    continue
                coordination[j] -= 1
                if (
                    coordination[j] == 1
                ):  # Removing the last neighbor k from j isolates j.
                    k = neighbors[j][keep[neighbors[j]]][0]
                    orphaning[k] += 1
    return keep, removed
