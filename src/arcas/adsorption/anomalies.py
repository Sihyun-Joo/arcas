"""Detects code 0–4 anomalies in structural configurations before and after adsorption relaxation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.neighborlist import NeighborList, get_connectivity_matrix, natural_cutoffs

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig, BondPolicy

# Rule ID that distinguishes from which definition code 2 originated. Not a tunable physical
# constant.
DESORPTION_RULE = "covalent_contact_v1"


class AdsorptionAnomalyCode(IntEnum):
    """A legacy DB number-preserving adsorbate structure state code."""

    NORMAL = 0
    DISSOCIATED = 1
    DESORBED = 2
    INTERCALATED = 3
    SURFACE_RECONSTRUCTED = 4


@dataclass(frozen=True, slots=True)
class AnomalyAssessment:
    """A comprehensive anomaly assessment for a configuration with human-verifiable evidence.

    Multiple anomalies may occur simultaneously, so all are recorded in ``detected_codes``.
    ``primary_code`` is the smallest anomaly code for compatibility with the existing database,
    and is 0 if no anomalies are present.
    """

    primary_code: AdsorptionAnomalyCode
    detected_codes: tuple[AdsorptionAnomalyCode, ...]
    initial_adsorbate_bond_count: int
    broken_adsorbate_bond_count: int
    adsorbate_min_height_from_surface_top_A: float
    adsorbate_max_depth_below_surface_bottom_A: float
    surface_new_bond_count: int
    surface_lost_bond_count: int
    surface_reference: str

    @property
    def is_anomalous(self) -> bool:
        """Return True if any of code 1–4 is detected."""

        return self.primary_code is not AdsorptionAnomalyCode.NORMAL

    @property
    def label(self) -> str:
        """Return a lowercase name suitable for Parquet and reports."""

        return self.primary_code.name.lower()


def _validate_inputs(initial_atoms: Atoms, final_atoms: Atoms) -> np.ndarray:
    """Check the atomic order and tag agreements between two structures and return the initial tag
    array.
    """

    if not isinstance(initial_atoms, Atoms) or not isinstance(final_atoms, Atoms):
        raise TypeError("initial_atoms and final_atoms must be ase.Atoms")
    if len(initial_atoms) != len(final_atoms):
        raise ValueError(
            "initial and final adsorption structures must have equal atom count"
        )
    if not np.array_equal(initial_atoms.numbers, final_atoms.numbers):
        raise ValueError("atomic numbers/order changed during adsorption relaxation")
    initial_tags = np.asarray(initial_atoms.get_tags(), dtype=int)
    final_tags = np.asarray(final_atoms.get_tags(), dtype=int)
    if not np.array_equal(initial_tags, final_tags):
        raise ValueError("atom tags changed during adsorption relaxation")
    if not set(int(value) for value in initial_tags).issubset({0, 1, 2}):
        raise ValueError("adsorption anomaly detection only accepts tags 0, 1, and 2")
    if not np.any(initial_tags == 1):
        raise ValueError("adsorption anomaly detection requires tag=1 surface atoms")
    if not np.any(initial_tags == 2):
        raise ValueError("adsorption anomaly detection requires tag=2 adsorbate atoms")
    if (
        not np.isfinite(initial_atoms.positions).all()
        or not np.isfinite(initial_atoms.cell.array).all()
    ):
        raise ValueError("initial adsorption geometry must be finite")
    return initial_tags


def _minimum_adsorbate_slab_distance_ratio(
    atoms: Atoms,
    adsorbate_indices: np.ndarray,
    slab_indices: np.ndarray,
) -> float:
    """Return the dimensionless sum of the minimum distance between the final adsorbate-slab and the
    shared bond radius.

    Parameters
    ----------
    atoms, adsorbate_indices, slab_indices
        Final structure and adsorbate/slab index after tag contract verification.

    Behavior
    --------
    To avoid missing surface corrugations or H contacts by only examining high or specific
    binding atoms, all atom pairs are checked. Periodic treatment is applied only along the a/b
    lattice directions to prevent false contacts with vacuum-adjacent c-plane images. The input
    object is unchanged, and no decision factor or NeighborList skin is used.

    Returns
    -------
    Finite minimum distance ratio. Comparison with scaling is handled by the common anomaly
    function called.

    Raises
    ------
    Invalid coordinates, cell, or radius raises a ValueError and is not classified as a
    conventional structure.
    """

    positions = np.asarray(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell.array, dtype=float)
    if not np.isfinite(positions).all() or not np.isfinite(cell).all():
        raise ValueError("adsorption contact geometry must be finite")
    if np.linalg.matrix_rank(cell) != 3:
        raise ValueError("adsorption contact requires a nonsingular slab cell")
    numbers = atoms.numbers
    if np.any(numbers <= 0) or np.any(numbers >= len(covalent_radii)):
        raise ValueError("adsorption contact atomic number is outside the radius table")
    radii = covalent_radii[numbers]
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("adsorption contact requires positive finite covalent radii")
    vectors = (
        positions[adsorbate_indices, None, :] - positions[slab_indices][None, :, :]
    )
    _, distances = find_mic(vectors.reshape(-1, 3), cell, pbc=(True, True, False))
    radius_sums = radii[adsorbate_indices, None] + radii[slab_indices][None, :]
    ratios = distances.reshape(radius_sums.shape) / radius_sums
    if not np.isfinite(ratios).all():
        raise ValueError("adsorption contact distance ratios must be finite")
    return float(np.min(ratios))


def _adsorbate_bond_changes(
    initial_atoms: Atoms,
    final_atoms: Atoms,
    adsorbate_indices: np.ndarray,
    config: AdsorptionAnomalyConfig,
) -> tuple[int, int]:
    """Count the initial adsorbate bond number and broken bond number using legacy distance rules.

    Uses Cartesian direct distances like in legacy; adsorbates are placed such that they do not
    cross cell boundaries, so the minimum-image transformation is not reapplied.
    """

    initial_count = 0
    broken_count = 0
    initial_positions = initial_atoms.positions
    final_positions = final_atoms.positions
    for offset, first in enumerate(adsorbate_indices):
        for second in adsorbate_indices[offset + 1 :]:
            radius_sum = float(
                covalent_radii[initial_atoms.numbers[first]]
                + covalent_radii[initial_atoms.numbers[second]]
            )
            initial_distance = float(
                np.linalg.norm(initial_positions[first] - initial_positions[second])
            )
            if initial_distance < radius_sum * config.initial_bond_cutoff_multiplier:
                initial_count += 1
                final_distance = float(
                    np.linalg.norm(final_positions[first] - final_positions[second])
                )
                if final_distance > radius_sum * config.dissociation_break_multiplier:
                    broken_count += 1
    return initial_count, broken_count


def _connectivity(
    atoms: Atoms,
    *,
    cutoff_multiplier: float,
    skin_A: float,
) -> np.ndarray:
    """Return a natural-cutoff connectivity matrix similar to that of fairchem."""

    cutoffs = natural_cutoffs(atoms, mult=cutoff_multiplier)
    neighbor_list = NeighborList(
        cutoffs,
        skin=skin_A,
        self_interaction=False,
        bothways=True,
    )
    neighbor_list.update(atoms)
    return get_connectivity_matrix(neighbor_list.nl).toarray().astype(bool)


def _surface_bond_changes(
    final_surface: Atoms,
    reference_surface: Atoms,
    config: AdsorptionAnomalyConfig,
) -> tuple[int, int]:
    """Count the number of surface bonds that appear or disappear according to fairchem code 4.

    A new bond is counted when the final normal bond strength is absent in the reference's
    relaxed bond strength, and a lost bond is counted when the reference normal bond strength is
    absent in the final relaxed bond strength. To avoid double-counting the same bond in the
    symmetric matrix, only the upper triangular elements are aggregated.
    """

    if len(final_surface) != len(reference_surface):
        raise ValueError(
            "surface reference atom count must match the relaxed slab part"
        )
    if not np.array_equal(final_surface.numbers, reference_surface.numbers):
        raise ValueError("surface reference atomic numbers/order must match the adslab")

    normal_final = _connectivity(
        final_surface,
        cutoff_multiplier=1.0,
        skin_A=config.neighborlist_skin_A,
    )
    loose_final = _connectivity(
        final_surface,
        cutoff_multiplier=config.surface_reconstruction_cutoff_multiplier,
        skin_A=config.neighborlist_skin_A,
    )
    normal_reference = _connectivity(
        reference_surface,
        cutoff_multiplier=1.0,
        skin_A=config.neighborlist_skin_A,
    )
    loose_reference = _connectivity(
        reference_surface,
        cutoff_multiplier=config.surface_reconstruction_cutoff_multiplier,
        skin_A=config.neighborlist_skin_A,
    )
    upper = np.triu(np.ones(normal_final.shape, dtype=bool), k=1)
    new_bonds = normal_final & ~loose_reference & upper
    lost_bonds = normal_reference & ~loose_final & upper
    return int(np.count_nonzero(new_bonds)), int(np.count_nonzero(lost_bonds))


def assess_adsorption_anomaly(
    initial_atoms: Atoms,
    final_atoms: Atoms,
    *,
    reference_slab_atoms: Atoms | None = None,
    config: AdsorptionAnomalyConfig | None = None,
) -> AnomalyAssessment:
    """Compare the structure before and after relaxation to classify all anomaly codes 0–4.

    Parameters
    ----------
    initial_atoms, final_atoms
        The first/last ASE structure of an adsorption relaxation with the same atomic order and
        tag.
    reference_slab_atoms
        If a relaxed clean slab is provided, return its final structure; otherwise, use the tag
        0/1 part of the initial adslab's identifier based on code 4 as fallback, similar to
        fairchem.
    config
        Immutable anomaly settings read at startup.

    Returns
    -------
    Contains the full detection results and key distances and bond counts for codes 1 (Harry), 2
    (desorption), 3 (insertion), 4 (surface reconstruction) in :class:`AnomalyAssessment`.
    """

    cfg = config or AdsorptionAnomalyConfig.from_yaml()
    contact_multiplier = cfg.require_contact_multiplier()
    tags = _validate_inputs(initial_atoms, final_atoms)
    adsorbate_indices = np.flatnonzero(tags == 2)
    surface_indices = np.flatnonzero(tags == 1)
    slab_indices = np.flatnonzero(tags != 2)
    min_distance_ratio = _minimum_adsorbate_slab_distance_ratio(
        final_atoms, adsorbate_indices, slab_indices
    )

    initial_bonds, broken_bonds = _adsorbate_bond_changes(
        initial_atoms,
        final_atoms,
        adsorbate_indices,
        cfg,
    )

    final_positions = final_atoms.positions
    surface_top = float(np.max(final_positions[surface_indices, 2]))
    surface_bottom = float(np.min(final_positions[surface_indices, 2]))
    adsorbate_z = final_positions[adsorbate_indices, 2]
    min_height = float(np.min(adsorbate_z) - surface_top)
    max_depth = float(surface_bottom - np.min(adsorbate_z))

    final_surface = final_atoms[slab_indices]
    if reference_slab_atoms is None:
        reference_surface = initial_atoms[slab_indices]
        surface_reference = "initial_adsorbate_slab"
    else:
        if not isinstance(reference_slab_atoms, Atoms):
            raise TypeError("reference_slab_atoms must be ase.Atoms or None")
        reference_surface = reference_slab_atoms.copy()
        surface_reference = "separate_relaxed_slab"
    new_surface_bonds, lost_surface_bonds = _surface_bond_changes(
        final_surface,
        reference_surface,
        cfg,
    )

    detected: list[AdsorptionAnomalyCode] = []
    if broken_bonds > 0:
        detected.append(AdsorptionAnomalyCode.DISSOCIATED)
    if min_distance_ratio >= contact_multiplier:
        detected.append(AdsorptionAnomalyCode.DESORBED)
    if float(np.min(adsorbate_z)) < surface_bottom - cfg.intercalation_depth_A:
        detected.append(AdsorptionAnomalyCode.INTERCALATED)
    if new_surface_bonds > 0 or lost_surface_bonds > 0:
        detected.append(AdsorptionAnomalyCode.SURFACE_RECONSTRUCTED)

    codes = tuple(detected)
    primary = codes[0] if codes else AdsorptionAnomalyCode.NORMAL
    return AnomalyAssessment(
        primary_code=primary,
        detected_codes=codes,
        initial_adsorbate_bond_count=initial_bonds,
        broken_adsorbate_bond_count=broken_bonds,
        adsorbate_min_height_from_surface_top_A=min_height,
        adsorbate_max_depth_below_surface_bottom_A=max_depth,
        surface_new_bond_count=new_surface_bonds,
        surface_lost_bond_count=lost_surface_bonds,
        surface_reference=surface_reference,
    )


@dataclass(frozen=True, slots=True)
class ReactionCheck:
    """Distinguishes between reactivity compatibility and raw anomaly without hiding intended
    terminations.
    """

    state: str
    valid: bool
    raw: AnomalyAssessment
    violations: tuple[str, ...]
    initial_bonds: tuple[tuple[str, str], ...]
    final_bonds: tuple[tuple[str, str], ...]
    broken_bonds: tuple[tuple[str, str], ...]
    formed_bonds: tuple[tuple[str, str], ...]
    fragment_contacts: tuple[dict, ...]

    def to_dict(self) -> dict:
        """Store raw numbers as builtin int instead of treating them as YAML IntEnum user objects."""
        result = asdict(self)
        result["raw"]["primary_code"] = int(self.raw.primary_code)
        result["raw"]["detected_codes"] = [
            int(code) for code in self.raw.detected_codes
        ]
        return result


def _uid_pairs(atoms, indices, *, cutoff_multiplier):
    """Create surface-parallel PBC-based binding evidence for each UID."""
    uid = atoms.arrays["atom_uid"]
    result = set()
    for offset, left in enumerate(indices):
        for right in indices[offset + 1 :]:
            _, distance = find_mic(
                atoms.positions[right] - atoms.positions[left],
                atoms.cell,
                pbc=(True, True, False),
            )
            cutoff = cutoff_multiplier * (
                covalent_radii[atoms.numbers[left]]
                + covalent_radii[atoms.numbers[right]]
            )
            if distance < cutoff:
                result.add(tuple(sorted((str(uid[left]), str(uid[right])))))
    return result


def _fragments(uids, bonds):
    """Evaluate currently ongoing TS as contact between the entire bonded fragment."""
    remaining = set(uids)
    groups = []
    while remaining:
        group = {min(remaining)}
        while True:
            expanded = group | {
                uid for pair in bonds if set(pair) & group for uid in pair
            }
            if expanded == group:
                break
            group = expanded
        remaining -= group
        groups.append(tuple(sorted(group)))
    return tuple(groups)


def check_reaction(
    initial_atoms: Atoms,
    final_atoms: Atoms,
    *,
    policy: BondPolicy,
    state: str,
    config: AdsorptionAnomalyConfig | None = None,
    reference_slab_atoms: Atoms | None = None,
    mobility_mask=None,
    position_tolerance_A: float | None = None,
) -> ReactionCheck:
    """Return a reference configuration and evaluation structure with matching UID order, reaction
    rules, and is/fs/ts states.

    Function: raw anomaly is preserved and only approved bond changes are separately authorized.
    Return value: validity, violation reason, UID bond-pair and fragment-level slab contact
    justification. Error: ambiguous UID/policy/atom mapping raises ValueError. If mobility_mask
    and position_tolerance_A are specified, approved surface reconstructions preserve raw code
    only, while fixed atom movements are recorded as separate failures. tolerance shares the
    caller's geometric YAML. Note: does not enforce complete FS truncation in TS and does not
    establish new energy/force convergence criteria.
    """
    if state not in {"is", "fs", "ts"} or not isinstance(policy, BondPolicy):
        raise ValueError("reaction requires BondPolicy and state is/fs/ts")
    cfg = config or AdsorptionAnomalyConfig.from_yaml()
    tags = _validate_inputs(initial_atoms, final_atoms)
    mask = None
    if mobility_mask is not None:
        mask = np.asarray(mobility_mask)
        if mask.dtype != bool or mask.shape != (len(initial_atoms),):
            raise ValueError("reaction mobility_mask must be boolean (natoms,)")
        if (
            isinstance(position_tolerance_A, bool)
            or position_tolerance_A is None
            or not np.isfinite(position_tolerance_A)
            or position_tolerance_A <= 0
        ):
            raise ValueError(
                "explicit mobile surface requires positive position_tolerance_A"
            )
    elif position_tolerance_A is not None:
        raise ValueError("position_tolerance_A requires explicit mobility_mask")
    for atoms in (initial_atoms, final_atoms):
        if "atom_uid" not in atoms.arrays:
            raise ValueError("reaction checks require atom_uid")
        values = atoms.arrays["atom_uid"]
        if values.dtype.kind not in "US" or len(set(values.tolist())) != len(atoms):
            raise ValueError("atom_uid must contain unique string UIDs")
        if any(not str(uid).strip() for uid in values):
            raise ValueError("atom_uid cannot be empty")
    if not np.array_equal(
        initial_atoms.arrays["atom_uid"], final_atoms.arrays["atom_uid"]
    ):
        raise ValueError("reaction atom_uid order changed")
    raw = assess_adsorption_anomaly(
        initial_atoms,
        final_atoms,
        config=cfg,
        reference_slab_atoms=reference_slab_atoms,
    )
    indices = np.flatnonzero(tags == 2)
    slab = np.flatnonzero(tags != 2)
    uid = initial_atoms.arrays["atom_uid"]
    ads_uids = {str(uid[i]) for i in indices}
    lookup = {str(value): i for i, value in enumerate(uid)}
    declared = {
        value
        for name in (
            "allowed_breaks",
            "allowed_forms",
            "required_bonds",
            "forbidden_bonds",
        )
        for pair in getattr(policy, name)
        for value in pair
    }
    if not declared <= ads_uids:
        raise ValueError("reaction bond UIDs must identify adsorbate atoms")
    if (
        policy.fragments
        and {x for group in policy.fragments for x in group} != ads_uids
    ):
        raise ValueError("declared FS fragments must partition all adsorbate UIDs")
    initial = _uid_pairs(
        initial_atoms, indices, cutoff_multiplier=cfg.initial_bond_cutoff_multiplier
    )
    present = _uid_pairs(
        final_atoms, indices, cutoff_multiplier=cfg.initial_bond_cutoff_multiplier
    )
    unbroken = _uid_pairs(
        final_atoms, indices, cutoff_multiplier=cfg.dissociation_break_multiplier
    )
    broken, formed = initial - unbroken, present - initial
    violations = []
    if not set(policy.allowed_breaks) <= initial:
        violations.append("declared_break_not_in_initial_state")
    if set(policy.allowed_forms) & initial:
        violations.append("declared_form_already_in_initial_state")
    if mask is not None and not np.allclose(
        final_atoms.positions[~mask],
        initial_atoms.positions[~mask],
        rtol=0,
        atol=position_tolerance_A,
    ):
        violations.append("fixed_coordinates_changed")
    permitted_breaks = set() if state == "is" else set(policy.allowed_breaks)
    permitted_forms = set() if state == "is" else set(policy.allowed_forms)
    if broken - permitted_breaks:
        violations.append("unexpected_bond_break")
    if formed - permitted_forms:
        violations.append("unexpected_bond_formation")
    if not set(policy.required_bonds) <= unbroken:
        violations.append("required_bond_missing")
    if set(policy.forbidden_bonds) & present:
        violations.append("forbidden_bond_present")
    if state == "is" and not initial <= present:
        violations.append("initial_state_bond_missing")
    if state == "fs":
        if not set(policy.allowed_breaks) <= broken:
            violations.append("intended_cleavage_incomplete")
        if not set(policy.allowed_forms) <= present:
            violations.append("intended_formation_incomplete")
    # FS evaluates contact based on predefined fragments, while TS/IS assesses contact based on
    # the connectivity of the remaining bonds.
    groups = (
        policy.fragments
        if state == "fs" and policy.fragments
        else _fragments(ads_uids, initial - broken | formed)
    )
    contacts = []
    for group in groups:
        ratio = _minimum_adsorbate_slab_distance_ratio(
            final_atoms, np.array([lookup[x] for x in group], dtype=int), slab
        )
        attached = ratio < cfg.require_contact_multiplier()
        contacts.append(
            {"uids": list(group), "minimum_distance_ratio": ratio, "attached": attached}
        )
        if not attached:
            violations.append("fragment_desorbed:" + ",".join(group))
    for code in raw.detected_codes:
        # Explicit surface degrees of freedom are allowed, but raw code 4 must be removed or
        # fixed motion is not permitted.
        if (
            code == AdsorptionAnomalyCode.SURFACE_RECONSTRUCTED
            and mask is not None
            and np.any(mask & (tags != 2))
        ):
            continue
        if code not in {
            AdsorptionAnomalyCode.DISSOCIATED,
            AdsorptionAnomalyCode.DESORBED,
        }:
            violations.append("raw_anomaly:" + code.name.lower())
    return ReactionCheck(
        state,
        not violations,
        raw,
        tuple(violations),
        tuple(sorted(initial)),
        tuple(sorted(present)),
        tuple(sorted(broken)),
        tuple(sorted(formed)),
        tuple(contacts),
    )
