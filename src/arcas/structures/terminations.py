"""Creates a termination (SlabUnit) by specifying the cut position for OrientedBulk.

``t_idx`` is the dense sequential index (1..n) of the stored termination (sorted by cut
position). It is not the sparse "candidate rank" of the "representative atom" prior to
2026-08-08—see the :func:`build_terminations` docstring for rationale. Atom ranks eliminated by
merging are retained in ``metadata['candidate_group_ranks']``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.oriented_bulk import OrientedBulk
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.structure_config import TerminationConfig
from arcas.structures.structure_identifiers import make_surface_id, with_atom_uids

if TYPE_CHECKING:
    from arcas.structures.structure_config import EquivalenceConfig


@dataclass(frozen=True, slots=True)
class TerminationCandidateAudit:
    """Reason a candidate atom is stored or omitted."""

    candidate_rank: int
    atom_index: int
    atom_uid: str | None
    normal_height_A: float
    group_representative_rank: int
    shift: float
    status: str
    t_idx: int | None
    termination_ordinal: int | None
    skip_reason: str | None


@dataclass(frozen=True, slots=True)
class TerminationGenerationResult:
    """Audit of the generated SlabUnit and full atomic candidate set."""

    slab_units: tuple[SlabUnit, ...]
    candidates: tuple[TerminationCandidateAudit, ...]


@dataclass(frozen=True, slots=True)
class _RankedAtom:
    candidate_rank: int
    atom_index: int
    atom_uid: str | None
    normal_height_A: float
    fractional_c: float


def rank_termination_atoms(
    oriented_bulk: OrientedBulk,
    *,
    config: TerminationConfig | None = None,
) -> tuple[_RankedAtom, ...]:
    """Rank all atoms based on the agreed-upon height/frac-a/frac-b/Z key."""

    cfg = config or oriented_bulk.structure_config.termination
    atoms = oriented_bulk.to_atoms(copy=False)
    fractional = atoms.get_scaled_positions(wrap=True)
    heights = atoms.positions[:, 2]
    atom_uids = atoms.arrays.get("atom_uid")
    order = sorted(
        range(len(atoms)),
        key=lambda index: (
            -round(float(heights[index]), cfg.ranking_decimals),
            round(float(fractional[index, 0]), cfg.ranking_decimals),
            round(float(fractional[index, 1]), cfg.ranking_decimals),
            int(atoms.numbers[index]),
        ),
    )
    return tuple(
        _RankedAtom(
            candidate_rank=rank,
            atom_index=index,
            atom_uid=(str(atom_uids[index]) if atom_uids is not None else None),
            normal_height_A=float(heights[index]),
            fractional_c=float(fractional[index, 2]) % 1.0,
        )
        for rank, index in enumerate(order, start=1)
    )


def build_terminations(
    oriented_bulk: OrientedBulk,
    *,
    config: TerminationConfig | None = None,
    equivalence_config: "EquivalenceConfig | None" = None,
) -> TerminationGenerationResult:
    """Set the cut positions according to the specified scan rule and retain only physically distinct
    ones.

    Parameters
    ----------
    oriented_bulk
        Structure to cut, expressed in the canonical frame.
    config
        Rules and tolerance for ``scan``; if ``None``, uses the setting from ``oriented_bulk``.
    equivalence_config
        Tolerance for duplicate detection. If ``None``, uses the default from YAML.

    Behavior
    --------
    ```text
    1. Collect atomic heights.                  rank_termination_atoms
    2. Choose cutting planes.                   termination_strategies.resolve_scan(cfg.scan)
    3. Build a SlabUnit candidate at each cut.
    4. Group equivalent candidates.             equivalence.surfaces_equivalent
    5. Assign consecutive t_idx values starting at 1 to the remaining candidates.
    ```

    Duplicate detection is conservative—it allows both flipping (up-down) and in-plane mirror
    symmetries. Incorrectly merging would prevent seeing opposite facets forever, but
    incorrectly splitting allows later recombination. γ averages the two facets, so flipping
    pairs can be merged, but such merging is performed in the γ calculation module
    (:mod:`arcas.properties.gamma`) and not during structure generation.

    Why ``t_idx`` uses consecutive indices (revised 2026-08-08)
    -----------------------------------------------------------
    Previously, a sparse index called "candidate_rank" of the "topmost atom" was used. This
    index only makes sense under the assumption that the cut occurs on an atomic layer. For a
    focus cut, which does not cut through an atom, a dense, ascending serial number is assigned
    to the cut position. The rank of candidate atoms that are merged is preserved in
    `metadata['candidate_group_ranks']`.

    Returns
    -------
    :class:`TerminationGenerationResult`.
    """

    from arcas.structures.equivalence import deduplicate_surfaces
    from arcas.structures.structure_config import EquivalenceConfig
    from arcas.structures.termination_strategies import resolve_scan

    cfg = config or oriented_bulk.structure_config.termination
    equivalence = equivalence_config or EquivalenceConfig.from_yaml()
    scan = resolve_scan(cfg.scan)

    base = oriented_bulk.to_atoms(copy=False)
    c_z = float(np.asarray(base.cell.array, dtype=float)[2, 2])
    ranked = rank_termination_atoms(oriented_bulk, config=cfg)
    heights = np.array([item.normal_height_A for item in ranked], dtype=float)
    shifts = scan(
        heights,
        c_z,
        cfg.active_scan_tolerance_A,
        decimals=cfg.height_decimals,
    )

    cuts = [_cut_atoms(oriented_bulk, shift, config=cfg) for shift in shifts]

    # Groups physically equivalent facets. Since all cells of an OrientedBulk are identical,
    # deduplicate_surfaces performs normalization and in-plane transformation searches once per
    # facet.
    representatives, owner = deduplicate_surfaces(
        cuts,
        allow_normal_reversal=False,
        allow_inplane_mirror=False,
        config=equivalence,
        validation_config=oriented_bulk.structure_config.validation,
    )

    ordinal_of = {kept: number for number, kept in enumerate(representatives, start=1)}

    slab_units: list[SlabUnit] = []
    audits: list[TerminationCandidateAudit] = []
    for index, shift in enumerate(shifts):
        group = _atoms_at_top(ranked, shift=shift, c_z=c_z, config=cfg)
        top = group[0]
        stored = owner[index] == index
        t_idx = ordinal_of[index] if stored else None
        if stored:
            slab_units.append(
                _finish_slab_unit(
                    oriented_bulk,
                    cuts[index],
                    shift=shift,
                    t_idx=t_idx,
                    candidate_ranks=tuple(item.candidate_rank for item in group),
                    source_atom_uids=tuple(
                        item.atom_uid for item in group if item.atom_uid is not None
                    ),
                    termination_ordinal=t_idx,
                    config=cfg,
                )
            )
        audits.append(
            TerminationCandidateAudit(
                candidate_rank=top.candidate_rank,
                atom_index=top.atom_index,
                atom_uid=top.atom_uid,
                normal_height_A=top.normal_height_A,
                group_representative_rank=top.candidate_rank,
                shift=float(shift),
                status="stored" if stored else "skipped",
                t_idx=t_idx,
                termination_ordinal=t_idx,
                skip_reason=(
                    None
                    if stored
                    else f"duplicate_structure:"
                    f"{cfg.surface_id_token}{ordinal_of[owner[index]]}"
                ),
            )
        )

    return TerminationGenerationResult(tuple(slab_units), tuple(audits))


def _atoms_at_top(
    ranked: tuple[_RankedAtom, ...],
    *,
    shift: float,
    c_z: float,
    config: TerminationConfig,
) -> tuple[_RankedAtom, ...]:
    """Return the atoms arriving at the top surface, starting from the top.

    After cutting, the atom with the largest `frac_c` becomes the new top surface; all atoms
    within `height_tolerance_A` of this atom belong to the same surface layer. Both scan rules
    are well-defined—the central cut differs only in that the cut does not occur on an atom,
    whereas "the atom directly below the cut" always exists.
    """

    depth = np.array(
        [(item.normal_height_A / c_z - shift) % 1.0 for item in ranked], dtype=float
    )
    order = np.argsort(-depth)
    top_depth = float(depth[order[0]])
    keep = [
        ranked[int(index)]
        for index in order
        if (top_depth - float(depth[index])) * c_z <= config.height_tolerance_A
    ]
    return tuple(keep)


def _cut_atoms(
    oriented_bulk: OrientedBulk,
    shift: float,
    *,
    config: TerminationConfig,
) -> Atoms:
    """Create a SlabUnit-shaped Atoms object from shift (IDs are not yet assigned)."""

    atoms = oriented_bulk.to_atoms()
    fractional = atoms.get_scaled_positions(wrap=True)
    original_heights = atoms.positions[:, 2].copy()
    fractional[:, 2] = np.mod(fractional[:, 2] - float(shift), 1.0)

    # Only atoms precisely located on the cut surface are set to upper endpoint frac_c=1. For
    # the atom layer cut, the layer intersects here; for the center cut, no atoms are
    # intersected (since the cut does not pass through an atom). The entire 0.2 Å group is not
    # flattened.
    cut_height = float(shift) * float(np.asarray(atoms.cell.array, dtype=float)[2, 2])
    same_top = np.isclose(
        original_heights,
        cut_height,
        atol=config.top_endpoint_tolerance_A,
        rtol=0.0,
    )
    fractional[same_top, 2] = 1.0
    atoms.set_scaled_positions(fractional)
    atoms.set_pbc([True, True, False])
    atoms.set_tags(np.zeros(len(atoms), dtype=int))

    parent_uids = atoms.arrays.get("atom_uid")
    if parent_uids is not None:
        if "parent_atom_uid" in atoms.arrays:
            old_parent = atoms.arrays["parent_atom_uid"].copy()
            del atoms.arrays["parent_atom_uid"]
            if "working_bulk_site_uid" in atoms.arrays:
                del atoms.arrays["working_bulk_site_uid"]
            atoms.new_array("working_bulk_site_uid", old_parent)
        atoms.new_array("parent_atom_uid", np.asarray(parent_uids).copy())
    return atoms


def _finish_slab_unit(
    oriented_bulk: OrientedBulk,
    atoms: Atoms,
    *,
    shift: float,
    t_idx: int,
    candidate_ranks: tuple[int, ...],
    source_atom_uids: tuple[str, ...],
    termination_ordinal: int,
    config: TerminationConfig,
) -> SlabUnit:
    """Attach IDs and provenance to sliced ``Atoms`` to create a :class:`SlabUnit`."""

    surface_id = (
        make_surface_id(
            oriented_bulk.bulk_id,
            oriented_bulk.miller,
            t_idx,
            token=config.surface_id_token,
        )
        if oriented_bulk.bulk_id is not None
        else None
    )
    if surface_id is not None:
        atoms = with_atom_uids(
            atoms,
            surface_id,
            config=oriented_bulk.structure_config.identity,
        )

    metadata = {
        "termination_ordinal": termination_ordinal,
        "candidate_rank": candidate_ranks[0] if candidate_ranks else None,
        "candidate_group_ranks": candidate_ranks,
        "source_atom_uids": source_atom_uids,
        "termination_scan": config.scan,
        "termination_scan_tolerance_A": config.active_scan_tolerance_A,
        "termination_height_tolerance_A": config.height_tolerance_A,
        "termination_grouping": config.grouping,
        "top_convention": "frac_c_isclose_1_wrap_false",
        "builder_version": "termination_v2_scan",
    }
    return SlabUnit(
        atoms,
        surface_id=surface_id,
        bulk_id=oriented_bulk.bulk_id,
        oriented_bulk_id=oriented_bulk.oriented_bulk_id,
        miller=oriented_bulk.miller,
        t_idx=t_idx,
        shift=float(shift),
        metadata=metadata,
        structure_config=oriented_bulk.structure_config,
    )
