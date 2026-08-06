"""OrientedBulk의 원자 후보 순위에서 희소 t_idx termination을 생성한다."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arcas.structures.identifiers import make_surface_id, with_atom_uids
from arcas.structures.oriented_bulk import OrientedBulk
from arcas.structures.primitive_plane import PrimitivePlane


@dataclass(frozen=True, slots=True)
class TerminationConfig:
    """termination 후보 병합과 정확한 중복 판정 설정."""

    height_tolerance_A: float
    grouping: str
    ranking_decimals: int
    equivalence_decimals: int
    top_endpoint_tolerance_A: float

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "TerminationConfig":
        """``configs/structures/termination.yaml``에서 설정을 읽는다."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/termination.yaml")
            if path is None
            else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("termination")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'termination' mapping: {source}")
        required = (
            "height_tolerance_A",
            "grouping",
            "ranking_decimals",
            "equivalence_decimals",
            "top_endpoint_tolerance_A",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing termination config keys {missing}: {source}")
        return cls(
            height_tolerance_A=float(values["height_tolerance_A"]),
            grouping=str(values["grouping"]),
            ranking_decimals=int(values["ranking_decimals"]),
            equivalence_decimals=int(values["equivalence_decimals"]),
            top_endpoint_tolerance_A=float(values["top_endpoint_tolerance_A"]),
        )

    def __post_init__(self) -> None:
        if self.height_tolerance_A < 0.0:
            raise ValueError("height_tolerance_A cannot be negative")
        if self.grouping != "greedy_from_top_representative":
            raise ValueError(
                "the current termination contract requires "
                "grouping='greedy_from_top_representative'"
            )
        if min(self.ranking_decimals, self.equivalence_decimals) < 6:
            raise ValueError("termination decimal settings must be at least 6")
        if self.top_endpoint_tolerance_A <= 0.0:
            raise ValueError("top_endpoint_tolerance_A must be positive")


@dataclass(frozen=True, slots=True)
class TerminationCandidateAudit:
    """원자 후보 하나가 저장되거나 생략된 이유."""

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
    """생성된 PrimitivePlane과 전체 원자 후보 audit."""

    primitive_planes: tuple[PrimitivePlane, ...]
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
    """합의된 height/frac-a/frac-b/Z key로 모든 원자에 순위를 매긴다."""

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
) -> TerminationGenerationResult:
    """희소 t_idx 규칙으로 PrimitivePlane들을 생성한다.

    같은 후보군의 ``t_idx``는 가장 위 원자의 ``candidate_rank``다. 병합으로
    사라진 순위와 exact duplicate는 ``candidates`` audit에 각각 다른 이유로 남는다.
    """

    cfg = config or oriented_bulk.structure_config.termination
    ranked = rank_termination_atoms(oriented_bulk, config=cfg)
    groups: list[list[_RankedAtom]] = []
    for candidate in ranked:
        if (
            groups
            and groups[-1][0].normal_height_A - candidate.normal_height_A
            <= cfg.height_tolerance_A
        ):
            groups[-1].append(candidate)
        else:
            groups.append([candidate])

    primitive_planes: list[PrimitivePlane] = []
    audits: list[TerminationCandidateAudit] = []
    seen_structures: dict[tuple, int] = {}
    for group in groups:
        representative = group[0]
        t_idx = representative.candidate_rank
        candidate_ranks = tuple(candidate.candidate_rank for candidate in group)
        source_atom_uids = tuple(
            candidate.atom_uid for candidate in group if candidate.atom_uid is not None
        )
        primitive = _build_primitive_plane(
            oriented_bulk,
            representative,
            candidate_ranks=candidate_ranks,
            source_atom_uids=source_atom_uids,
            termination_ordinal=len(primitive_planes) + 1,
            config=cfg,
        )
        structure_key = _primitive_plane_key(
            primitive,
            decimals=cfg.equivalence_decimals,
        )
        duplicate_of = seen_structures.get(structure_key)
        if duplicate_of is None:
            termination_ordinal = len(primitive_planes) + 1
            seen_structures[structure_key] = t_idx
            primitive_planes.append(primitive)
            representative_status = "stored"
            representative_skip_reason = None
        else:
            termination_ordinal = None
            representative_status = "skipped"
            representative_skip_reason = f"duplicate_structure:t{duplicate_of}"

        for candidate in group:
            is_representative = candidate.candidate_rank == t_idx
            audits.append(
                TerminationCandidateAudit(
                    candidate_rank=candidate.candidate_rank,
                    atom_index=candidate.atom_index,
                    atom_uid=candidate.atom_uid,
                    normal_height_A=candidate.normal_height_A,
                    group_representative_rank=t_idx,
                    shift=representative.fractional_c,
                    status=(representative_status if is_representative else "skipped"),
                    t_idx=(t_idx if is_representative and duplicate_of is None else None),
                    termination_ordinal=(
                        termination_ordinal
                        if is_representative and duplicate_of is None
                        else None
                    ),
                    skip_reason=(
                        representative_skip_reason
                        if is_representative
                        else "merged_height"
                    ),
                )
            )

    return TerminationGenerationResult(tuple(primitive_planes), tuple(audits))


def _build_primitive_plane(
    oriented_bulk: OrientedBulk,
    representative: _RankedAtom,
    *,
    candidate_ranks: tuple[int, ...],
    source_atom_uids: tuple[str, ...],
    termination_ordinal: int,
    config: TerminationConfig,
) -> PrimitivePlane:
    atoms = oriented_bulk.to_atoms()
    fractional = atoms.get_scaled_positions(wrap=True)
    original_heights = atoms.positions[:, 2].copy()
    fractional[:, 2] = np.mod(fractional[:, 2] - representative.fractional_c, 1.0)

    # 0.2 Å 그룹 전체를 평평하게 만들지 않는다. 대표 원자와 수치적으로 같은
    # 실제 top height에 있는 원자만 명시적 upper endpoint frac_c=1로 둔다.
    same_top = np.isclose(
        original_heights,
        representative.normal_height_A,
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

    surface_id = (
        make_surface_id(
            oriented_bulk.bulk_id,
            oriented_bulk.miller,
            representative.candidate_rank,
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
        "candidate_rank": representative.candidate_rank,
        "candidate_group_ranks": candidate_ranks,
        "source_atom_uids": source_atom_uids,
        "termination_height_tolerance_A": config.height_tolerance_A,
        "termination_grouping": config.grouping,
        "top_convention": "frac_c_isclose_1_wrap_false",
        "builder_version": "termination_v1",
    }
    return PrimitivePlane(
        atoms,
        surface_id=surface_id,
        bulk_id=oriented_bulk.bulk_id,
        oriented_bulk_id=oriented_bulk.oriented_bulk_id,
        miller=oriented_bulk.miller,
        t_idx=representative.candidate_rank,
        shift=representative.fractional_c,
        metadata=metadata,
        structure_config=oriented_bulk.structure_config,
    )


def _primitive_plane_key(
    primitive_plane: PrimitivePlane,
    *,
    decimals: int,
) -> tuple:
    atoms = primitive_plane.to_atoms(copy=False)
    fractional = atoms.get_scaled_positions(wrap=False)
    # surface cell 안의 전역 a/b 평행이동은 같은 termination이다. 각 원자를
    # in-plane 원점 후보로 옮겨 본 signature 중 사전식 최소값을 사용한다.
    signatures: list[tuple] = []
    for anchor in range(len(atoms)):
        shift_a = float(fractional[anchor, 0])
        shift_b = float(fractional[anchor, 1])
        signatures.append(
            tuple(
                sorted(
                    (
                        int(atoms.numbers[index]),
                        round((float(fractional[index, 0]) - shift_a) % 1.0, decimals),
                        round((float(fractional[index, 1]) - shift_b) % 1.0, decimals),
                        round(float(fractional[index, 2]), decimals),
                    )
                    for index in range(len(atoms))
                )
            )
        )
    sites = min(signatures)
    cell = tuple(np.round(atoms.cell.array, decimals=decimals).ravel())
    return cell, sites
