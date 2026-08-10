"""OrientedBulk를 자를 위치를 정하고 termination(PrimitivePlane)을 생성한다.

``t_idx``는 저장된 termination의 **조밀한 순번 1..n**이다(자른 위치 오름차순). 2026-08-08
이전의 "대표 원자의 candidate rank"라는 희소 번호가 아니다 — 근거는 :func:`build_terminations`
docstring 참조. 병합으로 사라진 원자 rank는 ``metadata['candidate_group_ranks']``에 남는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.structures.structure_identifiers import make_surface_id, with_atom_uids
from arcas.structures.oriented_bulk import OrientedBulk
from arcas.structures.primitive_plane import PrimitivePlane
from arcas.structures.structure_config import TerminationConfig

if TYPE_CHECKING:
    from arcas.structures.structure_config import EquivalenceConfig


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
    equivalence_config: "EquivalenceConfig | None" = None,
) -> TerminationGenerationResult:
    """설정된 scan 규칙으로 자를 위치를 정하고, 물리적으로 다른 것만 남긴다.

    입력값
    ------
    oriented_bulk
        자를 대상. 정준 frame이어야 한다.
    config
        ``scan`` 규칙과 tolerance. ``None``이면 ``oriented_bulk``의 설정을 쓴다.
    equivalence_config
        중복 판정 허용오차. ``None``이면 기본 YAML을 읽는다.

    기능
    ----
    ```text
    1. 원자 높이를 모은다                     rank_termination_atoms
    2. 규칙이 자를 위치를 정한다               termination_strategies.resolve_scan(cfg.scan)
    3. 위치마다 잘라 PrimitivePlane 후보를 만든다
    4. 물리적으로 같은 후보를 묶는다           equivalence.surfaces_equivalent
    5. 남은 것에 1부터 조밀한 t_idx를 붙인다
    ```

    **중복 판정은 보수적으로 한다** — 위아래 뒤집기도, 면내 거울도 허용하지 않는다. 잘못
    병합하면 반대 면을 영원히 못 보지만, 잘못 갈라 두면 나중에 합칠 수 있기 때문이다.
    γ는 두 면을 평균하므로 뒤집힌 쌍을 병합해도 되지만, 그 병합은 γ를 계산하는 쪽
    (:mod:`arcas.properties.gamma` 경로)에서 하고 구조 생성 단계에서는 하지 않는다.

    ``t_idx``가 조밀한 순번인 이유 (2026-08-08 변경)
    ----------------------------------------------
    예전에는 "가장 위 원자의 ``candidate_rank``"라는 희소 번호를 썼다. 그것은 **원자층 위에서
    자른다**는 전제에서만 뜻이 있는 번호다. 중점 cut은 절단이 원자 위가 아니므로, 자른 위치를
    오름차순으로 센 **조밀한 순번**을 쓴다. 병합으로 사라진 후보의 원자 rank는
    ``metadata['candidate_group_ranks']``에 그대로 남는다.

    반환값
    ------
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

    # 물리적으로 같은 절단끼리 묶는다. 한 OrientedBulk 의 절단들은 cell 이 전부 같으므로
    # deduplicate_surfaces 가 정준화와 면내 변환 탐색을 묶음당 한 번만 한다.
    representatives, owner = deduplicate_surfaces(
        cuts,
        allow_normal_reversal=False,
        allow_inplane_mirror=False,
        config=equivalence,
        validation_config=oriented_bulk.structure_config.validation,
    )

    ordinal_of = {kept: number for number, kept in enumerate(representatives, start=1)}

    primitive_planes: list[PrimitivePlane] = []
    audits: list[TerminationCandidateAudit] = []
    for index, shift in enumerate(shifts):
        group = _atoms_at_top(ranked, shift=shift, c_z=c_z, config=cfg)
        top = group[0]
        stored = owner[index] == index
        t_idx = ordinal_of[index] if stored else None
        if stored:
            primitive_planes.append(
                _finish_plane(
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

    return TerminationGenerationResult(tuple(primitive_planes), tuple(audits))


def _atoms_at_top(
    ranked: tuple[_RankedAtom, ...],
    *,
    shift: float,
    c_z: float,
    config: TerminationConfig,
) -> tuple[_RankedAtom, ...]:
    """이 절단에서 **맨 위 표면에 오는** 원자들을 위에서부터 돌려준다.

    자른 뒤 ``frac_c`` 가 가장 큰 원자가 새 천장이다. 그 원자와 ``height_tolerance_A`` 안에
    있는 원자들이 같은 표면 층이다. 두 scan 규칙 모두에서 잘 정의된다 — 중점 cut 은 절단이
    원자 위가 아닐 뿐, "절단 바로 아래 원자" 는 언제나 있다.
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
    """``shift`` 에서 잘라 PrimitivePlane 모양 ``Atoms`` 를 만든다 (ID 는 아직 안 붙인다)."""

    atoms = oriented_bulk.to_atoms()
    fractional = atoms.get_scaled_positions(wrap=True)
    original_heights = atoms.positions[:, 2].copy()
    fractional[:, 2] = np.mod(fractional[:, 2] - float(shift), 1.0)

    # 절단면 **위에 정확히 놓인** 원자만 upper endpoint frac_c=1 로 둔다. 원자층 cut 에서는
    # 그 층이 여기 걸리고, 중점 cut 에서는 아무도 안 걸린다(절단이 원자 위가 아니므로).
    # 0.2 Å 그룹 전체를 평평하게 만들지는 않는다.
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


def _finish_plane(
    oriented_bulk: OrientedBulk,
    atoms: Atoms,
    *,
    shift: float,
    t_idx: int,
    candidate_ranks: tuple[int, ...],
    source_atom_uids: tuple[str, ...],
    termination_ordinal: int,
    config: TerminationConfig,
) -> PrimitivePlane:
    """잘린 ``Atoms`` 에 ID 와 provenance 를 붙여 :class:`PrimitivePlane` 으로 만든다."""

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
    return PrimitivePlane(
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
