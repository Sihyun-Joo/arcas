"""흡착 relaxation 전후 구조에서 code 0–4 anomaly를 판정한다."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from ase.neighborlist import NeighborList, get_connectivity_matrix, natural_cutoffs

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig, BondPolicy

# 저장된 code 2가 어느 정의에서 나왔는지 구분하는 규칙 ID. 조절할 물리 상수는 아니다.
DESORPTION_RULE = "covalent_contact_v1"


class AdsorptionAnomalyCode(IntEnum):
    """legacy DB 번호를 보존한 흡착 구조 상태 코드."""

    NORMAL = 0
    DISSOCIATED = 1
    DESORBED = 2
    INTERCALATED = 3
    SURFACE_RECONSTRUCTED = 4


@dataclass(frozen=True, slots=True)
class AnomalyAssessment:
    """한 configuration의 전체 anomaly 판정과 사람이 확인할 수 있는 근거.

    여러 이상이 동시에 나타날 수 있으므로 ``detected_codes``에는 전부 기록합니다.
    ``primary_code``는 기존 DB와 호환되도록 가장 작은 anomaly 번호 하나이며, 아무
    이상이 없으면 code 0입니다.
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
        """code 1–4가 하나라도 검출되었으면 ``True``를 반환한다."""

        return self.primary_code is not AdsorptionAnomalyCode.NORMAL

    @property
    def label(self) -> str:
        """Parquet와 보고서에 쓸 소문자 상태 이름을 반환한다."""

        return self.primary_code.name.lower()


def _validate_inputs(initial_atoms: Atoms, final_atoms: Atoms) -> np.ndarray:
    """두 구조의 원자 순서와 tag 계약을 검사하고 초기 tag 배열을 반환한다."""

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
    """최종 흡착종–slab의 최소 거리/공유결합 반지름 합을 무차원으로 반환한다.

    입력값
    ------
    atoms, adsorbate_indices, slab_indices
        tag 계약을 검사한 최종 구조와 흡착종/slab 인덱스입니다.

    기능
    ----
    높이나 특정 binding atom만 보면 요철 표면·H 접촉을 놓치므로 모든 쌍을 검사합니다.
    a/b 격자 방향만 주기적으로 처리하여 진공 너머 c 이미지와의 가짜 접촉을 막습니다.
    입력 객체를 바꾸지 않으며, 판정 배율이나 NeighborList skin은 사용하지 않습니다.

    반환값
    ------
    유한한 최소 거리 비율. 배율과의 비교는 호출하는 공통 anomaly 함수가 담당합니다.

    오류
    ----
    유효하지 않은 좌표·cell·반지름은 정상 구조로 분류하지 않고 ValueError를 냅니다.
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
    """legacy 거리 규칙으로 초기 흡착종 bond 수와 끊어진 bond 수를 센다.

    legacy와 같은 Cartesian 직접 거리를 사용합니다. 흡착종은 cell 경계에 걸치지
    않도록 배치되므로 minimum-image 변환을 새로 적용하지 않습니다.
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
    """fairchem과 같은 ASE natural-cutoff 연결성 행렬을 반환한다."""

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
    """fairchem code 4 규칙으로 새로 생기거나 사라진 surface bond 수를 센다.

    새 bond는 최종 normal 연결성이 reference의 완화된 연결성에도 없을 때, 사라진
    bond는 reference normal 연결성이 최종 완화 연결성에도 없을 때 셉니다. 대칭
    행렬의 같은 bond를 두 번 세지 않도록 상삼각 원소만 집계합니다.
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
    """relaxation 전후 구조를 비교해 anomaly code 0–4를 모두 판정한다.

    입력값
    ------
    initial_atoms, final_atoms
        같은 원자 순서와 tag를 가진 흡착 relaxation의 첫/마지막 ASE 구조입니다.
    reference_slab_atoms
        별도로 relaxation한 clean Slab이 있으면 그 최종 구조를 넘깁니다. 생략하면
        fairchem fallback과 같이 initial adslab의 tag 0/1 부분을 code 4 기준으로
        사용합니다.
    config
        실행 시작 시 읽은 immutable anomaly 설정입니다.

    반환값
    ------
    code 1(해리), 2(탈착), 3(삽입), 4(surface reconstruction)의 전체 검출 결과와
    핵심 거리·bond 수를 담은 :class:`AnomalyAssessment`입니다.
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
    """반응 적합성과 raw anomaly를 구분해 의도한 해리를 숨기지 않는다."""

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
        """YAML이 IntEnum을 사용자 객체로 보지 않도록 raw 번호도 builtin int로 저장한다."""
        result = asdict(self)
        result["raw"]["primary_code"] = int(self.raw.primary_code)
        result["raw"]["detected_codes"] = [
            int(code) for code in self.raw.detected_codes
        ]
        return result


def _uid_pairs(atoms, indices, *, cutoff_multiplier):
    """표면 평행 PBC만 사용해 UID별 결합 근거를 만든다."""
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
    """진행 중 TS는 아직 결합한 fragment 전체의 접촉으로 평가한다."""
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
    """입력값: 같은 UID 순서의 기준 IS/평가 구조, 반응 규칙, is/fs/ts 상태.

    기능: raw anomaly는 그대로 보존하고 허용된 결합 변화만 별도 승인한다.
    반환값: 적합성, 위반 사유, UID bond-pair와 fragment별 slab 접촉 근거.
    오류: 모호한 UID/정책/원자 대응은 ValueError를 낸다.
    mobility_mask와 position_tolerance_A를 명시하면 허용한 표면 재구성은 raw code만 보존하고,
    고정 원자 이동은 별도 실패로 기록한다. tolerance는 호출자의 기하 YAML을 공유한다.
    주의: TS에 FS의 완전 절단을 강제하지 않으며 새로운 에너지/힘 수렴 기준은 만들지 않는다.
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
    # FS는 사전 선언한 fragment, TS/IS는 실제 남은 결합의 연결성으로 접촉을 평가한다.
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
        # 명시한 표면 자유도는 허용하되 raw code 4를 지우거나 fixed 이동을 승인하지 않는다.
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
