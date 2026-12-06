"""유한 구조(flake, 입자) 자르기에서 flake·입자 builder가 함께 쓰는 엔진.

이 모듈의 책임
-------------
1. **순수 병진** — 주기 구조를 회전 없이 자기 자신에 겹치는 병진(centering 포함).
2. **화학식 단위 묶기** — 주기 cell 원자를 "단위 중심 원자 + 구성 원자"로 묶는다. 단위 중심의 위치로
   자르면 모양과 상관없이 조성이 bulk 화학식의 정수배가 된다.
3. **단위 펼치기** — 고른 단위 중심마다 구성 원자를 같은 상대 위치에 놓아 유한 구조를 만든다.
4. **조성 맞추기(trim)** — 원자 단위로 자른 뒤 남는 원소를 배위수가 낮은 원자부터 지운다.
5. **배위수, 결합 덩어리, 진공 상자** 같은 공통 도우미.

용어: "단위 중심(unit center)"은 화학식 단위마다 하나인 기준 원소 원자다. 배치(``Placement``)의
"기준점(anchor)"과는 다른 개념이다.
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

#: 원자 배열 이름(flake·입자 공통).
UNIT_ARRAY = "unit_index"
UNIT_CENTER_ARRAY = "is_unit_center"
PARENT_UID_ARRAY = "parent_atom_uid"

Stoichiometry = Literal["units", "trim", "none"]
#: 비주기 방향 임시 cell의 여유(Å). 이웃 탐색용이며 결과 거리에는 영향이 없다.
_CELL_MARGIN_A = 10.0
STOICHIOMETRY_MODES = ("units", "trim", "none")


# --------------------------------------------------------------------------- 공통 도우미
def reduced_composition(symbols) -> dict[str, int]:
    """화학식을 최대공약수로 나눈 원소별 정수비. 예: Zr4O8 → {O: 2, Zr: 1}."""

    counts = composition_of(symbols)
    divisor = 0
    for count in counts.values():
        divisor = gcd(divisor, count)
    return {s: c // divisor for s, c in counts.items()}


def unit_symbol_candidates(symbols) -> list[str]:
    """화학식 단위당 정확히 1개인 원소들(단위 중심 후보)."""

    counts = composition_of(symbols)
    units = 0
    for count in counts.values():
        units = gcd(units, count)
    return [s for s, c in counts.items() if c == units]


def reference_symbol(atoms: Atoms, requested: str | None = None) -> str:
    """모양 중심·간격·방향의 기준 원소.

    ``requested``가 있으면 그 원소(구조에 있어야 함). 없으면 단위당 1개인 원소 중 원자번호가 가장 큰 것,
    그런 원소가 없으면 가장 무거운 원소.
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
    """원자 범위 + ``vacuum_A``(전체 여유) 크기의 직교 상자에 담는다(제자리 수정).

    입력값: 유한 구조 ``atoms``, 축마다 원자 범위 바깥에 더할 전체 여유 ``vacuum_A``(Å, 양쪽에 반씩).
    반환값: 적용한 평행이동 벡터(Å). PBC는 모두 켠다(ARCAS 구조 객체 규약).
    """

    lo, hi = atoms.positions.min(axis=0), atoms.positions.max(axis=0)
    atoms.set_cell(np.diag(hi - lo + float(vacuum_A)))
    shift = float(vacuum_A) / 2.0 - lo
    atoms.translate(shift)
    atoms.pbc = True
    return shift


def coordination_numbers(atoms: Atoms, *, bond_scale: float) -> np.ndarray:
    """원자별 이웃 수. ``atoms.pbc``가 켜진 방향은 주기 image를 포함한다.

    이웃 = 두 원자의 ASE natural cutoff(공유결합 반지름) 합 × ``bond_scale`` 안. 반환값: ``(n,)`` 정수 배열.
    유한 구조는 ``pbc``를 끄고 넘긴다(상자에 담은 구조는 PBC가 켜져 있어 진공이 작으면 image와 이웃이 된다).
    """

    work = _with_finite_cell(atoms)
    cutoffs = natural_cutoffs(work, mult=float(bond_scale))
    first = neighbor_list("i", work, cutoffs)
    return np.bincount(first, minlength=len(work))


def bonded_components(atoms: Atoms, *, bond_scale: float) -> np.ndarray:
    """결합으로 이어진 원자 덩어리 번호(평균 z가 낮은 덩어리부터 0, 1, …). 주기 방향 결합도 잇는다.

    결합 판정은 :func:`coordination_numbers`와 같다. 반환값: ``(n,)`` 정수 배열. vdW 층 판정(flake ``layer``
    두께, :func:`~arcas.structures.slicing.slice_slab_unit` 검사)에 쓴다.
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    work = _with_finite_cell(atoms)
    cutoffs = natural_cutoffs(work, mult=float(bond_scale))
    first, second = neighbor_list("ij", work, cutoffs)
    graph = coo_matrix((np.ones(len(first)), (first, second)), shape=(len(work), len(work)))
    _, labels = connected_components(graph, directed=False)
    mean_z = {label: work.positions[labels == label, 2].mean() for label in set(labels.tolist())}
    order = {label: rank for rank, label in enumerate(sorted(mean_z, key=lambda k: (mean_z[k], k)))}
    return np.array([order[label] for label in labels], dtype=int)


def _with_finite_cell(atoms: Atoms) -> Atoms:
    """주기가 꺼진 방향에 원자 범위를 덮는 cell을 넣고 원자를 그 안으로 옮긴 복사본(ASE 이웃 탐색 속도용).

    원자가 cell 밖(음수 좌표)에 있으면 ASE 이웃 탐색이 수백 배 느려진다. 평행이동만 하므로 거리는 같다.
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
            work.positions[:, axis] -= work.positions[:, axis].min() - _CELL_MARGIN_A / 2.0
    work.set_cell(cell, scale_atoms=False)
    return work


# --------------------------------------------------------------------------- 순수 병진
def pure_translations(atoms: Atoms, *, config: BulkConfig) -> np.ndarray:
    """주기 구조를 회전 없이 자기 자신에 겹치는 분율 병진(격자 벡터·항등 제외), 성분 ``[0, 1)``.

    입력값
    ------
    atoms
        주기 구조. 비주기 방향이 있어도 3차원 주기로 보고 분석한다.
    config
        공간군 허용오차(:class:`BulkConfig`). 호출하는 쪽이 구조의 설정(예: ``slab_unit.structure_config.bulk``)
        에서 길이 허용오차만 바꿔 넘긴다. 분석은 ARCAS 공통 경로
        :func:`arcas.structures.symmetry.make_spacegroup_analyzer`를 쓴다.

    반환값
    ------
    ``(n, 3)`` 분율 병진. 없으면 ``(0, 3)``.

    주의
    ----
    원소만 보고 자기 모멘트·전하는 보지 않는다. 반강자성 정렬처럼 자기 모멘트가 병진 대칭을 깨는 구조에서는
    실제보다 많은 병진이 나온다.
    """

    from pymatgen.io.ase import AseAtomsAdaptor

    from arcas.structures.symmetry import make_spacegroup_analyzer

    periodic = atoms.copy()
    periodic.pbc = True
    structure = AseAtomsAdaptor.get_structure(periodic)
    operations = make_spacegroup_analyzer(structure, config=config).get_symmetry_operations(cartesian=False)
    out: list[np.ndarray] = []
    for operation in operations:
        if not np.allclose(operation.rotation_matrix, np.eye(3)):
            continue
        t = np.mod(operation.translation_vector, 1.0)
        t = np.where(np.isclose(t, 1.0, atol=1e-6), 0.0, t)
        if np.allclose(t, 0.0, atol=1e-6) or any(np.allclose(t, u, atol=1e-6) for u in out):
            continue
        out.append(t)
    return np.array(out, dtype=float).reshape(-1, 3)


# --------------------------------------------------------------------------- 화학식 단위
@dataclass(frozen=True)
class FormulaUnits:
    """주기 cell 원자들의 화학식 단위 묶음.

    Attributes
    ----------
    unit_symbol
        단위 중심 원소(단위마다 정확히 1개).
    unit_of
        원자별 소속 단위 중심 원자의 index(입력 ``Atoms`` 기준). 단위 중심은 자기 자신.
    offset
        원자별 "단위 중심 → 이 원자" 벡터(Å, 최소 image).
    max_radius_A
        단위 안 가장 먼 구성 원자 거리(Å).
    """

    unit_symbol: str
    unit_of: np.ndarray
    offset: np.ndarray
    max_radius_A: float

    @property
    def centers(self) -> np.ndarray:
        """단위 중심 원자 index(오름차순)."""

        return np.flatnonzero(self.unit_of == np.arange(len(self.unit_of)))

    @classmethod
    def atomwise(cls, atoms: Atoms, unit_symbol: str) -> "FormulaUnits":
        """원자 하나하나를 단위로 보는 묶음(trim, none 모드). 단위 중심 = 모든 원자."""

        return cls(unit_symbol, np.arange(len(atoms)), np.zeros((len(atoms), 3)), 0.0)


def assign_formula_units(
    atoms: Atoms,
    *,
    groups: np.ndarray | None = None,
    unit_symbol: str | None = None,
    max_unit_radius_A: float,
) -> FormulaUnits:
    """주기 cell 원자를 화학식 단위로 묶는다.

    입력값
    ------
    atoms
        주기 cell. ``atoms.pbc``가 켜진 방향은 최소 image로 거리를 잰다.
    groups
        원자별 그룹 번호(예: vdW 층). 같은 그룹 안에서만 묶는다. ``None``이면 전체가 한 그룹.
    unit_symbol
        단위 중심 원소. ``None``이면 단위당 1개인 원소 중 원자번호가 가장 큰 것.
    max_unit_radius_A
        단위 중심에서 구성 원자까지 허용 거리 상한(Å).

    기능
    ----
    원소마다 "단위 중심을 (원소 개수 / 단위 수)번 복제한 자리"와 그 원소 원자들 사이에서 거리 합이
    최소인 일대일 대응(Hungarian)을 찾는다. 모든 단위가 같은 조성이 된다.

    오류
    ----
    그룹이 화학량론이 아니거나, 단위당 1개인 원소가 없거나(예: Fe₃O₄), 대응 거리가 상한을 넘으면
    ``ValueError``.
    """

    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    group_ids = np.zeros(len(atoms), dtype=int) if groups is None else np.asarray(groups, dtype=int)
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
                atoms.positions[slots], atoms.positions[targets], cell=atoms.cell, pbc=atoms.pbc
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
    return FormulaUnits(unit_symbol=str(chosen), unit_of=unit_of, offset=offset, max_radius_A=radius)


def expand_units(
    points: np.ndarray,
    owners: np.ndarray,
    units: FormulaUnits,
    numbers: np.ndarray,
    *,
    tags: dict[str, np.ndarray] | None = None,
) -> tuple[Atoms, np.ndarray]:
    """고른 단위 중심 위치마다 단위 구성 원자를 놓아 유한 구조를 만든다.

    입력값
    ------
    points
        고른 단위 중심의 위치 ``(n, 3)``(격자 image 포함).
    owners
        각 점이 어느 cell 원자(단위 중심)의 image인지 ``(n,)``.
    units
        :class:`FormulaUnits`.
    numbers
        cell 원자의 원자번호.
    tags
        점마다 붙일 추가 정수 배열 ``{이름: (n,)}``(예: slice 번호). 구성 원자에 그대로 복사된다.

    반환값
    ------
    ``(Atoms, source)``. ``source``는 원자별 원 cell 원자 index(계보용). 배열 ``unit_index``,
    ``is_unit_center``와 ``tags``의 배열이 붙어 있다.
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


#: 잘라 낸 구조로 옮기지 않는 원자 배열: 새로 만드는 것(번호·위치), 의미가 바뀌는 것(표면 tag, 운동량),
#: 이름을 바꿔 옮기는 것(atom_uid → parent_atom_uid).
_NOT_CARRIED = frozenset({"numbers", "positions", "tags", "momenta", "atom_uid", PARENT_UID_ARRAY})


def carry_arrays(target: Atoms, parent: Atoms, source: np.ndarray) -> None:
    """부모 주기 cell의 원자 배열을 잘라 낸 구조로 옮긴다(제자리 수정).

    입력값
    ------
    target
        :func:`expand_units`로 만든 구조.
    parent
        원자 index ``source``가 가리키는 부모 cell.
    source
        ``target`` 원자별 부모 원자 index.

    기능
    ----
    ``atom_uid``(또는 부모가 이미 가진 ``parent_atom_uid``)는 ``parent_atom_uid``로, 자기 모멘트·전하처럼
    원자에 딸린 나머지 배열은 같은 이름으로 옮긴다. 표면 ``tags``와 ``momenta``는 옮기지 않는다.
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
    """원자를 지워 조성을 ``composition``의 정수배로 맞춘다.

    입력값
    ------
    atoms
        원자 단위로 자른 유한 구조.
    composition
        목표 정수비(예: ``{"Zr": 1, "O": 2}``).
    center
        구조 중심(``atoms``와 같은 좌표). 길이 2면 xy 거리(flake), 3이면 3차원 거리(입자).
    bond_scale
        배위수 판정 배율.

    기능
    ----
    가능한 최대 배수 k = min(개수 // 비)를 정하고 넘치는 원소를 하나씩 지운다. 이웃 목록은 한 번만 만들고,
    지울 때마다 이웃의 배위수만 1씩 줄인다. 지울 원자 고르는 순서:

    1. 지우면 고립되는(배위수 0이 되는) 이웃이 적은 원자
    2. 배위수가 낮은 원자
    3. 중심에서 먼 원자
    4. index가 큰 원자

    1번 규칙이 없으면 가장자리 양이온을 지울 때 거기에만 붙어 있던 음이온이 결합 없이 남는다
    (o-ZrO₂(111) hexagon에서 O 7개).

    반환값
    ------
    ``(남길 원자 bool mask, 원소별 지운 개수)``.

    오류
    ----
    모양 안에 목표 원소가 하나도 없거나 화학식 단위 하나보다 작으면 ``ValueError``.

    주의
    ----
    지운 원자 수가 모양의 회전 대칭 차수의 배수가 아니면 모양 대칭이 깨진다. 지운 개수를 기록해 보여야 한다.
    """

    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
    missing = sorted(set(composition) - set(symbols.tolist()))
    if missing:
        raise ValueError(f"cut region lost every atom of {missing}; enlarge the shape")
    multiple = min(int(np.sum(symbols == s)) // r for s, r in composition.items())
    if multiple < 1:
        raise ValueError("cut region is smaller than one formula unit")
    # 거리 기준은 원래 좌표다(_with_finite_cell은 이웃 탐색용으로 원자를 평행이동한다)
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
    # orphaning[i] = i를 지우면 고립되는 이웃 수(= 남은 이웃이 i 하나뿐인 이웃 수)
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
                (-candidates, -radial[candidates], coordination[candidates], orphaning[candidates])
            )
            victim = int(candidates[order[0]])
            if coordination[victim] == 1:  # victim이 지워지므로 마지막 이웃 k는 더 이상 victim을 고립시키지 않는다
                k = neighbors[victim][keep[neighbors[victim]]][0]
                orphaning[k] -= 1
            keep[victim] = False
            for j in neighbors[victim]:
                if not keep[j]:
                    continue
                coordination[j] -= 1
                if coordination[j] == 1:  # j의 마지막 이웃 k를 지우면 j가 고립된다
                    k = neighbors[j][keep[neighbors[j]]][0]
                    orphaning[k] += 1
    return keep, removed
