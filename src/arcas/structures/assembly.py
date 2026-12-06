"""flake·입자·slab을 기판 slab 위에 올린다(add_on).

공통 배치 순서(:class:`~arcas.structures.heterostructure.Placement`)
--------------------------------------------------------------------
```text
기준점 고르기(올린 구조 아랫면, 기판 윗면) → 정렬 방향 맞추기 + rotation_deg 회전(기준점 수직축 둘레)
→ 기준점을 같은 수직축 위에(+ offset) → 높이(height_A) 또는 간격(gap_A) 맞추기
→ 기판 원자 + 올린 구조 원자를 한 cell에 (component 배열로 구분)
```

- 유한 구조(flake, 입자)는 **모든 회전각에서** 면내 image와 ``image_gap_A`` 이상 떨어지도록 기판 크기를
  정한다(기판을 SlabUnit으로 주면 자동, Slab으로 주면 현재 각도에서 검사).
- 거리 계산은 축소 기저 cell로 접은 원자와 주기 image에 KD-tree(scipy ``cKDTree``)를 쓴다. 찾는 반지름 안의
  image를 모두 본다.
- 회전한 뒤 원자를 cell 안으로 wrap하지 않는다. 회전각만 다른 구조끼리 원자 순서가 같다.
- slab_on_slab은 고정 회전각에서 :func:`~arcas.structures.coincidence.find_coincidence_cell`로 정합
  supercell을 찾고 변형을 ``strain_on``에 따라 나눈다.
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
#: 분율 좌표 경계 판정의 수치 여유(부동소수 비교용).
_FRAC_EPS = 1e-8
#: 한쪽 구성 요소에만 있을 때 0으로 채우는 ASE 물리 배열.
_PHYSICAL_ZERO_ARRAYS = frozenset({"initial_magmoms", "initial_charges", "momenta"})


# =========================================================================== 거리
# 면내 주기 거리는 모두 같은 방식으로 잰다: 두 원자 집합을 축소 기저 cell 안으로 접고(평행이동이라 거리 불변),
# 기판 쪽에 ±n칸 image를 붙인 뒤 KD-tree로 찾는다. n은 찾는 반지름을 덮도록 정한다(최소 2칸: 축소 기저에서
# 최소 image를 보장하는 범위, :func:`~arcas.structures.inplane_frames.minimum_image_xy`와 같다).
def _fold_xy(points: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """xy를 축소 기저 cell [0, 1)² 안으로 접은 복사본."""

    folded = np.array(points, dtype=float)
    frac = folded[:, :2] @ np.linalg.inv(basis)
    folded[:, :2] = (frac - np.floor(frac)) @ basis
    return folded


def _tiled(points: np.ndarray, cell2d: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(접은 원자 위치, ±n칸 image를 붙인 위치, image의 원 원자 index). ``reach``(Å) 안의 image를 모두 포함한다."""

    basis = reduced_basis(cell2d)
    folded = _fold_xy(points, basis)
    width = abs(float(np.linalg.det(basis))) / float(np.linalg.norm(basis, axis=1).max())  # cell의 가장 좁은 폭
    n = max(2, int(np.ceil(reach / width)) + 1)
    steps = np.arange(-n, n + 1)
    shifts = np.array([i * basis[0] + j * basis[1] for i in steps for j in steps])
    tiled = (folded[None, :, :2] + shifts[:, None, :]).reshape(-1, 2)
    tiled = np.c_[tiled, np.tile(folded[:, 2], len(shifts))]
    return folded, tiled, np.tile(np.arange(len(points)), len(shifts))


def _min_distance(over: np.ndarray, sub: np.ndarray, cell2d: np.ndarray) -> float:
    """두 원자 집합 사이 최소 거리(면내 주기 포함)."""

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    _, tiled, _ = _tiled(sub, cell2d, 0.0)
    distances, _ = cKDTree(tiled).query(_fold_xy(over, basis), k=1)
    return float(distances.min())


def _gap_shift(over: np.ndarray, sub: np.ndarray, cell2d: np.ndarray, gap: float) -> float:
    """가장 가까운 원자 간 거리가 정확히 ``gap``이 되도록 올린 구조를 z로 옮길 양.

    면내 거리 d_xy ≤ gap인 쌍(모든 주기 image 포함)마다 필요한 수직 거리 √(gap² − d_xy²)를 만족시키는 최소
    이동(해석해). 그런 쌍이 없으면 가장 높은 기판 원자 위 ``gap``에 가장 낮은 원자를 둔다.
    """

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    _, tiled, owner = _tiled(sub, cell2d, gap)
    folded = _fold_xy(over, basis)
    pairs = cKDTree(folded[:, :2]).sparse_distance_matrix(cKDTree(tiled[:, :2]), gap, output_type="ndarray")
    if len(pairs) == 0:
        return float(sub[:, 2].max() + gap - over[:, 2].min())
    rows, cols, dxy = pairs["i"], pairs["j"], pairs["v"]
    vertical = np.sqrt(np.maximum(gap**2 - dxy**2, 0.0))
    return float(np.max(sub[owner[cols], 2] + vertical - over[rows, 2]))


def _image_clearance(over: np.ndarray, cell2d: np.ndarray) -> float:
    """유한 구조와 그 면내 주기 image 사이의 최소 원자 간 거리(정확값).

    image가 더 가까울 수 있는 것은 이동 벡터 길이 < 2 × (xy 반지름) + 최소 거리인 경우뿐이다. 가장 짧은 이동으로
    최소 거리의 상한을 먼저 얻고, 그 길이를 덮는 칸 수(cell 폭 기준)까지 모든 이동을 짧은 것부터 본다. 긴 띠
    모양이 작은 cell에 놓여도 먼 image를 놓치지 않는다.
    """

    from scipy.spatial import cKDTree

    basis = reduced_basis(cell2d)
    radius = float(np.linalg.norm(over[:, :2] - over[:, :2].mean(axis=0), axis=1).max())
    tree = cKDTree(over)

    def clearance(shift: np.ndarray) -> float:
        distances, _ = tree.query(over + np.r_[shift, 0.0], k=1)
        return float(distances.min())

    best = clearance(basis[0])  # 상한
    width = abs(float(np.linalg.det(basis))) / float(np.linalg.norm(basis, axis=1).max())
    n = int(np.ceil((2.0 * radius + best) / width)) + 1
    steps = range(-n, n + 1)
    shifts = sorted(
        (i * basis[0] + j * basis[1] for i in steps for j in steps if (i, j) != (0, 0)),
        key=lambda v: float(np.linalg.norm(v)),
    )
    for shift in shifts:
        if np.linalg.norm(shift) >= 2.0 * radius + best:
            break  # 짧은 순이므로 뒤는 모두 더 길다
        best = min(best, clearance(shift))
    return best


def _interface(positions: np.ndarray, *, side: str, tolerance: float) -> np.ndarray:
    """아랫면(side='bottom') 또는 윗면(side='top') 계면 원자 index."""

    z = positions[:, 2]
    if side == "bottom":
        return np.flatnonzero(z <= z.min() + tolerance)
    return np.flatnonzero(z >= z.max() - tolerance)


# =========================================================================== 기판 크기
def _slab_config_for_clearance(slab_unit: SlabUnit, length: float, base: SlabBuildConfig) -> SlabBuildConfig:
    """adsorption 반복 규칙(nx = ⌈min_ab/|a|⌉)으로 만든 supercell의 최단 벡터가 ``length`` 이상인 가장 작은
    ``min_ab_A``."""

    cell = np.asarray(slab_unit.to_atoms(copy=False).cell.array, dtype=float)
    a_len, b_len = float(np.linalg.norm(cell[0])), float(np.linalg.norm(cell[1]))
    candidate = max(base.min_ab_A, length)
    limit = candidate + 4.0 * length + 10.0 * max(a_len, b_len)  # 안전 상한(이보다 크게 늘릴 일은 없다)
    while candidate <= limit:
        nx = max(1, int(np.ceil(candidate / a_len)))
        ny = max(1, int(np.ceil(candidate / b_len)))
        if np.linalg.norm(reduced_basis(np.array([nx * cell[0, :2], ny * cell[1, :2]]))[0]) >= length:
            return replace(base, min_ab_A=float(candidate))
        candidate += min(a_len, b_len)
    raise ValueError("could not find a substrate repeat for the requested image clearance")


def size_substrate(
    slab_unit: SlabUnit,
    overlayer_radius_A: float,
    *,
    slab_config: SlabBuildConfig | None = None,
    config: AssemblyConfig | None = None,
) -> Slab:
    """반지름 ``overlayer_radius_A``인 유한 구조가 **어느 회전각에서도** image와 ``image_gap_A`` 이상 떨어지는
    가장 작은 adsorption Slab.

    조건: supercell 최단 면내 격자 벡터 ≥ 2 × 반지름 + ``image_gap_A``. 반복은 ARCAS adsorption 규칙을 그대로
    쓰므로 Slab 계보가 유지된다. 반지름은 회전축(기준점)에서 가장 먼 원자까지의 xy 거리다
    (:func:`overlayer_radius`).

    입력값
    ------
    slab_unit
        기판 SlabUnit.
    overlayer_radius_A
        올릴 유한 구조의 회전 반지름(Å).
    slab_config
        두께·진공 등 Slab 설정. ``None``이면 ``slab_unit.structure_config.slab``. 면내 최소 길이만 이 함수가 바꾼다.
    config
        :class:`AssemblyConfig`(``image_gap_A``). ``None``이면 ``configs/structures/assembly.yaml``.

    반환값
    ------
    adsorption :class:`Slab`.

    오류
    ----
    반복 수를 찾지 못하면 ``ValueError``.
    """

    cfg = config or AssemblyConfig.from_yaml()
    base = slab_config or slab_unit.structure_config.slab
    length = 2.0 * float(overlayer_radius_A) + cfg.image_gap_A
    return slab_unit.build_slab(SlabPurpose.ADSORPTION, config=_slab_config_for_clearance(slab_unit, length, base))


# =========================================================================== 기준점과 방향
def _anchor_point(
    atoms: Atoms, spec, *, tolerance_A: float, axis_xy: np.ndarray | None = None, axis_index: int | None = None
) -> tuple[np.ndarray, int]:
    """(기준점 xy, 기준 원자 index). ``"axis"``는 주어진 축(flake), ``"center"``는 계면 원자 중 xy 중심에 가장
    가까운 원자, 정수는 그 원자."""

    if isinstance(spec, str) and spec == "axis":
        if axis_xy is None or axis_index is None:
            raise ValueError("anchor_overlayer='axis' needs a Flake")
        return np.asarray(axis_xy, dtype=float).copy(), int(axis_index)
    if isinstance(spec, str):
        bottom = _interface(atoms.positions, side="bottom", tolerance=tolerance_A)
        middle = atoms.positions[:, :2].mean(axis=0)
        index = int(bottom[np.argmin(np.linalg.norm(atoms.positions[bottom, :2] - middle, axis=1))])
    else:
        index = int(spec)
        if index >= len(atoms):
            raise ValueError("anchor_overlayer index is out of range")
    return atoms.positions[index, :2].copy(), index


def overlayer_anchor(structure: AtomicStructure, spec, *, tolerance_A: float) -> tuple[np.ndarray, int]:
    """올린 구조의 기준점 xy와, 높이·기록에 쓸 기준 원자 index(:class:`Placement` ``anchor_overlayer`` 해석).

    ``"axis"``는 Flake 모양 중심축(원자 위가 아니어도 됨)이고 기준 원자는 ``axis_index``다.
    """

    if isinstance(structure, Flake):
        return _anchor_point(
            structure.to_atoms(copy=False), spec, tolerance_A=tolerance_A,
            axis_xy=structure.axis_xy, axis_index=structure.axis_index,
        )
    return _anchor_point(structure.to_atoms(copy=False), spec, tolerance_A=tolerance_A)


def overlayer_radius(structure: AtomicStructure, placement: Placement, *, config: AssemblyConfig) -> float:
    """회전축(기준점)에서 가장 먼 원자까지의 xy 거리(Å). 기판 크기 계산에 쓴다."""

    pivot, _ = overlayer_anchor(structure, placement.anchor_overlayer, tolerance_A=config.interface_tolerance_A)
    positions = structure.to_atoms(copy=False).positions[:, :2]
    return float(np.linalg.norm(positions - pivot, axis=1).max())


def substrate_anchor(atoms: Atoms, spec, *, tolerance_A: float) -> int:
    """기판 기준 원자 index. ``"center"``: 윗면(``tolerance_A`` 안) 원자 중 cell 중심에 가장 가까운 원자.

    정수면 그 원자 index를 그대로 쓴다. 원자 수 이상이면 ``ValueError``.
    """

    if not isinstance(spec, str):
        if int(spec) >= len(atoms):
            raise ValueError("anchor_substrate index is out of range")
        return int(spec)
    top = _interface(atoms.positions, side="top", tolerance=tolerance_A)
    cell = np.asarray(atoms.cell.array, dtype=float)
    middle = (cell[0, :2] + cell[1, :2]) / 2.0
    return int(top[np.argmin(np.linalg.norm(atoms.positions[top, :2] - middle, axis=1))])


def slab_frame(structure: Slab | SlabUnit) -> np.ndarray:
    """Slab/SlabUnit의 단위(면내 반복 전) cell. Slab이면 a/nx, b/ny."""

    cell = np.asarray(structure.to_atoms(copy=False).cell.array, dtype=float).copy()
    if isinstance(structure, Slab):
        cell[0] /= structure.repeat[0]
        cell[1] /= structure.repeat[1]
    return cell


def _frame(structure: AtomicStructure, oriented_bulk: "OrientedBulk | None") -> tuple[np.ndarray, np.ndarray | None]:
    """방향 지정용 (frame cell, conventional cell). Flake·Particle은 자기 속성, slab은 단위 cell과 부모 OrientedBulk."""

    if isinstance(structure, (Slab, SlabUnit)):
        conventional = None if oriented_bulk is None else conventional_cell_in_frame(oriented_bulk)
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
    """올린 구조에 적용할 총 회전각(°) = 정렬각 + ``rotation_deg``."""

    over_frame, over_conv = _frame(overlayer, overlayer_oriented_bulk)
    sub_frame, sub_conv = _frame(substrate, substrate_oriented_bulk)
    direction_over = resolve_inplane_direction(placement.align_overlayer, frame_cell=over_frame, conventional_cell=over_conv)
    direction_sub = resolve_inplane_direction(placement.align_substrate, frame_cell=sub_frame, conventional_cell=sub_conv)
    return angle_deg(direction_sub) - angle_deg(direction_over) + float(placement.rotation_deg)


# =========================================================================== 조립 핵심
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
    """회전 → 면내 맞춤 → 높이 맞춤 → 한 cell로 합치기. 조립 구조와 측정값을 반환한다."""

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
        over[:, 2] += sub.positions[sub_top, 2].mean() + placement.height_A - over[over_bottom, 2].mean()
        rule = {"height_A": float(placement.height_A)}
    else:
        gap = placement.gap_A if placement.gap_A is not None else config.default_gap_A
        over[:, 2] += sub.positions[:, 2].max() + gap - over[:, 2].min()  # 먼저 겹치지 않게 띄운다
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
    """add_on 인자를 저장 가능한 plain 값으로(설정 객체는 dict, OrientedBulk는 ID)."""

    plain: dict[str, Any] = {}
    for key, value in options.items():
        if value is None or isinstance(value, (bool, int, float, str)):
            plain[key] = value
        elif isinstance(value, tuple):
            plain[key] = list(value)
        elif hasattr(value, "__dataclass_fields__"):
            plain[key] = asdict(value)
        elif hasattr(value, "oriented_bulk_id"):
            plain[key] = {"oriented_bulk_id": value.oriented_bulk_id, "miller": list(value.miller)}
        else:
            plain[key] = repr(value)
    return plain


def _missing_values(reference: np.ndarray, count: int, name: str) -> np.ndarray:
    """한쪽 구성 요소에만 있는 원자 배열을 다른 쪽에 채울 값.

    정수 -1(``tags``는 0), bool ``False``, 실수 NaN, 문자열 ``""``. 의미 있는 값과 섞이지 않는 표시값이다.
    ASE가 계산에 쓰는 물리 배열(``initial_magmoms``, ``initial_charges``, ``momenta``)은 0으로 채운다(NaN이
    계산기 입력으로 들어가지 않게). ``masses``는 호출하는 쪽에서 원소 질량으로 채운다.
    """

    shape = (count, *reference.shape[1:])
    kind = reference.dtype.kind
    if name in _PHYSICAL_ZERO_ARRAYS:
        return np.zeros(shape, dtype=reference.dtype)
    if kind == "b":
        return np.zeros(shape, dtype=bool)
    if kind in "iu":
        return np.full(shape, 0 if name == "tags" else -1, dtype=reference.dtype if kind == "i" else int)
    if kind == "f":
        return np.full(shape, np.nan, dtype=reference.dtype)
    return np.full(shape, "", dtype=reference.dtype if kind in "US" else object)


def _combine(substrate: Atoms, overlayer: Atoms, *, cell: np.ndarray) -> Atoms:
    """두 구성 요소의 원자와 원자 배열을 모두 보존해 합친다(기판 → 올린 구조 순서).

    한쪽에만 있는 배열은 :func:`_missing_values`로 채운다. 올린 구조에 ``atom_uid``가 없고
    ``parent_atom_uid``가 있으면 그 값을 ``atom_uid``로 쓴다(부모 원자로 되짚을 수 있게).

    계보 단계 주의: 기판 원자의 ``atom_uid``는 SlabUnit 단계, ``parent_atom_uid``는 OrientedBulk 단계 UID다.
    flake 원자는 ``atom_uid``와 ``parent_atom_uid`` 모두 부모 SlabUnit 단계 UID다.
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
        if upper is None and name == "atom_uid" and "parent_atom_uid" in overlayer.arrays:
            upper = overlayer.arrays["parent_atom_uid"]
        reference = lower if lower is not None else upper
        if name == "masses":  # 질량은 원소 질량으로 채운다
            from ase.data import atomic_masses

            lower = lower if lower is not None else atomic_masses[substrate.numbers]
            upper = upper if upper is not None else atomic_masses[overlayer.numbers]
        lower = lower if lower is not None else _missing_values(reference, len(substrate), name)
        upper = upper if upper is not None else _missing_values(reference, len(overlayer), name)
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
    """flake·입자처럼 유한한 구조를 올리는 공통 경로."""

    tol = config.interface_tolerance_A
    pivot_xy, pivot_index = overlayer_anchor(overlayer, placement.anchor_overlayer, tolerance_A=tol)
    atoms = overlayer.to_atoms()
    radius = overlayer_radius(overlayer, placement, config=config)
    if isinstance(substrate, SlabUnit):
        slab = size_substrate(substrate, radius, slab_config=options.get("slab_config"), config=config)
    elif isinstance(substrate, Slab):
        slab = substrate
    else:
        raise TypeError("substrate must be an ARCAS Slab or SlabUnit")
    sub_atoms = slab.to_atoms()
    shortest = float(np.linalg.norm(reduced_basis(np.asarray(sub_atoms.cell.array, dtype=float)[:2, :2])[0]))
    rotation = _alignment_angle(placement, overlayer, slab, substrate_oriented_bulk=options.get("substrate_oriented_bulk"))
    combined, measured = _stack(
        sub_atoms,
        slab_frame(slab)[:2, :2],
        atoms,
        pivot_xy=pivot_xy,
        pivot_index=pivot_index,
        sub_anchor=substrate_anchor(sub_atoms, placement.anchor_substrate, tolerance_A=tol),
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
    if options.get("check_images", True) and measured["image_clearance_A"] < config.image_gap_A:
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


# =========================================================================== 공개 함수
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
    """flake를 기판 slab 위에 올린다.

    입력값
    ------
    flake
        :class:`Flake`. 아랫면(``slice_index == 0``)이 기판을 향한다.
    substrate
        :class:`Slab` 또는 :class:`SlabUnit`. SlabUnit이면 flake가 **모든 회전각에서** image와
        ``image_gap_A`` 이상 떨어지도록 adsorption Slab 크기를 정해 만든다(:func:`size_substrate`).
    placement
        :class:`Placement`. ``None``이면 기본값(가운데 원자끼리, 최단 격자 벡터끼리 나란히, 회전 0, 기본 간격).
    check_images
        ``True``면 면내 image와의 거리가 ``image_gap_A``보다 작을 때 오류.
    slab_config
        SlabUnit으로 기판을 만들 때의 두께·vacuum 설정(``min_ab_A``는 자동으로 덮어쓴다).
    substrate_oriented_bulk
        기판의 부모 OrientedBulk. ``align_substrate``에 ``[uvw]``를 쓸 때 필요하다.
    config
        :class:`AssemblyConfig`. ``None``이면 ``configs/structures/assembly.yaml``.

    반환값
    ------
    :class:`Heterostructure` (``kind = flake_on_slab``).
    """

    if not isinstance(flake, Flake):
        raise TypeError("flake must be an ARCAS Flake")
    options = {"check_images": check_images, "slab_config": slab_config, "substrate_oriented_bulk": substrate_oriented_bulk}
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
    """입자를 기판 slab 위에 올린다.

    입력값
    ------
    particle
        :class:`Particle`.
    contact_facet
        기판을 향할 면의 Miller 지수(작업 conventional cell 기준). 그 면의 바깥 법선이 −z가 되도록 입자를
        돌린다. ``None``이면 원자가 가장 많이 놓인 면(:meth:`Particle.largest_facet`). 면이 없는 구는 돌리지 않는다.
    나머지
        :func:`add_on_flake_to_slab`와 같다. ``align_overlayer``의 ``"a"``, ``"b"``, ``"shortest"``는 접촉면 원시
        격자의 축소 기저다(:attr:`Particle.frame_cell`). 기본 ``"shortest"``는 원자열 방향만 맞추므로, 2차원 격자
        대칭이 3차원 적층보다 높으면(fcc(111)의 6회 vs 3회) 접촉면에 따라 평행 방위나 쌍정 방위가 된다. 방위
        관계를 정하려면 양쪽에 ``[u, v, w]``를 준다(``substrate_oriented_bulk`` 필요).

    반환값
    ------
    :class:`Heterostructure` (``kind = particle_on_slab``). ``metadata['contact_facet']``에 쓴 면이 있다.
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
    """유한 구조(Flake 또는 Particle)를 종류에 맞는 add_on 함수로 올린다.

    입력값: ``overlayer``(Flake 또는 Particle), ``substrate``(Slab 또는 SlabUnit), ``placement``, ``options``(고른
    함수의 키워드 인자). 반환값: :class:`Heterostructure`. 오류: 다른 종류면 ``TypeError``, 나머지는 고른 함수와 같다.
    """

    if isinstance(overlayer, Flake):
        return add_on_flake_to_slab(overlayer, substrate, placement, **options)
    if isinstance(overlayer, Particle):
        return add_on_particle_to_slab(overlayer, substrate, placement, **options)
    raise TypeError("place_on_slab accepts a Flake or a Particle; use add_on_slab_to_slab for slabs")


# --------------------------------------------------------------------------- slab_on_slab
def _unit_slab(structure: Slab | SlabUnit) -> tuple[Atoms, np.ndarray]:
    """Slab/SlabUnit의 면내 반복 전 단위(두께·z 그대로, ``source_index`` = 원 구조 index)와 면내 cell.

    z 방향은 주기로 다루지 않는다(PBC TTF). 그래야 supercell을 만들 때 원자층이 z로 접히지 않는다.
    """

    atoms = structure.to_atoms()
    cell = slab_frame(structure)
    if isinstance(structure, SlabUnit):
        picked = np.arange(len(atoms))
    elif isinstance(structure, Slab):
        frac = atoms.positions[:, :2] @ np.linalg.inv(cell[:2, :2])
        frac = np.where(np.isclose(frac, np.round(frac), atol=_FRAC_EPS), np.round(frac), frac)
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
    """원자를 면내 cell 안으로만 접는다(z는 그대로, 제자리 수정)."""

    cell2d = np.asarray(atoms.cell.array, dtype=float)[:2, :2]
    frac = atoms.positions[:, :2] @ np.linalg.inv(cell2d)
    frac = np.mod(frac, 1.0)
    frac = np.where(np.isclose(frac, 1.0, atol=_FRAC_EPS), 0.0, frac)
    atoms.positions[:, :2] = frac @ cell2d


def _deform(atoms: Atoms, matrix2d: np.ndarray, *, cell2d: np.ndarray) -> Atoms:
    """원자 xy에 2×2 변형을 적용하고 면내 cell을 ``cell2d``로 둔다(z는 그대로)."""

    out = atoms.copy()
    out.positions[:, :2] = out.positions[:, :2] @ matrix2d.T
    cell = np.asarray(out.cell.array, dtype=float).copy()
    cell[0, :2], cell[1, :2] = cell2d[0], cell2d[1]
    out.set_cell(cell, scale_atoms=False)
    return out


def _supercell(unit: Atoms, matrix2d: np.ndarray) -> Atoms:
    """면내 정수 행렬로 supercell을 만들고 면내로만 wrap한다(c와 z는 그대로)."""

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
    """slab을 다른 slab 위에 주기적으로 쌓는다(정합 supercell 자동 탐색).

    입력값
    ------
    overlayer, substrate
        :class:`Slab` 또는 :class:`SlabUnit`. 두께는 입력 그대로 쓰고 면내 반복 단위만 다시 만든다.
    placement
        정렬·회전(``rotation_deg``)·기준점·높이. 회전각을 고정하고 그 각에서 맞는 supercell을 찾는다.
    strain_on
        ``"overlayer"``(기본): 위만 변형. ``"substrate"``: 아래만. ``"both"``: 변형을 주제곱근으로 반씩 나눈다.
    max_strain, max_area_A2, max_rotation_deg
        탐색 한도. ``None``이면 설정값.
    overlayer_oriented_bulk, substrate_oriented_bulk
        ``[uvw]`` 정렬에 필요한 각 slab의 부모 OrientedBulk.
    config
        :class:`AssemblyConfig`.

    반환값
    ------
    :class:`Heterostructure` (``kind = slab_on_slab``). metadata에 supercell 행렬, 주변형, 면적, 실제 상대
    회전(``effective_rotation_deg`` = 지정 회전 + 맞춤 변형의 회전 성분)이 있다.

    오류
    ----
    한도 안에서 정합 cell이 없으면 가장 덜 변형된 후보를 알려 주는 ``ValueError``.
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
        "max_rotation_deg": cfg.max_rotation_deg if max_rotation_deg is None else float(max_rotation_deg),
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
    over_super.set_cell(np.asarray(over_super.cell.array, dtype=float) @ turn.T, scale_atoms=False)

    # 변형 F(위 → 아래)를 나눈다: 위에 G_o, 아래에 G_s, G_o = F·G_s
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
    pivot_xy, pivot_index = _anchor_point(over_super, place.anchor_overlayer, tolerance_A=tol)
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
            # 격자 불일치: 위 supercell → 아래 supercell 변형 F의 주변형(어느 쪽을 변형하든 같다)
            "principal_strains": match.principal_strains.tolist(),
            "max_abs_strain": match.max_abs_strain,
            # 실제로 각 구성 요소에 건 변형의 주변형(특이값 − 1). strain_on="substrate"면 기판 쪽이 F⁻¹이다
            "overlayer_applied_strains": (np.sort(np.linalg.svd(over_map, compute_uv=False)) - 1.0).tolist(),
            "substrate_applied_strains": (np.sort(np.linalg.svd(sub_map, compute_uv=False)) - 1.0).tolist(),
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
    """올린 구조의 회전각을 바꿔 같은 조건으로 다시 조립한다.

    입력값
    ------
    by_deg, to_deg
        둘 중 하나. ``by_deg``: 현재 ``rotation_deg``에 더한다. ``to_deg``: ``rotation_deg``를 이 값으로 둔다.
    overrides
        add_on 함수 키워드 인자를 바꿀 때만 준다. 주지 않으면 처음 조립 때의 설정(``config``)과 인자
        (``check_images``, ``slab_config``, ``strain_on``, 탐색 한도 등)를 그대로 쓴다.

    기능
    ----
    저장된 구성 요소와 :class:`Placement`로 처음부터 다시 조립한다. 높이·간격 규칙은 새 각도에서 다시 맞춘다.
    치환은 구성 요소에 반영되어 있어 유지된다. slab_on_slab은 새 각도에서 정합 cell을 다시 찾는다.

    오류
    ----
    ``by_deg``/``to_deg``를 둘 다 또는 하나도 안 주면, 또는 다시 조립할 수 없는 치환(slab_on_slab supercell
    일부 치환)이 있으면 ``ValueError``.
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
        result = add_on_flake_to_slab(heterostructure.overlayer, heterostructure.substrate, placement, **options)
    elif kind is AssemblyKind.PARTICLE_ON_SLAB:
        result = add_on_particle_to_slab(heterostructure.overlayer, heterostructure.substrate, placement, **options)
    else:
        result = add_on_slab_to_slab(heterostructure.overlayer, heterostructure.substrate, placement, **options)
    history = heterostructure.metadata.get("substitutions")
    if history:
        return result.with_symbols(result.to_atoms().get_chemical_symbols(), metadata_update={"substitutions": history})
    return result
