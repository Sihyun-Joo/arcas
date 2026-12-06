"""SlabUnit에서 유한 크기 flake를 자른다.

흐름
----
```text
SlabUnit(termination 결정)
  → 주기 slice(:mod:`arcas.structures.slicing`): 두께 단위 t
  → 두께: slice n개("slice") 또는 결합으로 이어진 층 n개("layer", vdW 물질)
  → 화학식 단위로 묶기(units) / 원자 단위(trim, none)
  → slice·층마다 같은 면내 모양 안의 단위 중심 고르기 → 단위 펼치기
  → (trim) 남는 원소 지우기 → (flip) x축 둘레 180° 회전 → 진공 상자에 담은 Flake
```

slice가 여럿일 때 모양 중심 규칙(``slice_alignment``)
-------------------------------------------------------
- ``"translate"``(기본 설정): slice k = slice 0을 주기 병진 k·t만큼 옮긴 모양(격자 벡터만큼 축 가까이로
  되돌림). slice끼리 합동이라 slice마다 조성과 개수가 같고, 옆면이 항상 격자면(t와 면내 격자 벡터를 포함)이다.
  대신 모양 중심이 slice마다 t의 면내 성분만큼 옆으로 밀려 전체 축이 기운다. ``axis_xy``는 계면 slice의
  모양 중심이다.
- ``"common_axis"``: 모든 slice를 같은 수직축 중심으로 자른다. 면 법선이 대칭축인 결정(fcc(111) 등)에서는
  flake 전체가 그 축 둘레 대칭을 갖는다. t의 면내 성분이 크면(o-HfO₂(111): 4.1 Å) 위 slice가 작아진다(경고).

단위 묶음(``units``)은 조성을 정확히 지키지만, 구성 원자가 단위 중심에서 같은 방향으로 놓이므로 원자
배치는 단위 중심 격자의 대칭까지만 갖는다(예: SrTiO₃(100) 정사각형). 실제 원자 대칭은
``metadata['atomic_rotational_order']``로 확인한다.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from arcas.structures.base import composition_of
from arcas.structures.flake import LAYER_ARRAY, SLICE_ARRAY, Flake
from arcas.structures.flake_shapes import FlakeShape
from arcas.structures.formula_units import (
    STOICHIOMETRY_MODES,
    FormulaUnits,
    Stoichiometry,
    assign_formula_units,
    bonded_components,
    box_in_vacuum,
    carry_arrays,
    coordination_numbers,
    expand_units,
    reduced_composition,
    reference_symbol,
    trim_to_stoichiometry,
)
from arcas.structures.inplane_frames import (
    DirectionSpec,
    angle_deg,
    minimum_image_xy,
    resolve_inplane_direction,
    rotation_matrix_2d,
    rotational_order,
)
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.slicing import (
    conventional_cell_in_frame,
    lowest_slice,
    shortest_inplane_translation,
)
from arcas.structures.structure_config import SLICE_ALIGNMENTS, FlakeConfig

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk

ThicknessUnit = Literal["slice", "layer"]
SliceAlignment = Literal["common_axis", "translate"]


def _reference_spacing(cell: Atoms, indices: np.ndarray) -> float:
    """기준 원소 원자 사이 최근접 거리(Å, 면내 주기 포함). 모양 경계 여유의 길이 척도."""

    positions = cell.positions[indices]
    _, distances = get_distances(positions, positions, cell=cell.cell, pbc=cell.pbc)
    np.fill_diagonal(distances, np.inf)
    shortest = float(distances.min())
    if np.isfinite(shortest):
        return shortest
    a, b = cell.cell.array[0], cell.cell.array[1]
    return float(min(np.linalg.norm(v) for v in (a, b, a + b, a - b)))


def build_flake(
    slab_unit: SlabUnit,
    shape: FlakeShape,
    *,
    thickness: int = 1,
    thickness_unit: ThicknessUnit = "slice",
    stoichiometry: Stoichiometry = "units",
    unit_symbol: str | None = None,
    flip: bool = False,
    orientation: DirectionSpec = "shortest",
    angle_offset_deg: float = 0.0,
    center_atom: int | None = None,
    center_offset_frac: tuple[float, float] = (0.0, 0.0),
    slice_alignment: SliceAlignment | None = None,
    oriented_bulk: "OrientedBulk | None" = None,
    config: FlakeConfig | None = None,
) -> Flake:
    """SlabUnit에서 flake를 자른다.

    입력값
    ------
    slab_unit
        termination이 정해진 :class:`SlabUnit`. 아랫면(절단면)이 flake 계면이 된다.
    shape
        :mod:`arcas.structures.flake_shapes`의 모양(Circle, Hexagon, Triangle, Square, Rectangle, Polygon).
    thickness, thickness_unit
        두께와 단위. ``"slice"``(주기 slice, termination·화학량론 보존) 또는 ``"layer"``(결합으로 이어진 층,
        vdW 물질. 절단면이 결합을 끊으면 오류). 여기서 "층"은 결합 덩어리(vdW 층)이고, termination을 정할 때의
        원자층(``termination_strategies``의 layer)과는 다른 뜻이다. 층 모드에서는 계면 층에서 축 기준 원자를 고른다.
    stoichiometry
        ``"units"``: 화학식 단위로 묶어 자른다(조성 정확). ``"trim"``: 원자 단위로 자른 뒤 남는 원소를 배위수가
        낮은 원자부터 지운다(지운 수 기록). ``"none"``: 원자 단위로 자르고 조성을 맞추지 않는다.
    unit_symbol
        단위 중심(또는 trim·none에서 모양 중심·간격의 기준) 원소. ``None``이면 단위당 1개인 원소 중 원자번호가
        가장 큰 것.
    flip
        ``True``면 x축 둘레 180°(고유 회전)로 뒤집어 원래 윗면을 계면으로 둔다(극성 물질의 P 방향 전환).
    orientation, angle_offset_deg
        모양 기준 방향(모양 좌표 +x의 꼭짓점·변)을 맞출 결정 방향과 추가 회전(°). 기본 ``"shortest"``는
        가장 짧은 면내 격자 병진이다(여기서는 면내 centering 병진까지 포함해 찾는다). 그 밖에 ``"a"``, ``"b"``,
        ``[u, v, w]``(``oriented_bulk`` 필요), ``(x, y)``. ``(x, y)``는 뒤집기 **전** SlabUnit 좌표다
        (``flip=True``면 출력에서 y 부호가 바뀐다). 결정 방향(``"a"``, ``[uvw]`` 등)은 뒤집어도 같은 결정 방향이다.
    center_atom, center_offset_frac
        모양 중심에 둘 SlabUnit 원자 index(기준 원소, 가장 아래 slice)와 거기서 SlabUnit (a, b) 분율 이동.
        ``None``이면 가장 아래 slice의 기준 원소 원자 중 cell 중심에 가장 가까운 것.
    slice_alignment
        ``"translate"`` 또는 ``"common_axis"``(모듈 docstring). ``None``이면 설정값(기본 ``"translate"``).
    oriented_bulk
        SlabUnit의 부모. 주면 ``[uvw]`` 방향 지정을 위한 conventional cell을 함께 저장한다.
    config
        :class:`FlakeConfig`. ``None``이면 ``configs/structures/flake.yaml``.

    반환값
    ------
    :class:`Flake`.

    오류
    ----
    잘못된 인자, 화학식 단위를 만들 수 없는 조성(``units``), 절단면이 층을 끊는 경우(``layer``), 모양 안에
    원자가 없는 경우 ``ValueError``.
    """

    if not isinstance(slab_unit, SlabUnit):
        raise TypeError(f"slab_unit must be a SlabUnit, got {type(slab_unit).__name__}")
    if not isinstance(shape, FlakeShape):
        raise TypeError("shape must be a FlakeShape (Circle, Hexagon, Triangle, Square, Rectangle, Polygon)")
    offset_frac = np.asarray(center_offset_frac, dtype=float)
    if offset_frac.shape != (2,) or not np.all(np.isfinite(offset_frac)):
        raise ValueError("center_offset_frac needs two finite numbers")
    if not np.isfinite(float(angle_offset_deg)):
        raise ValueError("angle_offset_deg must be finite")
    if center_atom is not None and (isinstance(center_atom, (bool, np.bool_)) or int(center_atom) != center_atom):
        raise ValueError("center_atom must be an atom index (int)")
    cfg = config or FlakeConfig.from_yaml()
    alignment = cfg.slice_alignment if slice_alignment is None else slice_alignment
    if thickness < 1:
        raise ValueError("thickness must be at least 1")
    if thickness_unit not in ("slice", "layer"):
        raise ValueError("thickness_unit must be 'slice' or 'layer'")
    if stoichiometry not in STOICHIOMETRY_MODES:
        raise ValueError(f"stoichiometry must be one of {STOICHIOMETRY_MODES}")
    if alignment not in SLICE_ALIGNMENTS:
        raise ValueError(f"slice_alignment must be one of {SLICE_ALIGNMENTS}")
    if (
        oriented_bulk is not None
        and slab_unit.oriented_bulk_id is not None
        and oriented_bulk.oriented_bulk_id is not None
        and slab_unit.oriented_bulk_id != oriented_bulk.oriented_bulk_id
    ):
        raise ValueError("oriented_bulk is not the parent of slab_unit")

    unit_atoms = slab_unit.to_atoms()
    cell = np.asarray(unit_atoms.cell.array, dtype=float)
    cell2d = cell[:2, :2]

    # ---------------------------------------------------------------- 가장 아래 주기 slice
    translation, slices_per_unit, base = lowest_slice(slab_unit, symprec_A=cfg.translation_symprec_A)
    slice_cell = Atoms(
        numbers=unit_atoms.numbers[base],
        positions=unit_atoms.positions[base],
        cell=[cell[0], cell[1], translation],
        pbc=(True, True, False),
    )

    # ---------------------------------------------------------------- 층(vdW)
    if thickness_unit == "layer":
        stacked = slice_cell.copy()
        upper = slice_cell.copy()
        upper.positions += translation
        stacked += upper
        labels = bonded_components(stacked, bond_scale=cfg.bond_scale)
        if set(labels[: len(base)].tolist()) & set(labels[len(base):].tolist()):
            raise ValueError(
                "the termination cuts through a bonded layer; choose a termination in the vdW gap "
                "or use thickness_unit='slice'"
            )
        groups = labels[: len(base)] - labels[: len(base)].min()
        layers_per_slice = int(groups.max()) + 1
        slices_needed = -(-thickness // layers_per_slice)
    else:
        groups = np.zeros(len(base), dtype=int)
        layers_per_slice = 1
        slices_needed = thickness

    # ---------------------------------------------------------------- 단위 묶기
    if stoichiometry == "units":
        units = assign_formula_units(
            slice_cell, groups=groups, unit_symbol=unit_symbol, max_unit_radius_A=cfg.max_unit_radius_A
        )
    else:
        units = FormulaUnits.atomwise(slice_cell, reference_symbol(slice_cell, unit_symbol))
    symbols = np.asarray(slice_cell.get_chemical_symbols(), dtype=str)
    reference_atoms = np.flatnonzero(symbols == units.unit_symbol)
    spacing = _reference_spacing(slice_cell, reference_atoms)
    tolerance = cfg.boundary_tolerance_fraction * spacing

    # ---------------------------------------------------------------- 모양 방향과 중심축
    conventional = None if oriented_bulk is None else conventional_cell_in_frame(oriented_bulk)
    if isinstance(orientation, str) and orientation == "shortest":
        reference = shortest_inplane_translation(slab_unit, symprec_A=cfg.translation_symprec_A)
    else:
        reference = resolve_inplane_direction(orientation, frame_cell=cell, conventional_cell=conventional)
    shape_angle = angle_deg(reference) + float(angle_offset_deg)
    to_shape = rotation_matrix_2d(-shape_angle)

    # 축 기준 원자는 계면이 될 층에서 고른다. layer 모드에서 slice 하나에 층이 여럿이면, 뒤집지 않을 때는
    # 가장 아래 층(group 0), 뒤집을 때는 맨 위 층(층 번호 thickness − 1)이 계면이다.
    interface_group = (thickness - 1) % layers_per_slice if (flip and thickness_unit == "layer") else 0
    candidates = reference_atoms[groups[reference_atoms] == interface_group]
    if center_atom is None:
        middle = cell2d.sum(axis=0) / 2.0
        distance = np.linalg.norm(slice_cell.positions[candidates, :2] - middle, axis=1)
        axis_local = int(candidates[np.argmin(distance)])
    else:
        hits = np.flatnonzero(base == int(center_atom))
        if len(hits) != 1 or int(hits[0]) not in set(candidates.tolist()):
            raise ValueError(
                f"center_atom must be a {units.unit_symbol} atom of the interface layer in the lowest slice "
                "of the slab unit"
            )
        axis_local = int(hits[0])
    axis_xy = slice_cell.positions[axis_local, :2] + offset_frac @ cell2d

    # ---------------------------------------------------------------- 격자 image 범위
    reach = (
        shape.circumradius + tolerance + cfg.max_unit_radius_A + spacing
        + slices_needed * float(np.linalg.norm(translation[:2]))
    )
    box = np.array([[sx, sy] for sx in (-reach, reach) for sy in (-reach, reach)]) + axis_xy
    corners = box @ np.linalg.inv(cell2d)
    lo = np.floor(corners.min(axis=0)).astype(int) - 1
    hi = np.ceil(corners.max(axis=0)).astype(int) + 1
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    shifts = np.c_[np.c_[ii.reshape(-1), jj.reshape(-1)] @ cell2d, np.zeros(ii.size)]

    # ---------------------------------------------------------------- slice·층마다 고르기
    # slice k 모양 중심. translate는 k·t의 면내 성분(최소 image)만큼 옮긴다.
    if alignment == "translate":
        slice_centers = np.array([axis_xy + minimum_image_xy(k * translation[:2], cell2d) for k in range(slices_needed)])
    else:
        slice_centers = np.repeat(axis_xy[None], slices_needed, axis=0)
    centers = units.centers
    picked_points, picked_owner, picked_slice, picked_layer = [], [], [], []
    for k in range(slices_needed):
        center_k = slice_centers[k]
        for group in range(layers_per_slice):
            layer_number = k * layers_per_slice + group
            if thickness_unit == "layer" and layer_number >= thickness:
                continue
            own = centers[groups[centers] == group]
            points = (slice_cell.positions[own][None] + shifts[:, None] + k * translation).reshape(-1, 3)
            owners = np.tile(own, len(shifts))
            inside = shape.contains((points[:, :2] - center_k) @ to_shape.T, tolerance=tolerance)
            picked_points.append(points[inside])
            picked_owner.append(owners[inside])
            picked_slice.append(np.full(int(inside.sum()), k))
            picked_layer.append(np.full(int(inside.sum()), layer_number))
    points = np.vstack(picked_points)
    if len(points) == 0:
        raise ValueError("the shape contains no atoms; enlarge it")
    # slice마다 고른 단위 수(trim 전): slice 합동 여부를 본다. trim은 원자를 고르게 지우지 않으므로 그 뒤에 세지 않는다
    units_per_slice = np.bincount(np.concatenate(picked_slice), minlength=slices_needed).tolist()
    if flip:
        units_per_slice = units_per_slice[::-1]
    tags = {SLICE_ARRAY: np.concatenate(picked_slice)}
    if thickness_unit == "layer":
        tags[LAYER_ARRAY] = np.concatenate(picked_layer)
    flake, source = expand_units(points, np.concatenate(picked_owner), units, slice_cell.numbers, tags=tags)
    carry_arrays(flake, unit_atoms, base[source])

    # ---------------------------------------------------------------- 조성 맞추기(trim)
    removed: dict[str, int] = {}
    if stoichiometry == "trim":
        keep, removed = trim_to_stoichiometry(
            flake, reduced_composition(symbols), center=slice_centers.mean(axis=0), bond_scale=cfg.bond_scale
        )
        flake = flake[keep]

    # ---------------------------------------------------------------- 뒤집기와 상자
    frame = np.vstack([cell[0], cell[1], translation])
    if flip:
        turn = np.diag([1.0, -1.0, -1.0])
        flake.positions = flake.positions @ turn.T
        frame = frame @ turn.T
        conventional = None if conventional is None else conventional @ turn.T
        # 뒤집으면 맨 위 slice가 계면이 되므로 그 slice의 모양 중심을 축으로 쓴다
        axis_xy = slice_centers[-1] * np.array([1.0, -1.0])
        for name in (SLICE_ARRAY, LAYER_ARRAY):
            if name in flake.arrays:
                flake.arrays[name] = flake.arrays[name].max() - flake.arrays[name]
    shift = box_in_vacuum(flake, cfg.box_vacuum_A)
    if thickness_unit == "slice" and len(set(units_per_slice)) > 1:
        warnings.warn(
            f"slices hold different numbers of units {units_per_slice} under slice_alignment={alignment!r}; "
            "use slice_alignment='translate' for congruent slices",
            stacklevel=2,
        )
    axis_xy = axis_xy + shift[:2]
    final_symbols = np.asarray(flake.get_chemical_symbols(), dtype=str)
    interface = flake.arrays[LAYER_ARRAY if LAYER_ARRAY in flake.arrays else SLICE_ARRAY] == 0
    bottom = np.flatnonzero(interface & (final_symbols == units.unit_symbol))
    axis_index = int(bottom[np.argmin(np.linalg.norm(flake.positions[bottom, :2] - axis_xy, axis=1))])
    # 결합 품질: 자르기·trim이 결합 없는 원자를 남겼는지
    finite = flake.copy()
    finite.pbc = False
    coordination = coordination_numbers(finite, bond_scale=cfg.bond_scale)
    isolated = int(np.sum(coordination == 0)) if len(flake) > 1 else 0
    if isolated:
        warnings.warn(f"the flake has {isolated} atom(s) without any bond; enlarge the shape or change the cut", stacklevel=2)

    metadata = {
        "builder": "build_flake",
        "shape": shape.describe(),
        "outline_rotational_order": int(shape.rotational_order),
        "atomic_rotational_order": rotational_order(
            flake.positions, flake.numbers, axis_xy, tolerance_A=cfg.symmetry_tolerance_A
        ),
        "units_per_slice": units_per_slice,
        "shape_angle_deg": shape_angle,
        "orientation": orientation if isinstance(orientation, str) else [float(v) for v in orientation],
        "thickness": int(thickness),
        "thickness_unit": thickness_unit,
        "layers_per_slice": int(layers_per_slice),
        "slices_per_unit": int(slices_per_unit),
        "slice_translation_A": translation.tolist(),
        "slice_alignment": alignment,
        # slice_index 순서(계면 0부터)의 slice 모양 중심(상자 좌표)
        "slice_centers_xy": (
            (slice_centers[::-1] * np.array([1.0, -1.0]) if flip else slice_centers) + shift[:2]
        ).tolist(),
        "stoichiometry": stoichiometry,
        "unit_symbol": units.unit_symbol,
        "max_unit_radius_A": float(units.max_radius_A),
        "reference_spacing_A": spacing,
        "boundary_tolerance_A": tolerance,
        "center_atom": int(base[axis_local]),
        "center_offset_frac": [float(v) for v in center_offset_frac],
        "flip": bool(flip),
        "trimmed": removed,
        "min_coordination": int(coordination.min()),
        "isolated_atoms": isolated,
        "composition": composition_of(final_symbols),
        # 파일만으로 Flake 좌표계를 되살릴 수 있게 남긴다
        "frame_cell": frame.tolist(),
        "axis_xy": [float(v) for v in axis_xy],
        "axis_index": axis_index,
        "conventional_cell": None if conventional is None else np.asarray(conventional).tolist(),
        "parent_surface_id": slab_unit.surface_id or slab_unit.metadata.get("parent_surface_id"),
        "parent_shift": slab_unit.shift,
        "flake_config": asdict(cfg),
    }
    return Flake(
        flake,
        frame_cell=frame,
        axis_xy=axis_xy,
        axis_index=axis_index,
        conventional_cell=conventional,
        surface_id=slab_unit.surface_id,
        bulk_id=slab_unit.bulk_id,
        oriented_bulk_id=slab_unit.oriented_bulk_id,
        miller=slab_unit.miller,
        t_idx=slab_unit.t_idx,
        metadata=metadata,
    )
