"""Bulk에서 입자(구, 다면체, Wulff 모양)를 자른다.

흐름
----
```text
Bulk → 작업 conventional cell
  → 화학식 단위로 묶기(units) / 원자 단위(trim, none)
  → 모양 안의 단위 중심 고르기
       Sphere: 자르기 중심에서 반지름 안
       Polyhedron: 면마다 법선 방향 거리 ≤ d. family는 결정 점군으로 동등면까지 펼친다.
                   (설정 snap_planes) d를 가장 가까운 원자면 틈 가운데로 옮겨 면이 완전한 원자면으로 끝난다
  → 단위 펼치기 → (trim) 남는 원소 지우기 → 진공 상자에 담은 Particle
```

면 family를 펼치는 대칭은 ``Polyhedron.expand_symmetry``가 정한다. 결정 점군(기본)과 격자 대칭(ARCAS Wulff와
같은 정의)이 다른 결정(예: pyrite의 (210)과 (120))에서 점군으로 펼치면, 격자로는 같은 family지만 점군으로는
다른 면이 잘리지 않는다. 그 면을 따로 주지 않았으면 경고한다.

주의
----
- 원자면 틈 맞추기는 면마다 한다. 자르기 중심의 자리 대칭이 점군보다 낮으면 같은 family 면들이 서로 다른
  거리로 옮겨질 수 있다. ``metadata['family_distance_spread_A']``로 확인하고, 필요하면 대칭이 높은 자리로
  ``center_atom``/``center_offset_frac``을 옮긴다.
- Wulff 모양의 γ를 계산한 termination과 잘린 면의 termination이 같다는 보장은 없다.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict
from typing import Any, Sequence

import numpy as np

from arcas.structures.base import composition_of
from arcas.structures.bulk import Bulk
from arcas.structures.formula_units import (
    STOICHIOMETRY_MODES,
    FormulaUnits,
    Stoichiometry,
    assign_formula_units,
    box_in_vacuum,
    carry_arrays,
    coordination_numbers,
    expand_units,
    pure_translations,
    reduced_composition,
    reference_symbol,
    trim_to_stoichiometry,
)
from arcas.structures.millers import equivalent_millers, miller_normal
from arcas.structures.particle import Particle
from arcas.structures.particle_shapes import Polyhedron, Sphere
from arcas.structures.structure_config import ParticleConfig

#: 외접 반지름이 가장 먼 면 거리의 이 배수를 넘으면 사실상 열린 영역으로 본다(수치 판정용).
_UNBOUNDED_FACTOR = 100.0


def _halfspace_radius(normals: np.ndarray, distances: np.ndarray) -> float:
    """다면체(중심 0)의 외접 반지름. 닫히지 않으면 원인을 설명하는 ``ValueError``."""

    from scipy.spatial import HalfspaceIntersection

    message = (
        "the planes do not enclose a finite particle; in a polar point group (hkl) and (-h-k-l) are "
        "different families, so add the opposite families explicitly"
    )
    try:
        vertices = HalfspaceIntersection(np.c_[normals, -distances], np.zeros(3)).intersections
    except Exception as exc:  # scipy QhullError: 열린 영역
        raise ValueError(message) from exc
    radius = float(np.linalg.norm(vertices, axis=1).max())
    if not np.isfinite(radius) or radius > _UNBOUNDED_FACTOR * float(distances.max()):
        raise ValueError(message)
    return radius


def _warn_split_families(bulk: Bulk, cut: list, requested) -> None:
    """점군으로 펼친 면이 격자 family의 일부만 덮으면(나머지를 따로 주지 않았으면) 경고한다."""

    cut = set(cut)
    for family in requested:
        lattice_members = set(equivalent_millers(bulk, family, symmetry="lattice"))
        missing = sorted(lattice_members - cut)
        if missing:
            warnings.warn(
                f"{tuple(family)} is lattice-equivalent to {missing} but not symmetry-equivalent in this crystal, "
                "so those planes are not cut; give them explicitly or use expand_symmetry='lattice' "
                "(the family definition of arcas.properties.wulff)",
                stacklevel=3,
            )


def _snap(projections: np.ndarray, requested: float, gap_tolerance: float) -> float:
    """원자면 위치(투영값) 사이 틈의 가운데 중 ``requested``에 가장 가까운 값."""

    levels = np.sort(projections)
    gaps = np.diff(levels)
    usable = np.flatnonzero(gaps > gap_tolerance)
    if len(usable) == 0:
        return requested
    mids = (levels[usable] + levels[usable + 1]) / 2.0
    return float(mids[np.argmin(np.abs(mids - requested))])


def build_particle(
    bulk: Bulk,
    shape: Sphere | Polyhedron,
    *,
    stoichiometry: Stoichiometry = "units",
    unit_symbol: str | None = None,
    center_atom: int | None = None,
    center_offset_frac: Sequence[float] = (0.0, 0.0, 0.0),
    config: ParticleConfig | None = None,
) -> Particle:
    """Bulk에서 입자를 자른다.

    입력값
    ------
    bulk
        :class:`Bulk`. 작업 conventional cell로 바꿔 자른다(Miller 지수도 이 cell 기준).
    shape
        :class:`~arcas.structures.particle_shapes.Sphere`, ``Polyhedron`` 또는 ``wulff_polyhedron`` 결과.
    stoichiometry, unit_symbol
        :func:`arcas.structures.flake_builder.build_flake`와 같은 뜻.
    center_atom, center_offset_frac
        자르기 중심에 둘 conventional cell 원자 index와 거기서 conventional 분율 이동(예: 빈 자리
        ``(0.5, 0.5, 0.5)``). ``None``이면 cell 중심에 가장 가까운 기준 원소 원자.
    config
        :class:`ParticleConfig`. ``None``이면 ``configs/structures/particle.yaml``.

    반환값
    ------
    :class:`Particle`. bulk conventional 좌표계 그대로이며 상자 가운데에 있다.

    오류
    ----
    잘못된 인자, 닫히지 않는 면 조합(극성 점군), 화학식 단위 불가 조성, 빈 입자는 ``ValueError``.
    """

    if not isinstance(bulk, Bulk):
        raise TypeError(f"bulk must be an ARCAS Bulk, got {type(bulk).__name__}")
    if not isinstance(shape, (Sphere, Polyhedron)):
        raise TypeError("shape must be a Sphere or a Polyhedron")
    if stoichiometry not in STOICHIOMETRY_MODES:
        raise ValueError(f"stoichiometry must be one of {STOICHIOMETRY_MODES}")
    offset_frac = np.asarray(center_offset_frac, dtype=float)
    if offset_frac.shape != (3,) or not np.all(np.isfinite(offset_frac)):
        raise ValueError("center_offset_frac needs three finite numbers")
    cfg = config or ParticleConfig.from_yaml()
    conventional = bulk.to_conventional().to_atoms()
    conventional.pbc = True
    cell = np.asarray(conventional.cell.array, dtype=float)
    symbols = np.asarray(conventional.get_chemical_symbols(), dtype=str)

    if stoichiometry == "units":
        units = assign_formula_units(conventional, unit_symbol=unit_symbol, max_unit_radius_A=cfg.max_unit_radius_A)
    else:
        units = FormulaUnits.atomwise(conventional, reference_symbol(conventional, unit_symbol))
    reference_atoms = np.flatnonzero(symbols == units.unit_symbol)

    # 자르기 중심
    if center_atom is None:
        middle = cell.sum(axis=0) / 2.0
        center_atom = int(reference_atoms[np.argmin(np.linalg.norm(conventional.positions[reference_atoms] - middle, axis=1))])
    elif isinstance(center_atom, (bool, np.bool_)) or not 0 <= int(center_atom) < len(conventional):
        raise ValueError("center_atom must be an atom index within the conventional cell")
    center = conventional.positions[int(center_atom)] + offset_frac @ cell
    # centering 병진: 접촉면 원시 격자(Particle.frame_cell)를 정하는 데 쓴다
    centering = pure_translations(conventional, config=bulk.config) @ cell

    # 면 펼치기와 외접 반지름
    planes: list[dict[str, Any]] = []
    if isinstance(shape, Polyhedron):
        symmetry = shape.expand_symmetry
        for family, distance in shape.distances.items():
            family = tuple(int(v) for v in family)
            members = (family,) if symmetry == "none" else equivalent_millers(bulk, family, symmetry=symmetry)
            for miller in members:
                planes.append(
                    {
                        "miller": miller,
                        "family": family,
                        "normal": miller_normal(miller, cell),
                        "requested_distance_A": float(distance),
                    }
                )
        if symmetry == "point_group":
            _warn_split_families(bulk, [p["miller"] for p in planes], shape.distances)
        reach = _halfspace_radius(
            np.array([p["normal"] for p in planes]), np.array([p["requested_distance_A"] for p in planes])
        )
    else:
        reach = float(shape.radius_A)

    # 중심 주변 격자 점(단위 중심 image)
    reach_total = reach + cfg.max_unit_radius_A + cfg.reach_margin_A
    spacing = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)  # 축별 격자면 간격(Å)
    counts = np.ceil(reach_total / spacing).astype(int) + 1
    grid = np.array(np.meshgrid(*(np.arange(-n, n + 1) for n in counts), indexing="ij")).reshape(3, -1).T
    centers = units.centers
    points = (conventional.positions[centers][None] + (grid @ cell)[:, None]).reshape(-1, 3) - center
    owners = np.tile(centers, len(grid))
    near = np.linalg.norm(points, axis=1) <= reach_total
    points, owners = points[near], owners[near]

    # 자르기
    if isinstance(shape, Sphere):
        inside = np.linalg.norm(points, axis=1) <= shape.radius_A
    else:
        inside = np.ones(len(points), dtype=bool)
        for plane in planes:
            projection = points @ plane["normal"]
            distance = plane["requested_distance_A"]
            if cfg.snap_planes:
                distance = _snap(projection, distance, cfg.plane_gap_tolerance_A)
            plane["distance_A"] = float(distance)
            inside &= projection <= distance
    if not np.any(inside):
        raise ValueError("the shape contains no atoms; enlarge it")
    particle, source = expand_units(points[inside], owners[inside], units, conventional.numbers)
    carry_arrays(particle, conventional, source)

    removed: dict[str, int] = {}
    if stoichiometry == "trim":
        keep, removed = trim_to_stoichiometry(
            particle, reduced_composition(symbols), center=np.zeros(3), bond_scale=cfg.bond_scale
        )
        particle = particle[keep]
    shift = box_in_vacuum(particle, cfg.box_vacuum_A)
    finite = particle.copy()
    finite.pbc = False
    coordination = coordination_numbers(finite, bond_scale=cfg.bond_scale)
    isolated = int(np.sum(coordination == 0)) if len(particle) > 1 else 0
    if isolated:
        warnings.warn(f"the particle has {isolated} atom(s) without any bond; enlarge it or change the cut", stacklevel=2)

    spread: dict[str, float] = {}
    for family in {p["family"] for p in planes}:
        values = [p["distance_A"] for p in planes if p["family"] == family]
        spread[",".join(map(str, family))] = float(max(values) - min(values))
    metadata = {
        "builder": "build_particle",
        "shape": shape.describe(),
        "stoichiometry": stoichiometry,
        "unit_symbol": units.unit_symbol,
        "max_unit_radius_A": float(units.max_radius_A),
        "trimmed": removed,
        "min_coordination": int(coordination.min()),
        "isolated_atoms": isolated,
        "composition": composition_of(particle.get_chemical_symbols()),
        "planes": [
            {
                "miller": list(p["miller"]),
                "family": list(p["family"]),
                "requested_distance_A": p["requested_distance_A"],
                "distance_A": p["distance_A"],
            }
            for p in planes
        ],
        "family_distance_spread_A": spread,
        "center_atom": int(center_atom),
        "center_offset_frac": [float(v) for v in offset_frac],
        "particle_config": asdict(cfg),
    }
    options = {
        "conventional_cell": cell,
        "center": shift,
        "facet_tolerance_A": cfg.facet_tolerance_A,
        "planes": planes,
        "centering_vectors": centering,
        "bulk_id": bulk.bulk_id,
    }
    # 면별 가장 바깥 원자면의 원자 수(같은 family 면끼리 다르면 자르기 중심·조성 모드를 바꿔 볼 신호)
    counts = Particle(particle, metadata=metadata, **options).facet_atom_counts()
    metadata["facet_atom_counts"] = {",".join(map(str, m)): int(c) for m, c in counts.items()}
    uneven = {
        family: sorted({counts[p["miller"]] for p in planes if p["family"] == family})
        for family in {p["family"] for p in planes}
    }
    uneven = {family: values for family, values in uneven.items() if len(values) > 1}
    if uneven:
        warnings.warn(
            f"symmetry-equivalent facets hold different numbers of outermost atoms {uneven}; compare "
            "stoichiometry='trim' or 'none' and a higher-symmetry center (metadata['facet_atom_counts'])",
            stacklevel=2,
        )
    return Particle(particle, metadata=metadata, **options)
