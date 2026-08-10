"""흡착종을 놓지 않고 Slab 위의 Cartesian site 좌표만 찾는다."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from ase import Atoms
from ase.geometry import wrap_positions

from arcas.adsorption.adsorption_config import SiteConfig
from arcas.structures import Slab


@dataclass(frozen=True, slots=True)
class Site:
    """흡착 가능한 좌표 하나와 그 탐색 provenance.

    필드
    ----
    xyz
        Å 단위 Cartesian ``(x, y, z)`` 좌표입니다.
    mode
        ``"heuristic"`` 또는 ``"random_delaunay"``입니다.
    site_type
        heuristic이면 ``ontop``, ``bridge``, ``hollow`` 중 하나이고,
        random Delaunay이면 ``random``입니다.
    """

    xyz: tuple[float, float, float]
    mode: str
    site_type: str

    def __post_init__(self) -> None:
        """필드 조합과 좌표를 생성 시점에 검사한다."""

        if len(self.xyz) != 3 or not np.isfinite(np.asarray(self.xyz, dtype=float)).all():
            raise ValueError("Site.xyz must contain three finite Cartesian coordinates")
        object.__setattr__(self, "xyz", tuple(float(value) for value in self.xyz))
        allowed = {
            "heuristic": {"ontop", "bridge", "hollow"},
            "random_delaunay": {"random"},
        }
        if self.mode not in allowed:
            raise ValueError(f"unknown site mode: {self.mode!r}")
        if self.site_type not in allowed[self.mode]:
            raise ValueError(
                f"site_type {self.site_type!r} is invalid for mode {self.mode!r}"
            )


def _slab_atoms_with_surface(slab: Slab) -> Atoms:
    """ARCAS Slab인지 확인하고 tag=1이 있는 ASE 복사본을 반환한다."""

    if not isinstance(slab, Slab):
        raise TypeError(f"slab must be arcas.structures.Slab, got {type(slab).__name__}")
    atoms = slab.to_atoms()
    if not np.any(atoms.get_tags() == 1):
        raise ValueError("site search requires at least one surface atom with tag=1")
    return atoms


def _sorted_coordinates(points: list[np.ndarray]) -> np.ndarray:
    """좌표 집합 대조를 위해 x/y/z 사전순으로 정렬한 배열을 반환한다."""

    if not points:
        return np.empty((0, 3), dtype=float)
    coordinates = np.asarray(points, dtype=float).reshape((-1, 3))
    order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0]))
    return coordinates[order]


def _verify_heuristic_union(
    categorized: list[np.ndarray],
    all_sites: list[np.ndarray],
    *,
    tolerance_A: float,
) -> None:
    """세 site type의 좌표 multiset이 pymatgen의 ``all``과 같은지 검사한다."""

    expected = _sorted_coordinates(all_sites)
    actual = _sorted_coordinates(categorized)
    if expected.shape != actual.shape or not np.allclose(
        expected,
        actual,
        rtol=0.0,
        atol=tolerance_A,
    ):
        raise RuntimeError(
            "pymatgen adsorption-site output changed: ontop/bridge/hollow union "
            "does not match found['all']"
        )


def find_heuristic_sites(
    slab: Slab,
    *,
    config: SiteConfig | None = None,
) -> list[Site]:
    """pymatgen으로 결정론적인 ontop/bridge/hollow 좌표를 찾는다.

    입력값
    ------
    slab
        surface atom이 ``tag=1``로 이미 결정된 ARCAS :class:`Slab`입니다.
    config
        좌표 대조 tolerance가 든 immutable 설정입니다. 여러 호출에서 같은 객체를
        넘기면 YAML을 반복해서 읽지 않습니다.

    기능
    ----
    기존 tag를 pymatgen의 ``surface_properties``로 명시해 surface를 재판정하지
    않습니다. ``distance=0``으로 site 자체만 찾으며 흡착종 높이는 placement 단계가
    나중에 계산합니다. pymatgen import는 이 함수 안에서만 수행합니다.

    반환값
    ------
    ``(site_type, x, y, z)`` 순으로 정렬된 :class:`Site` 목록입니다. 난수를 쓰지
    않으므로 같은 Slab과 설정에는 같은 순서가 반환됩니다.
    """

    cfg = config or SiteConfig.from_yaml()
    atoms = _slab_atoms_with_surface(slab)

    # 구조 생성만 사용하는 사용자는 pymatgen adsorption 모듈을 import하지 않아도
    # 되도록 무거운 의존성은 호출 시점까지 늦춥니다.
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.io.ase import AseAtomsAdaptor

    properties = {
        "surface_properties": [
            "surface" if tag == 1 else "subsurface" for tag in atoms.get_tags()
        ]
    }
    structure = AseAtomsAdaptor.get_structure(atoms).copy(site_properties=properties)
    found = AdsorbateSiteFinder(structure).find_adsorption_sites(distance=0)

    required = ("ontop", "bridge", "hollow", "all")
    missing = [name for name in required if name not in found]
    if missing:
        raise RuntimeError(f"pymatgen adsorption-site output is missing keys: {missing}")

    labeled: list[Site] = []
    categorized_coordinates: list[np.ndarray] = []
    for site_type in ("ontop", "bridge", "hollow"):
        for raw_xyz in found[site_type]:
            xyz = np.asarray(raw_xyz, dtype=float)
            categorized_coordinates.append(xyz)
            labeled.append(
                Site(
                    xyz=tuple(float(value) for value in xyz),
                    mode="heuristic",
                    site_type=site_type,
                )
            )

    _verify_heuristic_union(
        categorized_coordinates,
        [np.asarray(value, dtype=float) for value in found["all"]],
        tolerance_A=cfg.coordinate_match_tolerance_A,
    )
    return sorted(labeled, key=lambda site: (site.site_type, *site.xyz))


def _tile_atoms_inplane(atoms: Atoms, config: SiteConfig) -> Atoms:
    """면내 3x3 타일을 만들되 중앙 원자 index와 좌표를 그대로 보존한다.

    입력은 원본 ASE 구조와 site 설정이고, 출력은 중앙 cell 원자가 처음에 놓인 새
    ASE 구조입니다. 원본은 수정하지 않습니다.
    """

    inplane_vectors = [
        vector.copy()
        for vector in np.asarray(atoms.cell.array, dtype=float)
        if np.linalg.norm(vector[:2]) > config.inplane_vector_tolerance_A
    ]
    if len(inplane_vectors) < 2:
        raise ValueError("slab cell must provide two vectors with nonzero xy components")
    vector_a, vector_b = inplane_vectors[:2]

    tiled = atoms.copy()
    original_positions = atoms.get_positions()
    translations = list(product((-1, 0, 1), repeat=2))
    translations.remove((0, 0))
    for repeat_a, repeat_b in translations:
        image = atoms.copy()
        # Delaunay는 공면/공원점에서 1e-15 Å 수준의 산술 차이에도 다른 대각선을
        # 고를 수 있습니다. legacy ``custom_tile_atoms``와 같은 계산 순서를 사용해
        # 참조 DB에서 삼각분할까지 재현합니다.
        image.set_positions(
            original_positions + repeat_a * vector_a + repeat_b * vector_b
        )
        tiled += image
    return tiled


def _sample_triangle(
    vertices: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """삼각형 면적에 대해 균일한 Cartesian 점을 ``n_samples``개 반환한다.

    legacy와 같은 ``sqrt(U)`` barycentric 공식을 사용하되 모든 난수는 입력
    ``rng``에서만 뽑습니다.
    """

    r1_sqrt = np.sqrt(rng.uniform(0.0, 1.0, n_samples))[:, np.newaxis]
    r2 = rng.uniform(0.0, 1.0, n_samples)[:, np.newaxis]
    return (
        (1.0 - r1_sqrt) * vertices[0]
        + r1_sqrt * (1.0 - r2) * vertices[1]
        + r1_sqrt * r2 * vertices[2]
    )


def find_random_sites(
    slab: Slab,
    n_sites: int,
    rng: np.random.Generator,
    *,
    config: SiteConfig | None = None,
) -> list[Site]:
    """surface Delaunay 삼각형 위에서 legacy 방식으로 random site를 찾는다.

    입력값
    ------
    slab
        ``tag=1`` surface atom을 가진 ARCAS Slab입니다.
    n_sites
        최대로 반환할 site 수입니다. 양의 정수여야 합니다.
    rng
        호출자가 seed로 만든 :class:`numpy.random.Generator`. 전역 난수 상태는
        사용하지 않습니다.
    config
        타일링, oversampling과 cell 경계 tolerance 설정입니다.

    기능
    ----
    면내 3x3 타일에서 Delaunay 삼각분할을 하고, 중앙 cell 원자를 꼭짓점으로 가진
    삼각형만 남깁니다. 각 삼각형에서 같은 개수를 균일 표집한 뒤 중앙 cell 밖의
    점을 버리고 ``rng``로 섞습니다.

    반환값
    ------
    최대 ``n_sites``개의 ``mode='random_delaunay'`` Site 목록입니다. 유효 삼각형이
    없으면 원인을 숨긴 빈 목록 대신 명확한 오류를 냅니다.
    """

    if not isinstance(n_sites, (int, np.integer)) or int(n_sites) < 1:
        raise ValueError("n_sites must be a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")

    cfg = config or SiteConfig.from_yaml()
    atoms = _slab_atoms_with_surface(slab)
    central_atom_count = len(atoms)
    tiled = _tile_atoms_inplane(atoms, cfg)
    surface_atom_indices = np.flatnonzero(tiled.get_tags() == 1)
    if len(surface_atom_indices) < 3:
        raise ValueError("random site search requires at least three tiled surface atoms")
    surface_positions = tiled.positions[surface_atom_indices]

    from scipy.spatial import Delaunay, QhullError

    try:
        simplices = Delaunay(surface_positions[:, :2]).simplices
    except QhullError as exc:
        raise ValueError(
            "surface atoms cannot form a 2D Delaunay triangulation"
        ) from exc

    central_simplices = np.asarray(
        [
            triangle
            for triangle in simplices
            if np.any(surface_atom_indices[triangle] < central_atom_count)
        ],
        dtype=int,
    )
    if len(central_simplices) == 0:
        raise ValueError("no Delaunay triangle contains a central-cell surface atom")

    samples_per_triangle = int(
        math.ceil(
            cfg.random_oversampling_factor * int(n_sites) / len(central_simplices)
        )
    )
    sampled = np.concatenate(
        [
            _sample_triangle(
                surface_positions[triangle],
                samples_per_triangle,
                rng,
            )
            for triangle in central_simplices
        ],
        axis=0,
    )

    wrapped = wrap_positions(
        sampled,
        atoms.cell,
        pbc=(True, True, False),
        eps=cfg.wrap_epsilon_frac,
    )
    keep = np.all(
        np.isclose(
            sampled,
            wrapped,
            rtol=0.0,
            atol=cfg.central_cell_tolerance_A,
        ),
        axis=1,
    )
    central_samples = sampled[keep]
    rng.shuffle(central_samples)
    return [
        Site(
            xyz=tuple(float(value) for value in xyz),
            mode="random_delaunay",
            site_type="random",
        )
        for xyz in central_samples[: int(n_sites)]
    ]
