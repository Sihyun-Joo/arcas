"""Site 좌표 하나와 Adsorbate 하나로 재현 가능한 배치 구조 하나를 만든다."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.collision import solve_scaled_normal
from arcas.adsorption.adsorption_config import PlacementConfig
from arcas.adsorption.sites import Site
from arcas.structures import Slab


@dataclass(frozen=True, slots=True)
class PlacementProvenance:
    """흡착종 배치 한 개를 난수 없이 다시 만드는 데 필요한 전체 기록.

    새 ``random_delaunay``와 ``heuristic`` 배치는 모두 production legacy의
    ``random_site_heuristic_placement``처럼 선택된 binding atom을 site에 놓습니다.
    초기 ARCAS 시험 manifest의 COM anchor도 provenance 재생성만 가능하도록 읽습니다.

    ``tilt_target_unit_vector``는 legacy의 불명확한 ``tilt_rotvec`` 대신, 첫 z 회전
    다음 surface normal을 어느 방향으로 회전했는지 나타내는 Cartesian 단위벡터입니다.
    """

    mode: str
    site_type: str
    site_xyz: tuple[float, float, float]
    binding_idx: int | None
    placement_anchor: str
    z_rotation_deg: float
    tilt_target_unit_vector: tuple[float, float, float]
    interstitial_gap_A: float
    scaled_normal_A: float
    unit_normal: tuple[float, float, float]
    normal_was_flipped: bool
    had_no_candidate_pairs: bool
    base_seed: int
    configuration_seed: int

    def __post_init__(self) -> None:
        """mode와 anchor 조합 및 모든 vector가 유효한지 검사한다."""

        if self.mode == "random_delaunay":
            valid_binding = (
                self.binding_idx is not None
                and self.placement_anchor == "binding_atom"
            )
            legacy_arcas_com = (
                self.binding_idx is None
                and self.placement_anchor == "center_of_mass"
            )
            if not (valid_binding or legacy_arcas_com):
                raise ValueError(
                    "random_delaunay provenance requires a binding-atom anchor; "
                    "center_of_mass is accepted only for existing ARCAS manifests"
                )
        elif self.mode == "heuristic":
            if self.binding_idx is None or self.placement_anchor != "binding_atom":
                raise ValueError(
                    "heuristic provenance requires an integer binding_idx and "
                    "placement_anchor='binding_atom'"
                )
        else:
            raise ValueError(f"unknown placement mode: {self.mode!r}")
        for seed_name in ("base_seed", "configuration_seed"):
            seed = getattr(self, seed_name)
            if not isinstance(seed, (int, np.integer)) or int(seed) < 0:
                raise ValueError(f"{seed_name} must be a non-negative integer")
        if self.interstitial_gap_A < 0.0 or self.scaled_normal_A < 0.0:
            raise ValueError("placement distances cannot be negative")
        for name, vector in (
            ("site_xyz", self.site_xyz),
            ("tilt_target_unit_vector", self.tilt_target_unit_vector),
            ("unit_normal", self.unit_normal),
        ):
            values = np.asarray(vector, dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain three finite values")
            object.__setattr__(self, name, tuple(float(value) for value in values))
        object.__setattr__(self, "base_seed", int(self.base_seed))
        object.__setattr__(self, "configuration_seed", int(self.configuration_seed))
        if self.binding_idx is not None:
            object.__setattr__(self, "binding_idx", int(self.binding_idx))

    def to_dict(self) -> dict[str, Any]:
        """DB/JSON metadata에 저장할 Python 기본형 dictionary를 반환한다."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PlacementProvenance":
        """Parquet row에서 읽은 plain dictionary를 provenance로 복원한다."""

        return cls(**values)


@dataclass(frozen=True, slots=True)
class _RotationParameters:
    """내부에서 표집한 회전과 anchor 선택을 placement/rebuild가 공유하는 값."""

    binding_idx: int | None
    placement_anchor: str
    z_rotation_deg: float
    tilt_target_unit_vector: tuple[float, float, float]


def _surface_unit_normal(
    slab_atoms: Atoms,
    config: PlacementConfig,
) -> tuple[np.ndarray, bool]:
    """a×b 법선을 vacuum 방향(+Cartesian z)으로 맞춰 반환한다."""

    normal = np.cross(slab_atoms.cell.array[0], slab_atoms.cell.array[1])
    magnitude = float(np.linalg.norm(normal))
    if magnitude <= config.normal_magnitude_tolerance_A2:
        raise ValueError("slab a and b vectors cannot define a surface normal")
    unit_normal = normal / magnitude
    was_flipped = bool(unit_normal[2] < 0.0)
    if was_flipped:
        unit_normal = -unit_normal
    return unit_normal, was_flipped


def _orthonormal_basis_around(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """normal에 수직인 결정론적 두 단위벡터를 만든다."""

    # 가장 덜 평행한 Cartesian 축을 평면에 투영합니다. normal=+z인 ARCAS Slab에서는
    # first=+x, second=+y가 되어 legacy의 (cos(phi), sin(phi), z) 표집과 정확히 같은
    # 좌표 convention을 보존합니다.
    reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = reference - float(np.dot(reference, normal)) * normal
    first /= float(np.linalg.norm(first))
    second = np.cross(normal, first)
    second /= float(np.linalg.norm(second))
    return first, second


def _target_direction(
    normal: np.ndarray,
    z_component: float,
    phi_rad: float,
) -> np.ndarray:
    """normal 기준 구면좌표 ``(z_component, phi)``를 Cartesian 단위벡터로 바꾼다."""

    first, second = _orthonormal_basis_around(normal)
    radial = float(np.sqrt(max(0.0, 1.0 - z_component * z_component)))
    target = (
        z_component * normal
        + radial * np.cos(phi_rad) * first
        + radial * np.sin(phi_rad) * second
    )
    return target / float(np.linalg.norm(target))


def _sample_rotation(
    adsorbate: Adsorbate,
    site: Site,
    rng: np.random.Generator,
    unit_normal: np.ndarray,
    config: PlacementConfig,
) -> _RotationParameters:
    """mode에 맞는 anchor와 회전값만 표집하고 구조는 아직 움직이지 않는다."""

    if site.mode in {"random_delaunay", "heuristic"}:
        binding_idx = int(rng.choice(np.asarray(adsorbate.binding_indices, dtype=int)))
        anchor = "binding_atom"
    else:
        raise ValueError(f"unsupported placement mode: {site.mode!r}")

    # 단원자 흡착종에는 회전이 의미가 없으며 legacy처럼 난수를 소비하지 않습니다.
    if len(adsorbate) == 1:
        return _RotationParameters(
            binding_idx=binding_idx,
            placement_anchor=anchor,
            z_rotation_deg=0.0,
            tilt_target_unit_vector=tuple(float(value) for value in unit_normal),
        )

    z_rotation_deg = float(rng.uniform(0.0, 360.0))
    # production legacy의 heuristic과 random_site_heuristic_placement는 같은
    # binding-atom/20-degree cone 회전을 사용했습니다. random site 탐색 방법만
    # Delaunay이고 배치가 완전 3D random인 것은 아닙니다.
    cone_radians = float(np.deg2rad(config.heuristic_tilt_cone_deg))
    z_component = float(rng.uniform(np.cos(cone_radians), 1.0))
    phi_rad = float(rng.uniform(0.0, 2.0 * np.pi))
    target = _target_direction(unit_normal, z_component, phi_rad)
    return _RotationParameters(
        binding_idx=binding_idx,
        placement_anchor=anchor,
        z_rotation_deg=z_rotation_deg,
        tilt_target_unit_vector=tuple(float(value) for value in target),
    )


def _rotate_adsorbate(
    adsorbate: Adsorbate,
    rotation: _RotationParameters,
    unit_normal: np.ndarray,
) -> Atoms:
    """기록된 숫자만 사용해 Adsorbate 복사본을 회전한다."""

    atoms = adsorbate.to_atoms()
    if len(atoms) == 1:
        return atoms
    if rotation.placement_anchor == "center_of_mass":
        center = atoms.get_center_of_mass()
    else:
        assert rotation.binding_idx is not None
        center = atoms.positions[rotation.binding_idx].copy()
    atoms.rotate(rotation.z_rotation_deg, unit_normal, center=center)
    atoms.rotate(
        a=unit_normal,
        v=np.asarray(rotation.tilt_target_unit_vector, dtype=float),
        center=center,
    )
    return atoms


def _translate_anchor_to_site(
    atoms: Atoms,
    rotation: _RotationParameters,
    site_xyz: np.ndarray,
) -> None:
    """회전된 구조의 COM 또는 binding atom을 site로 평행이동한다."""

    if rotation.placement_anchor == "center_of_mass":
        anchor_position = atoms.get_center_of_mass()
    else:
        assert rotation.binding_idx is not None
        anchor_position = atoms.positions[rotation.binding_idx]
    atoms.translate(site_xyz - anchor_position)


def _combine(
    slab: Slab,
    adsorbate: Adsorbate,
    placed_adsorbate: Atoms,
    provenance: PlacementProvenance,
    config: PlacementConfig,
) -> AdsorbateSlab:
    """부모 tag/cell을 보존하고 legacy PBC로 Adsorbate tag=2를 붙인다."""

    slab_atoms = slab.to_atoms()
    combined = slab_atoms + placed_adsorbate
    combined.set_cell(slab_atoms.cell, scale_atoms=False)
    # legacy 계산 입력과 동일하게 완성된 AdsorbateSlab만 z PBC를 끕니다.
    # 부모 clean Slab의 PBC와 입력 객체 자체는 수정하지 않습니다.
    combined.set_pbc((True, True, False))
    combined.set_tags(
        np.concatenate(
            [slab_atoms.get_tags(), np.full(len(placed_adsorbate), 2, dtype=int)]
        )
    )
    return AdsorbateSlab(
        combined,
        parent_slab=slab,
        adsorbate=adsorbate,
        provenance=provenance,
        placement_config=config,
    )


def place_adsorbate(
    slab: Slab,
    adsorbate: Adsorbate,
    site: Site,
    rng: np.random.Generator,
    *,
    base_seed: int,
    configuration_seed: int | None = None,
    config: PlacementConfig | None = None,
) -> AdsorbateSlab:
    """Slab의 site 한 곳에 Adsorbate 배치 한 개를 만든다.

    입력값
    ------
    slab, adsorbate, site
        부모 ARCAS 객체들입니다. 이 함수는 어느 입력도 수정하지 않습니다.
    rng
        호출자가 ``numpy.random.default_rng(seed)``로 만든 Generator입니다. 회전과
        binding atom 선택에만 쓰며 전역 ``np.random``은 사용하지 않습니다.
    base_seed
        전체 sampling 작업의 시작 seed입니다.
    configuration_seed
        현재 configuration의 ``rng``를 만든 child seed입니다. 직접 한 구조만 만들
        때 생략하면 ``base_seed``와 같은 값으로 기록합니다.
    config
        실행 시작 시 읽은 immutable placement 설정입니다.

    기능
    ----
    mode에 맞게 회전하고 site에 anchor를 맞춘 뒤, fsolve 충돌 회피 거리만큼 vacuum
    방향으로 이동합니다. 부모 tag 0/1을 그대로 두고 흡착종에 tag 2를 붙입니다.

    반환값
    ------
    provenance와 부모 참조를 가진 단일 :class:`AdsorbateSlab`입니다.
    """

    if not isinstance(slab, Slab):
        raise TypeError("slab must be arcas.structures.Slab")
    if not isinstance(adsorbate, Adsorbate):
        raise TypeError("adsorbate must be arcas.adsorption.Adsorbate")
    if not isinstance(site, Site):
        raise TypeError("site must be arcas.adsorption.sites.Site")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")
    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer")
    if configuration_seed is None:
        configuration_seed = int(base_seed)
    if not isinstance(configuration_seed, (int, np.integer)) or int(configuration_seed) < 0:
        raise ValueError("configuration_seed must be a non-negative integer")

    cfg = config or PlacementConfig.from_yaml()
    slab_atoms = slab.to_atoms(copy=False)
    unit_normal, normal_was_flipped = _surface_unit_normal(slab_atoms, cfg)
    rotation = _sample_rotation(adsorbate, site, rng, unit_normal, cfg)
    placed = _rotate_adsorbate(adsorbate, rotation, unit_normal)
    site_xyz = np.asarray(site.xyz, dtype=float)
    _translate_anchor_to_site(placed, rotation, site_xyz)

    collision = solve_scaled_normal(
        placed,
        slab_atoms,
        site_xyz,
        unit_normal,
        config=cfg,
    )
    placed.translate(collision.scaled_normal_A * unit_normal)

    provenance = PlacementProvenance(
        mode=site.mode,
        site_type=site.site_type,
        site_xyz=site.xyz,
        binding_idx=rotation.binding_idx,
        placement_anchor=rotation.placement_anchor,
        z_rotation_deg=rotation.z_rotation_deg,
        tilt_target_unit_vector=rotation.tilt_target_unit_vector,
        interstitial_gap_A=cfg.interstitial_gap_A,
        scaled_normal_A=collision.scaled_normal_A,
        unit_normal=tuple(float(value) for value in unit_normal),
        normal_was_flipped=normal_was_flipped,
        had_no_candidate_pairs=collision.had_no_candidate_pairs,
        base_seed=int(base_seed),
        configuration_seed=int(configuration_seed),
    )
    return _combine(slab, adsorbate, placed, provenance, cfg)


def rebuild_from_provenance(
    slab: Slab,
    adsorbate: Adsorbate,
    provenance: PlacementProvenance,
    *,
    config: PlacementConfig | None = None,
) -> AdsorbateSlab:
    """저장된 provenance만으로 같은 AdsorbateSlab을 난수 없이 재생성한다.

    입력은 원래 부모 Slab, Adsorbate와 :class:`PlacementProvenance`입니다. 기록된
    회전각, target vector와 ``scaled_normal_A``를 그대로 적용하며 collision solver도
    다시 호출하지 않습니다. 출력은 원래 배치와 좌표가 정확히 같은 구조입니다.
    """

    if not isinstance(provenance, PlacementProvenance):
        raise TypeError("provenance must be PlacementProvenance")
    cfg = config or PlacementConfig.from_yaml()
    unit_normal = np.asarray(provenance.unit_normal, dtype=float)
    rotation = _RotationParameters(
        binding_idx=provenance.binding_idx,
        placement_anchor=provenance.placement_anchor,
        z_rotation_deg=provenance.z_rotation_deg,
        tilt_target_unit_vector=provenance.tilt_target_unit_vector,
    )
    placed = _rotate_adsorbate(adsorbate, rotation, unit_normal)
    _translate_anchor_to_site(placed, rotation, np.asarray(provenance.site_xyz))
    placed.translate(provenance.scaled_normal_A * unit_normal)
    return _combine(slab, adsorbate, placed, provenance, cfg)
