"""Covalent radius를 이용해 흡착종의 최소 surface-normal 이동량을 계산한다."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from scipy.optimize import fsolve

from arcas.adsorption.adsorption_config import PlacementConfig


class NoCollisionCandidateError(ValueError):
    """법선 이동으로 충돌할 수 있는 adsorbate-slab 원자쌍이 없을 때의 오류."""


class CollisionSolverError(RuntimeError):
    """후보 원자쌍의 접촉 높이를 fsolve가 안정적으로 풀지 못했을 때의 오류."""


@dataclass(frozen=True, slots=True)
class CollisionResult:
    """충돌 회피 계산 결과.

    ``scaled_normal_A``는 흡착종 전체를 단위 법선 방향으로 옮길 거리입니다.
    ``had_no_candidate_pairs``는 성공 결과에서는 항상 ``False``입니다. 후보가 없는
    경우 ARCAS는 legacy처럼 0을 반환하지 않고 :class:`NoCollisionCandidateError`를
    내므로, 상위 sampling 계층이 그 site를 실패로 기록할 수 있습니다.
    """

    scaled_normal_A: float
    had_no_candidate_pairs: bool


@dataclass(frozen=True, slots=True)
class _CollisionPair:
    """fsolve로 확인할 adsorbate/slab 원자 index와 목표 원자간 거리."""

    adsorbate_index: int
    slab_index: int
    target_distance_A: float


def _project_to_surface_plane(
    positions: np.ndarray,
    unit_normal: np.ndarray,
) -> np.ndarray:
    """Cartesian 점들을 원점을 지나는 surface 평면에 직교 투영한다."""

    normal_components = positions @ unit_normal
    return positions - normal_components[:, np.newaxis] * unit_normal


def _covalent_radius(atomic_number: int) -> float:
    """ASE 표에서 원자번호 하나의 유효한 covalent radius를 Å로 반환한다."""

    radius = float(covalent_radii[int(atomic_number)])
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"no positive ASE covalent radius for Z={atomic_number}")
    return radius


def _candidate_pairs(
    adsorbate: Atoms,
    slab: Atoms,
    unit_normal: np.ndarray,
    interstitial_gap_A: float,
) -> list[_CollisionPair]:
    """법선 이동 중 접촉할 수 있는 원자쌍만 면내 투영 거리로 추린다."""

    ads_projected = _project_to_surface_plane(adsorbate.positions, unit_normal)
    slab_projected = _project_to_surface_plane(slab.positions, unit_normal)
    pairs: list[_CollisionPair] = []
    for ads_index, slab_index in product(range(len(adsorbate)), range(len(slab))):
        radii_sum = _covalent_radius(
            int(adsorbate.numbers[ads_index])
        ) + _covalent_radius(int(slab.numbers[slab_index]))
        target = radii_sum + interstitial_gap_A
        lateral_distance = float(
            np.linalg.norm(ads_projected[ads_index] - slab_projected[slab_index])
        )
        if lateral_distance <= target:
            pairs.append(
                _CollisionPair(
                    adsorbate_index=ads_index,
                    slab_index=slab_index,
                    target_distance_A=target,
                )
            )
    return pairs


def solve_scaled_normal(
    adsorbate_at_site: Atoms,
    slab_atoms: Atoms,
    site_xyz: np.ndarray | tuple[float, float, float],
    unit_normal: np.ndarray | tuple[float, float, float],
    *,
    config: PlacementConfig | None = None,
) -> CollisionResult:
    """흡착종이 slab과 겹치지 않는 최소 법선 이동량을 legacy 방식으로 푼다.

    입력값
    ------
    adsorbate_at_site
        binding atom 또는 COM이 이미 ``site_xyz``에 놓인 흡착종 ASE 구조입니다.
    slab_atoms
        부모 Slab의 ASE 구조입니다. 입력의 tag와 좌표는 바꾸지 않습니다.
    site_xyz
        흡착 site의 Cartesian 좌표입니다.
    unit_normal
        vacuum 쪽을 향하는 길이 1의 surface normal입니다.
    config
        interstitial gap과 fsolve 수치 옵션입니다.

    기능
    ----
    site를 cell 중앙으로 옮겨 xy 주기경계 문제를 줄이고, z PBC는 계산 중에 끕니다.
    면내 투영 원들이 겹칠 수 있는 원자쌍만 골라 각 쌍의 목표 접촉 높이를
    ``scipy.optimize.fsolve``로 풉니다. 모든 해 중 가장 큰 값을 사용해야 모든
    원자쌍이 동시에 안전합니다.

    반환값
    ------
    Å 단위 이동 거리와 후보쌍 상태를 담은 :class:`CollisionResult`입니다.

    오류
    ----
    후보쌍이 없으면 ``NoCollisionCandidateError``를 냅니다. fsolve가 수렴하지
    않거나 위쪽 해를 주지 않으면 ``CollisionSolverError``를 냅니다.
    """

    if not isinstance(adsorbate_at_site, Atoms) or not isinstance(slab_atoms, Atoms):
        raise TypeError("adsorbate_at_site and slab_atoms must be ase.Atoms")
    cfg = config or PlacementConfig.from_yaml()
    site = np.asarray(site_xyz, dtype=float)
    normal = np.asarray(unit_normal, dtype=float)
    if site.shape != (3,) or not np.isfinite(site).all():
        raise ValueError("site_xyz must contain three finite values")
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise ValueError("unit_normal must contain three finite values")
    normal_length = float(np.linalg.norm(normal))
    if normal_length <= cfg.unit_vector_tolerance:
        raise ValueError("surface normal has zero length")
    normal = normal / normal_length

    # 중앙으로 옮기는 과정은 원본을 수정하지 않습니다. z PBC를 끄는 이유는 vacuum
    # 위의 흡착종을 반대쪽 slab image로 wrap하지 않기 위해서입니다.
    centered_slab = slab_atoms.copy()
    centered_slab.set_pbc([True, True, False])
    cell_center = np.dot(np.asarray([0.5, 0.5, 0.5]), centered_slab.cell.array)
    translation = cell_center - site
    centered_slab.translate(translation)
    centered_slab.wrap()

    centered_adsorbate = adsorbate_at_site.copy()
    centered_adsorbate.set_pbc([True, True, False])
    centered_adsorbate.translate(translation)

    pairs = _candidate_pairs(
        centered_adsorbate,
        centered_slab,
        normal,
        cfg.interstitial_gap_A,
    )
    if not pairs:
        raise NoCollisionCandidateError(
            "no adsorbate-slab atom pair can intersect during surface-normal "
            "translation; refusing the legacy scaled_normal=0 fallback"
        )

    solutions: list[float] = []
    for pair in pairs:
        ads_position = centered_adsorbate.positions[pair.adsorbate_index]
        slab_position = centered_slab.positions[pair.slab_index]

        def distance_residual(scale: np.ndarray) -> np.ndarray:
            """현재 원자쌍 거리 제곱과 목표 거리 제곱의 차이를 반환한다."""

            moved_adsorbate = ads_position + float(scale[0]) * normal
            value = float(
                np.dot(slab_position - moved_adsorbate, slab_position - moved_adsorbate)
                - pair.target_distance_A**2
            )
            return np.asarray([value], dtype=float)

        initial_guess = pair.target_distance_A * cfg.fsolve_initial_guess_multiplier
        root, _info, ier, message = fsolve(
            distance_residual,
            np.asarray([initial_guess], dtype=float),
            full_output=True,
            xtol=cfg.fsolve_xtol,
            maxfev=cfg.fsolve_max_evaluations,
        )
        solution = float(root[0])
        if ier != 1 or not np.isfinite(solution):
            raise CollisionSolverError(
                "fsolve did not converge for adsorbate/slab pair "
                f"({pair.adsorbate_index}, {pair.slab_index}): {message}"
            )
        # 깊은 subsurface 원자처럼 x=0에서 이미 목표 거리보다 멀리 아래에 있는
        # 원자쌍은 접촉점이 음수일 수 있습니다. 이것은 solver 실패가 아니라 그 쌍이
        # 위쪽 이동량을 추가로 요구하지 않는다는 뜻입니다. 최종 최댓값에서만 0을
        # 하한으로 적용합니다.
        solutions.append(solution)

    return CollisionResult(
        scaled_normal_A=max(0.0, max(solutions)),
        had_no_candidate_pairs=False,
    )
