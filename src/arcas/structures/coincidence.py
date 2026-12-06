"""두 면내 격자의 정합(coincidence) supercell 탐색과 변형 분배.

고정한 상대 회전각에서 아래 격자의 부분격자(Hermite normal form으로 빠짐없이 나열)마다 위 격자의 가장
가까운 정수 조합을 찾고, 둘을 정확히 맞추는 변형 F(F·L = T)를 평가한다.

- 주변형: F = R·U(극분해)의 U 고유값 − 1.
- 추가 회전: R의 각. 실제 두 격자 사이 상대 회전 = 지정 회전 + 추가 회전.
- 같은 면적이면 변형이 작은 것, 면적은 작은 것부터(가장 작은 정합 cell).
- :func:`list_coincidence_cells`는 면적–변형 Pareto 후보 전부(면적이 커질 때 변형이 더 작아지는 것만)를 준다.
  :func:`find_coincidence_cell`은 그 첫 후보다(가장 작은 정합 cell).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arcas.structures.inplane_frames import NUMERIC_EPS, reduced_basis


@dataclass(frozen=True)
class CoincidenceCell:
    """정합 supercell 탐색 결과.

    Attributes
    ----------
    substrate_matrix, overlayer_matrix
        아래·위 단위 cell 기준 supercell 정수 행렬(행 = supercell 벡터).
    deformation
        위 격자 supercell을 아래 격자 supercell에 정확히 겹치는 2×2 변형 F(열벡터 규약 F·L = T).
    principal_strains
        F의 주변형(무차원).
    extra_rotation_deg
        F의 회전 성분(°).
    area_A2
        아래 격자 supercell 면적(Å²).
    """

    substrate_matrix: np.ndarray
    overlayer_matrix: np.ndarray
    deformation: np.ndarray
    principal_strains: np.ndarray
    extra_rotation_deg: float
    area_A2: float

    @property
    def max_abs_strain(self) -> float:
        """주변형 절댓값의 최대."""

        return float(np.abs(self.principal_strains).max())


def hnf_matrices(determinant: int):
    """행 기준 2×2 Hermite normal form ``[[a, 0], [b, c]]`` (a·c = det, 0 ≤ b < a). 지수 det인 부분격자 전부."""

    for a in range(1, determinant + 1):
        if determinant % a:
            continue
        c = determinant // a
        for b in range(a):
            yield np.array([[a, 0], [b, c]])


def polar_parts(deformation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2×2 변형 F = R·U의 (회전 R, 대칭 늘림 U)."""

    w, s, vt = np.linalg.svd(deformation)
    rotation = w @ vt
    stretch = vt.T @ np.diag(s) @ vt
    return rotation, stretch


def matrix_sqrt_2x2(matrix: np.ndarray) -> np.ndarray:
    """2×2 실행렬의 주제곱근 G(G·G = F). 닫힌 식 G = (F + s·I) / t, s = √det F, t = √(tr F + 2s).

    det F > 0, tr F + 2√det F > 0(작은 변형에서 항상 성립)일 때 정확하다.
    """

    det = float(np.linalg.det(matrix))
    if det <= 0.0:
        raise ValueError("deformation must have a positive determinant")
    s = np.sqrt(det)
    t2 = float(np.trace(matrix)) + 2.0 * s
    if t2 <= 0.0:
        raise ValueError("deformation has no real principal square root")
    return (matrix + s * np.eye(2)) / np.sqrt(t2)


def _scan_by_area(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
):
    """부분격자 지수(면적)를 1부터 키우며 지수마다 한도 안에서 변형이 가장 작은 후보를 낸다.

    yield 값: ``(그 지수의 한도 안 최선 후보 또는 None, 지금까지 본 후보 중 변형이 가장 작은 것)``.
    두 공개 함수가 같은 탐색을 쓰도록 한 곳에 둔다(첫 후보에서 멈추는지만 다르다).
    """

    unit_area = abs(float(np.linalg.det(substrate2d)))
    inverse_over = np.linalg.inv(overlayer2d_rotated)
    inverse_sub = np.linalg.inv(substrate2d)
    least = None
    for determinant in range(1, int(max_area_A2 // unit_area) + 1):
        best = None
        for hnf in hnf_matrices(determinant):
            raw = hnf @ substrate2d
            reduced = reduced_basis(raw)
            # 축소가 cell을 실제로 짧게 만들 때만 바꾼다(이미 좋은 기저면 HNF 기저를 그대로 둔다)
            if np.linalg.norm(reduced, axis=1).max() < np.linalg.norm(raw, axis=1).max() - NUMERIC_EPS:
                target = reduced
            else:
                target = raw
            over_matrix = np.rint(target @ inverse_over).astype(int)
            if round(float(np.linalg.det(over_matrix))) == 0:
                continue
            lattice = over_matrix @ overlayer2d_rotated
            if np.linalg.det(lattice) * np.linalg.det(target) <= 0.0:
                continue
            deformation = target.T @ np.linalg.inv(lattice.T)
            rotation, stretch = polar_parts(deformation)
            candidate = CoincidenceCell(
                substrate_matrix=np.rint(target @ inverse_sub).astype(int),
                overlayer_matrix=over_matrix,
                deformation=deformation,
                principal_strains=np.linalg.eigvalsh(stretch) - 1.0,
                extra_rotation_deg=float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
                area_A2=float(abs(np.linalg.det(target))),
            )
            if least is None or candidate.max_abs_strain < least.max_abs_strain:
                least = candidate
            within = candidate.max_abs_strain <= max_strain and abs(candidate.extra_rotation_deg) <= max_rotation_deg
            if within and (best is None or candidate.max_abs_strain < best.max_abs_strain):
                best = candidate
        yield best, least


def _no_cell_error(least: CoincidenceCell | None) -> ValueError:
    message = "no coincidence supercell within the limits"
    if least is not None:
        message += (
            f"; the least-strained candidate has {100 * least.max_abs_strain:.2f}% strain, "
            f"{least.extra_rotation_deg:.2f}° extra rotation and {least.area_A2:.1f} Å² area"
        )
    return ValueError(message)


def find_coincidence_cell(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
) -> CoincidenceCell:
    """고정한 회전각에서 두 면내 격자가 맞는 가장 작은 supercell을 찾는다.

    입력값
    ------
    substrate2d
        아래 단위 cell ``(2, 2)``(행 = 면내 벡터, Å).
    overlayer2d_rotated
        위 단위 cell ``(2, 2)``(이미 지정 회전각만큼 돌린 것).
    max_area_A2, max_strain, max_rotation_deg
        탐색 면적 상한, 허용 주변형, 허용 추가 회전.

    반환값
    ------
    :class:`CoincidenceCell`. :func:`list_coincidence_cells`의 첫 후보와 같다.

    오류
    ----
    한도 안에 후보가 없으면 가장 덜 변형된 후보를 알려 주는 ``ValueError``.
    """

    least = None
    for best, least in _scan_by_area(
        substrate2d, overlayer2d_rotated, max_area_A2=max_area_A2, max_strain=max_strain,
        max_rotation_deg=max_rotation_deg,
    ):
        if best is not None:
            return best
    raise _no_cell_error(least)


def list_coincidence_cells(
    substrate2d: np.ndarray,
    overlayer2d_rotated: np.ndarray,
    *,
    max_area_A2: float,
    max_strain: float,
    max_rotation_deg: float,
) -> list[CoincidenceCell]:
    """고정한 회전각에서 면적–변형 Pareto 정합 후보를 모두 찾는다.

    면적(부분격자 지수)을 키우며 지수마다 한도 안의 최선 후보를 보고, 앞선 후보보다 최대 주변형이 **작은**
    것만 남긴다. 예: b = 8a/7 육각 격자, 허용 3%이면 [7×7 = 6×6(2.08%), 8×8 = 7×7(0%)].

    입력값과 한도는 :func:`find_coincidence_cell`과 같다.

    반환값
    ------
    면적 오름차순(따라서 변형 내림차순) :class:`CoincidenceCell` 목록. 첫 원소는 :func:`find_coincidence_cell` 결과다.

    오류
    ----
    한도 안에 후보가 하나도 없으면 :func:`find_coincidence_cell`과 같은 ``ValueError``.

    주의
    ----
    지수마다 모든 HNF를 보므로 비용은 면적 상한에 따라 커진다(지수 n의 HNF 수 = n의 약수의 합).
    """

    front: list[CoincidenceCell] = []
    least = None
    for best, least in _scan_by_area(
        substrate2d, overlayer2d_rotated, max_area_A2=max_area_A2, max_strain=max_strain,
        max_rotation_deg=max_rotation_deg,
    ):
        if best is not None and (not front or best.max_abs_strain < front[-1].max_abs_strain - NUMERIC_EPS):
            front.append(best)
    if not front:
        raise _no_cell_error(least)
    return front
