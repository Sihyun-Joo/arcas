"""Bader 순전하와 전하밀도 차이(Δρ)의 물리 정의.

입력은 숫자 배열이다. 파일 읽기는 ``arcas.calculations.vasp.charge_parser``가, 그림은
``arcas.plots.charge``가 한다.

정의
----
- Bader 순전하 q_i = ZVAL_i − N_i. 양수면 원자가 전자를 잃었다(양이온성).
- 전하밀도 차이 Δρ(r) = ρ_AB(r) − Σ ρ_part(r). 모든 밀도는 같은 cell·격자에서 계산해야 한다.
- 평면 적분 선밀도 λ(z) = ∬ Δρ dx dy (e/Å). z는 a×b 법선 방향 높이다.
- 누적 전하 Δq(z) = ∫₀^z λ(z′) dz′ (e). 0에서 z까지 쌓인 전자 이동량이다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


def bader_net_charges(
    electron_counts, symbols: Sequence[str], valence_electrons: Mapping[str, float]
) -> np.ndarray:
    """원자별 Bader 순전하 q = ZVAL − N (e)를 계산한다.

    오류
    ----
    원자 수가 다르거나, ZVAL이 없는 원소가 있으면 ``ValueError``. ZVAL을 추정하지 않는다.
    """
    counts = np.asarray(electron_counts, dtype=float)
    if counts.shape != (len(symbols),):
        raise ValueError("Bader electron counts and symbols must have the same length")
    missing = sorted(set(symbols) - set(valence_electrons))
    if missing:
        raise ValueError(f"valence electron count missing for {missing}")
    zval = np.array([float(valence_electrons[symbol]) for symbol in symbols])
    return zval - counts


def density_difference(total, parts: Sequence) -> np.ndarray:
    """Δρ = ρ_total − Σ ρ_part (e/Å³)를 계산한다.

    오류
    ----
    격자 모양이 하나라도 다르면 ``ValueError``. 보간해서 맞추지 않는다.
    """
    result = np.array(total, dtype=float, copy=True)
    for part in parts:
        part = np.asarray(part, dtype=float)
        if part.shape != result.shape:
            raise ValueError("charge density grids must have the same shape")
        result -= part
    return result


@dataclass(frozen=True)
class ChargeProfile:
    """a×b 법선 방향의 평면 적분 Δρ.

    Attributes
    ----------
    heights_A
        (nz,) 격자점 높이 (Å). 0은 cell 원점 평면이다.
    line_density_e_per_A
        (nz,) λ(z) = ∬Δρ dx dy (e/Å).
    cumulative_e
        (nz,) Δq(z) = ∫₀^z λ dz′ (e).
    """

    heights_A: np.ndarray
    line_density_e_per_A: np.ndarray
    cumulative_e: np.ndarray


def plane_integrated_profile(density, cell_A) -> ChargeProfile:
    """3차원 Δρ를 a·b 평면에서 적분해 법선 방향 λ(z)와 누적 Δq(z)를 만든다.

    기능
    ----
    c 방향 격자점 k의 높이는 (k/n_c) × (c·n̂), 평면 면적은 |a×b|다. 균일 격자이므로
    ∬Δρ dx dy = (평면 격자점 평균) × 면적이다. 누적은 각 칸의 λ × Δz를 더한 직사각형 합이다.

    주의
    ----
    c가 a×b에 비스듬해도(단사정 등) 높이는 법선 방향으로 잰다. 평면 평균은 같은 c 격자 층의
    값을 쓰므로 a·b 방향 주기성을 가정한다.
    """
    rho = np.asarray(density, dtype=float)
    cell = np.asarray(cell_A, dtype=float)
    normal = np.cross(cell[0], cell[1])
    area = float(np.linalg.norm(normal))
    height = float(abs(np.dot(cell[2], normal / area)))
    points = rho.shape[2]
    heights = np.arange(points) * height / points
    line = rho.mean(axis=(0, 1)) * area
    cumulative = np.cumsum(line) * (height / points)
    return ChargeProfile(
        heights_A=heights, line_density_e_per_A=line, cumulative_e=cumulative
    )


def normal_heights(positions_A, cell_A) -> np.ndarray:
    """원자 위치를 :func:`plane_integrated_profile`과 같은 a×b 법선 높이(Å)로 바꾼다.

    c 방향 분수좌표 × (c·n̂)이므로 cell 원점 평면이 0이고, c 밖의 원자는 [0, c·n̂)로 감는다.
    """
    cell = np.asarray(cell_A, dtype=float)
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    height = abs(float(np.dot(cell[2], normal)))
    fractional = np.asarray(positions_A, dtype=float) @ np.linalg.inv(cell)
    return np.mod(fractional[:, 2], 1.0) * height
