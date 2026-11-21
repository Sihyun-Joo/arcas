"""DOS·pDOS·band structure의 물리 해석: Fermi level 정렬, 원소·궤도 합산, band gap, band center.

입력은 숫자 배열이다. 파일 읽기는 ``arcas.calculations.vasp.electronic_parser``가, 그림은
``arcas.plots.electronic_structure``가 한다. 이 모듈의 식이 유일한 출처다.

정의
----
- 에너지는 모두 E − E_F (eV)로 정렬한다. band 계산(non-SCF)의 E_F는 k점이 경로에만 있어
  부정확하므로 호출자는 **SCF 계산의 E_F**를 넘겨야 한다.
- band center(예: d-band center)는 투영 DOS의 1차 모멘트 ε = ∫E ρ(E) dE / ∫ρ(E) dE 이다.
  spin이 있으면 두 spin을 더한 ρ로 계산한다.
- band gap: E_F + 허용오차 위의 가장 낮은 고유값(CBM)과 그 이하의 가장 높은 고유값(VBM)의 차.
  어떤 band가 E_F를 가로지르면 금속으로 보고 0이다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import trapezoid

from arcas.properties.property_config import ElectronicStructureConfig

#: 궤도 채널 이름. lm 이름(``dxy``, ``f_3`` 등)의 첫 글자가 l 채널이다.
ORBITAL_CHANNELS = ("s", "p", "d", "f")


@dataclass(frozen=True)
class DosSelection:
    """투영 DOS에서 더할 원자와 궤도.

    Attributes
    ----------
    elements
        원소 기호. ``atoms``와 함께 비면 모든 원자.
    atoms
        0부터 센 원자 번호(POSCAR 순서).
    orbital
        ``s``/``p``/``d``/``f`` 채널, lm 이름(예: ``dz2``), 또는 ``None``(모든 궤도).
    """

    elements: tuple[str, ...] = ()
    atoms: tuple[int, ...] = ()
    orbital: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "atoms", tuple(int(index) for index in self.atoms))


@dataclass(frozen=True)
class DosSummary:
    """Fermi level로 정렬한 DOS와 선택한 투영 DOS 묶음.

    Attributes
    ----------
    energies_eV
        E − E_F (eV), (n,).
    total
        (spin, n) 총 DOS (states/eV).
    projections
        이름 → (spin, n) 합산한 투영 DOS.
    band_centers_eV
        이름 → 그 투영 DOS의 1차 모멘트(E − E_F, eV).
    """

    energies_eV: np.ndarray
    total: np.ndarray
    fermi_eV: float
    projections: dict[str, np.ndarray] = field(default_factory=dict)
    band_centers_eV: dict[str, float] = field(default_factory=dict)

    @property
    def spin_polarized(self) -> bool:
        return self.total.shape[0] == 2


def band_center(
    energies_eV, density, *, window: tuple[float, float] | None = None
) -> float:
    """DOS의 1차 모멘트 ∫E ρ dE / ∫ρ dE (E − E_F 기준, eV)를 사다리꼴 적분으로 계산한다.

    입력값
    ------
    energies_eV
        E − E_F 격자 (n,).
    density
        (n,) 또는 (spin, n). spin 축은 더한다.
    window
        적분할 [낮은, 높은] 에너지. ``None``이면 전체.

    오류
    ----
    구간 안의 ∫ρ dE가 0 이하이면 ``ValueError``(정의되지 않는다).
    """
    energies = np.asarray(energies_eV, dtype=float)
    rho = np.asarray(density, dtype=float)
    if rho.ndim == 2:
        rho = rho.sum(axis=0)
    mask = np.ones_like(energies, dtype=bool)
    if window is not None:
        mask = (energies >= window[0]) & (energies <= window[1])
    weight = trapezoid(rho[mask], energies[mask])
    if not weight > 0:
        raise ValueError("band center is undefined for zero density in the window")
    return float(trapezoid(energies[mask] * rho[mask], energies[mask]) / weight)


def _orbital_mask(labels: Sequence[str], orbital: str | None) -> np.ndarray:
    if orbital is None:
        return np.ones(len(labels), dtype=bool)
    if orbital in ORBITAL_CHANNELS:
        mask = np.array([label[0] == orbital for label in labels])
    else:
        mask = np.array([label == orbital for label in labels])
    if not mask.any():
        raise ValueError(f"orbital {orbital!r} is not in projections {tuple(labels)}")
    return mask


def summarize_dos(
    energies_eV,
    total_dos,
    fermi_eV: float,
    *,
    projected_dos=None,
    orbital_labels: Sequence[str] = (),
    symbols: Sequence[str] = (),
    groups: Mapping[str, DosSelection] | None = None,
    config: ElectronicStructureConfig,
) -> DosSummary:
    """DOS를 E − E_F로 정렬하고 선택한 원자·궤도의 투영 DOS를 합산한다.

    입력값
    ------
    energies_eV, total_dos
        절대 에너지 격자 (n,)와 총 DOS (spin, n).
    fermi_eV
        정렬 기준 Fermi level.
    projected_dos, orbital_labels, symbols
        (atom, spin, orbital, n) 투영 DOS와 그 궤도·원자 이름. 없으면 ``groups``를 줄 수 없다.
    groups
        그림 범례 이름 → :class:`DosSelection`.

    반환값
    ------
    :class:`DosSummary`. 각 투영 DOS의 band center도 함께 계산한다.

    오류
    ----
    LORBIT 투영 없이 ``groups``를 주거나, 없는 원소·원자·궤도를 고르면 ``ValueError``.
    """
    energies = np.asarray(energies_eV, dtype=float) - float(fermi_eV)
    total = np.atleast_2d(np.asarray(total_dos, dtype=float))
    if total.shape[1] != energies.shape[0]:
        raise ValueError("total DOS and energy grid lengths differ")
    projections: dict[str, np.ndarray] = {}
    centers: dict[str, float] = {}
    if groups:
        if projected_dos is None:
            raise ValueError("projected DOS groups need a LORBIT calculation")
        projected = np.asarray(projected_dos, dtype=float)
        symbols = list(symbols)
        if projected.shape[0] != len(symbols):
            raise ValueError("projected DOS atom count disagrees with symbols")
        for name, selection in groups.items():
            atoms = set(selection.atoms)
            unknown = sorted(set(selection.elements) - set(symbols))
            if unknown or any(not 0 <= index < len(symbols) for index in atoms):
                raise ValueError(f"group {name!r} selects atoms that do not exist")
            chosen = [
                index
                for index, symbol in enumerate(symbols)
                if (not selection.elements and not atoms)
                or symbol in selection.elements
                or index in atoms
            ]
            mask = _orbital_mask(orbital_labels, selection.orbital)
            density = projected[chosen][:, :, mask, :].sum(axis=(0, 2))
            projections[name] = density
            centers[name] = band_center(
                energies, density, window=config.band_center_window_eV
            )
    return DosSummary(
        energies_eV=energies,
        total=total,
        fermi_eV=float(fermi_eV),
        projections=projections,
        band_centers_eV=centers,
    )


@dataclass(frozen=True)
class BandStructureSummary:
    """k 경로 거리와 E − E_F로 정렬한 band, 그리고 gap 판정.

    Attributes
    ----------
    distances
        k 경로 누적 거리 (k,), Å⁻¹(2π 포함). 불연속(예: X|U)에서는 늘지 않는다.
    energies_eV
        (spin, k, band) E − E_F.
    ticks
        (거리, 이름) 고대칭점. 불연속 두 이름은 ``X|U``로 합친다.
    band_gap_eV, vbm_eV, cbm_eV
        gap과 VBM·CBM(E − E_F). 금속이면 gap 0, VBM·CBM은 ``None``.
    is_direct
        VBM과 CBM이 같은 k점이면 참. 금속이면 ``None``.
    """

    distances: np.ndarray
    energies_eV: np.ndarray
    fermi_eV: float
    ticks: tuple[tuple[float, str], ...]
    band_gap_eV: float
    vbm_eV: float | None
    cbm_eV: float | None
    is_direct: bool | None

    @property
    def is_metal(self) -> bool:
        return self.vbm_eV is None


def kpath_distances(kpoints_frac, reciprocal_lattice, labels=()) -> np.ndarray:
    """k점을 직교좌표로 바꿔 경로 누적 거리를 만든다.

    입력값
    ------
    labels
        line-mode KPOINTS 순서의 (k 번호, 이름). 구간마다 (시작, 끝) 두 개씩 온다.

    기능
    ----
    한 구간의 끝과 다음 구간의 시작이 바로 이웃한 k점인데 이름이 다르면(예: X|U 불연속)
    그 사이 거리를 더하지 않는다. 같은 이름이면 같은 점이므로 거리는 원래 0이다. 구간 안의
    두 끝점(점이 두 개뿐인 구간 포함)의 거리는 그대로 더한다.
    """
    cartesian = np.asarray(kpoints_frac, dtype=float) @ np.asarray(reciprocal_lattice)
    steps = np.linalg.norm(np.diff(cartesian, axis=0), axis=1)
    ordered = list(labels)
    for end, start in zip(ordered[1::2], ordered[2::2]):
        if start[0] == end[0] + 1 and start[1] != end[1]:
            steps[end[0]] = 0.0
    return np.concatenate([[0.0], np.cumsum(steps)])


def summarize_band_structure(
    kpoints_frac,
    reciprocal_lattice,
    eigenvalues_eV,
    fermi_eV: float,
    *,
    labels: Sequence[tuple[int, str]] = (),
    config: ElectronicStructureConfig,
) -> BandStructureSummary:
    """band를 SCF E_F로 정렬하고 k 경로 거리와 band gap을 계산한다.

    입력값
    ------
    eigenvalues_eV
        (spin, k, band) 절대 고유값.
    fermi_eV
        **SCF 계산의** Fermi level. non-SCF band 계산의 값을 쓰지 않는다.
    labels
        (k 번호, 이름) 고대칭점.
    """
    energies = np.asarray(eigenvalues_eV, dtype=float) - float(fermi_eV)
    if energies.ndim != 3:
        raise ValueError("eigenvalues must have shape (spin, k, band)")
    distances = kpath_distances(kpoints_frac, reciprocal_lattice, labels)
    if distances.shape[0] != energies.shape[1]:
        raise ValueError("k-point and eigenvalue counts differ")
    tolerance = config.fermi_tolerance_eV
    lowest = energies.min(axis=1)  # (spin, band)
    highest = energies.max(axis=1)
    crossing = bool(np.any((lowest < -tolerance) & (highest > tolerance)))
    occupied = energies <= tolerance
    vbm = cbm = None
    gap, direct = 0.0, None
    if not crossing and occupied.any() and (~occupied).any():
        vbm = float(energies[occupied].max())
        cbm = float(energies[~occupied].min())
        gap = max(cbm - vbm, 0.0)
        vbm_k = {int(k) for _, k, _ in np.argwhere(occupied & (energies == vbm))}
        cbm_k = {int(k) for _, k, _ in np.argwhere(~occupied & (energies == cbm))}
        direct = bool(vbm_k & cbm_k)
    ticks: list[tuple[float, str]] = []
    for index, label in sorted(labels):
        position = float(distances[index])
        if ticks and abs(ticks[-1][0] - position) < 1e-9:
            if label != ticks[-1][1].split("|")[-1]:
                ticks[-1] = (position, f"{ticks[-1][1]}|{label}")
            continue
        ticks.append((position, label))
    return BandStructureSummary(
        distances=distances,
        energies_eV=energies,
        fermi_eV=float(fermi_eV),
        ticks=tuple(ticks),
        band_gap_eV=float(gap),
        vbm_eV=vbm,
        cbm_eV=cbm,
        is_direct=direct,
    )
