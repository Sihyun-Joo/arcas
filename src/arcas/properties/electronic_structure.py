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
        0부터 센 원자 번호(POSCAR 순서). ``elements``와 함께 주면 두 집합의 합집합이다.
    orbital
        ``s``/``p``/``d``/``f`` 채널, lm 이름(예: ``dz2``), 그 목록(예: ``("d", "f")``를 한
        곡선으로 합산), 또는 ``None``(모든 궤도).
    per_atom
        참이면 고른 원자 수로 나눠 원자 하나당 DOS로 만든다. 원자 수가 다른 묶음을 같은 눈금으로
        비교할 때 쓴다.
    """

    elements: tuple[str, ...] = ()
    atoms: tuple[int, ...] = ()
    orbital: str | tuple[str, ...] | None = None
    per_atom: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "atoms", tuple(int(index) for index in self.atoms))
        orbital = self.orbital
        if orbital is not None and not isinstance(orbital, str):
            orbital = tuple(orbital)
            if not orbital or not all(isinstance(name, str) for name in orbital):
                raise ValueError("orbital list must contain orbital names")
            object.__setattr__(self, "orbital", orbital)
        if not isinstance(self.per_atom, bool):
            raise ValueError("per_atom must be boolean")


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
        이름 → 그 투영 DOS의 1차 모멘트(E − E_F, eV). 적분 구간 안 DOS가 0이면(예: O f 채널)
        정의되지 않으므로 ``None``이다.
    """

    energies_eV: np.ndarray
    total: np.ndarray
    fermi_eV: float
    projections: dict[str, np.ndarray] = field(default_factory=dict)
    band_centers_eV: dict[str, float | None] = field(default_factory=dict)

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


def _orbital_mask(
    labels: Sequence[str], orbital: str | tuple[str, ...] | None
) -> np.ndarray:
    """궤도 이름(채널 또는 lm, 하나 또는 여러 개)에 해당하는 투영 열을 고른다."""
    if orbital is None:
        return np.ones(len(labels), dtype=bool)
    mask = np.zeros(len(labels), dtype=bool)
    for name in (orbital,) if isinstance(orbital, str) else orbital:
        if name in ORBITAL_CHANNELS:
            chosen = np.array([label[0] == name for label in labels])
        else:
            chosen = np.array([label == name for label in labels])
        if not chosen.any():
            raise ValueError(f"orbital {name!r} is not in projections {tuple(labels)}")
        mask |= chosen
    return mask


def element_channel_groups(
    symbols: Sequence[str],
    orbital_labels: Sequence[str],
    *,
    projected_dos=None,
    elements: Sequence[str] | None = None,
    channels: Sequence[str] | None = None,
    per_atom: bool = False,
) -> dict[str, dict[str, DosSelection]]:
    """원소마다 궤도 채널(s, p, d, f)별 :class:`DosSelection`을 만든다.

    입력값
    ------
    symbols, orbital_labels
        원자 원소(POSCAR 순서)와 투영 DOS 궤도 이름.
    projected_dos
        (atom, spin, orbital, n). 주면 그 원소에서 DOS가 전부 0인 채널을 뺀다
        (예: LORBIT 11 16열 파일의 O f).
    elements
        고를 원소와 순서. ``None``이면 구조에 나오는 순서.
    channels
        고를 채널. ``None``이면 투영에 있는 채널 전부(``ORBITAL_CHANNELS`` 순서).
    per_atom
        각 선택에 그대로 넘긴다.

    반환값
    ------
    원소 → {``"<원소> <채널>"`` → 선택}. 원소별로 패널을 묶는 그림이 그대로 쓴다.

    오류
    ----
    구조에 없는 원소나 투영에 없는 채널을 요청하면 ``ValueError``.
    """
    symbols = list(symbols)
    present = list(dict.fromkeys(symbols))
    chosen_elements = present if elements is None else list(elements)
    missing = sorted(set(chosen_elements) - set(present))
    if missing:
        raise ValueError(f"elements not in the structure: {missing}")
    available = [
        c for c in ORBITAL_CHANNELS if any(label[0] == c for label in orbital_labels)
    ]
    chosen_channels = available if channels is None else list(channels)
    unknown = sorted(set(chosen_channels) - set(available))
    if unknown:
        raise ValueError(f"orbital channels not in projections: {unknown}")
    projected = (
        None if projected_dos is None else np.asarray(projected_dos, dtype=float)
    )
    result: dict[str, dict[str, DosSelection]] = {}
    for element in chosen_elements:
        atoms = [index for index, symbol in enumerate(symbols) if symbol == element]
        groups: dict[str, DosSelection] = {}
        for channel in chosen_channels:
            if projected is not None:
                mask = _orbital_mask(orbital_labels, channel)
                if not np.any(projected[atoms][:, :, mask, :]):
                    continue
            groups[f"{element} {channel}"] = DosSelection(
                elements=(element,), orbital=channel, per_atom=per_atom
            )
        result[element] = groups
    return result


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
            if not chosen:
                raise ValueError(f"group {name!r} selects no atoms")
            mask = _orbital_mask(orbital_labels, selection.orbital)
            density = projected[chosen][:, :, mask, :].sum(axis=(0, 2))
            if selection.per_atom:
                density = density / len(chosen)
            projections[name] = density
            try:
                centers[name] = band_center(
                    energies, density, window=config.band_center_window_eV
                )
            except ValueError:
                # DOS가 0인 묶음(예: O f)은 중심이 정의되지 않는다. 그림은 그대로 그린다.
                centers[name] = None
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
