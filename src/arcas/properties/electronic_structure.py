"""Physical interpretation of DOS, pDOS, and band structure: Fermi level alignment, element and
orbital summation, band gap, band center.

The input is a numerical array. File parsing is handled by
``arcas.calculations.vasp.electronic_parser`` and plotting is done by
``arcas.plots.electronic_structure``. This module's formula is the sole source.

Definition
----------
- Energies are all aligned as E − E_F (eV). For band calculations (non-SCF), E_F is inaccurate
  if k-points are only on the path, so the caller must provide E_F from the SCF calculation.
- The band center (e.g., d-band center) is the first moment of the projected DOS, ε = ∫E ρ(E) dE
  / ∫ρ(E) dE. When spin is present, ρ is calculated using the sum of the two spin channels.
- band gap: the difference between the lowest eigenvalue above E_F (CBM) and the highest
  eigenvalue below E_F (VBM); if any band crosses E_F, the material is considered metallic and
  the band gap is zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import trapezoid

from arcas.properties.property_config import ElectronicStructureConfig

#: Orbital channel name. The first character of the lm name (e.g., ``dxy``, ``f_3``) denotes the
#: l channel.
ORBITAL_CHANNELS = ("s", "p", "d", "f")


@dataclass(frozen=True)
class DosSelection:
    """Atoms and orbitals to add in projected DOS.

    Attributes
    ----------
    elements
        Element symbol. Symbol for all atoms except those in the ``atoms`` list.
    atoms
        0-based atomic number (POSCAR order). If provided with ``elements``, it represents the
        union of the two sets.
    orbital
        s/p/d/f channels, lm names (e.g., "dz2"), a list of names (e.g., ("d", "f") summed into
        one curve), or None (all orbitals).
    per_atom
        If True, divide by the number of atoms to obtain a per-atom DOS. Used to compare bundles
        with different numbers of atoms on the same scale.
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
    """Fermi-level aligned DOS and selected projected DOS bundles.

    Attributes
    ----------
    energies_eV
        E − E_F (eV), (n,).
    total
        Total DOS (states/eV) for (spin, n).
    projections
        Summed projected DOS from (spin, n) → name.
    band_centers_eV
        Name → the first moment of the projected DOS (E − E_F, eV). Defined as None if the DOS
        within the integration interval is zero (e.g., O f channel).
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
    """Compute the first moment of DOS, ∫E ρ dE / ∫ρ dE (referenced to E_F, in eV), using the
    trapezoidal rule.

    Parameters
    ----------
    energies_eV
        Grid of energy differences (n,) between E and E_F.
    density
        Either (n,) or (spin, n); the spin axis is summed over.
    window
        Integrate [low, high] energy. None means all.

    Raises
    ------
    If the integral ∫ρ dE within the interval is less than or equal to 0, a ``ValueError`` is
    raised (undefined).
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
    """Return the projected spectrum for the given orbital (channel or lm, one or multiple) period."""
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
    """Create a :class:`DosSelection` for each element per orbital channel (s, p, d, f).

    Parameters
    ----------
    symbols, orbital_labels
        Atomic element (POSCAR order) and projected DOS orbital names.
    projected_dos
        (atom, spin, orbital, n): Excludes all DOS channels except those for the given element
        where the DOS is non-zero (e.g., O f in LORBIT 11 column 16).
    elements
        Order of Go elements. None means the order in which they appear in the structure.
    channels
        Gould channel. None means all channels present in the projection (in ORBITAL_CHANNELS
        order).
    per_atom
        Proceeds with each selection unchanged.

    Returns
    -------
    Element → {"<element> <channel>" → select}. Plots panels grouped by element are displayed
    as-is.

    Raises
    ------
    A ``ValueError`` is raised if an element is requested that is not present in the structure
    or if a channel is requested that is not present in the projection.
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
    """Compute and sum the projected DOS for selected atoms and orbitals, aligned within the energy
    range E − E_F.

    Parameters
    ----------
    energies_eV, total_dos
        Absolute energy lattice (n,) and total DOS (spin, n)
    fermi_eV
        Sort criterion based on Fermi level.
    projected_dos, orbital_labels, symbols
        Projected DOS for (atom, spin, orbital, n) with corresponding orbital and atom names.
        Groups cannot be specified if this information is missing.
    groups
        Legend name → :class:`DosSelection`

    Returns
    -------
    :class:`DosSummary`. The band center of each projected DOS is also calculated.

    Raises
    ------
    If ``groups`` are specified without LORBIT projection or if elements, atoms, or orbitals are
    chosen that do not exist, a ``ValueError`` is raised.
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
                # Bands with DOS of 0 (e.g., O f) have no center defined; the plot is drawn as
                # is.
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
    """Band structure sorted by k-path distance and E − E_F, with gap determination.

    Attributes
    ----------
    distances
        k-path accumulated distance (k,), Å⁻¹ (including 2π). Not updated at discontinuities
        (e.g., X|U).
    energies_eV
        (spin, k, band) E − E_F.
    ticks
        (Tuple of distance, name) high-symmetry point. Discontinuous names are concatenated as
        ``X|U``.
    band_gap_eV, vbm_eV, cbm_eV
        gap and VBM·CBM (E − E_F); for metals, gap is 0, VBM·CBM is None.
    is_direct
        True if VBM and CBM have the same k-point; None for metals.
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
    """Convert k-points to orthogonal coordinates and compute the accumulated path distance.

    Parameters
    ----------
    labels
        Each section provides a pair of (start, end) indices for line-mode KPOINTS order,
        corresponding to (k number, name).

    Behavior
    --------
    If the end of one k-point interval and the start of the next interval are adjacent but have
    different names (e.g., X|U discontinuity), the distance between them is not added; if they
    have the same name, they represent the same point, so the distance is originally zero. The
    distances between the endpoints within an interval (including intervals with only two
    points) are added as is.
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
    """Align bands to the SCF E_F and compute k-path distances and band gap.

    Parameters
    ----------
    eigenvalues_eV
        Absolute eigenvalues of (spin, k, band).
    fermi_eV
        Fermi level from SCF calculation. Do not use values from non-SCF band calculation.
    labels
        (k-number, name) high-symmetry point.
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
