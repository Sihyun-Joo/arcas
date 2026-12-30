"""Physical definition of Bader charge and the difference in charge density (Δρ).

The input is a numerical array. File parsing is handled by
``arcas.calculations.vasp.charge_parser`` and plotting is done by ``arcas.plots.charge``.

Definition
----------
- Bader charge q_i = ZVAL_i − N_i; a positive value indicates the atom has lost electrons
  (cationic character).
- Charge density difference Δρ(r) = ρ_AB(r) − Σ ρ_part(r). All densities must be calculated
  within the same cell lattice.
- Planar integral linear density λ(z) = ∬ Δρ dx dy (e/Å). z is the height along the normal
  direction of a×b.
- Accumulated charge Δq(z) = ∫₀^z λ(z′) dz′ (e) represents the total amount of electron
  transport from 0 to z.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


def bader_net_charges(
    electron_counts, symbols: Sequence[str], valence_electrons: Mapping[str, float]
) -> np.ndarray:
    """Compute the atomic Bader charge q = ZVAL − N (e) .

    Raises
    ------
    Raises a ``ValueError`` if the number of atoms differs or if an element has no ZVAL; ZVAL is
    not estimated.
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
    """Compute Δρ = ρ_total − Σ ρ_part (e/Å³).

    Raises
    ------
    If the lattice shape differs in any way, a ValueError is raised. Interpolation is not
    performed.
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
    """Surface integral of Δρ normal to the a×b direction.

    Attributes
    ----------
    heights_A
        (nz,) height of the lattice points in the z-direction (Å). 0 corresponds to the cell
        origin plane.
    line_density_e_per_A
        (nz,) λ(z) = ∬Δρ dx dy (e/Å).
    cumulative_e
        (nz,) Δq(z) = ∫₀^z λ dz′ (e).
    """

    heights_A: np.ndarray
    line_density_e_per_A: np.ndarray
    cumulative_e: np.ndarray


def plane_integrated_profile(density, cell_A) -> ChargeProfile:
    """Integrate 3D Δρ over the a·b plane to compute the normal-direction λ(z) and cumulative Δq(z).

    Behavior
    --------
    The height of lattice point k in the c-direction is (k/n_c) × (c·n̂), and the plane area is
    |a×b|. Since the lattice is uniform, ∬Δρ dx dy = (average density per lattice point) × area.
    The cumulative sum is the rectangular sum of λ × Δz over each cell.

    Notes
    -----
    The height is measured normal to the plane, even if c is oblique to a×b (e.g., in
    non-orthogonal lattices); the plane average uses values from the same c-lattice layer,
    assuming periodicity along the a·b direction.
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
    """Convert atomic positions to a×b normal height (Å) as in :func:`plane_integrated_profile`.

    The fractional coordinate in the c-direction multiplied by (c · n̂) means that the cell
    origin plane is at 0, and atoms outside the c-direction are mapped to [0, c · n̂).
    """
    cell = np.asarray(cell_A, dtype=float)
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    height = abs(float(np.dot(cell[2], normal)))
    fractional = np.asarray(positions_A, dtype=float) @ np.linalg.inv(cell)
    return np.mod(fractional[:, 2], 1.0) * height
