"""Computes the surface energy of a symmetric gamma slab.

Units of γ (J/m²)
-----------------
The γ exchanged and stored by ARCAS is always in J/m² without exception, so unit suffixes are
not appended to variable names (e.g., `gamma`). eV/Å² appears only temporarily in internal
calculations within this module and is immediately converted to J/m², never being exposed
externally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from arcas.properties.property_config import GammaConfig


@dataclass(frozen=True, slots=True)
class SurfaceEnergy:
    """Excess energy and γ of a slab relative to the bulk.

    The unit of ``gamma`` is J/m²; eV/Å² values are not retained. ``gamma /
    config.eV_A2_to_J_m2`` can always be recomputed if needed, so there is no reason to store
    them.
    """

    E_bulk_per_atom_eV: float
    E_slab_eV: float
    slab_natoms: int
    area_A2: float
    gamma: float


def calculate_surface_energy(
    *,
    bulk_energy_eV: float,
    bulk_natoms: int,
    slab_energy_eV: float,
    slab_atoms: Atoms,
    config: GammaConfig,
) -> SurfaceEnergy:
    """Compute γ from bulk and symmetric slab total energies.

    Uses the a×b area of `slab_atoms` and is independent of the slope of cell[2]. The input
    energy must be calculated using the same `CalculationMethod`.
    """

    if bulk_natoms < 1 or len(slab_atoms) < 1:
        raise ValueError("Bulk and Slab atom counts must be positive")
    values = np.asarray([bulk_energy_eV, slab_energy_eV], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Bulk and Slab energies must be finite")
    area = float(np.linalg.norm(np.cross(slab_atoms.cell[0], slab_atoms.cell[1])))
    if not np.isfinite(area) or area <= 0.0:
        raise ValueError("Slab surface area must be finite and positive")

    bulk_per_atom = float(bulk_energy_eV) / int(bulk_natoms)
    excess = float(slab_energy_eV) - len(slab_atoms) * bulk_per_atom
    # The energy is in eV and the area is in Å², so the division result has units of eV/Å²;
    # within the same expression, it is directly converted to J/m², so the eV/Å² value has no
    # name.
    gamma = excess / (config.surfaces_per_slab * area) * config.eV_A2_to_J_m2
    return SurfaceEnergy(
        E_bulk_per_atom_eV=bulk_per_atom,
        E_slab_eV=float(slab_energy_eV),
        slab_natoms=len(slab_atoms),
        area_A2=area,
        gamma=gamma,
    )
