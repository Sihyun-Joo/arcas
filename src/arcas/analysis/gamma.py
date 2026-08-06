"""대칭 gamma Slab의 표면에너지를 계산합니다."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from arcas.analysis.settings import GammaConfig


@dataclass(frozen=True, slots=True)
class SurfaceEnergy:
    """한 Slab의 bulk 기준 초과에너지와 단위별 γ."""

    E_bulk_per_atom_eV: float
    E_slab_eV: float
    slab_natoms: int
    area_A2: float
    gamma_eV_A2: float
    gamma_J_m2: float


def calculate_surface_energy(
    *,
    bulk_energy_eV: float,
    bulk_natoms: int,
    slab_energy_eV: float,
    slab_atoms: Atoms,
    config: GammaConfig,
) -> SurfaceEnergy:
    """Bulk와 대칭 Slab total energy로 γ를 계산합니다.

    ``slab_atoms``의 a×b 면적을 사용하며 cell[2]의 기울기에는 의존하지 않습니다.
    입력 energy는 반드시 같은 ``CalculationMethod``로 계산해야 합니다.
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
    gamma_eV_A2 = excess / (config.surfaces_per_slab * area)
    return SurfaceEnergy(
        E_bulk_per_atom_eV=bulk_per_atom,
        E_slab_eV=float(slab_energy_eV),
        slab_natoms=len(slab_atoms),
        area_A2=area,
        gamma_eV_A2=gamma_eV_A2,
        gamma_J_m2=gamma_eV_A2 * config.eV_A2_to_J_m2,
    )
