"""대칭 gamma Slab의 표면에너지를 계산합니다.

γ의 단위는 언제나 J/m²다
------------------------
ARCAS가 저장하고 주고받는 γ는 **예외 없이 J/m²** 이므로, 값을 담는 이름에는 단위 접미사를
붙이지 않는다(``gamma``). eV/Å²는 이 모듈 안의 중간 계산에만 잠깐 나타났다가 즉시 J/m²로
바뀌며, 밖으로는 나가지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from arcas.properties.property_config import GammaConfig


@dataclass(frozen=True, slots=True)
class SurfaceEnergy:
    """한 Slab의 bulk 기준 초과에너지와 γ.

    ``gamma``의 단위는 J/m²다. eV/Å² 값은 남기지 않는다. 필요하면
    ``gamma / config.eV_A2_to_J_m2``로 언제든 되돌릴 수 있어 저장할 이유가 없다.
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
    # 에너지가 eV, 면적이 Å² 이므로 나눗셈 결과의 단위는 eV/Å² 다. 같은 식 안에서 곧바로
    # J/m² 로 바꾸므로 eV/Å² 값은 이름조차 갖지 않는다.
    gamma = (
        excess / (config.surfaces_per_slab * area) * config.eV_A2_to_J_m2
    )
    return SurfaceEnergy(
        E_bulk_per_atom_eV=bulk_per_atom,
        E_slab_eV=float(slab_energy_eV),
        slab_natoms=len(slab_atoms),
        area_A2=area,
        gamma=gamma,
    )
