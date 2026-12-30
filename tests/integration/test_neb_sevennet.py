"""SevenNet is validated only when explicitly prepared endpoints and model execution permission are
available.

The basic test suite does not load a model. To run it, set ARCAS_RUN_NEB_SEVENNET=1 and specify
ARCAS_NEB_INITIAL, ARCAS_NEB_FINAL, ARCAS_NEB_EXECUTION_CONFIG, and ARCAS_NEB_CONFIG. A
converged endpoint with the same atomic configuration is required.
"""

import os

import numpy as np
import pytest
from ase.io import read

from arcas.calculations.calculation_config import CalculationConfig
from arcas.calculations.execution import CalculationExecutor
from arcas.calculations.neb.configuration import NEBConfig
from arcas.structures.base import AtomicStructure


@pytest.mark.skipif(
    os.environ.get("ARCAS_RUN_NEB_SEVENNET") != "1",
    reason="real SevenNet NEB requires explicit opt-in and prepared endpoints",
)
def test_sevennet_neb_final_band_matches_direct_force_evaluation():
    required = (
        "ARCAS_NEB_INITIAL",
        "ARCAS_NEB_FINAL",
        "ARCAS_NEB_EXECUTION_CONFIG",
        "ARCAS_NEB_CONFIG",
    )
    missing = [key for key in required if not os.environ.get(key)]
    assert not missing, f"explicit integration inputs missing: {missing}"
    initial = read(os.environ["ARCAS_NEB_INITIAL"])
    final = read(os.environ["ARCAS_NEB_FINAL"])
    mask = np.ones(len(initial), dtype=bool)
    for constraint in initial.constraints:
        mask[constraint.get_indices()] = False
    cfg = CalculationConfig.from_yaml(os.environ["ARCAS_NEB_EXECUTION_CONFIG"])
    neb_cfg = NEBConfig.from_yaml(os.environ["ARCAS_NEB_CONFIG"])
    with CalculationExecutor("oc20-d3", config=cfg) as executor:
        result = executor.neb(
            AtomicStructure(initial),
            AtomicStructure(final),
            neb_config=neb_cfg,
            mobility="custom",
            custom_mask=mask,
            case_id="explicit-integration",
        )
        assert result.converged, result.metadata_dict()
        assert len(result.final_images) == neb_cfg.n_images_total
        checked = executor.single_point_with_forces(
            [AtomicStructure(atoms) for atoms in result.final_images],
            purpose="reaction_path",
            mobility="custom",
            custom_masks=[mask] * len(result.final_images),
            case_ids="explicit-integration-check",
        )
    # Compares reevaluation of the same backend/cell/mask. Numerical tolerance is read from the
    # settings.
    np.testing.assert_allclose(
        [row.energy_eV for row in checked],
        result.final_snapshot.energies_eV,
        rtol=0,
        atol=neb_cfg.evaluation_energy_tolerance_eV,
    )
    np.testing.assert_allclose(
        [row.forces_eV_A for row in checked],
        result.final_snapshot.raw_forces_eV_A,
        rtol=0,
        atol=neb_cfg.evaluation_force_tolerance_eV_A,
    )
