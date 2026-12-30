"""Definition of adsorption energy.

This module is purely analytical. It accepts three energies and returns a single number; it has
no knowledge of structures or GPUs. Batch processing, duplicate removal, and anomaly detection
are handled by :mod:`arcas.adsorption`, while the determination of what to compute and in what
order is managed by :mod:`arcas.workflows.adsorption_run`.

Definition
----------
```text
E_ads = E_adslab - E_slab - E_ref
```

| Term | Definition |
|---|---|
| ``E_adslab`` | Total energy of the slab with the adsorbate |
| ``E_slab``   | Total energy of the same clean slab |
| ``E_ref``    | Reference energy of the adsorbate |

A negative value means the adsorption is exothermic, and the smaller the value, the stronger the
binding.

A common energy scale for all three terms
-----------------------------------------
All three energies must be calculated using the **same CalculationMethod**. ``E_ref`` originates
from the reference set specified by the method
(:class:`arcas.storage.AdsorbateReferenceEnergyRepository`), so mixing methods leads to silent
inaccuracies.

The relaxation degrees of freedom of ``E_slab`` must match those of ``E_adslab``. Subtracting a
clean slab without relaxation from a relaxed adslab mixes the surface relaxation energy into
``E_ads``. This matching is enforced by
:func:`arcas.workflows.adsorption_run.prepare_clean_slab_reference`.
"""

from __future__ import annotations

from math import isfinite


def calculate_adsorption_energy(
    *,
    adslab_energy_eV: float,
    slab_energy_eV: float,
    adsorbate_reference_energy_eV: float,
) -> float:
    """Compute the adsorption energy from the total energy.

    Parameters
    ----------
    adslab_energy_eV
        Total energy of a slab with an adsorbate on it.
    slab_energy_eV
        The total energy of the same clean slab.
    adsorbate_reference_energy_eV
        Adsorbate reference energy. Calculated from a uniform reference set.

    Returns
    -------
    ``E_adslab - E_slab - E_ref`` (eV).

    Raises
    ------
    If any of the three values is infinite, a ValueError is raised. NaN values are passed
    through unchanged here to avoid silent exclusion or acceptance later during best selection.
    """

    terms = (
        float(adslab_energy_eV),
        float(slab_energy_eV),
        float(adsorbate_reference_energy_eV),
    )
    if not all(isfinite(value) for value in terms):
        raise ValueError("adsorption energy terms must all be finite")
    return terms[0] - terms[1] - terms[2]
