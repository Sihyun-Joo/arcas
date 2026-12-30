"""Compares adsorbate configuration results with anomalies and selects the best."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from ase import Atoms

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.adsorption.anomalies import AnomalyAssessment, assess_adsorption_anomaly
from arcas.properties.adsorption_energy import calculate_adsorption_energy


@dataclass(frozen=True, slots=True)
class AdsorptionConfigurationResult:
    """Minimum results per configuration for optimal selection.

    Stores only persistent configuration ID, adsorption energy, convergence status, and anomaly
    detection; final coordinates and trajectory are retrieved from the same ID Calculation/Run.
    """

    configuration_id: str
    adsorption_energy_eV: float
    converged: bool
    anomaly: AnomalyAssessment

    def __post_init__(self) -> None:
        """Check whether the ID and adsorption energy values can be used in the best comparison."""

        if not self.configuration_id:
            raise ValueError("configuration_id must be a non-empty string")
        if not isfinite(self.adsorption_energy_eV):
            raise ValueError("adsorption_energy_eV must be finite")
        if not isinstance(self.converged, bool):
            raise TypeError("converged must be bool")
        if not isinstance(self.anomaly, AnomalyAssessment):
            raise TypeError("anomaly must be AnomalyAssessment")

    @property
    def is_anomalous(self) -> bool:
        """Return True if the candidate should be excluded from candidates 1–4."""

        return self.anomaly.is_anomalous


def evaluate_relaxed_adsorption_configuration(
    configuration_id: str,
    initial_atoms: Atoms,
    final_atoms: Atoms,
    *,
    adslab_energy_eV: float,
    slab_energy_eV: float,
    adsorbate_reference_energy_eV: float,
    converged: bool,
    reference_slab_atoms: Atoms | None = None,
    anomaly_config: AdsorptionAnomalyConfig | None = None,
) -> AdsorptionConfigurationResult:
    """Compute the adsorption energy and anomaly for one relaxation configuration in a single place.

    Parameters
    ----------
    configuration_id
        A readable ID that connects the placement manifest with Calculation/Run.
    initial_atoms, final_atoms
        Atomic coordinates of the AdsorbateSlab before and after relaxation, preserving the same
        atomic order and tag.
    adslab_energy_eV, slab_energy_eV, adsorbate_reference_energy_eV
        Final adslab energy, clean slab energy, and functional registry-based adsorbate energy
        obtained using the same computational method.
    converged
        Records whether the force criterion has been met within max-step. This is independent of
        anomalies.
    reference_slab_atoms
        Final clean-slab relaxation structure based on code 4; if not available, uses the tag
        0/1 part of the initial AdsorbateSlab as in fairchem fallback.
    anomaly_config
        Immutable anomaly settings read at startup.

    Returns
    -------
    Results with both the expression ``E_ads = E_adslab - E_slab - E_ref`` and code 0–4
    classification; since adsorption occurs at the adsorbate layer, a generic relaxation engine
    does not require knowledge of adsorption terminology and cannot skip anomaly detection
    before making the best selection.
    """

    # The E_ads formula itself exists only in properties; here, we simply attach an anomaly
    # check to its value to bundle it into a single configuration result.
    adsorption_energy_eV = calculate_adsorption_energy(
        adslab_energy_eV=adslab_energy_eV,
        slab_energy_eV=slab_energy_eV,
        adsorbate_reference_energy_eV=adsorbate_reference_energy_eV,
    )
    if not isinstance(converged, bool):
        raise TypeError("converged must be bool")
    assessment = assess_adsorption_anomaly(
        initial_atoms,
        final_atoms,
        reference_slab_atoms=reference_slab_atoms,
        config=anomaly_config,
    )
    return AdsorptionConfigurationResult(
        configuration_id=configuration_id,
        adsorption_energy_eV=adsorption_energy_eV,
        converged=converged,
        anomaly=assessment,
    )


def select_best_adsorption_configuration(
    configurations: Sequence[AdsorptionConfigurationResult],
    *,
    require_converged: bool = False,
) -> AdsorptionConfigurationResult | None:
    """Return the adsorption energy configuration with the lowest energy among stable configurations.

    Anomaly codes 1–4 are always excluded. Structures that do not converge within max-step are
    retained as candidates by default according to legacy DB and current user policy, and are
    only excluded in strict campaigns when `require_converged=True`. If no candidates are
    available, instead of selecting an anomaly structure, `None` is returned. When energies are
    equal, configurations are deterministically selected in lexicographic order of configuration
    ID.
    """

    normalized = tuple(configurations)
    if any(not isinstance(item, AdsorptionConfigurationResult) for item in normalized):
        raise TypeError("all configurations must be AdsorptionConfigurationResult")
    eligible = [
        item
        for item in normalized
        if not item.is_anomalous and (item.converged or not require_converged)
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda item: (item.adsorption_energy_eV, item.configuration_id),
    )
