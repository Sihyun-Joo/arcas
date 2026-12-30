"""Calculates thermodynamic overpotentials for HER/OER/ORR from adsorption energies.

This module is a pure property hierarchy that accepts numbers and returns numbers. It does not
read YAML or generate plots or files. Within a calculation, a single
:class:`ElectrocatalysisConfig` read at startup is passed to the caller, and the same correction
is applied to all adsorbates.

Definition
----------
The adsorbate free energy for species ``X`` is defined as ``G_X = E_ads,X + G_corr,X``. OER
follows the standard 4-electron associative pathway ``* → OH* → O* → OOH* → O₂ + *``. ORR
reverses the same pathway without copying a separate expression. Thus, the step order and signs
of OER and ORR cannot be inverted relative to each other.

HER's ``abs(G_H)`` is a CHE-based thermodynamic descriptor. It should not be interpreted as a
quantity like experimental kinetic overpotential involving activation barriers or current
density.

H is an optional input. If H adsorption energy is absent, the HER pathway and HER overpotential
are omitted, while OER/ORR results remain unchanged regardless of H presence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np

from arcas.properties.property_config import (
    AdsorbateFreeEnergyCorrections,
    ElectrocatalysisConfig,
)

ADSORBATE_LABELS = ("H", "O", "OH", "OOH")
# H is used only in the HER descriptor; OER/ORR dedicated campaigns do not compute H, so H is
# retained as the sole input, and the HER pathway is omitted if H is absent. The input and
# correction free energy order in the output YAML is determined by ADSORBATE_LABELS, so the
# workflow uses this tuple directly without separately specifying adsorbate names.
_REQUIRED_ADSORBATE_LABELS = ("O", "OH", "OOH")
_REACTION_LABELS = ("her", "oer", "orr")
_CORRECTION_LABELS = ("solv", "nonsolv")


@dataclass(frozen=True, slots=True)
class ReactionFreeEnergyPath:
    """A state-dependent free energy path under a reaction and correction condition.

    Parameters
    ----------
    free_energies_at_zero_V_eV
        Free energies of each reaction state referenced to the first state at 0 eV.
    potential_slopes_e
        Gradient to be added to each state at potential ``U``. Numerically equal to eV/V and
        equivalent to the number of electrons.
    limiting_potential_V
        OER/ORR limiting potential. Unlike HER, which does not artificially define a single
        limiting potential when using the ``abs(G_H)`` descriptor and instead sets it to
        ``None``.

    Notes
    -----
    This object owns the potential transformation formula, so it does not need to re-implement
    the electrochemistry workflow.
    """

    reaction: str
    correction: str
    state_labels: tuple[str, ...]
    step_labels: tuple[str, ...]
    free_energies_at_zero_V_eV: tuple[float, ...]
    potential_slopes_e: tuple[float, ...]
    step_free_energies_at_zero_V_eV: tuple[float, ...]
    potential_determining_step_index: int
    limiting_potential_V: float | None
    overpotential_V: float

    def __post_init__(self) -> None:
        if self.reaction not in _REACTION_LABELS:
            raise ValueError(f"unknown reaction: {self.reaction!r}")
        if self.correction not in _CORRECTION_LABELS:
            raise ValueError(f"unknown correction: {self.correction!r}")
        n_states = len(self.state_labels)
        n_steps = len(self.step_labels)
        if n_states < 2 or n_steps != n_states - 1:
            raise ValueError("a reaction path requires one more state than steps")
        if len(self.free_energies_at_zero_V_eV) != n_states:
            raise ValueError("state labels and free energies must have the same length")
        if len(self.potential_slopes_e) != n_states:
            raise ValueError(
                "state labels and potential slopes must have the same length"
            )
        if len(self.step_free_energies_at_zero_V_eV) != n_steps:
            raise ValueError(
                "step labels and step free energies must have the same length"
            )
        numeric = (
            *self.free_energies_at_zero_V_eV,
            *self.potential_slopes_e,
            *self.step_free_energies_at_zero_V_eV,
            self.overpotential_V,
        )
        if not all(isfinite(float(value)) for value in numeric):
            raise ValueError("reaction path values must all be finite")
        if self.limiting_potential_V is not None and not isfinite(
            float(self.limiting_potential_V)
        ):
            raise ValueError("limiting potential must be finite when present")
        if not 0 <= self.potential_determining_step_index < n_steps:
            raise ValueError("potential-determining step index is out of range")
        if self.overpotential_V < 0.0:
            raise ValueError("overpotential must not be negative")

    @property
    def potential_determining_step(self) -> str:
        """Return the overvoltage step name readable by a person."""

        return self.step_labels[self.potential_determining_step_index]

    def free_energies_at_potential(self, potential_V: float) -> tuple[float, ...]:
        """Return the state-specific free energy at specified potential.

        Applies potential dependence using the electron number gradient stored in the path.
        Avoids recomputing it within the workflow to prevent the OER/ORR sign from flipping
        during the plotting step.
        """

        potential = float(potential_V)
        if not isfinite(potential):
            raise ValueError("potential_V must be finite")
        return tuple(
            float(energy + slope * potential)
            for energy, slope in zip(
                self.free_energies_at_zero_V_eV,
                self.potential_slopes_e,
            )
        )

    def to_dict(self) -> dict[str, object]:
        """Return a duplicate-free plain dictionary to be inserted into the results YAML."""

        return {
            "state_labels": list(self.state_labels),
            "free_energies_at_zero_V_eV": list(self.free_energies_at_zero_V_eV),
            "potential_slopes_e": list(self.potential_slopes_e),
            "step_labels": list(self.step_labels),
            "step_free_energies_at_zero_V_eV": list(
                self.step_free_energies_at_zero_V_eV
            ),
            "potential_determining_step": self.potential_determining_step,
            "limiting_potential_V": self.limiting_potential_V,
        }


@dataclass(frozen=True, slots=True)
class ElectrocatalysisResult:
    """Calculated HER/OER/ORR overpotentials and reaction pathways under two correction conditions.

    The units of all ``overpotential_*`` fields are volts (V). The output field names requested
    by the user are preserved, with the unit recorded only once in the result document under
    ``overpotential_unit``. If 'H' is not provided in the input, the HER pathway is absent and
    both HER fields are ``None``. The ``overpotentials()`` and ``to_dict()`` methods include
    only existing reactions, ensuring no fake HER values or ``null`` entries are stored in the
    output document.
    """

    overpotential_her_solv: float | None
    overpotential_her_nonsolv: float | None
    overpotential_oer_solv: float
    overpotential_oer_nonsolv: float
    overpotential_orr_solv: float
    overpotential_orr_nonsolv: float
    paths: tuple[ReactionFreeEnergyPath, ...]

    def __post_init__(self) -> None:
        present = {path.reaction for path in self.paths}
        if not {"oer", "orr"} <= present:
            raise ValueError("electrocatalysis result requires OER and ORR paths")
        expected = {
            (reaction, correction)
            for reaction in self.reactions
            for correction in _CORRECTION_LABELS
        }
        actual = {(path.reaction, path.correction) for path in self.paths}
        if len(self.paths) != len(expected) or actual != expected:
            raise ValueError(
                "electrocatalysis result requires one unique path per (reaction, correction)"
            )
        # The HER field and HER pathway must both be present or both be absent; otherwise,
        # overpotentials() and free_energy_paths will report different reaction sets.
        her_present = "her" in present
        for value in (self.overpotential_her_solv, self.overpotential_her_nonsolv):
            if (value is not None) != her_present:
                raise ValueError(
                    "HER overpotentials must be present exactly when HER paths are"
                )
        overpotentials = self.overpotentials()
        if not all(
            isfinite(value) and value >= 0.0 for value in overpotentials.values()
        ):
            raise ValueError(
                "all electrocatalysis overpotentials must be finite and nonnegative"
            )
        for reaction, correction in expected:
            field_name = f"overpotential_{reaction}_{correction}"
            if (
                overpotentials[field_name]
                != self.path(reaction, correction).overpotential_V
            ):
                raise ValueError(f"{field_name} disagrees with its reaction path")

    @property
    def reactions(self) -> tuple[str, ...]:
        """Return the reaction associated with this result in the order specified by ``_REACTION_LABELS``.

        The number of rows in the workflow diagram and the reaction key in the results YAML
        follow this tuple. It serves as a single source to determine that "no H means no HER" in
        the properties section.
        """

        present = {path.reaction for path in self.paths}
        return tuple(reaction for reaction in _REACTION_LABELS if reaction in present)

    def path(self, reaction: str, correction: str) -> ReactionFreeEnergyPath:
        """Return a path matching the reaction name and correction name."""

        for path in self.paths:
            if path.reaction == reaction and path.correction == correction:
                return path
        raise ValueError(
            f"no free-energy path for reaction={reaction!r}, correction={correction!r}"
        )

    def overpotentials(self) -> dict[str, float]:
        """Return the output name and value of existing reactions. If H is absent, the HER key does not
        exist.
        """

        values = {
            "overpotential_her_solv": self.overpotential_her_solv,
            "overpotential_her_nonsolv": self.overpotential_her_nonsolv,
            "overpotential_oer_solv": self.overpotential_oer_solv,
            "overpotential_oer_nonsolv": self.overpotential_oer_nonsolv,
            "overpotential_orr_solv": self.overpotential_orr_solv,
            "overpotential_orr_nonsolv": self.overpotential_orr_nonsolv,
        }
        return {
            name: float(value) for name, value in values.items() if value is not None
        }

    def corrected_adsorption_free_energies(self, correction: str) -> dict[str, float]:
        """Restore the adsorbate-specific ``G_ads`` values from the reaction path in the order of
        ``ADSORBATE_LABELS``.
        """

        oer = self.path("oer", correction)
        values = {
            "O": float(oer.free_energies_at_zero_V_eV[2]),
            "OH": float(oer.free_energies_at_zero_V_eV[1]),
            "OOH": float(oer.free_energies_at_zero_V_eV[3]),
        }
        if "her" in self.reactions:
            her = self.path("her", correction)
            values["H"] = float(her.free_energies_at_zero_V_eV[1])
        return {label: values[label] for label in ADSORBATE_LABELS if label in values}

    def to_dict(self) -> dict[str, object]:
        """Serialize the required overvoltage and path once for result storage."""

        return {
            "overpotentials": self.overpotentials(),
            "corrected_adsorption_free_energies_eV": {
                correction: self.corrected_adsorption_free_energies(correction)
                for correction in _CORRECTION_LABELS
            },
            "free_energy_paths": {
                reaction: {
                    correction: self.path(reaction, correction).to_dict()
                    for correction in _CORRECTION_LABELS
                }
                for reaction in self.reactions
            },
        }


def _validate_adsorption_energies(
    adsorption_energies_eV: Mapping[str, float],
) -> dict[str, float]:
    """Return a value independent of the caller's mapping by validating the input key and its finite
    nature.

    O/OH/OOH are required; H is optional. Unknown adsorbates are not silently ignored but
    rejected.
    """

    if not isinstance(adsorption_energies_eV, Mapping):
        raise TypeError("adsorption_energies_eV must be a mapping")
    actual = set(adsorption_energies_eV)
    missing = sorted(set(_REQUIRED_ADSORBATE_LABELS) - actual)
    unexpected = sorted(actual - set(ADSORBATE_LABELS))
    if missing or unexpected:
        raise ValueError(
            "adsorption_energies_eV requires O, OH and OOH (H is optional); "
            f"missing={missing}, unexpected={unexpected}"
        )
    values: dict[str, float] = {}
    for label in ADSORBATE_LABELS:
        if label not in adsorption_energies_eV:
            continue  # If you've made it this far, the only missing input is the optional H.
        raw = adsorption_energies_eV[label]
        if isinstance(raw, bool):
            raise ValueError(f"E_ads for {label} must be a finite number, not bool")
        value = float(raw)
        if not isfinite(value):
            raise ValueError(f"E_ads for {label} must be finite")
        values[label] = value
    return values


def _apply_free_energy_corrections(
    adsorption_energies_eV: Mapping[str, float],
    corrections: AdsorbateFreeEnergyCorrections,
) -> dict[str, float]:
    """Apply a correction set uniformly to all adsorbates."""

    correction_values = corrections.as_dict()
    return {
        label: float(adsorption_energies_eV[label] + correction_values[label])
        for label in ADSORBATE_LABELS
        if label
        in adsorption_energies_eV  # Without H, there is no target for H correction.
    }


def _argmax(values: tuple[float, ...]) -> int:
    """Determine the determination step as the first step in the reaction sequence when equivalent."""

    return max(range(len(values)), key=values.__getitem__)


def _nonnegative_overpotential(value: float, *, tolerance: float) -> float:
    """Return only the zeroed floating-point noise and reject any physically negative results."""

    if value < -tolerance:
        raise ValueError(f"calculated overpotential is negative: {value}")
    return 0.0 if abs(value) <= tolerance else float(value)


def _build_her_path(
    corrected: Mapping[str, float],
    *,
    correction: str,
) -> ReactionFreeEnergyPath:
    """Define a HER descriptor pathway with ``H+ + e-`` and ``1/2 H2`` set to zero."""

    g_h = float(corrected["H"])
    steps = (g_h, -g_h)
    determining = _argmax(steps)
    return ReactionFreeEnergyPath(
        reaction="her",
        correction=correction,
        state_labels=("H⁺ + e⁻ + *", "H*", "1/2 H₂ + *"),
        step_labels=("H adsorption", "H desorption"),
        free_energies_at_zero_V_eV=(0.0, g_h, 0.0),
        potential_slopes_e=(0.0, 1.0, 1.0),
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=determining,
        limiting_potential_V=None,
        overpotential_V=abs(g_h),
    )


def _build_oer_path(
    corrected: Mapping[str, float],
    *,
    correction: str,
    equilibrium_potential_V: float,
    sum_tolerance_eV: float,
) -> ReactionFreeEnergyPath:
    """Define a standard 4-electron associative OER pathway once."""

    g_oh = float(corrected["OH"])
    g_o = float(corrected["O"])
    g_ooh = float(corrected["OOH"])
    # The total free energy of OER. 4 is not a configurable numerical option but defines the
    # reaction pathway, and U_eq is managed solely in YAML.
    total_free_energy_eV = 4.0 * float(equilibrium_potential_V)
    states = (0.0, g_oh, g_o, g_ooh, total_free_energy_eV)
    steps = tuple(float(right - left) for left, right in zip(states, states[1:]))
    if abs(sum(steps) - total_free_energy_eV) > sum_tolerance_eV:
        raise ValueError(
            "OER step free energies do not sum to 4 * equilibrium potential"
        )
    limiting_potential = max(steps)
    overpotential = _nonnegative_overpotential(
        limiting_potential - equilibrium_potential_V,
        tolerance=sum_tolerance_eV,
    )
    return ReactionFreeEnergyPath(
        reaction="oer",
        correction=correction,
        state_labels=("*", "OH*", "O*", "OOH*", "O₂ + *"),
        step_labels=(
            "* → OH*",
            "OH* → O*",
            "O* → OOH*",
            "OOH* → O₂ + *",
        ),
        free_energies_at_zero_V_eV=states,
        potential_slopes_e=(0.0, -1.0, -2.0, -3.0, -4.0),
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=_argmax(steps),
        limiting_potential_V=float(limiting_potential),
        overpotential_V=overpotential,
    )


def _reverse_oer_path_to_orr(
    oer: ReactionFreeEnergyPath,
    *,
    equilibrium_potential_V: float,
    sum_tolerance_eV: float,
) -> ReactionFreeEnergyPath:
    """Invert the OER potential gradient and reset the first ORR state to zero.

    Copying the ORR formula separately can lead to inconsistent OER modifications or double sign
    reversal of steps; however, in the standard 4-electron pathway sharing the same
    intermediate, reverse transformation represents a physically accurate relationship.
    """

    if oer.reaction != "oer":
        raise ValueError("only an OER path can be reversed into ORR")
    reversed_energies = tuple(reversed(oer.free_energies_at_zero_V_eV))
    energy_origin = reversed_energies[0]
    states = tuple(float(value - energy_origin) for value in reversed_energies)
    reversed_slopes = tuple(reversed(oer.potential_slopes_e))
    slope_origin = reversed_slopes[0]
    slopes = tuple(float(value - slope_origin) for value in reversed_slopes)
    steps = tuple(float(right - left) for left, right in zip(states, states[1:]))

    # Each ORR step satisfies ΔG(U) = ΔG(0) + U, so the maximum potential at which all steps are
    # downhill is -max(ΔG_ORR(0)), which exactly matches the minimum of the OER step.
    determining = _argmax(steps)
    limiting_potential = -steps[determining]
    overpotential = _nonnegative_overpotential(
        equilibrium_potential_V - limiting_potential,
        tolerance=sum_tolerance_eV,
    )
    return ReactionFreeEnergyPath(
        reaction="orr",
        correction=oer.correction,
        state_labels=tuple(reversed(oer.state_labels)),
        step_labels=(
            "O₂ + * → OOH*",
            "OOH* → O*",
            "O* → OH*",
            "OH* → *",
        ),
        free_energies_at_zero_V_eV=states,
        potential_slopes_e=slopes,
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=determining,
        limiting_potential_V=float(limiting_potential),
        overpotential_V=overpotential,
    )


def calculate_overpotentials(
    adsorption_energies_eV: Mapping[str, float],
    *,
    config: ElectrocatalysisConfig,
) -> ElectrocatalysisResult:
    """Compute the thermodynamic overpotential from O/OH/OOH (optionally H) adsorption energies.

    Parameters
    ----------
    adsorption_energies_eV
        Must include keys ``O``, ``OH``, ``OOH``; ``H`` is optional. All values are in eV and
        must be derived from the same ``CalculationMethod`` and adsorbate reference set.
    config
        Immutable electrocatalysis configuration read once at startup.

    Behavior
    --------
    After applying G_ads = E_ads + G_corr separately in solv and nonsolv cases, the OER pathway
    is constructed, and ORR is generated by reversing the OER pathway. The HER descriptor is
    only computed when H is present. The OER/ORR results are identical regardless of H presence.

    Returns
    -------
    :class:`ElectrocatalysisResult` with a free energy path reconstructing the voltage
    overpotential (V) and diagram of existing reactions. The HER overpotential fields are
    ``None`` if H is not present.

    Raises
    ------
    Require finite values for O, OH and OOH and reject unexpected adsorbates. The caller must
    preserve provenance because the numbers alone cannot identify a mixture of methods or
    reference sets.
    """

    energies = _validate_adsorption_energies(adsorption_energies_eV)
    paths: list[ReactionFreeEnergyPath] = []
    for correction in _CORRECTION_LABELS:
        corrected = _apply_free_energy_corrections(
            energies,
            config.corrections(correction),
        )
        if "H" in corrected:
            # H is only used in the HER descriptor, so the HER pathway is omitted in campaigns
            # without H.
            paths.append(_build_her_path(corrected, correction=correction))
        oer = _build_oer_path(
            corrected,
            correction=correction,
            equilibrium_potential_V=config.oer_orr_equilibrium_potential_V,
            sum_tolerance_eV=config.free_energy_sum_tolerance_eV,
        )
        orr = _reverse_oer_path_to_orr(
            oer,
            equilibrium_potential_V=config.oer_orr_equilibrium_potential_V,
            sum_tolerance_eV=config.free_energy_sum_tolerance_eV,
        )
        paths.extend((oer, orr))

    # Follows the row order of the figure: HER → OER → ORR, and within each row, solv → nonsolv
    # order; results are always reproducible regardless of input dictionary order.
    by_key = {(path.reaction, path.correction): path for path in paths}
    ordered_paths = tuple(
        by_key[(reaction, correction)]
        for reaction in _REACTION_LABELS
        for correction in _CORRECTION_LABELS
        if (reaction, correction) in by_key
    )

    def her_overpotential(correction: str) -> float | None:
        """If H is not present, the HER pathway is also not present, so set the field to None."""

        path = by_key.get(("her", correction))
        return None if path is None else path.overpotential_V

    return ElectrocatalysisResult(
        overpotential_her_solv=her_overpotential("solv"),
        overpotential_her_nonsolv=her_overpotential("nonsolv"),
        overpotential_oer_solv=by_key[("oer", "solv")].overpotential_V,
        overpotential_oer_nonsolv=by_key[("oer", "nonsolv")].overpotential_V,
        overpotential_orr_solv=by_key[("orr", "solv")].overpotential_V,
        overpotential_orr_nonsolv=by_key[("orr", "nonsolv")].overpotential_V,
        paths=ordered_paths,
    )


def volcano_descriptor(
    result: ElectrocatalysisResult, reaction: str, correction: str
) -> float:
    """Convert a catalyst result to volcano plot x-axis values (eV).

    Parameters
    ----------
    result
        Results of :func:`calculate_overpotentials`.
    reaction
        ``her``(descriptor ΔG_H), ``oer``(ΔG_O − ΔG_OH), ``orr``(ΔG_OH).
    correction
        `solv` or `nonsolv`. Uses corrected adsorption free energy.

    Raises
    ------
    Raises a ``ValueError`` if no reaction is found in the results (no H in HER) or if the name
    is incorrect.
    """

    if reaction not in result.reactions:
        raise ValueError(f"result has no {reaction!r} path")
    energies = result.corrected_adsorption_free_energies(correction)
    if reaction == "her":
        return energies["H"]
    if reaction == "oer":
        return energies["O"] - energies["OH"]
    return energies["OH"]


def volcano_overpotential(
    descriptor_eV, reaction: str, *, config: ElectrocatalysisConfig
) -> np.ndarray:
    """Compute the overvoltage (V) of a two-step volcano reaction limit using a scaling relation.

    Parameters
    ----------
    descriptor_eV
        Array of x-axis values of the definition, such as :func:`volcano_descriptor`, in eV.
    reaction
        ``her``, ``oer``, ``orr``.
    config
        Setup with equilibrium potential U_eq and scaling factor c = ΔG_OOH − ΔG_OH.

    Behavior
    --------
    - HER: η = |ΔG_H| / e. Same definition as the HER descriptor in path calculations.
    - OER: when x = ΔG_O − ΔG_OH, the overpotential is determined by the larger of the two
      intermediate energies ΔG₂ = x and ΔG₃ = c − x, such that η = max(x, c − x)/e − U_eq.
    - ORR: at x = ΔG_OH, the first step (O₂ → OOH*, ΔG_OOH = x + c) and the last step (OH* →
      H₂O) determine the overpotential. U_L = min(x, 4U_eq − c − x), η = U_eq − U_L.
    Negative values are truncated to zero in the same way as path calculations.

    Returns
    -------
    Overpotentials in V, with the same shape as the descriptor array.

    Notes
    -----
    The limit line is the theoretical upper bound shape based on a scaling relation. The actual
    catalyst point, derived from the overpotential of the full four-step process in
    :class:`ElectrocatalysisResult`, may lie above or below this line.
    """

    x = np.asarray(descriptor_eV, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("volcano descriptor values must be finite")
    equilibrium = config.equilibrium_potential(reaction)
    scaling = float(config.ooh_oh_scaling_eV)
    if reaction == "her":
        overpotential = np.abs(x)
    elif reaction == "oer":
        overpotential = np.maximum(x, scaling - x) - equilibrium
    elif reaction == "orr":
        limiting = np.minimum(x, 4.0 * equilibrium - scaling - x)
        overpotential = equilibrium - limiting
    else:
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
    return np.maximum(overpotential, 0.0)


def volcano_apex(reaction: str, *, config: ElectrocatalysisConfig) -> float:
    """Return the descriptor value at the peak of the :func:`volcano_overpotential` curve, in eV.

    The point where two boundaries intersect. HER occurs at ΔG_H = 0, OER at x = c/2, and ORR at
    x = (4U_eq − c)/2. This is used when setting the x-axis range to avoid clipping the peak in
    the plot.
    """
    scaling = float(config.ooh_oh_scaling_eV)
    if reaction == "her":
        return 0.0
    if reaction == "oer":
        return scaling / 2.0
    if reaction == "orr":
        return (4.0 * config.equilibrium_potential(reaction) - scaling) / 2.0
    raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
