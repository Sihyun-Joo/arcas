"""Calculates bulk stability (energy above hull) on the convex hull.

This module is purely analytical. It accepts numbers (composition and energy) and returns
numbers only; it has no knowledge of GPU, batch, or models. Actual energy calculations are
performed by :mod:`arcas.calculations`, and the specific sequence of calculations is defined by
:mod:`arcas.workflows.energy_above_hull_run`.

Definition
----------
```text
reference_hull_delta = E_per_atom(structure) - E_reference_hull(same composition)
E_above_hull = max(reference_hull_delta, 0)
```

If ``reference_hull_delta`` is negative, it means the evaluated structure is a new stable phase
candidate lower in energy than the existing reference hull. Including this structure in the
phase diagram makes it a new hull vertex, so the standard ``E_above_hull`` is zero. If positive,
the values are equal, and the larger the value, the more easily the phase decomposes. Units are
eV/atom.

Consistent energy scales
------------------------
The reference phase and the structure being evaluated must be at the same theoretical level.
Since ARCAS's hull reference uses PBE(+U) DFT from LeMat-Bulk, the evaluated structure must be
calculated using the PBE-trained SevenNet ``mpa`` modal (= ``mpa`` method). Using the
RPBE-trained ``oc20`` modal causes a misalignment between the hull and the reference, leading to
a completely incorrect EAH.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from arcas.properties.property_config import StabilityConfig


@runtime_checkable
class ReferencePhase(Protocol):
    """The minimum information required by this module on the reference slab.

    Since it is a structural type, a :class:`arcas.storage.HullReferenceEntry` can be passed
    directly. Importing `storage` into `analysis` maintains a consistent hierarchical structure.
    """

    @property
    def entry_id(self) -> str: ...

    @property
    def composition(self) -> str: ...

    @property
    def energy_per_atom_eV(self) -> float: ...


@dataclass(frozen=True, slots=True)
class EnergyAboveHull:
    """A material stability and computation framework relative to a hull structure."""

    composition: str
    energy_per_atom_eV: float
    hull_energy_per_atom_eV: float
    e_above_hull_eV_atom: float
    reference_hull_delta_eV_atom: float
    is_new_stable_phase: bool
    n_reference_entries: int
    is_stable: bool
    is_metastable: bool


def calculate_energy_above_hull(
    *,
    composition: str,
    energy_per_atom_eV: float,
    reference_entries: Sequence[ReferencePhase],
    config: StabilityConfig,
) -> EnergyAboveHull:
    """Compute and return the stability of a composition relative to the convex hull based on per-atom
    energy.

    Parameters
    ----------
    composition
        Composition string compatible with pymatgen, such as ``"SrSb4"``.
    energy_per_atom_eV
        The total energy per atom of the structure to be evaluated. Must be at the same
        theoretical level as the hull reference.
    reference_entries
        The global phase of the chemical system, with each elemental pure phase necessarily
        included. Provided by
        :meth:`arcas.storage.HullReferenceRepository.entries_for_elements`.
    config
        Immutable configuration containing the threshold values for stability/semi-stability
        determination.

    Returns
    -------
    :class:`EnergyAboveHull`.

    Raises
    ------
    If the reference state is insufficient to construct the hull, a ValueError is raised without
    attempting to substitute with alternative values.
    """

    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    if not reference_entries:
        raise ValueError(f"no hull reference entry for composition {composition!r}")

    target = Composition(composition)
    entries = [
        PDEntry(
            Composition(entry.composition),
            entry.energy_per_atom_eV * Composition(entry.composition).num_atoms,
            name=entry.entry_id,
        )
        for entry in reference_entries
    ]
    try:
        diagram = PhaseDiagram(entries)
    except Exception as exc:  # Does not silently pass deficient reference slabs.
        raise ValueError(
            f"cannot build a phase diagram for {composition!r} from "
            f"{len(entries)} reference entries: {type(exc).__name__}: {exc}"
        ) from exc

    evaluated = PDEntry(target, float(energy_per_atom_eV) * target.num_atoms)

    # Pymatgen's default allow_negative=False raises a ValueError if the evaluated structure has
    # a lower energy than the reference hull; however, this may indicate a new stable candidate
    # not present in the reference set, not a flawed structure. The signed difference with the
    # existing hull is preserved, and the standard E_above_hull is recorded as the value when
    # the structure is included in the hull (thus, at least 0).
    reference_hull_delta = float(
        diagram.get_e_above_hull(evaluated, allow_negative=True)
    )
    e_above_hull = max(reference_hull_delta, 0.0)
    hull_energy = float(energy_per_atom_eV) - e_above_hull
    return EnergyAboveHull(
        composition=str(composition),
        energy_per_atom_eV=float(energy_per_atom_eV),
        hull_energy_per_atom_eV=hull_energy,
        e_above_hull_eV_atom=e_above_hull,
        reference_hull_delta_eV_atom=reference_hull_delta,
        is_new_stable_phase=reference_hull_delta < 0.0,
        n_reference_entries=len(entries),
        is_stable=e_above_hull <= config.stable_threshold_eV_atom,
        is_metastable=e_above_hull <= config.metastable_threshold_eV_atom,
    )
