"""Independent geometry validation performed after generating an AdsorbateSlab."""

from __future__ import annotations

from itertools import product

import numpy as np
from ase.data import covalent_radii

from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import (
    AdsorptionValidationConfig,
    PlacementConfig,
)


def _radius(atomic_number: int) -> float:
    """Return a valid covalent radius from ASE in Å."""

    radius = float(covalent_radii[int(atomic_number)])
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"no positive ASE covalent radius for Z={atomic_number}")
    return radius


def minimum_adsorbate_slab_clearance(adsorbate_slab: AdsorbateSlab) -> float:
    """Return the minimum covalent-radius margin between the adsorbate and the parent slab.

    The return value is the minimum of atom-distance - slab radius - adsorbate radius, in Å,
    computed using the minimum-image distance with periodic boundary conditions (PBC) for the
    complete AdsorbateSlab.
    """

    if not isinstance(adsorbate_slab, AdsorbateSlab):
        raise TypeError("adsorbate_slab must be AdsorbateSlab")
    atoms = adsorbate_slab.to_atoms(copy=False)
    n_slab = adsorbate_slab.slab_atom_count
    margins: list[float] = []
    slab_indices = np.arange(n_slab, dtype=int)
    slab_radii = np.asarray(
        [_radius(int(number)) for number in atoms.numbers[:n_slab]],
        dtype=float,
    )
    for adsorbate_index in range(n_slab, len(atoms)):
        distances = atoms.get_distances(
            adsorbate_index,
            slab_indices,
            mic=True,
        )
        margins.extend(
            (
                distances - slab_radii - _radius(int(atoms.numbers[adsorbate_index]))
            ).tolist()
        )
    return min(margins)


def minimum_adsorbate_periodic_image_margin(
    adsorbate_slab: AdsorbateSlab,
) -> float:
    """Return the minimum covalent-radius margin between an adsorbate and adjacent periodic images.

    Checks only the immediately neighboring ``-1/0/1`` cell images along PBC-enabled axes in
    AdsorbateSlab. Currently, TTF agreement only checks x/y images and not z images. Internal
    bonding within the same adsorbate is not checked; only comparisons are made between the
    central adsorbate and adsorbates in non-zero images. Return unit is Å.
    """

    if not isinstance(adsorbate_slab, AdsorbateSlab):
        raise TypeError("adsorbate_slab must be AdsorbateSlab")
    atoms = adsorbate_slab.to_atoms(copy=False)
    n_slab = adsorbate_slab.slab_atom_count
    ads_positions = atoms.positions[n_slab:]
    ads_numbers = atoms.numbers[n_slab:]
    shift_values = [(-1, 0, 1) if periodic else (0,) for periodic in atoms.pbc]
    shifts = [shift for shift in product(*shift_values) if shift != (0, 0, 0)]
    if not shifts:
        return float("inf")

    margins: list[float] = []
    cell = np.asarray(atoms.cell.array, dtype=float)
    for shift in shifts:
        translation = np.asarray(shift, dtype=float) @ cell
        image_positions = ads_positions + translation
        for central_index, image_index in product(
            range(len(ads_positions)),
            repeat=2,
        ):
            distance = float(
                np.linalg.norm(
                    ads_positions[central_index] - image_positions[image_index]
                )
            )
            margins.append(
                distance
                - _radius(int(ads_numbers[central_index]))
                - _radius(int(ads_numbers[image_index]))
            )
    return min(margins)


def validate_adsorbate_slab_geometry(
    adsorbate_slab: AdsorbateSlab,
    *,
    placement_config: PlacementConfig | None = None,
    validation_config: AdsorptionValidationConfig | None = None,
) -> None:
    """Check for clearance and periodic-image overlap after batch processing.

    The input consists of a structure to be verified and two immutable configs read at execution
    start. The output is none; if safe, the function exits directly, otherwise raises a
    ValueError.
    """

    placement = placement_config or adsorbate_slab.placement_config
    validation = validation_config or AdsorptionValidationConfig.from_yaml()
    adsorbate_slab.validate()

    clearance = minimum_adsorbate_slab_clearance(adsorbate_slab)
    if clearance + validation.clearance_tolerance_A < placement.interstitial_gap_A:
        raise ValueError(
            "adsorbate-slab clearance is smaller than interstitial_gap_A: "
            f"{clearance:.9f} A < {placement.interstitial_gap_A:.9f} A"
        )

    periodic_margin = minimum_adsorbate_periodic_image_margin(adsorbate_slab)
    if periodic_margin + validation.periodic_image_tolerance_A < 0.0:
        raise ValueError(
            "adsorbate overlaps its periodic image: "
            f"covalent-radius margin={periodic_margin:.9f} A"
        )


def assert_exact_provenance_rebuild(adsorbate_slab: AdsorbateSlab) -> None:
    """Verify that the regenerated structure matches the original at the lattice level.

    Does not re-call the RNG or collision solver. Rejects and raises an error if any of numbers,
    positions, cell, PBC, or tags differ, considering it not a reproducible structure.
    """

    if not isinstance(adsorbate_slab, AdsorbateSlab):
        raise TypeError("adsorbate_slab must be AdsorbateSlab")
    from arcas.adsorption.placement import rebuild_from_provenance

    rebuilt = rebuild_from_provenance(
        adsorbate_slab.parent_slab,
        adsorbate_slab.adsorbate,
        adsorbate_slab.provenance,
        config=adsorbate_slab.placement_config,
    )
    original_atoms = adsorbate_slab.to_atoms(copy=False)
    rebuilt_atoms = rebuilt.to_atoms(copy=False)
    comparisons = {
        "numbers": np.array_equal(original_atoms.numbers, rebuilt_atoms.numbers),
        "positions": np.array_equal(
            original_atoms.positions,
            rebuilt_atoms.positions,
        ),
        "cell": np.array_equal(original_atoms.cell.array, rebuilt_atoms.cell.array),
        "pbc": np.array_equal(original_atoms.pbc, rebuilt_atoms.pbc),
        "tags": np.array_equal(original_atoms.get_tags(), rebuilt_atoms.get_tags()),
    }
    changed = [name for name, identical in comparisons.items() if not identical]
    if changed:
        raise ValueError(
            "PlacementProvenance cannot exactly rebuild AdsorbateSlab fields: "
            f"{changed}"
        )
