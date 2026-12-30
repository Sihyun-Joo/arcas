"""Removes duplicates of an AdsorbateSlab already configured with a SOAP descriptor.

This module does not search for sites or place adsorbates. It compares the input structure with
SOAP to determine which configuration to retain, but does not handle the responsibilities of
exploration, placement, or duplicate removal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import SamplingConfig


@dataclass(frozen=True, slots=True)
class SoapDeduplicationResult:
    """SOAP greedy duplicate removal result based on input order.

    ``kept_indices`` are the 0-based input indices of the remaining structure.
    ``kept_descriptors`` can be reused as a reference for comparing the next random candidate
    ensemble.
    """

    kept_indices: tuple[int, ...]
    kept_descriptors: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        """Check that the index and descriptor counts are equal and that the descriptor is valid."""

        if len(self.kept_indices) != len(self.kept_descriptors):
            raise ValueError("kept SOAP indices and descriptors must have equal length")
        if any(index < 0 for index in self.kept_indices):
            raise ValueError("SOAP kept indices cannot be negative")
        readonly: list[np.ndarray] = []
        for descriptor in self.kept_descriptors:
            values = np.array(descriptor, dtype=float, copy=True)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(
                    "SOAP descriptors must be finite one-dimensional arrays"
                )
            values.setflags(write=False)
            readonly.append(values)
        object.__setattr__(self, "kept_descriptors", tuple(readonly))


def _cosine_distance(
    left: np.ndarray,
    right: np.ndarray,
    *,
    norm_epsilon: float,
) -> float:
    """Compute the cosine distance between two SOAP vectors using the legacy formula."""

    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < norm_epsilon or right_norm < norm_epsilon:
        # Legacy treated the zero-vector as identical across different environments rather than
        # as a duplicate.
        return 0.0
    similarity = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - float(np.clip(similarity, -1.0, 1.0))


def _soap_center_index(structure: AdsorbateSlab) -> int:
    """Return the index of the adsorbate atom with the smallest Cartesian distance to the surface atom.

    Uses the direct distance between current coordinates instead of the minimum-image distance,
    as the adsorbate and surface are placed at the same cell position during the placement step.
    """

    atoms = structure.to_atoms(copy=False)
    tags = np.asarray(atoms.get_tags(), dtype=int)
    surface_indices = np.flatnonzero(tags == 1)
    adsorbate_indices = np.flatnonzero(tags == 2)
    if adsorbate_indices.size == 0:
        raise ValueError("SOAP deduplication requires tag=2 adsorbate atoms")
    if surface_indices.size == 0:
        raise ValueError("SOAP deduplication requires tag=1 surface atoms")
    adsorbate_positions = atoms.positions[adsorbate_indices]
    surface_positions = atoms.positions[surface_indices]
    squared_distances = np.sum(
        (adsorbate_positions[:, None, :] - surface_positions[None, :, :]) ** 2,
        axis=2,
    )
    local_index = int(np.argmin(np.min(squared_distances, axis=1)))
    return int(adsorbate_indices[local_index])


def _build_soap_descriptor(example: AdsorbateSlab, config: SamplingConfig):
    """Create a DScribe SOAP object from input elements and YAML hyperparameters.

    DScribe only imports the SOAP functionality when it is actually used. Environments that use
    structure generation alone will function without this optional dependency.
    """

    try:
        from dscribe.descriptors import SOAP
    except ImportError as exc:
        raise ImportError(
            "SOAP deduplication requires the optional 'dscribe' dependency; "
            "install ARCAS with the 'soap' extra"
        ) from exc

    atoms = example.to_atoms(copy=False)
    species = sorted(set(atoms.get_chemical_symbols()))
    return SOAP(
        species=species,
        r_cut=config.soap_cutoff_A,
        n_max=config.soap_radial_basis_size,
        l_max=config.soap_max_angular_degree,
        periodic=True,
    )


def _descriptor(structure: AdsorbateSlab, soap) -> np.ndarray:
    """Compute a single one-dimensional SOAP vector for an adsorbate slab."""

    atoms = structure.to_atoms(copy=False)
    center_index = _soap_center_index(structure)
    values = np.asarray(soap.create(atoms, centers=[center_index])[0], dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("DScribe returned an invalid SOAP descriptor")
    return values


def deduplicate_adsorbate_slabs(
    configurations: Sequence[AdsorbateSlab],
    *,
    config: SamplingConfig | None = None,
    reference_descriptors: Sequence[np.ndarray] = (),
) -> SoapDeduplicationResult:
    """Perform SOAP cosine-distance greedy duplicate removal while preserving input order.

    Parameters
    ----------
    configurations
        List of ARCAS AdsorbateSlab objects after site search and placement.
    config
        Immutable sampling configuration read at execution start.
    reference_descriptors
        This is a descriptor for a heuristically or randomly selected structure. New candidates
        must not overlap with entries in this list.

    Returns
    -------
    Contains the remaining input index and descriptor from :class:`SoapDeduplicationResult`.
    Uses a greedy approach prioritizing the first candidate and is deterministic when using the
    same input and DScribe version.
    """

    candidates = tuple(configurations)
    if not candidates:
        return SoapDeduplicationResult((), ())
    if any(not isinstance(item, AdsorbateSlab) for item in candidates):
        raise TypeError("SOAP candidates must all be AdsorbateSlab objects")
    cfg = config or SamplingConfig.from_yaml()
    references = tuple(np.asarray(item, dtype=float) for item in reference_descriptors)
    if any(item.ndim != 1 or not np.isfinite(item).all() for item in references):
        raise ValueError(
            "reference SOAP descriptors must be finite one-dimensional arrays"
        )

    soap = _build_soap_descriptor(candidates[0], cfg)
    kept_indices: list[int] = []
    kept_descriptors: list[np.ndarray] = []
    for index, structure in enumerate(candidates):
        descriptor = _descriptor(structure, soap)
        comparisons = (*references, *kept_descriptors)
        if any(other.shape != descriptor.shape for other in comparisons):
            raise ValueError(
                "reference SOAP descriptor dimension does not match the candidates"
            )
        duplicate = any(
            _cosine_distance(
                descriptor,
                other,
                norm_epsilon=cfg.soap_vector_norm_epsilon,
            )
            <= cfg.soap_cosine_distance_threshold
            for other in comparisons
        )
        if duplicate:
            continue
        kept_indices.append(index)
        kept_descriptors.append(descriptor)
    return SoapDeduplicationResult(
        tuple(kept_indices),
        tuple(kept_descriptors),
    )
