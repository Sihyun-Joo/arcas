"""Memory-efficient sampling hierarchy that iterates over multiple sites and augmentations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterator

import numpy as np

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import AdsorptionConfig
from arcas.adsorption.adsorption_validation import validate_adsorbate_slab_geometry
from arcas.adsorption.collision import (
    CollisionSolverError,
    NoCollisionCandidateError,
)
from arcas.adsorption.deduplication import deduplicate_adsorbate_slabs
from arcas.adsorption.placement import place_adsorbate
from arcas.adsorption.sites import Site, find_heuristic_sites, find_random_sites
from arcas.structures import Slab, SlabPurpose


class SamplingStatus(str, Enum):
    """A configuration generation result state."""

    SUCCESS = "success"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class SamplingResult:
    """A successful or failed structural configuration provenance.

    If successful, ``adsorbate_slab`` is returned and failure information is ``None``; if
    failed, the structure is ``None`` but the site, index, and seed are preserved for
    troubleshooting.
    """

    status: SamplingStatus
    configuration_id: str | None
    configuration_index: int
    site_id: str
    site_index: int
    augmentation_index: int
    site: Site
    base_seed: int
    site_sampling_seed: int | None
    configuration_seed: int
    config: AdsorptionConfig
    adsorbate_slab: AdsorbateSlab | None
    failure_type: str | None
    failure_message: str | None
    selection_method: str = "direct"
    soap_fallback_without_dedup: bool = False

    def __post_init__(self) -> None:
        """Verify that the success/failure status and payload combination is consistent."""

        positive_indices = (
            self.configuration_index,
            self.site_index,
            self.augmentation_index,
        )
        if min(positive_indices) < 1:
            raise ValueError("sampling indices must start at 1")
        if self.status is SamplingStatus.SUCCESS:
            if self.adsorbate_slab is None:
                raise ValueError("successful sampling result requires AdsorbateSlab")
            if self.failure_type is not None or self.failure_message is not None:
                raise ValueError(
                    "successful sampling result cannot contain failure fields"
                )
        elif self.status is SamplingStatus.FAILED:
            if self.adsorbate_slab is not None:
                raise ValueError("failed sampling result cannot contain AdsorbateSlab")
            if not self.failure_type or not self.failure_message:
                raise ValueError(
                    "failed sampling result requires failure type and message"
                )
        if self.selection_method not in {"direct", "soap_dedup"}:
            raise ValueError("selection_method must be 'direct' or 'soap_dedup'")
        if self.soap_fallback_without_dedup and self.selection_method != "soap_dedup":
            raise ValueError(
                "SOAP fallback can only be recorded for soap_dedup selection"
            )

    @property
    def succeeded(self) -> bool:
        """Return True if successful."""

        return self.status is SamplingStatus.SUCCESS


@dataclass(frozen=True, slots=True)
class SoapSamplingSelection:
    """Final configuration and candidate processing statistics obtained by SOAP.

    The ``configurations`` contains only successful structures that pass actual relaxation.
    Whether candidate placements fail or legacy count fallback is used is left as separate
    numbers and is not silently hidden.
    """

    configurations: tuple[SamplingResult, ...]
    n_heuristic_candidates: int
    n_random_candidates: int
    n_failed_candidates: int
    used_count_fallback: bool

    def __post_init__(self) -> None:
        """Verify the fundamental agreement between selected structures and candidate count statistics."""

        if any(not item.succeeded for item in self.configurations):
            raise ValueError(
                "SOAP final selection can contain only successful structures"
            )
        counts = (
            self.n_heuristic_candidates,
            self.n_random_candidates,
            self.n_failed_candidates,
        )
        if min(counts) < 0:
            raise ValueError("SOAP candidate counts cannot be negative")


def derive_child_seed(base_seed: int, *coordinates: int) -> int:
    """Generate a 64-bit child seed independently from a base seed and integer coordinates.

    The input ``coordinates`` should contain stable integers such as stream type, site index,
    and augmentation index. The Python `hash()` function, which varies across processes, is not
    used. The same input returns the same seed regardless of execution order or the success of
    the previous configuration.
    """

    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer")
    if int(base_seed) > int(np.iinfo(np.uint64).max):
        raise ValueError("base_seed must fit in an unsigned 64-bit integer")
    normalized = [int(base_seed)]
    for coordinate in coordinates:
        if not isinstance(coordinate, (int, np.integer)) or int(coordinate) < 0:
            raise ValueError("child-seed coordinates must be non-negative integers")
        normalized.append(int(coordinate))
    sequence = np.random.SeedSequence(normalized)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _site_id(mode: str, site_index: int) -> str:
    """Generate a human-readable site ID in 1-based indexing based on the mode."""

    return f"{mode}-s{site_index:04d}"


def _configuration_id(
    slab: Slab,
    adsorbate: Adsorbate,
    site_id: str,
    augmentation_index: int,
) -> str | None:
    """Generate a readable configuration ID only for parents with a persistent ID."""

    if slab.surface_id is None or adsorbate.adsorbate_id is None:
        return None
    return (
        f"{slab.surface_id}__ads{adsorbate.adsorbate_id:03d}__"
        f"{site_id}__a{augmentation_index:02d}"
    )


def _find_sites(
    slab: Slab,
    mode: str,
    base_seed: int,
    config: AdsorptionConfig,
) -> tuple[list[Site], int | None]:
    """Return a list of sites matching the mode and a random site stream seed."""

    if mode == "heuristic":
        # Legacy contract: the heuristic uses all previously found configurations regardless of
        # num_random_sites.
        return find_heuristic_sites(slab, config=config.sites), None
    if mode == "random_delaunay":
        site_seed = derive_child_seed(base_seed, 0)
        sites = find_random_sites(
            slab,
            config.sampling.num_random_sites,
            np.random.default_rng(site_seed),
            config=config.sites,
        )
        return sites, site_seed
    raise ValueError("mode must be 'heuristic' or 'random_delaunay'")


def sample_adsorbate_slabs(
    slab: Slab,
    adsorbate: Adsorbate,
    *,
    mode: str,
    base_seed: int,
    config: AdsorptionConfig | None = None,
) -> Iterator[SamplingResult]:
    """Yield results one at a time by iterating over multiple sites/augmentations.

    Parameters
    ----------
    slab, adsorbate
        Parent ARCAS object to be batched.
    mode
        Either "heuristic" or "random_delaunay". "heuristic" includes all sites discovered in
        the legacy approach, while "random" includes at most YAML's ``num_random_sites`` sites.
    base_seed
        The seed for the entire sampling process. Site exploration and each configuration
        receive independent child seeds from this source.
    config
        Immutable adsorption configuration read once at startup.

    Returns
    -------
    A :class:`SamplingResult` iterator that does not store structures in a list all at once. It
    yields failure records for expected placement/geometry failures and proceeds to the next
    configuration. If site exploration itself fails, it raises an error because no configuration
    has been established yet.
    """

    if not isinstance(slab, Slab):
        raise TypeError("slab must be arcas.structures.Slab")
    if slab.purpose is not SlabPurpose.ADSORPTION:
        raise ValueError("adsorption sampling requires Slab purpose='adsorption'")
    if not isinstance(adsorbate, Adsorbate):
        raise TypeError("adsorbate must be arcas.adsorption.Adsorbate")
    cfg = config or AdsorptionConfig.from_yaml()
    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer")
    if int(base_seed) > int(np.iinfo(np.uint64).max):
        raise ValueError("base_seed must fit in an unsigned 64-bit integer")
    sites, site_sampling_seed = _find_sites(slab, mode, int(base_seed), cfg)

    configuration_index = 0
    for site_index, site in enumerate(sites, start=1):
        site_id = _site_id(mode, site_index)
        for augmentation_index in range(
            1,
            cfg.sampling.num_augmentations_per_site + 1,
        ):
            configuration_index += 1
            configuration_seed = derive_child_seed(
                base_seed,
                1,
                site_index,
                augmentation_index,
            )
            identifier = _configuration_id(
                slab,
                adsorbate,
                site_id,
                augmentation_index,
            )
            try:
                structure = place_adsorbate(
                    slab,
                    adsorbate,
                    site,
                    np.random.default_rng(configuration_seed),
                    base_seed=base_seed,
                    configuration_seed=configuration_seed,
                    config=cfg.placement,
                )
                validate_adsorbate_slab_geometry(
                    structure,
                    placement_config=cfg.placement,
                    validation_config=cfg.validation,
                )
            except (NoCollisionCandidateError, CollisionSolverError, ValueError) as exc:
                yield SamplingResult(
                    status=SamplingStatus.FAILED,
                    configuration_id=identifier,
                    configuration_index=configuration_index,
                    site_id=site_id,
                    site_index=site_index,
                    augmentation_index=augmentation_index,
                    site=site,
                    base_seed=int(base_seed),
                    site_sampling_seed=site_sampling_seed,
                    configuration_seed=configuration_seed,
                    config=cfg,
                    adsorbate_slab=None,
                    failure_type=type(exc).__name__,
                    failure_message=str(exc),
                )
                continue

            yield SamplingResult(
                status=SamplingStatus.SUCCESS,
                configuration_id=identifier,
                configuration_index=configuration_index,
                site_id=site_id,
                site_index=site_index,
                augmentation_index=augmentation_index,
                site=site,
                base_seed=int(base_seed),
                site_sampling_seed=site_sampling_seed,
                configuration_seed=configuration_seed,
                config=cfg,
                adsorbate_slab=structure,
                failure_type=None,
                failure_message=None,
            )


def _successful(results: list[SamplingResult]) -> list[SamplingResult]:
    """Return only the successful records that contain an actual AdsorbateSlab."""

    return [item for item in results if item.succeeded]


def _soap_select_from_pool(
    candidates: list[SamplingResult],
    *,
    n_select: int,
    rng: np.random.Generator,
    config: AdsorptionConfig,
    reference_descriptors: tuple[np.ndarray, ...] = (),
) -> tuple[list[SamplingResult], tuple[np.ndarray, ...]]:
    """Select up to ``n_select`` candidates randomly after SOAP deduplication."""

    if n_select <= 0 or not candidates:
        return [], ()
    structures = []
    for candidate in candidates:
        if candidate.adsorbate_slab is None:
            raise ValueError("SOAP candidate must contain AdsorbateSlab")
        structures.append(candidate.adsorbate_slab)
    deduplicated = deduplicate_adsorbate_slabs(
        structures,
        config=config.sampling,
        reference_descriptors=reference_descriptors,
    )
    if not deduplicated.kept_indices:
        return [], ()
    if len(deduplicated.kept_indices) <= n_select:
        chosen_positions = list(range(len(deduplicated.kept_indices)))
    else:
        chosen_positions = [
            int(value)
            for value in rng.choice(
                len(deduplicated.kept_indices),
                size=n_select,
                replace=False,
            )
        ]
    selected = [
        candidates[deduplicated.kept_indices[position]] for position in chosen_positions
    ]
    descriptors = tuple(
        deduplicated.kept_descriptors[position] for position in chosen_positions
    )
    return selected, descriptors


def _namespace_random_candidate(
    result: SamplingResult,
    *,
    slab: Slab,
    adsorbate: Adsorbate,
    pool_index: int,
    config: AdsorptionConfig,
    fallback: bool,
) -> SamplingResult:
    """Name each site/configuration ID uniquely even within a repeated random pool."""

    namespaced_site_id = f"random_delaunay-p{pool_index:02d}-s{result.site_index:04d}"
    return replace(
        result,
        configuration_id=_configuration_id(
            slab,
            adsorbate,
            namespaced_site_id,
            result.augmentation_index,
        ),
        site_id=namespaced_site_id,
        config=config,
        selection_method="soap_dedup",
        soap_fallback_without_dedup=fallback,
    )


def sample_soap_distinct_adsorbate_slabs(
    slab: Slab,
    adsorbate: Adsorbate,
    *,
    n_heuristic: int,
    n_random: int,
    base_seed: int,
    config: AdsorptionConfig | None = None,
) -> SoapSamplingSelection:
    """Choose the final configuration using a heuristic-plus-random SOAP duplicate removal policy.

    Parameters
    ----------
    slab, adsorbate
        A class to locate and place sites for the ARCAS parent object.
    n_heuristic, n_random
        The final number of desired heuristic/random configurations. If heuristic-specific
        candidates are insufficient, the deficit is supplemented with random targets.
    base_seed
        Seed used to reproduce the choice of sites, rotations and candidates.
    config
        Immutable adsorption configuration read once at startup.

    Behavior
    --------
    First greedily deduplicate all heuristic candidates using SOAP, then select up to
    ``n_heuristic`` of them. Expand random candidates by multiples of the YAML pool size up to
    the maximum number of attempts, selecting only those structures that do not duplicate
    existing heuristic or random descriptors. If unique candidates are exhausted and YAML
    permits, fill the remainder with legacy-style final random candidates, explicitly noting
    this fact in each record and return statistics.

    Returns
    -------
    A :class:`SoapSamplingSelection` that includes the final successful record and
    candidate/failure statistics obtained through relaxation. The site exploration and placement
    function are not redundantly implemented and instead reuse the existing iterator from this
    module.
    """

    if (
        not isinstance(n_heuristic, int)
        or isinstance(n_heuristic, bool)
        or n_heuristic < 0
    ):
        raise ValueError("n_heuristic must be a non-negative integer")
    if not isinstance(n_random, int) or isinstance(n_random, bool) or n_random < 0:
        raise ValueError("n_random must be a non-negative integer")
    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer")
    cfg = config or AdsorptionConfig.from_yaml()
    selection_rng = np.random.default_rng(derive_child_seed(int(base_seed), 20))

    heuristic_records: list[SamplingResult] = []
    if n_heuristic > 0:
        heuristic_records = list(
            sample_adsorbate_slabs(
                slab,
                adsorbate,
                mode="heuristic",
                base_seed=derive_child_seed(int(base_seed), 10, 0),
                config=cfg,
            )
        )
    n_failed = sum(not item.succeeded for item in heuristic_records)
    selected_heuristic, heuristic_descriptors = _soap_select_from_pool(
        _successful(heuristic_records),
        n_select=n_heuristic,
        rng=selection_rng,
        config=cfg,
    )
    selected_heuristic = [
        replace(
            item,
            config=cfg,
            selection_method="soap_dedup",
            soap_fallback_without_dedup=False,
        )
        for item in selected_heuristic
    ]

    heuristic_deficit = max(0, n_heuristic - len(selected_heuristic))
    random_target = n_random + heuristic_deficit
    selected_random: list[SamplingResult] = []
    selected_random_descriptors: tuple[np.ndarray, ...] = ()
    n_random_candidates = 0

    for pool_index in range(1, cfg.sampling.soap_max_random_pool_tries + 1):
        need = random_target - len(selected_random)
        if need <= 0:
            break
        pool_size = max(need, need * cfg.sampling.soap_random_pool_factor)
        pool_config = replace(
            cfg,
            sampling=replace(cfg.sampling, num_random_sites=pool_size),
        )
        pool_records = list(
            sample_adsorbate_slabs(
                slab,
                adsorbate,
                mode="random_delaunay",
                base_seed=derive_child_seed(int(base_seed), 10, pool_index),
                config=pool_config,
            )
        )
        n_random_candidates += len(pool_records)
        n_failed += sum(not item.succeeded for item in pool_records)
        successful_pool = [
            _namespace_random_candidate(
                item,
                slab=slab,
                adsorbate=adsorbate,
                pool_index=pool_index,
                config=cfg,
                fallback=False,
            )
            for item in _successful(pool_records)
        ]
        selected, descriptors = _soap_select_from_pool(
            successful_pool,
            n_select=need,
            rng=selection_rng,
            config=cfg,
            reference_descriptors=(
                *heuristic_descriptors,
                *selected_random_descriptors,
            ),
        )
        selected_random.extend(selected)
        selected_random_descriptors = (*selected_random_descriptors, *descriptors)

    used_fallback = False
    fill_need = random_target - len(selected_random)
    if fill_need > 0 and cfg.sampling.soap_allow_count_fallback:
        used_fallback = True
        fallback_config = replace(
            cfg,
            sampling=replace(cfg.sampling, num_random_sites=fill_need),
        )
        fallback_records = list(
            sample_adsorbate_slabs(
                slab,
                adsorbate,
                mode="random_delaunay",
                base_seed=derive_child_seed(int(base_seed), 30),
                config=fallback_config,
            )
        )
        n_random_candidates += len(fallback_records)
        n_failed += sum(not item.succeeded for item in fallback_records)
        selected_random.extend(
            _namespace_random_candidate(
                item,
                slab=slab,
                adsorbate=adsorbate,
                pool_index=99,
                config=cfg,
                fallback=True,
            )
            for item in _successful(fallback_records)[:fill_need]
        )

    final = [*selected_heuristic, *selected_random[:random_target]]
    final = [
        replace(item, configuration_index=index)
        for index, item in enumerate(final, start=1)
    ]
    return SoapSamplingSelection(
        configurations=tuple(final),
        n_heuristic_candidates=len(heuristic_records),
        n_random_candidates=n_random_candidates,
        n_failed_candidates=n_failed,
        used_count_fallback=used_fallback,
    )
