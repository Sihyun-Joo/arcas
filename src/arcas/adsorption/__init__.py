"""Adsorption site exploration, single batch and AdsorbateSlab public API."""

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import (
    AdsorptionAnomalyConfig,
    AdsorptionConfig,
    AdsorptionValidationConfig,
    BondPolicy,
    PlacementConfig,
    SamplingConfig,
    SiteConfig,
)
from arcas.adsorption.adsorption_results import (
    AdsorptionConfigurationResult,
    evaluate_relaxed_adsorption_configuration,
    select_best_adsorption_configuration,
)
from arcas.adsorption.adsorption_validation import (
    assert_exact_provenance_rebuild,
    minimum_adsorbate_periodic_image_margin,
    minimum_adsorbate_slab_clearance,
    validate_adsorbate_slab_geometry,
)
from arcas.adsorption.anomalies import (
    AdsorptionAnomalyCode,
    AnomalyAssessment,
    ReactionCheck,
    assess_adsorption_anomaly,
    check_reaction,
)
from arcas.adsorption.collision import (
    CollisionResult,
    CollisionSolverError,
    NoCollisionCandidateError,
    solve_scaled_normal,
)
from arcas.adsorption.deduplication import (
    SoapDeduplicationResult,
    deduplicate_adsorbate_slabs,
)
from arcas.adsorption.placement import (
    PlacementProvenance,
    place_adsorbate,
    rebuild_from_provenance,
)
from arcas.adsorption.sampling import (
    SamplingResult,
    SamplingStatus,
    SoapSamplingSelection,
    derive_child_seed,
    sample_adsorbate_slabs,
    sample_soap_distinct_adsorbate_slabs,
)
from arcas.adsorption.sites import Site, find_heuristic_sites, find_random_sites

__all__ = [
    "Adsorbate",
    "AdsorbateSlab",
    "AdsorptionAnomalyCode",
    "AdsorptionAnomalyConfig",
    "AdsorptionConfig",
    "AdsorptionConfigurationResult",
    "AdsorptionValidationConfig",
    "CollisionResult",
    "CollisionSolverError",
    "AnomalyAssessment",
    "BondPolicy",
    "ReactionCheck",
    "check_reaction",
    "NoCollisionCandidateError",
    "PlacementConfig",
    "PlacementProvenance",
    "SamplingConfig",
    "SamplingResult",
    "SamplingStatus",
    "SoapDeduplicationResult",
    "SoapSamplingSelection",
    "Site",
    "SiteConfig",
    "assert_exact_provenance_rebuild",
    "assess_adsorption_anomaly",
    "derive_child_seed",
    "deduplicate_adsorbate_slabs",
    "evaluate_relaxed_adsorption_configuration",
    "find_heuristic_sites",
    "find_random_sites",
    "minimum_adsorbate_periodic_image_margin",
    "minimum_adsorbate_slab_clearance",
    "place_adsorbate",
    "rebuild_from_provenance",
    "sample_adsorbate_slabs",
    "sample_soap_distinct_adsorbate_slabs",
    "select_best_adsorption_configuration",
    "solve_scaled_normal",
    "validate_adsorbate_slab_geometry",
]
