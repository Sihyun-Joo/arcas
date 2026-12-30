"""Structural objects and deterministic structural transformations.

Module responsibilities and dependency direction
------------------------------------------------
```text
structure_config.py      All *Config dataclasses, with no imports from sibling modules
   ↑
base / structure_identifiers / symmetry / canonicalize / structure_validation / tagging / equivalence
formula_units / inplane_frames / coincidence / flake_shapes / particle_shapes   Geometry helpers independent of the structure classes
   ↑
bulk → oriented_bulk → slab_unit → slab          Periodic structures
flake / particle / heterostructure              Finite structures and assemblies
   ↑
orientation / terminations / builders / transforms / slicing     Transformations
flake_builder / particle_builder / assembly / substitution / shape_assessment
```

Flakes and particles can be placed on a substrate using the assembly helpers.

- `canonicalize.py` — Coordinate canonicalization (rotation, c-origin selection)
- `structure_validation.py` — structure validation (adsorption-specific:
  `adsorption.adsorption_validation`)
- `equivalence.py` — determines whether two surface structures are physically equivalent
  (`surfaces_equivalent`)
- `builders.py` — calculation of iteration counts and slab generation (forward)
- `transforms.py` — inversion and bidirectional validation (delegates judgment to `equivalence`)

Structure methods and their underlying transformations
------------------------------------------------------
Structure objects provide convenient shorthand methods, with the actual logic centralized in a
single transformation module.

| Convenience method | Implementation |
|---|---|
| `Bulk.orient()` | `orientation.build_oriented_bulk()` |
| `OrientedBulk.build_terminations()` | `terminations.build_terminations()` |
| `SlabUnit.build_slab()` | `builders.build_slab()` |
| `SlabUnit.build_flake()` | `flake_builder.build_flake()` |

The method invokes the conversion function via delayed import, and the conversion module imports
the structure object at the top level. Since only the top level is imported, no cycle is
created, making execution safe. These four pairs are registered in
`tests/unit/structures/test_layering.py` under `ALLOWED_FACADE_PAIRS`, and any new bidirectional
imports will cause that test to fail.

When modifying logic, always modify the right (transformation module). The left method merely
passes arguments.
"""

from arcas.structures.assembly import (
    add_on_flake_to_slab,
    add_on_particle_to_slab,
    add_on_slab_to_slab,
    place_on_slab,
    rotate_overlayer,
    size_substrate,
)
from arcas.structures.base import AtomicStructure
from arcas.structures.builders import build_slab
from arcas.structures.bulk import Bulk, CellType, Standardization
from arcas.structures.canonicalize import (
    canonical_surface_frame_rotation,
    canonicalize_periodic_c_origin,
    canonicalize_slab_unit,
    rotate_atoms,
)
from arcas.structures.equivalence import (
    REASONS,
    PreparedSurface,
    SurfaceEquivalence,
    SurfaceExtents,
    deduplicate_surfaces,
    prepare_surface,
    surface_extents,
    surfaces_equivalent,
)
from arcas.structures.flake import Flake
from arcas.structures.flake_builder import build_flake
from arcas.structures.flake_shapes import (
    Circle,
    FlakeShape,
    Hexagon,
    Polygon,
    Rectangle,
    Square,
    Triangle,
)
from arcas.structures.heterostructure import AssemblyKind, Heterostructure, Placement
from arcas.structures.millers import enumerate_symmetrically_distinct_millers
from arcas.structures.orientation import build_oriented_bulk
from arcas.structures.oriented_bulk import OrientedBulk
from arcas.structures.particle import Particle
from arcas.structures.particle_builder import build_particle
from arcas.structures.particle_shapes import Polyhedron, Sphere, wulff_polyhedron
from arcas.structures.shape_assessment import ShapeAssessment, assess_flake_shapes
from arcas.structures.slab import Slab, SlabPurpose
from arcas.structures.slab_unit import SlabUnit
from arcas.structures.slicing import slice_slab_unit
from arcas.structures.structure_config import (
    AssemblyConfig,
    BulkConfig,
    EquivalenceConfig,
    FlakeConfig,
    IdentityConfig,
    OrientationConfig,
    ParticleConfig,
    SlabBuildConfig,
    StructureConfig,
    StructureValidationConfig,
    SurfaceSidePolicy,
    SurfaceTaggingConfig,
    TerminationConfig,
)
from arcas.structures.structure_identifiers import (
    make_oriented_bulk_id,
    make_surface_id,
    miller_text,
    miller_token,
    normalize_miller,
)
from arcas.structures.structure_validation import assert_canonical_slab_unit
from arcas.structures.substitution import substitute_random
from arcas.structures.symmetry import make_spacegroup_analyzer
from arcas.structures.tagging import tag_surface_atoms
from arcas.structures.terminations import (
    TerminationCandidateAudit,
    TerminationGenerationResult,
    build_terminations,
)
from arcas.structures.transforms import (
    reduce_slab_to_slab_unit,
    round_trip_equivalence,
    round_trip_error,
)

__all__ = [
    "REASONS",
    "AtomicStructure",
    "Bulk",
    "BulkConfig",
    "CellType",
    "EquivalenceConfig",
    "PreparedSurface",
    "SurfaceEquivalence",
    "SurfaceExtents",
    "OrientedBulk",
    "OrientationConfig",
    "SlabUnit",
    "Slab",
    "SlabBuildConfig",
    "SlabPurpose",
    "Standardization",
    "StructureConfig",
    "SurfaceSidePolicy",
    "SurfaceTaggingConfig",
    "TerminationCandidateAudit",
    "TerminationConfig",
    "TerminationGenerationResult",
    "StructureValidationConfig",
    "IdentityConfig",
    "assert_canonical_slab_unit",
    "canonical_surface_frame_rotation",
    "canonicalize_periodic_c_origin",
    "canonicalize_slab_unit",
    "rotate_atoms",
    "build_oriented_bulk",
    "make_oriented_bulk_id",
    "make_surface_id",
    "miller_text",
    "miller_token",
    "normalize_miller",
    "reduce_slab_to_slab_unit",
    "round_trip_equivalence",
    "round_trip_error",
    "surface_extents",
    "deduplicate_surfaces",
    "prepare_surface",
    "surfaces_equivalent",
    "make_spacegroup_analyzer",
    "build_slab",
    "build_terminations",
    "tag_surface_atoms",
    "enumerate_symmetrically_distinct_millers",
    # Flake·particle·assembly (2026-12-04). Low-level helpers are imported directly within each
    # module.
    "AssemblyConfig",
    "AssemblyKind",
    "Circle",
    "Flake",
    "FlakeConfig",
    "FlakeShape",
    "Heterostructure",
    "Hexagon",
    "Particle",
    "ParticleConfig",
    "Placement",
    "Polygon",
    "Polyhedron",
    "Rectangle",
    "ShapeAssessment",
    "Sphere",
    "Square",
    "Triangle",
    "add_on_flake_to_slab",
    "add_on_particle_to_slab",
    "add_on_slab_to_slab",
    "assess_flake_shapes",
    "build_flake",
    "build_particle",
    "place_on_slab",
    "rotate_overlayer",
    "size_substrate",
    "slice_slab_unit",
    "substitute_random",
    "wulff_polyhedron",
]
