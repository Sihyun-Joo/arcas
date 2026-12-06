"""구조 객체와 결정론적 구조 변환.

모듈 책임과 의존 방향
--------------------
```text
structure_config.py      모든 *Config dataclass. 같은 패키지를 import 하지 않는 leaf
   ↑
base / structure_identifiers / symmetry / canonicalize / structure_validation / tagging / equivalence
formula_units / inplane_frames / coincidence / flake_shapes / particle_shapes   도우미·모양(구조 객체를 모름)
   ↑
bulk → oriented_bulk → slab_unit → slab          구조 객체
flake / particle / heterostructure                유한·조립 구조 객체
   ↑
orientation / terminations / builders / transforms / slicing     변환 로직
flake_builder / particle_builder / assembly / substitution / shape_assessment
```

flake·입자·조립 사용법은 ``docs/architecture/FLAKE_PARTICLE_ASSEMBLY.md``.

- `canonicalize.py` — 좌표계 정준화 (회전, c 원점 선택)
- `structure_validation.py` — 구조 계약 검사 (흡착 전용은 `adsorption.adsorption_validation`)
- `equivalence.py` — 두 표면 구조가 물리적으로 같은가 판정 (`surfaces_equivalent`)
- `builders.py` — 반복 횟수 계산과 Slab 생성 (**전진**)
- `transforms.py` — 역변환과 왕복 검증 (`equivalence`에 판정을 위임)

facade 패턴 — 구조 객체 메서드와 변환 함수는 한 쌍이다
----------------------------------------------------
구조 객체는 짧은 편의 메서드를 제공하고, 실제 로직은 변환 모듈에 한 곳만 둔다.

| 편의 메서드 (얇음) | 실제 로직 (두꺼움) |
|---|---|
| `Bulk.orient()` | `orientation.build_oriented_bulk()` |
| `OrientedBulk.build_terminations()` | `terminations.build_terminations()` |
| `SlabUnit.build_slab()` | `builders.build_slab()` |
| `SlabUnit.build_flake()` | `flake_builder.build_flake()` |

메서드는 지연 import로 변환 함수를 부르고, 변환 모듈은 구조 객체를 top-level로 import한다.
top-level만 보면 순환이 아니므로 실행에 문제가 없다. 이 네 쌍은
`tests/unit/structures/test_layering.py`의 `ALLOWED_FACADE_PAIRS`에 등록되어 있으며, 새로운
양방향 import가 생기면 그 테스트가 깨진다.

**로직을 고칠 때는 항상 오른쪽(변환 모듈)을 고친다.** 왼쪽 메서드는 인자를 넘기기만 한다.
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
    # flake·입자·조립 (2026-12-04). 저수준 도우미는 각 모듈에서 직접 import한다.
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
