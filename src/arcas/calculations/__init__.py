"""A public API covering method selection, execution, and results.

This package handles only one aspect: "how and what method is used for calculation".

```text
registry.py                 Method selection (oc20 / oc20-d3 / mpa)
sevennet.py                 Adapter that loads the model for a method
batch_profiles.py           Batch sizes for the available GPU memory
calculation_identifiers.py  Calculation types, purposes and human-readable IDs
calculation_results.py      Single-point results, relaxations and trajectories
execution.py                Three calculation runners
calculation_config.py       YAML settings for these modules
```

Why the package is called ``calculations`` instead of ``calculators``
---------------------------------------------------------------------
In ASE, the term *calculator* refers narrowly to a potential object attached to ``atoms.calc``.
This package extends it with batch partitioning, OOM recovery, BFGS relaxation, and trajectory
recording. The domain vocabulary already uses ``CalculationMethod`` / ``CalculationPurpose`` /
``CalculationTask`` / ``CalculationExecutor`` to refer to "calculation", so the name has been
aligned with this terminology.

Pairs with ``arcas.storage.calculation_repository`` — where calculations are performed and
stored here.
"""

from arcas.calculations.batch_profiles import (
    BatchBucket,
    ExecutionBatchProfile,
    ExecutionBatchProfileRegistry,
)
from arcas.calculations.calculation_config import (
    CalculationConfig,
    ExecutionConfig,
    RelaxationConfig,
    SinglePointConfig,
)
from arcas.calculations.calculation_identifiers import (
    CalculationPurpose,
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.calculation_results import (
    RelaxationResult,
    RunStatus,
    SinglePointResult,
    TrajectoryFrame,
)
from arcas.calculations.execution import CalculationExecutor, resolve_mobility_mask
from arcas.calculations.registry import CalculationMethod, CalculationMethodRegistry
from arcas.calculations.sevennet import (
    ModelArtifact,
    SevenNetBackend,
    resolve_model_artifact,
)

__all__ = [
    "BatchBucket",
    "CalculationExecutor",
    "CalculationMethod",
    "CalculationMethodRegistry",
    "CalculationPurpose",
    "CalculationTask",
    "ExecutionBatchProfile",
    "ExecutionBatchProfileRegistry",
    "ExecutionConfig",
    "ModelArtifact",
    "RelaxationConfig",
    "RelaxationResult",
    "RunStatus",
    "SevenNetBackend",
    "CalculationConfig",
    "SinglePointConfig",
    "SinglePointResult",
    "TrajectoryFrame",
    "make_calculation_id",
    "make_run_id",
    "resolve_model_artifact",
    "resolve_mobility_mask",
]

from arcas.calculations.neb.configuration import NEBConfig, NEBStageConfig
from arcas.calculations.neb.results import NEBCheckpoint, NEBResult, NEBSnapshot

__all__ += ["NEBConfig", "NEBStageConfig", "NEBResult", "NEBSnapshot", "NEBCheckpoint"]
