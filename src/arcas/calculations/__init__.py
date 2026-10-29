"""계산 방법 선택부터 실행·결과까지를 담는 공개 API.

이 패키지는 **"어떤 방법으로, 어떻게 계산하는가"** 하나만 담당한다.

```text
registry.py                 어떤 method 인가 (oc20 / oc20-d3 / mpa)
sevennet.py                 그 method 를 실제 모델로 여는 adapter
batch_profiles.py           GPU 메모리에 맞춘 batch 분할 정책
calculation_identifiers.py  계산 종류·용도와 사람이 읽는 ID
calculation_results.py      single-point / relaxation 결과와 trajectory
execution.py                세 가지 실행기
calculation_config.py       위 전부의 YAML 설정
```

왜 ``calculators`` 가 아니라 ``calculations`` 인가
------------------------------------------------
ASE 에서 *calculator* 는 ``atoms.calc`` 에 붙는 퍼텐셜 객체만을 뜻하는 좁은 용어다. 이
패키지는 그 위에 batch 분할, OOM 복구, BFGS relaxation, trajectory 기록까지 얹는다. 도메인
어휘도 이미 ``CalculationMethod`` / ``CalculationPurpose`` / ``CalculationTask`` /
``CalculationExecutor`` 로 "calculation" 을 쓰고 있어 이름을 그쪽에 맞췄다.

``arcas.storage.calculation_repository`` 와 짝을 이룬다 — 여기서 계산하고 거기에 저장한다.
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
