"""계산의 신원 — 무슨 종류의 계산을 무슨 용도로 했는지, 그리고 그 ID.

``CalculationTask``(무엇을 실행했나)와 ``CalculationPurpose``(무엇을 위해)는 패키지 전체가
쓰는 기본 어휘이며 ID 를 만드는 재료이기도 하다. 그래서 batch 설정이 아니라 여기에 둔다.
"""

from __future__ import annotations

import re
from enum import Enum


class CalculationTask(str, Enum):
    """ARCAS 기본 계산 실행기의 전체 이름."""

    SINGLE_POINT_WITHOUT_FORCES = "single_point_without_forces"
    SINGLE_POINT_WITH_FORCES = "single_point_with_forces"
    RELAXATION = "relaxation"
    NUDGED_ELASTIC_BAND = "nudged_elastic_band"


class CalculationPurpose(str, Enum):
    """계산값을 사용할 물리적 용도. Wulff는 gamma 결과의 후속 분석이다."""

    BULK_REFERENCE = "bulk_reference"
    GAMMA = "gamma"
    ADSORPTION = "adsorption"
    REACTION_PATH = "reaction_path"


_FIELD = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate_field(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not _FIELD.fullmatch(value):
        raise ValueError(
            f"{name} must start with a letter/number and contain only "
            f"letters, numbers, '.', '_' or '-': {value!r}"
        )
    return value


def make_calculation_id(
    structure_id: str,
    task: CalculationTask | str,
    case_id: str,
    method_id: str,
    protocol_id: str,
) -> str:
    """다섯 의미 필드를 ``__``로 연결한 calculation ID를 반환한다.

    문자열을 DB의 유일한 정보원으로 사용하지는 않습니다. 저장 계층은 다섯 필드를
    별도 column으로도 보존해야 합니다.
    """

    parts = (
        _validate_field("structure_id", structure_id),
        CalculationTask(task).value,
        _validate_field("case_id", case_id),
        _validate_field("method_id", method_id),
        _validate_field("protocol_id", protocol_id),
    )
    return "__".join(parts)


def make_run_id(calculation_id: str, run_number: int) -> str:
    """중앙 registry가 할당한 1-based 시도 번호를 ``__r01``로 붙인다."""

    if not isinstance(calculation_id, str) or not calculation_id:
        raise ValueError("calculation_id cannot be empty")
    if (
        not isinstance(run_number, int)
        or isinstance(run_number, bool)
        or run_number < 1
    ):
        raise ValueError("run_number must be a positive integer")
    return f"{calculation_id}__r{run_number:02d}"
