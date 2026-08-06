"""사람이 읽을 수 있는 Calculation과 Run ID를 조립한다."""

from __future__ import annotations

import re

from arcas.simulations.profiles import CalculationTask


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
    if not isinstance(run_number, int) or isinstance(run_number, bool) or run_number < 1:
        raise ValueError("run_number must be a positive integer")
    return f"{calculation_id}__r{run_number:02d}"

