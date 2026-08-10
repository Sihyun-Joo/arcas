"""여러 구조를 같은 mobility 정책으로 relaxation하고 결과를 저장하는 범용 orchestration.

계층 규칙
--------
이 모듈은 "어떤 구조를 어떤 순서로 relaxation할 것인가"만 정한다. batch 크기, OOM 재시도,
BFGS 세부는 :mod:`arcas.calculations`가, 결과 해석은 :mod:`arcas.properties`와 각 도메인
workflow가 담당한다. 흡착이나 gamma 같은 용어를 여기에 넣지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.calculations import CalculationExecutor, RelaxationResult
from arcas.storage import CalculationRunRepository
from arcas.structures.base import AtomicStructure


@dataclass(frozen=True, slots=True)
class RelaxationBatchResult:
    """relaxation 묶음 하나의 결과와 실패 기록.

    실패한 구조를 조용히 빼지 않고 ``failures``에 남긴다. 한 구조의 실패가 나머지
    구조의 계산을 막지 않는다.
    """

    results: tuple[RelaxationResult, ...]
    failures: tuple[tuple[str, str], ...]

    @property
    def converged_count(self) -> int:
        """``fmax`` 기준을 통과한 구조 수를 반환한다."""

        return sum(1 for item in self.results if item.converged)


def relax_structures(
    structures: Sequence[AtomicStructure],
    *,
    executor: CalculationExecutor,
    purpose: str,
    case_ids: Sequence[str],
    run_numbers: Sequence[int | None],
    mobility: str | None = None,
    repository: CalculationRunRepository | None = None,
    part_name: str | None = None,
) -> RelaxationBatchResult:
    """구조 목록을 하나씩 relaxation하고 선택적으로 Parquet part에 저장한다.

    입력값
    ------
    structures
        relaxation할 ARCAS 구조 목록.
    executor
        실행 시작 시 한 번 만든 :class:`CalculationExecutor`. 함수 안에서 새로 만들지
        않으므로 model이 재사용된다.
    purpose
        ``bulk_reference``/``gamma``/``adsorption`` 중 하나.
    case_ids, run_numbers
        구조와 같은 길이의 case ID와 run 번호. run 번호는 중앙 registry가 미리 할당한다.
    mobility
        ``adsorbate_only`` 등 mobility 정책. ``None``이면 YAML 기본값을 쓴다.
    repository
        결과를 저장할 :class:`CalculationRunRepository`. ``None``이면 저장하지 않는다.
    part_name
        저장할 part 이름. ``repository``를 주면 반드시 함께 준다.

    반환값
    ------
    성공한 :class:`RelaxationResult` 목록과 ``(case_id, 오류 메시지)`` 실패 목록.
    """

    if len(case_ids) != len(structures) or len(run_numbers) != len(structures):
        raise ValueError("case_ids and run_numbers must match the structure count")
    if repository is not None and not part_name:
        raise ValueError("part_name is required when a repository is supplied")

    results: list[RelaxationResult] = []
    failures: list[tuple[str, str]] = []
    for structure, case_id, run_number in zip(structures, case_ids, run_numbers):
        try:
            results.append(
                executor.relaxation(
                    structure,
                    purpose=purpose,
                    mobility=mobility,
                    case_id=case_id,
                    run_number=run_number,
                )
            )
        except Exception as exc:  # 한 구조의 실패가 나머지를 막지 않게 기록한다.
            failures.append((str(case_id), f"{type(exc).__name__}: {exc}"))

    if repository is not None and results:
        repository.write_batch(
            str(part_name),
            results,
            method=executor.method,
            config=executor.config,
        )
    return RelaxationBatchResult(results=tuple(results), failures=tuple(failures))
