"""Native band의 immutable 평가 결과. 장벽 산술은 properties가 소유한다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arcas.calculations.vasp.vasp_results import IonicFrame, VaspInputRecord


@dataclass(frozen=True, slots=True)
class BandInput:
    """공통 mapping과 각 이미지 POSCAR hash를 가진 입력 신원.

    입력값/기능/반환값
    ------------------
    한 번 정한 POSCAR 순서가 모든 이미지에 적용됐는지 저장 계층이 검증할 근거입니다.
    """

    record: VaspInputRecord
    image_hashes: tuple[str, ...]
    atom_ids: tuple[str, ...]
    consumed_steps: int
    remaining_steps: int
    incar: dict[str, Any]


@dataclass(frozen=True, slots=True)
class BandFrame:
    """같은 native ionic index에서 확정된 전 이미지 평가.

    주의
    ----
    양 끝은 별도 DFT endpoint task이며 moving 이미지의 동기 iteration과 구분합니다.
    """

    step: int
    images: tuple[IonicFrame, ...]
    endpoint_refs: tuple[str, str]


@dataclass(frozen=True, slots=True)
class StageResult:
    """stage 종료 사실과 공통 최종 frame; 성공 판정과는 분리한다."""

    frame: BandFrame
    numerical_converged: bool
    normal_termination: bool
    step_limit_reached: bool
    consumed_steps: int
    residual_eV_A: float | None
    climber_index: int | None
    evidence: tuple[str, ...]
    source_hashes: tuple[tuple[str, str], ...]
    frames: tuple[BandFrame, ...] = ()
    residual_history: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True, slots=True)
class BandCheck:
    """수치·기하 검증 결과. 반응 정체성은 adsorption 정책이 별도 판정한다."""

    valid: bool
    needs_force_validation: bool
    reasons: tuple[str, ...]
    peak_indices: tuple[int, ...]
    raw_peak_force_eV_A: float | None
    endpoint_forces_eV_A: tuple[float | None, float | None]
