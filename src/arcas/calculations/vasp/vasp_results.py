"""VASP 모듈 경계를 건너는 immutable 결과 record."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VaspInputRecord:
    """한 task에 실제로 쓴 입력과 원자 순서 복원 정보.

    입력값/기능
    -----------
    POSCAR 정렬 방향, comparison cell basis 교환, 네 입력 파일 hash, POTCAR component
    신원과 실제로 쓴 KPOINTS 사실(grid·centering·Γ-only 여부)을 보존합니다. 계산은
    수행하지 않는 전달 record이며, 실행 환경(어느 VASP 실행파일인지)은 알지 못합니다.

    반환값
    ------
    worker와 storage가 동일한 필드명을 사용하게 하는 immutable 객체입니다.
    """

    protocol_id: str
    poscar_to_arcas_atom_index: tuple[int, ...]
    arcas_to_poscar_atom_index: tuple[int, ...]
    source_to_comparison_cell_basis_permutation: tuple[int, int, int]
    atomic_numbers_vasp: tuple[int, ...]
    chemical_symbols_vasp: tuple[str, ...]
    potcar_component_symbols: tuple[str, ...]
    potcar_component_variants: tuple[str, ...]
    potcar_component_titles: tuple[str, ...]
    potcar_component_sha256: tuple[str, ...]
    # 구조가 정한 automatic KPOINTS의 실제 값. MPtrj 규칙은 셀 크기에 따라 grid가
    # 달라지므로 protocol이 아니라 task 단위 사실로 기록한다.
    kpoint_grid: tuple[int, int, int]
    kpoint_centering: str
    # Γ 한 점(1×1×1, shift 0)만 True. 실행 계층이 실수 파동함수 실행파일(vasp_gam)을
    # 고를 수 있는 유일한 근거이며, 3×3×3 Gamma-centered는 Γ-only가 아니다.
    is_gamma_only: bool
    poscar_sha256: str
    incar_sha256: str
    kpoints_sha256: str
    potcar_sha256: str


@dataclass(frozen=True, slots=True)
class VaspProcessResult:
    """VASP subprocess 한 번의 운영 결과.

    queue 상태가 아니라 process 종료 코드, 시간과 stdout/stderr 위치만 담습니다.
    """

    return_code: int
    started_at_utc: str
    finished_at_utc: str
    walltime_s: float
    stdout_path: str
    stderr_path: str


@dataclass(frozen=True, slots=True)
class VaspSinglePointResult:
    """OSZICAR/OUTCAR에서 읽은 static VASP 물리 결과.

    주 energy는 ``e0_energy_eV``이고 ``free_energy_eV``(OSZICAR F)는 audit용으로
    별도 보존합니다. force는 아직 POSCAR 순서이며 worker가 명시적 permutation으로
    ARCAS 순서로 되돌립니다.
    """

    e0_energy_eV: float
    free_energy_eV: float
    e0_minus_free_energy_eV: float
    forces_poscar_order_eV_A: tuple[tuple[float, float, float], ...]
    electronic_step_count: int
    electronic_converged: bool
    normal_termination: bool
    vasp_version: str
    outcar_maximum_memory_kB: float | None
    vasp_mpi_rank0_memory_kB: float | None


@dataclass(frozen=True, slots=True)
class IonicFrame:
    """같은 ionic 평가의 E/F/좌표와 SCF 근거를 묶는다.

    입력값/기능/반환값
    ------------------
    force_source는 검증되지 않은 NEB TOTAL-FORCE를 raw로 오인하지 않게 합니다.
    OUTCAR의 한 평가 안에서 읽은 좌표와 힘만 보존하며 CONTCAR는 섞지 않습니다.
    """

    step: int
    free_energy_eV: float
    e0_energy_eV: float
    positions: tuple[tuple[float, float, float], ...]
    forces: tuple[tuple[float, float, float], ...]
    electronic_converged: bool
    force_source: str
    outcar_sha256: str
    cell: tuple[tuple[float, float, float], ...] | None = None
    native_positions: tuple[tuple[float, float, float], ...] | None = None
