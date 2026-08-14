"""VASP 모듈 경계를 건너는 immutable 결과 record."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VaspInputRecord:
    """한 task에 실제로 쓴 입력과 원자 순서 복원 정보.

    입력값/기능
    -----------
    POSCAR 정렬 방향, comparison cell basis 교환, 네 입력 파일 hash와 POTCAR component
    신원을 보존합니다. 계산은 수행하지 않는 전달 record입니다.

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
