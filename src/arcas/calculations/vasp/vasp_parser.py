"""Static VASP 출력에서 E0/F와 마지막 전체 force를 streaming으로 읽는다."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from arcas.calculations.vasp.vasp_results import VaspSinglePointResult


_OSZICAR_F = re.compile(r"\bF=\s*([-+0-9.Ee]+)")
_OSZICAR_E0 = re.compile(r"\bE0=\s*([-+0-9.Ee]+)")
_FORCE_ROW = re.compile(
    r"^\s*[-+0-9.Ee]+\s+[-+0-9.Ee]+\s+[-+0-9.Ee]+\s+"
    r"([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s+([-+0-9.Ee]+)\s*$"
)
_VASP_VERSION = re.compile(r"\bvasp\.([0-9][^\s]*)", re.IGNORECASE)
_ITERATION = re.compile(r"\bIteration\s+\d+\s*\(\s*\d+\s*\)", re.IGNORECASE)
_MAXIMUM_MEMORY_KB = re.compile(
    r"Maximum memory used\s*\(kb\)\s*:\s*([-+0-9.Ee]+)", re.IGNORECASE
)
_MPI_RANK0_MEMORY_KB = re.compile(
    r"total amount of memory used by VASP MPI-rank0\s+([-+0-9.Ee]+)\.?\s*kBytes",
    re.IGNORECASE,
)


def _parse_final_oszicar(path: Path) -> tuple[float, float]:
    """OSZICAR의 마지막 ionic summary에서 ``(F, E0)``를 읽는다."""

    if not path.is_file():
        raise FileNotFoundError(path)
    final: tuple[float, float] | None = None
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            free_match = _OSZICAR_F.search(line)
            e0_match = _OSZICAR_E0.search(line)
            if free_match and e0_match:
                final = float(free_match.group(1)), float(e0_match.group(1))
    if final is None or not np.isfinite(final).all():
        raise ValueError("OSZICAR has no finite final F/E0 summary")
    return final


def _parse_outcar(
    path: Path,
    expected_natoms: int,
) -> tuple[
    tuple[tuple[float, float, float], ...],
    int,
    bool,
    bool,
    str,
    float | None,
    float | None,
]:
    """OUTCAR를 한 번 streaming해 마지막 force와 수렴/종료 근거를 읽는다."""

    if not path.is_file():
        raise FileNotFoundError(path)
    last_force_block: tuple[tuple[float, float, float], ...] | None = None
    current: list[tuple[float, float, float]] | None = None
    last_electronic_converged: bool | None = None
    electronic_step_count = 0
    convergence_message_count = 0
    normal_termination = False
    version: str | None = None
    maximum_memory_kB: float | None = None
    mpi_rank0_memory_kB: float | None = None

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            lower = line.lower()
            maximum_memory_match = _MAXIMUM_MEMORY_KB.search(line)
            if maximum_memory_match:
                maximum_memory_kB = float(maximum_memory_match.group(1))
            mpi_rank0_memory_match = _MPI_RANK0_MEMORY_KB.search(line)
            if mpi_rank0_memory_match:
                mpi_rank0_memory_kB = float(mpi_rank0_memory_match.group(1))
            if version is None:
                match = _VASP_VERSION.search(line)
                if match:
                    version = f"vasp.{match.group(1)}"
            if "aborting loop" in lower:
                if "ediff was not reached" in lower:
                    last_electronic_converged = False
                    convergence_message_count += 1
                elif "ediff is reached" in lower:
                    last_electronic_converged = True
                    convergence_message_count += 1
            if _ITERATION.search(line):
                electronic_step_count += 1
            if "general timing and accounting informations for this job" in lower:
                normal_termination = True
            if "total-force" in lower and "(ev/angst)" in lower:
                current = []
                continue
            if current is None:
                continue
            match = _FORCE_ROW.match(line)
            if match:
                current.append(tuple(float(match.group(index)) for index in (1, 2, 3)))
                if len(current) == expected_natoms:
                    last_force_block = tuple(current)
                    current = None
                continue
            # Header separator와 force row 앞의 공백은 건너뜁니다. 데이터가 시작된 뒤
            # 예상 원자 수 전에 다른 문장이 나오면 해당 불완전 block은 버립니다.
            if current and line.strip() and set(line.strip()) != {"-"}:
                current = None

    if last_force_block is None:
        raise ValueError("OUTCAR has no complete TOTAL-FORCE block")
    force_array = np.asarray(last_force_block, dtype=float)
    if force_array.shape != (expected_natoms, 3) or not np.isfinite(force_array).all():
        raise ValueError(
            "OUTCAR final force block has wrong shape or non-finite values: "
            f"expected={(expected_natoms, 3)}, actual={force_array.shape}"
        )
    return (
        last_force_block,
        electronic_step_count or convergence_message_count,
        last_electronic_converged is True,
        normal_termination,
        version or "unknown",
        maximum_memory_kB,
        mpi_rank0_memory_kB,
    )


def parse_vasp_single_point(
    calculation_directory: str | Path,
    *,
    expected_natoms: int,
) -> VaspSinglePointResult:
    """완료된 static VASP directory를 엄격하게 해석한다.

    입력값
    ------
    calculation_directory
        OSZICAR와 OUTCAR가 있는 task directory.
    expected_natoms
        POSCAR에 쓴 원자 수. 마지막 force block 행 수 검증에 사용합니다.

    기능
    ----
    OSZICAR 마지막 ``F``와 ``E0``, OUTCAR 마지막 전체 force vector, EDIFF 도달의
    positive evidence, 정상 종료 marker와 VASP version을 읽습니다. 큰 OUTCAR를 통째로
    메모리에 올리지 않습니다.

    반환값
    ------
    force가 POSCAR 순서로 들어 있는 :class:`VaspSinglePointResult`.

    오류
    ----
    E0/F/force가 없거나 미수렴, 비정상 종료, NaN/inf이면 성공 결과를 만들지 않습니다.

    주의
    ----
    force의 ARCAS 원자 순서 복원은 input mapping을 가진 worker의 책임입니다.
    """

    if not isinstance(expected_natoms, int) or isinstance(expected_natoms, bool) or expected_natoms < 1:
        raise ValueError("expected_natoms must be a positive integer")
    directory = Path(calculation_directory).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    free_energy, e0_energy = _parse_final_oszicar(directory / "OSZICAR")
    (
        forces,
        step_count,
        converged,
        normal,
        version,
        maximum_memory_kB,
        mpi_rank0_memory_kB,
    ) = _parse_outcar(
        directory / "OUTCAR",
        expected_natoms,
    )
    if not normal:
        raise ValueError("VASP OUTCAR has no normal termination marker")
    if not converged:
        raise ValueError("VASP final electronic step did not reach EDIFF")
    return VaspSinglePointResult(
        e0_energy_eV=e0_energy,
        free_energy_eV=free_energy,
        e0_minus_free_energy_eV=e0_energy - free_energy,
        forces_poscar_order_eV_A=forces,
        electronic_step_count=step_count,
        electronic_converged=True,
        normal_termination=True,
        vasp_version=version,
        outcar_maximum_memory_kB=maximum_memory_kB,
        vasp_mpi_rank0_memory_kB=mpi_rank0_memory_kB,
    )
