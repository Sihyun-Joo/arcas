from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from arcas.calculations.vasp.vasp_parser import parse_vasp_single_point
from arcas.calculations.vasp.vasp_runner import run_vasp_single_point


def _write_static_output(directory, *, converged: bool = True) -> None:
    (directory / "OSZICAR").write_text(
        "  1 F= -.12300000E+01 E0= -.12000000E+01  d E =-.1E-04\n",
        encoding="utf-8",
    )
    convergence = (
        "aborting loop because EDIFF is reached"
        if converged
        else "aborting loop EDIFF was not reached (unconverged)"
    )
    (directory / "OUTCAR").write_text(
        "vasp.6.4.3 01Jan26\n"
        " Iteration    1(   1)\n"
        " Iteration    2(   2)\n"
        f"{convergence}\n"
        " TOTAL-FORCE (eV/Angst)\n"
        " -------------------------------------------------------------------\n"
        " 0.0 0.0 0.0  0.1 0.2 0.3\n"
        " 1.0 1.0 1.0 -0.4 0.5 -0.6\n"
        " -------------------------------------------------------------------\n"
        " General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )


def test_parser_preserves_e0_f_and_full_final_force(tmp_path) -> None:
    """모호한 energy/max-force 대신 E0/F와 전체 원자 force를 보존한다."""

    _write_static_output(tmp_path)
    result = parse_vasp_single_point(tmp_path, expected_natoms=2)

    assert result.e0_energy_eV == pytest.approx(-1.2)
    assert result.free_energy_eV == pytest.approx(-1.23)
    assert result.e0_minus_free_energy_eV == pytest.approx(0.03)
    np.testing.assert_allclose(
        result.forces_poscar_order_eV_A,
        [[0.1, 0.2, 0.3], [-0.4, 0.5, -0.6]],
    )
    assert result.vasp_version == "vasp.6.4.3"
    assert result.electronic_step_count == 2


def test_parser_rejects_nelm_hit_even_with_energy_and_force(tmp_path) -> None:
    """값이 그럴듯해도 EDIFF positive evidence가 없으면 성공으로 처리하지 않는다."""

    _write_static_output(tmp_path, converged=False)
    with pytest.raises(ValueError, match="did not reach EDIFF"):
        parse_vasp_single_point(tmp_path, expected_natoms=2)


def test_runner_uses_token_command_and_reports_process_files(tmp_path) -> None:
    """shell 문자열 없이 process를 실행하고 polling callback을 worker에 열어 둔다."""

    callbacks: list[int] = []
    result = run_vasp_single_point(
        [
            sys.executable,
            "-c",
            "import time; print('fake vasp'); time.sleep(0.04)",
        ],
        tmp_path,
        timeout_s=2.0,
        poll_interval_s=0.01,
        termination_grace_s=0.1,
        stdout_maximum_bytes=1024,
        stdout_head_bytes=128,
        stdout_tail_bytes=128,
        progress_callback=lambda: callbacks.append(1),
    )

    assert result.return_code == 0
    assert callbacks
    assert (tmp_path / "vasp.stdout").read_text().strip() == "fake vasp"
    assert result.walltime_s > 0


def test_runner_timeout_stops_process(tmp_path) -> None:
    """끝나지 않는 process를 무한 대기하지 않고 YAML timeout으로 중단한다."""

    with pytest.raises(TimeoutError, match="exceeded"):
        run_vasp_single_point(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            tmp_path,
            timeout_s=0.05,
            poll_interval_s=0.01,
            termination_grace_s=0.01,
            stdout_maximum_bytes=1024,
            stdout_head_bytes=128,
            stdout_tail_bytes=128,
        )


def test_runner_timeout_stops_mpi_child_process_group(tmp_path) -> None:
    """launcher timeout이 부모만 죽이고 계산 rank를 고아 process로 남기지 않는다."""

    marker = tmp_path / "orphan-child-finished"
    child_code = (
        "import pathlib,time; "
        "time.sleep(0.2); "
        f"pathlib.Path({str(marker)!r}).write_text('orphan')"
    )
    launcher_code = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        "time.sleep(5)"
    )
    with pytest.raises(TimeoutError):
        run_vasp_single_point(
            [sys.executable, "-c", launcher_code],
            tmp_path,
            timeout_s=0.05,
            poll_interval_s=0.01,
            termination_grace_s=0.01,
            stdout_maximum_bytes=1024,
            stdout_head_bytes=128,
            stdout_tail_bytes=128,
        )
    time.sleep(0.3)
    assert not marker.exists()


def test_runner_bounds_large_stdout_and_preserves_head_and_tail(tmp_path) -> None:
    """과도한 stdout도 계산을 막지 않고 설정한 앞·뒤 일부만 남긴다."""

    result = run_vasp_single_point(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('HEAD' + 'x' * 10000 + 'TAIL')",
        ],
        tmp_path,
        timeout_s=2.0,
        poll_interval_s=0.01,
        termination_grace_s=0.1,
        stdout_maximum_bytes=300,
        stdout_head_bytes=100,
        stdout_tail_bytes=100,
    )

    output = (tmp_path / "vasp.stdout").read_bytes()
    assert result.return_code == 0
    assert len(output) <= 300
    assert output.startswith(b"HEAD")
    assert output.endswith(b"TAIL")
    assert b"middle omitted" in output
