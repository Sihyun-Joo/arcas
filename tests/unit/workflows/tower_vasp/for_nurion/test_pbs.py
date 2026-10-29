from __future__ import annotations

from pathlib import Path

from arcas.workflows.tower_vasp.for_nurion.controller import make_tower_vasp_job_name
from arcas.workflows.tower_vasp.for_nurion.pbs import (
    query_nurion_jobs,
    submit_nurion_job,
    write_controller_pbs_script,
    write_worker_pbs_script,
)


def _executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o700)
    return path


def test_qstat_full_parser_does_not_depend_on_table_columns(tmp_path) -> None:
    """qstat -f key/value와 continuation을 job mapping으로 읽고 user를 거른다."""

    qstat = _executable(
        tmp_path / "qstat",
        "cat <<'EOF'\n"
        "Job Id: 1.server\n"
        "    Job_Name = arcas_worker\n"
        "    Job_Owner = sihyun@host\n"
        "    job_state = R\n"
        "    queue = normal\n"
        "Job Id: 2.server\n"
        "    Job_Name = other\n"
        "    Job_Owner = another@host\n"
        "    job_state = Q\n"
        "    queue = debug\n"
        "EOF\n",
    )

    jobs = query_nurion_jobs(qstat, user="sihyun")
    assert jobs == (
        {
            "job_id": "1.server",
            "Job_Name": "arcas_worker",
            "Job_Owner": "sihyun@host",
            "job_state": "R",
            "queue": "normal",
        },
    )


def test_pbs_renderers_keep_controller_at_one_cpu_and_worker_at_queue_ranks(
    tmp_path,
) -> None:
    """controller/worker resource가 섞이지 않고 shell command가 token quoting된다."""

    queue = {
        "architecture": "knl",
        "select": 2,
        "ncpus": 68,
        "mpiprocs": 64,
        "ompthreads": 1,
        "walltime": "08:00:00",
        "placement": "scatter",
    }
    common = {
        "account": "vasp",
        "core_dump_limit_blocks": 0,
        "queue_name": "normal",
        "queue": queue,
        "module_loads": ["intel/19.1.2", "impi/19.1.2"],
        "python_executable": "/opt/python",
        "arcas_source_directory": tmp_path / "source directory",
        "runtime_snapshot_path": tmp_path / "runtime snapshot.yaml",
        "nurion_config_path": tmp_path / "nurion.yaml",
        "config_root": tmp_path / "configs",
        "campaign_directory": tmp_path / "campaign",
        "walltime_seconds": 100,
    }
    worker = write_worker_pbs_script(
        tmp_path / "worker.pbs",
        job_name="worker",
        worker_id="worker-1",
        **common,
    )
    controller = write_controller_pbs_script(
        tmp_path / "controller.pbs",
        job_name="controller",
        controller_resources={
            "select": 1,
            "ncpus": 1,
            "mpiprocs": 1,
            "ompthreads": 1,
            "placement": "scatter",
            "walltime": "06:00:00",
        },
        **common,
    )

    assert "select=2:ncpus=68:mpiprocs=64:ompthreads=1" in worker.read_text()
    assert "ARCAS_TOWER_VASP_MPI_RANKS=128" in worker.read_text()
    assert "select=1:ncpus=1:mpiprocs=1:ompthreads=1" in controller.read_text()
    assert "export PYTHONDONTWRITEBYTECODE=1" in worker.read_text()
    assert "export PYTHONDONTWRITEBYTECODE=1" in controller.read_text()
    assert "ulimit -c 0" in worker.read_text()
    assert "ARCAS_TOWER_VASP_RUNTIME_SNAPSHOT=" in worker.read_text()
    assert "ARCAS_TOWER_VASP_NURION_CONFIG=" in controller.read_text()
    assert "'" in worker.read_text()  # 공백이 있는 source 경로가 quote됩니다.


def test_qsub_returns_scheduler_job_id(tmp_path) -> None:
    """qsub stdout의 전체 job ID를 잘라내지 않고 보존한다."""

    qsub = _executable(tmp_path / "qsub", "echo 12345.server\n")
    script = tmp_path / "job.pbs"
    script.write_text("#!/bin/sh\n")
    assert submit_nurion_job(qsub, script) == "12345.server"


def test_short_pbs_names_keep_worker_and_controller_roles_distinct() -> None:
    """15자 제한에서도 두 role이 같은 잘린 prefix가 되지 않는다."""

    worker = make_tower_vasp_job_name("arcas_tv_worker", "campaign", 15)
    controller = make_tower_vasp_job_name("arcas_tv_ctrl", "campaign", 15)

    assert len(worker) <= 15 and len(controller) <= 15
    assert worker != controller
    assert "worker" in worker
    assert "ctrl" in controller


def test_native_job_death_requires_exact_history_and_allocation_cleanup(tmp_path):
    from arcas.workflows.tower_vasp.for_nurion.pbs import job_dead

    qstat = _executable(
        tmp_path / "qstat",
        "cat <<'EOF'\nJob Id: 123.server\n    job_state = F\n    Exit_status = 0\nEOF\n",
    )
    observed = job_dead(qstat, "123.server")
    assert observed["terminal"] and not observed["verified_dead"]
    assert not job_dead(
        qstat,
        "different.server",
        cleanup={
            "pbs_job_id": "123.server",
            "ranks_gone": True,
            "scope": "pbs_allocation",
        },
    )["verified_dead"]
    assert not job_dead(
        qstat,
        "123.server",
        cleanup={
            "pbs_job_id": "different.server",
            "ranks_gone": True,
            "scope": "pbs_allocation",
        },
    )["verified_dead"]
    assert not job_dead(
        qstat,
        "123.server",
        cleanup={
            "pbs_job_id": "123.server",
            "ranks_gone": True,
            "scope": "local_process_group",
        },
    )["verified_dead"]
    proof = job_dead(
        qstat,
        "123.server",
        cleanup={
            "pbs_job_id": "123.server",
            "ranks_gone": True,
            "scope": "pbs_allocation",
            "site_test": "verified",
        },
    )
    assert proof["verified_dead"] and proof["cleanup"]["site_test"] == "verified"


def test_missing_or_active_scheduler_job_never_proves_mpi_shutdown(tmp_path):
    from arcas.workflows.tower_vasp.for_nurion.pbs import job_dead

    missing = _executable(tmp_path / "missing", "exit 153\n")
    assert job_dead(missing, "123.server")["reason"] == "scheduler_history_unknown"
    active = _executable(
        tmp_path / "active",
        "cat <<'EOF'\nJob Id: 123.server\n    job_state = E\n    Exit_status = 0\nEOF\n",
    )
    assert not job_dead(
        active,
        "123.server",
        cleanup={
            "pbs_job_id": "123.server",
            "ranks_gone": True,
            "scope": "pbs_allocation",
        },
    )["verified_dead"]


def test_controller_shutdown_proof_cannot_release_a_worker_allocation(tmp_path):
    from arcas.workflows.tower_vasp.for_nurion.pbs import job_dead

    qstat = _executable(
        tmp_path / "qstat",
        "cat <<'EOF'\nJob Id: 123.server\n    job_state = F\n    Exit_status = 0\nEOF\n",
    )
    proof = {"pbs_job_id": "123.server", "ranks_gone": True, "scope": "controller"}
    assert not job_dead(qstat, "123.server", cleanup=proof)["verified_dead"]
    assert job_dead(qstat, "123.server", cleanup=proof, role="controller")[
        "verified_dead"
    ]
