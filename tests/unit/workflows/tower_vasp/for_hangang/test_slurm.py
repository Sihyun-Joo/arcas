"""한강 Slurm adapter: JSON 조회 정규화, sbatch/ssh 제출, 종료 검증, script rendering을 고정한다.

fixture JSON은 2026-11-02 한강(Slurm 26.05.1)에서 캡처한 ``squeue --json``/``sacct --json``의
구조를 최소로 줄인 것이다 (``07_tests/01_slurm_fixtures``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import arcas.workflows.tower_vasp.for_hangang.slurm as hangang_slurm
from arcas.config.loader import default_config_path
from arcas.workflows.tower_vasp.configuration import HpcConfig
from arcas.workflows.tower_vasp.for_hangang.slurm import (
    SlurmScheduler,
    job_dead,
    normalize_slurm_job,
    query_slurm_jobs,
    remaining_vasp_steps,
    submit_slurm_job,
    write_controller_sbatch_script,
    write_worker_sbatch_script,
)


def _executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o700)
    return path


def _squeue_document(*jobs: dict) -> str:
    return json.dumps(
        {
            "meta": {"slurm": {"release": "26.05.1"}},
            "errors": [],
            "warnings": [],
            "jobs": list(jobs),
        }
    )


def _exit_code(number: int = 0) -> dict:
    return {
        "status": ["SUCCESS"],
        "return_code": {"set": True, "infinite": False, "number": number},
        "signal": {"id": {"set": False, "infinite": False, "number": 0}, "name": ""},
    }


@pytest.mark.parametrize(
    "state,expected",
    [
        (["PENDING"], "QUEUED"),
        (["CONFIGURING"], "QUEUED"),
        (["RUNNING"], "RUNNING"),
        (["COMPLETING"], "RUNNING"),
        (["SUSPENDED"], "HELD"),
        (["COMPLETED"], "FINISHED"),
        (["CANCELLED"], "FINISHED"),
        (["TIMEOUT"], "FINISHED"),
        (["NODE_FAIL"], "FINISHED"),
        (["MYSTERY"], "UNKNOWN"),
        ("RUNNING", "RUNNING"),
    ],
)
def test_squeue_states_normalize_to_shared_states(state, expected) -> None:
    record = normalize_slurm_job(
        {
            "job_id": 1201853,
            "name": "vtst_cpu_std",
            "partition": "5thEx_cpu",
            "job_state": state,
            "user_name": "r939a05",
            "exit_code": _exit_code(0),
        }
    )
    assert record["state"] == expected
    assert record["job_id"] == "1201853" and record["queue"] == "5thEx_cpu"
    assert record["user"] == "r939a05" and record["name"] == "vtst_cpu_std"
    assert (record["exit_status"] == 0) is (expected == "FINISHED")


def test_squeue_json_query_filters_by_user_argument(tmp_path) -> None:
    """``squeue -u <user> --json``을 호출하고 jobs 목록을 정규화한다."""

    squeue = _executable(
        tmp_path / "squeue",
        'echo "$@" > "$0.args"\n'
        f"cat <<'EOF'\n{_squeue_document({'job_id': 7, 'name': 'w', 'partition': '5thEx', 'job_state': ['PENDING'], 'user_name': 'me'})}\nEOF\n",
    )
    jobs = query_slurm_jobs(squeue, user="me")
    assert [job["state"] for job in jobs] == ["QUEUED"]
    assert (tmp_path / "squeue.args").read_text().split() == ["-u", "me", "--json"]


def test_squeue_failure_is_not_an_empty_queue(tmp_path) -> None:
    failing = _executable(tmp_path / "squeue", "echo boom >&2\nexit 1\n")
    with pytest.raises(RuntimeError, match="squeue failed"):
        query_slurm_jobs(failing, user="me")


def test_sbatch_parsable_output_is_parsed_from_the_script_directory(tmp_path) -> None:
    """stdout의 ``<jobid>`` 또는 ``<jobid>;<cluster>``만 받고 cwd는 script 디렉터리다."""

    launchers = tmp_path / "launchers"
    launchers.mkdir()
    script = launchers / "worker-00001.pbs"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    sbatch = _executable(
        tmp_path / "sbatch",
        'pwd > "$0.cwd"\necho "sbatch: Without --exclusive, this job is limited to one node." >&2\n'
        "echo 1201850\\;hangang\n",
    )
    assert submit_slurm_job(sbatch, script) == "1201850"
    assert Path((tmp_path / "sbatch.cwd").read_text().strip()).resolve() == launchers
    silent = _executable(tmp_path / "silent", "echo 'no id here'\n")
    with pytest.raises(RuntimeError, match="no job ID"):
        submit_slurm_job(silent, script)
    failing = _executable(tmp_path / "failing", "echo denied >&2\nexit 2\n")
    with pytest.raises(RuntimeError, match="sbatch failed"):
        submit_slurm_job(failing, script)


def test_submission_drops_parent_allocation_variables(tmp_path, monkeypatch) -> None:
    """controller allocation의 SLURM_* 변수는 worker job으로 새어 들어가지 않는다 (pilot v4 OOM)."""

    from arcas.workflows.tower_vasp.for_hangang.slurm import submission_environment

    monkeypatch.setenv("SLURM_JOB_ID", "1202585")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2974")
    monkeypatch.setenv("SBATCH_EXPORT", "ALL")
    monkeypatch.setenv("VASP_GPU_STD", "/opt/vasp_std")
    cleaned = submission_environment(os.environ)
    assert "SLURM_JOB_ID" not in cleaned and "SLURM_MEM_PER_CPU" not in cleaned
    assert "SBATCH_EXPORT" not in cleaned and cleaned["VASP_GPU_STD"] == "/opt/vasp_std"
    launchers = tmp_path / "launchers"
    launchers.mkdir()
    script = launchers / "worker-00001.pbs"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    sbatch = _executable(
        tmp_path / "sbatch",
        'env | grep -c "^SLURM_\|^SBATCH_" > "$0.count" || true\necho 7\n',
    )
    assert submit_slurm_job(sbatch, script) == "7"
    assert (tmp_path / "sbatch.count").read_text().strip() == "0"


def test_local_sbatch_failure_is_a_rejection_but_ssh_failure_is_not(tmp_path):
    """로컬 sbatch 비정상 종료는 job이 없다는 뜻(SubmissionRejected). ssh 경유 실패는 응답 유실로 둔다."""
    from arcas.workflows.tower_vasp.engine.scheduler import SubmissionRejected

    script = tmp_path / "job.sh"
    script.write_text("#!/bin/sh\n")
    failing = tmp_path / "sbatch"
    failing.write_text(
        "#!/bin/sh\necho 'sbatch: error: MaxSubmitJobsPerUser' >&2\nexit 1\n"
    )
    failing.chmod(0o755)
    with pytest.raises(SubmissionRejected, match="MaxSubmitJobsPerUser"):
        submit_slurm_job(failing, script)
    failing_ssh = tmp_path / "ssh"
    failing_ssh.write_text("#!/bin/sh\nexit 255\n")
    failing_ssh.chmod(0o755)
    with pytest.raises(RuntimeError) as error:
        submit_slurm_job(
            failing, script, submit_host="login", ssh_executable=failing_ssh
        )
    assert not isinstance(error.value, SubmissionRejected)


def test_submit_host_uses_batch_mode_ssh_with_a_cd_to_the_script_directory(
    tmp_path,
) -> None:
    """submit_host가 있으면 ssh BatchMode로 그 호스트에서 cd && sbatch를 실행한다."""

    launchers = tmp_path / "launchers"
    launchers.mkdir()
    script = launchers / "controller-00001.pbs"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    ssh = _executable(tmp_path / "ssh", 'echo "$@" > "$0.args"\necho 42\n')
    job_id = submit_slurm_job(
        "/usr/bin/sbatch", script, submit_host="glogin01", ssh_executable=ssh
    )
    assert job_id == "42"
    arguments = (tmp_path / "ssh.args").read_text()
    assert arguments.startswith("-o BatchMode=yes -o ConnectTimeout=30 glogin01 ")
    assert f"cd {launchers} && /usr/bin/sbatch --parsable {script}" in arguments


def test_sacct_terminal_record_and_cleanup_scope_gate_verified_death(tmp_path) -> None:
    def sacct_with(state: str) -> Path:
        document = {
            "meta": {},
            "errors": [],
            "warnings": [],
            "jobs": [
                {
                    "job_id": 1201878,
                    "name": "hop3_child_gpu",
                    "partition": "5thEx",
                    "state": {"current": [state], "reason": "None"},
                    "exit_code": _exit_code(0),
                    "nodes": "node1780",
                    "user": "r939a05",
                }
            ],
        }
        return _executable(
            tmp_path / f"sacct_{state.split()[0]}",
            f"cat <<'EOF'\n{json.dumps(document)}\nEOF\n",
        )

    completed = sacct_with("COMPLETED")
    observed = job_dead(completed, "1201878")
    assert observed["terminal"] and not observed["verified_dead"]
    assert observed["scheduler_record"]["state"] == "COMPLETED"
    assert not job_dead(sacct_with("RUNNING"), "1201878")["terminal"]
    cancelled = job_dead(sacct_with("CANCELLED by 200136805"), "1201878")
    assert cancelled["terminal"]
    proof = {
        "scheduler_job_id": "1201878",
        "ranks_gone": True,
        "scope": "slurm_allocation",
    }
    assert job_dead(completed, "1201878", cleanup=proof)["verified_dead"]
    assert not job_dead(
        completed, "1201878", cleanup={**proof, "scope": "pbs_allocation"}
    )["verified_dead"]
    assert not job_dead(completed, "9999", cleanup=proof)["verified_dead"]
    assert (
        job_dead(_executable(tmp_path / "missing", "exit 1\n"), "1201878")["reason"]
        == "scheduler_history_unknown"
    )
    assert not job_dead(completed, "1201878", cleanup=proof, role="controller")[
        "verified_dead"
    ]
    # proctrack/cgroup이 pin돼 있으면 종료 record 자체가 rank 소멸 근거다 (scancel된 worker 회수).
    by_cgroup = job_dead(completed, "1201878", proctrack_type="proctrack/cgroup")
    assert (
        by_cgroup["verified_dead"]
        and by_cgroup["cleanup"]["scope"] == "slurm_allocation"
    )
    assert by_cgroup["reason"] == "verified_allocation_shutdown_by_cgroup_proctrack"
    assert (
        job_dead(
            completed, "1201878", proctrack_type="proctrack/cgroup", role="controller"
        )["cleanup"]["scope"]
        == "controller"
    )
    assert not job_dead(completed, "1201878", proctrack_type="proctrack/linuxproc")[
        "verified_dead"
    ]
    assert not job_dead(
        sacct_with("RUNNING"), "1201878", proctrack_type="proctrack/cgroup"
    )["verified_dead"]


def test_preflight_snapshot_pins_the_proctrack_type(tmp_path) -> None:
    from types import SimpleNamespace

    scontrol = _executable(
        tmp_path / "scontrol",
        "printf 'KillWait                = 30 sec\nProctrackType           = proctrack/cgroup\n'\n",
    )
    hpc = SimpleNamespace(scheduler={"slurm": {"proctrack_type": "proctrack/cgroup"}})
    assert SlurmScheduler().preflight_snapshot(hpc, {"scontrol": str(scontrol)}) == {
        "proctrack_type": "proctrack/cgroup"
    }
    other = SimpleNamespace(
        scheduler={"slurm": {"proctrack_type": "proctrack/linuxproc"}}
    )
    with pytest.raises(RuntimeError, match="ProctrackType"):
        SlurmScheduler().preflight_snapshot(other, {"scontrol": str(scontrol)})


def test_remaining_vasp_steps_ignores_housekeeping_steps(tmp_path) -> None:
    squeue = _executable(
        tmp_path / "squeue", "printf '1201878.batch\\n1201878.extern\\n'\n"
    )
    assert remaining_vasp_steps(squeue, "1201878") == ()
    busy = _executable(
        tmp_path / "busy", "printf '1201878.batch\\n1201878.extern\\n1201878.0\\n'\n"
    )
    assert remaining_vasp_steps(busy, "1201878") == ("1201878.0",)
    assert remaining_vasp_steps(tmp_path / "absent", "1201878") is None


def test_mpi_cleanup_check_only_proves_when_no_vasp_step_remains(tmp_path) -> None:
    idle = _executable(tmp_path / "idle", "printf '1.batch\\n1.extern\\n'\n")
    busy = _executable(tmp_path / "busy", "printf '1.batch\\n1.0\\n'\n")
    adapter = SlurmScheduler()
    proof = adapter.mpi_cleanup_check(
        {"squeue_executable": str(idle)}, {"scheduler_job_id": "1"}
    )
    assert proof is not None and proof["scope"] == "slurm_allocation"
    assert proof["ranks_gone"] is True and proof["evidence"]["remaining_steps"] == []
    assert (
        adapter.mpi_cleanup_check(
            {"squeue_executable": str(busy)}, {"scheduler_job_id": "1"}
        )
        is None
    )
    assert (
        adapter.mpi_cleanup_check(
            {"squeue_executable": str(idle)}, {"scheduler_job_id": "local-unset"}
        )
        is None
    )


def test_sbatch_renderers_translate_schema7_queue_keys(tmp_path) -> None:
    """schema 7 키가 #SBATCH directive로 옮겨지고 prelude·export·entrypoint가 들어간다."""

    hpc = HpcConfig.from_yaml(
        default_config_path("workflows/tower_vasp/hangang_slurm_neb.yaml")
    )
    queue = hpc.queues["5thEx"]
    runtime = hpc.queue_runtime("5thEx")
    common = {
        "comment": "field=mse;appl=vasp",
        "core_dump_limit_blocks": 0,
        "python_executable": str(runtime["python_executable"]),
        "arcas_source_directory": tmp_path / "source directory",
        "runtime_snapshot_path": tmp_path / "runtime snapshot.yaml",
        "hpc_config_path": tmp_path / "hpc.yaml",
        "config_root": tmp_path / "configs",
        "campaign_directory": tmp_path / "campaign",
        "walltime_seconds": 100,
    }
    worker = write_worker_sbatch_script(
        tmp_path / "worker.pbs",
        job_name="worker",
        queue_name="5thEx",
        queue=queue,
        shell_prelude=runtime["shell_prelude"],
        worker_id="worker-1",
        **common,
    ).read_text()
    controller = write_controller_sbatch_script(
        tmp_path / "controller.pbs",
        job_name="controller",
        queue_name="5thEx_cpu",
        controller_resources=hpc.controller,
        shell_prelude=hpc.queue_runtime("5thEx_cpu")["shell_prelude"],
        **common,
    ).read_text()

    for line in (
        "#SBATCH --partition=5thEx",
        "#SBATCH --nodes=2",
        "#SBATCH --ntasks-per-node=4",
        "#SBATCH --cpus-per-task=72",
        "#SBATCH --gres=gpu:4",
        "#SBATCH --exclusive",
        "#SBATCH --time=24:00:00",
        "#SBATCH --comment='field=mse;appl=vasp'",
        "source /appsdata/r939a05/apps/vasp-6.5.1/env.sh",
        "export OMP_NUM_THREADS=16",
        "export ARCAS_TOWER_VASP_QUEUE_NAME=5thEx",
        "export ARCAS_TOWER_VASP_ARCHITECTURE=aarch64",
        "export ARCAS_TOWER_VASP_NODES=2",
        "export ARCAS_TOWER_VASP_RANKS_PER_NODE=4",
        "export ARCAS_TOWER_VASP_CPUS_PER_RANK=72",
        "export ARCAS_TOWER_VASP_MPI_RANKS=8",
        "export PYTHONDONTWRITEBYTECODE=1",
        "arcas.workflows.tower_vasp.entrypoint _worker",
    ):
        assert line in worker, line
    assert "--gres" not in controller and "--exclusive" not in controller
    assert (
        "#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=1\n#SBATCH --cpus-per-task=1"
        in controller
    )
    assert "export OMP_NUM_THREADS=1" in controller
    assert "ARCAS_TOWER_VASP_CONTROLLER_AUTOMATIC_RESTART_COUNT=0" in controller
    assert "'" in worker  # 공백이 있는 source 경로가 quote됩니다.


def test_shared_gpu_allocation_only_states_tasks_per_node(tmp_path) -> None:
    """non-exclusive GPU job은 --nodes/--cpus-per-task 없이 --ntasks-per-node와 --gres만 적는다."""

    controller = write_controller_sbatch_script(
        tmp_path / "controller.pbs",
        job_name="controller",
        queue_name="5thEx",
        comment="field=mse;appl=vasp",
        core_dump_limit_blocks=0,
        controller_resources={
            "nodes": 1,
            "cpus_per_node": 288,
            "ranks_per_node": 1,
            "cpus_per_rank": 1,
            "threads_per_rank": 1,
            "gres": "gpu:1",
            "exclusive": False,
            "placement": None,
            "walltime": "04:00:00",
        },
        shell_prelude=[],
        python_executable="/opt/python",
        arcas_source_directory=tmp_path / "source",
        runtime_snapshot_path=tmp_path / "snapshot.yaml",
        hpc_config_path=tmp_path / "hpc.yaml",
        config_root=tmp_path / "configs",
        campaign_directory=tmp_path / "campaign",
        walltime_seconds=100,
    ).read_text()
    assert "#SBATCH --ntasks-per-node=1" in controller
    assert "#SBATCH --gres=gpu:1" in controller
    assert "--nodes" not in controller and "--cpus-per-task" not in controller
    with pytest.raises(ValueError, match="single node"):
        write_controller_sbatch_script(
            tmp_path / "bad.pbs",
            job_name="controller",
            queue_name="5thEx",
            comment="c",
            core_dump_limit_blocks=0,
            controller_resources={
                "nodes": 2,
                "cpus_per_node": 288,
                "ranks_per_node": 1,
                "cpus_per_rank": 1,
                "threads_per_rank": 1,
                "gres": "gpu:1",
                "exclusive": False,
                "placement": None,
                "walltime": "04:00:00",
            },
            shell_prelude=[],
            python_executable="/opt/python",
            arcas_source_directory=tmp_path / "source",
            runtime_snapshot_path=tmp_path / "snapshot.yaml",
            hpc_config_path=tmp_path / "hpc.yaml",
            config_root=tmp_path / "configs",
            campaign_directory=tmp_path / "campaign",
            walltime_seconds=100,
        )


def test_slurm_adapter_reads_commands_from_the_runtime_snapshot(tmp_path) -> None:
    adapter = SlurmScheduler()
    assert adapter.kind == "slurm"
    assert adapter.required_commands() == (
        "sbatch",
        "squeue",
        "sacct",
        "scancel",
        "scontrol",
        "ssh",
    )
    squeue = _executable(
        tmp_path / "squeue", f"cat <<'EOF'\n{_squeue_document()}\nEOF\n"
    )
    assert adapter.query_jobs({"squeue_executable": str(squeue)}, user="me") == ()
    assert adapter.mpi_cleanup_scope() == "slurm_allocation"


def test_execution_provenance_outside_slurm_is_marked_and_inside_requires_exports(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    local = hangang_slurm.slurm_execution_provenance("w", 8)
    assert local["scheduler_job_id"] == "local-unset" and local["mpi_ranks"] == 8
    monkeypatch.setenv("SLURM_JOB_ID", "1201878")
    for name in ("ARCAS_TOWER_VASP_QUEUE_NAME", "ARCAS_TOWER_VASP_NODES"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="provenance environment is missing"):
        hangang_slurm.slurm_execution_provenance("w", 8)
    monkeypatch.setenv("ARCAS_TOWER_VASP_QUEUE_NAME", "5thEx")
    monkeypatch.setenv("ARCAS_TOWER_VASP_ARCHITECTURE", "aarch64")
    monkeypatch.setenv("ARCAS_TOWER_VASP_NODES", "2")
    monkeypatch.setenv("ARCAS_TOWER_VASP_RANKS_PER_NODE", "4")
    monkeypatch.setenv("ARCAS_TOWER_VASP_THREADS_PER_RANK", "16")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1830-1831]")
    scontrol = _executable(tmp_path / "scontrol", "printf 'node1830\\nnode1831\\n'\n")
    provenance = hangang_slurm.slurm_execution_provenance(
        "w", 8, scontrol_executable=scontrol
    )
    assert provenance["compute_node_names"] == ["node1830", "node1831"]
    assert provenance["node_count"] == 2 and provenance["ranks_per_node"] == 4
    assert (
        provenance["queue_name"] == "5thEx"
        and provenance["scheduler_job_id"] == "1201878"
    )
    with pytest.raises(ValueError, match="MPI rank count"):
        hangang_slurm.slurm_execution_provenance("w", 9, scontrol_executable=scontrol)
    assert os.environ["SLURM_JOB_ID"] == "1201878"
