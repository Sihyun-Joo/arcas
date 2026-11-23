"""scheduler adapter 계약(정규화 상태, site 패키지 로딩)을 고정한다."""

from __future__ import annotations

import pytest

from arcas.workflows.tower_vasp.engine.scheduler import (
    ACTIVE_STATES,
    SchedulerAdapter,
    active_jobs,
    load_scheduler,
    make_job_record,
    scheduler_for,
)
from arcas.workflows.tower_vasp.for_nurion.pbs import PbsScheduler, normalize_pbs_job


def test_nurion_site_package_exports_a_pbs_adapter() -> None:
    """``site: nurion``은 PBS adapter를 얻고, 없는 site는 조용히 대체되지 않는다."""

    adapter = load_scheduler("nurion")
    assert isinstance(adapter, PbsScheduler)
    assert isinstance(adapter, SchedulerAdapter)
    assert adapter.kind == "pbs"
    assert adapter.required_commands() == ("qsub", "qstat", "qdel")
    with pytest.raises(ModuleNotFoundError):
        load_scheduler("no_such_site")
    with pytest.raises(ValueError, match="identifier"):
        load_scheduler("bad-site")


def test_scheduler_for_reads_the_root_config_site() -> None:
    from types import SimpleNamespace

    assert isinstance(
        scheduler_for(SimpleNamespace(hpc=SimpleNamespace(site="nurion"))),
        PbsScheduler,
    )


def test_job_record_rejects_unknown_state_and_active_filter_uses_queue() -> None:
    with pytest.raises(ValueError, match="normalized job state"):
        make_job_record(
            job_id="1",
            name="n",
            queue="q",
            user="u",
            state="E",
            exit_status=None,
            raw={},
        )
    jobs = [
        make_job_record(
            job_id=str(index),
            name="n",
            queue=queue,
            user="u",
            state=state,
            exit_status=None,
            raw={},
        )
        for index, (queue, state) in enumerate(
            (("a", "QUEUED"), ("a", "FINISHED"), ("b", "RUNNING"), ("a", "UNKNOWN"))
        )
    ]
    assert [job["job_id"] for job in active_jobs(jobs)] == ["0", "2"]
    assert [job["job_id"] for job in active_jobs(jobs, queue_name="a")] == ["0"]
    assert ACTIVE_STATES == {"QUEUED", "RUNNING", "HELD"}


@pytest.mark.parametrize(
    "letter,expected",
    [
        ("Q", "QUEUED"),
        ("W", "QUEUED"),
        ("H", "HELD"),
        ("R", "RUNNING"),
        ("E", "RUNNING"),
        ("S", "UNKNOWN"),
    ],
)
def test_pbs_letters_normalize_to_shared_states(letter, expected) -> None:
    record = normalize_pbs_job(
        {
            "job_id": "1.server",
            "Job_Name": "w",
            "queue": "normal",
            "job_state": letter,
            "Job_Owner": "me@host",
        }
    )
    assert record["state"] == expected
    assert record["user"] == "me"
    assert record["exit_status"] is None
    assert record["raw"]["job_state"] == letter


def test_pbs_finished_requires_exit_status() -> None:
    """종료 문자(F/C)라도 Exit_status가 없으면 끝났다고 보지 않는다."""

    without = normalize_pbs_job({"job_id": "1", "job_state": "F"})
    assert without["state"] == "UNKNOWN"
    with_status = normalize_pbs_job(
        {"job_id": "1", "job_state": "F", "Exit_status": "3"}
    )
    assert with_status["state"] == "FINISHED" and with_status["exit_status"] == 3


def test_pbs_adapter_submits_locally_only(tmp_path) -> None:
    script = tmp_path / "job.pbs"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    with pytest.raises(ValueError, match="submit_host"):
        PbsScheduler().submit(
            {"qsub_executable": "/bin/true"}, script, submit_host="login01"
        )
