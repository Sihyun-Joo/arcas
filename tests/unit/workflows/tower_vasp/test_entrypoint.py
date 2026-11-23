"""Tower VASP 사용자 CLI가 worker-only 운용 선택을 공개 함수에 그대로 전달하는지 고정한다.

CLI는 판단을 하지 않고 인자만 옮긴다. 판단 자체는 controller·submission 시험이 검사한다.
"""

from __future__ import annotations

import yaml

import arcas.workflows.tower_vasp.entrypoint as entrypoint


def test_submit_bundle_passes_the_controller_choice(monkeypatch) -> None:
    """submit-bundle은 기본 controller 모드이고 --no-controller면 controller=False다."""

    calls = []
    monkeypatch.setattr(
        entrypoint,
        "run_tower_vasp_campaign",
        lambda *args, **kwargs: calls.append(kwargs) or "campaign",
    )
    base = [
        "submit-bundle",
        "--bundle",
        "bundle.tgz",
        "--campaign-parent",
        "parent",
        "--hpc-config",
        "hpc.yaml",
    ]

    assert entrypoint.main(base) == 0
    assert entrypoint.main([*base, "--no-controller"]) == 0
    assert [call["controller"] for call in calls] == [True, False]


def test_resume_campaign_can_skip_the_controller(monkeypatch) -> None:
    """resume-campaign --no-controller는 controller=False로 전달된다."""

    calls = []
    monkeypatch.setattr(
        entrypoint,
        "resume_tower_vasp_campaign",
        lambda *args, **kwargs: calls.append(kwargs) or "campaign",
    )

    assert (
        entrypoint.main(
            [
                "resume-campaign",
                "--campaign",
                "campaign",
                "--hpc-config",
                "hpc.yaml",
                "--expired-claim-action",
                "retry",
                "--no-controller",
            ]
        )
        == 0
    )
    assert calls == [{"expired_claim_action": "retry", "controller": False}]


def test_submit_worker_prints_the_decision_and_sets_exit_code(
    monkeypatch, capsys
) -> None:
    """submit-worker는 판단 결과를 YAML로 출력하고 제출하지 않았으면 1로 끝난다."""

    results = iter(
        [
            {"reason": None, "worker_id": "worker-00001"},
            {"reason": "no_ready_task", "worker_id": None},
        ]
    )
    calls = []

    def fake_submit(campaign, queue_name, **kwargs):
        calls.append((campaign, queue_name, kwargs))
        return next(results)

    monkeypatch.setattr(entrypoint, "submit_tower_vasp_worker", fake_submit)

    assert (
        entrypoint.main(
            [
                "submit-worker",
                "--campaign",
                "campaign",
                "--queue",
                "5thEx",
                "--recover",
                "--dry-run",
            ]
        )
        == 0
    )
    assert calls[0] == ("campaign", "5thEx", {"recover": True, "dry_run": True})
    assert yaml.safe_load(capsys.readouterr().out)["worker_id"] == "worker-00001"

    assert (
        entrypoint.main(["submit-worker", "--campaign", "campaign", "--queue", "5thEx"])
        == 1
    )
    assert calls[1][2] == {"recover": False, "dry_run": False}
    assert yaml.safe_load(capsys.readouterr().out)["reason"] == "no_ready_task"
