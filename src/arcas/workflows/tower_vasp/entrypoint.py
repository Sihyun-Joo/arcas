"""사용자 CLI와 누리온 controller/worker process가 공유하는 entrypoint."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.configuration import load_campaign_tower_vasp_config
from arcas.workflows.tower_vasp.energy_force.preparation import (
    create_energy_force_vasp_bundle,
)
from arcas.workflows.tower_vasp.energy_force.validation_results import (
    finalize_energy_force_validation,
)
from arcas.workflows.tower_vasp.single_point import (
    finalize_tower_vasp_single_point_campaign,
)
from arcas.workflows.tower_vasp.for_nurion.submission import (
    resume_tower_vasp_campaign,
    run_tower_vasp_campaign,
    submit_tower_vasp_campaign,
)
from arcas.workflows.tower_vasp.for_nurion.controller import (
    resubmit_tower_vasp_controller_after_failure,
    run_tower_vasp_controller,
)
from arcas.workflows.tower_vasp.for_nurion.worker import run_tower_vasp_worker


def main(argv: list[str] | None = None) -> int:
    """사용자 명령과 PBS 내부 명령을 해당 workflow 함수로만 전달한다."""

    arguments_list = list(sys.argv[1:] if argv is None else argv)
    is_internal = bool(arguments_list and arguments_list[0].startswith("_"))
    parser = argparse.ArgumentParser(
        description=(
            "ARCAS Tower VASP internal process"
            if is_internal
            else "ARCAS Tower VASP workflow"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    if is_internal:
        for name in ("_submit", "_controller", "_finalize"):
            child = subparsers.add_parser(name)
            child.add_argument("campaign_directory")
        worker = subparsers.add_parser("_worker")
        worker.add_argument("campaign_directory")
        worker.add_argument("worker_id")
    else:
        create = subparsers.add_parser(
            "create-bundle",
            help="현재 서버에서 ReferencePool 기반 VASP bundle을 만듭니다.",
        )
        create.add_argument("--config", required=True)
        submit_bundle = subparsers.add_parser(
            "submit-bundle",
            help="누리온에서 bundle을 검증하고 최초 controller를 제출합니다.",
        )
        submit_bundle.add_argument("--bundle", required=True)
        submit_bundle.add_argument("--campaign-parent", required=True)
        submit_bundle.add_argument("--nurion-config", required=True)
        resume = subparsers.add_parser(
            "resume-campaign",
            help="정지한 campaign을 새 runtime generation으로 재개합니다.",
        )
        resume.add_argument("--campaign", required=True)
        resume.add_argument("--nurion-config", required=True)
        resume.add_argument(
            "--expired-claim-action",
            required=True,
            choices=("retry", "fail"),
            help="만료된 worker claim을 재시도하거나 실패 확정합니다.",
        )
    arguments = parser.parse_args(arguments_list)
    if arguments.command == "create-bundle":
        print(create_energy_force_vasp_bundle(config_path=arguments.config))
        return 0
    if arguments.command == "submit-bundle":
        print(
            run_tower_vasp_campaign(
                arguments.bundle,
                arguments.campaign_parent,
                arguments.nurion_config,
            )
        )
        return 0
    if arguments.command == "resume-campaign":
        print(
            resume_tower_vasp_campaign(
                arguments.campaign,
                arguments.nurion_config,
                expired_claim_action=arguments.expired_claim_action,
            )
        )
        return 0
    campaign = Path(arguments.campaign_directory).expanduser().resolve()
    if arguments.command == "_submit":
        submit_tower_vasp_campaign(campaign)
        return 0
    config = load_campaign_tower_vasp_config(campaign)
    if arguments.command == "_worker":
        run_tower_vasp_worker(campaign, arguments.worker_id, config)
        return 0
    if arguments.command == "_finalize":
        if config.calculation_type == "vasp_single_point":
            finalize_tower_vasp_single_point_campaign(campaign, config)
        else:
            finalize_energy_force_validation(campaign, config)
        return 0
    controller_job_id = str(os.environ.get("PBS_JOBID", "unknown"))
    receipt_path = campaign / "provenance/controller_receipt.yaml"
    write_atomic_yaml(
        receipt_path,
        {
            "schema_version": 1,
            "pbs_job_id": controller_job_id,
            "status": "started",
        },
        replace_existing=True,
    )
    try:
        status = run_tower_vasp_controller(campaign, config)
        if status == "complete":
            if config.calculation_type == "vasp_single_point":
                finalize_tower_vasp_single_point_campaign(campaign, config)
            else:
                finalize_energy_force_validation(campaign, config)
        write_atomic_yaml(
            receipt_path,
            {
                "schema_version": 1,
                "pbs_job_id": controller_job_id,
                "status": status,
            },
            replace_existing=True,
        )
    except Exception as exc:
        successor = resubmit_tower_vasp_controller_after_failure(
            campaign,
            config,
            exc,
        )
        write_atomic_yaml(
            receipt_path,
            {
                "schema_version": 1,
                "pbs_job_id": controller_job_id,
                "status": "failed",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "automatic_restart_job_id": successor,
            },
            replace_existing=True,
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
