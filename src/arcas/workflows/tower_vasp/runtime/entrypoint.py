"""사용자 CLI와 누리온 controller/worker process가 공유하는 entrypoint."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.energy_force.preparation import (
    create_energy_force_vasp_bundle,
)
from arcas.workflows.tower_vasp.energy_force.validation_results import (
    finalize_energy_force_validation,
)
from arcas.workflows.tower_vasp.runtime.submission import (
    load_campaign_tower_vasp_config,
    run_energy_force_validation,
    submit_energy_force_validation_campaign,
)
from arcas.workflows.tower_vasp.runtime.controller import (
    run_tower_vasp_controller,
)
from arcas.workflows.tower_vasp.runtime.worker import run_tower_vasp_worker


def main(argv: list[str] | None = None) -> int:
    """두 사용자 명령과 PBS 내부 명령을 해당 workflow 함수로만 전달한다."""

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
    arguments = parser.parse_args(arguments_list)
    if arguments.command == "create-bundle":
        print(create_energy_force_vasp_bundle(config_path=arguments.config))
        return 0
    if arguments.command == "submit-bundle":
        print(
            run_energy_force_validation(
                arguments.bundle,
                arguments.campaign_parent,
                arguments.nurion_config,
            )
        )
        return 0
    campaign = Path(arguments.campaign_directory).expanduser().resolve()
    if arguments.command == "_submit":
        submit_energy_force_validation_campaign(campaign)
        return 0
    config = load_campaign_tower_vasp_config(campaign)
    if arguments.command == "_worker":
        run_tower_vasp_worker(campaign, arguments.worker_id, config)
        return 0
    if arguments.command == "_finalize":
        finalize_energy_force_validation(campaign, config)
        return 0
    write_atomic_yaml(
        campaign / "provenance/controller_receipt.yaml",
        {
            "schema_version": 1,
            "pbs_job_id": os.environ.get("PBS_JOBID", "unknown"),
            "status": "started",
        },
        replace_existing=True,
    )
    status = run_tower_vasp_controller(campaign, config)
    if status == "complete":
        finalize_energy_force_validation(campaign, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
