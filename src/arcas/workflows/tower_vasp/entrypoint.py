"""사용자 CLI와 누리온 controller/worker process가 공유하는 entrypoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from arcas.config.loader import load_yaml_mapping
from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.configuration import load_campaign_tower_vasp_config
from arcas.workflows.tower_vasp.energy_force.preparation import (
    create_energy_force_vasp_bundle,
)
from arcas.workflows.tower_vasp.energy_force.validation_results import (
    finalize_energy_force_validation,
)
from arcas.workflows.tower_vasp.engine.controller import (
    resubmit_tower_vasp_controller_after_failure,
    run_tower_vasp_controller,
    submit_tower_vasp_worker,
)
from arcas.workflows.tower_vasp.engine.scheduler import scheduler_for
from arcas.workflows.tower_vasp.engine.submission import (
    resume_tower_vasp_campaign,
    run_tower_vasp_campaign,
    submit_tower_vasp_campaign,
)
from arcas.workflows.tower_vasp.engine.worker import run_tower_vasp_worker
from arcas.workflows.tower_vasp.single_point import (
    finalize_tower_vasp_single_point_campaign,
)


def main(argv: list[str] | None = None) -> int:
    """사용자 명령과 scheduler 내부 명령을 해당 workflow 함수로만 전달한다."""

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
            help="현재 서버에서 구조 입력 또는 native NEB 설정으로 VASP bundle을 만듭니다.",
        )
        create.add_argument("--config", required=True)
        create.add_argument("--campaign", help="native NEB prepared campaign directory")
        create.add_argument("--hpc-config", help="native NEB runtime template")
        create.add_argument("--output", help="native NEB bundle tgz path")
        submit_bundle = subparsers.add_parser(
            "submit-bundle",
            help="누리온에서 bundle을 검증하고 최초 controller를 제출합니다.",
        )
        submit_bundle.add_argument("--bundle", required=True)
        submit_bundle.add_argument("--campaign-parent", required=True)
        submit_bundle.add_argument("--hpc-config", required=True)
        submit_bundle.add_argument(
            "--no-controller",
            action="store_true",
            help="controller job 없이 검증·task 등록까지만 합니다(worker는 submit-worker로).",
        )
        submit_worker = subparsers.add_parser(
            "submit-worker",
            help="controller 없이 운용하는 NEB campaign에 worker job 하나를 제출합니다.",
        )
        submit_worker.add_argument("--campaign", required=True)
        submit_worker.add_argument("--queue", required=True)
        submit_worker.add_argument(
            "--recover",
            action="store_true",
            help="제출 판단 전에 만료된 worker claim을 controller와 같은 규칙으로 회수합니다.",
        )
        submit_worker.add_argument(
            "--dry-run",
            action="store_true",
            help="판단 결과와 다음 worker ID만 출력하고 script·receipt·job을 만들지 않습니다.",
        )
        resume = subparsers.add_parser(
            "resume-campaign",
            help="정지한 campaign을 새 runtime generation으로 재개합니다.",
        )
        resume.add_argument("--campaign", required=True)
        resume.add_argument("--hpc-config", required=True)
        resume.add_argument(
            "--expired-claim-action",
            required=True,
            choices=("retry", "fail"),
            help="만료된 worker claim을 재시도하거나 실패 확정합니다.",
        )
        resume.add_argument(
            "--no-controller",
            action="store_true",
            help="새 generation 고정과 claim 회수까지만 하고 controller를 제출하지 않습니다.",
        )
    arguments = parser.parse_args(arguments_list)
    if arguments.command == "create-bundle":
        source = Path(arguments.config).expanduser().resolve()
        if (
            source.is_file()
            and load_yaml_mapping(source).get("calculation_type") == "neb"
        ):
            if arguments.campaign is None:
                raise ValueError("native NEB create-bundle requires --campaign")
            from arcas.workflows.tower_vasp.bundle import create_tower_vasp_bundle
            from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
            from arcas.workflows.tower_vasp.neb import prepare_neb

            campaign = prepare_neb(
                source, arguments.campaign, hpc_config_path=arguments.hpc_config
            )
            config = TowerVaspConfig.from_yaml_paths(
                campaign_config_path=campaign / "configs/campaign.yaml",
                hpc_config_path=campaign / "configs/hpc_template.yaml",
                vasp_protocol_config_path=campaign / "configs/vasp_protocol.yaml",
                method_registry_path=campaign / "configs/calculation_methods.yaml",
            )
            output = (
                Path(arguments.output)
                if arguments.output
                else campaign.with_suffix(".tgz")
            )
            print(create_tower_vasp_bundle(campaign, output, config))
        else:
            if arguments.campaign or arguments.hpc_config or arguments.output:
                raise ValueError("native-only options require calculation_type=neb")
            print(create_energy_force_vasp_bundle(config_path=arguments.config))
        return 0
    if arguments.command == "submit-bundle":
        print(
            run_tower_vasp_campaign(
                arguments.bundle,
                arguments.campaign_parent,
                arguments.hpc_config,
                controller=not arguments.no_controller,
            )
        )
        return 0
    if arguments.command == "submit-worker":
        result = submit_tower_vasp_worker(
            arguments.campaign,
            arguments.queue,
            recover=arguments.recover,
            dry_run=arguments.dry_run,
        )
        print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True), end="")
        # 제출하지 않은 경우(reason 있음)는 non-zero로 끝내 shell에서 구분되게 한다.
        return 0 if result["reason"] is None else 1
    if arguments.command == "resume-campaign":
        print(
            resume_tower_vasp_campaign(
                arguments.campaign,
                arguments.hpc_config,
                expired_claim_action=arguments.expired_claim_action,
                controller=not arguments.no_controller,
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
        if config.neb is not None:
            from arcas.workflows.tower_vasp.neb import finalize_neb

            finalize_neb(campaign)
        elif config.calculation_type == "vasp_single_point":
            finalize_tower_vasp_single_point_campaign(campaign, config)
        else:
            finalize_energy_force_validation(campaign, config)
        return 0
    controller_job_id = scheduler_for(config).current_job_id() or "unknown"
    receipt_path = campaign / "provenance/controller_receipt.yaml"
    write_atomic_yaml(
        receipt_path,
        {
            "schema_version": 1,
            "scheduler_job_id": controller_job_id,
            "status": "started",
        },
        replace_existing=True,
    )
    try:
        status = run_tower_vasp_controller(campaign, config)
        if status == "complete":
            if config.neb is not None:
                from arcas.workflows.tower_vasp.neb import finalize_neb

                finalize_neb(campaign)
            elif config.calculation_type == "vasp_single_point":
                finalize_tower_vasp_single_point_campaign(campaign, config)
            else:
                finalize_energy_force_validation(campaign, config)
        write_atomic_yaml(
            receipt_path,
            {
                "schema_version": 1,
                "scheduler_job_id": controller_job_id,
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
                "scheduler_job_id": controller_job_id,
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
