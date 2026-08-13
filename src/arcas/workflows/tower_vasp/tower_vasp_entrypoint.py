"""campaign exact wheel 내부에서만 호출하는 Tower VASP process entrypoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.energy_force_finalize import (
    finalize_energy_force_validation,
)
from arcas.workflows.tower_vasp.energy_force_run import (
    _bundled_tower_config,
    submit_energy_force_validation_campaign,
)
from arcas.workflows.tower_vasp.tower_vasp_controller import (
    run_tower_vasp_controller,
)
from arcas.workflows.tower_vasp.tower_vasp_worker import run_tower_vasp_worker


def main(argv: list[str] | None = None) -> int:
    """submit/controller/worker argument만 해석하고 해당 workflow 함수로 넘긴다."""

    parser = argparse.ArgumentParser(description="ARCAS Tower VASP internal entrypoint")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("submit", "controller"):
        child = subparsers.add_parser(name)
        child.add_argument("campaign_directory")
    worker = subparsers.add_parser("worker")
    worker.add_argument("campaign_directory")
    worker.add_argument("worker_id")
    arguments = parser.parse_args(argv)
    campaign = Path(arguments.campaign_directory).expanduser().resolve()
    if arguments.command == "submit":
        submit_energy_force_validation_campaign(campaign)
        return 0
    config = _bundled_tower_config(campaign)
    if arguments.command == "worker":
        run_tower_vasp_worker(campaign, arguments.worker_id, config)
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
