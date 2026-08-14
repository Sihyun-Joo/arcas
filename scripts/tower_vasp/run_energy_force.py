#!/usr/bin/env python
"""누리온에서 Tower VASP bundle을 검증하고 controller를 제출하는 얇은 CLI."""

from __future__ import annotations

import argparse

from arcas.workflows import run_energy_force_validation


def main() -> None:
    """bundle/부모/runtime 설정 경로만 해석하고 PBS 로직은 workflow에 위임한다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_path")
    parser.add_argument("campaign_parent_directory")
    parser.add_argument("nurion_config_path")
    arguments = parser.parse_args()
    print(
        run_energy_force_validation(
            arguments.bundle_path,
            arguments.campaign_parent_directory,
            arguments.nurion_config_path,
        )
    )


if __name__ == "__main__":
    main()
