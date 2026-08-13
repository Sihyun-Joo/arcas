#!/usr/bin/env python
"""현재 서버에서 Tower VASP energy-force bundle을 준비하는 얇은 CLI."""

from __future__ import annotations

import argparse

from arcas.workflows import prepare_energy_force_validation


def main() -> None:
    """경로 인자만 해석하고 sampling/계산 로직은 workflow에 위임한다."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory")
    arguments = parser.parse_args()
    print(prepare_energy_force_validation(arguments.output_directory))


if __name__ == "__main__":
    main()
