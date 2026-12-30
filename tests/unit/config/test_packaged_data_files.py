"""Verify that an installed wheel includes every required configuration and lookup table."""

from __future__ import annotations

import tomllib
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def test_official_config_yamls_are_all_packaged() -> None:
    root = _project_root()
    document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    packaged = {
        entry
        for entries in document["tool"]["setuptools"]["data-files"].values()
        for entry in entries
    }
    # Official config directory audit: all YAMLs listed here must be present in the deployment
    # list.
    official_directories = (
        "configs/structures",
        "configs/adsorption",
        "configs/methods",
        "configs/calculations",
        "configs/calculations/vasp",
        "configs/workflows",
        "configs/properties",
        "configs/plots",
        "assets/lookups",
    )
    missing = sorted(
        str(path.relative_to(root))
        for directory in official_directories
        for path in (root / directory).glob("*.yaml")
        if str(path.relative_to(root)) not in packaged
    )
    assert missing == [], (
        "These YAML files are missing from pyproject data-files and will be unavailable "
        f"in the installed wheel: {missing}"
    )
