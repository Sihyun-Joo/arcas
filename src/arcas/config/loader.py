"""Common functionality for safely reading YAML configuration files from a repository."""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path
from typing import Any

import yaml


def config_root() -> Path:
    """Return the default YAML from the ``configs`` directory.

    Parameters
    ----------
    None.

    Behavior
    --------
    If the environment variable ``ARCAS_CONFIG_ROOT`` is set, use that path; otherwise, use the
    ``configs/`` directory within the current ARCAS repository.

    Returns
    -------
    A :class:`pathlib.Path` representing the configuration directory.

    Notes
    -----
    This function determines the path only and does not create any directories or files.
    """

    configured = os.environ.get("ARCAS_CONFIG_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    # Development/editable environment: loader.py -> config -> arcas -> src -> repository root
    project_candidate = Path(__file__).resolve().parents[3] / "configs"
    if project_candidate.is_dir():
        return project_candidate

    # General wheel installation environment: the installation location of data-files in
    # pyproject.toml
    installed_candidate = (
        Path(sysconfig.get_path("data")) / "share" / "arcas" / "configs"
    )
    if installed_candidate.is_dir():
        return installed_candidate

    raise FileNotFoundError(
        "ARCAS config directory was not found. Set ARCAS_CONFIG_ROOT to a "
        "directory containing the versioned YAML files."
    )


def default_config_path(relative_path: str | Path) -> Path:
    """Create the basic configuration file paths below.

    Parameters
    ----------
    relative_path
        Relative path from `configs/` like `structures/slab.yaml`.

    Returns
    -------
    The full path to this configuration file.

    Raises
    ------
    Passing an absolute path raises a ValueError. To directly read user-defined absolute paths,
    pass the path to :func:`load_yaml_mapping`.
    """

    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError("relative_path must be relative to the ARCAS config root")
    return config_root() / relative


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Return a Python dictionary by reading a YAML file.

    Parameters
    ----------
    path
        Path to the YAML file to read. Either a string or a :class:`pathlib.Path` object can be
        used.

    Behavior
    --------
    Loads YAML using ``yaml.safe_load`` and checks if the top-level value is a dictionary.

    Returns
    -------
    A new dictionary containing the top-level key/value pairs from YAML.

    Raises
    ------
    If the file is not found, a FileNotFoundError is raised; if the top-level YAML is not a
    dictionary, a ValueError is raised; YAML syntax errors are propagated as PyYAML errors.
    """

    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(f"YAML root must be a mapping: {source}")
    return dict(loaded)
