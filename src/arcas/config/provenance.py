"""Record the software versions and ARCAS source used for calculations and figures."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def describe_environment(packages: Sequence[str] = ()) -> dict[str, Any]:
    """Return software versions, the Python platform, a source digest and Git metadata.

    Include distribution names from ``packages`` in addition to ARCAS. Record the
    ``arcas-sim`` distribution under the stable import name ``arcas``. Missing
    distributions have a value of ``None``. Installed wheels may lack Git metadata.
    """
    versions: dict[str, str | None] = {}
    # Maintain dict order by placing arcas at the front and record duplicate names only once.
    for name in dict.fromkeys(("arcas", *packages)):
        try:
            dist = "arcas-sim" if name == "arcas" else name
            versions[name] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    # provenance.py -> config -> arcas(package) -> src -> repository root
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    project = root / "pyproject.toml"
    if versions["arcas"] is None and project.is_file():
        # Keeps the declared version from pyproject in checkouts without editable installation
        # metadata.
        with project.open("rb") as handle:
            metadata = tomllib.load(handle).get("project", {})
        if metadata.get("name") == "arcas-sim":
            versions["arcas"] = metadata.get("version")
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode("utf-8"))
        digest.update(path.read_bytes())
    git: dict[str, Any] = {
        "commit": None,
        "worktree_clean": None,
        "repository": None,
        "unavailable_reason": "ARCAS source has no Git checkout metadata",
    }
    if (root / ".git").exists() and project.is_file():
        git["repository"] = str(root)
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout.strip()
            if len(commit) not in (40, 64) or any(
                c not in "0123456789abcdef" for c in commit
            ):
                raise ValueError("Git returned an invalid commit identity")
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout
            git.update(
                commit=commit,
                worktree_clean=not bool(status.strip()),
                unavailable_reason=None,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            git["unavailable_reason"] = type(exc).__name__ + ": " + str(exc)
    return {
        "versions": versions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "arcas_source_sha256": digest.hexdigest(),
        "git": git,
    }
