"""Checks whether common source functions produce consistent records for NEB and figure saving."""

from __future__ import annotations

import json

from arcas.config.provenance import describe_environment


def test_environment_always_records_arcas_first_and_once() -> None:
    record = describe_environment(("numpy", "arcas", "numpy"))
    assert list(record["versions"]) == ["arcas", "numpy"]
    assert isinstance(record["versions"]["arcas"], str)
    assert len(record["arcas_source_sha256"]) == 64
    assert set(record["git"]) == {
        "commit",
        "worktree_clean",
        "repository",
        "unavailable_reason",
    }
    json.dumps(record)


def test_missing_package_is_recorded_as_none() -> None:
    record = describe_environment(("arcas-package-that-does-not-exist",))
    assert record["versions"]["arcas-package-that-does-not-exist"] is None
