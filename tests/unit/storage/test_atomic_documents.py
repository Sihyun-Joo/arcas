from __future__ import annotations

from types import MappingProxyType

import pytest
import yaml

from arcas.storage.atomic_documents import write_atomic_yaml


def test_atomic_yaml_round_trip_and_explicit_replace(tmp_path) -> None:
    """Share safely a writer that supports both immutable manifest and explicit state transitions."""

    target = tmp_path / "state.yaml"
    write_atomic_yaml(
        target,
        MappingProxyType({"status": "created", "values": (1, 2)}),
        replace_existing=False,
    )
    assert yaml.safe_load(target.read_text()) == {
        "status": "created",
        "values": [1, 2],
    }
    with pytest.raises(FileExistsError):
        write_atomic_yaml(target, {"status": "wrong"}, replace_existing=False)

    write_atomic_yaml(target, {"status": "submitted"}, replace_existing=True)
    assert yaml.safe_load(target.read_text()) == {"status": "submitted"}


def test_atomic_yaml_never_creates_parent_directory(tmp_path) -> None:
    """Reveal path errors just as manifest errors are revealed."""

    with pytest.raises(FileNotFoundError):
        write_atomic_yaml(
            tmp_path / "missing" / "manifest.yaml",
            {"ok": True},
            replace_existing=False,
        )


def test_atomic_yaml_can_write_nested_sequences_inline(tmp_path) -> None:
    """Return a concise one-line list of the requested report for human reading."""

    target = tmp_path / "report.yaml"
    write_atomic_yaml(
        target,
        {"axis_variants": [None, [-10.0, 10.0]]},
        replace_existing=False,
        inline_sequences=True,
    )

    assert "axis_variants: [null, [-10.0, 10.0]]" in target.read_text()
    assert yaml.safe_load(target.read_text()) == {
        "axis_variants": [None, [-10.0, 10.0]]
    }
