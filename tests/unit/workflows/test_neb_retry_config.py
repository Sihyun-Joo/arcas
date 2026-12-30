"""Calls actual workflow setup functions to block ambiguous inputs to the geometry budget."""

from pathlib import Path
from types import MappingProxyType

import pytest
import yaml

from arcas.workflows.neb_retry import _settings


def test_default_yaml_preserves_single_attempt(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("ARCAS_CONFIG_ROOT", str(root / "configs"))
    assert _settings() == {"is_fs_retries": 0, "fs_retries": 0}


@pytest.mark.parametrize("schema", [None, 1])
def test_mapping_accepts_optional_schema_and_copies_input(schema):
    supplied = {"is_fs_retries": 1, "fs_retries": 2}
    if schema is not None:
        supplied["schema_version"] = schema
    settings = _settings(supplied)
    assert isinstance(settings, MappingProxyType)
    assert dict(settings) == {"is_fs_retries": 1, "fs_retries": 2}
    assert supplied.get("schema_version") == schema
    supplied["fs_retries"] = 9
    assert settings["fs_retries"] == 2
    with pytest.raises(TypeError):
        settings["fs_retries"] = 4


def test_readonly_mapping_is_supported():
    supplied = MappingProxyType({"is_fs_retries": 0, "fs_retries": 3})
    assert _settings(supplied) == supplied


@pytest.mark.parametrize("as_string", [False, True])
def test_yaml_path_uses_exact_values(tmp_path, as_string):
    path = tmp_path / "retry.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "is_fs_retries": 1,
                "fs_retries": 2,
            }
        ),
        encoding="utf-8",
    )
    assert _settings(str(path) if as_string else path) == {
        "is_fs_retries": 1,
        "fs_retries": 2,
    }


@pytest.mark.parametrize("key", ["is_fs_retries", "fs_retries"])
@pytest.mark.parametrize(
    "bad", [-1, True, False, 1.0, 0.5, float("nan"), float("inf"), "2", None]
)
def test_mapping_rejects_invalid_retry_counts(key, bad):
    supplied = {"is_fs_retries": 1, "fs_retries": 2}
    supplied[key] = bad
    with pytest.raises(ValueError, match=key):
        _settings(supplied)


@pytest.mark.parametrize("bad", [True, False, 1.0, 2, "1", None])
def test_mapping_rejects_unsupported_schema(bad):
    with pytest.raises(ValueError, match="schema_version"):
        _settings({"schema_version": bad, "is_fs_retries": 1, "fs_retries": 2})


@pytest.mark.parametrize(
    "supplied",
    [
        {},
        {"is_fs_retries": 1},
        {"fs_retries": 2},
        {"is_fs_retries": 1, "fs_retries": 2, "unknown": 0},
        {"is_fs_retries": 1, "fs_retries": 2, "max_steps": 500},
        {"is_fs_retries": 1, "fs_retries": 2, 0: 0},
    ],
)
def test_mapping_rejects_missing_or_unknown_keys(supplied):
    with pytest.raises(ValueError, match="NEB retry keys"):
        _settings(supplied)


def test_yaml_requires_schema_and_exact_keys(tmp_path):
    path = tmp_path / "retry.yaml"
    path.write_text("is_fs_retries: 1\nfs_retries: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires schema_version"):
        _settings(path)
    path.write_text(
        "schema_version: 1\nis_fs_retries: 1\nfs_retries: 2\nextra: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown"):
        _settings(path)


@pytest.mark.parametrize("bad", [[], (), 0, True, object()])
def test_rejects_unsupported_input_types(bad):
    with pytest.raises(TypeError, match="retry_config"):
        _settings(bad)
