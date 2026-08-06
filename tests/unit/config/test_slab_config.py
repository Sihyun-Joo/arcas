from __future__ import annotations

from pathlib import Path

import pytest

from arcas.structures import SlabBuildConfig


def test_default_slab_config_comes_from_yaml() -> None:
    config = SlabBuildConfig.from_yaml()

    assert config.min_ab_A == 8.0
    assert config.min_thickness_A == 10.0
    assert config.vacuum_A == 15.0


def test_custom_slab_yaml(tmp_path: Path) -> None:
    source = tmp_path / "slab.yaml"
    source.write_text(
        "slab:\n"
        "  min_ab_A: 9.0\n"
        "  min_thickness_A: 11.0\n"
        "  vacuum_A: 18.0\n",
        encoding="utf-8",
    )

    config = SlabBuildConfig.from_yaml(source)

    assert config == SlabBuildConfig(
        min_ab_A=9.0,
        min_thickness_A=11.0,
        vacuum_A=18.0,
    )


def test_missing_slab_key_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "slab.yaml"
    source.write_text(
        "slab:\n"
        "  min_ab_A: 8.0\n"
        "  vacuum_A: 15.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="min_thickness_A"):
        SlabBuildConfig.from_yaml(source)
