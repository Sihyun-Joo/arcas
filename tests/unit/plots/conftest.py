"""Common fixture for plotting tests."""

from __future__ import annotations

import pytest

from arcas.plots.plot_config import SheetConfig


@pytest.fixture(scope="session")
def sheet_config() -> SheetConfig:
    return SheetConfig.from_yaml()


@pytest.fixture(scope="session")
def font_ready(sheet_config: SheetConfig) -> None:
    """Use the configured family when it is available."""
    from arcas.plots.sheet import style_context

    try:
        with style_context(sheet_config):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")
