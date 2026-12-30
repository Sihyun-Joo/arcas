"""Common fixture for workflow testing."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def font_ready() -> None:
    """Save the figure if the sheet font is available; otherwise skip."""
    from arcas.plots.plot_config import SheetConfig
    from arcas.plots.sheet import style_context

    try:
        with style_context(SheetConfig.from_yaml()):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")
