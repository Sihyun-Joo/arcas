"""workflow 테스트 공통 fixture."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def font_ready() -> None:
    """그림을 저장하는 workflow는 sheet 글꼴이 필요하다. 없으면 건너뛴다."""
    from arcas.plots.plot_config import SheetConfig
    from arcas.plots.sheet import style_context

    try:
        with style_context(SheetConfig.from_yaml()):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")
