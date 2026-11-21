"""plots 테스트 공통 fixture."""

from __future__ import annotations

import pytest

from arcas.plots.plot_config import SheetConfig


@pytest.fixture(scope="session")
def sheet_config() -> SheetConfig:
    return SheetConfig.from_yaml()


@pytest.fixture(scope="session")
def font_ready(sheet_config: SheetConfig) -> None:
    """Arial이 없으면 style_context가 의도대로 오류를 내므로 그림 테스트를 건너뛴다."""
    from arcas.plots.sheet import style_context

    try:
        with style_context(sheet_config):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")
