"""실 site pilot는 명시한 완료 campaign만 읽는다. 자동 계산·제출하지 않는다."""

import os
from pathlib import Path

import pytest

from arcas.workflows.tower_vasp.neb import finalize_neb


def test_completed_nurion_native_neb_pilot():
    value = os.environ.get("ARCAS_NURION_NEB_PILOT")
    if not value:
        pytest.skip("explicit completed Nurion pilot path is required")
    path = Path(value).expanduser().resolve()
    assert path.is_dir()
    result = finalize_neb(path)
    assert result["complete"] and result["valid_ci_candidates"] > 0
