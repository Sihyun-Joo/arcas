"""wheel 배포 목록(data-files)이 공식 config·lookup 파일을 빠뜨리지 않는지 검사한다.

Git checkout에서는 저장소 configs/를 직접 읽어 테스트가 통과하지만, wheel 설치
환경은 pyproject의 data-files 목록이 전부다. 새 YAML을 추가하고 목록을 잊으면
설치 환경에서만 터지는 결함이 되므로(2026-08-18 mptrj protocol 누락 사례) 여기서
기계적으로 막는다.
"""

from __future__ import annotations

import tomllib
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def test_official_config_yamls_are_all_packaged() -> None:
    root = _project_root()
    document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    packaged = {
        entry
        for entries in document["tool"]["setuptools"]["data-files"].values()
        for entry in entries
    }
    # 공식 config 디렉터리 전수: 여기 있는 YAML은 전부 배포 목록에 있어야 한다.
    official_directories = (
        "configs/structures",
        "configs/adsorption",
        "configs/methods",
        "configs/calculations",
        "configs/calculations/vasp",
        "configs/workflows/tower_vasp",
        "configs/properties",
        "configs/plots",
        "assets/lookups",
    )
    missing = sorted(
        str(path.relative_to(root))
        for directory in official_directories
        for path in (root / directory).glob("*.yaml")
        if str(path.relative_to(root)) not in packaged
    )
    assert missing == [], (
        "pyproject data-files에 빠진 공식 YAML이 있습니다 (wheel 설치 환경에서 "
        f"찾지 못하게 됩니다): {missing}"
    )
