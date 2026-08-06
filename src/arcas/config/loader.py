"""저장소의 YAML 설정 파일을 안전하게 읽는 공통 기능."""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path
from typing import Any

import yaml


def config_root() -> Path:
    """ARCAS가 기본 YAML을 찾을 ``configs`` 디렉터리를 반환한다.

    입력값
    ------
    없음.

    기능
    ----
    환경변수 ``ARCAS_CONFIG_ROOT``가 있으면 그 경로를 사용합니다. 없으면 현재 ARCAS
    저장소의 ``configs/``를 사용합니다.

    반환값
    ------
    설정 디렉터리를 나타내는 :class:`pathlib.Path`.

    주의
    ----
    이 함수는 경로만 결정하며 디렉터리나 파일을 새로 만들지 않습니다.
    """

    configured = os.environ.get("ARCAS_CONFIG_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    # 개발/editable 환경: loader.py -> config -> arcas -> src -> 저장소 루트
    project_candidate = Path(__file__).resolve().parents[3] / "configs"
    if project_candidate.is_dir():
        return project_candidate

    # 일반 wheel 설치 환경: pyproject.toml의 data-files가 설치한 위치
    installed_candidate = (
        Path(sysconfig.get_path("data")) / "share" / "arcas" / "configs"
    )
    if installed_candidate.is_dir():
        return installed_candidate

    raise FileNotFoundError(
        "ARCAS config directory was not found. Set ARCAS_CONFIG_ROOT to a "
        "directory containing the versioned YAML files."
    )


def default_config_path(relative_path: str | Path) -> Path:
    """``configs/`` 아래의 기본 설정 파일 경로를 만든다.

    입력값
    ------
    relative_path
        ``structures/slab.yaml``처럼 ``configs/``를 기준으로 한 상대경로.

    반환값
    ------
    해당 설정 파일의 전체 경로.

    오류
    ----
    절대경로를 전달하면 ``ValueError``가 발생합니다. 절대경로의 사용자 설정을 직접
    읽으려면 :func:`load_yaml_mapping`에 그 경로를 전달하면 됩니다.
    """

    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError("relative_path must be relative to the ARCAS config root")
    return config_root() / relative


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """YAML 파일 하나를 읽어 Python dictionary로 반환한다.

    입력값
    ------
    path
        읽을 YAML 파일 경로. 문자열과 :class:`pathlib.Path`를 모두 사용할 수 있습니다.

    기능
    ----
    ``yaml.safe_load``를 사용하여 YAML을 읽고, 최상위 값이 dictionary인지 검사합니다.

    반환값
    ------
    YAML의 최상위 key/value를 담은 새 dictionary.

    오류
    ----
    파일이 없으면 ``FileNotFoundError``, 최상위 YAML이 dictionary가 아니면
    ``ValueError``가 발생합니다. YAML 문법 오류는 PyYAML 오류로 그대로 알려줍니다.
    """

    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(f"YAML root must be a mapping: {source}")
    return dict(loaded)
