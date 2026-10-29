"""NEB geometry 재시도 수는 수치 엔진과 분리하여 workflow에서 한 번 해석한다."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from arcas.config.loader import default_config_path, load_yaml_mapping


def _settings(retry_config=None) -> Mapping[str, int]:
    """geometry 재시도 예산을 NEB 수치 설정과 분리하여 한 번 해석한다.

    입력값
    ------
    retry_config: None이면 기본 workflow YAML, str/Path면 해당 YAML, Mapping이면 설정값.
    is_fs_retries는 IS·FS를 모두 다시 설계할 추가 횟수, fs_retries는 각 IS에서 FS만
    다시 설계할 추가 횟수다. YAML에는 schema_version이 필수이며 Mapping에서는 생략할 수 있다.

    기능
    ----
    최초 시도를 재시도로 중복 계산하지 않도록 두 추가 횟수만 엄격히 읽는다. 오타나 bool의
    정수 취급이 계산 예산을 조용히 바꾸지 않게 하며 물리 수렴 수치는 받지 않는다.

    반환값
    ------
    is_fs_retries와 fs_retries 두 정수만 담은 immutable MappingProxyType.
    입력 Mapping은 복사하므로 반환 후 원본을 수정해도 유효 설정은 바뀌지 않는다.

    오류
    ----
    지원하지 않는 입력 종류는 TypeError, 누락·알 수 없는 키·schema·재시도 수 오류는
    ValueError를 낸다. 파일 읽기·YAML 파싱 오류는 공용 loader에서 그대로 전달한다.

    주의
    ----
    횟수는 bool을 제외한 0 이상 정수이며 최초 시도는 포함하지 않는다. None의 기본값은
    workflows/neb.yaml이 소유한다. 이 helper는 구조를 생성하거나 모델을 실행하지 않고,
    stage의 CI 여부·fmax·max_steps와 geometry 선택/재개 정책도 변경하지 않는다."""
    from_yaml = retry_config is None or isinstance(retry_config, (str, Path))
    if from_yaml:
        source = (
            default_config_path("workflows/neb.yaml")
            if retry_config is None
            else retry_config
        )
        values = load_yaml_mapping(source)
        if "schema_version" not in values:
            raise ValueError("NEB retry YAML requires schema_version")
    elif isinstance(retry_config, Mapping):
        values = dict(retry_config)
    else:
        raise TypeError("retry_config must be a mapping, YAML path, or None")

    version = values.pop("schema_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("unsupported NEB retry schema_version")

    expected = {"is_fs_retries", "fs_retries"}
    if set(values) != expected:
        missing = sorted(expected - set(values))
        unknown = sorted(str(key) for key in set(values) - expected)
        raise ValueError(f"NEB retry keys: missing={missing}, unknown={unknown}")
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer excluding bool")
    return MappingProxyType(dict(values))
