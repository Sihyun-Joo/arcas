"""패키지가 함께 배포하는 파일을 찾고, 읽고, 식별하는 leaf 패키지.

다른 모든 패키지가 이곳을 import할 수 있고, 이곳은 어떤 패키지도 import하지 않는다.

- :mod:`arcas.config.loader` — YAML 설정을 찾아 읽는다
- :mod:`arcas.config.checksums` — asset 파일이 무엇인지 식별한다
- :mod:`arcas.config.provenance` — 실행한 ARCAS 코드가 무엇인지 식별한다

처음 사용하는 분은 보통 :func:`load_yaml_mapping`을 직접 호출할 필요가 없습니다.
각 기능의 typed config 객체(예: ``SlabBuildConfig``)가 이 함수를 내부적으로 사용합니다.
"""

from arcas.config.checksums import file_sha256, text_sha256
from arcas.config.loader import config_root, default_config_path, load_yaml_mapping
from arcas.config.provenance import describe_environment

__all__ = [
    "config_root",
    "default_config_path",
    "describe_environment",
    "file_sha256",
    "load_yaml_mapping",
    "text_sha256",
]
