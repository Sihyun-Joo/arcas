"""ARCAS YAML 설정을 읽는 공개 함수.

처음 사용하는 분은 보통 :func:`load_yaml_mapping`을 직접 호출할 필요가 없습니다.
각 기능의 typed config 객체(예: ``SlabBuildConfig``)가 이 함수를 내부적으로 사용합니다.
"""

from arcas.config.loader import config_root, default_config_path, load_yaml_mapping

__all__ = ["config_root", "default_config_path", "load_yaml_mapping"]
