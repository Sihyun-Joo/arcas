"""A leaf package that locates, reads, and identifies files bundled with the package.

All other packages can import from here, but nothing in this package imports anything else.

- :mod:`arcas.config.loader` — Finds and reads YAML configuration files
- :mod:`arcas.config.checksums` — identifies what asset files are
- :mod:`arcas.config.provenance` — Identifies which ARCAS code was executed

Users new to the system typically do not need to call :func:`load_yaml_mapping` directly. Each
feature's typed config object (e.g., ``SlabBuildConfig``) uses this function internally.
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
