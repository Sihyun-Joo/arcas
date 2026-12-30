"""The number of NEB geometry retries is handled separately from the numerical engine and
interpreted once within the workflow.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from arcas.config.loader import default_config_path, load_yaml_mapping


def _settings(retry_config=None) -> Mapping[str, int]:
    """Separate the geometry retry budget from NEB numerical settings and apply it once.

    Parameters
    ----------
    retry_config: If None, uses the default workflow YAML; if str or Path, uses the specified
    YAML; if Mapping, uses the provided settings. is_fs_retries specifies additional retry
    counts to redesign both IS and FS, while fs_retries specifies additional retry counts to
    redesign FS only within each IS. The schema_version is required in YAML and optional in
    Mapping.

    Behavior
    --------
    Only strictly reads two additional counts to avoid redundant calculations by retrying
    initial attempts; tolerates typos and integer treatment of booleans without affecting
    computational budget or physical convergence criteria.

    Returns
    -------
    An immutable MappingProxyType containing only two integers: is_fs_retries and fs_retries.
    The input mapping is copied, so modifications to the original after return do not affect the
    valid configuration.

    Raises
    ------
    Unsupported input types raise TypeError; missing/unknown keys, schema, or retry count errors
    raise ValueError. File reading or YAML parsing errors are propagated as-is through the
    default loader.

    Notes
    -----
    The number must be a non-negative integer except for bool, and does not include the initial
    attempt. The default value of None is owned by workflows/neb.yaml. This helper does not
    generate structures, execute models, or modify the CI status of stages, fmax, max_steps, or
    geometry selection/restart policies.
    """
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
