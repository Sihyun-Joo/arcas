"""Common functionality for atomically recording small YAML manifest/state documents."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml


class _InlineSequenceSafeDumper(yaml.SafeDumper):
    """Uses only ``[...]`` for lists and retains SafeDumper's type restrictions."""


def _represent_inline_sequence(dumper, values):
    """Create a YAML representation node with flow style applied to a list."""

    node = dumper.represent_list(values)
    node.flow_style = True
    return node


_InlineSequenceSafeDumper.add_representer(list, _represent_inline_sequence)


def copy_atomic_file(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    replace_existing: bool,
) -> Path:
    """Copy the original bytes of a small configuration file atomically from the same filesystem.

    Parameters
    ----------
    source_path, destination_path
        Paths to the original input and final snapshot. The parent directory of the final path
        must already exist.
    replace_existing
        An immutable snapshot is set to False; only intentionally updated files are set to True.

    Behavior
    --------
    Preserve comments and key order by copying the original YAML bytes to a temporary file.
    Flush the file with fsync and commit it with os.replace so that the configuration remains
    reproducible.
    """

    source = Path(source_path).expanduser().resolve()
    target = Path(destination_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if not target.parent.is_dir():
        raise FileNotFoundError(target.parent)
    if target.exists() and not replace_existing:
        raise FileExistsError(target)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".arcas-",
        suffix=".copy.tmp",
        dir=target.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with source.open("rb") as input_handle, handle:
            while chunk := input_handle.read(1024 * 1024):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.read_bytes() != source.read_bytes():
            raise RuntimeError("atomic file copy changed source bytes")
        if target.exists() and not replace_existing:
            raise FileExistsError(target)
        os.replace(temporary, target)
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def _plain_yaml_value(value: Any) -> Any:
    """Convert a MappingProxyType/tuple/Path into independent, safe_dump-compatible values."""

    if isinstance(value, Mapping):
        return {str(key): _plain_yaml_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_yaml_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_atomic_yaml(
    document_path: str | Path,
    document: Mapping[str, Any],
    *,
    replace_existing: bool,
    inline_sequences: bool = False,
) -> Path:
    """Commit a small YAML document by temporarily verifying it against a file and using os.replace.

    Parameters
    ----------
    document_path
        Final YAML path. The parent directory must already exist.
    document
        Manifest, config snapshot, submission, or runtime snapshot mapping.
    replace_existing
        Immutable documents specify ``False``, and state-transition documents specify ``True``.
    inline_sequences
        Displays a list as ``[a, b]`` in a human-readable small report. The default preserves
        the existing block representation, so the file representation of other manifests remains
        unchanged.

    Behavior
    --------
    Safely dumps to a temporary file within the same directory, performs fsync on the file,
    reads it back to verify the values are identical, then uses os.replace, and additionally
    performs fsync on the parent directory in supported environments.

    Returns
    -------
    The final committed :class:`pathlib.Path`.

    Raises
    ------
    Raises an error if the parent directory does not exist, the target is already immutable, or
    the YAML round-trip differs, without modifying the original.
    """

    if not isinstance(document, Mapping):
        raise TypeError("document must be a mapping")
    target = Path(document_path).expanduser().resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError(
            f"atomic YAML parent directory does not exist: {target.parent}"
        )
    if target.exists() and not replace_existing:
        raise FileExistsError(target)
    plain = _plain_yaml_value(document)

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".arcas-",
        suffix=".yaml.tmp",
        dir=target.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            yaml.dump(
                plain,
                handle,
                Dumper=(
                    _InlineSequenceSafeDumper if inline_sequences else yaml.SafeDumper
                ),
                sort_keys=False,
                allow_unicode=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
        with temporary.open("r", encoding="utf-8") as check_handle:
            checked = yaml.safe_load(check_handle)
        if checked != plain:
            raise RuntimeError("atomic YAML content changed during round trip")
        if target.exists() and not replace_existing:
            raise FileExistsError(target)
        os.replace(temporary, target)
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Some Lustre mounts do not support directory fsync. This is similar to filesystem
            # rename, which has already completed, and environment support is recorded
            # separately at runtime.
            pass
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target
