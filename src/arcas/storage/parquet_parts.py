"""Common functionality for safely reading and writing partitioned Parquet `part-*.parquet`
datasets.

The large-scale outputs (calculations, trajectories, adsorption manifests, properties) generated
by ARCAS are all in the form of "one directory + multiple ``part-<name>.parquet`` files". This
rule is implemented once here to be consistently applied at any level.

Key rules
---------
- **append-only**: Does not overwrite existing parts. Raises an error if a part with the same
  name already exists.
- Atomic commit: Write to a temporary file, re-read to verify schema/row count, then rename
  using ``os.replace``. Even if it crashes mid-process, no partially written data remains.
- **Name restriction**: Only safe characters allowed in the file system.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

#: Allowed characters for part name. Prevents path separators and hidden file prefixes.
PART_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_part_name(part_name: str) -> str:
    """Return whether the part name is safely valid in the file system.

    Parameters
    ----------
    part_name
        The `<name>` portion of the ``part-<name>.parquet`` file.

    Returns
    -------
    A string that has passed validation.

    Raises
    ------
    A ``ValueError`` is raised if the path separator, whitespace, or leading dot is present.
    """

    if not PART_NAME_PATTERN.fullmatch(part_name):
        raise ValueError("part_name contains unsupported filename characters")
    return part_name


def part_paths(directory: Path) -> tuple[Path, ...]:
    """Return all ``part-*.parquet`` files in the directory in lexicographic order.

    Parameters
    ----------
    directory
        Directory containing assembled parts.

    Returns
    -------
    A sorted tuple of :class:`pathlib.Path`. An empty tuple if the directory does not exist.
    """

    if not directory.is_dir():
        return ()
    return tuple(sorted(directory.glob("part-*.parquet")))


def write_temp_table(table: pa.Table, directory: Path) -> Path:
    """Write a temporary Parquet file in the target directory, read it back, and verify the schema and
    row count.

    Parameters
    ----------
    table
        Arrow ``Table`` to be recorded.
    directory
        Directory to create temporary files. The file system must be compatible with the final
        part so that `os.replace` operates atomically.

    Returns
    -------
    Temporary file path until verification is complete. The caller assigns a final name using
    ``os.replace``.
    """

    handle = tempfile.NamedTemporaryFile(
        prefix=".arcas-",
        suffix=".parquet.tmp",
        dir=directory,
        delete=False,
    )
    path = Path(handle.name)
    handle.close()
    try:
        pq.write_table(table, path, compression="snappy")
        checked = pq.read_table(path)
        if checked.schema.remove_metadata() != table.schema.remove_metadata():
            raise RuntimeError("temporary Parquet schema changed during round trip")
        if checked.num_rows != table.num_rows:
            raise RuntimeError("temporary Parquet row count changed during round trip")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def write_part(table: pa.Table, directory: Path, part_name: str) -> Path:
    """Record a new ``part-<part_name>.parquet`` file atomically.

    Parameters
    ----------
    table
        Arrow ``Table`` to be recorded.
    directory
        Directory containing parts. Must already exist.
    part_name
        Part name. If a part with the same name already exists, it is not overwritten and an
        error is raised.

    Returns
    -------
    Path to the final part file.

    Raises
    ------
    Raises ``FileExistsError`` if the name already exists, ``ValueError`` if the name is unsafe.
    """

    validate_part_name(part_name)
    target = directory / f"part-{part_name}.parquet"
    if target.exists():
        raise FileExistsError(f"part already exists: {target}")
    temporary = write_temp_table(table, directory)
    try:
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def read_dataset(directory: Path, schema: pa.Schema | None = None) -> pa.Table:
    """Read all parts of the directory into a single Table.

    Parameters
    ----------
    directory
        Directory containing assembled parts.
    schema
        Schema of an empty Table returned when no part exists. If None, an empty Table cannot be
        created, thus an error is raised when no part exists.

    Returns
    -------
    A pyarrow ``Table`` assembled from all parts.
    """

    paths = part_paths(directory)
    if not paths:
        if schema is None:
            raise FileNotFoundError(f"no part-*.parquet under {directory}")
        return schema.empty_table()
    return pa.concat_tables([pq.read_table(path) for path in paths])
