"""Common checksum to verify the identity of asset files distributed with the package.

Why this belongs in ``config``
------------------------------
ARCAS reads asset files (model weights, adsorbate pickle DB, reference energy YAML, batch
profile YAML) across multiple layers and records in the provenance which files were read. The
provenance mechanism must be consistent regardless of the layer.

The ``config`` module is the only place where layers can be shared without breaking the
hierarchical structure; :mod:`arcas.config.loader` handles finding and reading package files,
while this module determines what kind of file it is.

How this differs from :func:`arcas.storage.atoms_fingerprint`
-------------------------------------------------------------
This module computes the checksum of disk-based files, while ``atoms_fingerprint`` computes the
checksum of ASE atom arrays in memory.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: Chunk size when reading the file in pieces rather than all at once. A value to avoid loading
#: large assets entirely into memory (e.g., ``omni.pth`` is about 296 MB).
_CHUNK_BYTES = 1024 * 1024


def file_sha256(path: str | Path, *, chunk_bytes: int = _CHUNK_BYTES) -> str:
    """Return the SHA-256 hex digest of the file content.

    Parameters
    ----------
    path
        Path to the file to read.
    chunk_bytes
        Number of bytes to read at a time. If not specified, reads in chunks of 1 MiB.

    Behavior
    --------
    Splits files into chunks for reading, ensuring memory usage remains constant regardless of
    file size. Prior to 2026-08-07, four modules implemented this functionality, some of which
    loaded the entire file into memory via ``read_bytes()``.

    Returns
    -------
    64-character hexadecimal string.

    Raises
    ------
    If the file does not exist, a FileNotFoundError is raised.
    """

    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    """Return the SHA-256 hex digest of a string's UTF-8 bytes.

    Parameters
    ----------
    value
        A string that might be too long to serve as a filename resembling a human-readable
        calculation/task ID.

    Behavior
    --------
    Ensures the same short filesystem key across queue claim, job directory, and result parts
    with the same ID. Does not use Python's ``hash()`` for persistent paths as it may vary per
    process.

    Returns
    -------
    64-character lowercase hexadecimal string.

    Raises
    ------
    A ``TypeError`` is raised if the input is not a string.
    """

    if not isinstance(value, str):
        raise TypeError("value must be a string")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
