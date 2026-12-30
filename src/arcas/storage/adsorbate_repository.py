"""A repository that reads the trusted ``adsorbates.pkl`` from ARCAS."""

from __future__ import annotations

import pickle
import sysconfig
from pathlib import Path
from typing import Any

from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.config import file_sha256


def default_adsorbate_database_path() -> Path:
    """Return the path to the default adsorbate asset included in the development repository.

    Files are not created or downloaded; the repository creator verifies whether the path
    actually exists.
    """

    project_path = (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "databases"
        / "adsorbates"
        / "adsorbates.pkl"
    )
    if project_path.is_file():
        return project_path
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "arcas"
        / "assets"
        / "databases"
        / "adsorbates"
        / "adsorbates.pkl"
    )


class AdsorbateRepository:
    """Converts a 4-tuple pickle DB into an explicit :class:`Adsorbate` object.

    Parameters
    ----------
    path
        Pickle file in the format `{int_id: (Atoms, smiles, binding_indices, reaction_string)}`.
        If omitted, uses ARCAS default assets.

    Security
    --------
    Pickle can execute Python objects at the moment of reading. Only local ARCAS assets from
    trusted sources should be passed, and this class does not download files from the internet.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            default_adsorbate_database_path()
            if path is None
            else Path(path).expanduser().resolve()
        )
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._sha256: str | None = None
        self._records = self._load_and_validate()

    def _load_and_validate(self) -> dict[int, tuple[Any, ...]]:
        """Check whether the pickled data contains a numerical reference energy."""

        with self.path.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, dict):
            raise TypeError("adsorbate database root must be a dict")

        records: dict[int, tuple[Any, ...]] = {}
        for raw_id, record in loaded.items():
            if not isinstance(raw_id, int):
                raise TypeError(f"adsorbate ID must be int, got {raw_id!r}")
            if not isinstance(record, tuple) or len(record) != 4:
                raise ValueError(
                    "each adsorbate record must be a 4-tuple without reference energy; "
                    f"id={raw_id!r}"
                )
            atoms, smiles, binding_indices, reaction_string = record
            if not isinstance(atoms, Atoms):
                raise TypeError(f"record {raw_id} does not contain ase.Atoms")
            # Use the adsorbate generator's common validation unchanged even when loading from
            # DB.
            Adsorbate(
                atoms,
                binding_indices=binding_indices,
                smiles=smiles,
                reaction_string=reaction_string,
                adsorbate_id=raw_id,
            )
            records[raw_id] = record
        return records

    def __len__(self) -> int:
        """Return the number of adsorbates stored in the DB."""

        return len(self._records)

    @property
    def ids(self) -> tuple[int, ...]:
        """Return a tuple of available DB IDs in ascending order."""

        return tuple(sorted(self._records))

    @property
    def sha256(self) -> str:
        """Return the SHA-256 checksum of the current pickle asset file.

        On first access, the file is read and computed once, and cached within the same
        repository object. The manifest stores this value to prevent different adsorbate
        databases from silently mixing.
        """

        if self._sha256 is None:
            self._sha256 = file_sha256(self.path)
        return self._sha256

    def get(self, adsorbate_id: int) -> Adsorbate:
        """Return an independent Adsorbate copy given an integer ID."""

        try:
            atoms, smiles, binding_indices, reaction_string = self._records[
                int(adsorbate_id)
            ]
        except KeyError as exc:
            raise KeyError(f"unknown adsorbate_id: {adsorbate_id}") from exc
        return Adsorbate(
            atoms,
            binding_indices=binding_indices,
            smiles=smiles,
            reaction_string=reaction_string,
            adsorbate_id=int(adsorbate_id),
        )

    def get_by_smiles(self, smiles: str) -> Adsorbate:
        """Retrieve a single adsorbate by SMILES exact match.

        The legacy behavior of replacing missing SMILES with random adsorbates has been removed.
        Instead, clear errors are now raised for missing or duplicate entries, preventing users
        from computing structures with invalid inputs.
        """

        matches = [
            record_id
            for record_id, record in self._records.items()
            if record[1] == smiles
        ]
        if not matches:
            raise KeyError(f"unknown adsorbate smiles: {smiles!r}")
        if len(matches) != 1:
            raise ValueError(f"SMILES is not unique in adsorbate DB: {smiles!r}")
        return self.get(matches[0])
