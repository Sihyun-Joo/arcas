"""Saves and retrieves ARCAS structure evolution into a single ASE database without loss."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from ase.db import connect

from arcas.structures import (
    Bulk,
    CellType,
    OrientedBulk,
    Slab,
    SlabPurpose,
    SlabUnit,
    Standardization,
    StructureConfig,
)

StoredStructure = Bulk | OrientedBulk | SlabUnit | Slab

# Previous DBs are interpreted only at read boundaries without modification, parsing old types
# and ID prefixes.
STRUCTURE_SCHEMA_VERSION = 2
_LEGACY_SLAB_UNIT_TYPE = "primitive_plane"


def _storage_id_candidates(storage_id: str) -> tuple[str, ...]:
    """Read past parent lineage for a new ID without rewriting the original database."""

    prefix, separator, identifier = str(storage_id).partition(":")
    if separator and prefix in {"slab_unit", _LEGACY_SLAB_UNIT_TYPE}:
        return (f"slab_unit:{identifier}", f"{_LEGACY_SLAB_UNIT_TYPE}:{identifier}")
    return (str(storage_id),)


def _stored_structure_type(value: str) -> str:
    """Normalize the legacy type to official terminology only at the moment of object creation."""

    return "slab_unit" if value == _LEGACY_SLAB_UNIT_TYPE else value


def _restore_atom_arrays(atoms, payload: Mapping[str, Any]):
    """Restore ASE DB cannot directly preserve string UID array to its original form."""

    for name, values in payload.get("atom_arrays", {}).items():
        if name in {"numbers", "positions"}:
            continue
        if name in atoms.arrays:
            del atoms.arrays[name]
        atoms.new_array(str(name), np.asarray(values))
    return atoms


def _plain(value: Any) -> Any:
    """Convert ASE DB's JSON data to native Python types."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"metadata value is not serializable: {type(value).__name__}")


class AseStructureRepository:
    """A ASE DB repository storing original structures from bulk to slab with parent-child
    relationships.

    Parameters
    ----------
    path
        Path to an ASE SQLite file to store the structural history.
    create
        If True, a new database can be created even if the file does not exist yet. The parent
        directory must be explicitly prepared by the user, and invalid paths are not created
        silently.

    Storage rules
    -------------
    Before storing a child structure, the parent must exist in the same database. Existing IDs
    are not overwritten. Each row also stores an immutable ``StructureConfig`` snapshot to
    restore the object to its original configuration even if the YAML changes later.
    """

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file() and not create:
            raise FileNotFoundError(self.path)
        if create and not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)
        self.create = bool(create)

    def add(self, structure: StoredStructure) -> int:
        """Save the structure and return a new ASE row ID."""

        storage_id, parent_storage_id, payload = self._record(structure)
        database = connect(self.path)
        if any(
            database.count(storage_id=value)
            for value in _storage_id_candidates(storage_id)
        ):
            raise ValueError(f"structure already exists in ASE DB: {storage_id}")
        if parent_storage_id is not None:
            try:
                self._get_row(database, parent_storage_id)
            except KeyError as exc:
                raise ValueError(
                    "parent structure must be stored first: "
                    f"{parent_storage_id} -> {storage_id}"
                ) from exc
        key_values: dict[str, str] = {
            "storage_id": storage_id,
            "structure_type": structure.structure_type,
        }
        if parent_storage_id is not None:
            key_values["parent_storage_id"] = parent_storage_id
        if isinstance(structure, Slab):
            key_values["slab_purpose"] = structure.purpose.value
        return int(
            database.write(
                structure.to_atoms(),
                data={"arcas": _plain(payload)},
                **key_values,
            )
        )

    save = add

    def get(self, storage_id: str) -> StoredStructure:
        """Restore a structure into a human-readable `storage_id`."""

        database = connect(self.path)
        row = self._get_row(database, storage_id)
        payload = dict(row.data["arcas"])
        schema_version = int(payload.get("schema_version", 1))
        if schema_version not in {1, STRUCTURE_SCHEMA_VERSION}:
            raise ValueError(f"unsupported structure schema version: {schema_version}")
        structure_type = _stored_structure_type(str(row.structure_type))
        config = StructureConfig.from_dict(payload["structure_config"])
        atoms = _restore_atom_arrays(row.toatoms(), payload)
        metadata = payload.get("metadata", {})

        if structure_type == "bulk":
            return Bulk(
                atoms,
                bulk_id=payload["bulk_id"],
                cell_type=CellType(payload["cell_type"]),
                cell_type_source=payload["cell_type_source"],
                standardization=Standardization(payload["standardization"]),
                metadata=metadata,
                structure_config=config,
            )
        if structure_type == "oriented_bulk":
            parent = self.get(str(row.parent_storage_id))
            if not isinstance(parent, Bulk):
                raise TypeError("OrientedBulk parent row is not a Bulk")
            working_bulk = parent.to_conventional()
            return OrientedBulk(
                atoms,
                bulk_id=payload["bulk_id"],
                oriented_bulk_id=payload["oriented_bulk_id"],
                miller=tuple(payload["miller"]),
                lattice_transform=np.asarray(payload["lattice_transform"], dtype=int),
                reduction_transform=np.asarray(
                    payload["reduction_transform"], dtype=float
                ),
                cartesian_rotation=np.asarray(
                    payload["cartesian_rotation"], dtype=float
                ),
                c_origin_shift=float(payload["c_origin_shift"]),
                working_bulk=working_bulk,
                metadata=metadata,
                structure_config=config,
            )
        if structure_type == "slab_unit":
            parent = self.get(str(row.parent_storage_id))
            if not isinstance(parent, OrientedBulk):
                raise TypeError("SlabUnit parent row is not an OrientedBulk")
            return SlabUnit(
                atoms,
                surface_id=payload["surface_id"],
                bulk_id=payload["bulk_id"],
                oriented_bulk_id=payload["oriented_bulk_id"],
                miller=tuple(payload["miller"]),
                t_idx=int(payload["t_idx"]),
                shift=float(payload["shift"]),
                metadata=metadata,
                structure_config=config,
            )
        if structure_type == "slab":
            parent = self.get(str(row.parent_storage_id))
            if not isinstance(parent, SlabUnit):
                raise TypeError("Slab parent row is not a SlabUnit")
            return Slab(
                atoms,
                purpose=SlabPurpose(payload["purpose"]),
                surface_id=payload["surface_id"],
                parent_structure_id=payload["parent_structure_id"],
                repeat=tuple(payload["repeat"]),
                vacuum_A=float(payload["vacuum_A"]),
                metadata=metadata,
                structure_config=config,
            )
        raise ValueError(f"unknown stored structure_type: {structure_type!r}")

    def get_bulk(self, bulk_id: str) -> Bulk:
        """Read the original Bulk stored under ``bulk_id``."""

        result = self.get(self.bulk_storage_id(bulk_id))
        assert isinstance(result, Bulk)
        return result

    def get_oriented_bulk(self, oriented_bulk_id: str) -> OrientedBulk:
        """Read an OrientedBulk from ``oriented_bulk_id``."""

        result = self.get(self.oriented_bulk_storage_id(oriented_bulk_id))
        assert isinstance(result, OrientedBulk)
        return result

    def get_slab_unit(self, surface_id: str) -> SlabUnit:
        """Read the SlabUnit by surface_id."""

        result = self.get(self.slab_unit_storage_id(surface_id))
        assert isinstance(result, SlabUnit)
        return result

    def get_slab(self, surface_id: str, purpose: SlabPurpose | str) -> Slab:
        """Read a slab specified by surface_id and purpose."""

        result = self.get(self.slab_storage_id(surface_id, purpose))
        assert isinstance(result, Slab)
        return result

    def get_parent(
        self, structure_or_id: StoredStructure | str
    ) -> StoredStructure | None:
        """Return the stored original parent above. Bulk has no parent and is None."""

        storage_id = (
            structure_or_id
            if isinstance(structure_or_id, str)
            else self._record(structure_or_id)[0]
        )
        row = self._get_row(connect(self.path), storage_id)
        parent_id = row.get("parent_storage_id")
        return None if parent_id is None else self.get(str(parent_id))

    def get_root_bulk(self, structure_or_id: StoredStructure | str) -> Bulk:
        """Return the original Bulk created at generation by following the parent relationship to the end."""

        current = (
            self.get(structure_or_id)
            if isinstance(structure_or_id, str)
            else structure_or_id
        )
        while not isinstance(current, Bulk):
            parent = self.get_parent(current)
            if parent is None:
                raise ValueError("stored parent chain ended before reaching a Bulk")
            current = parent
        return current

    @staticmethod
    def _get_row(database, storage_id: str):
        """Read past stored IDs but do not infer lineage if separate rows contain both names."""

        rows = [
            row
            for candidate in _storage_id_candidates(storage_id)
            for row in database.select(storage_id=candidate)
        ]
        if len(rows) > 1:
            raise ValueError(
                f"ambiguous stored structure ID or legacy alias: {storage_id}"
            )
        if rows:
            return rows[0]
        raise KeyError(f"no stored structure with ID: {storage_id}")

    @staticmethod
    def bulk_storage_id(bulk_id: str) -> str:
        return f"bulk:{bulk_id}"

    @staticmethod
    def oriented_bulk_storage_id(oriented_bulk_id: str) -> str:
        return f"oriented_bulk:{oriented_bulk_id}"

    @staticmethod
    def slab_unit_storage_id(surface_id: str) -> str:
        return f"slab_unit:{surface_id}"

    @staticmethod
    def slab_storage_id(surface_id: str, purpose: SlabPurpose | str) -> str:
        return f"slab:{SlabPurpose(purpose).value}:{surface_id}"

    def _record(
        self,
        structure: StoredStructure,
    ) -> tuple[str, str | None, dict[str, Any]]:
        common = {
            "schema_version": STRUCTURE_SCHEMA_VERSION,
            "metadata": structure.metadata,
            "structure_config": structure.structure_config.to_dict(),
            "atom_arrays": {
                name: values
                for name, values in structure.to_atoms(copy=False).arrays.items()
                if name not in {"numbers", "positions"}
            },
        }
        if isinstance(structure, Bulk):
            structure.require_persistent_identity()
            assert structure.bulk_id is not None
            return (
                self.bulk_storage_id(structure.bulk_id),
                None,
                {
                    **common,
                    "bulk_id": structure.bulk_id,
                    "cell_type": structure.cell_type.value,
                    "cell_type_source": structure.cell_type_source,
                    "standardization": structure.standardization.value,
                },
            )
        if isinstance(structure, OrientedBulk):
            if not structure.bulk_id or not structure.oriented_bulk_id:
                raise ValueError(
                    "persistent OrientedBulk requires bulk_id and oriented_bulk_id"
                )
            return (
                self.oriented_bulk_storage_id(structure.oriented_bulk_id),
                self.bulk_storage_id(structure.bulk_id),
                {
                    **common,
                    "bulk_id": structure.bulk_id,
                    "oriented_bulk_id": structure.oriented_bulk_id,
                    "miller": structure.miller,
                    "lattice_transform": structure.lattice_transform,
                    "reduction_transform": structure.reduction_transform,
                    "cartesian_rotation": structure.cartesian_rotation,
                    "c_origin_shift": structure.c_origin_shift,
                },
            )
        if isinstance(structure, SlabUnit):
            if not structure.surface_id or not structure.oriented_bulk_id:
                raise ValueError(
                    "persistent SlabUnit requires surface_id and oriented_bulk_id"
                )
            if (
                structure.miller is None
                or structure.t_idx is None
                or structure.shift is None
            ):
                raise ValueError("persistent SlabUnit requires miller, t_idx and shift")
            return (
                self.slab_unit_storage_id(structure.surface_id),
                self.oriented_bulk_storage_id(structure.oriented_bulk_id),
                {
                    **common,
                    "surface_id": structure.surface_id,
                    "bulk_id": structure.bulk_id,
                    "oriented_bulk_id": structure.oriented_bulk_id,
                    "miller": structure.miller,
                    "t_idx": structure.t_idx,
                    "shift": structure.shift,
                },
            )
        if isinstance(structure, Slab):
            if not structure.surface_id or not structure.parent_structure_id:
                raise ValueError(
                    "persistent Slab requires surface_id and parent_structure_id"
                )
            return (
                self.slab_storage_id(structure.surface_id, structure.purpose),
                self.slab_unit_storage_id(structure.parent_structure_id),
                {
                    **common,
                    "purpose": structure.purpose.value,
                    "surface_id": structure.surface_id,
                    "parent_structure_id": structure.parent_structure_id,
                    "repeat": structure.repeat,
                    "vacuum_A": structure.vacuum_A,
                },
            )
        raise TypeError(f"unsupported structure type: {type(structure).__name__}")
