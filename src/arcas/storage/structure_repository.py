"""ARCAS 구조 계보를 하나의 ASE DB에 손실 없이 저장하고 조회한다."""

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

# 과거 DB는 수정하지 않고 읽기 경계에서만 옛 타입과 ID 접두사를 해석한다.
STRUCTURE_SCHEMA_VERSION = 2
_LEGACY_SLAB_UNIT_TYPE = "primitive_plane"


def _storage_id_candidates(storage_id: str) -> tuple[str, ...]:
    """원본 DB를 재작성하지 않아도 새 ID로 과거 부모 계보를 읽기 위한 후보다."""

    prefix, separator, identifier = str(storage_id).partition(":")
    if separator and prefix in {"slab_unit", _LEGACY_SLAB_UNIT_TYPE}:
        return (f"slab_unit:{identifier}", f"{_LEGACY_SLAB_UNIT_TYPE}:{identifier}")
    return (str(storage_id),)


def _stored_structure_type(value: str) -> str:
    """legacy 타입을 객체 생성 직전에만 정식 용어로 정규화한다."""

    return "slab_unit" if value == _LEGACY_SLAB_UNIT_TYPE else value


def _restore_atom_arrays(atoms, payload: Mapping[str, Any]):
    """ASE DB가 직접 보존하지 못하는 string UID array까지 복원한다."""

    for name, values in payload.get("atom_arrays", {}).items():
        if name in {"numbers", "positions"}:
            continue
        if name in atoms.arrays:
            del atoms.arrays[name]
        atoms.new_array(str(name), np.asarray(values))
    return atoms


def _plain(value: Any) -> Any:
    """ASE DB의 JSON data에 저장 가능한 Python 기본형으로 변환한다."""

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
    """Bulk부터 Slab까지의 원본 구조와 부모 관계를 저장하는 ASE DB repository.

    입력값
    ------
    path
        구조 계보를 저장할 ASE SQLite 파일 경로다.
    create
        ``True``이면 아직 파일이 없어도 새 DB를 만들 수 있다. 부모 디렉터리는
        사용자가 명시적으로 준비해야 하며, 잘못된 경로를 조용히 만들지 않는다.

    저장 규칙
    ---------
    자식 구조를 저장하기 전에 바로 위 부모가 같은 DB에 있어야 한다. 기존 ID를
    덮어쓰지 않는다. 각 row에는 immutable ``StructureConfig`` snapshot도 저장하여
    이후 YAML이 바뀌더라도 생성 당시 설정으로 객체를 복원한다.
    """

    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file() and not create:
            raise FileNotFoundError(self.path)
        if create and not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)
        self.create = bool(create)

    def add(self, structure: StoredStructure) -> int:
        """구조 하나를 저장하고 새 ASE row ID를 반환한다."""

        storage_id, parent_storage_id, payload = self._record(structure)
        database = connect(self.path)
        if any(database.count(storage_id=value) for value in _storage_id_candidates(storage_id)):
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
        """사람이 읽을 수 있는 ``storage_id``로 구조 하나를 복원한다."""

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
        """``bulk_id``로 저장된 원본 Bulk를 읽는다."""

        result = self.get(self.bulk_storage_id(bulk_id))
        assert isinstance(result, Bulk)
        return result

    def get_oriented_bulk(self, oriented_bulk_id: str) -> OrientedBulk:
        """``oriented_bulk_id``로 OrientedBulk를 읽는다."""

        result = self.get(self.oriented_bulk_storage_id(oriented_bulk_id))
        assert isinstance(result, OrientedBulk)
        return result

    def get_slab_unit(self, surface_id: str) -> SlabUnit:
        """``surface_id``로 SlabUnit을 읽는다."""

        result = self.get(self.slab_unit_storage_id(surface_id))
        assert isinstance(result, SlabUnit)
        return result

    def get_slab(self, surface_id: str, purpose: SlabPurpose | str) -> Slab:
        """``surface_id``와 목적을 함께 지정하여 Slab을 읽는다."""

        result = self.get(self.slab_storage_id(surface_id, purpose))
        assert isinstance(result, Slab)
        return result

    def get_parent(self, structure_or_id: StoredStructure | str) -> StoredStructure | None:
        """바로 위의 저장된 원본 부모를 반환한다. Bulk에는 부모가 없어 ``None``이다."""

        storage_id = (
            structure_or_id
            if isinstance(structure_or_id, str)
            else self._record(structure_or_id)[0]
        )
        row = self._get_row(connect(self.path), storage_id)
        parent_id = row.get("parent_storage_id")
        return None if parent_id is None else self.get(str(parent_id))

    def get_root_bulk(self, structure_or_id: StoredStructure | str) -> Bulk:
        """부모 관계를 끝까지 따라가 생성 당시의 원본 Bulk를 반환한다."""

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
        """과거 저장 ID도 읽되 별도 row가 양쪽 이름을 쓰면 계보를 추측하지 않는다."""

        rows = [
            row
            for candidate in _storage_id_candidates(storage_id)
            for row in database.select(storage_id=candidate)
        ]
        if len(rows) > 1:
            raise ValueError(f"ambiguous stored structure ID or legacy alias: {storage_id}")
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
                raise ValueError("persistent OrientedBulk requires bulk_id and oriented_bulk_id")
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
            if structure.miller is None or structure.t_idx is None or structure.shift is None:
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
