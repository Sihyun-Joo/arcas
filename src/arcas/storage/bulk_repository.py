"""Reads an ASE DB row and converts it into a pure :class:`arcas.structures.Bulk`."""

from __future__ import annotations

from pathlib import Path

from ase.db import connect

from arcas.structures.bulk import Bulk, CellType, Standardization
from arcas.structures.structure_config import BulkConfig, StructureConfig


class AseBulkRepository:
    """Responsible for reading a specific ASE bulk database.

    The DB path and row ID are handled by this object and are not passed to the ``Bulk``
    constructor. It provides read and new row insertion capabilities without silently
    overwriting existing rows.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        bulk_id_key: str = "bulk_id",
        cell_type_key: str | None = "cell_type",
        default_cell_type: CellType | str = CellType.UNKNOWN,
        config: BulkConfig | None = None,
        structure_config: StructureConfig | None = None,
        create: bool = False,
    ) -> None:
        """Create an ASE DB repository.

        Parameters
        ----------
        path
            Path to the ASE SQLite database to read.
        bulk_id_key
            Key to find the bulk ID in row metadata.
        cell_type_key
            If the database stores the cell type, then the corresponding key; otherwise, None.
        default_cell_type
            Cell type applied to the entire database when no cell type is specified for a row.
        config
            Validation settings to apply to the generated Bulk.
        create
            If True, a bulk can be saved to a DB path that does not yet exist. Parent
            directories are not automatically created.
        """

        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file() and not create:
            raise FileNotFoundError(self.path)
        if create and not self.path.parent.is_dir():
            raise FileNotFoundError(self.path.parent)
        self.bulk_id_key = str(bulk_id_key)
        self.cell_type_key = None if cell_type_key is None else str(cell_type_key)
        if not self.bulk_id_key:
            raise ValueError("bulk_id_key must be a non-empty string")
        if self.cell_type_key == "":
            raise ValueError("cell_type_key must be a non-empty string or None")
        reserved_keys = {self.bulk_id_key, "cell_type_source", "standardization"}
        if self.cell_type_key is not None and self.cell_type_key in reserved_keys:
            raise ValueError(
                "cell_type_key must differ from bulk_id_key, "
                "'cell_type_source', and 'standardization'"
            )
        self.default_cell_type = CellType(default_cell_type)
        self.structure_config = structure_config or StructureConfig.from_yaml()
        self.config = config or self.structure_config.bulk
        if config is not None and config is not self.structure_config.bulk:
            from dataclasses import replace

            self.structure_config = replace(self.structure_config, bulk=config)
        self.create = bool(create)

    def get(
        self,
        *,
        row_id: int | None = None,
        bulk_id: str | None = None,
    ) -> Bulk:
        """Read a Bulk by row ID or bulk ID.

        Exactly one of ``row_id`` or ``bulk_id`` must be specified.
        """

        if (row_id is None) == (bulk_id is None):
            raise ValueError("provide exactly one of row_id or bulk_id")
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        database = connect(self.path)
        if row_id is not None:
            row = database.get(id=int(row_id))
        else:
            row = database.get(**{self.bulk_id_key: str(bulk_id)})

        values = dict(row.key_value_pairs)
        resolved_bulk_id = values.get(self.bulk_id_key, bulk_id)
        if self.cell_type_key and self.cell_type_key in values:
            cell_type = CellType(values[self.cell_type_key])
            fallback_cell_type_source = f"database:{self.cell_type_key}"
        else:
            cell_type = self.default_cell_type
            fallback_cell_type_source = "repository_default"
        # A new ARCAS row preserves the original provenance unchanged. Legacy DBs lacking the
        # two fields use the previous explicit fallback.
        cell_type_source = str(
            values.get("cell_type_source", fallback_cell_type_source)
        )
        standardization = Standardization(
            values.get("standardization", Standardization.INPUT.value)
        )

        metadata = dict(values)
        metadata.update(
            {
                "source_db_path": str(self.path),
                "source_row_id": int(row.id),
            }
        )
        return Bulk(
            row.toatoms(),
            bulk_id=str(resolved_bulk_id) if resolved_bulk_id is not None else None,
            cell_type=cell_type,
            cell_type_source=cell_type_source,
            standardization=standardization,
            metadata=metadata,
            structure_config=self.structure_config,
        )

    def add(self, bulk: Bulk) -> int:
        """Store a new Bulk row and return the ASE row ID.

        Raises an error if no `bulk_id` is provided. If a `bulk_id` already exists, it does not
        overwrite and instead raises a `ValueError`.
        """

        if not isinstance(bulk, Bulk):
            raise TypeError(f"bulk must be Bulk, got {type(bulk).__name__}")
        bulk.require_persistent_identity()
        database = connect(self.path)
        assert bulk.bulk_id is not None
        if database.count(**{self.bulk_id_key: bulk.bulk_id}) > 0:
            raise ValueError(f"bulk_id already exists in ASE DB: {bulk.bulk_id}")
        values: dict[str, str] = {
            self.bulk_id_key: bulk.bulk_id,
            "cell_type_source": bulk.cell_type_source,
            "standardization": bulk.standardization.value,
        }
        if self.cell_type_key is None:
            # None indicates that this DB does not have a cell type column; in this case, only
            # bulk configurations can be stored, exactly recovering the repository default.
            if bulk.cell_type is not self.default_cell_type:
                raise ValueError(
                    "cannot persist this Bulk with cell_type_key=None: "
                    f"bulk cell_type={bulk.cell_type.value!r}, "
                    f"repository default={self.default_cell_type.value!r}"
                )
        else:
            values[self.cell_type_key] = bulk.cell_type.value
        return int(database.write(bulk.to_atoms(), **values))
