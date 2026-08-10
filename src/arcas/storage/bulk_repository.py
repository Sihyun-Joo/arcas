"""ASE DB row를 읽어 순수 :class:`arcas.structures.Bulk`로 변환한다."""

from __future__ import annotations

from pathlib import Path

from ase.db import connect

from arcas.structures.bulk import Bulk, CellType, Standardization
from arcas.structures.structure_config import BulkConfig, StructureConfig


class AseBulkRepository:
    """특정 ASE bulk DB의 읽기 책임을 담당한다.

    DB path와 row ID는 이 객체가 처리하며 ``Bulk`` 생성자에는 전달하지 않는다.
    읽기와 신규 row 추가를 제공한다. 기존 row를 조용히 덮어쓰지는 않는다.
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
        """ASE DB repository를 만든다.

        입력값
        ------
        path
            읽을 ASE SQLite DB 경로.
        bulk_id_key
            row metadata에서 bulk ID를 찾을 key.
        cell_type_key
            DB가 cell type을 저장했다면 그 key. 없으면 ``None``.
        default_cell_type
            row에 cell type이 없을 때 이 DB 전체에 적용할 알려진 cell type.
        config
            생성된 Bulk에 적용할 validation 설정.
        create
            ``True``이면 아직 없는 DB path에 첫 Bulk를 저장할 수 있다. 부모
            디렉터리는 자동으로 만들지 않는다.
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
        """row ID 또는 bulk ID로 하나의 Bulk를 읽는다.

        ``row_id``와 ``bulk_id`` 중 정확히 하나만 지정해야 한다.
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
        # 새 ARCAS row는 원래 provenance를 그대로 복원합니다. 두 필드가 없던
        # legacy DB만 이전의 명시적인 fallback을 사용합니다.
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
        """새 Bulk row를 저장하고 ASE row ID를 반환한다.

        ``bulk_id``가 없으면 저장 전에 오류로 중단한다. 같은 ``bulk_id``가 이미
        있으면 덮어쓰지 않고 ``ValueError``를 발생시킨다.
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
            # ``None``은 이 DB가 cell type column을 갖지 않는다는 뜻입니다.
            # 이 경우 repository default로 정확히 복원할 수 있는 Bulk만 저장합니다.
            if bulk.cell_type is not self.default_cell_type:
                raise ValueError(
                    "cannot persist this Bulk with cell_type_key=None: "
                    f"bulk cell_type={bulk.cell_type.value!r}, "
                    f"repository default={self.default_cell_type.value!r}"
                )
        else:
            values[self.cell_type_key] = bulk.cell_type.value
        return int(database.write(bulk.to_atoms(), **values))
