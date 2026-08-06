"""입력 bulk를 조용히 변형하지 않고 보존하는 ARCAS Bulk 객체."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from ase import Atoms
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.structures.base import AtomicStructure
from arcas.structures.identifiers import with_atom_uids
from arcas.structures.settings import StructureConfig
from arcas.structures.symmetry import make_spacegroup_analyzer


class CellType(str, Enum):
    """사용자가 입력한 Bulk cell의 알려진 종류."""

    PRIMITIVE = "primitive"
    CONVENTIONAL = "conventional"
    UNKNOWN = "unknown"


class Standardization(str, Enum):
    """현재 Bulk 구조가 어떤 과정을 거쳐 만들어졌는지 나타낸다."""

    INPUT = "input"
    SPGLIB_PRIMITIVE = "spglib_primitive"
    SPGLIB_CONVENTIONAL = "spglib_conventional"


@dataclass(frozen=True, slots=True)
class BulkConfig:
    """Bulk validation과 symmetry 분석에 사용하는 설정.

    ``symprec_A``는 Cartesian 길이(Å), ``angle_tolerance_deg``는 격자각(degree)의
    허용 오차다. 두 값은 모든 ARCAS space-group 판정에 함께 전달된다.
    """

    symprec_A: float
    angle_tolerance_deg: float
    allow_missing_bulk_id_in_memory: bool
    require_bulk_id_on_persist: bool
    invalid_pbc: str

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "BulkConfig":
        """``configs/structures/bulk.yaml``에서 설정을 읽는다."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = default_config_path("structures/bulk.yaml") if path is None else Path(path)
        document = load_yaml_mapping(source)
        values = document.get("bulk")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'bulk' mapping: {source}")
        required = (
            "symprec_A",
            "angle_tolerance_deg",
            "allow_missing_bulk_id_in_memory",
            "require_bulk_id_on_persist",
            "invalid_pbc",
        )
        missing = [key for key in required if key not in values]
        if missing:
            raise ValueError(f"Missing bulk config keys {missing}: {source}")
        return cls(
            symprec_A=float(values["symprec_A"]),
            angle_tolerance_deg=float(values["angle_tolerance_deg"]),
            allow_missing_bulk_id_in_memory=bool(
                values["allow_missing_bulk_id_in_memory"]
            ),
            require_bulk_id_on_persist=bool(values["require_bulk_id_on_persist"]),
            invalid_pbc=str(values["invalid_pbc"]),
        )

    def __post_init__(self) -> None:
        if self.symprec_A <= 0.0:
            raise ValueError("symprec_A must be positive")
        if self.angle_tolerance_deg <= 0.0:
            raise ValueError("angle_tolerance_deg must be positive")
        if self.invalid_pbc != "raise":
            raise ValueError("the current Bulk contract only supports invalid_pbc='raise'")


class Bulk(AtomicStructure):
    """primitive/conventional 입력을 원형 그대로 보존하는 기준 bulk 구조."""

    structure_type = "bulk"

    def __init__(
        self,
        atoms: Atoms,
        *,
        bulk_id: str | None = None,
        cell_type: CellType | str = CellType.UNKNOWN,
        cell_type_source: str = "user",
        standardization: Standardization | str = Standardization.INPUT,
        metadata: Mapping[str, Any] | None = None,
        config: BulkConfig | None = None,
        structure_config: StructureConfig | None = None,
        uid_namespace: str | None = None,
        check: bool = True,
    ) -> None:
        """Bulk 객체를 만든다.

        입력값
        ------
        atoms
            3차원 주기 ASE ``Atoms``. 생성자는 cell을 표준화하지 않는다.
        bulk_id
            영구 bulk ID. 메모리 시험에서는 ``None``을 허용한다.
        cell_type
            ``primitive``, ``conventional`` 또는 ``unknown``.
        cell_type_source
            cell type을 누가 정했는지 나타내는 문자열. 예: ``user``, ``database``.
        standardization
            ``input`` 또는 명시적으로 수행한 spglib 표준화 종류.
        metadata
            DB 출처와 사용자 metadata.
        config
            validation/symmetry 설정. ``None``이면 기본 YAML을 읽는다.
        uid_namespace
            내부 atom UID prefix. 일반 사용자는 지정하지 않아도 된다.
        check
            ``True``이면 PBC, cell, 좌표와 중복 원자를 즉시 검사한다.
        """

        resolved_structure_config = structure_config or StructureConfig.from_yaml()
        if config is not None and config is not resolved_structure_config.bulk:
            resolved_structure_config = replace(resolved_structure_config, bulk=config)
        self.structure_config = resolved_structure_config
        self.config = resolved_structure_config.bulk
        self.bulk_id = str(bulk_id) if bulk_id is not None else None
        if self.bulk_id is None and not self.config.allow_missing_bulk_id_in_memory:
            raise ValueError("bulk_id is required by the selected BulkConfig")
        self.cell_type = CellType(cell_type)
        self.cell_type_source = str(cell_type_source)
        self.standardization = Standardization(standardization)

        prepared = atoms.copy()
        if self.bulk_id is not None:
            namespace = uid_namespace or f"{self.bulk_id}:{self.standardization.value}"
            prepared = with_atom_uids(
                prepared,
                namespace,
                config=self.structure_config.identity,
            )

        combined_metadata = dict(metadata or {})
        combined_metadata.update(
            {
                "bulk_id": self.bulk_id,
                "cell_type": self.cell_type.value,
                "cell_type_source": self.cell_type_source,
                "standardization": self.standardization.value,
                "symprec_A": self.config.symprec_A,
                "angle_tolerance_deg": self.config.angle_tolerance_deg,
            }
        )
        super().__init__(prepared, structure_id=self.bulk_id, metadata=combined_metadata)
        if check:
            self.validate()

    def validate(self) -> None:
        """Bulk의 3D PBC, cell, 좌표와 겹친 원자를 검사한다."""

        super().validate()
        atoms = self._atoms
        if not np.array_equal(np.asarray(atoms.pbc, dtype=bool), [True, True, True]):
            raise ValueError("a Bulk must have PBC=[True, True, True]")
        if not np.all(np.isfinite(atoms.cell.array)) or not np.all(
            np.isfinite(atoms.positions)
        ):
            raise ValueError("Bulk cell and positions must contain only finite numbers")
        validation = self.structure_config.validation
        if abs(float(np.linalg.det(atoms.cell.array))) <= validation.zero_volume_A3:
            raise ValueError("Bulk cell volume must be non-zero")

        fractional = atoms.get_scaled_positions(wrap=True)
        for first in range(len(atoms)):
            for second in range(first + 1, len(atoms)):
                delta = fractional[first] - fractional[second]
                delta -= np.round(delta)
                distance = float(np.linalg.norm(delta @ atoms.cell.array))
                if distance <= validation.duplicate_atom_tolerance_A:
                    raise ValueError(
                        "Bulk contains duplicate atoms at periodic-equivalent positions: "
                        f"indices {first} and {second}"
                    )

    def require_persistent_identity(self) -> None:
        """DB 저장 또는 surface ID 생성 전에 ``bulk_id``가 있는지 검사한다."""

        if self.config.require_bulk_id_on_persist and not self.bulk_id:
            raise ValueError("bulk_id is required before persisting a Bulk")

    def with_bulk_id(self, bulk_id: str) -> "Bulk":
        """ID 없는 메모리 Bulk에 ID를 부여한 새 객체를 반환한다."""

        return Bulk(
            self._atoms,
            bulk_id=bulk_id,
            cell_type=self.cell_type,
            cell_type_source=self.cell_type_source,
            standardization=self.standardization,
            metadata=self.metadata,
            structure_config=self.structure_config,
        )

    def to_conventional(self) -> "Bulk":
        """conventional standard working Bulk를 새 객체로 반환한다.

        입력 Bulk 자체는 바뀌지 않는다. Miller index는 이 반환 구조의 reciprocal
        basis를 기준으로 정의한다.
        """

        structure = AseAtomsAdaptor.get_structure(self._atoms)
        analyzer = make_spacegroup_analyzer(structure, config=self.config)
        conventional = analyzer.get_conventional_standard_structure()
        atoms = AseAtomsAdaptor.get_atoms(conventional)
        atoms.set_pbc(True)
        metadata = dict(self.metadata)
        metadata.update(
            {
                "parent_bulk_id": self.bulk_id,
                "source_cell_type": self.cell_type.value,
            }
        )
        namespace = f"{self.bulk_id}:conv" if self.bulk_id else None
        return Bulk(
            atoms,
            bulk_id=self.bulk_id,
            cell_type=CellType.CONVENTIONAL,
            cell_type_source="spglib",
            standardization=Standardization.SPGLIB_CONVENTIONAL,
            metadata=metadata,
            structure_config=self.structure_config,
            uid_namespace=namespace,
        )

    def to_primitive(self) -> "Bulk":
        """primitive standard Bulk를 새 객체로 반환한다."""

        structure = AseAtomsAdaptor.get_structure(self._atoms)
        analyzer = make_spacegroup_analyzer(structure, config=self.config)
        primitive = analyzer.get_primitive_standard_structure()
        atoms = AseAtomsAdaptor.get_atoms(primitive)
        atoms.set_pbc(True)
        metadata = dict(self.metadata)
        metadata.update(
            {
                "parent_bulk_id": self.bulk_id,
                "source_cell_type": self.cell_type.value,
            }
        )
        namespace = f"{self.bulk_id}:prim" if self.bulk_id else None
        return Bulk(
            atoms,
            bulk_id=self.bulk_id,
            cell_type=CellType.PRIMITIVE,
            cell_type_source="spglib",
            standardization=Standardization.SPGLIB_PRIMITIVE,
            metadata=metadata,
            structure_config=self.structure_config,
            uid_namespace=namespace,
        )

    def orient(
        self,
        miller: tuple[int, int, int],
        *,
        canonicalize_c_origin: bool | None = None,
        max_normal_search: int | None = None,
    ) -> "OrientedBulk":
        """현재 Bulk를 Miller-oriented 최소 주기 구조로 변환한다.

        Miller 기준은 입력 cell 종류와 관계없이 conventional standard working Bulk다.
        """

        from arcas.structures.orientation import build_oriented_bulk

        return build_oriented_bulk(
            self,
            miller,
            canonicalize_c_origin=canonicalize_c_origin,
            max_normal_search=max_normal_search,
            structure_config=self.structure_config,
        )


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk
