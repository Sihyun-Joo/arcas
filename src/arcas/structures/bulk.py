"""ARCAS Bulk object that preserves the input bulk without silently modifying it."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from ase import Atoms
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.structures.base import AtomicStructure
from arcas.structures.structure_config import BulkConfig, StructureConfig
from arcas.structures.structure_identifiers import with_atom_uids
from arcas.structures.symmetry import make_spacegroup_analyzer


class CellType(str, Enum):
    """Known types of bulk cell specified by the user."""

    PRIMITIVE = "primitive"
    CONVENTIONAL = "conventional"
    UNKNOWN = "unknown"


class Standardization(str, Enum):
    """A record of the process by which the bulk structure was formed."""

    INPUT = "input"
    SPGLIB_PRIMITIVE = "spglib_primitive"
    SPGLIB_CONVENTIONAL = "spglib_conventional"


class Bulk(AtomicStructure):
    """A bulk structure reference that preserves primitive/conventional input as is."""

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
        """Create a Bulk object.

        Parameters
        ----------
        atoms
            3D periodic ASE :class:`Atoms`. The constructor does not normalize the cell.
        bulk_id
            Permanent bulk ID. None is allowed during memory testing.
        cell_type
            'primitive', 'conventional', or 'unknown'
        cell_type_source
            String indicating who determined the cell type. Example: ``user``, ``database``.
        standardization
            'input' or explicitly specified spglib standardization type.
        metadata
            Source of the database and user metadata.
        config
            Validation/symmetry setting. Reads the default YAML if None.
        uid_namespace
            Internal atom UID prefix. Users in general do not need to specify this.
        check
            If True, performs immediate checks for periodic boundary conditions, cell,
            coordinates, and duplicate atoms.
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
        super().__init__(
            prepared, structure_id=self.bulk_id, metadata=combined_metadata
        )
        if check:
            self.validate()

    def validate(self) -> None:
        """Check for atoms overlapping with the slab's 3D PBC, cell, and coordinates."""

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
        """Check whether `bulk_id` exists before saving to DB or generating a surface ID."""

        if self.config.require_bulk_id_on_persist and not self.bulk_id:
            raise ValueError("bulk_id is required before persisting a Bulk")

    def with_bulk_id(self, bulk_id: str) -> "Bulk":
        """Return a new object with an ID assigned to the memory region of a bulk material."""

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
        """Return a new object representing the conventional standard working bulk.

        The input bulk remains unchanged. The Miller indices are defined with respect to the
        reciprocal basis of the returned structure.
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
        """Return a new object of the primitive standard Bulk."""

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
        """Convert the current Bulk to a Miller-oriented minimum periodic structure.

        The Miller standard is a conventional bulk reference regardless of the input cell type.
        """

        from arcas.structures.orientation import build_oriented_bulk

        return build_oriented_bulk(
            self,
            miller,
            canonicalize_c_origin=canonicalize_c_origin,
            max_normal_search=max_normal_search,
            structure_config=self.structure_config,
        )


if TYPE_CHECKING:
    from arcas.structures.oriented_bulk import OrientedBulk
