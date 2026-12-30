from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk as ase_bulk
from ase.db import connect

from arcas.storage import AseBulkRepository
from arcas.structures import Bulk, Standardization


def test_repository_requires_bulk_id_before_save_and_rejects_duplicate(
    tmp_path,
) -> None:
    path = tmp_path / "new_bulk.db"
    repository = AseBulkRepository(path, create=True)
    anonymous = Bulk(ase_bulk("Cu", "fcc", a=3.6), cell_type="primitive")

    with pytest.raises(ValueError, match="bulk_id is required"):
        repository.add(anonymous)

    identified = anonymous.with_bulk_id("cu")
    assert repository.add(identified) == 1
    assert repository.get(bulk_id="cu").bulk_id == "cu"
    with pytest.raises(ValueError, match="already exists"):
        repository.add(identified)


def test_repository_round_trip_preserves_bulk_provenance(tmp_path) -> None:
    """Ensure that the bulk's provenance fields are identical before and after storage in the basic DB
    key.
    """

    path = tmp_path / "round_trip.db"
    repository = AseBulkRepository(path, create=True)
    source = Bulk(
        ase_bulk("Cu", "fcc", a=3.6),
        bulk_id="cu-conventional",
        cell_type="conventional",
        cell_type_source="spglib",
        standardization=Standardization.SPGLIB_CONVENTIONAL,
    )

    repository.add(source)
    restored = repository.get(bulk_id=source.bulk_id)

    assert restored.cell_type is source.cell_type
    assert restored.cell_type_source == source.cell_type_source
    assert restored.standardization is source.standardization
    assert np.array_equal(restored.to_atoms().numbers, source.to_atoms().numbers)
    assert np.array_equal(restored.to_atoms().positions, source.to_atoms().positions)
    assert np.array_equal(restored.to_atoms().cell.array, source.to_atoms().cell.array)


def test_repository_round_trip_uses_custom_cell_type_key(tmp_path) -> None:
    """Use a custom key that is consistently used for both storage and retrieval."""

    path = tmp_path / "custom_key.db"
    repository = AseBulkRepository(
        path,
        create=True,
        cell_type_key="bulk_cell_kind",
    )
    source = Bulk(
        ase_bulk("Cu", "fcc", a=3.6),
        bulk_id="cu-custom-key",
        cell_type="primitive",
        cell_type_source="user_schema",
        standardization=Standardization.SPGLIB_PRIMITIVE,
    )

    row_id = repository.add(source)
    stored_values = dict(connect(path).get(id=row_id).key_value_pairs)
    restored = repository.get(row_id=row_id)

    assert stored_values["bulk_cell_kind"] == "primitive"
    assert "cell_type" not in stored_values
    assert restored.cell_type is source.cell_type
    assert restored.cell_type_source == source.cell_type_source
    assert restored.standardization is source.standardization


def test_repository_without_cell_type_key_requires_matching_default(tmp_path) -> None:
    """Save only exactly recoverable Bulk structures with a default if no cell type column is present."""

    path = tmp_path / "without_cell_type_key.db"
    repository = AseBulkRepository(
        path,
        create=True,
        cell_type_key=None,
        default_cell_type="conventional",
    )
    source = Bulk(
        ase_bulk("Cu", "fcc", a=3.6),
        bulk_id="cu-no-cell-key",
        cell_type="conventional",
        cell_type_source="database_contract",
        standardization=Standardization.SPGLIB_CONVENTIONAL,
    )
    repository.add(source)
    restored = repository.get(bulk_id=source.bulk_id)
    assert restored.cell_type is source.cell_type
    assert restored.cell_type_source == source.cell_type_source
    assert restored.standardization is source.standardization

    incompatible = Bulk(
        ase_bulk("Al", "fcc", a=4.0),
        bulk_id="al-primitive",
        cell_type="primitive",
    )
    with pytest.raises(ValueError, match="cell_type_key=None"):
        repository.add(incompatible)
