"""Ensures that the two input formats (Parquet file, CSV folder) of the hull reference repository
produce the same indexing.

The existing Parquet tests must continue to pass unchanged when CSV support is enabled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arcas.storage.hull_reference_repository import HullReferenceRepository

# A minimal sample to create one hull for three chemical systems (Sr, Sb, Sb-Sr); the values are
# for format conversion verification and have no physical meaning. ``agm000000003`` has null
# energy and should be skipped in the parquet path.
_ROWS = (
    ("mp-000000001", "Sr", ("Sr",), -1.5, 0.0, "Sr"),
    ("mp-000000002", "Sb", ("Sb",), -4.0, 0.0, "Sb"),
    ("agm000000001", "Sb4Sr1", ("Sb", "Sr"), -3.5, 0.0, "Sb-Sr"),
    ("agm000000002", "Sb1Sr1", ("Sb", "Sr"), -2.0, 0.75, "Sb-Sr"),
    ("agm000000003", "Sb2Sr1", ("Sb", "Sr"), None, None, "Sb-Sr"),
)


def _write_parquet(path: Path) -> Path:
    table = pa.table(
        {
            "immutable_id": [row[0] for row in _ROWS],
            "composition": [row[1] for row in _ROWS],
            "elements": [list(row[2]) for row in _ROWS],
            "energy_per_atom_eV": pa.array(
                [row[3] for row in _ROWS], type=pa.float64()
            ),
            "e_above_hull_eVA": pa.array([row[4] for row in _ROWS], type=pa.float64()),
            "hull_system": [row[5] for row in _ROWS],
            # Hull calculation is not used, so its thermodynamic data is mixed in like a real
            # file.
            "source": ["mp", "mp", "agm", "agm", "agm"],
        }
    )
    pq.write_table(table, path)
    return path


def _write_csv_directory(directory: Path, *, reference_id: str = "test_ref_v1") -> Path:
    """Create a new reference folder format (`reference.csv` + `provenance.json`).

    The ``functional`` is specified as a string containing quotes (e.g., `"pbe"`) resembling a
    file path.
    """

    directory.mkdir(parents=True, exist_ok=True)
    lines = ["id,formula,system,natoms,energy,epa,functional,compatibility"]
    natoms = {"Sr": 1, "Sb": 1, "Sb4Sr1": 5, "Sb1Sr1": 2}
    for entry_id, formula, _elements, epa, _eah, system in _ROWS:
        if epa is None:
            continue  # The CSV reference has no row with null energy.
        count = natoms[formula]
        lines.append(
            f'{entry_id},{formula},{system},{count},{epa * count},{epa},"""pbe""",true'
        )
    (directory / "reference.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "provenance.json").write_text(
        json.dumps({"reference_id": reference_id, "counts": {"retained": 4}}),
        encoding="utf-8",
    )
    return directory


def _assert_index(repository: HullReferenceRepository) -> None:
    assert len(repository) == 4
    assert repository.hull_systems == 3
    assert repository.get("agm000000003") is None
    assert repository.get("missing") is None
    entry = repository.get("agm000000001")
    assert entry is not None
    assert entry.composition == "Sb4Sr1"
    assert entry.elements == ("Sb", "Sr")
    assert entry.energy_per_atom_eV == pytest.approx(-3.5)
    assert repository.missing_elemental_references(["Sr", "Sb"]) == ()
    assert repository.missing_elemental_references(["Sr", "Zn"]) == ("Zn",)
    entries = repository.entries_for_elements(["Sr", "Sb"])
    assert tuple(item.entry_id for item in entries) == (
        "agm000000001",
        "agm000000002",
        "mp-000000001",
        "mp-000000002",
    )
    assert tuple(item.entry_id for item in repository.entries_for_elements(["Sr"])) == (
        "mp-000000001",
    )


def test_parquet_reference_is_indexed_and_null_energy_rows_are_skipped(
    tmp_path,
) -> None:
    """Fix the indexing, lookup, and null skipping behavior for parquet paths (must remain identical
    whether CSV support is enabled or disabled).
    """

    repository = HullReferenceRepository(_write_parquet(tmp_path / "ref.parquet"))
    _assert_index(repository)
    assert repository.get("agm000000002").e_above_hull_eVA == pytest.approx(0.75)
    assert repository.path == tmp_path / "ref.parquet"


def test_missing_reference_path_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="ARCAS_HULL_REFERENCE"):
        HullReferenceRepository(tmp_path / "absent.parquet")


def test_parquet_reference_id_is_the_file_name(tmp_path) -> None:
    """Ensure that the `hull_reference_id` of results calculated by parquet is a valid file name."""

    repository = HullReferenceRepository(_write_parquet(tmp_path / "ref.parquet"))
    assert repository.reference_id == "ref.parquet"


def test_csv_directory_builds_the_same_index_as_parquet(tmp_path) -> None:
    """Return CSV and Parquet folders containing the same phase and ensure they produce identical query
    results for the same entry.
    """

    repository = HullReferenceRepository(_write_csv_directory(tmp_path / "ref"))
    _assert_index(repository)
    assert repository.get("agm000000002").e_above_hull_eVA is None
    assert repository.reference_id == "test_ref_v1"
    parquet = HullReferenceRepository(_write_parquet(tmp_path / "ref.parquet"))
    for entry_id in ("mp-000000001", "mp-000000002", "agm000000001", "agm000000002"):
        csv_entry = repository.get(entry_id)
        parquet_entry = parquet.get(entry_id)
        assert (csv_entry.composition, csv_entry.elements) == (
            parquet_entry.composition,
            parquet_entry.elements,
        )
        assert csv_entry.energy_per_atom_eV == pytest.approx(
            parquet_entry.energy_per_atom_eV
        )


def test_csv_directory_rejects_mixed_functional_or_incompatible_rows(tmp_path) -> None:
    """Reject reading if the functional is not one type or if compatibility is false."""

    directory = _write_csv_directory(tmp_path / "ref")
    csv_path = directory / "reference.csv"
    original = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(
        original + 'agm000000009,Sb3Sr1,Sb-Sr,4,-12.0,-3.0,"""rpbe""",true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="functional"):
        HullReferenceRepository(directory)
    csv_path.write_text(
        original + 'agm000000009,Sb3Sr1,Sb-Sr,4,-12.0,-3.0,"""pbe""",false\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="compatibility"):
        HullReferenceRepository(directory)


def test_csv_directory_requires_both_files(tmp_path) -> None:
    directory = _write_csv_directory(tmp_path / "ref")
    (directory / "provenance.json").unlink()
    with pytest.raises(FileNotFoundError, match="provenance.json"):
        HullReferenceRepository(directory)


def test_unknown_reference_format_is_rejected(tmp_path) -> None:
    other = tmp_path / "reference.csv"
    other.write_text("id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="parquet file or a directory"):
        HullReferenceRepository(other)
