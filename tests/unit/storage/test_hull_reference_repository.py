"""hull reference 저장소의 두 입력 형식(parquet 파일, CSV 폴더)이 같은 색인을 만드는지 고정한다.

parquet 테스트는 CSV 지원을 추가하기 **전**에 먼저 작성했고, 변경 후에도 수정 없이 통과해야 한다
(`docs/decisions/HULL_REFERENCE_CSV_UPDATE_PLAN.md` §7-1).
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arcas.storage.hull_reference_repository import HullReferenceRepository

# 세 화학계(Sr, Sb, Sb-Sr)로 hull 하나를 만들 수 있는 최소 표본. 값은 형식 변환 검증용이며
# 물리적 의미는 없다. ``agm000000003``은 에너지가 null이라 parquet 경로에서 건너뛰어야 한다.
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
            # hull 계산에 쓰지 않는 열도 실제 파일처럼 섞어 둔다.
            "source": ["mp", "mp", "agm", "agm", "agm"],
        }
    )
    pq.write_table(table, path)
    return path


def _write_csv_directory(directory: Path, *, reference_id: str = "test_ref_v1") -> Path:
    """새 reference 폴더 형식(``reference.csv`` + ``provenance.json``)을 만든다.

    ``functional`` 열은 실제 파일처럼 따옴표가 포함된 문자열(``"pbe"``)로 쓴다.
    """

    directory.mkdir(parents=True, exist_ok=True)
    lines = ["id,formula,system,natoms,energy,epa,functional,compatibility"]
    natoms = {"Sr": 1, "Sb": 1, "Sb4Sr1": 5, "Sb1Sr1": 2}
    for entry_id, formula, _elements, epa, _eah, system in _ROWS:
        if epa is None:
            continue  # CSV reference에는 null 에너지 행이 없다.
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
    """parquet 경로의 색인·조회·null 건너뛰기를 고정한다 (CSV 지원 전후 동일해야 한다)."""

    repository = HullReferenceRepository(_write_parquet(tmp_path / "ref.parquet"))
    _assert_index(repository)
    assert repository.get("agm000000002").e_above_hull_eVA == pytest.approx(0.75)
    assert repository.path == tmp_path / "ref.parquet"


def test_missing_reference_path_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="ARCAS_HULL_REFERENCE"):
        HullReferenceRepository(tmp_path / "absent.parquet")


def test_parquet_reference_id_is_the_file_name(tmp_path) -> None:
    """parquet으로 계산한 결과의 ``hull_reference_id``는 지금처럼 파일 이름이어야 한다."""

    repository = HullReferenceRepository(_write_parquet(tmp_path / "ref.parquet"))
    assert repository.reference_id == "ref.parquet"


def test_csv_directory_builds_the_same_index_as_parquet(tmp_path) -> None:
    """같은 상을 담은 CSV 폴더와 parquet은 같은 entry와 같은 조회 결과를 내야 한다."""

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
    """functional이 한 종류가 아니거나 compatibility가 false인 행이 있으면 읽기를 거부한다."""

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
