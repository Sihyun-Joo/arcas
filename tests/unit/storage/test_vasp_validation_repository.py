from __future__ import annotations

import pytest

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository


def _task_row() -> dict:
    return {
        "campaign_id": "campaign-1",
        "task_id": "task-1",
        "run_id": "task-1__r01",
        "frame_id": "frame-1",
        "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
        "attempt": 1,
        "input_part_reference": "inputs/prepared_frames/part-prepare.parquet",
    }


def test_repository_separates_create_from_open_and_round_trips_tasks(tmp_path) -> None:
    """빈 campaign 생성과 기존 campaign 재개가 조용히 섞이지 않는다."""

    root = tmp_path / "campaign"
    repository = VaspValidationRepository.create_new(root)
    repository.write_tasks("prepare", [_task_row()])

    assert repository.read_tasks().to_pylist() == [_task_row()]
    with pytest.raises(FileExistsError):
        VaspValidationRepository.create_new(root)
    # open_existing은 manifest까지 있어야 정상 campaign으로 인정한다.
    with pytest.raises(FileNotFoundError):
        VaspValidationRepository.open_existing(root)


def test_repository_rejects_schema_field_typos(tmp_path) -> None:
    """dict field 오타가 Parquet에 조용히 버려지지 않는다."""

    repository = VaspValidationRepository.create_new(tmp_path / "campaign")
    wrong = _task_row()
    wrong["tasks_id"] = wrong.pop("task_id")

    with pytest.raises(ValueError, match="missing=.*task_id"):
        repository.write_tasks("wrong", [wrong])


def test_repository_opens_legacy_reference_pool_without_runtime_directories(
    tmp_path,
) -> None:
    """VASP를 실행하지 않는 기존 ReferencePool에 새 queue layout을 강제하지 않는다."""

    root = tmp_path / "reference_pool"
    for relative in (
        "inputs/frames",
        "inputs/sevennet_results",
        "inputs/tasks",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 1,
            "validation_type": "energy_force_reference_pool",
        },
        replace_existing=False,
    )

    repository = VaspValidationRepository.open_existing(root)

    assert repository.campaign_directory == root.resolve()
    assert not (root / "runtime").exists()
    assert not (root / "queue/pending").exists()


def _bulk_frame_row(frame_id: str = "DFT15K_00000") -> dict:
    """BULK 스키마의 유효한 최소 row를 만든다 (2원자 시험 구조)."""

    return {
        "campaign_id": "hec-test",
        "frame_id": frame_id,
        "source_label": "production_mc",
        "db_row_id": 1,
        "structure_hash": "6ffc088594868a1e546eed46",
        "atomic_numbers": [29, 47],
        "atom_indices": [0, 1],
        "tags": [0, 0],
        "comparison_positions_A": [0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        "comparison_cell_A": [4.0, 0, 0, 0, 4.0, 0, 0, 0, 4.0],
        "comparison_pbc": [True, True, True],
        "source_to_comparison_cell_basis_permutation": [0, 1, 2],
        "primary_parity_included": True,
        "stored_sevennet_total_energy_eV": -7.25,
        "source_db_path": "/tmp/hec.db",
        "source_db_file_size": 1024,
        "source_db_file_mtime_ns": 0,
        "source_db_num_rows": 2,
        "comparison_content_sha256": "c" * 64,
    }


def test_bulk_structure_source_selects_bulk_schema_and_shares_reconstruction(tmp_path) -> None:
    """structure_db 입구가 BULK 스키마로 왕복하고 공용 복원 함수를 재사용함을 고정한다.

    스키마 선택은 create/open 시 한 번뿐이며(§4.3 분기 1), worker가 쓰는 복원 함수는
    공유 7컬럼만 소비하므로 흡착·bulk 어느 스키마의 row든 같은 계약으로 동작한다.
    """

    from arcas.storage.vasp_validation_repository import (
        structure_from_prepared_frame_row,
    )

    root = tmp_path / "bulk-pool"
    repository = VaspValidationRepository.create_new(
        root, structure_source="structure_db"
    )
    row = _bulk_frame_row()
    repository.write_prepared_frames("prepare-00000", [row])
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": "hec-test",
            "validation_type": "energy_force_reference_pool",
            "structure_source": "structure_db",
            "status": "prepared",
        },
        replace_existing=False,
    )

    reopened = VaspValidationRepository.open_existing(root)
    assert reopened.structure_source == "structure_db"
    loaded = reopened.read_prepared_frames().to_pylist()
    assert loaded[0]["source_label"] == "production_mc"
    assert "adsorbate" not in loaded[0]

    structure = structure_from_prepared_frame_row(loaded[0])
    atoms = structure.to_atoms()
    assert structure.structure_id == "DFT15K_00000"
    assert list(atoms.get_tags()) == [0, 0]
    assert atoms.pbc.all()

    # 흡착 row를 bulk 스키마에 넣으려 하면 미지 컬럼으로 즉시 거부된다 (조용한 혼입 방지).
    with pytest.raises(ValueError, match="unknown"):
        repository.write_prepared_frames(
            "prepare-00001", [{**_bulk_frame_row("DFT15K_00001"), "adsorbate": "H"}]
        )


def test_unknown_structure_source_is_rejected(tmp_path) -> None:
    """오타 난 structure_source가 흡착 스키마로 조용히 해석되지 않게 한다."""

    with pytest.raises(ValueError, match="unsupported structure_source"):
        VaspValidationRepository.create_new(
            tmp_path / "pool", structure_source="bulk_db"
        )
