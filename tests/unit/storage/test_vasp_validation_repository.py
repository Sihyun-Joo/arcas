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
