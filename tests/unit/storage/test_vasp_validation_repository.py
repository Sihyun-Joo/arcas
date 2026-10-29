from __future__ import annotations

import pytest

from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import (
    VaspValidationRepository,
    source_to_vasp_cell_basis_permutation_from_prepared_row,
)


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
    repository = VaspValidationRepository.create_new(
        root, calculation_type="energy_force_validation"
    )
    repository.write_tasks("prepare", [_task_row()])

    assert repository.read_tasks().to_pylist() == [_task_row()]
    with pytest.raises(FileExistsError):
        VaspValidationRepository.create_new(
            root, calculation_type="energy_force_validation"
        )
    # open_existing은 manifest까지 있어야 정상 campaign으로 인정한다.
    with pytest.raises(FileNotFoundError):
        VaspValidationRepository.open_existing(root)


def test_repository_rejects_schema_field_typos(tmp_path) -> None:
    """dict field 오타가 Parquet에 조용히 버려지지 않는다."""

    repository = VaspValidationRepository.create_new(
        tmp_path / "campaign", calculation_type="energy_force_validation"
    )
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


def test_repository_opens_schema1_energy_force_without_generic_directories(
    tmp_path,
) -> None:
    """generic 기능 추가 전 production 계층에 새 context/result directory를 강제하지 않는다."""

    root = tmp_path / "legacy-energy-force"
    VaspValidationRepository.create_new(
        root, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 1,
            "validation_type": "energy_force",
        },
        replace_existing=False,
    )

    assert not (root / "context").exists()
    assert not (root / "results/single_point_results").exists()
    reopened = VaspValidationRepository.open_existing(root)
    assert reopened.structure_source == "adsorption_trajectory"


def test_repository_creates_only_calculation_specific_result_directories(
    tmp_path,
) -> None:
    """새 workflow의 빈 결과 directory가 다른 campaign 계층으로 번지지 않게 고정한다."""

    energy_force = VaspValidationRepository.create_new(
        tmp_path / "energy-force",
        calculation_type="energy_force_validation",
    )
    single_point = VaspValidationRepository.create_new(
        tmp_path / "single-point",
        structure_source="generic",
        calculation_type="vasp_single_point",
    )

    assert (energy_force.campaign_directory / "results/energy_force_pairs").is_dir()
    assert not (
        energy_force.campaign_directory / "results/single_point_results"
    ).exists()
    assert (single_point.campaign_directory / "results/single_point_results").is_dir()
    assert not (single_point.campaign_directory / "results/energy_force_pairs").exists()


def test_repository_rejects_inconsistent_source_and_calculation_type(tmp_path) -> None:
    """구조 출처와 계산 종류를 독립 입력으로 받되 현재 지원하지 않는 조합은 즉시 거부한다."""

    with pytest.raises(ValueError, match="requires structure_source='generic'"):
        VaspValidationRepository.create_new(
            tmp_path / "wrong-single-point",
            calculation_type="vasp_single_point",
        )
    with pytest.raises(ValueError, match="reserved for vasp_single_point"):
        VaspValidationRepository.create_new(
            tmp_path / "wrong-energy-force",
            structure_source="generic",
            calculation_type="energy_force_validation",
        )


def test_repository_rejects_unknown_schema2_campaign_contract(tmp_path) -> None:
    """schema 번호만 맞는 미지원 계산을 energy-force로 추측하지 않는다."""

    root = tmp_path / "unknown-schema2"
    VaspValidationRepository.create_new(
        root,
        structure_source="generic",
        calculation_type="vasp_single_point",
    )
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 2,
            "calculation_type": "future_workflow",
            "structure_source": "generic",
        },
        replace_existing=False,
    )

    with pytest.raises(ValueError, match="requires generic vasp_single_point"):
        VaspValidationRepository.open_existing(root)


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


def test_bulk_structure_source_selects_bulk_schema_and_shares_reconstruction(
    tmp_path,
) -> None:
    """structure_db 입구가 BULK 스키마로 왕복하고 공용 복원 함수를 재사용함을 고정한다.

    스키마 선택은 create/open 시 한 번뿐이며(§4.3 분기 1), worker가 쓰는 복원 함수는
    공유 7컬럼만 소비하므로 흡착·bulk 어느 스키마의 row든 같은 계약으로 동작한다.
    """

    from arcas.storage.vasp_validation_repository import (
        structure_from_prepared_frame_row,
    )

    root = tmp_path / "bulk-pool"
    repository = VaspValidationRepository.create_new(
        root,
        structure_source="structure_db",
        calculation_type="energy_force_reference_pool",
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
            tmp_path / "pool",
            structure_source="bulk_db",
            calculation_type="energy_force_reference_pool",
        )


def test_generic_structure_source_round_trips_without_domain_columns(tmp_path) -> None:
    """범용 입구는 구조·PBC만 보존하고 adsorption 전용 의미를 요구하지 않는다."""

    from arcas.storage.vasp_validation_repository import (
        structure_from_prepared_frame_row,
    )

    root = tmp_path / "generic-campaign"
    repository = VaspValidationRepository.create_new(
        root,
        structure_source="generic",
        calculation_type="vasp_single_point",
    )
    row = {
        "campaign_id": "generic-static-v1",
        "frame_id": "slab-1__ads-H__cfg-3",
        "structure_id": "slab-1__ads-H__cfg-3",
        "atomic_numbers": [78, 1],
        "atom_indices": [0, 1],
        "tags": [1, 2],
        "positions_A": [0.0, 0.0, 0.0, 0.0, 0.0, 1.5],
        "cell_A": [4.0, 0, 0, 0, 4.0, 0, 0, 0, 20.0],
        "source_pbc": [True, True, False],
        "calculation_pbc": [True, True, True],
        "source_to_calculation_cell_basis_permutation": [1, 0, 2],
        "content_sha256": "a" * 64,
    }
    repository.write_prepared_structures("prepare-00000", [row])
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 2,
            "calculation_type": "vasp_single_point",
            "structure_source": "generic",
        },
        replace_existing=False,
    )

    reopened = VaspValidationRepository.open_existing(root)
    loaded = reopened.read_prepared_structures().to_pylist()[0]
    structure = structure_from_prepared_frame_row(loaded)

    assert reopened.structure_source == "generic"
    assert "surface_id" not in loaded
    assert structure.structure_id == row["structure_id"]
    assert structure.to_atoms().pbc.all()
    assert list(structure.to_atoms().get_tags()) == [1, 2]
    assert source_to_vasp_cell_basis_permutation_from_prepared_row(loaded) == (
        1,
        0,
        2,
    )


def test_prepared_row_cell_basis_permutation_supports_both_input_lineages() -> None:
    """기존 comparison과 generic calculation 이름을 같은 VASP 의미로 읽는다."""

    assert source_to_vasp_cell_basis_permutation_from_prepared_row(
        {"source_to_comparison_cell_basis_permutation": [0, 1, 2]}
    ) == (0, 1, 2)
    assert source_to_vasp_cell_basis_permutation_from_prepared_row(
        {"source_to_calculation_cell_basis_permutation": [1, 0, 2]}
    ) == (1, 0, 2)


@pytest.mark.parametrize(
    "row",
    [
        {},
        {
            "source_to_comparison_cell_basis_permutation": [0, 1, 2],
            "source_to_calculation_cell_basis_permutation": [0, 1, 2],
        },
    ],
)
def test_prepared_row_cell_basis_permutation_rejects_ambiguous_contract(row) -> None:
    """지원 필드가 없거나 두 개인 row를 worker가 임의로 추측하지 못하게 한다."""

    with pytest.raises(ValueError, match="exactly one source-to-cell"):
        source_to_vasp_cell_basis_permutation_from_prepared_row(row)


def test_native_band_schema_is_separate_and_round_trips_dag(tmp_path):
    root = tmp_path / "native"
    repository = VaspValidationRepository.create_new(
        root, structure_source="generic", calculation_type="vasp_neb"
    )
    row = {
        **_task_row(),
        "band_id": "band",
        "stage_id": "ordinary",
        "task_kind": "ordinary",
    }
    repository.write_tasks("prepare", [row])
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 3,
            "calculation_type": "vasp_neb",
            "structure_source": "generic",
        },
        replace_existing=False,
    )
    reopened = VaspValidationRepository.open_existing(root)
    loaded = reopened.read_tasks().to_pylist()[0]
    assert loaded["band_id"] == "band" and loaded["parent_task_ids"] == []
    assert reopened.calculation_type == "vasp_neb"
    assert not (root / "results/single_point_results").exists()


def test_native_schema_rejects_missing_band_identity(tmp_path):
    repository = VaspValidationRepository.create_new(
        tmp_path / "native", structure_source="generic", calculation_type="vasp_neb"
    )
    with pytest.raises(ValueError, match="band_id"):
        repository.write_tasks("prepare", [_task_row()])
