from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from arcas.storage.adsorption_traj_repository import (
    AdsorptionTrajectoryRepository,
    AdsorptionTrajectoryRequest,
)


def _write_fixture(tmp_path):
    static_path = tmp_path / "static.parquet"
    trajectory_path = tmp_path / "traj_H.parquet"
    tags_path = tmp_path / "campaign_tags.parquet"
    static = pa.Table.from_pylist(
        [
            {
                "surface_id": "surface-a",
                "cell": [5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 15.0],
                "numbers": [29, 8],
                "positions": [0.0, 0.0, 0.0, 2.0, 2.0, 1.0],
                "tags": [0, 1],
                "atom_index": [0, 2],
                "static_selection": "tags_012",
            },
            {
                "surface_id": "surface-b",
                "cell": [4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 12.0],
                "numbers": [29],
                "positions": [0.0, 0.0, 0.0],
                "tags": [1],
                "atom_index": [0],
                "static_selection": "tags_012",
            },
        ]
    )
    pq.write_table(static, static_path, row_group_size=1)
    candidates = pa.Table.from_pylist(
        [
            {
                "surface_id": "surface-a",
                "shard": 0,
                "campaign": "yet",
                "row_name": "row0",
                "config_idx": 3,
                "source": "heuristic_0",
                "in_db_position": 0,
                "n_frames": 2,
                "n_steps": 1,
                "anomaly_raw": "",
                "mobile_numbers": [1],
                "mobile_atom_index": [1],
                "mobile_positions_frames": [1.0, 1.0, 3.0, 1.1, 1.2, 3.3],
                "mobile_forces_frames": [0.0] * 6,
                "E_ads_frames": [0.0, -0.1],
                "E_adslab_frames": [-1.0, -1.1],
                "slab_E_slab": -1.0,
                "ads_E_adsorbate": -0.1,
                "ads_smiles": "*H",
                "is_fallback": False,
                "is_screened_out": False,
            },
            {
                "surface_id": "surface-b",
                "shard": 0,
                "campaign": "residue",
                "row_name": "row1",
                "config_idx": 4,
                "source": "random_0",
                "in_db_position": -1,
                "n_frames": 0,
                "n_steps": -1,
                "anomaly_raw": "failed",
                "mobile_numbers": [1],
                "mobile_atom_index": [1],
                "mobile_positions_frames": [],
                "mobile_forces_frames": [],
                "E_ads_frames": [],
                "E_adslab_frames": [],
                "slab_E_slab": -1.0,
                "ads_E_adsorbate": -0.1,
                "ads_smiles": "*H",
                "is_fallback": True,
                "is_screened_out": True,
            },
        ]
    )
    pq.write_table(candidates, trajectory_path, row_group_size=1)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "adsorbate": "H",
                    "surface_id": "surface-a",
                    "tags_campaign": [1, 0],
                    "kind": "legacy_override",
                }
            ]
        ),
        tags_path,
    )
    return static_path, trajectory_path, tags_path


def test_selected_global_rows_keep_request_order_and_reconstruct_by_atom_index(tmp_path) -> None:
    """row-group I/O 순서와 무관하게 요청 순서 및 실제 atom index 배치를 보존한다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": trajectory_path},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )

    assert repository.candidate_row_count("H") == 2
    assert repository.candidate_row_group_count("H") == 2
    metadata = repository.read_candidate_row_group_metadata("H", 0)
    assert metadata == (
        {
            "surface_id": "surface-a",
            "in_db_position": 0,
            "n_frames": 2,
            "is_screened_out": False,
            "row_group_row_index": 0,
        },
    )
    rows = repository.read_candidate_rows_from_group("H", 0, [0])
    assert rows[0]["source_row_index"] == 0
    assert rows[0]["source_row_group_index"] == 0
    assert rows[0]["source_row_group_row_index"] == 0
    assert rows[0]["row_name"] == "row0"
    assert rows[0]["trajectory_campaign"] == "yet"

    reconstructed = repository.reconstruct_frame("H", rows[0], frame_index=1)
    atoms = reconstructed.selected_structure.to_atoms()
    np.testing.assert_array_equal(atoms.numbers, [29, 1, 8])
    np.testing.assert_allclose(
        atoms.positions,
        [[0.0, 0.0, 0.0], [1.1, 1.2, 3.3], [2.0, 2.0, 1.0]],
    )
    # sidecar의 static tag [1,0]을 우선하고 mobile atom만 tag=2로 둔다.
    np.testing.assert_array_equal(atoms.get_tags(), [1, 2, 0])
    assert tuple(atoms.pbc) == (True, True, False)
    assert reconstructed.tag_source == "campaign_sidecar"
    assert reconstructed.configuration_key == (
        "H",
        "surface-a",
        "yet",
        "heuristic_0",
        3,
    )
    assert reconstructed.initial_content_sha256 != reconstructed.selected_content_sha256
    assert reconstructed.trajectory_file_num_rows == 2
    assert reconstructed.trajectory_file_num_row_groups == 2
    assert reconstructed.static_structure_file_num_rows == 2
    assert len(reconstructed.trajectory_schema_text_sha256) == 64


def test_requested_configurations_and_static_structures_use_canonical_keys(
    tmp_path,
) -> None:
    """property key로 최종 frame을 읽고 clean slab은 adsorbate 없이 별도 복원한다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": trajectory_path},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )

    frames = repository.read_requested_configurations(
        [AdsorptionTrajectoryRequest("H", "surface-a", 0)]
    )
    clean = repository.read_static_structures(["surface-a"])[0]

    assert len(frames) == 1
    assert frames[0].frame_index == 1
    np.testing.assert_allclose(
        frames[0].selected_structure.to_atoms().positions[1],
        [1.1, 1.2, 3.3],
    )
    assert clean.structure_id == "surface-a"
    assert len(clean) == 2
    assert 2 not in clean.to_atoms().get_tags()


def test_available_configurations_return_missing_requests_without_hiding_them(
    tmp_path,
) -> None:
    """reserve sampling이 쓸 수 있도록 누락 key를 입력 순서대로 별도 반환한다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": trajectory_path},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )
    existing = AdsorptionTrajectoryRequest("H", "surface-a", 0)
    missing_request = AdsorptionTrajectoryRequest("H", "surface-b", 999)

    frames, missing = repository.read_available_configurations(
        [missing_request, existing]
    )

    assert [frame.surface_id for frame in frames] == ["surface-a"]
    assert missing == (missing_request,)
    with pytest.raises(ValueError, match="missing=.*surface-b"):
        repository.read_requested_configurations([missing_request, existing])


def test_available_configurations_reject_duplicate_archive_locator(tmp_path) -> None:
    """동일 canonical key가 두 행이면 임의 선택하지 않고 archive 오류로 중단한다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    duplicated_path = tmp_path / "traj_H_duplicated.parquet"
    original = pq.read_table(trajectory_path)
    pq.write_table(
        pa.concat_tables([original, original.slice(0, 1)]),
        duplicated_path,
        row_group_size=1,
    )
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": duplicated_path},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )

    with pytest.raises(ValueError, match="duplicate rows"):
        repository.read_available_configurations(
            [AdsorptionTrajectoryRequest("H", "surface-a", 0)]
        )


def test_zero_frame_configuration_is_preserved_but_not_reconstructed(tmp_path) -> None:
    """실패 row는 조회되지만 조용히 빈 구조로 바뀌지 않는다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": trajectory_path},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )
    candidate = repository.read_candidate_rows_from_group("H", 1, [0])[0]

    with pytest.raises(ValueError, match="n_frames=0"):
        repository.reconstruct_frame("H", candidate, frame_index=0)


def test_trajectory_campaign_is_optional_for_h_o_oh_lineage(tmp_path) -> None:
    """legacy campaign 열이 없는 기존 H/O/OH schema는 빈 provenance로 계속 읽힌다."""

    static_path, trajectory_path, tags_path = _write_fixture(tmp_path)
    without_campaign = tmp_path / "traj_without_campaign.parquet"
    pq.write_table(
        pq.read_table(trajectory_path).drop(["campaign"]),
        without_campaign,
        row_group_size=1,
    )
    repository = AdsorptionTrajectoryRepository(
        static_path,
        {"H": without_campaign},
        campaign_tags_path=tags_path,
        source_pbc=(True, True, False),
        maximum_cached_row_groups=1,
        maximum_row_group_uncompressed_bytes=1_000_000,
    )

    candidate = repository.read_candidate_rows_from_group("H", 0, [0])[0]
    assert candidate["trajectory_campaign"] == ""
    assert repository.reconstruct_frame(
        "H", candidate, frame_index=0
    ).trajectory_campaign == ""
