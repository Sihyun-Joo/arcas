from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from ase import Atoms

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.storage.adsorption_traj_repository import ReconstructedAdsorptionFrame
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.energy_force.frame_sampling import (
    make_energy_force_frame_id,
    partition_frame_rows,
    select_energy_force_frames,
    select_frame_rows_by_group,
    select_frame_rows_by_ids,
)
from arcas.workflows.tower_vasp.configuration import EnergyForceValidationConfig


class _FakeRepository:
    """두 row-group으로 anomaly 제외·quota 보충을 재현하는 작은 archive."""

    def __init__(self) -> None:
        self.groups = (
            (
                self._row(0, desorbed=True, n_frames=3),
                self._row(1, screened=True, n_frames=2),
                self._row(2, n_frames=0),
            ),
            (
                self._row(3, n_frames=2),
                self._row(4, n_frames=5),
            ),
        )

    @staticmethod
    def _row(
        index: int,
        *,
        screened: bool = False,
        desorbed: bool = False,
        n_frames: int,
    ) -> dict:
        return {
            "surface_id": f"surface-{index}",
            "source": f"heuristic_{index}",
            "config_idx": index,
            "source_row_index": index,
            "n_frames": n_frames,
            "is_screened_out": screened,
            "desorbed": desorbed,
        }

    def candidate_row_group_count(self, adsorbate: str) -> int:
        assert adsorbate == "H"
        return len(self.groups)

    def read_candidate_row_group_metadata(
        self, adsorbate: str, row_group_index: int
    ) -> tuple[dict, ...]:
        assert adsorbate == "H"
        return tuple(
            {
                "surface_id": row["surface_id"],
                "n_frames": row["n_frames"],
                "is_screened_out": row["is_screened_out"],
                "row_group_row_index": local_index,
            }
            for local_index, row in enumerate(self.groups[row_group_index])
        )

    def read_candidate_rows_from_group(
        self, adsorbate: str, row_group_index: int, row_group_row_indices
    ) -> tuple[dict, ...]:
        assert adsorbate == "H"
        return tuple(
            dict(self.groups[row_group_index][local_index])
            for local_index in row_group_row_indices
        )

    def reconstruct_frame(self, adsorbate: str, candidate: dict, frame_index: int):
        initial_atoms = Atoms(
            ["Cu", "H"],
            positions=[[0, 0, 0], [0, 0, 1.0]],
            cell=[5, 5, 15],
            pbc=[True, True, False],
            tags=[1, 2],
        )
        selected_atoms = initial_atoms.copy()
        if candidate["desorbed"]:
            selected_atoms.positions[1, 2] = 3.0
        initial = AtomicStructure(initial_atoms)
        selected = AtomicStructure(selected_atoms)
        return ReconstructedAdsorptionFrame(
            initial_structure=initial,
            selected_structure=selected,
            adsorbate=adsorbate,
            surface_id=candidate["surface_id"],
            source=candidate["source"],
            config_idx=candidate["config_idx"],
            frame_index=frame_index,
            source_row_index=candidate["source_row_index"],
            row_name=f"row{candidate['source_row_index']}",
            shard=0,
            trajectory_campaign="",
            n_frames=candidate["n_frames"],
            n_steps=max(0, candidate["n_frames"] - 1),
            in_db_position=0,
            is_fallback=False,
            is_screened_out=candidate["is_screened_out"],
            source_anomaly_raw="",
            adsorbate_smiles="*H",
            source_pbc=(True, True, False),
            tag_source="fixture",
            trajectory_file_path="fixture.parquet",
            trajectory_file_size=1,
            trajectory_file_mtime_ns=1,
            trajectory_file_num_rows=sum(len(group) for group in self.groups),
            trajectory_file_num_row_groups=len(self.groups),
            trajectory_schema_text_sha256="1" * 64,
            static_structure_file_path="static.parquet",
            static_structure_file_size=1,
            static_structure_file_mtime_ns=1,
            static_structure_file_num_rows=5,
            static_structure_file_num_row_groups=1,
            static_structure_schema_text_sha256="2" * 64,
            initial_content_sha256=atoms_fingerprint(initial_atoms),
            selected_content_sha256=atoms_fingerprint(selected_atoms),
        )


def _small_config() -> EnergyForceValidationConfig:
    default = EnergyForceValidationConfig.from_yaml()
    return replace(
        default,
        trajectory_paths={"H": Path("fixture.parquet")},
        datapoints_per_adsorbate={"H": 2},
    )


def test_yaml_multiplier_changes_frame_selection(tmp_path) -> None:
    """YAML에서 읽은 배율이 공통 판정을 거쳐 Tower 선별까지 전달된다."""

    settings = AdsorptionAnomalyConfig.from_yaml().to_dict()
    settings["desorption_contact_multiplier"] = 2.0
    path = tmp_path / "anomalies.yaml"
    path.write_text(yaml.safe_dump({"anomalies": settings}), encoding="utf-8")
    config = _small_config()
    frames, summary = select_energy_force_frames(
        _FakeRepository(), config, AdsorptionAnomalyConfig.from_yaml(path),
        np.random.Generator(np.random.PCG64(config.base_seed)),
    )
    assert summary["excluded_anomaly_primary_code_count"]["H"][2] == 0
    assert summary["selected_normal_points"] == {"H": 2}
    assert any(frame.surface_id == "surface-0" for frame in frames)


def test_archival_settings_rejected_before_reading_candidates() -> None:
    config = _small_config()
    archival = replace(AdsorptionAnomalyConfig.from_yaml(),
                       desorption_contact_multiplier=None, desorption_height_A=1.5)
    with pytest.raises(ValueError, match="archival only"):
        select_energy_force_frames(object(), config, archival,
                                   np.random.Generator(np.random.PCG64(config.base_seed)))


def test_sampling_is_reproducible_excludes_anomaly_and_fills_exact_target() -> None:
    """anomaly group의 부족분을 다음 group에서 보충해 정상 frame만 정확히 반환한다."""

    config = _small_config()
    anomaly = AdsorptionAnomalyConfig.from_yaml()
    first, first_summary = select_energy_force_frames(
        _FakeRepository(),  # type: ignore[arg-type]
        config,
        anomaly,
        np.random.Generator(np.random.PCG64(config.base_seed)),
    )
    second, second_summary = select_energy_force_frames(
        _FakeRepository(),  # type: ignore[arg-type]
        config,
        anomaly,
        np.random.Generator(np.random.PCG64(config.base_seed)),
    )

    assert [frame.selected_structure.structure_id for frame in first] == [
        frame.selected_structure.structure_id for frame in second
    ]
    assert first_summary == second_summary
    assert first_summary["requested_normal_points"] == {"H": 2}
    assert first_summary["selected_normal_points"] == {"H": 2}
    assert first_summary["selected_unique_surface_count"] == {"H": 2}
    assert first_summary["excluded_anomaly_primary_code_count"]["H"][2] == 1
    assert first_summary["encountered_screened_out_metadata_rows"] == {"H": 1}
    assert first_summary["encountered_zero_frame_metadata_rows"] == {"H": 1}
    assert len(first_summary["row_groups"]["H"]) == 2
    assert len({frame.surface_id for frame in first}) == 2
    assert all(
        frame.selected_structure.metadata["primary_parity_included"] for frame in first
    )
    assert all(not frame.selected_structure.metadata["audit_membership_codes"] for frame in first)
    assert all(0 <= frame.frame_index < frame.n_frames for frame in first)


def test_frame_pool_partition_and_adsorbate_subset_are_reproducible() -> None:
    """worker 분할과 VASP 부분집합 선택이 입력 순서에 영향받지 않는다."""

    rows = [
        {"frame_id": f"{adsorbate}-{index:02d}", "adsorbate": adsorbate}
        for adsorbate in ("H", "O")
        for index in range(10)
    ]
    first = partition_frame_rows(rows, 0, 2)
    second = partition_frame_rows(rows, 1, 2)
    assert {row["frame_id"] for row in first}.isdisjoint(
        row["frame_id"] for row in second
    )
    assert len(first) == len(second) == 10

    subset = select_frame_rows_by_group(
        rows,
        {"H": 3, "O": 2},
        seed=20260811,
    )
    replay = select_frame_rows_by_group(
        list(reversed(rows)),
        {"O": 2, "H": 3},
        seed=20260811,
    )
    assert {row["frame_id"] for row in subset} == {
        row["frame_id"] for row in replay
    }
    assert sum(row["adsorbate"] == "H" for row in subset) == 3
    assert sum(row["adsorbate"] == "O" for row in subset) == 2

    explicit = select_frame_rows_by_ids(rows, ["O-04", "H-02"])
    assert [row["frame_id"] for row in explicit] == ["O-04", "H-02"]


def test_frame_id_contains_source_and_trajectory_campaign() -> None:
    """같은 config/frame도 source 또는 OOH campaign이 다르면 ID가 달라진다."""

    heuristic = make_energy_force_frame_id("s1", "O", "heuristic_0", 0, 1)
    random = make_energy_force_frame_id("s1", "O", "random_0", 0, 1)
    yet = make_energy_force_frame_id("s1", "OOH", "heuristic_0", 0, 1, "yet")
    residue = make_energy_force_frame_id(
        "s1", "OOH", "heuristic_0", 0, 1, "residue"
    )

    assert heuristic != random
    assert yet != residue
    assert "trajcamp-yet" in yet
