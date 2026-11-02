"""Tower VASP bundle과 결과의 명시적 Parquet schema/상대경로 저장소."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from arcas.storage.parquet_parts import read_dataset, write_part

_LIST_I8 = pa.list_(pa.int8())
_LIST_I16 = pa.list_(pa.int16())
_LIST_I32 = pa.list_(pa.int32())
_LIST_I64 = pa.list_(pa.int64())
_LIST_F64 = pa.list_(pa.float64())
_LIST_BOOL = pa.list_(pa.bool_())
_LIST_TEXT = pa.list_(pa.string())

PREPARED_FRAME_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        ("surface_id", pa.string()),
        ("adsorbate", pa.string()),
        ("source", pa.string()),
        ("config_idx", pa.int32()),
        ("frame_index", pa.int32()),
        ("source_row_index", pa.int64()),
        ("row_name", pa.string()),
        ("shard", pa.int16()),
        ("trajectory_campaign", pa.string()),
        ("n_frames", pa.int32()),
        ("n_steps", pa.int32()),
        ("in_db_position", pa.int32()),
        ("is_fallback", pa.bool_()),
        ("is_screened_out", pa.bool_()),
        ("source_anomaly_raw", pa.string()),
        ("selected_anomaly_primary_code", pa.int8()),
        ("selected_anomaly_detected_codes", _LIST_I8),
        ("audit_membership_codes", _LIST_I8),
        ("primary_parity_included", pa.bool_()),
        ("surface_reference", pa.string()),
        ("initial_adsorbate_bond_count", pa.int32()),
        ("broken_adsorbate_bond_count", pa.int32()),
        ("adsorbate_min_height_from_surface_top_A", pa.float64()),
        ("adsorbate_max_depth_below_surface_bottom_A", pa.float64()),
        ("surface_new_bond_count", pa.int32()),
        ("surface_lost_bond_count", pa.int32()),
        ("tag_source", pa.string()),
        ("adsorbate_smiles", pa.string()),
        ("atomic_numbers", _LIST_I16),
        ("atom_indices", _LIST_I32),
        ("tags", _LIST_I8),
        ("initial_positions_A", _LIST_F64),
        ("source_selected_positions_A", _LIST_F64),
        ("comparison_positions_A", _LIST_F64),
        ("source_cell_A", _LIST_F64),
        ("comparison_cell_A", _LIST_F64),
        ("source_pbc", _LIST_BOOL),
        ("comparison_pbc", _LIST_BOOL),
        ("source_to_comparison_cell_basis_permutation", _LIST_I8),
        ("trajectory_file_path", pa.string()),
        ("trajectory_file_size", pa.int64()),
        ("trajectory_file_mtime_ns", pa.int64()),
        ("trajectory_file_num_rows", pa.int64()),
        ("trajectory_file_num_row_groups", pa.int32()),
        ("trajectory_schema_text_sha256", pa.string()),
        ("static_structure_file_path", pa.string()),
        ("static_structure_file_size", pa.int64()),
        ("static_structure_file_mtime_ns", pa.int64()),
        ("static_structure_file_num_rows", pa.int64()),
        ("static_structure_file_num_row_groups", pa.int32()),
        ("static_structure_schema_text_sha256", pa.string()),
        ("initial_content_sha256", pa.string()),
        ("source_selected_content_sha256", pa.string()),
        ("comparison_content_sha256", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_prepared_frames_v1"},
)

# HEC 계획서 §4.3 A2-lite: bulk 구조 DB 입구 전용 스키마. 흡착 전용 컬럼(anomaly,
# surface/adsorbate, trajectory provenance)이 존재하지 않고, bulk는 단일 기하이므로
# 좌표를 comparison 1벌만 저장한다. worker/finalize가 공유하는 7개 컬럼(frame_id,
# atomic_numbers, atom_indices, tags, comparison_positions/cell/pbc)의 이름과 타입은
# 흡착 스키마와 동일해 structure_from_prepared_frame_row를 그대로 재사용한다.
BULK_PREPARED_FRAME_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        # 표본 quota·metric·plot의 그룹 라벨. HEC에서는 원본 DB의 candidate_source
        # (production_mc/bridge_mc/random_poscar)를 담는다 (계획서 결정 8).
        ("source_label", pa.string()),
        ("db_row_id", pa.int64()),
        ("structure_hash", pa.string()),
        ("atomic_numbers", _LIST_I16),
        ("atom_indices", _LIST_I32),
        ("tags", _LIST_I8),
        ("comparison_positions_A", _LIST_F64),
        ("comparison_cell_A", _LIST_F64),
        ("comparison_pbc", _LIST_BOOL),
        ("source_to_comparison_cell_basis_permutation", _LIST_I8),
        ("primary_parity_included", pa.bool_()),
        # 원본 DB에 저장돼 있던 SevenNet 스칼라. 재계산 energy와의 전수 대조 근거를
        # pool 안에 보존한다 (계획서 결정 10).
        ("stored_sevennet_total_energy_eV", pa.float64()),
        ("source_db_path", pa.string()),
        ("source_db_file_size", pa.int64()),
        ("source_db_file_mtime_ns", pa.int64()),
        ("source_db_num_rows", pa.int64()),
        ("comparison_content_sha256", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_bulk_prepared_frames_v1"},
)

# 특정 DB나 trajectory를 모르는 공통 VASP 입구입니다. workspace가 이미 고른
# ``AtomicStructure``만 받으므로 surface/adsorbate/anomaly 의미를 이 schema에 넣지 않습니다.
GENERIC_PREPARED_STRUCTURE_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        ("structure_id", pa.string()),
        ("atomic_numbers", _LIST_I16),
        ("atom_indices", _LIST_I32),
        ("tags", _LIST_I8),
        ("positions_A", _LIST_F64),
        ("cell_A", _LIST_F64),
        ("source_pbc", _LIST_BOOL),
        ("calculation_pbc", _LIST_BOOL),
        ("source_to_calculation_cell_basis_permutation", _LIST_I8),
        ("content_sha256", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_prepared_structures_v1"},
)

SEVENNET_RESULT_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        ("calculation_id", pa.string()),
        ("run_id", pa.string()),
        ("structure_id", pa.string()),
        ("task", pa.string()),
        ("purpose", pa.string()),
        ("case_id", pa.string()),
        ("method_id", pa.string()),
        ("protocol_id", pa.string()),
        ("status", pa.string()),
        ("natoms", pa.int32()),
        ("energy_eV", pa.float64()),
        ("forces_eV_A", _LIST_F64),
        ("mobility_mask", _LIST_BOOL),
        ("profile_id", pa.string()),
        ("profile_validation_status", pa.string()),
        ("requested_batch_size", pa.int32()),
        ("actual_batch_size", pa.int32()),
        ("method_registry_sha256", pa.string()),
        ("batch_profile_sha256", pa.string()),
        ("model_artifact_id", pa.string()),
        ("model_artifact_sha256", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_sevennet_results_v1"},
)

TASK_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("task_id", pa.string()),
        ("run_id", pa.string()),
        ("frame_id", pa.string()),
        ("vasp_protocol_id", pa.string()),
        ("attempt", pa.int16()),
        ("input_part_reference", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_tasks_v1"},
)

# static task part는 그대로 두고 native band task만 명시적인 DAG/소유권 필드를 추가한다.
BAND_TASK_SCHEMA = pa.schema(
    list(TASK_SCHEMA)
    + [
        ("task_kind", pa.string()),
        ("band_id", pa.string()),
        ("stage_id", pa.string()),
        ("parent_task_ids", _LIST_TEXT),
        ("required_parent_commits", _LIST_TEXT),
        ("attempt_id", pa.string()),
        ("generation", pa.int64()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_band_tasks_v1"},
)


VASP_RESULT_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("task_id", pa.string()),
        ("run_id", pa.string()),
        ("frame_id", pa.string()),
        ("attempt", pa.int16()),
        ("worker_id", pa.string()),
        ("scheduler_job_id", pa.string()),
        ("queue_name", pa.string()),
        ("compute_architecture", pa.string()),
        ("node_count", pa.int16()),
        ("ranks_per_node", pa.int16()),
        ("threads_per_rank", pa.int16()),
        ("mpi_ranks", pa.int32()),
        ("compute_node_names", _LIST_TEXT),
        ("status", pa.string()),
        ("vasp_e0_eV", pa.float64()),
        ("vasp_free_energy_eV", pa.float64()),
        ("vasp_e0_minus_free_energy_eV", pa.float64()),
        ("forces_poscar_order_eV_A", _LIST_F64),
        ("forces_arcas_order_eV_A", _LIST_F64),
        ("poscar_to_arcas_atom_index", _LIST_I32),
        ("arcas_to_poscar_atom_index", _LIST_I32),
        ("source_to_comparison_cell_basis_permutation", _LIST_I8),
        ("electronic_converged", pa.bool_()),
        ("normal_termination", pa.bool_()),
        ("electronic_step_count", pa.int32()),
        ("vasp_version", pa.string()),
        ("return_code", pa.int32()),
        ("walltime_s", pa.float64()),
        ("outcar_maximum_memory_kB", pa.float64()),
        ("vasp_mpi_rank0_memory_kB", pa.float64()),
        ("poscar_sha256", pa.string()),
        ("incar_sha256", pa.string()),
        ("kpoints_sha256", pa.string()),
        ("potcar_sha256", pa.string()),
        ("potcar_component_symbols", _LIST_TEXT),
        ("potcar_component_variants", _LIST_TEXT),
        ("potcar_component_titles", _LIST_TEXT),
        ("potcar_component_sha256", _LIST_TEXT),
        # 실제로 쓴 KPOINTS와 실행파일 variant. MPtrj 규칙은 grid가 셀마다 달라지고
        # worker가 Γ-only면 vasp_gam을 고르므로 입력 파일을 지운 뒤에도 남아야 한다.
        ("kpoint_grid", _LIST_I16),
        ("kpoint_centering", pa.string()),
        ("vasp_binary_variant", pa.string()),
        ("artifact_path", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_results_v4"},
)

FAILURE_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("stage", pa.string()),
        ("failure_category", pa.string()),
        ("task_id", pa.string()),
        ("frame_id", pa.string()),
        ("attempt", pa.int16()),
        ("calculation_failure_count", pa.int16()),
        ("infrastructure_retry_count", pa.int16()),
        ("worker_id", pa.string()),
        ("scheduler_job_id", pa.string()),
        ("queue_name", pa.string()),
        ("compute_architecture", pa.string()),
        ("node_count", pa.int16()),
        ("ranks_per_node", pa.int16()),
        ("threads_per_rank", pa.int16()),
        ("mpi_ranks", pa.int32()),
        ("compute_node_names", _LIST_TEXT),
        ("retryable", pa.bool_()),
        ("exception_type", pa.string()),
        ("message", pa.string()),
        ("work_path", pa.string()),
        # 입력 작성 뒤 실패한 attempt만 값이 있고, 그 전(input stage)·lease 만료는 null.
        ("kpoint_grid", _LIST_I16),
        ("kpoint_centering", pa.string()),
        ("vasp_binary_variant", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_failures_v5"},
)

# 성공/실패를 한 행으로 정규화한 공통 회수 표입니다. 상세 실행 provenance와 재시도
# audit은 기존 VASP_RESULT_SCHEMA/FAILURE_SCHEMA가 계속 권위 자료로 보존합니다.
SINGLE_POINT_RESULT_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        ("structure_id", pa.string()),
        ("task_id", pa.string()),
        ("status", pa.string()),
        ("vasp_e0_eV", pa.float64()),
        ("vasp_free_energy_eV", pa.float64()),
        ("forces_eV_A", _LIST_F64),
        ("electronic_converged", pa.bool_()),
        ("electronic_step_count", pa.int32()),
        ("vasp_binary_variant", pa.string()),
        ("failure_category", pa.string()),
        ("failure_type", pa.string()),
        ("failure_message", pa.string()),
        ("runtime_snapshot_sha256", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_single_point_results_v1"},
)

ENERGY_FORCE_PAIR_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("frame_id", pa.string()),
        ("task_id", pa.string()),
        # 두 계보가 공유하는 중립 식별 컬럼. 흡착 계보는 surface_id/adsorbate 값을,
        # bulk 구조 DB 계보는 structure_hash/source_label 값을 담는다 (summary가 명시).
        ("structure_ref", pa.string()),
        ("group_label", pa.string()),
        ("natoms", pa.int32()),
        ("atomic_numbers", _LIST_I16),
        ("tags", _LIST_I8),
        ("primary_parity_included", pa.bool_()),
        ("selected_anomaly_detected_codes", _LIST_I8),
        ("audit_membership_codes", _LIST_I8),
        ("sevennet_energy_eV", pa.float64()),
        ("vasp_e0_eV", pa.float64()),
        ("vasp_free_energy_eV", pa.float64()),
        ("sevennet_energy_per_atom_eV", pa.float64()),
        ("vasp_e0_per_atom_eV", pa.float64()),
        ("energy_per_atom_error_sevennet_minus_vasp_e0_eV", pa.float64()),
        ("sevennet_forces_eV_A", _LIST_F64),
        ("vasp_forces_eV_A", _LIST_F64),
        ("force_error_eV_A", _LIST_F64),
        ("method_id", pa.string()),
        ("sevennet_protocol_id", pa.string()),
        ("vasp_protocol_id", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_energy_force_pairs_v2"},
)

METRIC_SCHEMA = pa.schema(
    [
        ("campaign_id", pa.string()),
        ("metric_scope", pa.string()),
        ("group_key", pa.string()),
        ("metric_name", pa.string()),
        ("metric_status", pa.string()),
        ("n", pa.int64()),
        ("value", pa.float64()),
        ("unit", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_tower_vasp_metrics_v1"},
)


def structure_from_prepared_frame_row(row: Mapping[str, Any]):
    """prepared-frame row에서 VASP와 SevenNet이 공유할 구조를 복원한다.

    저장 schema를 아는 이 repository 계층이 역변환도 한 번만 소유합니다. 따라서 reference
    pool 계산과 누리온 worker가 서로 다른 복원 함수를 만들지 않고 같은 원자 순서·tag·PBC
    계약을 사용합니다.
    """

    import numpy as np
    from ase import Atoms

    from arcas.structures.base import AtomicStructure

    numbers = np.asarray(row["atomic_numbers"], dtype=int)
    is_generic = "positions_A" in row
    positions = np.asarray(
        row["positions_A"] if is_generic else row["comparison_positions_A"],
        dtype=float,
    ).reshape(-1, 3)
    tags = np.asarray(row["tags"], dtype=int)
    atom_indices = np.asarray(row["atom_indices"], dtype=np.int64)
    if not (len(numbers) == len(positions) == len(tags) == len(atom_indices)):
        raise ValueError("prepared frame atom arrays have inconsistent lengths")
    atoms = Atoms(
        numbers=numbers,
        positions=positions,
        cell=np.asarray(
            row["cell_A"] if is_generic else row["comparison_cell_A"], dtype=float
        ).reshape(3, 3),
        pbc=tuple(
            bool(value)
            for value in (
                row["calculation_pbc"] if is_generic else row["comparison_pbc"]
            )
        ),
        tags=tags,
    )
    atoms.new_array("atom_index", atom_indices)
    return AtomicStructure(atoms, structure_id=str(row["frame_id"]))


def source_to_vasp_cell_basis_permutation_from_prepared_row(
    row: Mapping[str, Any],
) -> tuple[int, ...]:
    """서로 다른 prepared-row 용어를 공통 VASP cell 순열로 해석한다.

    입력값
    ------
    row
        기존 energy-force의 comparison-cell row 또는 출처 독립 single-point의
        calculation-cell row입니다.

    기능
    ----
    두 입력 계보가 의도적으로 사용하는 서로 다른 저장 필드명을 storage 경계에서만
    해석합니다. worker가 각 Parquet schema의 이름을 직접 알지 않게 해야 새 구조 출처를
    추가해도 누리온 실행 코드를 다시 분기하지 않기 때문입니다.

    반환값
    ------
    source cell에서 실제 VASP 입력 cell로 가는 basis 순열입니다.

    오류
    ----
    지원 필드가 없거나 둘 다 존재하면 입력 계보를 모호하게 추측하지 않고 중단합니다.
    순열 값 자체의 허용 범위는 VASP 입력 작성 함수가 한 곳에서 검증합니다.
    """

    comparison_key = "source_to_comparison_cell_basis_permutation"
    calculation_key = "source_to_calculation_cell_basis_permutation"
    present = [key for key in (comparison_key, calculation_key) if key in row]
    if len(present) != 1:
        raise ValueError(
            "prepared row must contain exactly one source-to-cell basis "
            f"permutation field; found={present}"
        )
    return tuple(int(value) for value in row[present[0]])


class VaspValidationRepository:
    """Tower VASP campaign의 상대경로, schema와 append-only part 쓰기를 소유한다."""

    _CURRENT_INPUT_DIRECTORIES = (
        "inputs/prepared_frames",
        "inputs/sevennet_results",
        "inputs/vasp_tasks",
    )
    _LEGACY_INPUT_DIRECTORIES = (
        "inputs/frames",
        "inputs/sevennet_results",
        "inputs/tasks",
    )
    _GENERIC_INPUT_DIRECTORIES = (
        "inputs/prepared_structures",
        "inputs/vasp_tasks",
    )
    # 모든 실제 VASP campaign이 공유하는 실행·raw-result 계층입니다. workflow별
    # 후처리 directory를 여기에 넣으면 새 기능이 과거 campaign의 필수 조건이 되므로,
    # energy-force와 범용 single-point 결과는 아래 전용 목록으로 분리합니다.
    _COMMON_CAMPAIGN_DIRECTORIES = (
        "queue/pending",
        "queue/claimed",
        "queue/done",
        "queue/failed",
        "queue/worker_logs",
        "results/vasp_parts",
        "results/failure_parts",
        "work",
        "artifacts",
        "artifact_archives",
        "reports",
        "provenance",
        "launchers",
        "configs",
        "runtime",
    )
    _ENERGY_FORCE_DIRECTORIES = (
        "results/energy_force_pairs",
        "results/normal_metrics",
        "results/anomaly_audit",
    )
    _SINGLE_POINT_DIRECTORIES = (
        "results/single_point_results",
        "context",
    )
    _NEB_DIRECTORIES = ("results/neb", "context")
    # ReferencePool은 VASP queue를 실행하지 않는 읽기/SevenNet 계산 저장소입니다.
    # prepare가 config와 provenance를 쓰므로 새 pool에는 두 directory를 만들되,
    # 과거 schema-1 pool을 열 때는 legacy input layout 외에는 강제하지 않습니다.
    _REFERENCE_POOL_DIRECTORIES = ("configs", "provenance")

    _CALCULATION_TYPES = (
        "energy_force_validation",
        "vasp_single_point",
        "energy_force_reference_pool",
        "vasp_neb",
    )

    _STRUCTURE_SOURCES = ("adsorption_trajectory", "structure_db", "generic")

    def __init__(
        self,
        campaign_directory: Path,
        *,
        prepared_frames_directory: str,
        vasp_tasks_directory: str,
        structure_source: str = "adsorption_trajectory",
        calculation_type: str | None = None,
    ) -> None:
        """이미 검증되거나 생성된 campaign root 경로와 입구 스키마 종류를 보관한다.

        prepared frame 스키마는 구조의 출처(흡착 trajectory / 구조 DB)에 따라 다르고,
        선택은 기존 current/legacy 입력 layout 선택과 같은 패턴으로 open/create 시
        한 번만 일어난다 — 이후 코드에 스키마 분기가 퍼지지 않는다 (HEC 계획서 §4.3-1).
        """

        if structure_source not in self._STRUCTURE_SOURCES:
            raise ValueError(
                f"unsupported structure_source: {structure_source!r} "
                f"(supported: {list(self._STRUCTURE_SOURCES)})"
            )
        self.campaign_directory = campaign_directory
        self._prepared_frames_directory = prepared_frames_directory
        self._vasp_tasks_directory = vasp_tasks_directory
        self.structure_source = structure_source
        self.calculation_type = calculation_type
        self._task_schema = (
            BAND_TASK_SCHEMA if calculation_type == "vasp_neb" else TASK_SCHEMA
        )
        if structure_source == "generic":
            self._prepared_frame_schema = GENERIC_PREPARED_STRUCTURE_SCHEMA
        elif structure_source == "structure_db":
            self._prepared_frame_schema = BULK_PREPARED_FRAME_SCHEMA
        else:
            self._prepared_frame_schema = PREPARED_FRAME_SCHEMA

    @classmethod
    def create_new(
        cls,
        campaign_directory: str | Path,
        *,
        structure_source: str = "adsorption_trajectory",
        calculation_type: str,
    ) -> "VaspValidationRepository":
        """계산 종류에 맞는 새 빈 campaign root를 한 번 만든다.

        ``structure_source``는 prepared-row schema를, ``calculation_type``은 저장할
        directory 계약을 고릅니다. 두 개념을 따로 받으면 generic 구조 입력이 향후 다른
        계산에 쓰이더라도 출처 이름으로 workflow를 추측하지 않습니다.
        """

        root = Path(campaign_directory).expanduser().resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"campaign directory is not empty: {root}")
        if calculation_type not in cls._CALCULATION_TYPES:
            raise ValueError(
                f"unsupported calculation_type: {calculation_type!r} "
                f"(supported: {list(cls._CALCULATION_TYPES)})"
            )
        if (
            calculation_type in {"vasp_single_point", "vasp_neb"}
            and structure_source != "generic"
        ):
            raise ValueError(f"{calculation_type} requires structure_source='generic'")
        if (
            calculation_type not in {"vasp_single_point", "vasp_neb"}
            and structure_source == "generic"
        ):
            raise ValueError(
                "generic structure_source is reserved for vasp_single_point campaigns"
            )
        root.mkdir(parents=True, exist_ok=True)
        inputs = (
            cls._GENERIC_INPUT_DIRECTORIES
            if structure_source == "generic"
            else cls._CURRENT_INPUT_DIRECTORIES
        )
        if calculation_type == "energy_force_reference_pool":
            directories = (*inputs, *cls._REFERENCE_POOL_DIRECTORIES)
        elif calculation_type == "energy_force_validation":
            directories = (
                *inputs,
                *cls._COMMON_CAMPAIGN_DIRECTORIES,
                *cls._ENERGY_FORCE_DIRECTORIES,
            )
        else:
            directories = (
                *inputs,
                *cls._COMMON_CAMPAIGN_DIRECTORIES,
                *(
                    cls._NEB_DIRECTORIES
                    if calculation_type == "vasp_neb"
                    else cls._SINGLE_POINT_DIRECTORIES
                ),
            )
        for relative in directories:
            (root / relative).mkdir(parents=True, exist_ok=False)
        return cls(
            root,
            prepared_frames_directory=(
                "inputs/prepared_structures"
                if structure_source == "generic"
                else "inputs/prepared_frames"
            ),
            vasp_tasks_directory="inputs/vasp_tasks",
            structure_source=structure_source,
            calculation_type=calculation_type,
        )

    @classmethod
    def open_existing(
        cls, campaign_directory: str | Path
    ) -> "VaspValidationRepository":
        """기존 validation 저장소를 열되 역할별 필수 directory를 엄격히 검사한다.

        SevenNet ``energy_force_reference_pool``은 VASP를 실행하지 않는 읽기 전용 입력
        저장소이므로 queue/runtime/artifact archive가 없습니다. 반면 실제 VASP campaign은
        worker 재시작과 결과 보존에 이 directory들이 필요합니다. manifest 역할을 먼저
        확인해 두 저장소를 혼동하지 않으면서 legacy ReferencePool도 그대로 읽습니다.
        """

        root = Path(campaign_directory).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        manifest_path = root / "manifest.yaml"
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        document = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") not in {
            1,
            2,
            3,
        }:
            raise ValueError("unsupported or invalid Tower VASP manifest")
        if document.get("schema_version") == 2 and (
            document.get("calculation_type") != "vasp_single_point"
            or document.get("structure_source") != "generic"
        ):
            raise ValueError(
                "Tower VASP manifest schema 2 requires generic vasp_single_point"
            )

        is_neb = document.get("schema_version") == 3
        if is_neb and (
            document.get("calculation_type") != "vasp_neb"
            or document.get("structure_source") != "generic"
        ):
            raise ValueError("Tower VASP manifest schema 3 requires generic vasp_neb")
        is_reference_pool = (
            document.get("validation_type") == "energy_force_reference_pool"
        )
        is_generic = (
            document.get("schema_version") == 2
            and document.get("calculation_type") == "vasp_single_point"
            and document.get("structure_source") == "generic"
        )
        required = () if is_reference_pool else cls._COMMON_CAMPAIGN_DIRECTORIES
        if not is_reference_pool:
            required = (
                *required,
                *(
                    cls._NEB_DIRECTORIES
                    if is_neb
                    else (
                        cls._SINGLE_POINT_DIRECTORIES
                        if is_generic
                        else cls._ENERGY_FORCE_DIRECTORIES
                    )
                ),
            )
        missing = [relative for relative in required if not (root / relative).is_dir()]
        if missing:
            raise ValueError(f"campaign is missing required directories: {missing}")
        generic_layout = all(
            (root / relative).is_dir() for relative in cls._GENERIC_INPUT_DIRECTORIES
        ) and (is_generic or is_neb)
        current_layout = all(
            (root / relative).is_dir() for relative in cls._CURRENT_INPUT_DIRECTORIES
        )
        legacy_layout = all(
            (root / relative).is_dir() for relative in cls._LEGACY_INPUT_DIRECTORIES
        )
        if not generic_layout and not current_layout and not legacy_layout:
            raise ValueError("campaign has neither the current nor legacy input layout")
        return cls(
            root,
            prepared_frames_directory=(
                "inputs/prepared_structures"
                if generic_layout
                else ("inputs/prepared_frames" if current_layout else "inputs/frames")
            ),
            vasp_tasks_directory=(
                "inputs/vasp_tasks"
                if generic_layout or current_layout
                else "inputs/tasks"
            ),
            # 2026-08-18 이전 pool/campaign manifest에는 이 필드가 없고 전부 흡착
            # trajectory 출처였으므로 부재를 흡착으로 해석한다.
            structure_source=str(
                document.get("structure_source", "adsorption_trajectory")
            ),
            calculation_type=document.get("calculation_type"),
        )

    @staticmethod
    def _table(rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> pa.Table:
        """row key와 explicit schema를 검사해 Arrow Table을 만든다."""

        names = set(schema.names)
        normalized = []
        for index, row in enumerate(rows):
            keys = set(row)
            missing = sorted(names.difference(keys))
            unknown = sorted(keys.difference(names))
            if missing or unknown:
                raise ValueError(
                    f"Tower VASP row {index} has missing={missing}, unknown={unknown}"
                )
            normalized.append(dict(row))
        return pa.Table.from_pylist(normalized, schema=schema)

    def _write(
        self,
        relative_directory: str,
        schema: pa.Schema,
        part_name: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> Path:
        """row를 explicit schema로 검사해 append-only Parquet part로 쓴다."""

        if not rows:
            raise ValueError("cannot write an empty Tower VASP part")
        return write_part(
            self._table(rows, schema),
            self.campaign_directory / relative_directory,
            part_name,
        )

    def write_prepared_frames(self, part_name: str, rows) -> Path:
        """복원·comparison provenance frame row를 새 input part로 쓴다."""

        return self._write(
            self._prepared_frames_directory,
            self._prepared_frame_schema,
            part_name,
            rows,
        )

    def write_prepared_structures(self, part_name: str, rows) -> Path:
        """출처 독립 구조 row를 새 input part로 쓴다."""

        if self.structure_source != "generic":
            raise ValueError("prepared structures require structure_source='generic'")
        return self.write_prepared_frames(part_name, rows)

    def read_prepared_structures(self) -> pa.Table:
        """출처 독립 구조 part 전체를 읽는다."""

        if self.structure_source != "generic":
            raise ValueError("prepared structures require structure_source='generic'")
        return self.read_prepared_frames()

    def read_prepared_frames(self) -> pa.Table:
        """준비된 frame part 전체를 고정 schema Arrow table로 읽는다."""

        return read_dataset(
            self.campaign_directory / self._prepared_frames_directory,
            self._prepared_frame_schema,
        )

    def read_prepared_frame(
        self,
        frame_id: str,
        input_part_reference: str,
    ) -> dict[str, Any]:
        """task가 명시한 prepared-frame part 하나에서 정확한 row를 반환한다.

        12,000-row 전체 dataset을 task마다 다시 읽지 않도록 task table의 part reference를
        권위 경로로 사용합니다. 경로가 prepared-frame directory를 벗어나면 읽기 전에
        거부하여 bundle 내부 path traversal도 막습니다.
        """

        relative = Path(str(input_part_reference))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("prepared-frame part reference must be bundle-relative")
        directory = (
            self.campaign_directory / self._prepared_frames_directory
        ).resolve()
        part = (self.campaign_directory / relative).resolve()
        if not part.is_relative_to(directory) or not part.is_file():
            raise FileNotFoundError(
                f"prepared-frame part is outside/missing: {relative}"
            )
        table = pq.read_table(part, schema=self._prepared_frame_schema)
        selected = table.filter(pc.equal(table["frame_id"], frame_id))
        if selected.num_rows != 1:
            raise ValueError(
                "prepared frame lookup requires one row for "
                f"{frame_id!r}; found={selected.num_rows}"
            )
        return selected.to_pylist()[0]

    def write_sevennet_results(self, part_name: str, rows) -> Path:
        """현재 서버에서 계산한 SevenNet full-force result part를 쓴다."""

        return self._write(
            "inputs/sevennet_results", SEVENNET_RESULT_SCHEMA, part_name, rows
        )

    def read_sevennet_results(self) -> pa.Table:
        """SevenNet input result part 전체를 고정 schema로 읽는다."""

        return read_dataset(
            self.campaign_directory / "inputs/sevennet_results", SEVENNET_RESULT_SCHEMA
        )

    def write_tasks(self, part_name: str, rows) -> Path:
        """누리온에서 실행할 작은 VASP task reference part를 쓴다."""

        if self.calculation_type == "vasp_neb":
            defaults = {
                "task_kind": "ordinary",
                "band_id": None,
                "stage_id": None,
                "parent_task_ids": [],
                "required_parent_commits": [],
                "attempt_id": None,
                "generation": 0,
            }
            rows = [{**defaults, **dict(row)} for row in rows]
            for row in rows:
                if not row["band_id"] or not row["stage_id"]:
                    raise ValueError("native band tasks require band_id and stage_id")
        return self._write(
            self._vasp_tasks_directory, self._task_schema, part_name, rows
        )

    def read_tasks(self) -> pa.Table:
        """준비된 VASP task reference 전체를 읽는다."""

        return read_dataset(
            self.campaign_directory / self._vasp_tasks_directory,
            self._task_schema,
        )

    def write_vasp_result_part(self, part_name: str, row) -> Path:
        """worker run 하나의 성공 VASP 결과를 원자적 part로 쓴다."""

        return self._write("results/vasp_parts", VASP_RESULT_SCHEMA, part_name, [row])

    def write_vasp_results(self, part_name: str, rows) -> Path:
        """finalize 시 성공 결과 여러 건을 동일 schema의 compact part로 쓴다."""

        return self._write("results/vasp_parts", VASP_RESULT_SCHEMA, part_name, rows)

    def vasp_result_part_path(self, part_name: str) -> Path:
        """task ID에서 정한 성공 result part의 예상 경로를 반환한다."""

        from arcas.storage.parquet_parts import validate_part_name

        validate_part_name(part_name)
        return (
            self.campaign_directory / "results/vasp_parts" / f"part-{part_name}.parquet"
        )

    def read_vasp_result_part(self, part_name: str) -> dict[str, Any] | None:
        """전체 result dataset을 스캔하지 않고 예상 part 한 건만 읽는다."""

        path = self.vasp_result_part_path(part_name)
        if not path.is_file():
            return None
        table = pq.read_table(path, schema=VASP_RESULT_SCHEMA)
        if table.num_rows != 1:
            raise ValueError(f"VASP result part must contain one row: {path}")
        return table.to_pylist()[0]

    def read_vasp_results(self) -> pa.Table:
        """성공한 VASP result part 전체를 읽는다."""

        return read_dataset(
            self.campaign_directory / "results/vasp_parts", VASP_RESULT_SCHEMA
        )

    def write_failure_part(self, part_name: str, row) -> Path:
        """실패 record를 쓰되 같은 이름·같은 값의 recovery 재호출은 멱등 허용한다.

        controller가 lease 회수 record를 쓴 직후 종료되면 다음 controller가 같은 회수를
        재확인할 수 있습니다. 기존 값이 완전히 같을 때만 재사용하고 다른 값이면 append-only
        원칙대로 오류를 내어 실패 audit 충돌을 숨기지 않습니다.
        """

        from arcas.storage.parquet_parts import validate_part_name

        validate_part_name(part_name)
        table = self._table([row], FAILURE_SCHEMA)
        target = (
            self.campaign_directory
            / "results/failure_parts"
            / f"part-{part_name}.parquet"
        )
        if target.is_file():
            existing = pq.read_table(target, schema=FAILURE_SCHEMA)
            if existing.to_pylist() != table.to_pylist():
                raise ValueError(f"existing failure part differs: {target}")
            return target
        return write_part(
            table,
            self.campaign_directory / "results/failure_parts",
            part_name,
        )

    def write_failures(self, part_name: str, rows) -> Path:
        """finalize 시 attempt 실패 여러 건을 동일 schema의 compact part로 쓴다."""

        return self._write("results/failure_parts", FAILURE_SCHEMA, part_name, rows)

    def read_failures(self) -> pa.Table:
        """모든 attempt failure part를 읽어 audit 분모를 보존한다."""

        return read_dataset(
            self.campaign_directory / "results/failure_parts", FAILURE_SCHEMA
        )

    def write_energy_force_pairs(self, part_name: str, rows) -> Path:
        """SevenNet–VASP 1:1 성공 pair를 finalize part로 쓴다."""

        return self._write(
            "results/energy_force_pairs", ENERGY_FORCE_PAIR_SCHEMA, part_name, rows
        )

    def read_energy_force_pairs(self) -> pa.Table:
        """finalized energy-force pair part 전체를 읽는다."""

        return read_dataset(
            self.campaign_directory / "results/energy_force_pairs",
            ENERGY_FORCE_PAIR_SCHEMA,
        )

    def write_energy_force_metrics(self, part_name: str, rows) -> Path:
        """normal primary scalar metric row를 새 part로 쓴다."""

        return self._write("results/normal_metrics", METRIC_SCHEMA, part_name, rows)

    def read_energy_force_metrics(self) -> pa.Table:
        """정상 primary parity의 scalar metric part를 모두 읽는다."""

        return read_dataset(
            self.campaign_directory / "results/normal_metrics",
            METRIC_SCHEMA,
        )

    def write_anomaly_audit_pairs(self, part_name: str, rows) -> Path:
        """주 통계에서 분리한 anomaly audit pair를 같은 명시적 schema로 쓴다."""

        return self._write(
            "results/anomaly_audit",
            ENERGY_FORCE_PAIR_SCHEMA,
            part_name,
            rows,
        )

    def read_anomaly_audit_pairs(self) -> pa.Table:
        """anomaly code membership이 하나 이상인 pair part를 읽는다."""

        return read_dataset(
            self.campaign_directory / "results/anomaly_audit",
            ENERGY_FORCE_PAIR_SCHEMA,
        )

    def write_single_point_results(self, part_name: str, rows) -> Path:
        """task별 성공/실패가 합쳐진 공통 single-point 결과를 쓴다."""

        return self._write(
            "results/single_point_results",
            SINGLE_POINT_RESULT_SCHEMA,
            part_name,
            rows,
        )

    def read_single_point_results(self) -> pa.Table:
        """정규화된 공통 single-point 결과 전체를 읽는다."""

        return read_dataset(
            self.campaign_directory / "results/single_point_results",
            SINGLE_POINT_RESULT_SCHEMA,
        )
