"""대용량 adsorption trajectory에서 정상 energy-force frame을 재현 가능하게 선택한다."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
import math
from typing import Any

import numpy as np

from arcas.adsorption.anomalies import (
    AdsorptionAnomalyCode,
    assess_adsorption_anomaly,
)
from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.config.checksums import text_sha256
from arcas.storage.adsorption_traj_repository import (
    AdsorptionTrajectoryRepository,
    ReconstructedAdsorptionFrame,
)
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.configuration import EnergyForceValidationConfig


def make_energy_force_frame_id(
    surface_id: str,
    adsorbate: str,
    source: str,
    config_idx: int,
    frame_index: int,
    trajectory_campaign: str = "",
) -> str:
    """선택 trajectory frame의 사람이 읽을 수 있는 안정적 ID를 만든다.

    source row 번호는 Parquet를 다시 쓰면 바뀔 수 있으므로 ID 재료로 쓰지 않습니다.
    heuristic/random이 같은 ``config_idx``를 가질 수 있어 ``source``를 반드시 포함합니다.
    OOH에만 존재하는 ``trajectory_campaign``은 source archive의 고유 키이므로 값이 있을 때만
    사람이 읽을 수 있는 ``trajcamp-*`` 조각으로 추가합니다.
    """

    text_values = {
        "surface_id": surface_id,
        "adsorbate": adsorbate,
        "source": source,
    }
    if any(not isinstance(value, str) or not value for value in text_values.values()):
        raise ValueError("frame ID text fields must be non-empty strings")
    if any("__" in value for value in text_values.values()):
        raise ValueError("frame ID source fields cannot contain the '__' separator")
    if config_idx < 0 or frame_index < 0:
        raise ValueError("config_idx and frame_index cannot be negative")
    if not isinstance(trajectory_campaign, str) or "__" in trajectory_campaign:
        raise ValueError("trajectory_campaign must be a string without '__'")
    campaign_component = (
        f"__trajcamp-{trajectory_campaign}" if trajectory_campaign else ""
    )
    return (
        f"{surface_id}__ads-{adsorbate}{campaign_component}__src-{source}__"
        f"cfg-{config_idx:03d}__frame-{frame_index:04d}"
    )


def _adsorbate_generator(campaign_seed: int, adsorbate: str) -> np.random.Generator:
    """흡착종 순서/추가에 영향받지 않는 명시적 PCG64 stream을 만든다."""

    digest = text_sha256(f"{campaign_seed}:{adsorbate}")
    seed = int(digest[:16], 16)
    return np.random.Generator(np.random.PCG64(seed))


def _anomaly_metadata(assessment) -> dict[str, Any]:
    """AnomalyAssessment를 enum 없는 구조 metadata로 바꾼다."""

    values = asdict(assessment)
    values["primary_code"] = int(assessment.primary_code)
    values["detected_codes"] = tuple(int(code) for code in assessment.detected_codes)
    values["label"] = assessment.label
    return values


def _with_selection_metadata(
    frame: ReconstructedAdsorptionFrame,
    *,
    frame_id: str,
    anomaly_metadata: dict[str, Any],
    primary_parity_included: bool,
    audit_membership_codes: tuple[int, ...],
) -> ReconstructedAdsorptionFrame:
    """source record를 바꾸지 않고 선택 provenance가 붙은 새 구조 record를 만든다."""

    selected_atoms = frame.selected_structure.to_atoms()
    selected_metadata = {
        **dict(frame.selected_structure.metadata),
        "frame_id": frame_id,
        "selected_frame_anomaly": anomaly_metadata,
        "primary_parity_included": primary_parity_included,
        "audit_membership_codes": audit_membership_codes,
    }
    selected = AtomicStructure(
        selected_atoms,
        structure_id=frame_id,
        metadata=selected_metadata,
    )
    initial = AtomicStructure(
        frame.initial_structure.to_atoms(),
        metadata={
            **dict(frame.initial_structure.metadata),
            "selected_frame_id": frame_id,
            "role": "anomaly_initial_reference",
        },
    )
    return replace(frame, initial_structure=initial, selected_structure=selected)


def _stratified_row_groups(
    total_row_groups: int,
    datapoint_count: int,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    """전체 파일에 분산된 ``ceil(sqrt(N))`` row-group을 seeded random으로 고른다.

    ``K``개 group에서 group당 약 ``N/K``개를 가져오면 디스크 재사용과 표본 분산의 두
    크기가 같습니다. 따라서 숨은 ``50`` 같은 campaign 상수 대신 ``K=ceil(sqrt(N))``을
    사용합니다. 각 구간 안의 실제 group은 전달받은 RNG로 하나씩 선택합니다.
    """

    if total_row_groups < 1 or datapoint_count < 1:
        raise ValueError("row-group count and datapoint count must be positive")
    count = min(total_row_groups, int(math.ceil(math.sqrt(datapoint_count))))
    selected: list[int] = []
    for stratum_index in range(count):
        start = (stratum_index * total_row_groups) // count
        stop = ((stratum_index + 1) * total_row_groups) // count
        selected.append(int(rng.integers(start, stop)))
    if len(set(selected)) != len(selected):
        raise AssertionError("stratified row-group selection produced duplicates")
    return tuple(selected)


def _row_group_quotas(datapoint_count: int, group_count: int) -> tuple[int, ...]:
    """정확한 목표 개수를 group 수로 나누며 앞 group에 나머지 한 개씩 배분한다."""

    if datapoint_count < 1 or group_count < 1 or group_count > datapoint_count:
        raise ValueError("invalid datapoint/group counts for quota allocation")
    base, remainder = divmod(datapoint_count, group_count)
    return tuple(base + (index < remainder) for index in range(group_count))


def order_frame_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """저장 part 순서와 무관하게 frame ID 기준의 유일한 row 순서를 만든다."""

    normalized = tuple(dict(row) for row in rows)
    frame_ids = [str(row["frame_id"]) for row in normalized]
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("frame rows contain duplicate frame_id values")
    return tuple(sorted(normalized, key=lambda row: str(row["frame_id"])))


def partition_frame_rows(
    rows: Sequence[Mapping[str, Any]],
    worker_index: int,
    worker_count: int,
) -> tuple[dict[str, Any], ...]:
    """고정 frame pool을 worker별로 겹침·누락 없이 round-robin 분할한다."""

    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker index/count is invalid")
    return order_frame_rows(rows)[worker_index::worker_count]


def select_frame_rows_by_group(
    rows: Sequence[Mapping[str, Any]],
    datapoints_per_group: Mapping[str, int],
    seed: int,
    *,
    group_column: str = "adsorbate",
) -> tuple[dict[str, Any], ...]:
    """고정 pool에서 그룹 라벨별 요청 개수를 재현 가능하게 부분 선택한다.

    VASP pilot처럼 이미 고정된 큰 SevenNet pool의 부분집합을 만들 때 사용합니다. 그룹은
    흡착 계보에서는 흡착종(``adsorbate`` 컬럼), bulk 구조 DB 계보에서는 출처
    (``source_label`` 컬럼)입니다. 그룹별 RNG stream을 분리하므로 mapping 순서나 다른
    그룹 추가가 기존 그룹의 선택을 바꾸지 않습니다.
    """

    targets = {str(label): int(count) for label, count in datapoints_per_group.items()}
    if not targets or min(targets.values()) < 1:
        raise ValueError("datapoints_per_group must contain positive counts")
    ordered = order_frame_rows(rows)
    selected: list[dict[str, Any]] = []
    for group in sorted(targets):
        candidates = tuple(row for row in ordered if row[group_column] == group)
        requested = targets[group]
        if len(candidates) < requested:
            raise ValueError(
                f"not enough frame rows for group {group!r}: "
                f"required={requested}, found={len(candidates)}"
            )
        generator = _adsorbate_generator(seed, group)
        indices = np.sort(
            generator.choice(len(candidates), size=requested, replace=False)
        )
        selected.extend(candidates[int(index)] for index in indices)
    return tuple(selected)


def select_frame_rows_by_ids(
    rows: Sequence[Mapping[str, Any]],
    frame_ids: Sequence[str],
) -> tuple[dict[str, Any], ...]:
    """명시한 frame ID를 입력 순서 그대로, 누락·중복 없이 선택한다.

    KNL/SKL처럼 같은 구조를 1:1 비교할 때 seed 재추첨은 충분하지 않습니다. 이 함수는
    첫 campaign에서 고정한 ID 목록 자체를 다음 campaign의 입력으로 사용하게 합니다.
    """

    requested = tuple(str(value) for value in frame_ids)
    if not requested or any(not value for value in requested):
        raise ValueError("explicit frame_ids must contain non-empty strings")
    if len(requested) != len(set(requested)):
        raise ValueError("explicit frame_ids contain duplicates")
    available = {str(row["frame_id"]): dict(row) for row in order_frame_rows(rows)}
    missing = [frame_id for frame_id in requested if frame_id not in available]
    if missing:
        raise ValueError(f"explicit frame_ids are missing from ReferencePool: {missing[:5]}")
    return tuple(available[frame_id] for frame_id in requested)


def select_energy_force_frames(
    repository: AdsorptionTrajectoryRepository,
    validation_config: EnergyForceValidationConfig,
    anomaly_config: AdsorptionAnomalyConfig,
    rng: np.random.Generator,
) -> tuple[tuple[ReconstructedAdsorptionFrame, ...], dict[str, Any]]:
    """row-group-aware 방식으로 흡착종별 정상 frame 목표 개수를 정확히 선택한다.

    입력값
    ------
    repository
        row-group metadata/선택 row 읽기와 frame 복원을 담당하는 repository.
    validation_config, anomaly_config
        sampling quota/seed와 기존 ARCAS anomaly tolerance.
    rng
        ``numpy.random.PCG64``를 쓰는 campaign root Generator. 전역 ``np.random``은
        사용하지 않습니다.

    기능
    ----
    파일 전체를 ``ceil(sqrt(N))`` 구간으로 나누고 각 구간의 row-group 하나를 seeded
    random으로 선택합니다. group 안에서는 아직 쓰지 않은 ``surface_id``를 고른 뒤 그
    surface의 configuration 하나, 그 configuration의 실제 ``n_frames`` 안에서 frame 하나를
    각각 균등 선택합니다. screened/0-frame/anomaly 후보는 결과에서 제외하고 다음 surface로
    자동 보충합니다.

    반환값
    ------
    ``(selected_frames, sampling_summary)``. 정상 frame이 목표보다 하나라도 부족하면 결과를
    반환하지 않고 오류를 내므로 실제 SevenNet/VASP SCF 분모가 항상 YAML 목표와 같습니다.

    오류
    ----
    PCG64가 아니거나 모든 row-group을 소진해도 정상·고유 surface가 부족하면 오류를 냅니다.
    """

    anomaly_config.require_contact_multiplier()
    if not isinstance(repository, AdsorptionTrajectoryRepository):
        # 인공 repository를 쓰는 단위시험도 같은 public contract를 제공하면 됩니다.
        required = (
            "candidate_row_group_count",
            "read_candidate_row_group_metadata",
            "read_candidate_rows_from_group",
            "reconstruct_frame",
        )
        if any(not callable(getattr(repository, name, None)) for name in required):
            raise TypeError("repository does not implement the trajectory sampling contract")
    if not isinstance(rng, np.random.Generator) or not isinstance(
        rng.bit_generator, np.random.PCG64
    ):
        raise TypeError("energy-force sampling requires numpy Generator(PCG64)")

    # root RNG에서 한 번만 campaign seed를 뽑고 흡착종별 stream은 안정적 문자열 hash로
    # 분리합니다. YAML 순서를 바꾸거나 OOH를 뒤에 추가해도 기존 H/O/OH 선택이 유지됩니다.
    campaign_seed = int(rng.integers(0, np.iinfo(np.int64).max, dtype=np.int64))
    targets = dict(validation_config.datapoints_per_adsorbate)
    normal_counts = {label: 0 for label in targets}
    metadata_row_counts = {label: 0 for label in targets}
    assessed_frame_counts = {label: 0 for label in targets}
    screened_counts = {label: 0 for label in targets}
    zero_frame_counts = {label: 0 for label in targets}
    excluded_anomaly_primary_counts = {
        label: {code: 0 for code in (1, 2, 3, 4)} for label in targets
    }
    excluded_anomaly_membership_counts = {
        label: {code: 0 for code in (1, 2, 3, 4)} for label in targets
    }
    row_group_audit: dict[str, list[dict[str, Any]]] = {
        label: [] for label in targets
    }
    selected: list[ReconstructedAdsorptionFrame] = []
    selected_frame_ids: set[str] = set()
    selected_surface_ids: dict[str, set[str]] = {
        label: set() for label in targets
    }

    for adsorbate in sorted(targets):
        target = int(targets[adsorbate])
        generator = _adsorbate_generator(campaign_seed, adsorbate)
        total_row_groups = repository.candidate_row_group_count(adsorbate)
        initial_groups = _stratified_row_groups(total_row_groups, target, generator)
        initial_quotas = _row_group_quotas(target, len(initial_groups))
        initial_set = set(initial_groups)
        supplemental_groups = tuple(
            int(value)
            for value in generator.permutation(total_row_groups)
            if int(value) not in initial_set
        )
        group_plan = [
            (row_group_index, quota, "initial")
            for row_group_index, quota in zip(
                initial_groups, initial_quotas, strict=True
            )
        ]
        group_plan.extend(
            (row_group_index, target, "supplemental")
            for row_group_index in supplemental_groups
        )

        unfilled_initial_quota = 0
        for row_group_index, planned_quota, group_role in group_plan:
            remaining = target - normal_counts[adsorbate]
            if remaining == 0:
                break
            quota = min(
                planned_quota + (unfilled_initial_quota if group_role == "initial" else 0),
                remaining,
            )
            if group_role == "initial":
                unfilled_initial_quota = 0
            metadata = repository.read_candidate_row_group_metadata(
                adsorbate,
                row_group_index,
            )
            metadata_row_counts[adsorbate] += len(metadata)
            eligible_by_surface: dict[str, list[int]] = {}
            for record in metadata:
                if bool(record["is_screened_out"]):
                    screened_counts[adsorbate] += 1
                    continue
                if int(record["n_frames"]) < 1:
                    zero_frame_counts[adsorbate] += 1
                    continue
                surface_id = str(record["surface_id"])
                if surface_id in selected_surface_ids[adsorbate]:
                    continue
                eligible_by_surface.setdefault(surface_id, []).append(
                    int(record["row_group_row_index"])
                )

            surface_ids = list(eligible_by_surface)
            generator.shuffle(surface_ids)
            local_indices = [
                int(generator.choice(eligible_by_surface[surface_id]))
                for surface_id in surface_ids
            ]
            candidates = (
                repository.read_candidate_rows_from_group(
                    adsorbate,
                    row_group_index,
                    local_indices,
                )
                if local_indices
                else ()
            )
            selected_before = normal_counts[adsorbate]
            for candidate in candidates:
                if normal_counts[adsorbate] - selected_before >= quota:
                    break
                surface_id = str(candidate["surface_id"])
                if surface_id in selected_surface_ids[adsorbate]:
                    continue
                # 한 surface에서 configuration 하나만 균등 선택했으므로 anomaly가 나와도
                # 같은 surface의 다른 configuration으로 몰래 교체하지 않습니다.
                selected_surface_ids[adsorbate].add(surface_id)
                n_frames = int(candidate["n_frames"])
                frame_index = int(generator.integers(0, n_frames))
                frame = repository.reconstruct_frame(
                    adsorbate,
                    candidate,
                    frame_index,
                )
                assessment = assess_adsorption_anomaly(
                    frame.initial_structure.to_atoms(copy=False),
                    frame.selected_structure.to_atoms(copy=False),
                    config=anomaly_config,
                    reference_slab_atoms=None,
                )
                assessed_frame_counts[adsorbate] += 1
                if assessment.primary_code is not AdsorptionAnomalyCode.NORMAL:
                    primary_code = int(assessment.primary_code)
                    excluded_anomaly_primary_counts[adsorbate][primary_code] += 1
                    for code in assessment.detected_codes:
                        excluded_anomaly_membership_counts[adsorbate][int(code)] += 1
                    continue
                frame_id = make_energy_force_frame_id(
                    frame.surface_id,
                    frame.adsorbate,
                    frame.source,
                    frame.config_idx,
                    frame.frame_index,
                    frame.trajectory_campaign,
                )
                if frame_id in selected_frame_ids:
                    raise ValueError(f"duplicate selected frame_id: {frame_id}")
                selected_frame_ids.add(frame_id)
                normal_counts[adsorbate] += 1
                selected.append(
                    _with_selection_metadata(
                        frame,
                        frame_id=frame_id,
                        anomaly_metadata=_anomaly_metadata(assessment),
                        primary_parity_included=True,
                        audit_membership_codes=(),
                    )
                )
            selected_in_group = normal_counts[adsorbate] - selected_before
            if group_role == "initial":
                unfilled_initial_quota = quota - selected_in_group
            row_group_audit[adsorbate].append(
                {
                    "row_group_index": row_group_index,
                    "role": group_role,
                    "requested_normal_points": quota,
                    "selected_normal_points": selected_in_group,
                    "metadata_rows": len(metadata),
                    "eligible_unique_surfaces": len(eligible_by_surface),
                }
            )

        if normal_counts[adsorbate] != target:
            raise RuntimeError(
                f"normal frame sampling shortfall for {adsorbate}: "
                f"required={target}, selected={normal_counts[adsorbate]}, "
                f"row_groups_exhausted={total_row_groups}"
            )

    summary = {
        "selection_policy": (
            "stratified_row_group_unique_surface_configuration_uniform_"
            "frame_uniform_normal_only"
        ),
        "row_group_count_rule": "ceil(sqrt(datapoints))",
        "rng_bit_generator": "PCG64",
        "campaign_seed": campaign_seed,
        "requested_normal_points": targets,
        "selected_normal_points": normal_counts,
        "selected_unique_surface_count": {
            label: normal_counts[label] for label in targets
        },
        "metadata_rows_read": metadata_row_counts,
        "assessed_frame_count": assessed_frame_counts,
        "encountered_screened_out_metadata_rows": screened_counts,
        "encountered_zero_frame_metadata_rows": zero_frame_counts,
        "excluded_anomaly_primary_code_count": excluded_anomaly_primary_counts,
        "excluded_anomaly_membership_code_count": excluded_anomaly_membership_counts,
        "row_groups": row_group_audit,
        "selected_unique_frame_count": len(selected),
        "requested_data_points": sum(targets.values()),
        "selected_data_points": len(selected),
        "unique_scf_task_count": len(selected),
    }
    return tuple(selected), summary
