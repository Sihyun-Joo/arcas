from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.calculations import (
    CalculationConfig,
    CalculationTask,
    ExecutionBatchProfileRegistry,
)


def test_default_calculation_config_has_approved_contracts() -> None:
    """기본 YAML이 승인된 task/relaxation 값을 immutable 객체로 제공한다."""

    config = CalculationConfig.from_yaml()

    assert config.execution.device == "cuda"
    assert config.execution.flash_tp_enabled is True
    assert config.execution.gpu_profile_id == "rtx_6000_ada_48gb"
    assert config.relaxation.optimizer == "BFGS"
    assert config.relaxation.max_steps == 500
    assert config.relaxation.fmax_eV_A == 0.03
    assert config.relaxation.protocol_id == "fixed-cell-bfgs-v2"
    assert config.relaxation.maxstep_A == 0.2
    assert config.relaxation.alpha_eV_A2 == 70.0
    assert config.relaxation.trajectory_interval == 1

    with pytest.raises(FrozenInstanceError):
        config.relaxation.max_steps = 200  # type: ignore[misc]


def test_with_force_profile_uses_selected_initial_rolling_batch_values() -> None:
    """C2-B로 정한 64/32/12/4와 경계가 YAML 그대로 조회된다."""

    registry = ExecutionBatchProfileRegistry()
    profile = registry.resolve(
        gpu_profile_id="rtx_6000_ada_48gb",
        model_artifact_id="sevennet_omni",
        modal="oc20",
        flash_tp_enabled=True,
        method_id="oc20",
        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
    )

    assert profile.validation_status == "initial_unvalidated"
    assert profile.execution_unit == "active_batch_size"
    assert [
        profile.value_for(natoms) for natoms in (1, 59, 60, 119, 120, 199, 200)
    ] == [
        64,
        64,
        32,
        32,
        12,
        12,
        4,
    ]
    assert profile.gpu_name == "NVIDIA RTX 6000 Ada Generation"
    assert profile.nominal_vram_GB == 48


def test_profile_resolution_never_uses_a_near_match() -> None:
    """FlashTP 또는 MPS 조건이 다르면 유사 profile로 조용히 대체하지 않는다."""

    registry = ExecutionBatchProfileRegistry()

    with pytest.raises(KeyError, match="no exact execution profile"):
        registry.resolve(
            gpu_profile_id="rtx_6000_ada_48gb",
            model_artifact_id="sevennet_omni",
            modal="oc20",
            flash_tp_enabled=False,
            method_id="oc20",
            task="single_point_without_forces",
        )

    with pytest.raises(KeyError, match="no exact execution profile"):
        registry.resolve(
            gpu_profile_id="rtx_6000_ada_48gb",
            model_artifact_id="sevennet_omni",
            modal="oc20",
            flash_tp_enabled=True,
            method_id="oc20-d3",
            task="relaxation",
            mps_enabled=True,
        )


def test_zero_profile_matches_only_null_modal() -> None:
    """modal: null은 "단일-모달 모델"이라는 확정값으로 exact-match된다 (결정 14-④).

    mps_enabled의 null("모름")과 의미가 다르다 — None 요청은 None profile과만 짝이
    되고, 문자열 modal 요청이 zero profile로 조용히 넘어가지 않아야 한다.
    """

    from arcas.calculations.batch_profiles import ExecutionBatchProfileRegistry
    from arcas.calculations.calculation_identifiers import CalculationTask

    registry = ExecutionBatchProfileRegistry()
    profile = registry.resolve(
        gpu_profile_id="rtx_6000_ada_48gb",
        model_artifact_id="sevennet_zero",
        modal=None,
        flash_tp_enabled=True,
        method_id="zero",
        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
    )
    assert profile.profile_id == "rtx6000ada_zero_single_point_with_forces_v1"
    # 216원자 HEC bulk는 마지막 bucket(4)에 해당한다.
    assert profile.value_for(216) == 4

    with pytest.raises(KeyError):
        registry.resolve(
            gpu_profile_id="rtx_6000_ada_48gb",
            model_artifact_id="sevennet_zero",
            modal="oc20",
            flash_tp_enabled=True,
            method_id="zero",
            task=CalculationTask.SINGLE_POINT_WITH_FORCES,
        )


def test_sevennet_zero_artifact_resolves_from_manifest() -> None:
    """sevennet_zero checkpoint가 manifest의 크기·SHA256과 함께 해석됨을 고정한다."""

    from arcas.calculations.sevennet import resolve_model_artifact

    artifact = resolve_model_artifact("sevennet_zero")
    assert artifact.path.name == "checkpoint_sevennet_0.pth"
    assert artifact.size_bytes == 10268648
    assert artifact.sha256 == (
        "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36"
    )
