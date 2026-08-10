from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.calculations import (
    CalculationTask,
    ExecutionBatchProfileRegistry,
    CalculationConfig,
)


def test_default_calculation_config_has_approved_contracts() -> None:
    """기본 YAML이 승인된 task/relaxation 값을 immutable 객체로 제공한다."""

    config = CalculationConfig.from_yaml()

    assert config.execution.device == "cuda"
    assert config.execution.flash_tp_enabled is True
    assert config.execution.gpu_profile_id == "rtx_6000_ada_48gb"
    assert config.relaxation.optimizer == "BFGS"
    assert config.relaxation.max_steps == 100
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
        method_id="rpbe",
        task=CalculationTask.SINGLE_POINT_WITH_FORCES,
    )

    assert profile.validation_status == "initial_unvalidated"
    assert profile.execution_unit == "active_batch_size"
    assert [profile.value_for(natoms) for natoms in (1, 59, 60, 119, 120, 199, 200)] == [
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
            method_id="rpbe",
            task="single_point_without_forces",
        )

    with pytest.raises(KeyError, match="no exact execution profile"):
        registry.resolve(
            gpu_profile_id="rtx_6000_ada_48gb",
            model_artifact_id="sevennet_omni",
            modal="oc20",
            flash_tp_enabled=True,
            method_id="rpbe-d3",
            task="relaxation",
            mps_enabled=True,
        )
