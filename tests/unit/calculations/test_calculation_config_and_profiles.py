from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.calculations import (
    CalculationConfig,
    CalculationTask,
    ExecutionBatchProfileRegistry,
)


def test_default_calculation_config_has_approved_contracts() -> None:
    """Return a basic YAML that provides approved task/relaxation values as an immutable object."""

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
    """Return the boundary as specified by C2-B (64/32/12/4) directly from the YAML file."""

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
    """Do not silently replace similar profiles when FlashTP or MPS conditions differ."""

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
    """Preserve null for a single-modality model when loading its batch profile."""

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
    # The 216-atom HEC bulk corresponds to the last bucket (4).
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
    """Fix the interpretation of the sevennet_zero checkpoint to include the manifest's size and
    SHA256.
    """

    from arcas.calculations.sevennet import (
        default_artifact_manifest_path,
        resolve_model_artifact,
    )
    from arcas.config.loader import load_yaml_mapping

    manifest = default_artifact_manifest_path()
    entry = load_yaml_mapping(manifest)["artifacts"]["sevennet_zero"]
    checkpoint = manifest.parent.parent / entry["packaged_path"]
    if not checkpoint.is_file():
        # A public checkout omits model weights. Test the missing-file path too.
        with pytest.raises(FileNotFoundError, match="sevennet_zero"):
            resolve_model_artifact("sevennet_zero")
        assert checkpoint.name == "checkpoint_sevennet_0.pth"
        assert entry["size_bytes"] == 10268648
        assert (
            entry["sha256"]
            == "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36"
        )
        return
    artifact = resolve_model_artifact("sevennet_zero")
    assert artifact.path.name == "checkpoint_sevennet_0.pth"
    assert artifact.size_bytes == 10268648
    assert artifact.sha256 == (
        "7052cb42b7b3be42b40b97fa0d21077a48c54b5548948fc4dcf346629f813c36"
    )
