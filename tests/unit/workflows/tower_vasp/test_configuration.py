from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.configuration import (
    EnergyForceSubsetConfig,
    EnergyForceVaspBundleConfig,
    TowerVaspConfig,
)


def test_root_config_loads_once_as_nested_immutable_contract() -> None:
    """세 새 YAML과 기존 네 설정 source가 서로 맞는 immutable root가 된다."""

    config = TowerVaspConfig.from_yaml_paths()

    assert config.energy_force.adsorbates == ("H", "O", "OH", "OOH")
    assert dict(config.energy_force.datapoints_per_adsorbate) == {
        "H": 50,
        "O": 50,
        "OH": 50,
        "OOH": 50,
    }
    assert config.energy_force.source_pbc == (True, True, False)
    assert config.energy_force.comparison_pbc == (True, True, True)
    assert config.vasp_protocol.method_id == "rpbe-d3"
    assert config.nurion.queues["normal"]["select"] == 2
    assert config.nurion.controller["walltime"] == "12:00:00"
    assert config.nurion.worker["task_timeout_s"] == 21600
    assert config.nurion.worker["maximum_calculation_attempts"] == 3
    assert config.nurion.worker["maximum_infrastructure_retries"] == 5
    with pytest.raises(TypeError):
        config.nurion.queues["normal"]["select"] = 1  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        config.energy_force.base_seed = 1  # type: ignore[misc]


def test_config_snapshots_are_plain_independent_copies() -> None:
    """manifest용 dictionary를 바꿔도 실행 중 root config는 바뀌지 않는다."""

    config = TowerVaspConfig.from_yaml_paths()
    snapshot = config.nurion.to_dict()
    assert snapshot["schema_version"] == 4
    assert "stdout_tail_lines" not in snapshot["artifacts"]
    assert "keep_failed_work_directory" not in snapshot["artifacts"]
    snapshot["queues"]["normal"]["select"] = 99

    assert config.nurion.queues["normal"]["select"] == 2


def test_vasp_bundle_config_resolves_relative_paths_and_freezes_targets(tmp_path) -> None:
    """workspace YAML 상대경로와 표본 mapping을 실행 시작 시 한 번 고정한다."""

    pool = tmp_path / "pool"
    pool.mkdir()
    path = tmp_path / "bundle.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 3,
            "campaign_id": "pilot-v1",
            "input": {"reference_pool_directory": "pool"},
            "selection": {
                "datapoints_per_adsorbate": {"H": 2},
                "selection_seed": 7,
                "frame_ids_path": None,
            },
            "storage": {"prepared_frames_per_part": 100},
            "output": {
                "local_run_directory": "runs",
                "outgoing_directory": "outgoing",
            },
        },
        replace_existing=False,
    )

    config = EnergyForceVaspBundleConfig.from_yaml(path)
    assert config.reference_pool_directory == pool
    assert config.campaign_directory == tmp_path / "runs/pilot-v1"
    assert config.bundle_path == tmp_path / "outgoing/pilot-v1.tgz"
    with pytest.raises(TypeError):
        config.datapoints_per_adsorbate["H"] = 3  # type: ignore[index]


def test_energy_force_subset_config_resolves_paths_axes_and_freezes_targets(
    tmp_path,
) -> None:
    """부분집합 YAML의 seed·공통축·경로를 실행 시작 시 한 번 고정한다."""

    result = tmp_path / "source-result"
    result.mkdir()
    path = tmp_path / "subset.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 2,
            "source": {"result_directory": "source-result"},
            "sampling": {
                "structures_per_adsorbate": {"H": 2, "O": 2},
                "random_seed": 20260817,
            },
            "plot": {
                "energy_per_atom_axis_limits_eV": [None],
                "force_component_axis_limits_eV_A": [None, [-10.0, 10.0]],
            },
            "output": {"directory": "subset-output"},
        },
        replace_existing=False,
    )

    config = EnergyForceSubsetConfig.from_yaml(path)

    assert config.result_directory == result
    assert config.output_directory == tmp_path / "subset-output"
    assert config.random_seed == 20260817
    assert config.energy_per_atom_axis_limits_eV == (None,)
    assert config.force_component_axis_limits_eV_A == (None, (-10.0, 10.0))
    with pytest.raises(TypeError):
        config.structures_per_adsorbate["H"] = 3  # type: ignore[index]


def test_energy_force_subset_config_rejects_invalid_axis_limits(tmp_path) -> None:
    """parity 공통축은 유한한 minimum < maximum 두 값만 허용한다."""

    result = tmp_path / "source-result"
    result.mkdir()
    path = tmp_path / "subset.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 2,
            "source": {"result_directory": "source-result"},
            "sampling": {
                "structures_per_adsorbate": {"H": 1},
                "random_seed": 1,
            },
            "plot": {
                "energy_per_atom_axis_limits_eV": [[10.0, -10.0]],
                "force_component_axis_limits_eV_A": [None],
            },
            "output": {"directory": "subset-output"},
        },
        replace_existing=False,
    )

    with pytest.raises(ValueError, match="minimum < maximum"):
        EnergyForceSubsetConfig.from_yaml(path)


def test_root_config_rejects_cross_validation_mismatches() -> None:
    """method↔protocol·NCORE·PBC 교차검증의 거부 동작을 리팩터 전에 고정한다 (Phase 1).

    Phase 1에서 rpbe-d3 하드코딩 가드가 protocol_type 계약 조회로 바뀐 뒤에도 같은
    입력이 같은 이유로 거부되어야 한다. 기본 YAML을 실제로 읽고 dataclasses.replace로
    한 필드씩만 바꿔, 임시 YAML 없이 현행 거부 경로 전부를 공개 계약으로 고정한다.
    """

    config = TowerVaspConfig.from_yaml_paths()
    protocol = config.vasp_protocol

    with pytest.raises(ValueError, match="method_id do not match"):
        replace(config, vasp_protocol=replace(protocol, method_id="rpbe"))
    with pytest.raises(ValueError, match="does not match loaded protocol"):
        replace(config, vasp_protocol=replace(protocol, protocol_id="oc20-unknown"))
    with pytest.raises(ValueError, match="not divisible by NCORE"):
        replace(
            config,
            vasp_protocol=replace(protocol, incar={**dict(protocol.incar), "NCORE": 7}),
        )
    with pytest.raises(ValueError, match="source_pbc"):
        replace(config.energy_force, source_pbc=(True, True, True))
    with pytest.raises(ValueError, match="comparison pbc"):
        replace(config.energy_force, comparison_pbc=(True, True, False))


def test_root_config_validates_kpar_pool_divisibility() -> None:
    """KPAR 반영 NCORE 일반식이 enabled 큐 전수에 대해 load 시점에 판정함을 고정한다.

    HEC 계획서 §5.2: 잘못된 KPAR/NCORE 조합은 누리온 제출 전에 죽어야 한다.
    norm_skl 40 rank가 가장 작은 큐이므로 KPAR=3(40 비가분)과 KPAR=2·NCORE=8
    (pool 20 비가분)이 대표 거부 사례다.
    """

    config = TowerVaspConfig.from_yaml_paths()
    incar = {
        "SYSTEM": "HEC216-test",
        "GGA": "PE",
        "ENCUT": 520.0,
        "PREC": "Accurate",
        "ALGO": "Fast",
        "EDIFF": 1.0e-5,
        "ISMEAR": 0,
        "SIGMA": 0.05,
        "ISPIN": 1,
        "ISYM": 0,
        "LREAL": "Auto",
        "LASPH": True,
        "LWAVE": False,
        "LCHARG": False,
        "ICHARG": 2,
        "NELM": 100,
        "NELMIN": 4,
        "NSW": 0,
        "IBRION": -1,
        "ISIF": 2,
        "LMAXMIX": 6,
        "NCORE": 4,
        "KPAR": 2,
    }

    def mptrj_config(**incar_changes):
        protocol = replace(
            config.vasp_protocol,
            protocol_id="mptrj-pbe-ispin1-static",
            protocol_type="mptrj-pbe-static",
            method_id="pbe",
            incar={**incar, **incar_changes},
            kpoint_grid_mode="isotropic",
            kpoint_z_grid=None,
            potcar_setup_profile="mp_like",
            potcar_element_variants={"H": ""},
        )
        energy_force = replace(
            config.energy_force,
            sevennet_method_id="pbe",
            vasp_protocol_id="mptrj-pbe-ispin1-static",
        )
        return replace(config, vasp_protocol=protocol, energy_force=energy_force)

    # KPAR=2·NCORE=4는 모든 enabled 큐(40/64/128 rank)에서 나누어떨어져 통과한다.
    accepted = mptrj_config()
    assert accepted.vasp_protocol.incar["KPAR"] == 2

    with pytest.raises(ValueError, match="not divisible by KPAR"):
        mptrj_config(KPAR=3)
    with pytest.raises(ValueError, match="not divisible by NCORE"):
        mptrj_config(NCORE=8)
