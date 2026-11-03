from __future__ import annotations

import shutil
from dataclasses import FrozenInstanceError, replace

import pytest

from arcas.calculations.vasp.vasp_config import ReciprocalDensityKpoints
from arcas.storage import write_atomic_yaml
from arcas.workflows.tower_vasp.configuration import (
    EnergyForceSubsetConfig,
    EnergyForceValidationConfig,
    EnergyForceVaspBundleConfig,
    TowerVaspCampaignConfig,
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
    assert config.vasp_protocol.method_id == "oc20-d3"
    assert config.hpc.queues["normal"]["nodes"] == 2
    assert config.hpc.site == "nurion" and config.hpc.kind == "pbs"
    assert tuple(config.hpc.queue_runtime("normal")["shell_prelude"]) == (
        "module load intel/19.1.2",
        "module load impi/19.1.2",
    )
    assert config.hpc.controller["walltime"] == "12:00:00"
    assert config.hpc.worker["task_timeout_s"] == 21600
    assert config.hpc.worker["maximum_calculation_attempts"] == 3
    assert config.hpc.worker["maximum_infrastructure_retries"] == 5
    with pytest.raises(TypeError):
        config.hpc.queues["normal"]["nodes"] = 1  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        config.energy_force.base_seed = 1  # type: ignore[misc]


def test_tower_loads_explicit_contact_yaml_and_preserves_archival_settings(
    tmp_path,
) -> None:
    from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig

    settings = AdsorptionAnomalyConfig.from_yaml().to_dict()
    settings["desorption_contact_multiplier"] = 1.6
    path = tmp_path / "anomalies.yaml"
    write_atomic_yaml(path, {"anomalies": settings}, replace_existing=False)
    loaded = TowerVaspConfig.from_yaml_paths(anomaly_config_path=path)
    assert loaded.anomaly.desorption_contact_multiplier == 1.6
    settings.pop("desorption_contact_multiplier")
    settings["desorption_height_A"] = 1.7
    archival_path = tmp_path / "old-anomalies.yaml"
    write_atomic_yaml(archival_path, {"anomalies": settings}, replace_existing=False)
    archived = TowerVaspConfig.from_yaml_paths(anomaly_config_path=archival_path)
    assert archived.anomaly.to_dict() == settings
    with pytest.raises(ValueError, match="archival only"):
        archived.anomaly.require_contact_multiplier()


def test_config_snapshots_are_plain_independent_copies() -> None:
    """manifest용 dictionary를 바꿔도 실행 중 root config는 바뀌지 않는다."""

    config = TowerVaspConfig.from_yaml_paths()
    snapshot = config.hpc.to_dict()
    assert snapshot["schema_version"] == 8
    assert snapshot["site"] == "nurion"
    assert "stdout_tail_lines" not in snapshot["artifacts"]
    assert "keep_failed_work_directory" not in snapshot["artifacts"]
    snapshot["queues"]["normal"]["nodes"] = 99

    assert config.hpc.queues["normal"]["nodes"] == 2


def test_generic_campaign_config_loads_without_energy_force(tmp_path) -> None:
    """범용 single-point campaign은 energy-force 표본 설정 없이 root config가 된다."""

    path = tmp_path / "campaign.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 1,
            "campaign_id": "generic-static-v1",
            "calculation_type": "vasp_single_point",
            "method_id": "oc20-d3",
            "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
            "storage": {"prepared_structures_per_part": 100},
        },
        replace_existing=False,
    )

    campaign = TowerVaspCampaignConfig.from_yaml(path)
    config = TowerVaspConfig.from_yaml_paths(campaign_config_path=path)

    assert campaign.prepared_structures_per_part == 100
    assert config.campaign_id == "generic-static-v1"
    assert config.calculation_type == "vasp_single_point"
    assert config.method.method_id == "oc20-d3"
    assert config.energy_force_workflow is None
    with pytest.raises(ValueError, match="no energy-force config"):
        _ = config.energy_force
    assert config.vasp_protocol.protocol_id == "oc20-rpbe-d3-static-v1"
    with pytest.raises(FrozenInstanceError):
        campaign.campaign_id = "changed"  # type: ignore[misc]


def test_generic_campaign_rejects_energy_force_only_config_paths(tmp_path) -> None:
    """generic loader가 anomaly·SevenNet batch 설정에 다시 결합되지 않도록 고정한다."""

    path = tmp_path / "campaign.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 1,
            "campaign_id": "generic-static-v1",
            "calculation_type": "vasp_single_point",
            "method_id": "oc20-d3",
            "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
            "storage": {"prepared_structures_per_part": 100},
        },
        replace_existing=False,
    )

    with pytest.raises(ValueError, match="cannot include energy-force"):
        TowerVaspConfig.from_yaml_paths(
            campaign_config_path=path,
            anomaly_config_path=tmp_path / "must-not-be-read.yaml",
        )


def test_root_config_rejects_mixed_generic_and_energy_force_children() -> None:
    """계산 종류와 전용 child config가 서로 다른 상태를 직접 생성해도 즉시 거부한다."""

    energy_force_config = TowerVaspConfig.from_yaml_paths()
    generic_campaign = replace(
        energy_force_config.campaign,
        calculation_type="vasp_single_point",
        prepared_structures_per_part=100,
    )
    with pytest.raises(ValueError, match="cannot include EnergyForceWorkflowConfig"):
        replace(energy_force_config, campaign=generic_campaign)
    with pytest.raises(ValueError, match="requires EnergyForceWorkflowConfig"):
        replace(energy_force_config, energy_force_workflow=None)


def test_generic_campaign_config_rejects_unknown_or_extra_contract(tmp_path) -> None:
    """새 campaign YAML은 오타난 계산 종류와 미검토 key를 조용히 받지 않는다."""

    path = tmp_path / "campaign.yaml"
    document = {
        "schema_version": 1,
        "campaign_id": "generic-static-v1",
        "calculation_type": "unknown",
        "method_id": "oc20-d3",
        "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
        "storage": {"prepared_structures_per_part": 100},
    }
    write_atomic_yaml(path, document, replace_existing=False)
    with pytest.raises(ValueError, match="supports only calculation_type"):
        TowerVaspCampaignConfig.from_yaml(path)

    path.unlink()
    document["calculation_type"] = "vasp_single_point"
    document["unexpected"] = True
    write_atomic_yaml(path, document, replace_existing=False)
    with pytest.raises(ValueError, match="schema 1 keys"):
        TowerVaspCampaignConfig.from_yaml(path)


def test_vasp_bundle_config_resolves_relative_paths_and_freezes_targets(
    tmp_path,
) -> None:
    """workspace YAML 상대경로와 표본 mapping을 실행 시작 시 한 번 고정한다."""

    pool = tmp_path / "pool"
    pool.mkdir()
    path = tmp_path / "bundle.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 4,
            "campaign_id": "pilot-v1",
            "input": {"reference_pool_directory": "pool"},
            "selection": {
                "datapoints_per_group": {"H": 2},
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
        config.datapoints_per_group["H"] = 3  # type: ignore[index]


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
            "schema_version": 3,
            "source": {"result_directory": "source-result"},
            "sampling": {
                "structures_per_group": {"H": 2, "O": 2},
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
        config.structures_per_group["H"] = 3  # type: ignore[index]


def test_energy_force_subset_config_rejects_invalid_axis_limits(tmp_path) -> None:
    """parity 공통축은 유한한 minimum < maximum 두 값만 허용한다."""

    result = tmp_path / "source-result"
    result.mkdir()
    path = tmp_path / "subset.yaml"
    write_atomic_yaml(
        path,
        {
            "schema_version": 3,
            "source": {"result_directory": "source-result"},
            "sampling": {
                "structures_per_group": {"H": 1},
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
        replace(config, vasp_protocol=replace(protocol, method_id="oc20"))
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
            method_id="mpa",
            incar={**incar, **incar_changes},
            kpoints=ReciprocalDensityKpoints(reciprocal_density=64),
            potcar_setup_profile="mp_like",
            potcar_element_variants={"H": ""},
        )
        energy_force = replace(
            config.energy_force,
            sevennet_method_id="mpa",
            vasp_protocol_id="mptrj-pbe-ispin1-static",
        )
        campaign = replace(
            config.campaign,
            method_id="mpa",
            vasp_protocol_id="mptrj-pbe-ispin1-static",
        )
        return replace(
            config,
            campaign=campaign,
            vasp_protocol=protocol,
            energy_force_workflow=replace(
                config.energy_force_workflow,
                validation=energy_force,
            ),
        )

    # KPAR=2·NCORE=4는 모든 enabled 큐(40/64/128 rank)에서 나누어떨어져 통과한다.
    accepted = mptrj_config()
    assert accepted.vasp_protocol.incar["KPAR"] == 2

    with pytest.raises(ValueError, match="not divisible by KPAR"):
        mptrj_config(KPAR=3)
    with pytest.raises(ValueError, match="not divisible by NCORE"):
        mptrj_config(NCORE=8)


def test_vasp_protocol_path_prefers_snapshot_convention(tmp_path) -> None:
    """protocol 경로 해석의 2단계 규칙을 고정한다.

    snapshot 관례 파일(vasp_protocol.yaml)이 옆에 있으면 campaign이 저장소 상태와
    무관하게 자기완결로 동작하고, 없으면 선언된 기본 경로를 읽는다. 잘못된 파일을
    집는 실수는 protocol_id 교차검증이 즉시 거부함도 함께 고정한다.
    """

    default_config = EnergyForceValidationConfig.from_yaml()
    # 규칙 2: 관례 파일이 없으면 선언 경로 → 기본 oc20 protocol 파일.
    assert (
        default_config.resolved_vasp_protocol_path().name == "oc20_rpbe_d3_static.yaml"
    )

    snapshot_directory = tmp_path / "configs"
    snapshot_directory.mkdir()
    shutil.copyfile(
        default_config.source_path, snapshot_directory / "energy_force.yaml"
    )
    shutil.copyfile(
        default_config.resolved_vasp_protocol_path(),
        snapshot_directory / "vasp_protocol.yaml",
    )
    snapshot_config = EnergyForceValidationConfig.from_yaml(
        snapshot_directory / "energy_force.yaml"
    )
    # 규칙 1: 관례 파일이 있으면 선언 경로보다 우선한다.
    assert (
        snapshot_config.resolved_vasp_protocol_path()
        == snapshot_directory / "vasp_protocol.yaml"
    )
    loaded = TowerVaspConfig.from_yaml_paths(
        energy_force_config_path=snapshot_directory / "energy_force.yaml"
    )
    assert loaded.vasp_protocol.source_path == snapshot_directory / "vasp_protocol.yaml"


def test_energy_force_config_rejects_previous_schema(tmp_path) -> None:
    """schema 2 energy_force YAML은 조용한 기본값 보충 없이 거부한다.

    2026-08-18 이전 pool/campaign snapshot은 그것을 만든 commit으로만 다룬다는
    운영 규칙(HEC 계획서 §4.2-1)을 코드가 강제한다.
    """

    import yaml

    document = yaml.safe_load(
        EnergyForceValidationConfig.from_yaml().source_path.read_text(encoding="utf-8")
    )
    document["schema_version"] = 2
    old_style = tmp_path / "energy_force.yaml"
    write_atomic_yaml(old_style, document, replace_existing=False)
    with pytest.raises(ValueError, match="schema_version"):
        EnergyForceValidationConfig.from_yaml(old_style)


def _structure_db_energy_force_document() -> dict:
    """HEC bulk 갈래의 유효한 energy_force YAML 본문을 만든다."""

    import yaml

    base = yaml.safe_load(
        EnergyForceValidationConfig.from_yaml().source_path.read_text(encoding="utf-8")
    )
    return {
        "schema_version": 3,
        "campaign_id": "hec-energy-force-test",
        "source": {
            "type": "structure_db",
            "db_path": "/tmp/hec_dft15000.db",
            "frame_id_key": "dataset_id",
            "structure_hash_key": "structure_hash",
            "source_label_key": "candidate_source",
            "stored_energy_key": "sevennet_total_energy_eV",
            "stored_energy_tolerance_eV": 5.0e-3,
            "source_labels": ["production_mc", "bridge_mc", "random_poscar"],
            "source_pbc": [True, True, True],
        },
        "comparison": {
            "sevennet_method_id": "zero",
            "vasp_protocol_id": "mptrj-pbe-ispin1-static",
            "vasp_protocol_config": "calculations/vasp/mptrj_pbe_ispin1_static.yaml",
            "pbc": [True, True, True],
        },
        "metrics": dict(base["metrics"]),
        "report": dict(base["report"]),
    }


def test_structure_db_source_loads_without_sampling_sections(tmp_path) -> None:
    """bulk 갈래 config의 수용 동작과 group_labels 계약을 고정한다 (결정 13).

    pool 단계 표본 추출이 없으므로 sampling/reading 절 없이 로드되고, metric 그룹은
    선언된 source_labels가 된다.
    """

    path = tmp_path / "energy_force.yaml"
    write_atomic_yaml(
        path, _structure_db_energy_force_document(), replace_existing=False
    )
    config = EnergyForceValidationConfig.from_yaml(path)

    assert config.source_type == "structure_db"
    assert config.structure_db_path.name == "hec_dft15000.db"
    assert config.stored_energy_tolerance_eV == 5.0e-3
    assert config.group_labels == ("bridge_mc", "production_mc", "random_poscar")
    assert config.adsorbates == ()
    assert dict(config.trajectory_paths) == {}


def test_structure_db_source_rejects_mixed_or_wrong_declarations(tmp_path) -> None:
    """bulk 갈래의 거부 동작을 고정한다: 절 혼입·TTF·미지 type은 조용히 넘기지 않는다."""

    document = _structure_db_energy_force_document()
    with_sampling = {**document, "sampling": {"base_seed": 1}}
    path = tmp_path / "with_sampling.yaml"
    write_atomic_yaml(path, with_sampling, replace_existing=False)
    with pytest.raises(ValueError, match="does not take sections"):
        EnergyForceValidationConfig.from_yaml(path)

    wrong_pbc = _structure_db_energy_force_document()
    wrong_pbc["source"]["source_pbc"] = [True, True, False]
    path = tmp_path / "wrong_pbc.yaml"
    write_atomic_yaml(path, wrong_pbc, replace_existing=False)
    with pytest.raises(ValueError, match="source_pbc"):
        EnergyForceValidationConfig.from_yaml(path)

    unknown = _structure_db_energy_force_document()
    unknown["source"]["type"] = "bulk_db"
    path = tmp_path / "unknown.yaml"
    write_atomic_yaml(path, unknown, replace_existing=False)
    with pytest.raises(ValueError, match="unsupported source.type"):
        EnergyForceValidationConfig.from_yaml(path)


def test_hpc_config_requires_schema_8_with_both_vasp_binary_variables(
    tmp_path,
) -> None:
    """HPC schema 8은 queue runtime에 standard/gamma 환경변수 둘 다를 요구하고 옛 schema를 거부한다."""

    import yaml

    from arcas.workflows.tower_vasp.configuration import HpcConfig

    config = TowerVaspConfig.from_yaml_paths()
    assert dict(
        config.hpc.queue_runtime("normal")["vasp_binary_environment_variables"]
    ) == {
        "standard": "VASP_BIN",
        "gamma": "VASP_GAM_BIN",
    }
    assert config.hpc.to_dict()["schema_version"] == 8

    def variant(mutate):
        document = yaml.safe_load(config.hpc.source_path.read_text(encoding="utf-8"))
        mutate(document)
        path = tmp_path / "nurion.yaml"
        write_atomic_yaml(path, document, replace_existing=True)
        return path

    def downgrade(document):
        document["schema_version"] = 7

    def drop_gamma(document):
        del document["runtime"]["vasp_binary_environment_variables"]["gamma"]

    def same_names(document):
        document["runtime"]["vasp_binary_environment_variables"]["gamma"] = "VASP_BIN"

    with pytest.raises(ValueError, match="schema_version"):
        HpcConfig.from_yaml(variant(downgrade))
    with pytest.raises(ValueError, match="vasp_binary_environment_variables"):
        HpcConfig.from_yaml(variant(drop_gamma))
    with pytest.raises(ValueError, match="distinct"):
        HpcConfig.from_yaml(variant(same_names))


@pytest.mark.parametrize(
    ("mutate", "error", "match"),
    [
        (
            lambda worker: worker.update(progress_stall_timeout_s=10),
            ValueError,
            "stall",
        ),
        (
            lambda worker: worker.update(progress_stall_timeout_s=21600),
            ValueError,
            "stall",
        ),
        (
            lambda worker: worker.update(progress_stall_timeout_s=0),
            ValueError,
            "positive",
        ),
        (
            lambda worker: worker.update(progress_stall_timeout_s=1800.0),
            TypeError,
            "integers",
        ),
        (lambda worker: worker.pop("progress_stall_timeout_s"), TypeError, "integers"),
    ],
)
def test_hpc_worker_progress_stall_timeout_relations(
    tmp_path, mutate, error, match
) -> None:
    """정체 감지 시간은 polling보다 길고 task_timeout보다 짧은 정수여야 하며 빠질 수 없다."""

    import yaml

    from arcas.config.loader import default_config_path
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    source = default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    assert document["worker"]["process_polling_interval_s"] == 10
    assert document["worker"]["task_timeout_s"] == 21600
    assert HpcConfig.from_yaml(source).worker["progress_stall_timeout_s"] == 1800
    mutate(document["worker"])
    path = tmp_path / "nurion_neb.yaml"
    write_atomic_yaml(path, document, replace_existing=True)
    with pytest.raises(error, match=match):
        HpcConfig.from_yaml(path)


def _neb_yaml(tmp_path, mutate=None):
    import yaml

    from arcas.config.loader import default_config_path, load_yaml_mapping

    document = load_yaml_mapping(default_config_path("workflows/tower_vasp/neb.yaml"))
    if mutate is not None:
        mutate(document)
    path = tmp_path / "neb.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def test_native_neb_root_uses_neutral_geometry_and_dedicated_runtime(tmp_path):
    path = _neb_yaml(tmp_path)
    config = TowerVaspConfig.from_yaml_paths(campaign_config_path=path)
    assert config.calculation_type == "vasp_neb"
    assert config.neb is not None and config.energy_force_workflow is None
    assert config.neb.band.n_images_total == 10
    assert config.neb.geometry().n_images_total == 10
    assert config.neb.idpp().method == "improvedtangent"
    assert config.neb.document["calculation"]["surface_relaxation"]["enabled"] is False
    assert config.hpc.neb_resources("flat")["NCORE"] == 4
    assert config.hpc.neb["maximum_active_band_jobs"] == 1
    assert config.hpc.to_dict()["schema_version"] == 8
    with pytest.raises(ValueError, match="resources_by_queue"):
        config.hpc.neb_resources("normal")
    assert {name for name, queue in config.hpc.queues.items() if queue["enabled"]} == {
        "flat"
    }
    with pytest.raises(TypeError):
        config.neb.document["calculation"]["surface_relaxation"]["enabled"] = True
    assert config.neb.resolve("inputs/IS.traj") == tmp_path / "inputs/IS.traj"


def test_native_ordinary_only_and_ci_parent_are_distinct_configurations(tmp_path):
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    ordinary = _neb_yaml(
        tmp_path,
        lambda doc: doc["calculation"]["neb"]["climbing"].update(enabled=False),
    )
    assert not NebCampaign.from_yaml(ordinary).band.climbing.enabled
    ordinary.unlink()

    def followup(doc):
        doc["calculation"]["neb"]["ordinary"]["enabled"] = False
        doc["parent_band"] = {
            "repository": "previous",
            "commit_id": "ordinary_1",
            "manifest_sha256": "f" * 64,
        }

    parent_path = _neb_yaml(tmp_path, followup)
    child = NebCampaign.from_yaml(parent_path)
    assert child.parent.repository == tmp_path / "previous"
    assert child.parent.commit_id == "ordinary_1"
    assert child.band.climbing.enabled and not child.band.ordinary.enabled


@pytest.mark.parametrize(
    "change",
    [
        lambda doc: doc.update(schema_version=True),
        lambda doc: doc.update(unknown="rejected"),
        lambda doc: doc["calculation"]["neb"]["ordinary"].update(enabled="false"),
        lambda doc: doc["calculation"]["neb"]["ordinary"].update(fmax_eV_A=True),
        lambda doc: doc["calculation"]["neb"]["ordinary"].update(max_steps=1.2),
        lambda doc: doc["calculation"]["surface_relaxation"].update(enabled="true"),
        lambda doc: doc["calculation"]["neb"]["interpolation"].update(
            fmax_eV_A=float("nan")
        ),
        lambda doc: doc["calculation"]["neb"]["interpolation"].update(dt=True),
        lambda doc: doc["validation"].update(fixed_position_tolerance_A=float("inf")),
        lambda doc: doc["validation"].update(periodic_policy="guess"),
        lambda doc: doc["analysis"].update(
            maximum_barrier_energy_convention_difference_eV=float("nan")
        ),
        lambda doc: doc["outputs"].update(trajectory_interval_steps=True),
        lambda doc: doc["outputs"]["free_energy_diagram"].update(enabled="false"),
        lambda doc: doc["restart"].update(allow_changed_physics=True),
        lambda doc: doc["source"].update(elements=["Pt", "Pt"]),
        lambda doc: doc["source"].update(manifest=False),
    ],
)
def test_native_neb_rejects_unknown_bool_nan_and_wrong_field_types(tmp_path, change):
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    path = _neb_yaml(tmp_path, change)
    with pytest.raises((TypeError, ValueError)):
        NebCampaign.from_yaml(path)


def test_native_neb_requires_stage_and_ci_only_parent(tmp_path):
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    def no_stages(doc):
        for name in ("ordinary", "climbing"):
            doc["calculation"]["neb"][name]["enabled"] = False

    path = _neb_yaml(tmp_path, no_stages)
    with pytest.raises(ValueError, match="at least one"):
        NebCampaign.from_yaml(path)
    path.unlink()
    path = _neb_yaml(
        tmp_path,
        lambda doc: doc["calculation"]["neb"]["ordinary"].update(enabled=False),
    )
    with pytest.raises(ValueError, match="CI-only"):
        NebCampaign.from_yaml(path)


def test_native_neb_rejects_static_protocol_and_energy_force_config_paths(tmp_path):
    from arcas.config.loader import default_config_path

    path = _neb_yaml(tmp_path)
    with pytest.raises(ValueError, match="native electronic"):
        TowerVaspConfig.from_yaml_paths(
            campaign_config_path=path,
            vasp_protocol_config_path=default_config_path(
                "calculations/vasp/oc20_rpbe_d3_static.yaml"
            ),
        )
    with pytest.raises(ValueError, match="energy-force-only"):
        TowerVaspConfig.from_yaml_paths(
            campaign_config_path=path, anomaly_config_path=tmp_path / "unused"
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda doc: doc["neb_runtime"].update(unknown=True),
        lambda doc: doc["neb_runtime"].update(maximum_active_band_jobs=True),
        lambda doc: doc["neb_runtime"].update(
            maximum_same_failure_retries_without_diagnosis=False
        ),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(NCORE=True),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(NPAR=2),
        lambda doc: doc["neb_runtime"]["resources_by_queue"].update(
            normal={"NCORE": 4}
        ),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(
            single_structure={"KPAR": 7}  # flat 64 rank를 나누지 못한다
        ),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(
            single_structure={"NPAR": 2}  # 기본값 NCORE와 공존 불가
        ),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(
            single_structure=[2]
        ),
        lambda doc: doc["neb_runtime"]["resources_by_queue"]["flat"].update(
            single_structure={"unknown": 1}
        ),
        lambda doc: doc["artifacts"].update(remove_successful_work_directory=True),
        lambda doc: doc.update(schema_version=6),
        lambda doc: doc["queues"]["flat"].update(submit_host="login01"),
        lambda doc: doc["queues"]["flat"].update(unknown_key=1),
        lambda doc: doc["scheduler"].update(kind="slurm"),
    ],
)
def test_native_runtime_is_strict_and_retains_artifacts(tmp_path, change):
    import yaml

    from arcas.config.loader import default_config_path, load_yaml_mapping
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    document = load_yaml_mapping(
        default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    change(document)
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises((TypeError, ValueError)):
        HpcConfig.from_yaml(path)


def test_native_single_structure_resources_override_only_single_structure_tasks(
    tmp_path,
):
    import yaml

    from arcas.config.loader import default_config_path, load_yaml_mapping
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    document = load_yaml_mapping(
        default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    base = dict(document["neb_runtime"]["resources_by_queue"]["flat"])
    document["neb_runtime"]["resources_by_queue"]["flat"]["single_structure"] = {
        "KPAR": 2
    }
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    config = HpcConfig.from_yaml(path)
    # band 단계는 override를 보지 않고, 단일 구조 task는 기본값 위에 덮어쓴 값을 받는다.
    assert dict(config.neb_resources("flat")) == base
    assert dict(config.neb_resources("flat", single_structure=True)) == {
        **base,
        "KPAR": 2,
    }
    # override가 없으면 두 값이 같다.
    plain = HpcConfig.from_yaml(
        default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    assert dict(plain.neb_resources("flat", single_structure=True)) == dict(
        plain.neb_resources("flat")
    )


def test_native_runtime_static_yaml_has_no_neb_and_rank_image_mismatch_fails(
    tmp_path,
):
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    assert HpcConfig.from_yaml().neb is None
    path = _neb_yaml(
        tmp_path, lambda doc: doc["calculation"]["neb"].update(n_images_total=9)
    )
    with pytest.raises(ValueError, match="divisible by moving"):
        TowerVaspConfig.from_yaml_paths(campaign_config_path=path)


def test_parent_band_direct_constructor_cannot_bypass_identity_validation(tmp_path):
    from arcas.workflows.tower_vasp.configuration import ParentBand

    with pytest.raises(ValueError):
        ParentBand(tmp_path, "../unsafe", "a" * 64)
    with pytest.raises(ValueError):
        ParentBand(tmp_path, "parent", "bad")


@pytest.mark.parametrize(
    "section,key",
    [("controller", "ranks_per_node"), ("worker", "maximum_tasks_per_worker")],
)
def test_native_runtime_does_not_coerce_bool_resources(tmp_path, section, key):
    import yaml

    from arcas.config.loader import default_config_path, load_yaml_mapping
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    document = load_yaml_mapping(
        default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    document[section][key] = True
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(TypeError, match="integers"):
        HpcConfig.from_yaml(path)


def test_root_neb_child_cannot_be_mixed_into_legacy_campaign(tmp_path):
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    neb = NebCampaign.from_yaml(_neb_yaml(tmp_path))
    legacy = TowerVaspConfig.from_yaml_paths()
    with pytest.raises(ValueError, match="non-NEB"):
        replace(legacy, neb=neb)


@pytest.mark.parametrize(
    "change",
    [
        lambda doc: doc["restart"].update(reuse_complete_wavecar_if_compatible=True),
        lambda doc: doc["restart"].update(reuse_complete_chgcar_if_compatible=True),
        lambda doc: doc["outputs"]["free_energy_diagram"].update(enabled=True),
        lambda doc: doc["validation"].update(require_reaction_identity=False),
    ],
)
def test_native_v1_rejects_modes_without_a_supported_implementation(tmp_path, change):
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    path = _neb_yaml(tmp_path, change)
    with pytest.raises(ValueError):
        NebCampaign.from_yaml(path)


def test_native_campaign_roundtrip_override_resolves_once_without_changing_static(
    tmp_path,
):
    """campaign tolerance가 writer의 typed protocol에 실제 전달되고 원본 protocol은 보존된다."""
    from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
    from arcas.config.checksums import file_sha256
    from arcas.config.loader import default_config_path

    path = _neb_yaml(
        tmp_path,
        lambda doc: doc["validation"].update(poscar_roundtrip_tolerance_A=0.0002),
    )
    source = default_config_path("calculations/vasp/oc20_rpbe_d3_neb.yaml")
    digest = file_sha256(source)
    base = VaspProtocolConfig.from_yaml(source)
    resolved = TowerVaspConfig.from_yaml_paths(campaign_config_path=path)
    assert resolved.vasp_protocol.poscar_roundtrip_tolerance_A == 0.0002
    assert resolved.neb.document["validation"]["poscar_roundtrip_tolerance_A"] == 0.0002
    assert resolved.vasp_protocol.source_path == source
    assert resolved.vasp_protocol.source_sha256 == digest == file_sha256(source)
    assert base.poscar_roundtrip_tolerance_A != 0.0002
    legacy = TowerVaspConfig.from_yaml_paths()
    static_source = VaspProtocolConfig.from_yaml(legacy.vasp_protocol.source_path)
    assert (
        legacy.vasp_protocol.poscar_roundtrip_tolerance_A
        == static_source.poscar_roundtrip_tolerance_A
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda doc: doc["analysis"].update(also_report_energy_kinds=[]),
        lambda doc: doc["validation"].update(raw_force_source="raw"),
        lambda doc: doc["validation"].update(raw_force_source="verified_raw"),
        lambda doc: doc["validation"].update(raw_force_source="matched_static"),
        lambda doc: doc["validation"].update(matched_energy_tolerance_eV=float("nan")),
        lambda doc: doc["validation"].update(native_output_position_tolerance_A=0),
        lambda doc: doc["validation"].update(native_unwrap_maximum_displacement_A=0),
    ],
)
def test_native_rejects_ignored_policy_and_invalid_matched_evidence_settings(
    tmp_path, change
):
    """지원하지 않는 정책을 묵살하거나 출력 정밀도를 fixed tolerance와 혼동하지 않는다."""
    from arcas.workflows.tower_vasp.configuration import NebCampaign

    path = _neb_yaml(tmp_path, change)
    with pytest.raises((TypeError, ValueError)):
        NebCampaign.from_yaml(path).band


@pytest.mark.parametrize(
    "key", ["maximum_calculation_attempts", "maximum_infrastructure_retries"]
)
def test_native_runtime_rejects_ambiguous_retry_owners(tmp_path, key):
    """queue 회수와 native worker의 retry 한도가 다르면 실행 전에 거부한다."""
    import yaml

    from arcas.config.loader import default_config_path, load_yaml_mapping
    from arcas.workflows.tower_vasp.configuration import HpcConfig

    document = load_yaml_mapping(
        default_config_path("workflows/tower_vasp/nurion_neb.yaml")
    )
    document["neb_runtime"][key] = document["worker"][key] + 1
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="must equal worker"):
        HpcConfig.from_yaml(path)
