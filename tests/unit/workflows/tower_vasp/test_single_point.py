from __future__ import annotations

from ase import Atoms
import pyarrow as pa
import pytest

from arcas.config import file_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import (
    FAILURE_SCHEMA,
    VASP_RESULT_SCHEMA,
    VaspValidationRepository,
)
from arcas.structures import AtomicStructure
from arcas.workflows.tower_vasp.bundle import extract_nurion_bundle
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig
from arcas.workflows.tower_vasp.for_nurion.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)
from arcas.workflows.tower_vasp.single_point import (
    collect_tower_vasp_single_point_results,
    create_tower_vasp_single_point_bundle,
    finalize_tower_vasp_single_point_campaign,
)
import arcas.workflows.tower_vasp.single_point as single_point_module


@pytest.mark.parametrize(
    ("changed_field", "changed_value", "error"),
    [
        ("campaign_id", "other-campaign", "campaign_id"),
        ("frame_id", "other-frame", "frame_id"),
        ("status", "failed", "unsupported status"),
    ],
)
def test_normalized_rows_reject_wrong_raw_identity(
    changed_field,
    changed_value,
    error,
) -> None:
    """raw 결과의 최소 campaign·frame·success 신원이 다르면 이름을 덮어쓰지 않는다."""

    task = {
        "campaign_id": "campaign-a",
        "task_id": "task-a",
        "frame_id": "frame-a",
    }
    success = {
        "campaign_id": "campaign-a",
        "task_id": "task-a",
        "frame_id": "frame-a",
        "status": "success",
    }
    success[changed_field] = changed_value

    class RawRows:
        """검증 실패 전에 필요한 세 raw table만 제공하는 작은 fixture."""

        @staticmethod
        def read_tasks():
            return pa.Table.from_pylist([task])

        @staticmethod
        def read_vasp_results():
            return pa.Table.from_pylist([success])

        @staticmethod
        def read_failures():
            return pa.Table.from_pylist([])

    with pytest.raises(ValueError, match=error):
        single_point_module._normalized_result_rows(
            RawRows(),
            campaign_id="campaign-a",
            runtime_snapshot_sha256="a" * 64,
        )


def test_generic_bundle_consumes_structures_once_and_preserves_context(
    tmp_path, monkeypatch
) -> None:
    """공통 API가 domain column 없이 one-pass 구조·task·context bundle을 만든다."""

    campaign_config = tmp_path / "campaign.yaml"
    write_atomic_yaml(
        campaign_config,
        {
            "schema_version": 1,
            "campaign_id": "generic-static-test",
            "calculation_type": "vasp_single_point",
            "method_id": "oc20-d3",
            "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
            "storage": {"prepared_structures_per_part": 1},
        },
        replace_existing=False,
    )
    context = tmp_path / "structure_mapping.yaml"
    write_atomic_yaml(
        context,
        {"schema_version": 1, "structures": ["slab-1", "adslab-1"]},
        replace_existing=False,
    )
    structures = (
        AtomicStructure(
            Atoms("Pt", positions=[[0, 0, 0]], cell=[4, 4, 20], pbc=[1, 1, 0]),
            structure_id="slab-1",
        ),
        AtomicStructure(
            Atoms(
                "PtH",
                positions=[[0, 0, 0], [0, 0, 1.5]],
                cell=[4, 4, 20],
                pbc=[1, 1, 0],
                tags=[1, 2],
            ),
            structure_id="adslab-1",
        ),
    )
    monkeypatch.setattr(
        single_point_module,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "1" * 40,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )
    bundle = create_tower_vasp_single_point_bundle(
        (structure for structure in structures),
        campaign_config_path=campaign_config,
        output_tgz=tmp_path / "generic.tgz",
        context_files={"mappings/structure_mapping.yaml": context},
    )
    destination = tmp_path / "extracted"
    destination.mkdir()
    campaign = extract_nurion_bundle(bundle, destination)
    repository = VaspValidationRepository.open_existing(campaign)

    prepared = repository.read_prepared_structures().to_pylist()
    tasks = repository.read_tasks().to_pylist()
    assert [row["structure_id"] for row in prepared] == ["slab-1", "adslab-1"]
    assert len(tasks) == 2
    assert all(row["frame_id"] in {"slab-1", "adslab-1"} for row in tasks)
    assert all(row["calculation_pbc"] == [True, True, True] for row in prepared)
    assert [row["source_pbc"] for row in prepared] == [
        [True, True, False],
        [True, True, False],
    ]
    assert (campaign / "context/mappings/structure_mapping.yaml").is_file()
    assert not (campaign / "configs/execution.yaml").exists()
    assert not (campaign / "configs/anomalies.yaml").exists()
    assert not (campaign / "configs/execution_batch_profiles.yaml").exists()


def test_generic_bundle_rejects_unsafe_context_logical_name(
    tmp_path, monkeypatch
) -> None:
    """context 논리 이름이 bundle 밖을 가리키면 source를 복사하기 전에 거부한다."""

    campaign_config = tmp_path / "campaign.yaml"
    write_atomic_yaml(
        campaign_config,
        {
            "schema_version": 1,
            "campaign_id": "generic-context-test",
            "calculation_type": "vasp_single_point",
            "method_id": "oc20-d3",
            "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
            "storage": {"prepared_structures_per_part": 1},
        },
        replace_existing=False,
    )
    context = tmp_path / "context.yaml"
    context.write_text("schema_version: 1\n", encoding="utf-8")
    monkeypatch.setattr(
        single_point_module,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "1" * 40,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )

    with pytest.raises(ValueError, match="unsafe or duplicate context"):
        create_tower_vasp_single_point_bundle(
            [
                AtomicStructure(
                    Atoms("Pt", cell=[4, 4, 20], pbc=True),
                    structure_id="slab-1",
                )
            ],
            campaign_config_path=campaign_config,
            output_tgz=tmp_path / "unsafe.tgz",
            context_files={"../outside.yaml": context},
        )


def test_generic_finalize_collects_success_and_failure_idempotently(
    tmp_path, monkeypatch
) -> None:
    """두 terminal task로 raw 정규화·실패 audit·result tgz 재호출 계약을 함께 고정한다."""

    campaign_config = tmp_path / "campaign.yaml"
    write_atomic_yaml(
        campaign_config,
        {
            "schema_version": 1,
            "campaign_id": "generic-finalize-test",
            "calculation_type": "vasp_single_point",
            "method_id": "oc20-d3",
            "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
            "storage": {"prepared_structures_per_part": 2},
        },
        replace_existing=False,
    )
    monkeypatch.setattr(
        single_point_module,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": "1" * 40,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )
    structures = [
        AtomicStructure(
            Atoms("H", positions=[[0, 0, 0]], cell=[4, 4, 20], pbc=True),
            structure_id="structure-a-done",
        ),
        AtomicStructure(
            Atoms("O", positions=[[0, 0, 0]], cell=[4, 4, 20], pbc=True),
            structure_id="structure-z-failed",
        ),
    ]
    bundle = create_tower_vasp_single_point_bundle(
        structures,
        campaign_config_path=campaign_config,
        output_tgz=tmp_path / "generic-finalize.tgz",
    )
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    campaign = extract_nurion_bundle(bundle, extracted)
    repository = VaspValidationRepository.open_existing(campaign)
    config = TowerVaspConfig.from_yaml_paths(
        campaign_config_path=campaign / "configs/campaign.yaml",
        nurion_config_path=campaign / "configs/nurion_template.yaml",
        vasp_protocol_config_path=campaign / "configs/vasp_protocol.yaml",
        method_registry_path=campaign / "configs/calculation_methods.yaml",
    )
    write_atomic_yaml(
        campaign / "provenance/runtime_snapshot.yaml",
        {"schema_version": 2, "runtime": "test"},
        replace_existing=False,
    )
    task_rows = repository.read_tasks().to_pylist()
    references = [
        TowerVaspTaskReference(
            task_id=str(row["task_id"]),
            frame_id=str(row["frame_id"]),
            vasp_protocol_id=str(row["vasp_protocol_id"]),
            attempt=int(row["attempt"]),
            input_part_reference=str(row["input_part_reference"]),
        )
        for row in task_rows
    ]
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(config.nurion.worker["queue_state_shard_count"]),
    )
    queue.register(references)

    # queue shard 순회 순서는 task_id 사전순과 다를 수 있으므로 먼저 claim된
    # task를 성공 fixture로 사용한다. 이 테스트의 관심사는 순서가 아니라
    # success/failure terminal state를 모두 회수하는 계약이다.
    success_reference = queue.claim("worker-done")
    assert success_reference is not None
    failure_reference = next(
        reference for reference in references if reference != success_reference
    )
    artifact_reference = f"artifacts/{success_reference.frame_id}"
    success = {name: None for name in VASP_RESULT_SCHEMA.names}
    success.update(
        {
            "campaign_id": config.campaign_id,
            "task_id": success_reference.task_id,
            "run_id": f"{success_reference.task_id}__r01",
            "frame_id": success_reference.frame_id,
            "attempt": 1,
            "status": "success",
            "vasp_e0_eV": -1.0,
            "vasp_free_energy_eV": -1.1,
            "forces_arcas_order_eV_A": [0.1, 0.2, 0.3],
            "electronic_converged": True,
            "electronic_step_count": 4,
            "vasp_binary_variant": "standard",
            "artifact_path": artifact_reference,
        }
    )
    repository.write_vasp_result_part("done", success)
    artifact = campaign / artifact_reference
    artifact.mkdir()
    (artifact / "OUTCAR").write_text("test\n", encoding="utf-8")
    queue.mark_done(success_reference, "worker-done")

    failure = {name: None for name in FAILURE_SCHEMA.names}
    failure.update(
        {
            "campaign_id": config.campaign_id,
            "stage": "run",
            "failure_category": "calculation",
            "task_id": failure_reference.task_id,
            "frame_id": failure_reference.frame_id,
            "attempt": 1,
            "calculation_failure_count": 1,
            "infrastructure_retry_count": 0,
            "retryable": False,
            "exception_type": "RuntimeError",
            "message": "synthetic failure",
            "vasp_binary_variant": "standard",
        }
    )
    repository.write_failure_part("failed", failure)
    claimed = queue.claim("worker-failed")
    assert claimed == failure_reference
    queue.mark_failed(
        failure_reference,
        "worker-failed",
        retryable=False,
        failure_category="calculation",
        maximum_calculation_attempts=1,
        maximum_infrastructure_retries=1,
        reason="synthetic failure",
    )

    actual_terminal_task_ids = queue.validate_terminal_task_ids()
    swapped_terminal_task_ids = {
        "done": actual_terminal_task_ids["failed"],
        "failed": actual_terminal_task_ids["done"],
    }
    # 성공·실패 개수는 각각 1개로 같아도 task가 서로 바뀌면 반드시 거부해야 합니다.
    # 첫 호출이 normalized part를 만든 뒤 실패하므로 다음 정상 호출은 기존 part도 재검증합니다.
    with monkeypatch.context() as context:
        context.setattr(
            TowerVaspFileQueue,
            "validate_terminal_task_ids",
            lambda _self: swapped_terminal_task_ids,
        )
        with pytest.raises(ValueError, match="task states differ"):
            finalize_tower_vasp_single_point_campaign(campaign, config)

    normalized = repository.read_single_point_results()
    wrong_campaign_rows = normalized.to_pylist()
    wrong_campaign_rows[0]["campaign_id"] = "other-campaign"
    with pytest.raises(ValueError, match="campaign_id differs"):
        single_point_module._validate_normalized_result_table(
            repository,
            pa.Table.from_pylist(wrong_campaign_rows, schema=normalized.schema),
            runtime_snapshot_sha256=file_sha256(
                campaign / "provenance/runtime_snapshot.yaml"
            ),
        )

    result_bundle = finalize_tower_vasp_single_point_campaign(campaign, config)
    first_hash = file_sha256(result_bundle)
    assert finalize_tower_vasp_single_point_campaign(campaign, config) == result_bundle
    assert file_sha256(result_bundle) == first_hash
    rows = collect_tower_vasp_single_point_results(result_bundle).to_pylist()
    by_id = {row["structure_id"]: row for row in rows}
    assert by_id[success_reference.frame_id]["status"] == "done"
    assert by_id[success_reference.frame_id]["forces_eV_A"] == [0.1, 0.2, 0.3]
    assert by_id[failure_reference.frame_id]["status"] == "failed"
    assert by_id[failure_reference.frame_id]["failure_category"] == "calculation"
