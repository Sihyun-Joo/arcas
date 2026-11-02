from __future__ import annotations

import io
import shutil
import tarfile
from types import SimpleNamespace

import pytest

from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.bundle import (
    copy_arcas_source_snapshot,
    create_tower_vasp_bundle,
    extract_tower_vasp_bundle,
    verify_arcas_source_snapshot,
    verify_tower_vasp_bundle,
)
import arcas.workflows.tower_vasp.bundle as tower_vasp_bundle
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig


def _campaign(tmp_path, config: TowerVaspConfig):
    root = tmp_path / "tower_vasp_campaign"
    repository = VaspValidationRepository.create_new(
        root, calculation_type="energy_force_validation"
    )
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": config.energy_force.campaign_id,
            "arcas_source": {
                "commit": "1" * 40,
                "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
                "worktree_clean": True,
                "source_tree_sha256": "2" * 64,
            },
        },
        replace_existing=False,
    )
    sources = {
        "energy_force.yaml": config.energy_force.source_path,
        "hpc_template.yaml": config.hpc.source_path,
        "vasp_protocol.yaml": config.vasp_protocol.source_path,
        "execution.yaml": config.calculation_source_path,
        "anomalies.yaml": config.anomaly_source_path,
        "calculation_methods.yaml": config.method_registry.source_path,
        "execution_batch_profiles.yaml": config.batch_profiles.path,
    }
    for name, source in sources.items():
        shutil.copy(source, root / "configs" / name)
    write_atomic_yaml(
        root / "configs/bundle_config.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    for name in ("arcas_git.yaml", "reference_pool.yaml", "input_hashes.yaml"):
        write_atomic_yaml(
            root / "provenance" / name,
            {"schema_version": 1},
            replace_existing=False,
        )
    repository.write_tasks(
        "prepare",
        [
            {
                "campaign_id": config.energy_force.campaign_id,
                "task_id": "task-1",
                "run_id": "task-1__r01",
                "frame_id": "frame-1",
                "vasp_protocol_id": config.vasp_protocol.protocol_id,
                "attempt": 1,
                "input_part_reference": "inputs/prepared_frames/part-prepare.parquet",
            }
        ],
    )
    return root


def test_bundle_round_trip_revalidates_every_file(tmp_path) -> None:
    """tgz 생성 전후 checksum과 안전 추출 계약을 실제 archive로 검증한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign(tmp_path, config)
    bundle = create_tower_vasp_bundle(campaign, tmp_path / "campaign.tgz", config)
    destination = tmp_path / "nurion"
    destination.mkdir()

    extracted = extract_tower_vasp_bundle(bundle, destination)
    verify_tower_vasp_bundle(extracted)
    assert not (extracted / "package").exists()
    assert (extracted / "provenance/arcas_git.yaml").is_file()
    # 제출 뒤 생긴 runtime 파일은 허용하되 원래 checksum 파일은 다시 전부 검사합니다.
    (extracted / "provenance/runtime_snapshot.yaml").write_text("schema_version: 1\n")
    assert extract_tower_vasp_bundle(bundle, destination) == extracted


def test_bundle_extraction_rejects_parent_traversal_before_writing(tmp_path) -> None:
    """archive 상한과 무관하게 ``..`` member는 항상 거부한다."""

    bundle = tmp_path / "unsafe.tgz"
    with tarfile.open(bundle, "w:gz") as archive:
        data = b"bad"
        info = tarfile.TarInfo("../escaped.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    destination = tmp_path / "destination"
    destination.mkdir()

    with pytest.raises(ValueError, match="unsafe archive member"):
        extract_tower_vasp_bundle(bundle, destination)
    assert not (tmp_path / "escaped.txt").exists()


def test_runtime_source_snapshot_is_reused_only_when_bytes_are_unchanged(
    tmp_path, monkeypatch
) -> None:
    """PBS가 live checkout 대신 campaign source snapshot을 쓰며 변조를 감지한다."""

    repository = tower_vasp_bundle.find_arcas_git_repository()
    commit = "1" * 40
    monkeypatch.setattr(
        tower_vasp_bundle,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": commit,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    destination, first_entries = copy_arcas_source_snapshot(
        repository,
        runtime / "arcas_source",
        expected_commit=commit,
    )
    replay, second_entries = copy_arcas_source_snapshot(
        repository,
        runtime / "arcas_source",
        expected_commit=commit,
    )
    assert replay == destination
    assert second_entries == first_entries
    (destination / "arcas/__init__.py").write_text("changed\n")
    with pytest.raises(RuntimeError, match="source file changed"):
        copy_arcas_source_snapshot(
            repository,
            runtime / "arcas_source",
            expected_commit=commit,
        )


def test_runtime_source_snapshot_ignores_only_python_bytecode_cache(
    tmp_path, monkeypatch
) -> None:
    """import가 만든 __pycache__는 허용하지만 일반 추가 source 파일은 계속 거부한다."""

    repository = tower_vasp_bundle.find_arcas_git_repository()
    commit = "1" * 40
    monkeypatch.setattr(
        tower_vasp_bundle,
        "read_clean_arcas_git_identity",
        lambda _root: {
            "commit": commit,
            "remote_url": "git@github.com:Sihyun-Joo/arcas.git",
            "branch": "main",
            "worktree_clean": True,
        },
    )
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    destination, _entries = copy_arcas_source_snapshot(
        repository,
        runtime / "arcas_source",
        expected_commit=commit,
    )
    cache = destination / "arcas/__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-311.pyc").write_bytes(b"runtime bytecode cache")

    verify_arcas_source_snapshot(destination)

    (destination / "arcas/untracked.py").write_text("untracked = True\n")
    with pytest.raises(RuntimeError, match="wrong files"):
        verify_arcas_source_snapshot(destination)


def test_git_identity_uses_git1_compatible_origin_lookup(tmp_path, monkeypatch) -> None:
    """누리온 Git 1.8에도 없는 ``remote get-url``을 다시 도입하지 않는다."""

    calls = []
    outputs = {
        ("rev-parse", "HEAD"): "1" * 40,
        ("config", "--get", "remote.origin.url"): (
            "git@github.com:Sihyun-Joo/arcas.git"
        ),
        ("status", "--porcelain", "--untracked-files=all"): "",
        ("symbolic-ref", "-q", "HEAD"): "refs/heads/main",
    }

    def fake_run(command, **_kwargs):
        arguments = tuple(command[1:])
        calls.append(arguments)
        return SimpleNamespace(
            returncode=0,
            stdout=outputs[arguments],
            stderr="",
        )

    monkeypatch.setattr(tower_vasp_bundle.subprocess, "run", fake_run)
    identity = tower_vasp_bundle.read_clean_arcas_git_identity(tmp_path)

    assert identity["remote_url"] == "git@github.com:Sihyun-Joo/arcas.git"
    assert ("config", "--get", "remote.origin.url") in calls
    assert ("remote", "get-url", "origin") not in calls
