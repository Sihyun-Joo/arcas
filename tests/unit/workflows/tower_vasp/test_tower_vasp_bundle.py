from __future__ import annotations

import io
import shutil
import tarfile

import pytest

from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows.tower_vasp.tower_vasp_bundle import (
    create_nurion_bundle,
    extract_nurion_bundle,
    verify_nurion_bundle,
)
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig


def _campaign(tmp_path, config: TowerVaspConfig):
    root = tmp_path / "tower_vasp_campaign"
    repository = VaspValidationRepository.create_new(root)
    write_atomic_yaml(
        root / "manifest.yaml",
        {"schema_version": 1, "campaign_id": config.energy_force.campaign_id},
        replace_existing=False,
    )
    shutil.copy(config.energy_force.source_path, root / "configs/energy_force.yaml")
    shutil.copy(config.nurion.source_path, root / "configs/nurion.yaml")
    shutil.copy(
        config.vasp_protocol.source_path,
        root / "configs/oc20_rpbe_d3_static.yaml",
    )
    (root / "package/arcas-0.1.0-py3-none-any.whl").write_bytes(b"fake-wheel")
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
                "input_part_reference": "inputs/frames/part-prepare.parquet",
            }
        ],
    )
    return root


def test_bundle_round_trip_revalidates_every_file(tmp_path) -> None:
    """tgz 생성 전후 checksum과 안전 추출 계약을 실제 archive로 검증한다."""

    config = TowerVaspConfig.from_yaml_paths()
    campaign = _campaign(tmp_path, config)
    bundle = create_nurion_bundle(campaign, tmp_path / "campaign.tgz", config)
    destination = tmp_path / "nurion"
    destination.mkdir()

    extracted = extract_nurion_bundle(bundle, destination)
    verify_nurion_bundle(extracted)
    assert (extracted / "package/arcas-0.1.0-py3-none-any.whl").read_bytes() == b"fake-wheel"
    # 제출 뒤 생긴 runtime 파일은 허용하되 원래 checksum 파일은 다시 전부 검사합니다.
    (extracted / "provenance/runtime_snapshot.yaml").write_text("schema_version: 1\n")
    assert extract_nurion_bundle(bundle, destination) == extracted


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
        extract_nurion_bundle(bundle, destination)
    assert not (tmp_path / "escaped.txt").exists()
