from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from ase import Atoms
from ase.build import fcc111

from arcas.adsorption import (
    Adsorbate,
    AdsorptionConfig,
    SamplingResult,
    SamplingStatus,
    Site,
    sample_adsorbate_slabs,
)
from arcas.storage import AdsorptionManifestRepository
from arcas.structures import Slab


def _persistent_inputs() -> tuple[Slab, Adsorbate, AdsorptionConfig]:
    """Create small parent objects with IDs for round-trip use."""

    atoms = fcc111("Cu", size=(2, 2, 3), vacuum=15.0, periodic=True)
    tags = np.zeros(len(atoms), dtype=int)
    tags[np.isclose(atoms.positions[:, 2], atoms.positions[:, 2].max())] = 1
    atoms.set_tags(tags)
    atoms.set_pbc(True)
    slab = Slab(
        atoms,
        purpose="adsorption",
        surface_id="cu_h1k1l1_t1",
        vacuum_A=30.0,
    )
    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
        adsorbate_id=0,
    )
    config = AdsorptionConfig.from_yaml()
    config = replace(
        config,
        sampling=replace(
            config.sampling,
            num_random_sites=1,
            num_augmentations_per_site=1,
        ),
    )
    return slab, adsorbate, config


def test_manifest_round_trip_rebuilds_exact_structure(tmp_path) -> None:
    slab, adsorbate, config = _persistent_inputs()
    results = list(
        sample_adsorbate_slabs(
            slab,
            adsorbate,
            mode="random_delaunay",
            base_seed=2026,
            config=config,
        )
    )
    original = results[0].adsorbate_slab
    assert original is not None
    repository = AdsorptionManifestRepository(tmp_path / "manifest", create=True)

    part = repository.write_batch(
        "batch-0001",
        results,
        slab=slab,
        adsorbate=adsorbate,
        config=config,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )
    entry = repository.get(results[0].configuration_id)
    rebuilt = repository.rebuild(
        results[0].configuration_id,
        slab=slab,
        adsorbate=adsorbate,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )

    assert part.is_file()
    assert entry.config.to_dict() == config.to_dict()
    assert "reference_set_id" not in entry.row
    assert np.array_equal(rebuilt.to_atoms().positions, original.to_atoms().positions)
    assert np.array_equal(rebuilt.to_atoms().get_tags(), original.to_atoms().get_tags())

    with pytest.raises(ValueError, match="SHA-256"):
        repository.rebuild(
            results[0].configuration_id,
            slab=slab,
            adsorbate=adsorbate,
            adsorbate_asset_id="test-adsorbates",
            adsorbate_asset_sha256="wrong",
        )
    with pytest.raises(ValueError, match="already exist"):
        repository.write_batch(
            "batch-0002",
            results,
            slab=slab,
            adsorbate=adsorbate,
            config=config,
            adsorbate_asset_id="test-adsorbates",
            adsorbate_asset_sha256="test-sha256",
        )


def test_manifest_preserves_failed_configuration_without_structure(tmp_path) -> None:
    slab, adsorbate, config = _persistent_inputs()
    failure = SamplingResult(
        status=SamplingStatus.FAILED,
        configuration_id=("cu_h1k1l1_t1__ads000__random_delaunay-s9999__a01"),
        configuration_index=9999,
        site_id="random_delaunay-s9999",
        site_index=9999,
        augmentation_index=1,
        site=Site((1.0, 1.0, 1.0), "random_delaunay", "random"),
        base_seed=2026,
        site_sampling_seed=10,
        configuration_seed=11,
        config=config,
        adsorbate_slab=None,
        failure_type="NoCollisionCandidateError",
        failure_message="test failure",
    )
    repository = AdsorptionManifestRepository(tmp_path / "manifest", create=True)
    repository.write_batch(
        "failed-0001",
        [failure],
        slab=slab,
        adsorbate=adsorbate,
        config=config,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )

    entry = repository.get(failure.configuration_id)
    assert entry.row["status"] == "failed"
    assert entry.row["failure_type"] == "NoCollisionCandidateError"
    assert "reference_set_id" not in entry.row
    with pytest.raises(ValueError, match="failed configuration"):
        repository.rebuild(
            failure.configuration_id,
            slab=slab,
            adsorbate=adsorbate,
            adsorbate_asset_id="test-adsorbates",
            adsorbate_asset_sha256="test-sha256",
        )


@pytest.mark.parametrize("legacy_kind", ["height", "missing_anomaly"])
def test_old_and_new_parts_are_readable_and_old_structures_rebuild(
    tmp_path, legacy_kind
) -> None:
    """Update detachment settings without preventing past structure recovery or new ID lookup in the
    same dataset.
    """

    slab, adsorbate, config = _persistent_inputs()
    results = list(
        sample_adsorbate_slabs(
            slab, adsorbate, mode="random_delaunay", base_seed=2026, config=config
        )
    )
    repository = AdsorptionManifestRepository(tmp_path / "manifest", create=True)
    path = repository.write_batch(
        "a-old",
        results,
        slab=slab,
        adsorbate=adsorbate,
        config=config,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )
    table = pq.read_table(path)
    original_id = results[0].configuration_id
    new_rows = table.to_pylist()
    new_id = original_id + "-new"
    new_rows[0]["configuration_id"] = new_id
    pq.write_table(
        pa.Table.from_pylist(new_rows, schema=table.schema),
        path.parent / "part-z-new.parquet",
    )
    snapshot = config.to_dict()
    if legacy_kind == "height":
        snapshot["anomalies"].pop("desorption_contact_multiplier")
        snapshot["anomalies"]["desorption_height_A"] = 1.7
    else:
        snapshot.pop("anomalies")
        snapshot["sampling"] = {
            key: snapshot["sampling"][key]
            for key in ("num_random_sites", "num_augmentations_per_site")
        }
    metadata = {
        **table.schema.metadata,
        b"arcas_adsorption_config_yaml": yaml.safe_dump(snapshot).encode(),
    }
    if legacy_kind == "missing_anomaly":
        metadata[b"arcas_manifest_schema_version"] = b"2"
        table = table.set_column(
            table.schema.get_field_index("schema_version"),
            table.schema.field("schema_version"),
            pa.array([2] * table.num_rows, type=pa.int16()),
        )
    pq.write_table(table.replace_schema_metadata(metadata), path)

    assert repository.get(new_id).config == config
    entry = repository.get(original_id)
    if legacy_kind == "height":
        assert entry.config.to_dict() == snapshot
    else:
        assert entry.config.anomalies is None
        assert entry.config.sampling == config.sampling
    rebuilt = repository.rebuild(
        original_id,
        slab=slab,
        adsorbate=adsorbate,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )
    assert np.array_equal(
        rebuilt.to_atoms().positions, results[0].adsorbate_slab.to_atoms().positions
    )


def test_unrelated_part_does_not_parse_its_anomaly_settings(tmp_path) -> None:
    """Propagate errors only when a target is specified."""

    slab, adsorbate, config = _persistent_inputs()
    results = list(
        sample_adsorbate_slabs(
            slab, adsorbate, mode="random_delaunay", base_seed=2026, config=config
        )
    )
    repository = AdsorptionManifestRepository(tmp_path / "manifest", create=True)
    path = repository.write_batch(
        "bad-settings",
        results,
        slab=slab,
        adsorbate=adsorbate,
        config=config,
        adsorbate_asset_id="test-adsorbates",
        adsorbate_asset_sha256="test-sha256",
    )
    table = pq.read_table(path)
    pq.write_table(
        table.replace_schema_metadata(
            {**table.schema.metadata, b"arcas_adsorption_config_yaml": b"{}"}
        ),
        path,
    )
    with pytest.raises(KeyError, match="unknown"):
        repository.get("absent-config")
    with pytest.raises(ValueError, match="missing sections"):
        repository.get(results[0].configuration_id)
