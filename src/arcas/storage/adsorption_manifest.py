"""Partitioned Parquet manifest for reconstructing AdsorbateSlab with parent and provenance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import AdsorptionConfig
from arcas.adsorption.adsorption_validation import assert_exact_provenance_rebuild
from arcas.adsorption.placement import PlacementProvenance, rebuild_from_provenance
from arcas.adsorption.sampling import SamplingResult, SamplingStatus
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.parquet_parts import part_paths, validate_part_name, write_part
from arcas.structures import Slab

MANIFEST_SCHEMA_VERSION = 3


def _schema() -> pa.Schema:
    """Return the adsorption manifest column schema accessible to users."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("configuration_id", pa.string()),
            ("status", pa.string()),
            ("configuration_index", pa.int32()),
            ("site_id", pa.string()),
            ("site_index", pa.int32()),
            ("augmentation_index", pa.int32()),
            ("mode", pa.string()),
            ("site_type", pa.string()),
            ("site_x_A", pa.float64()),
            ("site_y_A", pa.float64()),
            ("site_z_A", pa.float64()),
            ("base_seed", pa.uint64()),
            ("site_sampling_seed", pa.uint64()),
            ("configuration_seed", pa.uint64()),
            ("selection_method", pa.string()),
            ("soap_fallback_without_dedup", pa.bool_()),
            ("parent_slab_storage_id", pa.string()),
            ("surface_id", pa.string()),
            ("slab_purpose", pa.string()),
            ("slab_fingerprint", pa.string()),
            ("adsorbate_id", pa.int32()),
            ("adsorbate_asset_id", pa.string()),
            ("adsorbate_asset_sha256", pa.string()),
            ("adsorbate_fingerprint", pa.string()),
            ("adsorbate_slab_fingerprint", pa.string()),
            ("binding_idx", pa.int32()),
            ("placement_anchor", pa.string()),
            ("z_rotation_deg", pa.float64()),
            ("tilt_target_x", pa.float64()),
            ("tilt_target_y", pa.float64()),
            ("tilt_target_z", pa.float64()),
            ("interstitial_gap_A", pa.float64()),
            ("scaled_normal_A", pa.float64()),
            ("unit_normal_x", pa.float64()),
            ("unit_normal_y", pa.float64()),
            ("unit_normal_z", pa.float64()),
            ("normal_was_flipped", pa.bool_()),
            ("had_no_candidate_pairs", pa.bool_()),
            ("failure_type", pa.string()),
            ("failure_message", pa.string()),
        ]
    )


@dataclass(frozen=True, slots=True)
class ManifestEntry:
    """A Parquet row and its immutable config snapshot stored in the file."""

    row: dict[str, Any]
    config: AdsorptionConfig
    part_path: Path


def _metadata(
    *,
    batch_name: str,
    config: AdsorptionConfig,
) -> dict[bytes, bytes]:
    """Create a schema/config metadata shared by the entire Parquet part."""

    snapshot = yaml.safe_dump(
        config.to_dict(),
        sort_keys=True,
        allow_unicode=True,
    )
    return {
        b"arcas_manifest_schema_version": str(MANIFEST_SCHEMA_VERSION).encode("ascii"),
        b"arcas_batch_name": batch_name.encode("utf-8"),
        b"arcas_adsorption_config_yaml": snapshot.encode("utf-8"),
    }


def _provenance_values(
    provenance: PlacementProvenance | None,
) -> dict[str, Any]:
    """Convert successful provenance to a flat Parquet column and insert null for failures."""

    if provenance is None:
        return {
            "binding_idx": None,
            "placement_anchor": None,
            "z_rotation_deg": None,
            "tilt_target_x": None,
            "tilt_target_y": None,
            "tilt_target_z": None,
            "interstitial_gap_A": None,
            "scaled_normal_A": None,
            "unit_normal_x": None,
            "unit_normal_y": None,
            "unit_normal_z": None,
            "normal_was_flipped": None,
            "had_no_candidate_pairs": None,
        }
    return {
        "binding_idx": provenance.binding_idx,
        "placement_anchor": provenance.placement_anchor,
        "z_rotation_deg": provenance.z_rotation_deg,
        "tilt_target_x": provenance.tilt_target_unit_vector[0],
        "tilt_target_y": provenance.tilt_target_unit_vector[1],
        "tilt_target_z": provenance.tilt_target_unit_vector[2],
        "interstitial_gap_A": provenance.interstitial_gap_A,
        "scaled_normal_A": provenance.scaled_normal_A,
        "unit_normal_x": provenance.unit_normal[0],
        "unit_normal_y": provenance.unit_normal[1],
        "unit_normal_z": provenance.unit_normal[2],
        "normal_was_flipped": provenance.normal_was_flipped,
        "had_no_candidate_pairs": provenance.had_no_candidate_pairs,
    }


def _row(
    result: SamplingResult,
    *,
    slab: Slab,
    adsorbate: Adsorbate,
    adsorbate_asset_id: str,
    adsorbate_asset_sha256: str,
    slab_fingerprint: str,
    adsorbate_fingerprint: str,
) -> dict[str, Any]:
    """Manifest a SamplingResult as a manifest row."""

    if result.configuration_id is None:
        raise ValueError(
            "persistent sampling result requires surface_id and adsorbate_id"
        )
    structure = result.adsorbate_slab
    provenance = None if structure is None else structure.provenance
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "configuration_id": result.configuration_id,
        "status": result.status.value,
        "configuration_index": result.configuration_index,
        "site_id": result.site_id,
        "site_index": result.site_index,
        "augmentation_index": result.augmentation_index,
        "mode": result.site.mode,
        "site_type": result.site.site_type,
        "site_x_A": result.site.xyz[0],
        "site_y_A": result.site.xyz[1],
        "site_z_A": result.site.xyz[2],
        "base_seed": result.base_seed,
        "site_sampling_seed": result.site_sampling_seed,
        "configuration_seed": result.configuration_seed,
        "selection_method": result.selection_method,
        "soap_fallback_without_dedup": result.soap_fallback_without_dedup,
        "parent_slab_storage_id": f"slab:{slab.purpose.value}:{slab.surface_id}",
        "surface_id": slab.surface_id,
        "slab_purpose": slab.purpose.value,
        "slab_fingerprint": slab_fingerprint,
        "adsorbate_id": adsorbate.adsorbate_id,
        "adsorbate_asset_id": adsorbate_asset_id,
        "adsorbate_asset_sha256": adsorbate_asset_sha256,
        "adsorbate_fingerprint": adsorbate_fingerprint,
        "adsorbate_slab_fingerprint": (
            None
            if structure is None
            else atoms_fingerprint(structure.to_atoms(copy=False))
        ),
        **_provenance_values(provenance),
        "failure_type": result.failure_type,
        "failure_message": result.failure_message,
    }


def _provenance_from_row(row: dict[str, Any]) -> PlacementProvenance:
    """Restore the flat column of a successful manifest row as PlacementProvenance."""

    return PlacementProvenance(
        mode=str(row["mode"]),
        site_type=str(row["site_type"]),
        site_xyz=(row["site_x_A"], row["site_y_A"], row["site_z_A"]),
        binding_idx=row["binding_idx"],
        placement_anchor=str(row["placement_anchor"]),
        z_rotation_deg=float(row["z_rotation_deg"]),
        tilt_target_unit_vector=(
            row["tilt_target_x"],
            row["tilt_target_y"],
            row["tilt_target_z"],
        ),
        interstitial_gap_A=float(row["interstitial_gap_A"]),
        scaled_normal_A=float(row["scaled_normal_A"]),
        unit_normal=(
            row["unit_normal_x"],
            row["unit_normal_y"],
            row["unit_normal_z"],
        ),
        normal_was_flipped=bool(row["normal_was_flipped"]),
        had_no_candidate_pairs=bool(row["had_no_candidate_pairs"]),
        base_seed=int(row["base_seed"]),
        configuration_seed=int(row["configuration_seed"]),
    )


class AdsorptionManifestRepository:
    """A reproducible adsorption configuration manifest composed of multiple Parquet parts.

    Actual AdsorbateSlab coordinates are not redundantly stored row by row. Instead, readable
    IDs of the parent Slab and Adsorbate, exact fingerprint, and complete placement provenance
    are stored. Successful rows must pass provenance reconstruction validation before storage.
    """

    def __init__(self, root: str | Path, *, create: bool = False) -> None:
        """Manifest the dataset directory or explicitly create it."""

        self.root = Path(root).expanduser().resolve()
        if self.root.exists() and not self.root.is_dir():
            raise NotADirectoryError(self.root)
        if not self.root.exists():
            if not create:
                raise FileNotFoundError(self.root)
            if not self.root.parent.is_dir():
                raise FileNotFoundError(self.root.parent)
            self.root.mkdir()

    def manifest_parts(self) -> tuple[Path, ...]:
        """Return the Parquet part paths of the current dataset in lexicographic order.

        Follows the ``*_parts`` pattern like `calculation_parts`, `trajectory_parts`, or
        `stage_parts` from other repositories. Must not conflict with the module function
        :func:`~arcas.storage.parquet_parts.part_paths` so that code clearly indicates which one
        is being called.
        """

        return part_paths(self.root)

    def _existing_ids(self) -> set[str]:
        """Read the set of configuration IDs of the existing part."""

        identifiers: set[str] = set()
        for path in self.manifest_parts():
            table = pq.read_table(path, columns=["configuration_id"])
            identifiers.update(table.column("configuration_id").to_pylist())
        return identifiers

    def write_batch(
        self,
        batch_name: str,
        results: Iterable[SamplingResult],
        *,
        slab: Slab,
        adsorbate: Adsorbate,
        config: AdsorptionConfig,
        adsorbate_asset_id: str,
        adsorbate_asset_sha256: str,
    ) -> Path:
        """Save the sampling result bundle atomically into a new Parquet part.

        ``batch_name`` is a short name used in filenames and does not overwrite existing part or
        configuration IDs. Successfully generated structures first verify exact provenance
        reconstruction based on the configuration. The return value is the path to the generated
        part.
        """

        validate_part_name(batch_name)
        if slab.surface_id is None:
            raise ValueError("persistent adsorption manifest requires slab.surface_id")
        if adsorbate.adsorbate_id is None:
            raise ValueError("persistent adsorption manifest requires adsorbate_id")
        if not adsorbate_asset_id or not adsorbate_asset_sha256:
            raise ValueError("adsorbate asset ID and SHA-256 are required")

        destination = self.root / f"part-{batch_name}.parquet"
        if destination.exists():
            raise FileExistsError(destination)
        materialized = list(results)
        if not materialized:
            raise ValueError("cannot write an empty sampling batch")
        if any(result.config != config for result in materialized):
            raise ValueError(
                "sampling result config differs from manifest batch config"
            )
        slab_fingerprint = atoms_fingerprint(slab.to_atoms(copy=False))
        adsorbate_fingerprint = atoms_fingerprint(adsorbate.to_atoms(copy=False))
        if config.validation.verify_exact_rebuild_before_persist:
            for result in materialized:
                if result.status is SamplingStatus.SUCCESS:
                    assert result.adsorbate_slab is not None
                    if (
                        atoms_fingerprint(
                            result.adsorbate_slab.parent_slab.to_atoms(copy=False)
                        )
                        != slab_fingerprint
                    ):
                        raise ValueError(
                            "sampling result was generated from a different parent Slab"
                        )
                    if (
                        atoms_fingerprint(
                            result.adsorbate_slab.adsorbate.to_atoms(copy=False)
                        )
                        != adsorbate_fingerprint
                    ):
                        raise ValueError(
                            "sampling result was generated from a different Adsorbate"
                        )
                    provenance = result.adsorbate_slab.provenance
                    if (
                        provenance.base_seed != result.base_seed
                        or provenance.configuration_seed != result.configuration_seed
                    ):
                        raise ValueError(
                            "sampling result fields differ from placement provenance"
                        )
                    assert_exact_provenance_rebuild(result.adsorbate_slab)

        rows = [
            _row(
                result,
                slab=slab,
                adsorbate=adsorbate,
                adsorbate_asset_id=adsorbate_asset_id,
                adsorbate_asset_sha256=adsorbate_asset_sha256,
                slab_fingerprint=slab_fingerprint,
                adsorbate_fingerprint=adsorbate_fingerprint,
            )
            for result in materialized
        ]
        new_ids = [str(row["configuration_id"]) for row in rows]
        if len(new_ids) != len(set(new_ids)):
            raise ValueError(
                "sampling batch contains duplicate configuration_id values"
            )
        duplicates = sorted(set(new_ids).intersection(self._existing_ids()))
        if duplicates:
            raise ValueError(
                f"configuration IDs already exist in manifest: {duplicates[:10]}"
            )

        schema = _schema().with_metadata(
            _metadata(batch_name=batch_name, config=config)
        )
        table = pa.Table.from_pylist(rows, schema=schema)
        # Write temporary file → validate schema/row count → os.replace follows part dataset
        # common rules and is already implemented in parquet_parts; therefore, it is not
        # reimplemented here.
        return write_part(table, self.root, batch_name)

    def _entry_from_part(
        self,
        path: Path,
        configuration_id: str,
    ) -> ManifestEntry | None:
        """Return the ID from a part along with the config snapshot."""

        parquet_file = pq.ParquetFile(path)
        metadata = parquet_file.schema_arrow.metadata or {}
        schema_version = int(metadata[b"arcas_manifest_schema_version"])
        if schema_version not in {2, MANIFEST_SCHEMA_VERSION}:
            raise ValueError(
                f"unsupported adsorption manifest schema version: {schema_version}"
            )
        matches = [
            row
            for row in parquet_file.read().to_pylist()
            if row["configuration_id"] == configuration_id
        ]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError(
                f"duplicate configuration_id within Parquet part: {configuration_id}"
            )
        # Prevents blocking other configuration reads when a part has no target.
        config_values = yaml.safe_load(
            metadata[b"arcas_adsorption_config_yaml"].decode("utf-8")
        )
        config = AdsorptionConfig.from_dict(config_values)
        return ManifestEntry(row=matches[0], config=config, part_path=path)

    def get(self, configuration_id: str) -> ManifestEntry:
        """Retrieve a configuration ID from the entire dataset."""

        matches = [
            entry
            for path in self.manifest_parts()
            if (entry := self._entry_from_part(path, configuration_id)) is not None
        ]
        if not matches:
            raise KeyError(f"unknown configuration_id: {configuration_id}")
        if len(matches) != 1:
            raise ValueError(
                f"configuration_id occurs in multiple Parquet parts: {configuration_id}"
            )
        return matches[0]

    def rebuild(
        self,
        configuration_id: str,
        *,
        slab: Slab,
        adsorbate: Adsorbate,
        adsorbate_asset_id: str,
        adsorbate_asset_sha256: str,
    ) -> AdsorbateSlab:
        """Manifest a successful AdsorbateSlab by reconstructing it from the manifest and exact parent
        objects.

        First check the ID and two parent fingerprints. If a different DB version or modified
        parent is provided, abort before creating coordinates. The regenerated fingerprint must
        match the stored value to return.
        """

        entry = self.get(configuration_id)
        row = entry.row
        if row["status"] != SamplingStatus.SUCCESS.value:
            raise ValueError(
                f"failed configuration cannot be rebuilt: {configuration_id}"
            )
        if slab.surface_id != row["surface_id"]:
            raise ValueError("supplied Slab surface_id differs from manifest")
        if slab.purpose.value != row["slab_purpose"]:
            raise ValueError("supplied Slab purpose differs from manifest")
        if atoms_fingerprint(slab.to_atoms(copy=False)) != row["slab_fingerprint"]:
            raise ValueError("supplied Slab fingerprint differs from manifest")
        if adsorbate.adsorbate_id != row["adsorbate_id"]:
            raise ValueError("supplied Adsorbate ID differs from manifest")
        if adsorbate_asset_id != row["adsorbate_asset_id"]:
            raise ValueError("supplied adsorbate asset ID differs from manifest")
        if adsorbate_asset_sha256 != row["adsorbate_asset_sha256"]:
            raise ValueError("supplied adsorbate asset SHA-256 differs from manifest")
        if (
            atoms_fingerprint(adsorbate.to_atoms(copy=False))
            != row["adsorbate_fingerprint"]
        ):
            raise ValueError("supplied Adsorbate fingerprint differs from manifest")

        rebuilt = rebuild_from_provenance(
            slab,
            adsorbate,
            _provenance_from_row(row),
            config=entry.config.placement,
        )
        if (
            atoms_fingerprint(rebuilt.to_atoms(copy=False))
            != row["adsorbate_slab_fingerprint"]
        ):
            raise ValueError("rebuilt AdsorbateSlab fingerprint differs from manifest")
        return rebuilt
