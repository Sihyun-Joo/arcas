"""Reads selected rows from a large-scale adsorption trajectory archive to reconstruct the full
structure.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from ase import Atoms

from arcas.config import text_sha256
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.structures.base import AtomicStructure

_STATIC_COLUMNS = (
    "surface_id",
    "cell",
    "numbers",
    "positions",
    "tags",
    "atom_index",
    "static_selection",
)
_CANDIDATE_COLUMNS = (
    "surface_id",
    "shard",
    "row_name",
    "config_idx",
    "source",
    "in_db_position",
    "n_frames",
    "n_steps",
    "anomaly_raw",
    "mobile_numbers",
    "mobile_atom_index",
    "mobile_positions_frames",
    "ads_smiles",
    "is_fallback",
    "is_screened_out",
)
_OPTIONAL_CANDIDATE_COLUMNS = ("campaign", "E_ads_frames")
_CANDIDATE_METADATA_COLUMNS = (
    "surface_id",
    "in_db_position",
    "n_frames",
    "is_screened_out",
)


@dataclass(frozen=True, slots=True)
class AdsorptionTrajectoryRequest:
    """Request a final structure based on the adsorbate-surface configuration in the database.

    source and config_idx are meaningfully different across legacy campaigns and thus should not
    be used as lookup keys. Only these three fields are part of the canonical key preserved in
    the property table.
    """

    adsorbate: str
    surface_id: str
    in_db_position: int

    def __post_init__(self) -> None:
        """Reject blank IDs and negative DB positions before I/O starts."""

        if not self.adsorbate or not self.surface_id:
            raise ValueError("adsorbate and surface_id cannot be empty")
        if (
            not isinstance(self.in_db_position, int)
            or isinstance(self.in_db_position, bool)
            or self.in_db_position < 0
        ):
            raise ValueError("in_db_position must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ReconstructedAdsorptionFrame:
    """Initial and selected trajectory configuration with full atomic structure and source provenance.

    Inputs and behavior
    -------------------
    Reconstruct each frame by joining the fixed slab and mobile adsorbate coordinates by atom
    index. Keep field names stable across sampling and subsequent calculations.

    Returns
    -------
    `initial_structure` and `selected_structure` are actual `AtomicStructure` objects with
    source PBC and tag. Anomaly detection and comparison TTT transformation are the
    responsibility of the workflow.
    """

    initial_structure: AtomicStructure
    selected_structure: AtomicStructure
    adsorbate: str
    surface_id: str
    source: str
    config_idx: int
    frame_index: int
    source_row_index: int
    row_name: str
    shard: int
    trajectory_campaign: str
    n_frames: int
    n_steps: int
    in_db_position: int
    is_fallback: bool
    is_screened_out: bool
    source_anomaly_raw: str
    adsorbate_smiles: str
    source_pbc: tuple[bool, bool, bool]
    tag_source: str
    trajectory_file_path: str
    trajectory_file_size: int
    trajectory_file_mtime_ns: int
    trajectory_file_num_rows: int
    trajectory_file_num_row_groups: int
    trajectory_schema_text_sha256: str
    static_structure_file_path: str
    static_structure_file_size: int
    static_structure_file_mtime_ns: int
    static_structure_file_num_rows: int
    static_structure_file_num_row_groups: int
    static_structure_schema_text_sha256: str
    initial_content_sha256: str
    selected_content_sha256: str
    # Previous fixture/external generators only recorded global row; the default -1 means the
    # legacy record does not know the row-group position, and repository restore values are
    # always zero or greater.
    source_row_group_index: int = -1
    source_row_group_row_index: int = -1

    @property
    def configuration_key(self) -> tuple[str, str, str, str, int]:
        """Return the source provenance for a configuration from Archive."""

        return (
            self.adsorbate,
            self.surface_id,
            self.trajectory_campaign,
            self.source,
            self.config_idx,
        )


class AdsorptionTrajectoryRepository:
    """A class for Parquet trajectory I/O and atom-index-based frame reconstruction.

    Parameters
    ----------
    static_structure_path, trajectory_paths, campaign_tags_path
        Path to the ARCAS adsorption trajectory archive file.
    source_pbc
        Legacy AdsorbateSlab with PBC not saved in Parquet. Cannot be restored if not specified.
    maximum_cached_row_groups, maximum_row_group_uncompressed_bytes
        Memory limit specified in the configuration.

    Notes
    -----
    RNG, quota, anomaly, SevenNet, and VASP are completely unaware. The workflow reads only the
    metadata of the selected row-group and the local configuration row.
    """

    def __init__(
        self,
        static_structure_path: str | Path,
        trajectory_paths: Mapping[str, str | Path],
        *,
        campaign_tags_path: str | Path | None,
        source_pbc: Sequence[bool],
        maximum_cached_row_groups: int,
        maximum_row_group_uncompressed_bytes: int,
    ) -> None:
        """Validate the archive path/schema/PBC and row-group memory limit once."""

        pbc = tuple(source_pbc)
        if pbc != (True, True, False):
            raise ValueError("adsorption trajectory source_pbc must be [T,T,F]")
        if maximum_cached_row_groups < 1 or maximum_row_group_uncompressed_bytes < 1:
            raise ValueError("row-group cache limits must be positive")
        self.static_structure_path = Path(static_structure_path).expanduser().resolve()
        if not self.static_structure_path.is_file():
            raise FileNotFoundError(self.static_structure_path)
        self.trajectory_paths = {
            str(label): Path(path).expanduser().resolve()
            for label, path in trajectory_paths.items()
        }
        if not self.trajectory_paths:
            raise ValueError("trajectory_paths cannot be empty")
        missing = [
            str(path) for path in self.trajectory_paths.values() if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"trajectory files do not exist: {missing}")
        self.campaign_tags_path = (
            None
            if campaign_tags_path is None
            else Path(campaign_tags_path).expanduser().resolve()
        )
        if (
            self.campaign_tags_path is not None
            and not self.campaign_tags_path.is_file()
        ):
            raise FileNotFoundError(self.campaign_tags_path)
        self.source_pbc = pbc
        self.maximum_cached_row_groups = int(maximum_cached_row_groups)
        self.maximum_row_group_uncompressed_bytes = int(
            maximum_row_group_uncompressed_bytes
        )
        self._static_file = pq.ParquetFile(self.static_structure_path)
        self._trajectory_files = {
            label: pq.ParquetFile(path) for label, path in self.trajectory_paths.items()
        }
        self._row_group_cache: OrderedDict[
            tuple[str, int, tuple[str, ...]], pa.Table
        ] = OrderedDict()
        self._static_row_cache: dict[str, dict] = {}
        self._validate_schemas()
        self._trajectory_offsets = {
            label: self._row_group_offsets(file)
            for label, file in self._trajectory_files.items()
        }
        self._static_ranges = self._static_surface_ranges()
        self._campaign_tags = self._read_campaign_tags()

    @staticmethod
    def _row_group_offsets(file: pq.ParquetFile) -> tuple[int, ...]:
        """Return the global row index of the first and last row of each row group."""

        offsets = [0]
        for index in range(file.metadata.num_row_groups):
            offsets.append(offsets[-1] + file.metadata.row_group(index).num_rows)
        return tuple(offsets)

    def _validate_schemas(self) -> None:
        """Check whether the actual archive column exactly matches the recovery agreement at startup."""

        static_names = set(self._static_file.schema_arrow.names)
        missing_static = sorted(set(_STATIC_COLUMNS).difference(static_names))
        if missing_static:
            raise ValueError(
                f"static structure Parquet is missing columns: {missing_static}"
            )
        for label, file in self._trajectory_files.items():
            names = set(file.schema_arrow.names)
            missing = sorted(set(_CANDIDATE_COLUMNS).difference(names))
            if missing:
                raise ValueError(f"trajectory {label!r} is missing columns: {missing}")

    def _static_surface_ranges(self) -> tuple[tuple[str, str, int], ...]:
        """Read the row-group min/max surface_id from metadata for a sorted static file."""

        column_index = self._static_file.schema_arrow.get_field_index("surface_id")
        ranges: list[tuple[str, str, int]] = []
        for row_group_index in range(self._static_file.metadata.num_row_groups):
            statistics = (
                self._static_file.metadata.row_group(row_group_index)
                .column(column_index)
                .statistics
            )
            if statistics is None or not statistics.has_min_max:
                return ()
            minimum = (
                statistics.min.decode()
                if isinstance(statistics.min, bytes)
                else str(statistics.min)
            )
            maximum = (
                statistics.max.decode()
                if isinstance(statistics.max, bytes)
                else str(statistics.max)
            )
            ranges.append((minimum, maximum, row_group_index))
        return tuple(ranges)

    def _read_campaign_tags(self) -> dict[tuple[str, str], tuple[int, ...]]:
        """Read a small OH tag sidecar and convert it into immutable tuples keyed by each key."""

        if self.campaign_tags_path is None:
            return {}
        table = pq.read_table(
            self.campaign_tags_path,
            columns=["adsorbate", "surface_id", "tags_campaign"],
        )
        mapping: dict[tuple[str, str], tuple[int, ...]] = {}
        for row in table.to_pylist():
            key = str(row["adsorbate"]), str(row["surface_id"])
            if key in mapping:
                raise ValueError(f"duplicate campaign tag sidecar key: {key}")
            mapping[key] = tuple(int(value) for value in row["tags_campaign"])
        return mapping

    def candidate_row_count(self, adsorbate: str) -> int:
        """Return the total number of configuration rows in the adsorbate trajectory metadata."""

        try:
            return int(self._trajectory_files[adsorbate].metadata.num_rows)
        except KeyError as exc:
            raise KeyError(
                f"unknown trajectory adsorbate {adsorbate!r}; "
                f"available={tuple(sorted(self._trajectory_files))}"
            ) from exc

    def candidate_row_group_count(self, adsorbate: str) -> int:
        """Return the physical Parquet row-group count of the adsorbate trajectory."""

        try:
            return int(self._trajectory_files[adsorbate].metadata.num_row_groups)
        except KeyError as exc:
            raise KeyError(
                f"unknown trajectory adsorbate {adsorbate!r}; "
                f"available={tuple(sorted(self._trajectory_files))}"
            ) from exc

    def _read_row_group(
        self,
        cache_key: tuple[str, int, tuple[str, ...]],
        file: pq.ParquetFile,
        row_group_index: int,
        columns: Sequence[str],
    ) -> pa.Table:
        """Read one row-group from a non-compressed size gate into a small LRU cache."""

        if cache_key in self._row_group_cache:
            table = self._row_group_cache.pop(cache_key)
            self._row_group_cache[cache_key] = table
            return table
        metadata = file.metadata.row_group(row_group_index)
        if metadata.total_byte_size > self.maximum_row_group_uncompressed_bytes:
            raise MemoryError(
                "Parquet row-group exceeds configured uncompressed-byte limit: "
                f"index={row_group_index}, bytes={metadata.total_byte_size}"
            )
        table = file.read_row_group(row_group_index, columns=list(columns))
        self._row_group_cache[cache_key] = table
        while len(self._row_group_cache) > self.maximum_cached_row_groups:
            self._row_group_cache.popitem(last=False)
        return table

    def _candidate_row_group_file(
        self,
        adsorbate: str,
        row_group_index: int,
    ) -> pq.ParquetFile:
        """Return the ParquetFile corresponding to the adsorbate and row-group index."""

        try:
            file = self._trajectory_files[adsorbate]
        except KeyError as exc:
            raise KeyError(f"unknown trajectory adsorbate {adsorbate!r}") from exc
        count = int(file.metadata.num_row_groups)
        if not isinstance(row_group_index, int) or isinstance(row_group_index, bool):
            raise TypeError("row_group_index must be an integer")
        if not 0 <= row_group_index < count:
            raise IndexError(f"row_group_index must be in [0, {count})")
        return file

    def read_candidate_row_group_metadata(
        self,
        adsorbate: str,
        row_group_index: int,
    ) -> tuple[dict, ...]:
        """Create a lightweight sampling index by reading only the surface/availability of the row-group.

        The coordinate trajectory array is not read. Each record's ``row_group_row_index`` is
        the row index within the group that can be directly passed to the subsequent
        :meth:`read_candidate_rows_from_group`.
        """

        file = self._candidate_row_group_file(adsorbate, row_group_index)
        columns = tuple(_CANDIDATE_METADATA_COLUMNS)
        table = self._read_row_group(
            (f"trajectory-metadata:{adsorbate}", row_group_index, columns),
            file,
            row_group_index,
            columns,
        )
        records = table.to_pylist()
        for local_index, record in enumerate(records):
            record["row_group_row_index"] = local_index
        return tuple(records)

    def read_candidate_rows_from_group(
        self,
        adsorbate: str,
        row_group_index: int,
        row_group_row_indices: Sequence[int],
    ) -> tuple[dict, ...]:
        """Return one row group, returning only the requested configuration rows in request order."""

        file = self._candidate_row_group_file(adsorbate, row_group_index)
        local_indices = tuple(int(value) for value in row_group_row_indices)
        if len(set(local_indices)) != len(local_indices):
            raise ValueError("row_group_row_indices must not contain duplicates")
        row_count = int(file.metadata.row_group(row_group_index).num_rows)
        if any(value < 0 or value >= row_count for value in local_indices):
            raise IndexError(f"row-group row index must be in [0, {row_count})")
        available_columns = set(file.schema_arrow.names)
        columns = _CANDIDATE_COLUMNS + tuple(
            name for name in _OPTIONAL_CANDIDATE_COLUMNS if name in available_columns
        )
        table = self._read_row_group(
            (f"trajectory:{adsorbate}", row_group_index, tuple(columns)),
            file,
            row_group_index,
            columns,
        )
        global_start = self._trajectory_offsets[adsorbate][row_group_index]
        records: list[dict] = []
        for local_index in local_indices:
            row = table.slice(local_index, 1).to_pylist()[0]
            row["trajectory_campaign"] = str(row.pop("campaign", "") or "")
            row["source_row_group_index"] = row_group_index
            row["source_row_group_row_index"] = local_index
            row["source_row_index"] = global_start + local_index
            records.append(row)
        return tuple(records)

    def read_requested_configurations(
        self,
        requests: Sequence[AdsorptionTrajectoryRequest],
    ) -> tuple[ReconstructedAdsorptionFrame, ...]:
        """Restore the final relaxation frame by reading only the requested configuration in row-group
        units.

        The metadata column is first scanned to identify the relevant row groups, and coordinate
        arrays are read only from groups with actual requests. The returned order follows the
        input request order, not the Parquet batch order. If no matching key is found or if
        multiple keys are present, an error is raised without silently selecting an alternative
        structure.
        """

        frames, missing = self.read_available_configurations(requests)
        if missing:
            missing_keys = [
                (item.adsorbate, item.surface_id, item.in_db_position)
                for item in missing
            ]
            raise ValueError(
                "adsorption trajectory lookup requires exactly one row per key; "
                f"missing={missing_keys}"
            )
        return frames

    def read_available_configurations(
        self,
        requests: Sequence[AdsorptionTrajectoryRequest],
    ) -> tuple[
        tuple[ReconstructedAdsorptionFrame, ...],
        tuple[AdsorptionTrajectoryRequest, ...],
    ]:
        """Restore only existing requests and return missing ones separately.

        Parameters
        ----------
        requests
            List of requested ``(adsorbate, surface_id, in_db_position)`` entries as specified
            in the property table.

        Returns
        -------
        The first tuple is the restored structure found exactly one row in the archive, and the
        second tuple is the original request that found no rows. Both tuples preserve the input
        order.

        Notes
        -----
        Missing returns the region of an upper sampling policy that uses a reserve candidate. In
        contrast, if the same key appears more than once, it becomes impossible to determine
        which structure is correct, resulting in an immediate error. Coordinate columns are read
        only from the selected row group.
        """

        normalized = tuple(requests)
        if any(
            not isinstance(item, AdsorptionTrajectoryRequest) for item in normalized
        ):
            raise TypeError("requests must contain AdsorptionTrajectoryRequest objects")
        keys = [
            (item.adsorbate, item.surface_id, item.in_db_position)
            for item in normalized
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("adsorption trajectory requests contain duplicate keys")

        requested = set(keys)
        locations: dict[tuple[str, str, int], list[tuple[int, int]]] = {
            key: [] for key in requested
        }
        for adsorbate in sorted({item.adsorbate for item in normalized}):
            for row_group_index in range(self.candidate_row_group_count(adsorbate)):
                for row in self.read_candidate_row_group_metadata(
                    adsorbate, row_group_index
                ):
                    key = (
                        adsorbate,
                        str(row["surface_id"]),
                        int(row["in_db_position"]),
                    )
                    if key in requested:
                        locations[key].append(
                            (row_group_index, int(row["row_group_row_index"]))
                        )
        duplicated = {key: value for key, value in locations.items() if len(value) > 1}
        if duplicated:
            raise ValueError(
                "adsorption trajectory lookup found duplicate rows per key: "
                f"{duplicated}"
            )

        by_group: dict[tuple[str, int], list[tuple[int, tuple[str, str, int]]]] = {}
        for key, values in locations.items():
            if not values:
                continue
            ((group_index, local_index),) = values
            by_group.setdefault((key[0], group_index), []).append((local_index, key))
        candidates: dict[tuple[str, str, int], dict] = {}
        for (adsorbate, group_index), values in sorted(by_group.items()):
            ordered = sorted(values)
            rows = self.read_candidate_rows_from_group(
                adsorbate,
                group_index,
                [local_index for local_index, _key in ordered],
            )
            for (_local_index, key), row in zip(ordered, rows, strict=True):
                candidates[key] = row

        reconstructed = []
        missing = []
        for item in normalized:
            key = (item.adsorbate, item.surface_id, item.in_db_position)
            if key not in candidates:
                missing.append(item)
                continue
            candidate = candidates[key]
            n_frames = int(candidate["n_frames"])
            if n_frames < 1:
                raise ValueError(f"requested configuration has no frames: {key}")
            reconstructed.append(
                self.reconstruct_frame(
                    item.adsorbate,
                    candidate,
                    frame_index=n_frames - 1,
                )
            )
        return tuple(reconstructed), tuple(missing)

    def read_static_structures(
        self,
        surface_ids: Sequence[str],
    ) -> tuple[AtomicStructure, ...]:
        """Restore each clean slab in input order, one at a time, by surface ID.

        The mobile adsorbate in the trajectory is not included, and the tag and atom_index from
        the static table are preserved unchanged. Duplicate IDs are explicitly rejected as they
        would cause the same slab to be computed twice during the 15,000-SCF preparation stage.
        """

        identifiers = tuple(str(value) for value in surface_ids)
        if any(not value for value in identifiers):
            raise ValueError("surface_ids cannot contain an empty value")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("surface_ids cannot contain duplicates")
        structures = []
        for surface_id in identifiers:
            row = self._read_static_row(surface_id)
            numbers = np.asarray(row["numbers"], dtype=int)
            positions = np.asarray(row["positions"], dtype=float).reshape(-1, 3)
            tags = np.asarray(row["tags"], dtype=int)
            atom_indices = np.asarray(row["atom_index"], dtype=np.int64)
            if not (len(numbers) == len(positions) == len(tags) == len(atom_indices)):
                raise ValueError("static structure arrays have inconsistent lengths")
            atoms = Atoms(
                numbers=numbers,
                positions=positions,
                cell=np.asarray(row["cell"], dtype=float).reshape(3, 3),
                pbc=self.source_pbc,
                tags=tags,
            )
            atoms.new_array("atom_index", atom_indices)
            structures.append(
                AtomicStructure(
                    atoms,
                    structure_id=surface_id,
                    metadata={"surface_id": surface_id},
                )
            )
        return tuple(structures)

    def _read_static_row(self, surface_id: str) -> dict:
        """Find the static surface row by reading only candidate row-groups using metadata min/max and
        locating a single row.
        """

        if surface_id in self._static_row_cache:
            return dict(self._static_row_cache[surface_id])
        candidate_groups = [
            index
            for minimum, maximum, index in self._static_ranges
            if minimum <= surface_id <= maximum
        ]
        rows: list[dict] = []
        if candidate_groups:
            for row_group_index in candidate_groups:
                table = self._read_row_group(
                    ("static", row_group_index, tuple(_STATIC_COLUMNS)),
                    self._static_file,
                    row_group_index,
                    _STATIC_COLUMNS,
                )
                selected = table.filter(pc.equal(table["surface_id"], surface_id))
                rows.extend(selected.to_pylist())
        else:
            # This safe fallback is used only when an external fixture is present without
            # statistics.
            rows = pq.read_table(
                self.static_structure_path,
                columns=list(_STATIC_COLUMNS),
                filters=[("surface_id", "==", surface_id)],
            ).to_pylist()
        if len(rows) != 1:
            raise ValueError(
                f"static structure lookup requires exactly one row for {surface_id!r}; "
                f"found={len(rows)}"
            )
        self._static_row_cache[surface_id] = dict(rows[0])
        return dict(rows[0])

    def reconstruct_frame(
        self,
        adsorbate: str,
        candidate: Mapping[str, object],
        frame_index: int,
    ) -> ReconstructedAdsorptionFrame:
        """Recover the full structure of the initial and selected frames using the static/mobile atom
        index.

        We do not use the arbitrary arrangement "slab first, adsorbate later". After verifying
        that the two index sets are disjoint and their union is ``0..natoms-1``, we populate the
        actual atom indices, coordinates, and tags.
        """

        if adsorbate not in self.trajectory_paths:
            raise KeyError(f"unknown trajectory adsorbate {adsorbate!r}")
        n_frames = int(candidate["n_frames"])
        if n_frames < 1:
            raise ValueError("cannot reconstruct a configuration with n_frames=0")
        if (
            not isinstance(frame_index, int)
            or isinstance(frame_index, bool)
            or not 0 <= frame_index < n_frames
        ):
            raise IndexError(f"frame_index must be in [0, {n_frames})")
        surface_id = str(candidate["surface_id"])
        static = self._read_static_row(surface_id)
        static_indices = np.asarray(static["atom_index"], dtype=int)
        mobile_indices = np.asarray(candidate["mobile_atom_index"], dtype=int)
        if len(
            set(static_indices).intersection(int(value) for value in mobile_indices)
        ):
            raise ValueError("static and mobile atom_index sets overlap")
        all_indices = np.concatenate((static_indices, mobile_indices))
        natoms = len(all_indices)
        if not np.array_equal(np.sort(all_indices), np.arange(natoms, dtype=int)):
            raise ValueError(
                "static/mobile atom_index union must be exactly 0..natoms-1"
            )

        static_numbers = np.asarray(static["numbers"], dtype=int)
        static_positions = np.asarray(static["positions"], dtype=float).reshape(-1, 3)
        static_tags = np.asarray(static["tags"], dtype=int)
        if not (
            len(static_indices)
            == len(static_numbers)
            == len(static_positions)
            == len(static_tags)
        ):
            raise ValueError("static structure arrays have inconsistent lengths")
        sidecar_tags = self._campaign_tags.get((adsorbate, surface_id))
        if sidecar_tags is not None:
            if len(sidecar_tags) != len(static_tags):
                raise ValueError(
                    "campaign sidecar tag count does not match static atoms"
                )
            static_tags = np.asarray(sidecar_tags, dtype=int)
            tag_source = "campaign_sidecar"
        else:
            tag_source = "static_structure"

        mobile_numbers = np.asarray(candidate["mobile_numbers"], dtype=int)
        mobile_positions = (
            np.asarray(candidate["mobile_positions_frames"], dtype=np.float32)
            .astype(np.float64)
            .reshape(n_frames, len(mobile_indices), 3)
        )
        adsorption_energies = (
            None
            if candidate.get("E_ads_frames") is None
            else np.asarray(candidate["E_ads_frames"], dtype=float)
        )
        if adsorption_energies is not None and len(adsorption_energies) != n_frames:
            raise ValueError("E_ads frame count does not match n_frames")
        if len(mobile_numbers) != len(mobile_indices):
            raise ValueError("mobile number/index counts do not match")
        cell = np.asarray(static["cell"], dtype=float).reshape(3, 3)

        numbers = np.empty(natoms, dtype=int)
        tags = np.empty(natoms, dtype=int)
        numbers[static_indices] = static_numbers
        numbers[mobile_indices] = mobile_numbers
        tags[static_indices] = static_tags
        tags[mobile_indices] = 2

        def make_structure(selected_index: int) -> AtomicStructure:
            """Bind the static coordinates to the specified mobile frame at the original atom index."""

            positions = np.empty((natoms, 3), dtype=float)
            positions[static_indices] = static_positions
            positions[mobile_indices] = mobile_positions[selected_index]
            atoms = Atoms(
                numbers=numbers,
                positions=positions,
                cell=cell,
                pbc=self.source_pbc,
                tags=tags,
            )
            atoms.new_array("atom_index", np.arange(natoms, dtype=np.int64))
            metadata = {
                "surface_id": surface_id,
                "adsorbate": adsorbate,
                "source": str(candidate["source"]),
                "trajectory_campaign": str(
                    candidate.get("trajectory_campaign", "") or ""
                ),
                "config_idx": int(candidate["config_idx"]),
                "frame_index": selected_index,
                "tag_source": tag_source,
            }
            if adsorption_energies is not None:
                metadata["adsorption_energy_eV"] = float(
                    adsorption_energies[selected_index]
                )
            return AtomicStructure(
                atoms,
                metadata=metadata,
            )

        initial = make_structure(0)
        selected = make_structure(frame_index)
        source_path = self.trajectory_paths[adsorbate]
        source_stat = source_path.stat()
        trajectory_file = self._trajectory_files[adsorbate]
        static_stat = self.static_structure_path.stat()
        return ReconstructedAdsorptionFrame(
            initial_structure=initial,
            selected_structure=selected,
            adsorbate=adsorbate,
            surface_id=surface_id,
            source=str(candidate["source"]),
            config_idx=int(candidate["config_idx"]),
            frame_index=frame_index,
            source_row_index=int(candidate["source_row_index"]),
            source_row_group_index=int(candidate["source_row_group_index"]),
            source_row_group_row_index=int(candidate["source_row_group_row_index"]),
            row_name=str(candidate["row_name"]),
            shard=int(candidate["shard"]),
            n_frames=n_frames,
            n_steps=int(candidate["n_steps"]),
            in_db_position=int(candidate["in_db_position"]),
            is_fallback=bool(candidate["is_fallback"]),
            is_screened_out=bool(candidate["is_screened_out"]),
            source_anomaly_raw=str(candidate["anomaly_raw"] or ""),
            adsorbate_smiles=str(candidate["ads_smiles"]),
            source_pbc=self.source_pbc,
            tag_source=tag_source,
            trajectory_file_path=str(source_path),
            trajectory_file_size=int(source_stat.st_size),
            trajectory_file_mtime_ns=int(source_stat.st_mtime_ns),
            trajectory_file_num_rows=int(trajectory_file.metadata.num_rows),
            trajectory_file_num_row_groups=int(trajectory_file.metadata.num_row_groups),
            trajectory_schema_text_sha256=text_sha256(
                str(trajectory_file.schema_arrow)
            ),
            static_structure_file_path=str(self.static_structure_path),
            static_structure_file_size=int(static_stat.st_size),
            static_structure_file_mtime_ns=int(static_stat.st_mtime_ns),
            static_structure_file_num_rows=int(self._static_file.metadata.num_rows),
            static_structure_file_num_row_groups=int(
                self._static_file.metadata.num_row_groups
            ),
            static_structure_schema_text_sha256=text_sha256(
                str(self._static_file.schema_arrow)
            ),
            initial_content_sha256=atoms_fingerprint(initial.to_atoms(copy=False)),
            selected_content_sha256=atoms_fingerprint(selected.to_atoms(copy=False)),
            trajectory_campaign=str(candidate.get("trajectory_campaign", "") or ""),
        )
