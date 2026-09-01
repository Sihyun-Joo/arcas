"""대용량 adsorption trajectory archive에서 선택 row를 읽어 전체 구조를 복원한다."""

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

from arcas.storage.fingerprints import atoms_fingerprint
from arcas.config import text_sha256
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
    """흡착종·표면·DB 내 configuration 위치로 최종 구조 하나를 요청한다.

    ``source``나 ``config_idx``는 legacy campaign마다 비거나 뜻이 달랐으므로 조회 키로
    사용하지 않습니다. property table이 실제로 보존하는 이 세 필드만 canonical key입니다.
    """

    adsorbate: str
    surface_id: str
    in_db_position: int

    def __post_init__(self) -> None:
        """빈 ID와 음수 DB 위치를 I/O 시작 전에 거부한다."""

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
    """trajectory configuration의 initial/selected 전체 원자 구조와 source provenance.

    입력값/기능
    -----------
    repository가 static slab과 mobile adsorbate 좌표를 실제 atom index로 결합해 만듭니다.
    이 record는 sampling과 현재/누리온 서버 사이를 건너므로 필드명을 고정합니다.

    반환값
    ------
    ``initial_structure``와 ``selected_structure``는 source PBC와 tag를 가진 실제
    ``AtomicStructure``입니다. anomaly 판정과 comparison TTT 변환은 workflow 책임입니다.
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
    # 2026-08-31 이전 fixture/외부 생성자는 global row만 기록했습니다. 기본 -1은 해당
    # legacy record가 row-group 위치를 모른다는 뜻이며 repository 복원값은 항상 0 이상입니다.
    source_row_group_index: int = -1
    source_row_group_row_index: int = -1

    @property
    def configuration_key(self) -> tuple[str, str, str, str, int]:
        """Archive에서 configuration 하나를 식별하는 source provenance를 반환한다."""

        return (
            self.adsorbate,
            self.surface_id,
            self.trajectory_campaign,
            self.source,
            self.config_idx,
        )


class AdsorptionTrajectoryRepository:
    """Parquet trajectory의 I/O와 atom-index 기반 frame 복원을 한 곳에 한정한다.

    입력값
    ------
    static_structure_path, trajectory_paths, campaign_tags_path
        ARCAS adsorption trajectory archive 파일 경로입니다.
    source_pbc
        Parquet에 저장되지 않은 legacy AdsorbateSlab PBC. 명시하지 않으면 복원할 수 없습니다.
    maximum_cached_row_groups, maximum_row_group_uncompressed_bytes
        Tower YAML에서 읽은 메모리 상한입니다.

    주의
    ----
    RNG, quota, anomaly, SevenNet과 VASP는 전혀 알지 못합니다. workflow가 선택한 row-group의
    metadata와 local configuration row만 읽습니다.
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
        """archive 경로/schema/PBC와 row-group 메모리 상한을 한 번 검증한다."""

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
        missing = [str(path) for path in self.trajectory_paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"trajectory files do not exist: {missing}")
        self.campaign_tags_path = (
            None
            if campaign_tags_path is None
            else Path(campaign_tags_path).expanduser().resolve()
        )
        if self.campaign_tags_path is not None and not self.campaign_tags_path.is_file():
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
        """각 row-group 시작 global row와 마지막 전체 row 수를 반환한다."""

        offsets = [0]
        for index in range(file.metadata.num_row_groups):
            offsets.append(offsets[-1] + file.metadata.row_group(index).num_rows)
        return tuple(offsets)

    def _validate_schemas(self) -> None:
        """실제 archive column이 복원 계약과 정확히 맞는지 시작 시 검사한다."""

        static_names = set(self._static_file.schema_arrow.names)
        missing_static = sorted(set(_STATIC_COLUMNS).difference(static_names))
        if missing_static:
            raise ValueError(f"static structure Parquet is missing columns: {missing_static}")
        for label, file in self._trajectory_files.items():
            names = set(file.schema_arrow.names)
            missing = sorted(set(_CANDIDATE_COLUMNS).difference(names))
            if missing:
                raise ValueError(f"trajectory {label!r} is missing columns: {missing}")

    def _static_surface_ranges(self) -> tuple[tuple[str, str, int], ...]:
        """정렬된 static file의 row-group min/max surface_id를 metadata에서 읽는다."""

        column_index = self._static_file.schema_arrow.get_field_index("surface_id")
        ranges: list[tuple[str, str, int]] = []
        for row_group_index in range(self._static_file.metadata.num_row_groups):
            statistics = self._static_file.metadata.row_group(row_group_index).column(
                column_index
            ).statistics
            if statistics is None or not statistics.has_min_max:
                return ()
            minimum = statistics.min.decode() if isinstance(statistics.min, bytes) else str(statistics.min)
            maximum = statistics.max.decode() if isinstance(statistics.max, bytes) else str(statistics.max)
            ranges.append((minimum, maximum, row_group_index))
        return tuple(ranges)

    def _read_campaign_tags(self) -> dict[tuple[str, str], tuple[int, ...]]:
        """작은 OH tag sidecar를 한 번 읽어 key별 immutable tuple로 만든다."""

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
        """흡착종 trajectory의 전체 configuration row 수를 metadata에서 반환한다."""

        try:
            return int(self._trajectory_files[adsorbate].metadata.num_rows)
        except KeyError as exc:
            raise KeyError(
                f"unknown trajectory adsorbate {adsorbate!r}; "
                f"available={tuple(sorted(self._trajectory_files))}"
            ) from exc

    def candidate_row_group_count(self, adsorbate: str) -> int:
        """흡착종 trajectory가 가진 물리적 Parquet row-group 수를 반환한다."""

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
        """비압축 크기 gate 후 row-group 하나를 작은 LRU cache로 읽는다."""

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
        """흡착종과 row-group index를 검사하고 해당 ParquetFile을 반환한다."""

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
        """row-group의 surface/사용 가능 여부만 읽어 가벼운 sampling index를 만든다.

        좌표 trajectory 배열은 읽지 않습니다. 각 record의 ``row_group_row_index``는 이후
        :meth:`read_candidate_rows_from_group`에 그대로 넘길 수 있는 group 내부 행 번호입니다.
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
        """row-group 하나를 한 번 읽고 요청한 configuration 행만 요청 순서로 반환한다."""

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
        """요청한 configuration만 row-group 단위로 읽어 최종 relaxation frame을 복원한다.

        metadata column만 먼저 훑어 필요한 row-group을 찾은 뒤, 좌표 배열은 실제 요청이
        있는 group에서만 읽습니다. 반환 순서는 Parquet 배치가 아니라 입력 요청 순서입니다.
        동일 key가 없거나 둘 이상이면 다른 구조를 조용히 고르지 않고 오류를 냅니다.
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
        """존재하는 요청만 복원하고 찾지 못한 요청은 별도 반환한다.

        입력값
        ------
        requests
            property table 등이 지정한 ``(adsorbate, surface_id,
            in_db_position)`` 요청 목록입니다.

        반환값
        ------
        첫 tuple은 archive에서 정확히 한 행을 찾은 복원 구조이고, 둘째 tuple은 한 행도
        찾지 못한 원래 요청입니다. 두 tuple 모두 입력 순서를 보존합니다.

        주의
        ----
        누락은 reserve candidate를 사용할 수 있는 상위 sampling 정책의 영역이므로
        반환합니다. 반면 같은 key가 둘 이상이면 어느 구조가 맞는지 결정할 수 없으므로
        즉시 오류를 냅니다. 좌표 column은 선택된 row-group에서만 읽습니다.
        """

        normalized = tuple(requests)
        if any(not isinstance(item, AdsorptionTrajectoryRequest) for item in normalized):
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
        """surface ID별 clean slab을 입력 순서대로 한 번씩 복원한다.

        trajectory의 mobile adsorbate는 포함하지 않으며 static table의 tag와 atom_index를
        그대로 보존합니다. 중복 ID는 15,000-SCF 준비 단계에서 같은 slab을 두 번 계산하게
        하므로 명확히 거부합니다.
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
            if not (
                len(numbers) == len(positions) == len(tags) == len(atom_indices)
            ):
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
        """metadata min/max로 후보 row-group만 읽어 static surface 한 행을 찾는다."""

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
            # statistics가 없는 외부 fixture만 이 안전한 fallback을 사용합니다.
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
        """static/mobile atom index를 사용해 initial과 선택 frame의 전체 구조를 복원한다.

        ``slab 먼저, adsorbate 뒤``라는 배열 우연을 사용하지 않습니다. 두 index 집합이
        겹치지 않고 합집합이 ``0..natoms-1``인지 검사한 뒤 실제 위치에 원자번호·좌표·tag를
        넣습니다.
        """

        if adsorbate not in self.trajectory_paths:
            raise KeyError(f"unknown trajectory adsorbate {adsorbate!r}")
        n_frames = int(candidate["n_frames"])
        if n_frames < 1:
            raise ValueError("cannot reconstruct a configuration with n_frames=0")
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or not 0 <= frame_index < n_frames:
            raise IndexError(f"frame_index must be in [0, {n_frames})")
        surface_id = str(candidate["surface_id"])
        static = self._read_static_row(surface_id)
        static_indices = np.asarray(static["atom_index"], dtype=int)
        mobile_indices = np.asarray(candidate["mobile_atom_index"], dtype=int)
        if len(set(static_indices).intersection(int(value) for value in mobile_indices)):
            raise ValueError("static and mobile atom_index sets overlap")
        all_indices = np.concatenate((static_indices, mobile_indices))
        natoms = len(all_indices)
        if not np.array_equal(np.sort(all_indices), np.arange(natoms, dtype=int)):
            raise ValueError("static/mobile atom_index union must be exactly 0..natoms-1")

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
                raise ValueError("campaign sidecar tag count does not match static atoms")
            static_tags = np.asarray(sidecar_tags, dtype=int)
            tag_source = "campaign_sidecar"
        else:
            tag_source = "static_structure"

        mobile_numbers = np.asarray(candidate["mobile_numbers"], dtype=int)
        mobile_positions = np.asarray(
            candidate["mobile_positions_frames"], dtype=np.float32
        ).astype(np.float64).reshape(n_frames, len(mobile_indices), 3)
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
            """static 좌표와 지정 mobile frame을 원래 atom index에 결합한다."""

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
            source_row_group_row_index=int(
                candidate["source_row_group_row_index"]
            ),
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
            trajectory_schema_text_sha256=text_sha256(str(trajectory_file.schema_arrow)),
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
