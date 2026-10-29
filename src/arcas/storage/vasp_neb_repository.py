"""VASP band의 불변 snapshot과 단계별 누적 반복 예산을 저장한다.

Queue/PBS 소유권은 workflow가 판단한다. 이 저장소의 commit은 원자료 commit이며,
공식 결과 채택 receipt와 구분해야 늦게 끝난 worker의 원자료도 감사용으로 보존된다.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from ase import Atoms

from arcas.config.checksums import file_sha256, text_sha256
from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.parquet_parts import read_dataset, write_part


def _plain(value: Any) -> Any:
    """입력값을 독립 YAML 값으로 바꿔 caller의 후속 변경이 commit에 섞이지 않게 한다."""
    if isinstance(value, Atoms):
        return {
            "numbers": value.numbers.tolist(),
            "positions": value.positions.tolist(),
            "cell": value.cell.array.tolist(),
            "pbc": value.pbc.tolist(),
            "arrays": {name: array.tolist() for name, array in value.arrays.items()},
            "constraints": [constraint.todict() for constraint in value.constraints],
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("band snapshot contains a non-finite value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported band snapshot value: {type(value).__name__}")


def _digest(document: Any) -> str:
    """YAML 표현 순서가 아니라 값의 canonical JSON을 hash해 재호출을 멱등 처리한다."""
    return text_sha256(
        json.dumps(
            _plain(document), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )


FRAME_SCHEMA = pa.schema(
    [
        ("band_id", pa.string()),
        ("stage_id", pa.string()),
        ("attempt_id", pa.string()),
        ("generation", pa.int64()),
        ("step", pa.int64()),
        ("image_index", pa.int32()),
        ("positions", pa.list_(pa.float64())),
        ("forces", pa.list_(pa.float64())),
        ("free_energy_eV", pa.float64()),
        ("e0_energy_eV", pa.float64()),
        ("electronic_converged", pa.bool_()),
        ("fixed_endpoint", pa.bool_()),
        ("endpoint_reference", pa.string()),
        ("evaluation_sha256", pa.string()),
        ("snapshot_json", pa.string()),
        ("provenance_json", pa.string()),
    ],
    metadata={b"schema_name": b"arcas_vasp_band_frames_v1"},
)


class BandRepository:
    """동일 평가의 E/F/좌표 commit과 stage 총 예산을 append-only로 보존한다.

    입력값
    ------
    campaign_directory : 실행 결과 root. 다른 campaign을 자동 생성하거나 덮지 않는다.

    주의
    ----
    이 객체의 receipt만으로 parent 자격이나 worker 소유권을 주장할 수 없다.
    workflow queue가 같은 band lock 안에서 검증하여 채택한 receipt가 정본이다.
    """

    def __init__(self, campaign_directory: str | Path) -> None:
        self.root = Path(campaign_directory).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        self.directory = self.root / "results" / "neb"
        for name in ("commits", "budgets", "locks", "trajectories"):
            (self.directory / name).mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _lock(self, band_id: str, stage_id: str):
        """원자적 문서 helper 밖의 read-modify-write 구간도 같은 lock으로 보호한다."""
        import fcntl

        path = self.directory / "locks" / f"{_digest([band_id, stage_id])}.lock"
        with path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def commit(
        self,
        band_id: str,
        stage_id: str,
        attempt_id: str,
        *,
        generation: int,
        snapshot: Mapping[str, Any],
        provenance: Mapping[str, Any],
        iteration: int,
        checkpoint: bool = False,
    ) -> dict[str, Any]:
        """한 번의 저장된 native 평가를 불변 manifest로 확정하고 receipt를 반환한다.

        입력값
        ------
        snapshot : parser가 고른 동일 평가의 원자료. iteration이 있으면 인자와 같아야 한다.
        provenance : model/physics/source/restart 및 원자료 출처를 담는 mapping.
        checkpoint : 재시작 가능한 좌표라는 표시이며 queue 완료를 뜻하지 않는다.

        오류
        ----
        유효하지 않은 ID, 반복 번호, 비정상 좌표/에너지 또는 서로 다른 반복이면 거부한다.
        """
        if any(
            not isinstance(x, str) or not x for x in (band_id, stage_id, attempt_id)
        ):
            raise ValueError("band/stage/attempt IDs cannot be empty")
        if (
            isinstance(generation, bool)
            or generation < 1
            or isinstance(iteration, bool)
            or iteration < 0
        ):
            raise ValueError("generation must be positive and iteration non-negative")
        if (
            not isinstance(snapshot, Mapping)
            or not isinstance(provenance, Mapping)
            or not provenance
        ):
            raise ValueError("snapshot and non-empty provenance mappings are required")
        data, source = _plain(snapshot), _plain(provenance)
        for key in ("iteration", "ionic_step", "step"):
            if key in data and data[key] != iteration:
                raise ValueError("snapshot iteration differs from commit iteration")
        # 내부 image의 평가 step을 명시했다면 band step과 섞어 저장할 수 없다.
        images = data.get("images", ())
        for index, image in enumerate(images):
            fixed_endpoint = isinstance(image, Mapping) and image.get(
                "fixed_endpoint", False
            )
            if data.get("endpoint_refs") and index in {0, len(images) - 1}:
                fixed_endpoint = True
            if isinstance(image, Mapping) and not fixed_endpoint:
                for key in ("iteration", "ionic_step", "step"):
                    if key in image and image[key] != iteration:
                        raise ValueError(
                            "band contains images from different evaluations"
                        )
        body = {
            "schema_version": 1,
            "band_id": band_id,
            "stage_id": stage_id,
            "attempt_id": attempt_id,
            "generation": generation,
            "iteration": iteration,
            "checkpoint": bool(checkpoint),
            "snapshot": data,
            "provenance": source,
        }
        commit_id = _digest(body)
        document = {**body, "commit_id": commit_id, "snapshot_sha256": _digest(data)}
        target = self.directory / "commits" / f"{commit_id}.yaml"
        with self._lock(band_id, stage_id):
            if target.exists():
                if yaml.safe_load(target.read_text(encoding="utf-8")) != document:
                    raise ValueError("immutable band commit content differs")
            else:
                write_atomic_yaml(target, document, replace_existing=False)
        return {
            key: document[key]
            for key in (
                "commit_id",
                "band_id",
                "stage_id",
                "attempt_id",
                "generation",
                "iteration",
                "checkpoint",
                "snapshot_sha256",
            )
        } | {"manifest_sha256": file_sha256(target)}

    def read(self, commit_id: str) -> dict[str, Any]:
        """불변 manifest를 checksum 검증 후 읽으며 부분 쓰기나 수정된 결과를 거부한다."""
        if (
            not isinstance(commit_id, str)
            or len(commit_id) != 64
            or any(c not in "0123456789abcdef" for c in commit_id)
        ):
            raise ValueError("invalid band commit ID")
        target = self.directory / "commits" / f"{commit_id}.yaml"
        document = yaml.safe_load(target.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            raise ValueError("invalid band commit manifest")
        body = {
            key: value
            for key, value in document.items()
            if key not in {"commit_id", "snapshot_sha256"}
        }
        if (
            document.get("commit_id") != commit_id
            or _digest(body) != commit_id
            or _digest(document.get("snapshot")) != document.get("snapshot_sha256")
        ):
            raise ValueError("band commit checksum mismatch")
        return document

    def history(self, band_id: str, stage_id: str) -> tuple[dict[str, Any], ...]:
        """모든 attempt의 매-step snapshot을 보존 순서대로 읽는다. 실패 시도도 지우지 않는다."""
        rows = []
        for path in (self.directory / "commits").glob("*.yaml"):
            row = self.read(path.stem)
            if row["band_id"] == band_id and row["stage_id"] == stage_id:
                rows.append(row)
        return tuple(
            sorted(
                rows,
                key=lambda row: (
                    row["generation"],
                    row["attempt_id"],
                    row["iteration"],
                    row["commit_id"],
                ),
            )
        )

    def write_frames(
        self,
        band_id: str,
        stage_id: str,
        attempt_id: str,
        frames,
        *,
        generation: int,
        provenance: Mapping[str, Any] | None = None,
        interval: int = 1,
    ) -> Path:
        """매-step band 이력을 image별 명시 schema의 append-only Parquet batch로 저장한다.

        입력값
        ------
        frames : BandFrame 또는 같은 키의 mapping. step/images/endpoint_refs를 보존한다.
        interval : 기본 매 step. 첫/마지막 band는 간격과 무관하게 항상 남긴다.
        provenance : UID/원자 순서/셀/모델/원자료 hash 등 입력과 실행의 공유 근거.

        주의
        ----
        checkpoint/final commit과 달리 trajectory part 자체는 parent 자격이 아니다.
        E/F/좌표를 같은 image record에서 추출하며 endpoint 별도 평가 reference를 보존한다.
        """
        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("trajectory interval must be a positive integer")
        if (
            not all(
                isinstance(value, str) and value
                for value in (band_id, stage_id, attempt_id)
            )
            or not isinstance(generation, int)
            or isinstance(generation, bool)
            or generation < 1
        ):
            raise ValueError(
                "trajectory requires band/stage/attempt/generation identities"
            )
        values = [_plain(frame) for frame in frames]
        if not values:
            raise ValueError("cannot write empty band trajectory")
        source = _plain(provenance or {})
        rows = []
        seen = set()
        for index, frame in enumerate(values):
            step = frame.get("step", frame.get("iteration"))
            if (
                not isinstance(step, int)
                or isinstance(step, bool)
                or step < 0
                or step in seen
            ):
                raise ValueError(
                    "trajectory steps must be unique non-negative integers"
                )
            seen.add(step)
            if index not in {0, len(values) - 1} and step % interval:
                continue
            images = frame.get("images")
            if not isinstance(images, list) or not images:
                raise ValueError("trajectory frame requires non-empty images")
            refs = frame.get("endpoint_refs", ())
            if refs and len(refs) != 2:
                raise ValueError("band endpoint references must contain IS and FS")
            for image_index, image in enumerate(images):
                fixed = bool(image.get("fixed_endpoint", False)) or bool(
                    refs and image_index in {0, len(images) - 1}
                )
                image_step = image.get("step", image.get("iteration", step))
                if not fixed and image_step != step:
                    raise ValueError("trajectory mixes native evaluations")
                positions = np.asarray(image.get("positions"), dtype=float)
                forces = np.asarray(image.get("forces"), dtype=float)
                if (
                    positions.ndim != 2
                    or positions.shape[1:] != (3,)
                    or forces.shape != positions.shape
                    or not np.isfinite(positions).all()
                    or not np.isfinite(forces).all()
                ):
                    raise ValueError("trajectory E/F/coordinate record is incomplete")
                energy = image.get("free_energy_eV", image.get("energy"))
                if energy is None:
                    raise ValueError("trajectory requires a stored energy")
                endpoint_reference = (
                    refs[0 if image_index == 0 else 1] if fixed and refs else None
                )
                record = {
                    "band_step": step,
                    "image": image,
                    "endpoint_reference": endpoint_reference,
                }
                rows.append(
                    {
                        "band_id": band_id,
                        "stage_id": stage_id,
                        "attempt_id": attempt_id,
                        "generation": generation,
                        "step": step,
                        "image_index": image_index,
                        "positions": positions.reshape(-1).tolist(),
                        "forces": forces.reshape(-1).tolist(),
                        "free_energy_eV": energy,
                        "e0_energy_eV": image.get("e0_energy_eV"),
                        "electronic_converged": image.get("electronic_converged"),
                        "fixed_endpoint": fixed,
                        "endpoint_reference": endpoint_reference,
                        "evaluation_sha256": _digest(record),
                        "snapshot_json": json.dumps(
                            record, sort_keys=True, allow_nan=False
                        ),
                        "provenance_json": json.dumps(
                            source, sort_keys=True, allow_nan=False
                        ),
                    }
                )
        table = pa.Table.from_pylist(rows, schema=FRAME_SCHEMA)
        # Arrow가 정수 energy를 float64로 정규화한 뒤 hash해야 읽기 checksum도 같다.
        part_name = _digest(table.to_pylist())
        directory = self.directory / "trajectories" / _digest([band_id, stage_id])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"part-{part_name}.parquet"
        with self._lock(band_id, stage_id):
            if path.exists():
                if (
                    pq.read_table(path, schema=FRAME_SCHEMA).to_pylist()
                    != table.to_pylist()
                ):
                    raise ValueError("immutable trajectory part differs")
                return path
            return write_part(table, directory, part_name)

    def read_frames(self, band_id: str, stage_id: str) -> pa.Table:
        """stage의 모든 attempt trajectory를 고정 schema로 읽는다. 채택 여부는 별도다."""
        directory = self.directory / "trajectories" / _digest([band_id, stage_id])
        if not directory.exists():
            return pa.Table.from_pylist([], schema=FRAME_SCHEMA)
        for path in directory.glob("part-*.parquet"):
            rows = pq.read_table(path, schema=FRAME_SCHEMA).to_pylist()
            if _digest(rows) != path.stem.removeprefix("part-"):
                raise ValueError("band trajectory checksum mismatch")
        return read_dataset(directory, FRAME_SCHEMA)

    def _budget_path(self, band_id: str, stage_id: str) -> Path:
        return self.directory / "budgets" / f"{_digest([band_id, stage_id])}.yaml"

    def budget(self, band_id: str, stage_id: str, *, maximum: int) -> dict[str, Any]:
        """누적 소비와 잔여 NSW를 반환하고 소비량 미확정 시 재개를 차단한다."""
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
            raise ValueError("stage maximum must be a positive integer")
        path = self._budget_path(band_id, stage_id)
        if path.exists():
            ledger = yaml.safe_load(path.read_text(encoding="utf-8"))
            if ledger.get("maximum") != maximum:
                raise ValueError("cannot reset the total stage budget")
        else:
            ledger = {
                "schema_version": 1,
                "band_id": band_id,
                "stage_id": stage_id,
                "maximum": maximum,
                "attempts": {},
            }
        blocked = any(row["consumed"] is None for row in ledger["attempts"].values())
        consumed = sum(
            row["consumed"] if row["consumed"] is not None else row.get("minimum", 0)
            for row in ledger["attempts"].values()
        )
        return {
            **ledger,
            "consumed": consumed,
            "remaining": max(0, maximum - consumed),
            "blocked": blocked,
        }

    def charge(
        self,
        band_id: str,
        stage_id: str,
        attempt_id: str,
        *,
        maximum: int,
        consumed: int | None,
        reason: str,
        evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """attempt의 누적 native step을 단조 증가로 기록하여 poll/restart가 예산을 늘리지 않게 한다.

        입력값
        ------
        consumed : 해당 attempt에서 이미 사용한 누적 반복. 알 수 없으면 None.
        evidence : unknown을 확정값으로 바꿀 때 필요한 parser/원자료 근거.
        """
        if (
            not attempt_id
            or not reason
            or (
                consumed is not None
                and (
                    isinstance(consumed, bool)
                    or not isinstance(consumed, int)
                    or consumed < 0
                )
            )
        ):
            raise ValueError(
                "attempt, reason and non-negative cumulative consumption are required"
            )
        with self._lock(band_id, stage_id):
            ledger = self.budget(band_id, stage_id, maximum=maximum)
            attempts = dict(ledger["attempts"])
            previous = attempts.get(attempt_id)
            minimum = (
                previous.get("minimum", previous["consumed"] or 0)
                if previous is not None
                else 0
            )
            if previous is not None:
                old = previous["consumed"]
                if old is None and consumed is not None and not evidence:
                    raise ValueError(
                        "unknown consumption requires explicit resolution evidence"
                    )
                if consumed is not None and consumed < minimum:
                    raise ValueError("attempt consumption cannot decrease")
            entry = {
                "consumed": consumed,
                "minimum": max(minimum, consumed or 0),
                "reason": reason,
                "evidence": _plain(evidence or {}),
            }
            attempts[attempt_id] = entry
            document = {
                key: ledger[key]
                for key in ("schema_version", "band_id", "stage_id", "maximum")
            }
            document["attempts"] = attempts
            history = list(ledger.get("history", ()))
            if previous != entry:
                history.append({"attempt_id": attempt_id, **entry})
            document["history"] = history
            write_atomic_yaml(
                self._budget_path(band_id, stage_id), document, replace_existing=True
            )
        return self.budget(band_id, stage_id, maximum=maximum)


__all__ = ["BandRepository"]
