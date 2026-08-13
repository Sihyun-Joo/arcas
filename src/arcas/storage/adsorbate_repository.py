"""ARCAS의 신뢰된 ``adsorbates.pkl``을 읽는 repository."""

from __future__ import annotations

import pickle
import sysconfig
from pathlib import Path
from typing import Any

from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.config import file_sha256


def default_adsorbate_database_path() -> Path:
    """개발 저장소에 포함된 기본 adsorbate asset 경로를 반환한다.

    파일을 만들거나 다운로드하지 않으며, 경로가 실제로 있는지는 repository 생성자가
    확인합니다.
    """

    project_path = (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "databases"
        / "adsorbates"
        / "adsorbates.pkl"
    )
    if project_path.is_file():
        return project_path
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "arcas"
        / "assets"
        / "databases"
        / "adsorbates"
        / "adsorbates.pkl"
    )


class AdsorbateRepository:
    """4-tuple pickle DB를 명시적인 :class:`Adsorbate` 객체로 변환한다.

    입력값
    ------
    path
        ``{int_id: (Atoms, smiles, binding_indices, reaction_string)}`` 형식의
        pickle 파일. 생략하면 ARCAS 기본 asset을 사용합니다.

    보안
    ----
    Pickle은 읽는 순간 Python 객체를 실행할 수 있습니다. 사용자가 출처를 신뢰하는
    로컬 ARCAS asset만 전달해야 합니다. 이 클래스는 인터넷 파일을 내려받지 않습니다.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            default_adsorbate_database_path()
            if path is None
            else Path(path).expanduser().resolve()
        )
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._sha256: str | None = None
        self._records = self._load_and_validate()

    def _load_and_validate(self) -> dict[int, tuple[Any, ...]]:
        """pickle 전체를 한 번 읽고 숫자 reference energy가 없는지 검사한다."""

        with self.path.open("rb") as handle:
            loaded = pickle.load(handle)
        if not isinstance(loaded, dict):
            raise TypeError("adsorbate database root must be a dict")

        records: dict[int, tuple[Any, ...]] = {}
        for raw_id, record in loaded.items():
            if not isinstance(raw_id, int):
                raise TypeError(f"adsorbate ID must be int, got {raw_id!r}")
            if not isinstance(record, tuple) or len(record) != 4:
                raise ValueError(
                    "each adsorbate record must be a 4-tuple without reference energy; "
                    f"id={raw_id!r}"
                )
            atoms, smiles, binding_indices, reaction_string = record
            if not isinstance(atoms, Atoms):
                raise TypeError(f"record {raw_id} does not contain ase.Atoms")
            # Adsorbate 생성자의 공통 검증을 DB 로드 시에도 그대로 사용합니다.
            Adsorbate(
                atoms,
                binding_indices=binding_indices,
                smiles=smiles,
                reaction_string=reaction_string,
                adsorbate_id=raw_id,
            )
            records[raw_id] = record
        return records

    def __len__(self) -> int:
        """DB에 저장된 흡착종 수를 반환한다."""

        return len(self._records)

    @property
    def ids(self) -> tuple[int, ...]:
        """사용 가능한 DB ID를 오름차순 tuple로 반환한다."""

        return tuple(sorted(self._records))

    @property
    def sha256(self) -> str:
        """현재 pickle asset 파일의 SHA-256 checksum을 반환한다.

        최초 접근 시 파일을 한 번 읽어 계산하고 같은 repository 객체에서는 캐시합니다.
        Manifest는 이 값을 저장하여 다른 adsorbate DB가 조용히 섞이지 않게 합니다.
        """

        if self._sha256 is None:
            self._sha256 = file_sha256(self.path)
        return self._sha256

    def get(self, adsorbate_id: int) -> Adsorbate:
        """정수 ID 하나를 조회해 독립적인 Adsorbate 복사본을 반환한다."""

        try:
            atoms, smiles, binding_indices, reaction_string = self._records[
                int(adsorbate_id)
            ]
        except KeyError as exc:
            raise KeyError(f"unknown adsorbate_id: {adsorbate_id}") from exc
        return Adsorbate(
            atoms,
            binding_indices=binding_indices,
            smiles=smiles,
            reaction_string=reaction_string,
            adsorbate_id=int(adsorbate_id),
        )

    def get_by_smiles(self, smiles: str) -> Adsorbate:
        """SMILES 완전일치로 흡착종 하나를 조회한다.

        없는 SMILES를 무작위 흡착종으로 대체하던 legacy 동작은 제거했습니다. 없거나
        중복이면 명확한 오류를 내어 사용자가 다른 구조를 계산하지 않게 합니다.
        """

        matches = [record_id for record_id, record in self._records.items() if record[1] == smiles]
        if not matches:
            raise KeyError(f"unknown adsorbate smiles: {smiles!r}")
        if len(matches) != 1:
            raise ValueError(f"SMILES is not unique in adsorbate DB: {smiles!r}")
        return self.get(matches[0])
