"""convex hull 구성에 쓸 기준 상(相) 데이터셋을 읽고 화학계별로 색인한다.

무엇을 담고 있나
--------------
기준 상 데이터셋은 LeMat-Bulk 유래 bulk의 조성과 **PBE(+U) DFT** 에너지 표다. 두 가지 입력
형식을 읽으며, 둘 다 같은 :class:`HullReferenceEntry` 색인이 된다.

```text
[A] reference 폴더 (기본값, 2026-11-02부터)
    reference.csv     id, formula, system, natoms, energy, epa, functional, compatibility
    provenance.json   reference_id, counts, filter, energy_policy …
    예: assets/databases/bulk/hull_reference_lemat/ → 515만 행, reference_id
        "lemat_pbe17_filtered_20261026" (max force > 0.05 eV/Å, OQMD Bi 제외. envelope 없음)

[B] parquet 파일 (legacy)
    immutable_id, composition, elements, energy_per_atom_eV, e_above_hull_eVA, hull_system
    예: hull_reference_lemat.parquet → 199만 행 (OC20 envelope로 거른 표. 2026-11-02 이상 확인)
```

열 대응 (CSV → entry): ``id``→``entry_id``, ``formula``→``composition``, ``system``→색인 키이자
``elements``(``"Sb-Sr".split("-")``), ``epa``→``energy_per_atom_eV``. CSV에는 ``e_above_hull`` 열이
없으므로 ``e_above_hull_eVA``는 ``None``이다(workflow는 참고값으로만 쓰며 ``None``을 허용한다).
``energy``·``natoms``는 읽지 않는다(실측상 ``epa == energy / natoms``, 차이 0.0).

왜 ``hull_system`` 색인이 필요한가
--------------------------------
A-B-C 삼원계의 hull을 만들려면 그 **부분계 전부**의 상이 필요하다.

```text
{A}, {B}, {C}, {A,B}, {A,C}, {B,C}, {A,B,C}
```

수백만 행을 매번 훑지 않도록 ``hull_system`` → 행 목록으로 한 번만 색인해 둔다. 조회는
부분계 이름을 만들어 dictionary를 찾는 것으로 끝난다.

왜 ``reference_id``를 남기나
-------------------------
결과 part의 ``hull_reference_id`` 열은 "어느 기준 상 표로 hull을 만들었는가"다. parquet은
파일 이름, 폴더는 ``provenance.json``의 ``reference_id``를 쓴다. 두 표의 행 수와 필터가 다르므로
같은 bulk의 EAH가 달라질 수 있고, 이 열로 구분한다.

눈금 주의
--------
이 표의 에너지는 **DFT** 값이다. 새 구조를 SevenNet으로 계산해 이 hull 위에 올릴 때는 PBE를
학습한 ``mpa`` modal(= ARCAS ``mpa`` method)을 써야 한다. RPBE를 학습한 ``oc20`` modal을 쓰면
눈금이 어긋난다. 실측(250개 bulk)에서 ``E_mpa/atom - E_DFT/atom``은 평균 +0.0012 eV/atom,
표준편차 0.0106 eV/atom이었고, 이 산포가 EAH 불확실성의 하한이다.
"""

from __future__ import annotations

import collections
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq

#: parquet(legacy) 형식에서 반드시 읽어야 하는 컬럼. 나머지 property 컬럼은 hull 계산에 쓰지 않는다.
PARQUET_COLUMNS = (
    "immutable_id",
    "elements",
    "composition",
    "energy_per_atom_eV",
    "e_above_hull_eVA",
    "hull_system",
)

#: reference 폴더의 ``reference.csv``에서 읽는 컬럼. ``functional``·``compatibility``는 읽을 때
#: 검사만 하고 entry에는 담지 않는다.
CSV_COLUMNS = ("id", "formula", "system", "epa", "functional", "compatibility")

#: reference 폴더 안의 파일 이름.
REFERENCE_CSV_NAME = "reference.csv"
PROVENANCE_NAME = "provenance.json"


def default_hull_reference_path() -> Path:
    """패키지 기본 hull reference 경로(reference 폴더)를 반환한다.

    ``ARCAS_HULL_REFERENCE`` 환경변수가 있으면 그 경로를 우선한다. parquet 파일 경로를 주면
    legacy 형식으로 읽는다.
    """

    import os

    configured = os.environ.get("ARCAS_HULL_REFERENCE")
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "databases"
        / "bulk"
        / "hull_reference_lemat"
    )


def hull_system_name(elements: Iterable[str]) -> str:
    """원소 목록을 ``"Ir-Os-Y"`` 형태의 정렬된 화학계 이름으로 만든다."""

    unique = sorted({str(symbol) for symbol in elements})
    if not unique:
        raise ValueError("a hull system needs at least one element")
    return "-".join(unique)


def subsystem_names(elements: Iterable[str]) -> tuple[str, ...]:
    """주어진 화학계의 모든 부분계 이름을 반환한다.

    입력값
    ------
    elements
        예: ``["Ir", "Os", "Y"]``

    반환값
    ------
    ``("Ir", "Os", "Y", "Ir-Os", "Ir-Y", "Os-Y", "Ir-Os-Y")`` 처럼 크기가 작은 것부터 정렬된
    부분계 이름 튜플. convex hull은 이 전부를 필요로 한다.
    """

    unique = sorted({str(symbol) for symbol in elements})
    if not unique:
        raise ValueError("a hull system needs at least one element")
    names: list[str] = []
    for size in range(1, len(unique) + 1):
        for combination in itertools.combinations(unique, size):
            names.append("-".join(combination))
    return tuple(names)


@dataclass(frozen=True, slots=True)
class HullReferenceEntry:
    """hull을 이루는 기준 상 하나."""

    entry_id: str
    composition: str
    elements: tuple[str, ...]
    energy_per_atom_eV: float
    e_above_hull_eVA: float | None


def _read_parquet_entries(path: Path) -> Iterator[tuple[str, HullReferenceEntry]]:
    """legacy parquet에서 ``(hull_system, entry)``를 차례로 낸다.

    에너지가 null인 행은 건너뛴다. 열 목록·변환은 CSV 지원 이전 코드와 같다.
    """

    table = pq.read_table(path, columns=list(PARQUET_COLUMNS))
    for row in table.to_pylist():
        energy = row["energy_per_atom_eV"]
        if energy is None:
            continue
        entry = HullReferenceEntry(
            entry_id=str(row["immutable_id"]),
            composition=str(row["composition"]),
            elements=tuple(str(symbol) for symbol in row["elements"]),
            energy_per_atom_eV=float(energy),
            e_above_hull_eVA=(
                None
                if row["e_above_hull_eVA"] is None
                else float(row["e_above_hull_eVA"])
            ),
        )
        yield str(row["hull_system"]), entry


def _single_distinct_value(column: pa.ChunkedArray, name: str) -> object:
    """열의 값이 한 종류인지 확인하고 그 값을 돌려준다. 아니면 ``ValueError``."""

    distinct = pc.unique(column).to_pylist()
    if len(distinct) != 1:
        raise ValueError(
            f"hull reference column {name!r} must hold a single value, found {distinct!r}"
        )
    return distinct[0]


def _read_csv_entries(directory: Path) -> Iterator[tuple[str, HullReferenceEntry]]:
    """reference 폴더의 ``reference.csv``에서 ``(hull_system, entry)``를 차례로 낸다.

    읽을 때 검사하는 것 (storage는 값의 물리적 타당성은 판단하지 않는다):

    - ``functional``이 한 종류다. 실제 파일은 따옴표가 포함된 문자열(``"pbe"``)이라 값 자체는
      쓰지 않고 종류 수만 본다. 어떤 functional이 맞는지는 workflow(``HULL_REFERENCE_FUNCTIONAL``)가
      판단한다.
    - ``compatibility``가 모두 true다. pyarrow가 bool로 읽든 문자열로 읽든 같은 뜻으로 다룬다.
    """

    csv_path = directory / REFERENCE_CSV_NAME
    table = pyarrow.csv.read_csv(
        csv_path,
        convert_options=pyarrow.csv.ConvertOptions(include_columns=list(CSV_COLUMNS)),
    )
    _single_distinct_value(table["functional"], "functional")
    compatibility = _single_distinct_value(table["compatibility"], "compatibility")
    if compatibility is not True and str(compatibility).strip().lower() != "true":
        raise ValueError(
            f"hull reference {csv_path} contains rows with compatibility={compatibility!r}"
        )
    for row in table.select(["id", "formula", "system", "epa"]).to_pylist():
        system = str(row["system"])
        entry = HullReferenceEntry(
            entry_id=str(row["id"]),
            composition=str(row["formula"]),
            elements=tuple(system.split("-")),
            energy_per_atom_eV=float(row["epa"]),
            e_above_hull_eVA=None,
        )
        yield system, entry


def _provenance_reference_id(directory: Path) -> str:
    """``provenance.json``의 ``reference_id``를 읽는다. 없으면 오류다."""

    provenance_path = directory / PROVENANCE_NAME
    document = json.loads(provenance_path.read_text(encoding="utf-8"))
    reference_id = document.get("reference_id") if isinstance(document, dict) else None
    if not reference_id:
        raise ValueError(f"{provenance_path} has no 'reference_id'")
    return str(reference_id)


class HullReferenceRepository:
    """hull reference를 한 번 읽어 화학계별로 조회한다.

    입력값
    ------
    path
        reference 폴더(``reference.csv`` + ``provenance.json``) 또는 legacy parquet 파일 경로.
        ``None``이면 패키지 기본 경로(폴더)를 쓴다. 형식은 경로로 판정한다: 폴더면 CSV,
        ``.parquet`` 파일이면 parquet, 그 밖은 오류.

    속성
    ----
    reference_id
        결과에 남길 식별자. 폴더는 ``provenance.json``의 ``reference_id``, parquet은 파일 이름.

    주의
    ----
    수백만 행을 메모리에 올리므로 **실행 시작 시 한 번만** 만들어 재사용한다. 계산마다 새로
    만들지 않는다.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_hull_reference_path()
        if self.path.is_dir():
            for name in (REFERENCE_CSV_NAME, PROVENANCE_NAME):
                if not (self.path / name).is_file():
                    raise FileNotFoundError(
                        f"hull reference directory {self.path} has no {name}"
                    )
            self.reference_id = _provenance_reference_id(self.path)
            rows = _read_csv_entries(self.path)
        elif self.path.is_file():
            if self.path.suffix != ".parquet":
                raise ValueError(
                    "hull reference must be a parquet file or a directory with "
                    f"{REFERENCE_CSV_NAME} and {PROVENANCE_NAME}: {self.path}"
                )
            self.reference_id = self.path.name
            rows = _read_parquet_entries(self.path)
        else:
            raise FileNotFoundError(
                f"hull reference dataset was not found: {self.path}. "
                "Set ARCAS_HULL_REFERENCE or place the file under assets/."
            )
        index: dict[str, list[HullReferenceEntry]] = collections.defaultdict(list)
        by_id: dict[str, HullReferenceEntry] = {}
        for hull_system, entry in rows:
            index[hull_system].append(entry)
            by_id[entry.entry_id] = entry
        self._index: Mapping[str, tuple[HullReferenceEntry, ...]] = {
            name: tuple(items) for name, items in index.items()
        }
        self._by_id = by_id

    def __len__(self) -> int:
        return len(self._by_id)

    @property
    def hull_systems(self) -> int:
        """색인된 서로 다른 화학계 수를 반환한다."""

        return len(self._index)

    def get(self, entry_id: str) -> HullReferenceEntry | None:
        """``bulk_id``로 기준 상 하나를 조회한다. 없으면 ``None``이다."""

        return self._by_id.get(str(entry_id))

    def entries_for_elements(
        self,
        elements: Sequence[str],
    ) -> tuple[HullReferenceEntry, ...]:
        """주어진 화학계의 hull을 만드는 데 필요한 모든 부분계 상을 반환한다.

        입력값
        ------
        elements
            예: ``["Ir", "Os", "Y"]``

        반환값
        ------
        ``entry_id`` 사전순으로 정렬한 :class:`HullReferenceEntry` 튜플. 정렬해 두면 같은
        입력에 항상 같은 hull이 만들어진다.
        """

        collected: list[HullReferenceEntry] = []
        for name in subsystem_names(elements):
            collected.extend(self._index.get(name, ()))
        return tuple(sorted(collected, key=lambda item: item.entry_id))

    def missing_elemental_references(
        self,
        elements: Sequence[str],
    ) -> tuple[str, ...]:
        """단원소 기준 상이 없는 원소를 반환한다.

        convex hull은 각 원소의 단원소 상이 있어야 정의된다. 비어 있지 않은 결과가 나오면
        그 화학계의 EAH는 계산할 수 없다.
        """

        return tuple(
            symbol
            for symbol in sorted({str(value) for value in elements})
            if not self._index.get(symbol)
        )
