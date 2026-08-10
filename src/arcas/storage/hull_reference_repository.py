"""convex hull 구성에 쓸 기준 상(相) 데이터셋을 읽고 화학계별로 색인한다.

무엇을 담고 있나
--------------
``assets/databases/bulk/hull_reference_lemat.parquet``은 LeMat-Bulk의 199만 개 bulk에 대해
조성과 **PBE(+U) DFT** 에너지를 담은 표다. 각 행에는 그 데이터셋 안에서 self-consistent하게
계산된 ``e_above_hull_eVA``도 함께 있다.

```text
immutable_id        LeMat immutable_id (= ARCAS bulk_id)
composition         "SrSb4" 처럼 읽을 수 있는 조성
elements            ["Sb", "Sr"]
energy_per_atom_eV  LeMat DFT 에너지
e_above_hull_eVA    LeMat 자체 데이터로 계산한 EAH (참고/검증용)
hull_system         "Sb-Sr" 처럼 정렬된 원소 집합
```

왜 ``hull_system`` 색인이 필요한가
--------------------------------
A-B-C 삼원계의 hull을 만들려면 그 **부분계 전부**의 상이 필요하다.

```text
{A}, {B}, {C}, {A,B}, {A,C}, {B,C}, {A,B,C}
```

199만 행을 매번 훑지 않도록 ``hull_system`` → 행 목록으로 한 번만 색인해 둔다. 조회는
부분계 이름을 만들어 dictionary를 찾는 것으로 끝난다.

눈금 주의
--------
이 표의 에너지는 **DFT** 값이다. 새 구조를 SevenNet으로 계산해 이 hull 위에 올릴 때는 PBE를
학습한 ``mpa`` modal(= ARCAS ``pbe`` method)을 써야 한다. RPBE를 학습한 ``oc20`` modal을 쓰면
눈금이 어긋난다. 실측(250개 bulk)에서 ``E_mpa/atom - E_DFT/atom``은 평균 +0.0012 eV/atom,
표준편차 0.0106 eV/atom이었고, 이 산포가 EAH 불확실성의 하한이다.
"""

from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pyarrow.parquet as pq

#: 표에서 반드시 읽어야 하는 컬럼. 나머지 property 컬럼은 hull 계산에 쓰지 않는다.
REQUIRED_COLUMNS = (
    "immutable_id",
    "elements",
    "composition",
    "energy_per_atom_eV",
    "e_above_hull_eVA",
    "hull_system",
)


def default_hull_reference_path() -> Path:
    """패키지 기본 hull reference 파일 경로를 반환한다.

    ``ARCAS_HULL_REFERENCE`` 환경변수가 있으면 그 경로를 우선한다.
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
        / "hull_reference_lemat.parquet"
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


class HullReferenceRepository:
    """hull reference Parquet를 한 번 읽어 화학계별로 조회한다.

    입력값
    ------
    path
        Parquet 경로. ``None``이면 패키지 기본 경로를 쓴다.

    주의
    ----
    199만 행을 메모리에 올리므로 **실행 시작 시 한 번만** 만들어 재사용한다. 계산마다 새로
      만들지 않는다.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_hull_reference_path()
        if not self.path.is_file():
            raise FileNotFoundError(
                f"hull reference dataset was not found: {self.path}. "
                "Set ARCAS_HULL_REFERENCE or place the file under assets/."
            )
        table = pq.read_table(self.path, columns=list(REQUIRED_COLUMNS))
        index: dict[str, list[HullReferenceEntry]] = collections.defaultdict(list)
        by_id: dict[str, HullReferenceEntry] = {}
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
            index[str(row["hull_system"])].append(entry)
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
