"""저장된 γ만 읽어 Wulff 구성을 만든다.

계층 규칙 — 이 모듈에는 ``executor``가 없다
------------------------------------------
Wulff는 계산이 아니라 **γ 결과에 대한 후속 분석**이다. 계산 계층에 의존하면 계층이
뒤집히므로 :func:`run_wulff`의 시그니처에는 :class:`CalculationExecutor`가 들어가지 않는다.
주석이나 규율이 아니라 시그니처로 강제한다.

γ가 없는 termination을 만나면 **직접 계산하러 가지 않고** 무엇이 부족한지 보고한다.
부족분은 :mod:`arcas.workflows.surface_energy_run`를 먼저 실행해서 채운다.

```text
surface_energy stage (γ)
 → Miller별 대표 termination 선택
 → Wulff 구성                       (analysis.wulff)
 → bulk_wulff stage 저장            (storage.properties)
```
"""

from __future__ import annotations

from dataclasses import dataclass

from pymatgen.io.ase import AseAtomsAdaptor

from arcas.properties import PropertyConfig, FacetEnergy, WulffResult, build_wulff_result
from arcas.storage import PropertyRepository
from arcas.structures import Bulk, make_spacegroup_analyzer


@dataclass(frozen=True, slots=True)
class WulffRunResult:
    """Wulff 한 건의 결과와 γ가 없어 빠진 대상."""

    bulk_id: str
    result: WulffResult | None
    n_facets: int
    missing_surface_ids: tuple[str, ...]


def collect_facet_energies(
    property_repository: PropertyRepository,
    bulk_id: str,
) -> tuple[FacetEnergy, ...]:
    """저장된 ``surface_energy`` stage에서 한 Bulk의 모든 termination γ를 모은다.

    입력값
    ------
    property_repository
        γ가 저장된 :class:`PropertyRepository`.
    bulk_id
        조회할 Bulk ID.

    반환값
    ------
    ``surface_id`` 사전순으로 정렬한 :class:`FacetEnergy` 튜플.
    """

    table = property_repository.read_stage("surface_energy")
    if table.num_rows == 0:
        return ()
    facets: list[FacetEnergy] = []
    for row in table.to_pylist():
        if str(row["bulk_id"]) != str(bulk_id):
            continue
        miller = tuple(
            int(value)
            for value in str(row["miller"]).strip("()").split(",")
        )
        facets.append(
            FacetEnergy(
                miller=miller,
                t_idx=int(row["t_idx"]),
                shift=float(row["shift"]),
                surface_id=str(row["surface_id"]),
                gamma=float(row["gamma"]),
            )
        )
    return tuple(sorted(facets, key=lambda item: item.surface_id))


def run_wulff(
    bulk: Bulk,
    *,
    property_repository: PropertyRepository,
    part_name: str,
    property_config: PropertyConfig | None = None,
    method_id: str | None = None,
    expected_surface_ids: tuple[str, ...] = (),
    on_missing_gamma: str = "error",
) -> WulffRunResult:
    """저장된 γ로 한 Bulk의 Wulff를 만들고 ``bulk_wulff`` stage에 저장한다.

    입력값
    ------
    bulk
        conventional cell과 space group을 읽을 :class:`Bulk`. 계산에는 쓰지 않는다.
    property_repository
        γ를 읽고 Wulff 결과를 저장할 저장소.
    part_name
        새로 만들 part 이름.
    property_config
        실행 시작 시 한 번 읽은 설정. ``None``이면 기본 YAML을 읽는다.
    method_id
        γ를 만든 계산 방법 ID. provenance로 함께 저장한다.
    expected_surface_ids
        반드시 있어야 하는 surface_id 목록. 비어 있으면 저장된 것만으로 진행한다.
    on_missing_gamma
        ``error``이면 부족할 때 중단하고, ``skip``이면 있는 것만으로 구성하며,
        ``report``이면 Wulff를 만들지 않고 부족 목록만 돌려준다.

    반환값
    ------
    :class:`WulffRunResult`.

    주의
    ----
    이 함수는 γ를 **계산하지 않는다**. 부족하면
    :func:`arcas.workflows.surface_energy_run.run_surface_energy`를 먼저 실행한다.

    Wulff를 만들 수 없는 Bulk(예: γ<0인 저차원 결정)도 ``wulff_ok=False``와
    ``fail_reason``을 담은 row를 저장한다. 실패를 저장하지 않으면 "아직 계산하지 않은
    Bulk"와 "계산했지만 Wulff가 성립하지 않는 Bulk"를 나중에 구분할 수 없다.
    """

    if on_missing_gamma not in {"error", "skip", "report"}:
        raise ValueError("on_missing_gamma must be 'error', 'skip', or 'report'")
    bulk.require_persistent_identity()
    bulk_id = str(bulk.bulk_id)

    missing = (
        property_repository.missing_gamma(expected_surface_ids)
        if expected_surface_ids
        else ()
    )
    if missing and on_missing_gamma == "error":
        raise ValueError(
            f"{bulk_id}: gamma is missing for {len(missing)} surfaces; run "
            "arcas.workflows.surface_energy_run.run_surface_energy first "
            f"(first missing: {missing[:3]})"
        )

    facets = collect_facet_energies(property_repository, bulk_id)
    if on_missing_gamma == "report":
        return WulffRunResult(bulk_id, None, len(facets), missing)
    if not facets:
        raise ValueError(f"no stored gamma for bulk {bulk_id!r}")

    analysis = property_config or PropertyConfig.from_yaml()
    conventional = bulk.to_conventional()
    analyzer = make_spacegroup_analyzer(
        AseAtomsAdaptor.get_structure(conventional.to_atoms(copy=False)),
        config=conventional.config,
    )
    result = build_wulff_result(
        bulk_id=bulk_id,
        spacegroup=int(analyzer.get_space_group_number()),
        conventional_cell=conventional.to_atoms(copy=False).cell.array,
        facets=facets,
        config=analysis.wulff,
    )

    row = dict(result.to_dict())
    row["method_id"] = method_id
    property_repository.write_stage("bulk_wulff", part_name, [row])
    return WulffRunResult(bulk_id, result, len(facets), missing)
