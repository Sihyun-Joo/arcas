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
from typing import TYPE_CHECKING

from pymatgen.io.ase import AseAtomsAdaptor

from arcas.properties import (
    FacetEnergy,
    PropertyConfig,
    WulffResult,
    build_wulff_result,
)
from arcas.properties.wulff import wulff_geometry
from arcas.storage import PropertyRepository
from arcas.structures import Bulk, make_spacegroup_analyzer

if TYPE_CHECKING:
    from arcas.plots.plot_config import SheetConfig, WulffPlotConfig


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


def _wulff_lattice(bulk: Bulk):
    """Wulff 계산과 그림이 같은 공간군·conventional 격자를 쓰도록 한 곳에서 구한다."""
    conventional = bulk.to_conventional()
    analyzer = make_spacegroup_analyzer(
        AseAtomsAdaptor.get_structure(conventional.to_atoms(copy=False)),
        config=conventional.config,
    )
    return (
        int(analyzer.get_space_group_number()),
        conventional.to_atoms(copy=False).cell.array,
    )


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
    spacegroup, conventional_cell = _wulff_lattice(bulk)
    result = build_wulff_result(
        bulk_id=bulk_id,
        spacegroup=spacegroup,
        conventional_cell=conventional_cell,
        facets=facets,
        config=analysis.wulff,
    )

    row = dict(result.to_dict())
    row["method_id"] = method_id
    property_repository.write_stage("bulk_wulff", part_name, [row])
    return WulffRunResult(bulk_id, result, len(facets), missing)



def run_wulff_figure(
    bulk: Bulk,
    *,
    property_repository: PropertyRepository,
    output_directory,
    stem: str = "wulff",
    property_config: PropertyConfig | None = None,
    plot_config: WulffPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
):
    """저장된 γ로 한 Bulk의 Wulff 입자 그림을 저장한다.

    입력값
    ------
    bulk, property_repository, property_config
        :func:`run_wulff`와 같다. 같은 대표 termination 규칙과 격자 변환을 쓴다.
    output_directory, stem
        그림을 저장할 위치와 파일 이름 앞부분.
    plot_config, sheet_config
        시점·원근·조명·그림자·색과 공통 sheet 설정. ``None``이면 기본 YAML.

    반환값
    ------
    :func:`arcas.plots.sheet.save_sheet`가 쓴 파일 경로 mapping.

    오류
    ----
    저장된 γ가 없거나 Wulff를 만들 수 없는 입력(γ ≤ 0 등)이면 ``ValueError``. 그림 파일이
    이미 있으면 ``FileExistsError``.
    """
    # 그림 의존성(matplotlib)은 선택 사항이므로, Wulff 계산만 하는 환경에서도 이 모듈을
    # import할 수 있게 그림 함수 안에서만 불러온다.
    from arcas.plots.plot_config import WulffPlotConfig
    from arcas.plots.sheet import save_sheet
    from arcas.plots.wulff import plot_wulff

    bulk.require_persistent_identity()
    bulk_id = str(bulk.bulk_id)
    facets = collect_facet_energies(property_repository, bulk_id)
    if not facets:
        raise ValueError(f"no stored gamma for bulk {bulk_id!r}")
    analysis = property_config or PropertyConfig.from_yaml()
    plot_config = plot_config or WulffPlotConfig.from_yaml()
    spacegroup, conventional_cell = _wulff_lattice(bulk)
    geometry = wulff_geometry(
        spacegroup=spacegroup,
        conventional_cell=conventional_cell,
        facets=facets,
        config=analysis.wulff,
    )
    sheet = plot_wulff(geometry, config=plot_config, sheet_config=sheet_config)
    return save_sheet(
        sheet,
        output_directory,
        stem,
        provenance={
            "workflow": "arcas.workflows.wulff_run.run_wulff_figure",
            "bulk_id": bulk_id,
            "spacegroup": spacegroup,
            "surface_ids": sorted({facet.surface_id for facet in facets}),
            "wulff_plot_config": plot_config.to_dict(),
        },
    )

