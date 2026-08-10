"""Bulk 하나를 받아 가능한 모든 Miller × termination의 γ를 계산한다.

legacy ``gamma_all.parquet``을 만드는 과정을 그대로 workflow로 옮긴 것이다.

```text
Bulk
 → 대칭적으로 서로 다른 Miller 열거          (structures.millers)
 → Miller마다 OrientedBulk                   (Bulk.orient)
 → OrientedBulk마다 모든 termination         (structures.terminations)
 → termination마다 gamma Slab                (PrimitivePlane.build_slab, c_z 기준)
 → Bulk 1회 + Slab 전부 energy 계산          (simulations)
 → γ 계산                                    (analysis.gamma)
 → surface_energy stage 저장                 (storage.properties)
 → 같은 Miller 안에서 순위 매김               → surface_ranking stage 저장
```

relaxation 여부는 선택이다
------------------------
```text
relax=False (기본)  →  single_point_without_forces   relaxation 없음 → force 불필요
relax=True          →  relaxation                    ASE BFGS, cell 고정
```

``relax=False``가 legacy gamma production과 같은 빠른 경로다. ``relax=True``로 얻은 γ는
relaxed surface energy라 물리적 의미가 다르므로 두 결과를 같은 property part에 섞지 않는다.

계층 규칙
--------
γ 공식은 :func:`arcas.properties.gamma.calculate_surface_energy`에만 있다. 이 모듈은 무엇을
어떤 순서로 계산할지만 정하고 물리 공식을 직접 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.properties import (
    PropertyConfig,
    SurfaceEnergy,
    calculate_surface_energy,
    representative_order_key,
)
from arcas.calculations import (
    CalculationExecutor,
    RelaxationResult,
    SinglePointResult,
)
from arcas.storage import CalculationRunRepository, PropertyRepository
from arcas.structures import (
    Bulk,
    Slab,
    SlabPurpose,
    StructureConfig,
    enumerate_symmetrically_distinct_millers,
    miller_text,
    miller_token,
)
from arcas.structures.terminations import build_terminations


@dataclass(frozen=True, slots=True)
class GammaSurface:
    """γ를 계산할 termination 하나의 구조와 provenance."""

    surface_id: str
    bulk_id: str
    miller: tuple[int, int, int]
    t_idx: int
    shift: float
    slab: Slab


@dataclass(frozen=True, slots=True)
class SurfaceEnergyRunResult:
    """Bulk 하나에 대한 γ 계산 결과 요약."""

    bulk_id: str
    surfaces: tuple[GammaSurface, ...]
    energies: dict[str, SurfaceEnergy]
    failures: tuple[tuple[str, str], ...]

    @property
    def surface_ids(self) -> tuple[str, ...]:
        """γ가 계산된 surface_id를 정렬해 반환한다."""

        return tuple(sorted(self.energies))


def _final_energy_eV(result: SinglePointResult | RelaxationResult) -> float:
    """single-point 와 relaxation 결과에서 최종 energy 를 같은 방식으로 꺼낸다.

    ``SinglePointResult``는 ``energy_eV``, ``RelaxationResult``는 ``final_energy_eV``라는 서로
    다른 필드 이름을 쓴다. 호출부가 두 경우를 신경 쓰지 않도록 여기서 한 번만 흡수한다.
    """

    if isinstance(result, RelaxationResult):
        return float(result.final_energy_eV)
    return float(result.energy_eV)


def _relaxed_bulk(bulk: Bulk, result: RelaxationResult) -> Bulk:
    """relaxation 최종 좌표를 가진 새 Bulk를 만든다.

    입력값
    ------
    bulk
        완화 전 Bulk. 신원과 설정을 그대로 물려받는다.
    result
        그 Bulk를 완화한 결과.

    기능
    ----
    이 Slab을 잘라낼 기준 구조가 기준 에너지를 만든 구조와 **같아야** 하므로, 완화된 좌표로
    Bulk를 다시 만든다. relaxation은 cell을 고정하므로 좌표만 옮기고 cell·원자 순서는 원본을
    그대로 둔다. 부동소수 재구성으로 격자가 미세하게 흔들리는 것을 막기 위해서다.

    ``bulk_id``를 유지하므로 여기서 나온 ``surface_id``는 완화 전과 같다. relaxed γ와
    unrelaxed γ는 어차피 다른 property root/part에 저장하므로 충돌하지 않고, 같은 표면을
    두 조건에서 비교할 수 있다.

    ``standardization``도 유지한다. 이 필드는 cell을 어떻게 표준화했는지를 뜻하는데
    relaxation은 cell을 바꾸지 않기 때문이다. 완화했다는 사실은 metadata에 남긴다.

    반환값
    ------
    완화된 좌표를 가진 새 :class:`Bulk`.
    """

    atoms = bulk.to_atoms()
    atoms.set_positions(result.final_atoms.positions.copy())
    return Bulk(
        atoms,
        bulk_id=bulk.bulk_id,
        cell_type=bulk.cell_type,
        cell_type_source=bulk.cell_type_source,
        standardization=bulk.standardization,
        metadata={
            **dict(bulk.metadata),
            "bulk_relaxed": True,
            "bulk_relaxation_run_id": result.run_id,
            "bulk_relaxation_n_steps": result.n_steps,
        },
        structure_config=bulk.structure_config,
    )


def enumerate_gamma_surfaces(
    bulk: Bulk,
    *,
    property_config: PropertyConfig,
    structure_config: StructureConfig | None = None,
    millers: Sequence[tuple[int, int, int]] | None = None,
) -> tuple[tuple[GammaSurface, ...], tuple[tuple[str, str], ...]]:
    """Bulk를 가능한 모든 Miller × termination으로 잘라 gamma Slab을 만든다.

    입력값
    ------
    bulk
        ``bulk_id``가 있는 ARCAS :class:`Bulk`.
    property_config
        ``max_miller_index``와 Miller 동등성 tolerance를 읽을 설정.
    structure_config
        Slab 길이/vacuum 등을 담은 설정. ``None``이면 Bulk의 설정을 쓴다.
    millers
        직접 지정한 Miller 목록. ``None``이면 대칭적으로 서로 다른 Miller를 열거한다.

    반환값
    ------
    ``(GammaSurface 튜플, (대상, 오류 메시지) 실패 목록)``. 한 Miller의 실패가 나머지
    Miller를 막지 않는다.
    """

    bulk.require_persistent_identity()
    resolved_config = structure_config or bulk.structure_config
    candidates = (
        tuple(tuple(int(value) for value in item) for item in millers)
        if millers is not None
        else enumerate_symmetrically_distinct_millers(
            bulk,
            max_index=property_config.wulff.max_miller_index,
            equivalence_tolerance=property_config.wulff.miller_equivalence_tolerance,
        )
    )

    surfaces: list[GammaSurface] = []
    failures: list[tuple[str, str]] = []
    for miller in candidates:
        label = miller_token(miller)
        try:
            oriented = bulk.orient(miller)
            generated = build_terminations(oriented)
        except Exception as exc:
            failures.append((label, f"{type(exc).__name__}: {exc}"))
            continue
        for primitive_plane in generated.primitive_planes:
            try:
                slab = primitive_plane.build_slab(
                    SlabPurpose.GAMMA,
                    resolved_config.slab,
                    resolved_config.surface_tagging,
                )
            except Exception as exc:
                failures.append(
                    (str(primitive_plane.surface_id), f"{type(exc).__name__}: {exc}")
                )
                continue
            surfaces.append(
                GammaSurface(
                    surface_id=str(primitive_plane.surface_id),
                    bulk_id=str(bulk.bulk_id),
                    miller=tuple(int(value) for value in primitive_plane.miller),
                    t_idx=int(primitive_plane.t_idx),
                    shift=float(primitive_plane.shift),
                    slab=slab,
                )
            )
    return tuple(surfaces), tuple(failures)


def run_surface_energy(
    bulk: Bulk,
    *,
    executor: CalculationExecutor,
    property_repository: PropertyRepository,
    part_name: str,
    property_config: PropertyConfig | None = None,
    structure_config: StructureConfig | None = None,
    millers: Sequence[tuple[int, int, int]] | None = None,
    relax: bool = False,
    relax_mobility: str = "surface_only",
    bulk_case_id: str = "gamma-bulk",
    slab_case_id: str = "gamma-slab",
    run_number: int = 1,
    calculation_repository: CalculationRunRepository | None = None,
    write_ranking: bool = True,
) -> SurfaceEnergyRunResult:
    """Bulk 하나의 모든 termination γ를 계산해 property stage에 저장한다.

    입력값
    ------
    bulk
        ``bulk_id``가 있는 :class:`Bulk`.
    executor
        실행 시작 시 한 번 만든 :class:`CalculationExecutor`.
    property_repository
        γ와 순위를 저장할 :class:`PropertyRepository`.
    part_name
        새로 만들 part 이름. 같은 이름이 있으면 덮어쓰지 않고 오류를 낸다.
    property_config, structure_config
        실행 시작 시 한 번 읽은 immutable 설정.
    millers
        직접 지정한 Miller 목록. ``None``이면 전부 열거한다.
    relax
        ``False``(기본값)이면 relaxation 없이 ``single_point_without_forces``로 energy만
        계산한다. legacy gamma production과 같은 경로다. ``True``이면 Bulk와 각 gamma Slab을
        ASE BFGS로 relaxation한 뒤 그 최종 energy로 γ를 계산한다.
    relax_mobility
        ``relax=True``일 때 Slab에서 움직일 원자 정책. 기본값 ``surface_only``는 tag=1만
        움직인다. 전체를 풀려면 ``all``을 준다. Bulk에는 항상 ``all``을 사용한다.
    bulk_case_id, slab_case_id, run_number
        calculation/run ID에 들어갈 값.
    calculation_repository
        raw 계산 결과도 저장할 저장소. ``None``이면 property만 저장한다.
    write_ranking
        ``True``이면 같은 Miller 안의 최소 γ와 best termination 여부도 함께 저장한다.

    반환값
    ------
    :class:`SurfaceEnergyRunResult`. γ 계산에 실패한 대상은 ``failures``에 남는다.

    실행기 선택
    ----------
    ```text
    relax=False  →  single_point_without_forces   force 불필요, legacy gamma 경로
    relax=True   →  relaxation                    ASE BFGS, cell 고정
    ```

    force가 있는 single-point(``single_point_with_forces``)는 γ 계산에 필요하지 않으므로
    이 workflow에서 사용하지 않는다.

    relax=True 일 때의 실행 순서
    ---------------------------
    ```text
    ① Bulk relaxation                  →  기준 에너지 E_bulk 와 완화된 Bulk
    ② 완화된 Bulk 에서 Slab 을 자른다   ←  ①의 결과를 써야 한다
    ③ Slab relaxation                  →  E_slab
    ```

    ②가 ① **뒤에** 와야 하는 이유는 γ 식이 두 에너지의 차이이기 때문이다.

    ```text
    gamma = (E_slab - N_slab * E_bulk_per_atom) / (n_surfaces * area)
    ```

    Slab 을 완화 전 Bulk 에서 자르면, Slab 내부는 완화 전 원자 배치인데 빼주는 기준은 완화된
    Bulk 가 된다. 그러면 표면과 무관한 **내부 완화 에너지가 γ 에 그대로 섞인다.** 원자 수가
    많을수록 오차가 커지므로 두께에 따라 γ 가 달라지는 가짜 경향이 생긴다.

    주의
    ----
    gamma slab의 z 반복 수는 adsorption과 같은 법선 높이 ``c_z`` 기준이다(2026-08-06 변경).
    legacy ``slab_gamma_v4``의 ``|c|`` 기준과 다르므로 legacy 값과 직접 비교하지 않는다.

    Bulk relaxation 은 cell 을 고정하므로 격자는 그대로이고 원자 위치만 바뀐다. 그래도 위치가
    바뀌면 spglib 이 읽는 대칭이 달라질 수 있어 완화 전후의 Miller 열거 결과가 다를 수 있다.
    이는 오류가 아니라 완화된 구조의 실제 대칭을 따른 결과다.

    ``relax=True``로 얻은 γ는 relaxed surface energy이므로 ``relax=False`` 결과와 물리적
    의미가 다르다. 같은 property stage에 섞어 저장하지 말고 별도 root나 별도 part로 분리한다.
    """

    analysis = property_config or PropertyConfig.from_yaml()

    if relax:
        # γ 는 Slab 과 Bulk 에너지의 차이이므로 두 구조가 같은 원자 배치를 공유해야 한다.
        # 그래서 Bulk 를 **먼저** 완화하고, Slab 은 그 완화된 Bulk 에서 자른다.
        # Bulk 는 기준 에너지이므로 항상 전체 원자를 움직인다.
        bulk_result = executor.relaxation(
            bulk,
            purpose="bulk_reference",
            mobility="all",
            case_id=bulk_case_id,
            run_number=run_number,
        )
        gamma_bulk = _relaxed_bulk(bulk, bulk_result)
    else:
        gamma_bulk = bulk

    surfaces, failures = enumerate_gamma_surfaces(
        gamma_bulk,
        property_config=analysis,
        structure_config=structure_config,
        millers=millers,
    )
    if not surfaces:
        # 실패를 조용히 감추지 않고 원인을 그대로 노출한다.
        raise ValueError(
            f"no gamma surface was generated for bulk {bulk.bulk_id!r}; "
            f"failures={failures[:3]}"
        )

    if relax:
        slab_results = [
            executor.relaxation(
                surface.slab,
                purpose="gamma",
                mobility=relax_mobility,
                case_id=slab_case_id,
                run_number=run_number,
            )
            for surface in surfaces
        ]
    else:
        # legacy gamma production 과 같은 빠른 경로. relaxation 이 없으므로 force 도 불필요.
        bulk_result = executor.single_point_without_forces(
            [gamma_bulk],
            purpose="bulk_reference",
            case_ids=bulk_case_id,
            run_numbers=run_number,
        )[0]
        slab_results = executor.single_point_without_forces(
            [surface.slab for surface in surfaces],
            purpose="gamma",
            case_ids=slab_case_id,
            run_numbers=run_number,
        )

    bulk_natoms = len(gamma_bulk.to_atoms(copy=False))
    energies: dict[str, SurfaceEnergy] = {}
    rows: list[dict[str, object]] = []
    failure_list = list(failures)
    for surface, slab_result in zip(surfaces, slab_results):
        try:
            surface_energy = calculate_surface_energy(
                bulk_energy_eV=_final_energy_eV(bulk_result),
                bulk_natoms=bulk_natoms,
                slab_energy_eV=_final_energy_eV(slab_result),
                slab_atoms=surface.slab.to_atoms(copy=False),
                config=analysis.gamma,
            )
        except Exception as exc:
            failure_list.append((surface.surface_id, f"{type(exc).__name__}: {exc}"))
            continue
        energies[surface.surface_id] = surface_energy
        rows.append(
            {
                "surface_id": surface.surface_id,
                "bulk_id": surface.bulk_id,
                "miller": miller_text(surface.miller),
                "t_idx": surface.t_idx,
                "shift": surface.shift,
                "E_bulk_per_atom_eV": surface_energy.E_bulk_per_atom_eV,
                "E_slab_eV": surface_energy.E_slab_eV,
                "slab_natoms": surface_energy.slab_natoms,
                "area_A2": surface_energy.area_A2,
                "gamma": surface_energy.gamma,
                "method_id": executor.method.method_id,
                "protocol_id": slab_result.protocol_id,
                "bulk_run_id": bulk_result.run_id,
                "slab_run_id": slab_result.run_id,
            }
        )

    if not rows:
        raise ValueError(f"every gamma calculation failed for bulk {bulk.bulk_id!r}")
    property_repository.write_stage("surface_energy", part_name, rows)

    if calculation_repository is not None:
        calculation_repository.write_batch(
            part_name,
            [bulk_result, *slab_results],
            method=executor.method,
            config=executor.config,
        )

    if write_ranking:
        property_repository.write_stage(
            "surface_ranking",
            part_name,
            build_surface_ranking_rows(rows, property_config=analysis),
        )

    return SurfaceEnergyRunResult(
        bulk_id=str(bulk.bulk_id),
        surfaces=surfaces,
        energies=energies,
        failures=tuple(failure_list),
    )


def build_surface_ranking_rows(
    surface_energy_rows: Sequence[dict[str, object]],
    *,
    property_config: PropertyConfig | None = None,
) -> list[dict[str, object]]:
    """같은 (bulk, Miller) 안에서 최소 γ와 best termination 여부를 계산한다.

    입력값
    ------
    surface_energy_rows
        ``surface_energy`` stage에 쓴 것과 같은 형식의 row 목록.
    property_config
        동률 허용오차를 읽을 설정. ``None``이면 기본 YAML을 읽는다.

    반환값
    ------
    ``surface_ranking`` stage에 그대로 쓸 수 있는 row 목록.

    기능
    ----
    대표 선택 규칙은 :func:`arcas.properties.wulff.representative_order_key` **한 곳에만**
    있다. Wulff(L5)도 같은 키를 쓰므로 ``gamma_min_in_miller``와 Wulff가 그 Miller에 쓴 γ는
    언제나 같다.

    ``is_best_termination``은 **동률을 모두 True로** 둔다. γ 차이가
    ``tie_tolerance_J_m2`` 안이면 물리적으로 구분되지 않는 값이므로, 그중 하나만 골라 True로
    두면 어느 것을 골랐는지가 부동소수점 순서에 좌우된다. 정렬 키로 고른 대표는
    ``gamma_min_in_miller``를 정하는 데만 쓰고, 표시는 허용오차로 한다.

    ``gamma_min_in_miller``는 **음수도 그대로** 담는다. 실제로 계산된 값이므로 여기서
    지우지 않는다. γ<0이 있는 Bulk는 Wulff 단계에서 ``wulff_ok=False``로 걸러진다.

    주의
    ----
    이 집계는 한 Miller의 **모든** termination이 있어야 옳다. 일부만 계산한 상태로 저장하면
    나중에 termination이 추가될 때 ``is_best_termination``이 달라진다. 부분 실행에서는
    ``write_ranking=False``로 두고 전체가 모인 뒤 다시 계산하는 것이 안전하다.
    """

    tie_tolerance = (
        property_config or PropertyConfig.from_yaml()
    ).wulff.tie_tolerance_J_m2

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in surface_energy_rows:
        key = (str(row["bulk_id"]), str(row["miller"]))
        grouped.setdefault(key, []).append(row)

    def _order_key(item: dict[str, object]) -> tuple[float, int, str]:
        return representative_order_key(
            gamma=float(item["gamma"]),
            t_idx=int(item["t_idx"]),
            surface_id=str(item["surface_id"]),
        )

    output: list[dict[str, object]] = []
    for (bulk_id, miller), group in grouped.items():
        gamma_min = float(min(group, key=_order_key)["gamma"])
        for item in group:
            output.append(
                {
                    "surface_id": item["surface_id"],
                    "bulk_id": bulk_id,
                    "miller": miller,
                    "gamma_min_in_miller": gamma_min,
                    "is_best_termination": (
                        float(item["gamma"]) - gamma_min <= tie_tolerance
                    ),
                }
            )
    return output
