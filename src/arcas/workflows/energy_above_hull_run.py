"""Bulk 하나를 받아 convex hull 대비 안정성(energy above hull)을 계산한다.

```text
Bulk
 → PBE 눈금으로 total energy 계산            (simulations, mpa method = SevenNet mpa modal)
 → 그 화학계의 모든 부분계 기준 상 조회       (storage.hull_reference)
 → convex hull 구성과 EAH 계산                (analysis.stability)
 → bulk_stability stage 저장                  (storage.properties)
```

왜 ``mpa`` method 여야 하는가
---------------------------
hull reference(기본값 ``assets/databases/bulk/hull_reference_lemat/`` 폴더의 ``reference.csv``,
515만 상. legacy parquet도 읽는다)는 LeMat-Bulk의 **PBE(+U) DFT** 에너지다. hull과 평가할 구조의 에너지는 같은 이론 수준이어야 하므로, SevenNet도
PBE를 학습한 ``mpa`` modal을 써야 한다. RPBE를 학습한 ``oc20`` modal(= ``oc20``/``oc20-d3``
method)을 쓰면 hull과 눈금이 어긋나 EAH가 통째로 틀린다. 이 workflow는 method의 functional이
``pbe``(즉 ``mpa`` method)가 아니면 오류를 낸다.

정확도
-----
LeMat bulk 250개 실측(2026-08-06):

```text
E_mpa/atom - E_LeMAT-DFT/atom     평균 +0.0012 eV/atom, 표준편차 0.0106 eV/atom
```

즉 SevenNet ``mpa``는 LeMat DFT를 약 10 meV/atom 수준으로 재현하며, 이 산포가 계산된 EAH의
불확실성 하한이다. 또한 참조표만으로 hull을 재구성해 저장된 ``e_above_hull``을 20/20 오차 0으로
재현하는 것을 확인했다.

계층 규칙
--------
hull 구성과 EAH 공식은 :mod:`arcas.properties.stability`에만 있다. 이 모듈은 무엇을 어떤 순서로
계산할지만 정한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from arcas.calculations import CalculationExecutor
from arcas.properties import (
    EnergyAboveHull,
    PropertyConfig,
    calculate_energy_above_hull,
)
from arcas.storage import (
    CalculationRunRepository,
    HullReferenceRepository,
    PropertyRepository,
)
from arcas.structures import Bulk

#: hull reference와 눈금이 맞는 functional. 다른 functional은 거부한다.
HULL_REFERENCE_FUNCTIONAL = "pbe"


@dataclass(frozen=True, slots=True)
class EnergyAboveHullRunResult:
    """Bulk 하나의 EAH 계산 결과와 provenance."""

    bulk_id: str
    composition: str
    natoms: int
    energy_total_eV: float
    stability: EnergyAboveHull
    run_id: str | None
    protocol_id: str
    method_id: str
    reference_eah_eV_atom: float | None

    @property
    def e_above_hull_eV_atom(self) -> float:
        """계산된 energy above hull (eV/atom)."""

        return self.stability.e_above_hull_eV_atom


def _require_pbe_scale(executor: CalculationExecutor) -> None:
    """hull reference와 눈금이 맞는 method인지 검사한다."""

    if executor.method.functional != HULL_REFERENCE_FUNCTIONAL:
        raise ValueError(
            f"energy above hull requires a {HULL_REFERENCE_FUNCTIONAL!r} method because the "
            "hull reference is PBE(+U) DFT, but the executor uses "
            f"{executor.method.method_id!r} (functional={executor.method.functional!r}, "
            f"modal={executor.method.modal!r}). Use the 'mpa' method (SevenNet mpa modal)."
        )


def run_energy_above_hull(
    bulks: Sequence[Bulk],
    *,
    executor: CalculationExecutor,
    hull_reference: HullReferenceRepository,
    property_repository: PropertyRepository | None = None,
    part_name: str | None = None,
    property_config: PropertyConfig | None = None,
    case_id: str = "bulk-stability",
    run_number: int = 1,
    calculation_repository: CalculationRunRepository | None = None,
    relax: bool = False,
) -> tuple[list[EnergyAboveHullRunResult], list[tuple[str, str]]]:
    """Bulk 목록의 energy above hull을 계산하고 property stage에 저장한다.

    입력값
    ------
    bulks
        ``bulk_id``가 있는 :class:`Bulk` 목록.
    executor
        ``functional='pbe'``인 :class:`CalculationExecutor`(= ``mpa`` method). 다른 method는 거부한다.
    hull_reference
        실행 시작 시 한 번 만든 :class:`HullReferenceRepository`. 수백만 행을 메모리에
        올리므로 Bulk마다 새로 만들지 않는다.
    property_repository, part_name
        결과를 저장할 저장소와 part 이름. ``None``이면 저장하지 않고 결과만 돌려준다.
    property_config
        안정/준안정 문턱값을 담은 immutable 설정.
    case_id, run_number
        calculation/run ID에 들어갈 값.
    calculation_repository
        raw 계산 결과도 저장할 저장소.
    relax
        ``True``이면 Bulk를 먼저 relaxation한 뒤 그 최종 energy를 쓴다. 기본값 ``False``는
        입력 구조 그대로의 single-point다. hull reference가 **relaxed** DFT 구조의 에너지이므로,
        입력이 이미 완화된 구조가 아니면 ``True``가 필요하다.

    반환값
    ------
    ``(성공 결과 목록, (bulk_id, 오류 메시지) 실패 목록)``. 한 Bulk의 실패가 나머지를 막지
    않는다.

    오류
    ----
    executor의 functional이 ``pbe``가 아니면(즉 ``mpa`` method가 아니면) 즉시 ``ValueError``를 낸다. 계산 자체는 되지만
    hull과 눈금이 달라 결과가 조용히 틀리는 것을 막기 위해서다.
    """

    _require_pbe_scale(executor)
    if property_repository is not None and not part_name:
        raise ValueError("part_name is required when a property repository is supplied")

    analysis = property_config or PropertyConfig.from_yaml()
    targets: list[Bulk] = []
    failures: list[tuple[str, str]] = []
    for bulk in bulks:
        try:
            bulk.require_persistent_identity()
        except Exception as exc:
            failures.append(("<no bulk_id>", f"{type(exc).__name__}: {exc}"))
            continue
        targets.append(bulk)
    if not targets:
        return [], failures

    if relax:
        raw_results = [
            executor.relaxation(
                bulk,
                purpose="bulk_reference",
                mobility="all",
                case_id=case_id,
                run_number=run_number,
            )
            for bulk in targets
        ]
        energies = [float(item.final_energy_eV) for item in raw_results]
    else:
        raw_results = executor.single_point_without_forces(
            targets,
            purpose="bulk_reference",
            case_ids=case_id,
            run_numbers=run_number,
        )
        energies = [float(item.energy_eV) for item in raw_results]

    results: list[EnergyAboveHullRunResult] = []
    rows: list[dict[str, object]] = []
    for bulk, raw, energy_total in zip(targets, raw_results, energies):
        bulk_id = str(bulk.bulk_id)
        atoms = bulk.to_atoms(copy=False)
        natoms = len(atoms)
        composition = atoms.get_chemical_formula(mode="metal", empirical=False)
        elements = sorted(set(atoms.get_chemical_symbols()))

        missing = hull_reference.missing_elemental_references(elements)
        if missing:
            failures.append(
                (
                    bulk_id,
                    f"hull reference has no elemental phase for {list(missing)}; "
                    "energy above hull is undefined for this chemical system",
                )
            )
            continue

        entries = hull_reference.entries_for_elements(elements)
        try:
            stability = calculate_energy_above_hull(
                composition=composition,
                energy_per_atom_eV=energy_total / natoms,
                reference_entries=entries,
                config=analysis.stability,
            )
        except Exception as exc:
            failures.append((bulk_id, f"{type(exc).__name__}: {exc}"))
            continue

        stored = hull_reference.get(bulk_id)
        reference_eah = None if stored is None else stored.e_above_hull_eVA
        results.append(
            EnergyAboveHullRunResult(
                bulk_id=bulk_id,
                composition=composition,
                natoms=natoms,
                energy_total_eV=energy_total,
                stability=stability,
                run_id=raw.run_id,
                protocol_id=raw.protocol_id,
                method_id=executor.method.method_id,
                reference_eah_eV_atom=reference_eah,
            )
        )
        rows.append(
            {
                "bulk_id": bulk_id,
                "composition": composition,
                "natoms": natoms,
                "E_total_eV": energy_total,
                "E_per_atom_eV": stability.energy_per_atom_eV,
                "hull_energy_per_atom_eV": stability.hull_energy_per_atom_eV,
                "eah_eV_atom": stability.e_above_hull_eV_atom,
                "reference_hull_delta_eV_atom": (
                    stability.reference_hull_delta_eV_atom
                ),
                "is_new_stable_phase": stability.is_new_stable_phase,
                "is_stable": stability.is_stable,
                "is_metastable": stability.is_metastable,
                "n_reference_entries": stability.n_reference_entries,
                "hull_reference_id": str(hull_reference.reference_id),
                "method_id": executor.method.method_id,
                "protocol_id": raw.protocol_id,
                "run_id": raw.run_id,
                "reference_eah_eV_atom": reference_eah,
            }
        )

    if property_repository is not None and rows:
        property_repository.write_stage("bulk_stability", str(part_name), rows)
    if calculation_repository is not None and raw_results:
        calculation_repository.write_batch(
            str(part_name or case_id),
            raw_results,
            method=executor.method,
            config=executor.config,
        )
    return results, failures
