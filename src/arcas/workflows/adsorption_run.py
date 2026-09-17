"""Slab 하나에 흡착종을 붙여 최저 흡착에너지를 얻는 end-to-end orchestration.

legacy 계보
----------
이 workflow는 legacy production의 ``evaluate_adsorption_on_slab``
(``04_ASE_relax/adslab/adsorption_energy.py``)과 tower_relax campaign이 실제로 수행한
순서를 그대로 따른다.

```text
Slab + Adsorbate + (n_heuristic, n_random)
 → heuristic / random Delaunay site 탐색       (adsorption.sites)
 → binding-atom placement + 20도 cone 회전     (adsorption.placement)
 → SOAP dedup 으로 configuration 선별           (adsorption.sampling)
 → clean Slab 기준값 1회 계산, 전체에서 재사용   (simulations)
 → configuration마다 relaxation                 (simulations)
 → anomaly code 0-4 판정                        (adsorption.anomalies)
 → anomaly 제외 후 최저 E_ads 선택               (adsorption.results)
 → adsorption stage 저장                        (storage.properties)
```

legacy와 같은 점
---------------
- ``E_slab``은 **relaxation 없는 single-point**다. legacy가 그렇게 계산했고 기존 DB의
  ``E_ads``가 그 값으로 만들어졌다.
- ``E_slab``과 ``E_adsorbate``는 slab/adsorbate마다 한 번만 구해 모든 configuration이
  재사용한다.
- best는 anomaly code 1-4를 제외한 것 중 ``E_ads`` 최솟값이며, 후보가 없으면 anomaly 구조를
  대신 고르지 않고 ``None``이다.
- clean Slab은 ``[T,T,T]``, AdsorbateSlab은 ``[T,T,F]``인 혼합 PBC를 유지한다. paired audit에서
  이 혼합 계약의 ``E_ads`` 편향은 32개 구조 평균 약 0.049 eV였고, 기존 결과 재현을 위해
  의도적으로 보존한다. 저장 시 ``pbc_convention`` 컬럼에 사실대로 기록한다.

mobility 두 갈래
---------------
```text
adsorbate_only         tag=2 만 이동. legacy 기본값.
                       clean slab: single-point, 배치: 원본 Slab 위
surface_and_adsorbate  tag=1,2 이동.
                       clean slab: surface_only relaxation 먼저,
                       배치: relaxed slab 위
```

``surface_and_adsorbate``에서 clean slab을 먼저 완화하는 이유는 두 가지다. 첫째,
``E_ads = E_adslab - E_slab - E_ref``의 두 항이 같은 자유도로 완화되어야 표면 완화 에너지가
``E_ads``에 섞이지 않는다. 둘째, 완화되지 않은 표면에 흡착종을 올리면 첫 step에서 표면이 크게
움직여 배치 geometry가 무의미해진다.

ARCAS가 더한 것
--------------
- clean slab을 relaxation한 경우 그 최종 구조를 anomaly code 4(surface reconstruction)의
  reference로도 함께 사용한다. legacy에는 code 4 자체가 없었다.
- 모든 난수는 ``base_seed``에서 파생하며 configuration마다 provenance로 재생성할 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import yaml
from ase import Atoms, __version__ as ase_version

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig
from arcas.adsorption.anomalies import DESORPTION_RULE
from arcas.adsorption.adsorbate import Adsorbate
from arcas.storage.adsorbate_reference_repository import (
    AdsorbateReferenceEnergyRepository,
)
from arcas.adsorption import (
    AdsorptionConfig,
    AdsorptionConfigurationResult,
    SamplingStatus,
    evaluate_relaxed_adsorption_configuration,
    sample_soap_distinct_adsorbate_slabs,
    select_best_adsorption_configuration,
)
from arcas.calculations import CalculationExecutor, RelaxationResult
from arcas.storage import (
    LEGACY_MIXED_PBC,
    CalculationRunRepository,
    PropertyRepository,
)
from arcas.structures import Slab


#: 지원하는 흡착 relaxation mobility. 그 외 값은 오류로 막는다.
ADSORBATE_ONLY = "adsorbate_only"
SURFACE_AND_ADSORBATE = "surface_and_adsorbate"
SUPPORTED_ADSORPTION_MOBILITIES = (ADSORBATE_ONLY, SURFACE_AND_ADSORBATE)


@dataclass(frozen=True, slots=True)
class CleanSlabReference:
    """한 Slab에 대해 한 번만 계산해 모든 configuration이 재사용하는 값.

    mobility에 따라 내용이 달라진다.

    ``adsorbate_only`` (legacy 기본)
        ``energy_eV``는 relaxation 없는 single-point 값이고 ``placement_slab``은 입력 Slab
        그대로다. ``relaxed_atoms``는 ``None``이다.

    ``surface_and_adsorbate``
        clean Slab을 ``surface_only``로 먼저 relaxation한다. ``energy_eV``는 그 최종 energy이고
        ``placement_slab``은 **relaxed 좌표를 가진 Slab**이다. 흡착종은 이 relaxed slab 위에
        올린다. ``E_ads``의 두 항이 같은 자유도로 완화되어야 표면 완화 에너지가 ``E_ads``에
        섞이지 않는다.

    어느 경우든 ``relaxed_atoms``는 anomaly code 4(surface reconstruction)의 reference로도
    쓰인다.
    """

    slab: Slab
    energy_eV: float
    run_id: str | None
    mobility: str = ADSORBATE_ONLY
    placement_slab: Slab | None = None
    relaxed_atoms: Atoms | None = None
    relaxed_run_id: str | None = None

    @property
    def slab_for_placement(self) -> Slab:
        """흡착종을 올릴 Slab. relaxation을 했으면 relaxed 좌표를 쓴다."""

        return self.placement_slab or self.slab


@dataclass(frozen=True, slots=True)
class AdsorptionConfigurationRecord:
    """configuration 한 건의 relaxation 결과와 판정."""

    configuration_id: str
    source: str
    config_index: int
    relaxation: RelaxationResult
    evaluation: AdsorptionConfigurationResult
    soap_fallback_without_dedup: bool


@dataclass(frozen=True, slots=True)
class AdsorptionRunResult:
    """Slab 하나 + 흡착종 하나의 전체 결과."""

    surface_id: str
    adsorbate_label: str
    slab_energy_eV: float
    adsorbate_reference_energy_eV: float
    configurations: tuple[AdsorptionConfigurationRecord, ...]
    best: AdsorptionConfigurationResult | None
    n_heuristic_candidates: int
    n_random_candidates: int
    failures: tuple[tuple[str, str], ...]
    # 같은 relaxation 설정이라도 anomaly 배율이 다르면 best가 달라지므로 별도로 보존한다.
    anomaly_config: AdsorptionAnomalyConfig | None = None

    @property
    def n_anomalous(self) -> int:
        """anomaly code 1-4로 제외된 configuration 수를 반환한다."""

        return sum(1 for item in self.configurations if item.evaluation.is_anomalous)

    @property
    def best_energy_eV(self) -> float | None:
        """정상 configuration 중 최저 ``E_ads``. 없으면 ``None``이다."""

        return None if self.best is None else self.best.adsorption_energy_eV


def _relaxed_copy(slab: Slab, relaxed_atoms: Atoms) -> Slab:
    """relaxed 좌표를 가진 새 Slab을 만든다. tag, cell, provenance는 그대로 보존한다."""

    atoms = slab.to_atoms()
    atoms.set_positions(relaxed_atoms.positions.copy())
    return Slab(
        atoms,
        purpose=slab.purpose,
        surface_id=slab.surface_id,
        parent_structure_id=slab.parent_structure_id,
        repeat=slab.repeat,
        vacuum_A=slab.vacuum_A,
        metadata={**dict(slab.metadata), "clean_slab_relaxed": True},
        structure_config=slab.structure_config,
    )


def prepare_clean_slab_reference(
    slab: Slab,
    *,
    executor: CalculationExecutor,
    mobility: str = ADSORBATE_ONLY,
    case_id: str = "adsorption-clean",
    run_number: int = 1,
    relaxed_case_id: str = "adsorption-clean-relaxed",
    clean_slab_relax_mobility: str = "surface_only",
) -> CleanSlabReference:
    """clean Slab의 기준 에너지를 한 번만 구해 모든 configuration이 쓰도록 만든다.

    입력값
    ------
    slab
        흡착종을 붙이기 전의 adsorption Slab.
    executor
        실행 시작 시 한 번 만든 :class:`CalculationExecutor`.
    mobility
        이후 흡착 relaxation에서 움직일 원자 정책. ``adsorbate_only`` 또는
        ``surface_and_adsorbate``. 이 값이 clean slab을 어떻게 준비할지 결정한다.
    case_id, run_number
        single-point calculation/run ID에 들어갈 값.
    relaxed_case_id
        clean slab relaxation 결과의 case ID.
    clean_slab_relax_mobility
        ``surface_and_adsorbate``일 때 clean slab에서 움직일 원자 정책. 흡착종이 없으므로
        기본값은 ``surface_only``다.

    기능
    ----
    ```text
    adsorbate_only          single-point 1회.        placement_slab = 입력 Slab
    surface_and_adsorbate   surface_only relaxation. placement_slab = relaxed Slab
    ```

    ``surface_and_adsorbate``에서 clean slab을 먼저 완화하는 이유는 두 가지다. 첫째,
    ``E_ads = E_adslab - E_slab - E_ref``의 두 항이 같은 자유도로 완화되어야 표면 완화
    에너지가 ``E_ads``에 섞이지 않는다. 둘째, 흡착종을 완화되지 않은 표면에 올리면 첫 step에서
    표면이 크게 움직여 배치 geometry가 무의미해진다.

    반환값
    ------
    :class:`CleanSlabReference`.
    """

    if mobility not in SUPPORTED_ADSORPTION_MOBILITIES:
        raise ValueError(
            f"mobility must be one of {SUPPORTED_ADSORPTION_MOBILITIES}, got {mobility!r}"
        )

    if mobility == ADSORBATE_ONLY:
        # legacy 경로. 표면을 움직이지 않으므로 relaxation 없이 single-point 로 충분하다.
        single_point = executor.single_point_without_forces(
            [slab],
            purpose="adsorption",
            case_ids=case_id,
            run_numbers=run_number,
        )[0]
        return CleanSlabReference(
            slab=slab,
            energy_eV=float(single_point.energy_eV),
            run_id=single_point.run_id,
            mobility=mobility,
            placement_slab=None,
            relaxed_atoms=None,
            relaxed_run_id=None,
        )

    relaxed = executor.relaxation(
        slab,
        purpose="adsorption",
        mobility=clean_slab_relax_mobility,
        case_id=relaxed_case_id,
        run_number=run_number,
    )
    return CleanSlabReference(
        slab=slab,
        energy_eV=float(relaxed.final_energy_eV),
        run_id=relaxed.run_id,
        mobility=mobility,
        placement_slab=_relaxed_copy(slab, relaxed.final_atoms),
        relaxed_atoms=relaxed.final_atoms,
        relaxed_run_id=relaxed.run_id,
    )


def run_adsorption(
    slab: Slab,
    adsorbate: Adsorbate,
    *,
    executor: CalculationExecutor,
    n_heuristic: int,
    n_random: int,
    base_seed: int,
    adsorbate_label: str,
    clean_slab: CleanSlabReference | None = None,
    adsorption_config: AdsorptionConfig | None = None,
    reference_repository: AdsorbateReferenceEnergyRepository | None = None,
    case_id_prefix: str | None = None,
    run_number: int = 1,
    mobility: str = "adsorbate_only",
    require_converged: bool = False,
    calculation_repository: CalculationRunRepository | None = None,
    part_name: str | None = None,
) -> AdsorptionRunResult:
    """Slab 하나 + 흡착종 하나의 흡착에너지를 end-to-end로 계산한다.

    입력값
    ------
    slab
        surface tag(0/1)가 이미 붙은 adsorption Slab.
    adsorbate
        붙일 :class:`Adsorbate`.
    executor
        실행 시작 시 한 번 만든 :class:`CalculationExecutor`.
    n_heuristic, n_random
        SOAP dedup 후 남길 heuristic/random configuration 목표 개수.
    base_seed
        모든 난수의 뿌리. configuration마다 child seed가 파생된다.
    adsorbate_label
        ``H``/``O``/``OH``/``OOH``처럼 property 컬럼과 case ID에 쓸 짧은 이름.
    clean_slab
        미리 계산해 둔 :class:`CleanSlabReference`. ``None``이면 여기서 한 번 계산한다.
        같은 Slab에 흡착종을 여러 개 붙일 때는 밖에서 한 번 만들어 재사용한다.
    adsorption_config
        실행 시작 시 한 번 읽은 immutable 설정.
    reference_repository
        흡착종 기준 에너지 저장소. ``None``이면 기본 lookup을 읽는다.
    case_id_prefix
        case ID 앞부분. ``None``이면 ``adsorbate_label``을 쓴다.
    run_number
        모든 calculation의 run 번호. 중앙 registry가 미리 할당한다.
    mobility
        흡착 relaxation에서 움직일 원자 정책.

        ```text
        adsorbate_only         tag=2 만 움직인다. legacy 기본값.
                               clean slab 은 single-point, 배치는 원본 Slab 위에 한다.
        surface_and_adsorbate  tag=1,2 를 함께 움직인다.
                               clean slab 을 surface_only 로 먼저 relaxation 하고,
                               흡착종은 그 relaxed slab 위에 올린다.
        ```
    require_converged
        ``True``이면 max-step 미수렴 configuration을 best 후보에서 제외한다. legacy와
        사용자의 현재 정책은 ``False``다.
    calculation_repository, part_name
        raw relaxation 결과를 저장할 저장소와 part 이름.

    반환값
    ------
    :class:`AdsorptionRunResult`. 실패한 configuration은 조용히 사라지지 않고
    ``failures``에 남는다.

    오류
    ----
    ``adsorbate_reference_set_id``가 요구하는 원소가 없으면 다른 값으로 대체하지 않고
    ``ValueError``가 발생한다.
    """

    if slab.surface_id is None:
        raise ValueError("Slab must have a surface_id to record adsorption properties")
    if calculation_repository is not None and not part_name:
        raise ValueError("part_name is required when a repository is supplied")

    if mobility not in SUPPORTED_ADSORPTION_MOBILITIES:
        raise ValueError(
            f"mobility must be one of {SUPPORTED_ADSORPTION_MOBILITIES}, got {mobility!r}"
        )

    config = adsorption_config or AdsorptionConfig.from_yaml()
    if config.anomalies is None:
        raise ValueError(
            "archival snapshot has no anomaly settings; supply explicit settings for evaluation"
        )
    config.anomalies.require_contact_multiplier()
    references = reference_repository or AdsorbateReferenceEnergyRepository()
    reference = references.get_for_method(executor.method, adsorbate)
    prefix = case_id_prefix or adsorbate_label

    resolved_clean = clean_slab or prepare_clean_slab_reference(
        slab,
        executor=executor,
        mobility=mobility,
        run_number=run_number,
    )
    if resolved_clean.mobility != mobility:
        raise ValueError(
            "the supplied CleanSlabReference was prepared for mobility "
            f"{resolved_clean.mobility!r} but this run requests {mobility!r}; "
            "prepare one reference per mobility policy"
        )

    # surface_and_adsorbate 에서는 relaxed slab 위에 흡착종을 올린다.
    placement_slab = resolved_clean.slab_for_placement

    selection = sample_soap_distinct_adsorbate_slabs(
        placement_slab,
        adsorbate,
        n_heuristic=n_heuristic,
        n_random=n_random,
        base_seed=base_seed,
        config=config,
    )

    records: list[AdsorptionConfigurationRecord] = []
    relaxations: list[RelaxationResult] = []
    failures: list[tuple[str, str]] = [
        (
            str(item.configuration_id or item.site_id),
            f"{item.failure_type}: {item.failure_message}",
        )
        for item in selection.configurations
        if item.status is not SamplingStatus.SUCCESS
    ]

    successes = [
        item
        for item in selection.configurations
        if item.status is SamplingStatus.SUCCESS and item.adsorbate_slab is not None
    ]
    for index, item in enumerate(successes):
        configuration_id = str(item.configuration_id)
        case_id = f"{prefix}-{item.selection_method}-{index:02d}"
        try:
            relaxed = executor.relaxation(
                item.adsorbate_slab,
                purpose="adsorption",
                mobility=mobility,
                case_id=case_id,
                run_number=run_number,
            )
            evaluation = evaluate_relaxed_adsorption_configuration(
                configuration_id,
                item.adsorbate_slab.to_atoms(copy=False),
                relaxed.final_atoms,
                adslab_energy_eV=relaxed.final_energy_eV,
                slab_energy_eV=resolved_clean.energy_eV,
                adsorbate_reference_energy_eV=reference.total_energy_eV,
                converged=bool(relaxed.converged),
                reference_slab_atoms=resolved_clean.relaxed_atoms,
                anomaly_config=config.anomalies,
            )
        except Exception as exc:  # 한 configuration 실패가 나머지를 막지 않게 기록한다.
            failures.append((configuration_id, f"{type(exc).__name__}: {exc}"))
            continue
        relaxations.append(relaxed)
        records.append(
            AdsorptionConfigurationRecord(
                configuration_id=configuration_id,
                source=item.selection_method,
                config_index=index,
                relaxation=relaxed,
                evaluation=evaluation,
                soap_fallback_without_dedup=bool(item.soap_fallback_without_dedup),
            )
        )

    best = select_best_adsorption_configuration(
        [item.evaluation for item in records],
        require_converged=require_converged,
    )

    if calculation_repository is not None and relaxations:
        calculation_repository.write_batch(
            str(part_name),
            relaxations,
            method=executor.method,
            config=executor.config,
        )

    return AdsorptionRunResult(
        surface_id=str(slab.surface_id),
        adsorbate_label=adsorbate_label,
        slab_energy_eV=resolved_clean.energy_eV,
        adsorbate_reference_energy_eV=float(reference.total_energy_eV),
        configurations=tuple(records),
        best=best,
        n_heuristic_candidates=int(selection.n_heuristic_candidates),
        n_random_candidates=int(selection.n_random_candidates),
        failures=tuple(failures),
        anomaly_config=config.anomalies,
    )


def build_adsorption_rows(
    result: AdsorptionRunResult,
    *,
    bulk_id: str,
    miller: str,
    adsorbate: Adsorbate,
    method_id: str,
    adsorbate_reference_set_id: str,
    pbc_convention: str = LEGACY_MIXED_PBC,
) -> list[dict[str, object]]:
    """:class:`AdsorptionRunResult`를 ``adsorption`` stage의 long row로 바꾼다.

    한 configuration이 한 row다. legacy처럼 흡착종마다 컬럼을 늘리지 않으므로 흡착종이
    추가돼도 저장 schema가 바뀌지 않는다. legacy 형태가 필요하면
    :meth:`arcas.storage.PropertyRepository.build_adsorption_table`로 wide 변환한다.
    """

    best_id = None if result.best is None else result.best.configuration_id
    rows: list[dict[str, object]] = []
    for record in result.configurations:
        evaluation = record.evaluation
        rows.append(
            {
                "surface_id": result.surface_id,
                "bulk_id": bulk_id,
                "miller": miller,
                "adsorbate_id": result.adsorbate_label,
                "adsorbate_smiles": adsorbate.smiles,
                "configuration_id": record.configuration_id,
                "source": record.source,
                "config_index": record.config_index,
                "E_adslab_eV": float(record.relaxation.final_energy_eV),
                "E_slab_eV": result.slab_energy_eV,
                "E_adsorbate_ref_eV": result.adsorbate_reference_energy_eV,
                "E_ads_eV": float(evaluation.adsorption_energy_eV),
                "converged": bool(evaluation.converged),
                "primary_anomaly_code": int(evaluation.anomaly.primary_code),
                "detected_anomaly_codes": [
                    int(code) for code in evaluation.anomaly.detected_codes
                ],
                "is_best": record.configuration_id == best_id,
                "soap_fallback_without_dedup": record.soap_fallback_without_dedup,
                "method_id": method_id,
                "protocol_id": record.relaxation.protocol_id,
                "run_id": record.relaxation.run_id,
                "adsorbate_reference_set_id": adsorbate_reference_set_id,
                "pbc_convention": pbc_convention,
            }
        )
    return rows


def store_adsorption_results(
    results: Sequence[AdsorptionRunResult],
    *,
    property_repository: PropertyRepository,
    part_name: str,
    bulk_id: str,
    miller: str,
    adsorbates: dict[str, Adsorbate],
    method_id: str,
    adsorbate_reference_set_id: str,
    pbc_convention: str = LEGACY_MIXED_PBC,
) -> int:
    """같은 anomaly 설정의 결과를 한 property part로 저장하고 row 수를 반환한다.

    실제 사용한 설정·규칙 ID·ASE 버전은 part metadata에 함께 기록합니다. 설정이
    없거나 서로 다른 결과를 섞으면 ValueError를 내며, 기존 part는 덮어쓰지 않습니다.
    """

    rows: list[dict[str, object]] = []
    anomaly_config: AdsorptionAnomalyConfig | None = None
    for result in results:
        if not result.configurations:
            continue
        if result.anomaly_config is None:
            raise ValueError("adsorption results lack the anomaly settings used for evaluation")
        result.anomaly_config.require_contact_multiplier()
        if anomaly_config is not None and result.anomaly_config != anomaly_config:
            raise ValueError("different anomaly settings must be stored in separate property parts")
        anomaly_config = result.anomaly_config
        rows.extend(
            build_adsorption_rows(
                result,
                bulk_id=bulk_id,
                miller=miller,
                adsorbate=adsorbates[result.adsorbate_label],
                method_id=method_id,
                adsorbate_reference_set_id=adsorbate_reference_set_id,
                pbc_convention=pbc_convention,
            )
        )
    if not rows:
        return 0
    # 같은 part의 모든 행에 실제 적용한 설정을 원자적으로 저장하며 컬럼은 늘리지 않는다.
    property_repository.write_stage(
        "adsorption",
        part_name,
        rows,
        metadata={
            b"arcas_adsorption_anomaly_config_yaml": yaml.safe_dump(
                anomaly_config.to_dict(), sort_keys=True, allow_unicode=True
            ).encode("utf-8"),
            b"arcas_desorption_rule": DESORPTION_RULE.encode("ascii"),
            b"arcas_ase_version": ase_version.encode("ascii"),
        },
    )
    return len(rows)
