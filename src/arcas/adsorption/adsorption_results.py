"""흡착 configuration 결과를 anomaly와 함께 비교하고 best를 선택한다."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from ase import Atoms

from arcas.adsorption.anomalies import AnomalyAssessment, assess_adsorption_anomaly
from arcas.properties.adsorption_energy import calculate_adsorption_energy
from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig


@dataclass(frozen=True, slots=True)
class AdsorptionConfigurationResult:
    """best 선택에 필요한 configuration별 최소 결과.

    일반 계산 결과 전체를 복제하지 않고 영속 configuration ID, 흡착에너지, 수렴 여부,
    anomaly 판정만 가집니다. 최종 좌표와 trajectory는 같은 ID의 Calculation/Run에서
    조회합니다.
    """

    configuration_id: str
    adsorption_energy_eV: float
    converged: bool
    anomaly: AnomalyAssessment

    def __post_init__(self) -> None:
        """ID와 흡착에너지가 best 비교에 사용할 수 있는 값인지 검사한다."""

        if not self.configuration_id:
            raise ValueError("configuration_id must be a non-empty string")
        if not isfinite(self.adsorption_energy_eV):
            raise ValueError("adsorption_energy_eV must be finite")
        if not isinstance(self.converged, bool):
            raise TypeError("converged must be bool")
        if not isinstance(self.anomaly, AnomalyAssessment):
            raise TypeError("anomaly must be AnomalyAssessment")

    @property
    def is_anomalous(self) -> bool:
        """code 1–4로 best 후보에서 제외되어야 하면 ``True``를 반환한다."""

        return self.anomaly.is_anomalous


def evaluate_relaxed_adsorption_configuration(
    configuration_id: str,
    initial_atoms: Atoms,
    final_atoms: Atoms,
    *,
    adslab_energy_eV: float,
    slab_energy_eV: float,
    adsorbate_reference_energy_eV: float,
    converged: bool,
    reference_slab_atoms: Atoms | None = None,
    anomaly_config: AdsorptionAnomalyConfig | None = None,
) -> AdsorptionConfigurationResult:
    """relaxation 한 건의 흡착에너지와 anomaly를 한 곳에서 함께 계산한다.

    입력값
    ------
    configuration_id
        placement manifest와 Calculation/Run을 연결하는 읽기 쉬운 ID입니다.
    initial_atoms, final_atoms
        같은 원자 순서와 tag를 가진 relaxation 전후 AdsorbateSlab 좌표입니다.
    adslab_energy_eV, slab_energy_eV, adsorbate_reference_energy_eV
        같은 계산 방법으로 얻은 최종 adslab 에너지, clean slab 에너지, functional
        registry가 선택한 흡착종 기준 에너지입니다.
    converged
        max-step 안에 force 기준을 통과했는지 기록합니다. anomaly와는 별개입니다.
    reference_slab_atoms
        code 4의 기준으로 쓸 별도 clean-slab relaxation 최종 구조입니다. 없으면
        fairchem fallback처럼 초기 AdsorbateSlab의 tag 0/1 부분을 씁니다.
    anomaly_config
        실행 시작 시 읽은 immutable anomaly 설정입니다.

    반환값
    ------
    ``E_ads = E_adslab - E_slab - E_ref``와 code 0–4 판정을 함께 가진 결과입니다.
    이렇게 adsorption 계층에서 결합하므로 generic relaxation 실행기는 흡착 용어를
    알 필요가 없고, best 선택 전에 anomaly 판정을 빠뜨릴 수도 없습니다.
    """

    # E_ads 공식 자체는 properties 에만 있다. 여기서는 그 값에 anomaly 판정을 붙여
    # 하나의 configuration 결과로 묶는 일만 한다.
    adsorption_energy_eV = calculate_adsorption_energy(
        adslab_energy_eV=adslab_energy_eV,
        slab_energy_eV=slab_energy_eV,
        adsorbate_reference_energy_eV=adsorbate_reference_energy_eV,
    )
    if not isinstance(converged, bool):
        raise TypeError("converged must be bool")
    assessment = assess_adsorption_anomaly(
        initial_atoms,
        final_atoms,
        reference_slab_atoms=reference_slab_atoms,
        config=anomaly_config,
    )
    return AdsorptionConfigurationResult(
        configuration_id=configuration_id,
        adsorption_energy_eV=adsorption_energy_eV,
        converged=converged,
        anomaly=assessment,
    )


def select_best_adsorption_configuration(
    configurations: Sequence[AdsorptionConfigurationResult],
    *,
    require_converged: bool = False,
) -> AdsorptionConfigurationResult | None:
    """정상 configuration 중 흡착에너지가 가장 낮은 한 건을 반환한다.

    anomaly code 1–4는 항상 제외합니다. legacy DB와 사용자의 현재 정책에 맞춰 max-step
    미수렴 구조는 기본적으로 후보에 남기고, 엄격한 campaign만
    ``require_converged=True``로 제외합니다. 후보가 하나도 없으면 anomaly 구조를 대신
    고르지 않고 ``None``을 반환합니다. 같은 에너지에서는 configuration ID 사전순으로
    결정론적으로 고릅니다.
    """

    normalized = tuple(configurations)
    if any(not isinstance(item, AdsorptionConfigurationResult) for item in normalized):
        raise TypeError("all configurations must be AdsorptionConfigurationResult")
    eligible = [
        item
        for item in normalized
        if not item.is_anomalous and (item.converged or not require_converged)
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda item: (item.adsorption_energy_eV, item.configuration_id),
    )
