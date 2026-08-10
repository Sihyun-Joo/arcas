"""흡착에너지 정의.

이 모듈은 **순수 분석**이다. 세 개의 에너지를 받아 하나의 숫자를 돌려줄 뿐, 구조도 GPU도
모른다. 배치·중복 제거·anomaly 판정은 :mod:`arcas.adsorption`이, 무엇을 어떤 순서로
계산할지는 :mod:`arcas.workflows.adsorption_run`이 담당한다.

정의
----
```text
E_ads = E_adslab - E_slab - E_ref
```

| 항 | 뜻 |
|---|---|
| ``E_adslab`` | 흡착종이 올라간 Slab 의 total energy |
| ``E_slab``   | 같은 clean Slab 의 total energy |
| ``E_ref``    | 그 흡착종의 기준 에너지 |

음수이면 흡착이 발열이라는 뜻이고, 값이 작을수록 강하게 붙는다.

세 항의 눈금이 같아야 한다
------------------------
세 에너지를 모두 **같은 CalculationMethod**로 계산해야 한다. ``E_ref``는 method가 지정한
reference set에서 오므로 (:class:`arcas.storage.AdsorbateReferenceEnergyRepository`),
method를 섞으면 값이 조용히 틀린다.

``E_slab``의 완화 자유도도 ``E_adslab``과 맞아야 한다. 표면을 완화한 adslab에서 완화하지 않은
clean slab을 빼면 표면 완화 에너지가 ``E_ads``에 섞인다. 이 짝맞춤은
:func:`arcas.workflows.adsorption_run.prepare_clean_slab_reference`가 강제한다.
"""

from __future__ import annotations

from math import isfinite


def calculate_adsorption_energy(
    *,
    adslab_energy_eV: float,
    slab_energy_eV: float,
    adsorbate_reference_energy_eV: float,
) -> float:
    """세 total energy에서 흡착에너지를 계산한다.

    입력값
    ------
    adslab_energy_eV
        흡착종이 올라간 Slab의 total energy.
    slab_energy_eV
        같은 clean Slab의 total energy.
    adsorbate_reference_energy_eV
        흡착종 기준 에너지. CalculationMethod가 고른 reference set에서 온다.

    반환값
    ------
    ``E_adslab - E_slab - E_ref`` (eV).

    오류
    ----
    세 값 중 하나라도 유한하지 않으면 ``ValueError``. NaN을 그대로 흘려보내면 나중에 best
    선택에서 조용히 탈락하거나 통과해 버리므로 여기서 멈춘다.
    """

    terms = (
        float(adslab_energy_eV),
        float(slab_energy_eV),
        float(adsorbate_reference_energy_eV),
    )
    if not all(isfinite(value) for value in terms):
        raise ValueError("adsorption energy terms must all be finite")
    return terms[0] - terms[1] - terms[2]
