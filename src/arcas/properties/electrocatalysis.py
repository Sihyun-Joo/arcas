"""흡착에너지로부터 HER/OER/ORR 열역학적 과전압을 계산한다.

이 모듈은 숫자만 받아 숫자를 반환하는 순수 property 계층이다. YAML을 읽거나 그림·파일을
만들지 않는다. 실행 시작 시 한 번 읽은 :class:`ElectrocatalysisConfig`를 호출자가 전달해야
한 계산 안에서 모든 흡착종에 같은 보정값이 적용된다.

정의
----
각 흡착종 ``X``의 자유에너지는 ``G_X = E_ads,X + G_corr,X``로 정의한다. OER은 표준
4전자 associative 경로 ``* → OH* → O* → OOH* → O2 + *``를 사용한다. ORR은 별도 식을
복제하지 않고 같은 경로를 역순으로 변환한다. 따라서 OER과 ORR의 단계 순서·부호가 서로
어긋날 수 없다.

HER의 ``abs(G_H)``는 CHE 기반 열역학적 descriptor다. 활성화 장벽이나 전류밀도를 포함하는
실험적 kinetic overpotential과 같은 양으로 해석하면 안 된다.

``H``는 선택 입력이다. OER/ORR만 검증하는 campaign처럼 H 흡착에너지가 없으면 HER 경로와
HER 과전압만 빠지고, OER/ORR 결과는 H 유무와 무관하게 같다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

import numpy as np

from arcas.properties.property_config import (
    AdsorbateFreeEnergyCorrections,
    ElectrocatalysisConfig,
)

ADSORBATE_LABELS = ("H", "O", "OH", "OOH")
# H는 HER descriptor에만 쓰인다. OER/ORR 전용 campaign은 H를 계산하지 않으므로 H만 선택 입력으로
# 두고, 없으면 HER 경로만 생략한다. 결과 YAML의 입력·보정 자유에너지 순서는 ADSORBATE_LABELS가
# 정하므로 workflow는 이 tuple을 가져다 쓰고 흡착종 이름을 따로 적지 않는다.
_REQUIRED_ADSORBATE_LABELS = ("O", "OH", "OOH")
_REACTION_LABELS = ("her", "oer", "orr")
_CORRECTION_LABELS = ("solv", "nonsolv")


@dataclass(frozen=True, slots=True)
class ReactionFreeEnergyPath:
    """한 반응·보정 조건의 상태별 자유에너지 경로.

    입력값
    ------
    free_energies_at_zero_V_eV
        첫 상태를 0 eV로 맞춘 각 반응 상태의 자유에너지.
    potential_slopes_e
        전위 ``U``에서 각 상태에 더할 기울기. 수치적으로 ``eV/V``이며 전자 수와 같다.
    limiting_potential_V
        OER/ORR limiting potential. ``abs(G_H)`` descriptor를 쓰는 HER에는 단일 limiting
        potential을 억지로 정의하지 않고 ``None``으로 둔다.

    주의
    ----
    이 객체가 전위 변환식까지 소유하므로 그림 workflow는 electrochemistry 공식을 다시
    구현하지 않는다.
    """

    reaction: str
    correction: str
    state_labels: tuple[str, ...]
    step_labels: tuple[str, ...]
    free_energies_at_zero_V_eV: tuple[float, ...]
    potential_slopes_e: tuple[float, ...]
    step_free_energies_at_zero_V_eV: tuple[float, ...]
    potential_determining_step_index: int
    limiting_potential_V: float | None
    overpotential_V: float

    def __post_init__(self) -> None:
        if self.reaction not in _REACTION_LABELS:
            raise ValueError(f"unknown reaction: {self.reaction!r}")
        if self.correction not in _CORRECTION_LABELS:
            raise ValueError(f"unknown correction: {self.correction!r}")
        n_states = len(self.state_labels)
        n_steps = len(self.step_labels)
        if n_states < 2 or n_steps != n_states - 1:
            raise ValueError("a reaction path requires one more state than steps")
        if len(self.free_energies_at_zero_V_eV) != n_states:
            raise ValueError("state labels and free energies must have the same length")
        if len(self.potential_slopes_e) != n_states:
            raise ValueError(
                "state labels and potential slopes must have the same length"
            )
        if len(self.step_free_energies_at_zero_V_eV) != n_steps:
            raise ValueError(
                "step labels and step free energies must have the same length"
            )
        numeric = (
            *self.free_energies_at_zero_V_eV,
            *self.potential_slopes_e,
            *self.step_free_energies_at_zero_V_eV,
            self.overpotential_V,
        )
        if not all(isfinite(float(value)) for value in numeric):
            raise ValueError("reaction path values must all be finite")
        if self.limiting_potential_V is not None and not isfinite(
            float(self.limiting_potential_V)
        ):
            raise ValueError("limiting potential must be finite when present")
        if not 0 <= self.potential_determining_step_index < n_steps:
            raise ValueError("potential-determining step index is out of range")
        if self.overpotential_V < 0.0:
            raise ValueError("overpotential must not be negative")

    @property
    def potential_determining_step(self) -> str:
        """과전압을 결정하는 단계의 사람이 읽을 수 있는 이름."""

        return self.step_labels[self.potential_determining_step_index]

    def free_energies_at_potential(self, potential_V: float) -> tuple[float, ...]:
        """지정 전위에서의 상태별 자유에너지를 반환한다.

        전위 의존성을 path에 저장된 전자 수 기울기로 적용한다. 이를 workflow에서 직접
        계산하지 않게 하여 OER/ORR 부호가 그림 단계에서 다시 뒤집히는 것을 막는다.
        """

        potential = float(potential_V)
        if not isfinite(potential):
            raise ValueError("potential_V must be finite")
        return tuple(
            float(energy + slope * potential)
            for energy, slope in zip(
                self.free_energies_at_zero_V_eV,
                self.potential_slopes_e,
            )
        )

    def to_dict(self) -> dict[str, object]:
        """결과 YAML에 넣을 중복 없는 plain dictionary를 반환한다."""

        return {
            "state_labels": list(self.state_labels),
            "free_energies_at_zero_V_eV": list(self.free_energies_at_zero_V_eV),
            "potential_slopes_e": list(self.potential_slopes_e),
            "step_labels": list(self.step_labels),
            "step_free_energies_at_zero_V_eV": list(
                self.step_free_energies_at_zero_V_eV
            ),
            "potential_determining_step": self.potential_determining_step,
            "limiting_potential_V": self.limiting_potential_V,
        }


@dataclass(frozen=True, slots=True)
class ElectrocatalysisResult:
    """두 보정 조건에서 계산한 HER/OER/ORR 과전압과 반응 경로.

    ``overpotential_*`` 필드의 단위는 모두 V다. 사용자가 요청한 출력 이름을 유지하고,
    단위는 결과 문서의 ``overpotential_unit``에 한 번만 기록한다. 입력에 ``H``가 없으면 HER
    경로가 없고 두 HER 필드는 ``None``이다. ``overpotentials()``와 ``to_dict()``는 존재하는
    반응만 담으므로 저장 문서에 가짜 HER 값이나 ``null``이 남지 않는다.
    """

    overpotential_her_solv: float | None
    overpotential_her_nonsolv: float | None
    overpotential_oer_solv: float
    overpotential_oer_nonsolv: float
    overpotential_orr_solv: float
    overpotential_orr_nonsolv: float
    paths: tuple[ReactionFreeEnergyPath, ...]

    def __post_init__(self) -> None:
        present = {path.reaction for path in self.paths}
        if not {"oer", "orr"} <= present:
            raise ValueError("electrocatalysis result requires OER and ORR paths")
        expected = {
            (reaction, correction)
            for reaction in self.reactions
            for correction in _CORRECTION_LABELS
        }
        actual = {(path.reaction, path.correction) for path in self.paths}
        if len(self.paths) != len(expected) or actual != expected:
            raise ValueError(
                "electrocatalysis result requires one unique path per (reaction, correction)"
            )
        # HER 필드와 HER 경로는 함께 있거나 함께 없어야 한다. 한쪽만 있으면 overpotentials()와
        # free_energy_paths가 서로 다른 반응 집합을 보고하게 된다.
        her_present = "her" in present
        for value in (self.overpotential_her_solv, self.overpotential_her_nonsolv):
            if (value is not None) != her_present:
                raise ValueError(
                    "HER overpotentials must be present exactly when HER paths are"
                )
        overpotentials = self.overpotentials()
        if not all(
            isfinite(value) and value >= 0.0 for value in overpotentials.values()
        ):
            raise ValueError(
                "all electrocatalysis overpotentials must be finite and nonnegative"
            )
        for reaction, correction in expected:
            field_name = f"overpotential_{reaction}_{correction}"
            if (
                overpotentials[field_name]
                != self.path(reaction, correction).overpotential_V
            ):
                raise ValueError(f"{field_name} disagrees with its reaction path")

    @property
    def reactions(self) -> tuple[str, ...]:
        """이 결과가 가진 반응을 ``_REACTION_LABELS`` 순서로 반환한다.

        workflow의 그림 행 수와 결과 YAML의 반응 키는 이 tuple을 따른다. "H가 없으면 HER가
        없다"는 판단을 properties 한 곳에만 두기 위한 단일 출처다.
        """

        present = {path.reaction for path in self.paths}
        return tuple(reaction for reaction in _REACTION_LABELS if reaction in present)

    def path(self, reaction: str, correction: str) -> ReactionFreeEnergyPath:
        """반응 이름과 correction 이름에 맞는 경로 하나를 반환한다."""

        for path in self.paths:
            if path.reaction == reaction and path.correction == correction:
                return path
        raise ValueError(
            f"no free-energy path for reaction={reaction!r}, correction={correction!r}"
        )

    def overpotentials(self) -> dict[str, float]:
        """존재하는 반응의 출력 이름과 값을 반환한다. H가 없으면 HER 키 자체가 없다."""

        values = {
            "overpotential_her_solv": self.overpotential_her_solv,
            "overpotential_her_nonsolv": self.overpotential_her_nonsolv,
            "overpotential_oer_solv": self.overpotential_oer_solv,
            "overpotential_oer_nonsolv": self.overpotential_oer_nonsolv,
            "overpotential_orr_solv": self.overpotential_orr_solv,
            "overpotential_orr_nonsolv": self.overpotential_orr_nonsolv,
        }
        return {
            name: float(value) for name, value in values.items() if value is not None
        }

    def corrected_adsorption_free_energies(self, correction: str) -> dict[str, float]:
        """반응 경로에 저장된 흡착종별 ``G_ads``를 ``ADSORBATE_LABELS`` 순서로 복원한다."""

        oer = self.path("oer", correction)
        values = {
            "O": float(oer.free_energies_at_zero_V_eV[2]),
            "OH": float(oer.free_energies_at_zero_V_eV[1]),
            "OOH": float(oer.free_energies_at_zero_V_eV[3]),
        }
        if "her" in self.reactions:
            her = self.path("her", correction)
            values["H"] = float(her.free_energies_at_zero_V_eV[1])
        return {label: values[label] for label in ADSORBATE_LABELS if label in values}

    def to_dict(self) -> dict[str, object]:
        """결과 저장에 필요한 과전압과 경로를 한 번씩만 직렬화한다."""

        return {
            "overpotentials": self.overpotentials(),
            "corrected_adsorption_free_energies_eV": {
                correction: self.corrected_adsorption_free_energies(correction)
                for correction in _CORRECTION_LABELS
            },
            "free_energy_paths": {
                reaction: {
                    correction: self.path(reaction, correction).to_dict()
                    for correction in _CORRECTION_LABELS
                }
                for reaction in self.reactions
            },
        }


def _validate_adsorption_energies(
    adsorption_energies_eV: Mapping[str, float],
) -> dict[str, float]:
    """입력 key와 유한성을 검사하고 호출자 mapping에서 독립된 값을 만든다.

    O/OH/OOH는 필수, H는 선택이다. 모르는 흡착종은 조용히 무시하지 않고 거부한다.
    """

    if not isinstance(adsorption_energies_eV, Mapping):
        raise TypeError("adsorption_energies_eV must be a mapping")
    actual = set(adsorption_energies_eV)
    missing = sorted(set(_REQUIRED_ADSORBATE_LABELS) - actual)
    unexpected = sorted(actual - set(ADSORBATE_LABELS))
    if missing or unexpected:
        raise ValueError(
            "adsorption_energies_eV requires O, OH and OOH (H is optional); "
            f"missing={missing}, unexpected={unexpected}"
        )
    values: dict[str, float] = {}
    for label in ADSORBATE_LABELS:
        if label not in adsorption_energies_eV:
            continue  # 여기까지 왔으면 빠진 것은 선택 입력 H뿐이다
        raw = adsorption_energies_eV[label]
        if isinstance(raw, bool):
            raise ValueError(f"E_ads for {label} must be a finite number, not bool")
        value = float(raw)
        if not isfinite(value):
            raise ValueError(f"E_ads for {label} must be finite")
        values[label] = value
    return values


def _apply_free_energy_corrections(
    adsorption_energies_eV: Mapping[str, float],
    corrections: AdsorbateFreeEnergyCorrections,
) -> dict[str, float]:
    """한 correction set을 모든 흡착종에 같은 규칙으로 적용한다."""

    correction_values = corrections.as_dict()
    return {
        label: float(adsorption_energies_eV[label] + correction_values[label])
        for label in ADSORBATE_LABELS
        if label in adsorption_energies_eV  # H가 없으면 H 보정도 적용할 대상이 없다
    }


def _argmax(values: tuple[float, ...]) -> int:
    """동률이면 반응 순서상 먼저 나타나는 단계를 결정 단계로 고른다."""

    return max(range(len(values)), key=values.__getitem__)


def _nonnegative_overpotential(value: float, *, tolerance: float) -> float:
    """부동소수 잡음만 0으로 만들고 물리적으로 음수인 결과는 거부한다."""

    if value < -tolerance:
        raise ValueError(f"calculated overpotential is negative: {value}")
    return 0.0 if abs(value) <= tolerance else float(value)


def _build_her_path(
    corrected: Mapping[str, float],
    *,
    correction: str,
) -> ReactionFreeEnergyPath:
    """``H+ + e-``와 ``1/2 H2``를 0으로 둔 HER descriptor 경로를 만든다."""

    g_h = float(corrected["H"])
    steps = (g_h, -g_h)
    determining = _argmax(steps)
    return ReactionFreeEnergyPath(
        reaction="her",
        correction=correction,
        state_labels=("H⁺ + e⁻ + *", "H*", "1/2 H₂ + *"),
        step_labels=("H adsorption", "H desorption"),
        free_energies_at_zero_V_eV=(0.0, g_h, 0.0),
        potential_slopes_e=(0.0, 1.0, 1.0),
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=determining,
        limiting_potential_V=None,
        overpotential_V=abs(g_h),
    )


def _build_oer_path(
    corrected: Mapping[str, float],
    *,
    correction: str,
    equilibrium_potential_V: float,
    sum_tolerance_eV: float,
) -> ReactionFreeEnergyPath:
    """표준 4전자 associative OER 경로를 한 번만 정의한다."""

    g_oh = float(corrected["OH"])
    g_o = float(corrected["O"])
    g_ooh = float(corrected["OOH"])
    # 네 전자 OER의 전체 자유에너지다. 4는 변경 가능한 수치 옵션이 아니라 이 반응 경로의
    # 정의이며, U_eq 자체만 YAML에서 관리한다.
    total_free_energy_eV = 4.0 * float(equilibrium_potential_V)
    states = (0.0, g_oh, g_o, g_ooh, total_free_energy_eV)
    steps = tuple(float(right - left) for left, right in zip(states, states[1:]))
    if abs(sum(steps) - total_free_energy_eV) > sum_tolerance_eV:
        raise ValueError(
            "OER step free energies do not sum to 4 * equilibrium potential"
        )
    limiting_potential = max(steps)
    overpotential = _nonnegative_overpotential(
        limiting_potential - equilibrium_potential_V,
        tolerance=sum_tolerance_eV,
    )
    return ReactionFreeEnergyPath(
        reaction="oer",
        correction=correction,
        state_labels=("*", "OH*", "O*", "OOH*", "O₂ + *"),
        step_labels=(
            "* → OH*",
            "OH* → O*",
            "O* → OOH*",
            "OOH* → O₂ + *",
        ),
        free_energies_at_zero_V_eV=states,
        potential_slopes_e=(0.0, -1.0, -2.0, -3.0, -4.0),
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=_argmax(steps),
        limiting_potential_V=float(limiting_potential),
        overpotential_V=overpotential,
    )


def _reverse_oer_path_to_orr(
    oer: ReactionFreeEnergyPath,
    *,
    equilibrium_potential_V: float,
    sum_tolerance_eV: float,
) -> ReactionFreeEnergyPath:
    """OER 상태·전위 기울기를 뒤집고 첫 ORR 상태를 0으로 다시 맞춘다.

    ORR 공식을 별도로 복제하면 OER 수정 시 한쪽만 바뀌거나 단계 부호를 두 번 뒤집을 수 있다.
    동일 intermediate를 쓰는 표준 4전자 경로에서는 역변환이 물리적으로 정확한 관계다.
    """

    if oer.reaction != "oer":
        raise ValueError("only an OER path can be reversed into ORR")
    reversed_energies = tuple(reversed(oer.free_energies_at_zero_V_eV))
    energy_origin = reversed_energies[0]
    states = tuple(float(value - energy_origin) for value in reversed_energies)
    reversed_slopes = tuple(reversed(oer.potential_slopes_e))
    slope_origin = reversed_slopes[0]
    slopes = tuple(float(value - slope_origin) for value in reversed_slopes)
    steps = tuple(float(right - left) for left, right in zip(states, states[1:]))

    # 각 ORR step은 U에서 ΔG(U)=ΔG(0)+U이므로 모든 단계가 downhill인 최대 전위는
    # -max(ΔG_ORR(0))이다. 이는 OER step의 최솟값과 정확히 같다.
    determining = _argmax(steps)
    limiting_potential = -steps[determining]
    overpotential = _nonnegative_overpotential(
        equilibrium_potential_V - limiting_potential,
        tolerance=sum_tolerance_eV,
    )
    return ReactionFreeEnergyPath(
        reaction="orr",
        correction=oer.correction,
        state_labels=tuple(reversed(oer.state_labels)),
        step_labels=(
            "O₂ + * → OOH*",
            "OOH* → O*",
            "O* → OH*",
            "OH* → *",
        ),
        free_energies_at_zero_V_eV=states,
        potential_slopes_e=slopes,
        step_free_energies_at_zero_V_eV=steps,
        potential_determining_step_index=determining,
        limiting_potential_V=float(limiting_potential),
        overpotential_V=overpotential,
    )


def calculate_overpotentials(
    adsorption_energies_eV: Mapping[str, float],
    *,
    config: ElectrocatalysisConfig,
) -> ElectrocatalysisResult:
    """O/OH/OOH(선택적으로 H) 흡착에너지에서 열역학적 과전압을 계산한다.

    입력값
    ------
    adsorption_energies_eV
        ``O``, ``OH``, ``OOH`` key를 반드시 가지고 ``H``는 선택인 mapping. 값은 모두 eV다.
        값들은 같은 ``CalculationMethod``와 같은 adsorbate reference set에서 나와야 한다.
    config
        실행 시작 시 한 번 읽은 immutable electrocatalysis 설정.

    기능
    ------
    ``solv``와 ``nonsolv`` 각각에서 ``G_ads = E_ads + G_corr``를 적용한 뒤 OER 경로를 만들고
    ORR은 해당 OER 경로를 역변환하여 만든다. HER descriptor는 ``H``가 있을 때만 만든다.
    OER/ORR 결과는 H 유무와 무관하게 같다.

    반환값
    ------
    존재하는 반응의 과전압(V)과 diagram을 재생성할 자유에너지 경로를 가진
    :class:`ElectrocatalysisResult`. H가 없으면 두 HER 과전압 필드는 ``None``이다.

    오류
    ----
    O/OH/OOH가 빠지거나 모르는 흡착종이 있거나 값이 유한하지 않으면 중단한다. 서로 다른
    method/reference set의 혼합 여부는 숫자만으로 판별할 수 없으므로 호출 계층이 provenance를
    보존해야 한다.
    """

    energies = _validate_adsorption_energies(adsorption_energies_eV)
    paths: list[ReactionFreeEnergyPath] = []
    for correction in _CORRECTION_LABELS:
        corrected = _apply_free_energy_corrections(
            energies,
            config.corrections(correction),
        )
        if "H" in corrected:
            # H는 HER descriptor에만 쓰이므로 H가 없는 campaign에서는 HER 경로만 생략한다.
            paths.append(_build_her_path(corrected, correction=correction))
        oer = _build_oer_path(
            corrected,
            correction=correction,
            equilibrium_potential_V=config.oer_orr_equilibrium_potential_V,
            sum_tolerance_eV=config.free_energy_sum_tolerance_eV,
        )
        orr = _reverse_oer_path_to_orr(
            oer,
            equilibrium_potential_V=config.oer_orr_equilibrium_potential_V,
            sum_tolerance_eV=config.free_energy_sum_tolerance_eV,
        )
        paths.extend((oer, orr))

    # 그림의 행 순서와 같은 HER → OER → ORR, 각 행 안에서 solv → nonsolv 순서로
    # 고정한다. 입력 dictionary 순서에 기대지 않으므로 결과가 항상 재현된다.
    by_key = {(path.reaction, path.correction): path for path in paths}
    ordered_paths = tuple(
        by_key[(reaction, correction)]
        for reaction in _REACTION_LABELS
        for correction in _CORRECTION_LABELS
        if (reaction, correction) in by_key
    )

    def her_overpotential(correction: str) -> float | None:
        """H가 없으면 HER 경로도 없으므로 해당 필드를 None으로 둔다."""

        path = by_key.get(("her", correction))
        return None if path is None else path.overpotential_V

    return ElectrocatalysisResult(
        overpotential_her_solv=her_overpotential("solv"),
        overpotential_her_nonsolv=her_overpotential("nonsolv"),
        overpotential_oer_solv=by_key[("oer", "solv")].overpotential_V,
        overpotential_oer_nonsolv=by_key[("oer", "nonsolv")].overpotential_V,
        overpotential_orr_solv=by_key[("orr", "solv")].overpotential_V,
        overpotential_orr_nonsolv=by_key[("orr", "nonsolv")].overpotential_V,
        paths=ordered_paths,
    )


def volcano_descriptor(
    result: ElectrocatalysisResult, reaction: str, correction: str
) -> float:
    """한 촉매 결과를 volcano의 가로축 값(eV)으로 바꾼다.

    입력값
    ------
    result
        :func:`calculate_overpotentials`의 결과.
    reaction
        ``her``(descriptor ΔG_H), ``oer``(ΔG_O − ΔG_OH), ``orr``(ΔG_OH).
    correction
        ``solv`` 또는 ``nonsolv``. 보정된 흡착 자유에너지를 쓴다.

    오류
    ----
    결과에 해당 반응이 없거나(H 없는 HER) 이름이 틀리면 ``ValueError``.
    """

    if reaction not in result.reactions:
        raise ValueError(f"result has no {reaction!r} path")
    energies = result.corrected_adsorption_free_energies(correction)
    if reaction == "her":
        return energies["H"]
    if reaction == "oer":
        return energies["O"] - energies["OH"]
    return energies["OH"]


def volcano_overpotential(
    descriptor_eV, reaction: str, *, config: ElectrocatalysisConfig
) -> np.ndarray:
    """scaling relation으로 줄인 2-단계 volcano 한계선의 과전압(V)을 계산한다.

    입력값
    ------
    descriptor_eV
        :func:`volcano_descriptor`와 같은 정의의 가로축 값 배열(eV).
    reaction
        ``her``, ``oer``, ``orr``.
    config
        평형전위 U_eq와 scaling 값 c = ΔG_OOH − ΔG_OH를 가진 설정.

    기능
    ----
    - HER: η = |ΔG_H| / e. 경로 계산의 HER descriptor와 같은 정의다.
    - OER: x = ΔG_O − ΔG_OH 일 때 두 중간 단계 ΔG₂ = x, ΔG₃ = c − x 중 큰 쪽이 전위를
      정한다. η = max(x, c − x)/e − U_eq.
    - ORR: x = ΔG_OH 일 때 첫 단계(O₂ → OOH*, ΔG_OOH = x + c)와 마지막 단계(OH* → H₂O)가
      전위를 정한다. U_L = min(x, 4U_eq − c − x), η = U_eq − U_L.
    음수는 경로 계산과 같은 방식으로 0으로 자른다.

    반환값
    ------
    descriptor와 같은 모양의 과전압 배열(V).

    주의
    ----
    한계선은 scaling relation을 가정한 이론적 상한 모양이다. 실제 촉매 점은 네 단계 전체로
    계산한 :class:`ElectrocatalysisResult`의 과전압이므로 선 위나 아래에 올 수 있다.
    """

    x = np.asarray(descriptor_eV, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("volcano descriptor values must be finite")
    equilibrium = config.equilibrium_potential(reaction)
    scaling = float(config.ooh_oh_scaling_eV)
    if reaction == "her":
        overpotential = np.abs(x)
    elif reaction == "oer":
        overpotential = np.maximum(x, scaling - x) - equilibrium
    elif reaction == "orr":
        limiting = np.minimum(x, 4.0 * equilibrium - scaling - x)
        overpotential = equilibrium - limiting
    else:
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
    return np.maximum(overpotential, 0.0)


def volcano_apex(reaction: str, *, config: ElectrocatalysisConfig) -> float:
    """:func:`volcano_overpotential` 한계선의 꼭대기 descriptor 값(eV)을 반환한다.

    두 한계선이 만나는 점이다. HER은 ΔG_H = 0, OER은 x = c/2, ORR은 x = (4U_eq − c)/2.
    그림이 꼭대기를 잘라 먹지 않도록 가로축 범위를 정할 때 쓴다.
    """
    scaling = float(config.ooh_oh_scaling_eV)
    if reaction == "her":
        return 0.0
    if reaction == "oer":
        return scaling / 2.0
    if reaction == "orr":
        return (4.0 * config.equilibrium_potential(reaction) - scaling) / 2.0
    raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
