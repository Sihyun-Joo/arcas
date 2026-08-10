"""convex hull 위에서의 bulk 안정성(energy above hull)을 계산한다.

이 모듈은 **순수 분석**이다. 숫자(조성과 에너지)를 받아 숫자를 돌려줄 뿐, GPU·batch·모델을
모른다. 에너지를 실제로 계산하는 일은 :mod:`arcas.calculations`가, 무엇을 어떤 순서로 계산할지는
:mod:`arcas.workflows.energy_above_hull_run`이 담당한다.

정의
----
```text
reference_hull_delta = E_per_atom(구조) - E_reference_hull(같은 조성)
E_above_hull = max(reference_hull_delta, 0)
```

``reference_hull_delta``가 음수이면 평가 구조가 기존 reference hull보다 낮은 새로운
안정상 후보라는 뜻이다. 이 구조까지 phase diagram에 포함하면 구조 자신이 새 hull 꼭짓점이
되므로 표준 ``E_above_hull``은 0이다. 양수이면 두 값이 같고, 클수록 분해되기 쉽다. 단위는
모두 eV/atom이다.

눈금 일치가 전제다
----------------
hull을 이루는 기준 상과 평가할 구조의 에너지가 **같은 이론 수준**이어야 한다. ARCAS의 hull
reference는 LeMat-Bulk의 PBE(+U) DFT이므로, 평가할 구조도 PBE를 학습한 SevenNet ``mpa``
modal(= ``pbe`` method)로 계산해야 한다. RPBE를 학습한 ``oc20`` modal을 쓰면 hull과 눈금이
어긋나 EAH가 통째로 틀린다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from arcas.properties.property_config import StabilityConfig


@runtime_checkable
class ReferencePhase(Protocol):
    """hull 을 이루는 기준 상에서 이 모듈이 필요로 하는 최소 정보.

    구조적 타입이므로 :class:`arcas.storage.HullReferenceEntry` 를 그대로 넘길 수 있다.
    ``analysis`` 가 ``storage`` 를 import 하지 않도록 하여 계층 방향을 한쪽으로 유지한다.
    """

    @property
    def entry_id(self) -> str: ...

    @property
    def composition(self) -> str: ...

    @property
    def energy_per_atom_eV(self) -> float: ...


@dataclass(frozen=True, slots=True)
class EnergyAboveHull:
    """한 구조의 hull 대비 안정성과 계산에 쓴 재료."""

    composition: str
    energy_per_atom_eV: float
    hull_energy_per_atom_eV: float
    e_above_hull_eV_atom: float
    reference_hull_delta_eV_atom: float
    is_new_stable_phase: bool
    n_reference_entries: int
    is_stable: bool
    is_metastable: bool


def calculate_energy_above_hull(
    *,
    composition: str,
    energy_per_atom_eV: float,
    reference_entries: Sequence[ReferencePhase],
    config: StabilityConfig,
) -> EnergyAboveHull:
    """조성과 per-atom energy로 convex hull 대비 안정성을 계산한다.

    입력값
    ------
    composition
        ``"SrSb4"``처럼 pymatgen이 읽을 수 있는 조성 문자열.
    energy_per_atom_eV
        평가할 구조의 원자당 total energy. hull reference와 **같은 이론 수준**이어야 한다.
    reference_entries
        그 화학계의 모든 부분계 기준 상. 각 원소의 단원소 상이 반드시 포함되어야 한다.
        :meth:`arcas.storage.HullReferenceRepository.entries_for_elements`가 만들어 준다.
    config
        안정/준안정 판정 문턱값을 담은 immutable 설정.

    반환값
    ------
    :class:`EnergyAboveHull`.

    오류
    ----
    기준 상이 부족해 hull을 만들 수 없으면 다른 값으로 대체하지 않고 ``ValueError``를 낸다.
    """

    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    if not reference_entries:
        raise ValueError(f"no hull reference entry for composition {composition!r}")

    target = Composition(composition)
    entries = [
        PDEntry(
            Composition(entry.composition),
            entry.energy_per_atom_eV * Composition(entry.composition).num_atoms,
            name=entry.entry_id,
        )
        for entry in reference_entries
    ]
    try:
        diagram = PhaseDiagram(entries)
    except Exception as exc:  # 부족한 기준 상을 조용히 넘기지 않는다.
        raise ValueError(
            f"cannot build a phase diagram for {composition!r} from "
            f"{len(entries)} reference entries: {type(exc).__name__}: {exc}"
        ) from exc

    evaluated = PDEntry(target, float(energy_per_atom_eV) * target.num_atoms)

    # Pymatgen의 기본 allow_negative=False는 평가 구조가 기존 reference hull보다
    # 낮으면 ValueError를 낸다. 그러나 이는 잘못된 구조가 아니라 reference set에 없던
    # 새로운 안정상 후보일 수 있다. 먼저 기존 hull과의 signed 차이를 보존하고, 표준
    # E_above_hull은 이 구조까지 hull에 포함했을 때의 값(따라서 최소 0)으로 기록한다.
    reference_hull_delta = float(
        diagram.get_e_above_hull(evaluated, allow_negative=True)
    )
    e_above_hull = max(reference_hull_delta, 0.0)
    hull_energy = float(energy_per_atom_eV) - e_above_hull
    return EnergyAboveHull(
        composition=str(composition),
        energy_per_atom_eV=float(energy_per_atom_eV),
        hull_energy_per_atom_eV=hull_energy,
        e_above_hull_eV_atom=e_above_hull,
        reference_hull_delta_eV_atom=reference_hull_delta,
        is_new_stable_phase=reference_hull_delta < 0.0,
        n_reference_entries=len(entries),
        is_stable=e_above_hull <= config.stable_threshold_eV_atom,
        is_metastable=e_above_hull <= config.metastable_threshold_eV_atom,
    )
