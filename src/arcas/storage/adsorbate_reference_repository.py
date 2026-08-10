"""CalculationMethod와 호환되는 adsorbate reference energy를 계산한다."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from ase.data import atomic_numbers

from arcas.adsorption.adsorbate import Adsorbate
from arcas.calculations import CalculationMethod
from arcas.config import file_sha256, load_yaml_mapping


_REFERENCE_FIELDS = {
    "energy_model",
    "functional",
    "dispersion",
    "d3_damping",
    "d3_xc",
    "d3_three_body",
    "missing_element_policy",
    "element_energies_eV",
    "provenance",
}


def default_reference_energy_path() -> Path:
    """개발 저장소에 포함된 기본 adsorbate reference YAML 경로를 반환한다."""

    return (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "lookups"
        / "adsorbate_reference_energies.yaml"
    )


@dataclass(frozen=True, slots=True)
class AdsorbateReferenceEnergy:
    """CalculationMethod에 맞춰 계산한 흡착종 기준 에너지 한 건.

    필드
    ----
    reference_set_id
        CalculationMethod가 선택한 versioned reference set ID입니다.
    total_energy_eV
        원소별 contribution을 합한 최종 기준 에너지입니다.
    element_counts
        ``((원소, 개수), ...)`` 형식의 실제 Adsorbate 조성입니다.
    element_reference_energies_eV
        계산에 실제 사용한 원소별 reference 값입니다.
    element_contributions_eV
        각 원소의 ``개수 × reference 값``입니다.
    lookup_sha256
        값을 읽은 YAML 파일의 SHA-256입니다. 향후 Calculation/Run provenance에 함께
        저장하여 같은 ID의 파일이 바뀌는 문제를 감지합니다.
    """

    reference_set_id: str
    total_energy_eV: float
    element_counts: tuple[tuple[str, int], ...]
    element_reference_energies_eV: tuple[tuple[str, float], ...]
    element_contributions_eV: tuple[tuple[str, float], ...]
    lookup_sha256: str

    def __post_init__(self) -> None:
        """빈 조성, 비정상 energy와 불완전한 SHA-256을 거부한다."""

        if not self.reference_set_id:
            raise ValueError("reference_set_id cannot be empty")
        if not np.isfinite(self.total_energy_eV):
            raise ValueError("total reference energy must be finite")
        if not self.element_counts:
            raise ValueError("adsorbate element composition cannot be empty")
        if len(self.lookup_sha256) != 64:
            raise ValueError("lookup_sha256 must contain 64 hexadecimal characters")
        try:
            int(self.lookup_sha256, 16)
        except ValueError as exc:
            raise ValueError("lookup_sha256 must be hexadecimal") from exc

    def to_dict(self) -> dict[str, Any]:
        """향후 Calculation/Run 저장에 사용할 사람이 읽기 쉬운 dictionary를 만든다."""

        reference_values = dict(self.element_reference_energies_eV)
        contributions = dict(self.element_contributions_eV)
        return {
            "reference_set_id": self.reference_set_id,
            "total_energy_eV": self.total_energy_eV,
            "elements": [
                {
                    "symbol": symbol,
                    "count": count,
                    "reference_energy_eV": reference_values[symbol],
                    "contribution_eV": contributions[symbol],
                }
                for symbol, count in self.element_counts
            ],
            "lookup_sha256": self.lookup_sha256,
        }


class AdsorbateReferenceEnergyRepository:
    """versioned YAML의 reference set을 읽고 method에 맞는 합계를 계산한다.

    사용자는 reference set ID를 이 객체에 직접 넘기지 않습니다. 반드시
    :class:`CalculationMethod`를 넘기며, repository가 그 method에 이미 연결된 ID와
    functional/D3 조건을 함께 확인합니다.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        """reference YAML을 한 번 읽고 전체 schema와 값을 검증한다."""

        self.path = (
            default_reference_energy_path()
            if path is None
            else Path(path).expanduser().resolve()
        )
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._sha256 = file_sha256(self.path)
        self._sets = MappingProxyType(self._load_and_validate())

    def _load_and_validate(self) -> dict[str, Mapping[str, Any]]:
        """YAML의 모든 set을 검사하고 내부 읽기 전용 mapping의 원본을 반환한다."""

        document = load_yaml_mapping(self.path)
        if document.get("schema_version") != 3:
            raise ValueError(
                "unsupported adsorbate reference schema_version: "
                f"{document.get('schema_version')!r}"
            )
        if document.get("units") != "eV":
            raise ValueError("adsorbate reference energy units must be exactly 'eV'")
        raw_sets = document.get("reference_sets")
        if not isinstance(raw_sets, dict) or not raw_sets:
            raise ValueError("reference YAML must contain a non-empty reference_sets mapping")

        validated: dict[str, Mapping[str, Any]] = {}
        for raw_id, raw_values in raw_sets.items():
            if not isinstance(raw_id, str) or not raw_id:
                raise ValueError("reference set IDs must be non-empty strings")
            if not isinstance(raw_values, dict):
                raise ValueError(f"reference set {raw_id!r} must be a mapping")
            keys = set(raw_values)
            missing = sorted(_REFERENCE_FIELDS.difference(keys))
            unknown = sorted(keys.difference(_REFERENCE_FIELDS))
            if missing or unknown:
                raise ValueError(
                    f"reference set {raw_id!r} has missing={missing}, unknown={unknown}"
                )
            if raw_values["energy_model"] != "element_sum":
                raise ValueError(
                    f"reference set {raw_id!r} uses unsupported energy_model "
                    f"{raw_values['energy_model']!r}"
                )
            if raw_values["missing_element_policy"] != "raise":
                raise ValueError(
                    f"reference set {raw_id!r} must use missing_element_policy='raise'"
                )

            functional = raw_values["functional"]
            if not isinstance(functional, str) or not functional.strip():
                raise TypeError(
                    f"reference set {raw_id!r} requires a non-empty functional string"
                )
            dispersion = raw_values["dispersion"]
            d3_values = (
                raw_values["d3_damping"],
                raw_values["d3_xc"],
                raw_values["d3_three_body"],
            )
            if dispersion is None:
                if any(value is not None for value in d3_values):
                    raise ValueError(
                        f"reference set {raw_id!r} must use null D3 fields when "
                        "dispersion is null"
                    )
            elif dispersion == "d3":
                damping, d3_xc, three_body = d3_values
                if not isinstance(damping, str) or not damping.strip():
                    raise TypeError(
                        f"reference set {raw_id!r} requires non-empty d3_damping"
                    )
                if not isinstance(d3_xc, str) or not d3_xc.strip():
                    raise TypeError(
                        f"reference set {raw_id!r} requires non-empty d3_xc"
                    )
                if not isinstance(three_body, bool):
                    raise TypeError(
                        f"reference set {raw_id!r} requires boolean d3_three_body"
                    )
            else:
                raise ValueError(
                    f"reference set {raw_id!r} uses unsupported dispersion "
                    f"{dispersion!r}"
                )

            if not isinstance(raw_values["provenance"], dict):
                raise TypeError(
                    f"reference set {raw_id!r} provenance must be a mapping"
                )

            energies = raw_values["element_energies_eV"]
            if not isinstance(energies, dict) or not energies:
                raise ValueError(
                    f"reference set {raw_id!r} requires element_energies_eV"
                )
            normalized_energies: dict[str, float] = {}
            for symbol, raw_energy in energies.items():
                if symbol not in atomic_numbers:
                    raise ValueError(
                        f"reference set {raw_id!r} contains unknown element {symbol!r}"
                    )
                if isinstance(raw_energy, bool):
                    raise TypeError(
                        f"reference energy for {symbol} in {raw_id!r} must be numeric"
                    )
                energy = float(raw_energy)
                if not np.isfinite(energy):
                    raise ValueError(
                        f"reference energy for {symbol} in {raw_id!r} must be finite"
                    )
                normalized_energies[str(symbol)] = energy

            normalized = dict(raw_values)
            normalized["element_energies_eV"] = MappingProxyType(
                normalized_energies
            )
            validated[raw_id] = MappingProxyType(normalized)
        return validated

    @property
    def sha256(self) -> str:
        """현재 reference YAML의 SHA-256을 반환한다."""

        return self._sha256

    @property
    def ids(self) -> tuple[str, ...]:
        """사용 가능한 reference set ID를 오름차순 tuple로 반환한다."""

        return tuple(sorted(self._sets))

    @staticmethod
    def _compatibility_values(method: CalculationMethod) -> dict[str, Any]:
        """CalculationMethod에서 reference 호환성에 필요한 필드만 반환한다."""

        return {
            "functional": method.functional,
            "dispersion": method.dispersion,
            "d3_damping": method.d3_damping,
            "d3_xc": method.d3_xc,
            "d3_three_body": method.d3_three_body,
        }

    def get_for_method(
        self,
        method: CalculationMethod,
        adsorbate: Adsorbate,
    ) -> AdsorbateReferenceEnergy:
        """method가 지정한 reference set으로 Adsorbate 기준 에너지를 계산한다.

        입력값
        ------
        method
            :class:`CalculationMethodRegistry`에서 조회한 계산 방법입니다.
        adsorbate
            원소 조성을 읽을 ARCAS Adsorbate입니다.

        반환값
        ------
        총 energy, 조성, 실제 원소별 값과 YAML checksum을 담은
        :class:`AdsorbateReferenceEnergy`입니다.

        오류
        ----
        method와 reference set의 functional/D3 조건이 다르거나 Adsorbate가 미등록
        원소를 포함하면 다른 값으로 대체하지 않고 ``ValueError``를 냅니다.
        """

        if not isinstance(method, CalculationMethod):
            raise TypeError("method must be CalculationMethod")
        if not isinstance(adsorbate, Adsorbate):
            raise TypeError("adsorbate must be Adsorbate")
        try:
            if method.adsorbate_reference_set_id is None:
                raise ValueError(
                    f"CalculationMethod {method.method_id!r} has no adsorbate reference "
                    "set and cannot be used for adsorption energies; it is registered "
                    "for bulk-only calculations"
                )
            reference_set = self._sets[method.adsorbate_reference_set_id]
        except KeyError as exc:
            raise KeyError(
                "CalculationMethod references an unknown adsorbate reference set: "
                f"{method.adsorbate_reference_set_id!r}"
            ) from exc

        expected = self._compatibility_values(method)
        mismatches = {
            name: {"method": value, "reference_set": reference_set[name]}
            for name, value in expected.items()
            if reference_set[name] != value
        }
        if mismatches:
            raise ValueError(
                "CalculationMethod and adsorbate reference set are incompatible: "
                f"{mismatches}"
            )

        symbols = adsorbate.to_atoms(copy=False).get_chemical_symbols()
        counts = Counter(symbols)
        ordered_symbols = sorted(counts, key=lambda symbol: atomic_numbers[symbol])
        energies: Mapping[str, float] = reference_set["element_energies_eV"]
        missing = [symbol for symbol in ordered_symbols if symbol not in energies]
        if missing:
            raise ValueError(
                f"calculation method {method.method_id!r} cannot evaluate adsorbate "
                f"reference energy; set {method.adsorbate_reference_set_id!r} has no "
                f"values for elements {missing}"
            )

        element_counts = tuple(
            (symbol, int(counts[symbol])) for symbol in ordered_symbols
        )
        element_energies = tuple(
            (symbol, float(energies[symbol])) for symbol in ordered_symbols
        )
        contributions = tuple(
            (symbol, int(counts[symbol]) * float(energies[symbol]))
            for symbol in ordered_symbols
        )
        total = math.fsum(value for _symbol, value in contributions)
        return AdsorbateReferenceEnergy(
            reference_set_id=method.adsorbate_reference_set_id,
            total_energy_eV=total,
            element_counts=element_counts,
            element_reference_energies_eV=element_energies,
            element_contributions_eV=contributions,
            lookup_sha256=self.sha256,
        )
