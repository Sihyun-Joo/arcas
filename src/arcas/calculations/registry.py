"""사람이 선택한 method ID를 구체적인 계산 방법으로 조회한다."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.config import default_config_path, file_sha256, load_yaml_mapping


_METHOD_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_METHOD_FIELDS = {
    "functional",
    "model_artifact_id",
    "modal",
    "dispersion",
    "d3_damping",
    "d3_xc",
    "d3_three_body",
    "adsorbate_reference_set_id",
}


@dataclass(frozen=True, slots=True)
class CalculationMethod:
    """ARCAS에서 사용할 계산 방법 하나를 나타내는 읽기 전용 객체.

    입력값
    ------
    method_id
        사용자가 선택하는 짧은 이름입니다. 현재 일반/흡착 계산용 ``"oc20"``,
        ``"oc20-d3"``와 bulk energy-above-hull 전용 ``"mpa"``가 등록되어 있습니다.
    functional
        모델과 dispersion이 나타내는 exchange-correlation functional 이름입니다.
    model_artifact_id
        ``resources/artifacts.yaml``에서 모델 checkpoint를 찾을 ID입니다.
    modal
        multi-modal 모델에서 사용할 head 이름입니다.
    dispersion
        dispersion을 쓰지 않으면 ``None``, 현재 지원하는 경우에는 ``"d3"``입니다.
    d3_damping, d3_xc, d3_three_body
        D3를 사용할 때 필요한 조건입니다. dispersion이 없으면 모두 ``None``입니다.
    adsorbate_reference_set_id
        이 방법과 함께 사용해야 하는 adsorbate reference set ID입니다. 사용자가
        별도로 선택하는 옵션이 아닙니다. 흡착 계산에 쓰지 않는 method(예: bulk
        energy-above-hull 전용 ``mpa``)는 ``None``입니다. ``None``인 method로 흡착종
        기준 에너지를 조회하면 다른 값으로 대체하지 않고 오류가 납니다.

    기능
    ----
    실제 calculator를 만들거나 energy를 계산하지 않습니다. YAML의 한 method가
    모순되지 않는지 검사하고 이후 calculator·Calculation 계층에 전달할 값을
    보존합니다.
    """

    method_id: str
    functional: str
    model_artifact_id: str
    # multi-modal checkpoint(omni)의 modal 이름. SevenNet-0처럼 단일-모달 모델은 None이다.
    modal: str | None
    dispersion: str | None
    d3_damping: str | None
    d3_xc: str | None
    d3_three_body: bool | None
    adsorbate_reference_set_id: str | None

    def __post_init__(self) -> None:
        """method ID와 dispersion 관련 필드 조합을 생성 즉시 검사한다."""

        if not isinstance(self.method_id, str):
            raise TypeError("method_id must be a string")
        if not _METHOD_ID.fullmatch(self.method_id):
            raise ValueError(
                "method_id must use lowercase letters, numbers and hyphens: "
                f"{self.method_id!r}"
            )
        text_fields = {
            "functional": self.functional,
            "model_artifact_id": self.model_artifact_id,
        }
        # 단일-모달 모델(zero)은 modal이 없다. 값이 있으면 비어 있지 않은 문자열이어야 한다.
        if self.modal is not None:
            text_fields["modal"] = self.modal
        # 흡착에 쓰지 않는 method(예: bulk EAH 전용 mpa)는 reference set 이 없어도 된다.
        # 값이 있으면 문자열이어야 하고, 비어 있는 문자열은 허용하지 않는다.
        if self.adsorbate_reference_set_id is not None:
            text_fields["adsorbate_reference_set_id"] = self.adsorbate_reference_set_id
        wrong_types = [
            name for name, value in text_fields.items() if not isinstance(value, str)
        ]
        if wrong_types:
            raise TypeError(
                f"calculation method fields must be strings: {wrong_types}"
            )
        empty = [
            name for name, value in text_fields.items() if not value.strip()
        ]
        if empty:
            raise ValueError(f"calculation method fields cannot be empty: {empty}")

        if self.dispersion is None:
            d3_values = (self.d3_damping, self.d3_xc, self.d3_three_body)
            if any(value is not None for value in d3_values):
                raise ValueError(
                    "D3 fields must all be null when dispersion is null"
                )
            return
        if not isinstance(self.dispersion, str):
            raise TypeError("dispersion must be a string or null")
        if self.dispersion != "d3":
            raise ValueError(
                f"unsupported dispersion {self.dispersion!r}; currently only 'd3' is registered"
            )
        if self.d3_damping is None or self.d3_xc is None:
            raise ValueError("D3 requires non-empty d3_damping and d3_xc")
        if not isinstance(self.d3_damping, str) or not isinstance(self.d3_xc, str):
            raise TypeError("D3 requires d3_damping and d3_xc to be strings")
        if not self.d3_damping.strip() or not self.d3_xc.strip():
            raise ValueError("D3 requires non-empty d3_damping and d3_xc")
        if not isinstance(self.d3_three_body, bool):
            raise TypeError("D3 requires d3_three_body to be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """Calculation/Run provenance에 저장할 평평한 dictionary를 반환한다."""

        return {
            "method_id": self.method_id,
            "functional": self.functional,
            "model_artifact_id": self.model_artifact_id,
            "modal": self.modal,
            "dispersion": self.dispersion,
            "d3_damping": self.d3_damping,
            "d3_xc": self.d3_xc,
            "d3_three_body": self.d3_three_body,
            "adsorbate_reference_set_id": self.adsorbate_reference_set_id,
        }


class CalculationMethodRegistry:
    """versioned YAML에 등록된 CalculationMethod 목록.

    ``from_yaml()``이 파일을 한 번 읽고 모든 항목을 검사합니다. ``get(method_id)``은
    이미 생성된 immutable :class:`CalculationMethod`를 반환하므로 각 계산마다 YAML을
    다시 읽지 않습니다.
    """

    def __init__(
        self,
        methods: Mapping[str, CalculationMethod],
        *,
        source_path: Path,
        source_sha256: str,
    ) -> None:
        """검증된 method mapping과 그 출처를 보관한다."""

        if not methods:
            raise ValueError("CalculationMethodRegistry cannot be empty")
        self._methods = MappingProxyType(dict(methods))
        self.source_path = source_path
        self.source_sha256 = source_sha256

    @classmethod
    def from_yaml(
        cls,
        path: str | Path | None = None,
    ) -> "CalculationMethodRegistry":
        """YAML을 읽어 전체 calculation method registry를 반환한다.

        입력 ``path``를 생략하면
        ``configs/methods/calculation_methods.yaml``을 읽습니다. 반환 객체는 같은 실행
        전체에서 공유할 수 있습니다.
        """

        source = (
            default_config_path("methods/calculation_methods.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError(
                "unsupported calculation method schema_version: "
                f"{document.get('schema_version')!r}"
            )
        raw_methods = document.get("calculation_methods")
        if not isinstance(raw_methods, dict) or not raw_methods:
            raise ValueError("YAML must contain a non-empty calculation_methods mapping")

        methods: dict[str, CalculationMethod] = {}
        for raw_id, raw_values in raw_methods.items():
            if not isinstance(raw_id, str):
                raise TypeError("calculation method IDs must be strings")
            method_id = raw_id
            if not isinstance(raw_values, dict):
                raise ValueError(f"calculation method {method_id!r} must be a mapping")
            keys = set(raw_values)
            missing = sorted(_METHOD_FIELDS.difference(keys))
            unknown = sorted(keys.difference(_METHOD_FIELDS))
            if missing or unknown:
                raise ValueError(
                    f"calculation method {method_id!r} has missing={missing}, unknown={unknown}"
                )
            method = CalculationMethod(method_id=method_id, **dict(raw_values))
            methods[method_id] = method

        return cls(methods, source_path=source, source_sha256=file_sha256(source))

    @property
    def ids(self) -> tuple[str, ...]:
        """등록된 method ID를 오름차순 tuple로 반환한다."""

        return tuple(sorted(self._methods))

    def get(self, method_id: str) -> CalculationMethod:
        """method ID 하나를 조회한다. 없는 이름을 다른 방법으로 대체하지 않는다."""

        if not isinstance(method_id, str):
            raise TypeError("method_id must be a string")
        try:
            return self._methods[method_id]
        except KeyError as exc:
            raise KeyError(
                f"unknown calculation method {method_id!r}; available={self.ids}"
            ) from exc
