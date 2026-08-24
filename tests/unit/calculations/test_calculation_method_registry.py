from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.calculations import CalculationMethodRegistry


def test_registry_returns_explicit_immutable_methods() -> None:
    """현재 승인된 세 method만 읽기 전용 객체로 반환한다.

    ``mpa``는 bulk energy-above-hull 전용이다. hull reference가 PBE(+U) DFT이므로 PBE를
    학습한 ``mpa`` modal을 쓰고, 흡착에 쓰지 않으므로 reference set이 없다.
    """

    registry = CalculationMethodRegistry.from_yaml()

    assert registry.ids == ("mpa", "oc20", "oc20-d3", "zero")
    mpa = registry.get("mpa")
    assert mpa.functional == "pbe"
    assert mpa.modal == "mpa"
    assert mpa.dispersion is None
    assert mpa.adsorbate_reference_set_id is None

    oc20 = registry.get("oc20")
    d3 = registry.get("oc20-d3")
    assert oc20.dispersion is None
    assert oc20.d3_damping is None
    assert d3.dispersion == "d3"
    assert d3.d3_damping == "bj"
    assert d3.d3_xc == "rpbe"
    assert d3.d3_three_body is False
    assert d3.model_artifact_id == "sevennet_omni"
    assert d3.modal == "oc20"
    assert d3.adsorbate_reference_set_id == "rpbe_d3bj_rhe_refs_v1"
    assert len(registry.source_sha256) == 64

    # HEC energy-force 전용 zero: SevenNet-0은 단일-모달이라 modal이 None이다.
    zero = registry.get("zero")
    assert zero.functional == "pbe"
    assert zero.modal is None
    assert zero.dispersion is None
    assert zero.model_artifact_id == "sevennet_zero"
    assert zero.adsorbate_reference_set_id is None

    with pytest.raises(FrozenInstanceError):
        d3.modal = "changed"  # type: ignore[misc]


def test_unknown_method_is_not_replaced_by_a_default() -> None:
    registry = CalculationMethodRegistry.from_yaml()

    with pytest.raises(KeyError, match="unknown calculation method"):
        registry.get("unknown")


def test_registry_rejects_incomplete_d3_yaml(tmp_path) -> None:
    """D3를 켜고 세부 조건을 누락한 YAML은 읽는 시점에 중단한다."""

    path = tmp_path / "methods.yaml"
    path.write_text(
        """\
schema_version: 1
calculation_methods:
  broken-d3:
    functional: rpbe
    model_artifact_id: sevennet_omni
    modal: oc20
    dispersion: d3
    d3_damping: null
    d3_xc: rpbe
    d3_three_body: false
    adsorbate_reference_set_id: test_refs_v1
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="d3_damping"):
        CalculationMethodRegistry.from_yaml(path)


def test_registry_rejects_non_string_method_fields(tmp_path) -> None:
    """YAML 숫자나 bool이 문자열 설정으로 조용히 변환되지 않는다."""

    path = tmp_path / "methods.yaml"
    path.write_text(
        """\
schema_version: 1
calculation_methods:
  rpbe:
    functional: true
    model_artifact_id: sevennet_omni
    modal: oc20
    dispersion: null
    d3_damping: null
    d3_xc: null
    d3_three_body: null
    adsorbate_reference_set_id: test_refs_v1
""",
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="must be strings"):
        CalculationMethodRegistry.from_yaml(path)
