from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from arcas.calculations import CalculationMethodRegistry


def test_registry_returns_explicit_immutable_methods() -> None:
    """Return currently approved three methods as read-only objects.

    mpa is dedicated to bulk energy-above-hull calculations. Since the hull reference uses
    PBE(+U) DFT, it does not support the PBE-trained mpa mode, and no reference set is available
    for adsorption.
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

    # HEC energy-force dedicated zero: SevenNet-0 is a single-modal system where modal is None.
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
    """Enable D3 and halt upon reading a YAML with missing detailed conditions."""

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
    """Convert YAML numbers or booleans to string settings silently is not performed."""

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
