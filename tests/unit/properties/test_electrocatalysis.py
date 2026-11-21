"""HER/OER/ORR 자유에너지와 과전압의 부호·단위 계약을 고정한다."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from arcas.properties.electrocatalysis import calculate_overpotentials
from arcas.properties.property_config import (
    AdsorbateFreeEnergyCorrections,
    ElectrocatalysisConfig,
)


@pytest.fixture
def config() -> ElectrocatalysisConfig:
    """실제 기본 YAML을 읽어 테스트와 production 설정의 분리를 막는다."""

    return ElectrocatalysisConfig.from_yaml()


@pytest.fixture
def adsorption_energies() -> dict[str, float]:
    """손으로 각 단계 자유에너지를 검산하기 쉬운 합성 입력."""

    return {"H": -0.1, "O": 2.0, "OH": 1.0, "OOH": 3.5}


def test_default_config_preserves_approved_corrections(
    config: ElectrocatalysisConfig,
) -> None:
    assert config.correction_source == "user_provided"
    assert config.solv.as_dict() == {
        "H": 0.24,
        "O": 0.07,
        "OH": -0.15,
        "OOH": 0.19,
    }
    assert config.nonsolv.as_dict() == {
        "H": 0.24,
        "O": 0.07,
        "OH": 0.35,
        "OOH": 0.44,
    }
    assert config.ooh_oh_scaling_eV == 3.2
    assert config.equilibrium_potential("her") == 0.0
    assert config.equilibrium_potential("oer") == config.equilibrium_potential("orr")
    # 그림 스타일은 더 이상 물리 설정이 소유하지 않는다(configs/plots/electrocatalysis.yaml).
    assert not hasattr(config, "font_size")
    with pytest.raises(FrozenInstanceError):
        config.correction_source = "x"  # type: ignore[misc]
    with pytest.raises(ValueError, match="tolerance"):
        replace(config, free_energy_sum_tolerance_eV=float("nan"))
    with pytest.raises(ValueError, match="ooh_oh_scaling_eV"):
        replace(config, ooh_oh_scaling_eV=0.0)
    with pytest.raises(ValueError, match="unknown electrocatalysis reaction"):
        config.equilibrium_potential("co2rr")


def test_schema3_snapshot_with_diagram_section_still_loads(tmp_path) -> None:
    """배포된 campaign snapshot(schema 3, diagram 절 포함)의 물리 값을 그대로 읽어야 한다."""

    import yaml

    default = ElectrocatalysisConfig.from_yaml()
    document = {
        "schema_version": 3,
        "electrocatalysis": {
            "correction_source": "user_provided",
            "equilibrium_potentials_V": {"her": 0.0, "oer_orr": 1.23},
            "free_energy_corrections_eV": {
                "solv": default.solv.as_dict(),
                "nonsolv": default.nonsolv.as_dict(),
            },
            "free_energy_sum_tolerance_eV": 1.0e-10,
        },
        "diagram": {"dpi": 300, "font_size": 13.0},
    }
    path = tmp_path / "electrocatalysis.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    legacy = ElectrocatalysisConfig.from_yaml(path)
    assert legacy.solv == default.solv
    assert legacy.ooh_oh_scaling_eV == default.ooh_oh_scaling_eV
    document["schema_version"] = 4
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="schema 4"):
        ElectrocatalysisConfig.from_yaml(path)


def test_calculate_all_six_overpotentials(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    result = calculate_overpotentials(adsorption_energies, config=config)

    # solv: G_H=0.14, G_OH=0.85, G_O=2.07, G_OOH=3.69
    # OER steps=[0.85, 1.22, 1.62, 1.23]
    assert result.overpotential_her_solv == pytest.approx(0.14)
    assert result.overpotential_oer_solv == pytest.approx(1.62 - 1.23)
    assert result.overpotential_orr_solv == pytest.approx(1.23 - 0.85)

    # nonsolv: G_H=0.14, G_OH=1.35, G_O=2.07, G_OOH=3.94
    # OER steps=[1.35, 0.72, 1.87, 0.98]
    assert result.overpotential_her_nonsolv == pytest.approx(0.14)
    assert result.overpotential_oer_nonsolv == pytest.approx(1.87 - 1.23)
    assert result.overpotential_orr_nonsolv == pytest.approx(1.23 - 0.72)
    assert [(path.reaction, path.correction) for path in result.paths] == [
        ("her", "solv"),
        ("her", "nonsolv"),
        ("oer", "solv"),
        ("oer", "nonsolv"),
        ("orr", "solv"),
        ("orr", "nonsolv"),
    ]


def test_ideal_her_oer_orr_have_zero_thermodynamic_overpotential(
    config: ElectrocatalysisConfig,
) -> None:
    zero = AdsorbateFreeEnergyCorrections(0.0, 0.0, 0.0, 0.0)
    ideal = replace(config, solv=zero, nonsolv=zero)
    result = calculate_overpotentials(
        {"H": 0.0, "OH": 1.23, "O": 2.46, "OOH": 3.69},
        config=ideal,
    )

    assert result.overpotentials() == pytest.approx(
        {name: 0.0 for name in result.overpotentials()}
    )


def test_orr_is_the_exact_reverse_of_oer(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    result = calculate_overpotentials(adsorption_energies, config=config)
    for correction in ("solv", "nonsolv"):
        oer = result.path("oer", correction)
        orr = result.path("orr", correction)
        assert orr.state_labels == tuple(reversed(oer.state_labels))
        assert orr.step_free_energies_at_zero_V_eV == pytest.approx(
            tuple(-value for value in reversed(oer.step_free_energies_at_zero_V_eV))
        )
        assert orr.potential_slopes_e == pytest.approx((0.0, 1.0, 2.0, 3.0, 4.0))
        assert orr.limiting_potential_V == pytest.approx(
            min(oer.step_free_energies_at_zero_V_eV)
        )


def test_oer_steps_sum_to_four_times_equilibrium_potential(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    result = calculate_overpotentials(adsorption_energies, config=config)
    expected = 4.0 * config.oer_orr_equilibrium_potential_V
    for correction in ("solv", "nonsolv"):
        path = result.path("oer", correction)
        assert sum(path.step_free_energies_at_zero_V_eV) == pytest.approx(expected)


@pytest.mark.parametrize("g_h", [-0.8, 0.8])
def test_her_uses_absolute_hydrogen_free_energy(
    config: ElectrocatalysisConfig,
    g_h: float,
) -> None:
    # solv H correction이 0.24 eV이므로 E_ads를 빼서 원하는 G_H를 직접 만든다.
    energies = {"H": g_h - config.solv.h_eV, "O": 2.0, "OH": 1.0, "OOH": 3.5}
    result = calculate_overpotentials(energies, config=config)
    path = result.path("her", "solv")
    assert path.overpotential_V == pytest.approx(0.8)
    assert path.step_free_energies_at_zero_V_eV == pytest.approx((g_h, -g_h))


def test_potential_dependence_uses_reaction_direction(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    result = calculate_overpotentials(adsorption_energies, config=config)
    potential = config.oer_orr_equilibrium_potential_V
    oer = result.path("oer", "solv")
    orr = result.path("orr", "solv")
    assert oer.free_energies_at_potential(potential) == pytest.approx(
        tuple(
            energy - index * potential
            for index, energy in enumerate(oer.free_energies_at_zero_V_eV)
        )
    )
    assert orr.free_energies_at_potential(potential) == pytest.approx(
        tuple(
            energy + index * potential
            for index, energy in enumerate(orr.free_energies_at_zero_V_eV)
        )
    )


def test_hydrogen_is_optional_and_only_her_is_omitted(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    without_h = {
        label: value for label, value in adsorption_energies.items() if label != "H"
    }
    result = calculate_overpotentials(without_h, config=config)

    assert result.reactions == ("oer", "orr")
    assert result.overpotential_her_solv is None
    assert result.overpotential_her_nonsolv is None
    assert set(result.overpotentials()) == {
        "overpotential_oer_solv",
        "overpotential_oer_nonsolv",
        "overpotential_orr_solv",
        "overpotential_orr_nonsolv",
    }
    assert [(path.reaction, path.correction) for path in result.paths] == [
        ("oer", "solv"),
        ("oer", "nonsolv"),
        ("orr", "solv"),
        ("orr", "nonsolv"),
    ]
    assert set(result.to_dict()["free_energy_paths"]) == {"oer", "orr"}
    assert list(result.corrected_adsorption_free_energies("solv")) == ["O", "OH", "OOH"]
    with pytest.raises(ValueError, match="no free-energy path"):
        result.path("her", "solv")


def test_oer_and_orr_do_not_depend_on_hydrogen(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    """H를 빼도 OER/ORR 경로와 과전압이 byte 단위로 같아야 기존 호출자가 영향을 받지 않는다."""

    with_h = calculate_overpotentials(adsorption_energies, config=config)
    without_h = calculate_overpotentials(
        {label: value for label, value in adsorption_energies.items() if label != "H"},
        config=config,
    )

    for reaction in ("oer", "orr"):
        for correction in ("solv", "nonsolv"):
            assert without_h.path(reaction, correction) == with_h.path(
                reaction, correction
            )
    assert without_h.overpotentials() == {
        name: value
        for name, value in with_h.overpotentials().items()
        if "her" not in name
    }
    assert without_h.corrected_adsorption_free_energies("nonsolv") == {
        label: value
        for label, value in with_h.corrected_adsorption_free_energies("nonsolv").items()
        if label != "H"
    }


def test_result_rejects_her_field_and_her_path_mismatch(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    with_h = calculate_overpotentials(adsorption_energies, config=config)
    with pytest.raises(ValueError, match="HER overpotentials"):
        replace(with_h, overpotential_her_solv=None)
    without_h = calculate_overpotentials(
        {label: value for label, value in adsorption_energies.items() if label != "H"},
        config=config,
    )
    with pytest.raises(ValueError, match="HER overpotentials"):
        replace(without_h, overpotential_her_nonsolv=0.1)


@pytest.mark.parametrize(
    "energies, message",
    [
        ({"H": 0.0, "O": 0.0, "OH": 0.0}, "requires O, OH and OOH"),
        ({"O": 0.0, "OOH": 0.0}, "requires O, OH and OOH"),
        (
            {"H": 0.0, "O": 0.0, "OH": 0.0, "OOH": 0.0, "CO": 0.0},
            "requires O, OH and OOH",
        ),
        ({"H": float("nan"), "O": 0.0, "OH": 0.0, "OOH": 0.0}, "finite"),
    ],
)
def test_invalid_adsorption_energy_input_is_rejected(
    config: ElectrocatalysisConfig,
    energies: dict[str, float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        calculate_overpotentials(energies, config=config)


def test_volcano_limit_lines_match_scaling_relation(
    config: ElectrocatalysisConfig,
    adsorption_energies: dict[str, float],
) -> None:
    import numpy as np

    from arcas.properties.electrocatalysis import (
        volcano_apex,
        volcano_descriptor,
        volcano_overpotential,
    )

    c = config.ooh_oh_scaling_eV
    u = config.equilibrium_potential("oer")
    # OER 꼭대기 x = c/2에서 η = c/2 − U_eq, ORR 꼭대기 x = (4U − c)/2에서 η = U − x.
    assert volcano_apex("oer", config=config) == pytest.approx(c / 2)
    oer_top = volcano_overpotential([c / 2], "oer", config=config)[0]
    assert oer_top == pytest.approx(c / 2 - u)
    orr_x = volcano_apex("orr", config=config)
    orr_top = volcano_overpotential([orr_x], "orr", config=config)[0]
    assert orr_top == pytest.approx(u - orr_x)
    assert volcano_overpotential([-0.2, 0.3], "her", config=config) == pytest.approx(
        [0.2, 0.3]
    )
    # 한계선은 꼭대기에서 가장 낮다.
    x = np.linspace(0.0, 3.0, 61)
    assert volcano_overpotential(x, "oer", config=config).min() == pytest.approx(
        oer_top, abs=1e-12
    )

    result = calculate_overpotentials(adsorption_energies, config=config)
    solv = result.corrected_adsorption_free_energies("solv")
    assert volcano_descriptor(result, "oer", "solv") == pytest.approx(
        solv["O"] - solv["OH"]
    )
    assert volcano_descriptor(result, "orr", "solv") == pytest.approx(solv["OH"])
    without_h = calculate_overpotentials(
        {"O": 2.0, "OH": 1.0, "OOH": 3.5}, config=config
    )
    with pytest.raises(ValueError, match="no 'her' path"):
        volcano_descriptor(without_h, "her", "solv")
