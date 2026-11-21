"""Electrocatalysis workflow가 순수 물성 결과를 저장하고 plots로 그림을 맡기는지 검사한다."""

from __future__ import annotations

import json

import pytest
import yaml

from arcas.workflows.electrocatalysis_run import run_electrocatalysis

_SHEET_FILES = [
    "free_energy_diagram.csv",
    "free_energy_diagram.pdf",
    "free_energy_diagram.png",
    "free_energy_diagram.svg",
    "free_energy_diagram_description.md",
    "free_energy_diagram_provenance.json",
]


@pytest.fixture(autouse=True)
def _font_available():
    """Arial이 없는 서버에서는 그림 생성이 의도대로 실패하므로 건너뛴다."""
    from arcas.plots.plot_config import SheetConfig
    from arcas.plots.sheet import style_context

    try:
        with style_context(SheetConfig.from_yaml()):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")


def test_run_electrocatalysis_writes_one_compact_yaml_and_one_3x2_plot(
    tmp_path,
) -> None:
    output = tmp_path / "electrocatalysis"
    result = run_electrocatalysis(
        {"H": -0.1, "O": 2.0, "OH": 1.0, "OOH": 3.5},
        output_directory=output,
        method_id="oc20-d3",
        adsorbate_reference_set_id="rpbe_d3bj_rhe_refs_v1",
    )

    assert sorted(path.name for path in output.iterdir()) == sorted(
        ["electrocatalysis_result.yaml", *_SHEET_FILES]
    )
    assert (output / "free_energy_diagram.png").stat().st_size > 0
    provenance = json.loads(
        (output / "free_energy_diagram_provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["context"]["provenance"] == {
        "method_id": "oc20-d3",
        "adsorbate_reference_set_id": "rpbe_d3bj_rhe_refs_v1",
    }
    assert "pds_arrow_color" in provenance["context"]["diagram_config"]

    document = yaml.safe_load(
        (output / "electrocatalysis_result.yaml").read_text(encoding="utf-8")
    )
    assert document["correction_source"] == "user_provided"
    assert document["overpotential_unit"] == "V"
    assert document["overpotentials"] == result.overpotentials()
    assert document["provenance"] == {
        "method_id": "oc20-d3",
        "adsorbate_reference_set_id": "rpbe_d3bj_rhe_refs_v1",
    }
    assert set(document["free_energy_paths"]) == {"her", "oer", "orr"}
    assert all(
        set(document["free_energy_paths"][reaction]) == {"solv", "nonsolv"}
        for reaction in ("her", "oer", "orr")
    )
    # 과전압은 top-level mapping에 한 번만 기록하고 path마다 반복하지 않는다.
    assert all(
        "overpotential_V" not in document["free_energy_paths"][reaction][correction]
        for reaction in ("her", "oer", "orr")
        for correction in ("solv", "nonsolv")
    )


def test_run_electrocatalysis_without_hydrogen_writes_2x2_plot_and_her_free_yaml(
    tmp_path,
) -> None:
    """H가 없으면 HER 행·키만 빠지고 나머지 저장 계약은 그대로여야 한다."""

    output = tmp_path / "electrocatalysis"
    result = run_electrocatalysis(
        {"O": 2.0, "OH": 1.0, "OOH": 3.5},
        output_directory=output,
        method_id="oc20-d3",
    )

    csv_text = (output / "free_energy_diagram.csv").read_text(encoding="utf-8")
    assert "her" not in csv_text
    document = yaml.safe_load(
        (output / "electrocatalysis_result.yaml").read_text(encoding="utf-8")
    )
    assert list(document["inputs"]["adsorption_energies_eV"]) == ["O", "OH", "OOH"]
    assert document["overpotentials"] == result.overpotentials()
    assert not any("her" in name for name in document["overpotentials"])
    assert set(document["free_energy_paths"]) == {"oer", "orr"}
    assert all(
        list(document["corrected_adsorption_free_energies_eV"][correction])
        == ["O", "OH", "OOH"]
        for correction in ("solv", "nonsolv")
    )


def test_run_electrocatalysis_refuses_to_overwrite_results(tmp_path) -> None:
    output = tmp_path / "electrocatalysis"
    energies = {"H": -0.1, "O": 2.0, "OH": 1.0, "OOH": 3.5}
    run_electrocatalysis(energies, output_directory=output)

    with pytest.raises(FileExistsError, match="already exists"):
        run_electrocatalysis(energies, output_directory=output)
