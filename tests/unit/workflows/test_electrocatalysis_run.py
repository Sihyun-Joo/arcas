"""Electrocatalysis workflow가 순수 물성 결과만 저장·시각화하는지 검사한다."""

from __future__ import annotations

import pytest
import yaml

from arcas.workflows.electrocatalysis_run import run_electrocatalysis


def test_run_electrocatalysis_writes_one_compact_yaml_and_one_3x2_plot(
    tmp_path,
    monkeypatch,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.axes import Axes

    original_subplots = plt.subplots
    original_text = Axes.text
    original_annotate = Axes.annotate
    axes_shapes: list[tuple[int, ...]] = []
    annotation_layouts: list[tuple[float, float, str]] = []
    annotation_texts: list[str] = []
    pds_arrows: list[
        tuple[tuple[float, float], tuple[float, float], dict[str, object]]
    ] = []

    def recording_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        axes_shapes.append(tuple(axes.shape))
        return figure, axes

    def recording_text(self, x, y, text, *args, **kwargs):
        if str(text).startswith("η ="):
            annotation_layouts.append((float(x), float(y), str(kwargs["va"])))
            annotation_texts.append(str(text))
        return original_text(self, x, y, text, *args, **kwargs)

    def recording_annotate(self, text, *args, **kwargs):
        if text == "" and "arrowprops" in kwargs:
            pds_arrows.append(
                (
                    tuple(kwargs["xytext"]),
                    tuple(kwargs["xy"]),
                    dict(kwargs["arrowprops"]),
                )
            )
        return original_annotate(self, text, *args, **kwargs)

    monkeypatch.setattr(plt, "subplots", recording_subplots)
    monkeypatch.setattr(Axes, "text", recording_text)
    monkeypatch.setattr(Axes, "annotate", recording_annotate)
    output = tmp_path / "electrocatalysis"
    result = run_electrocatalysis(
        {"H": -0.1, "O": 2.0, "OH": 1.0, "OOH": 3.5},
        output_directory=output,
        method_id="oc20-d3",
        adsorbate_reference_set_id="rpbe_d3bj_rhe_refs_v1",
    )

    assert axes_shapes == [(3, 2)]
    assert annotation_layouts == [
        (0.02, 0.98, "top"),
        (0.02, 0.98, "top"),
        (0.02, 0.98, "top"),
        (0.02, 0.98, "top"),
        (0.02, 0.02, "bottom"),
        (0.02, 0.02, "bottom"),
    ]
    assert all("U_L" not in text for text in annotation_texts)
    assert all("$U_{\\mathrm{L}}$" in text for text in annotation_texts[2:])
    # 합성 입력에서 OER 두 조건의 PDS는 세 번째 단계, ORR solv/nonsolv의 PDS는 각각
    # 네 번째/세 번째 단계다. 화살표 시작·끝 x좌표로 실제 connector 선택까지 고정한다.
    assert [(start[0], end[0]) for start, end, _ in pds_arrows] == [
        (2.31, 2.69),
        (2.31, 2.69),
        (3.31, 3.69),
        (2.31, 2.69),
    ]
    assert all(
        arrow
        == {
            "arrowstyle": "-|>",
            "color": "red",
            "linewidth": 2.0,
            "mutation_scale": 14.0,
        }
        for _, _, arrow in pds_arrows
    )
    assert sorted(path.name for path in output.iterdir()) == [
        "electrocatalysis_result.yaml",
        "free_energy_diagram.png",
    ]
    assert (output / "free_energy_diagram.png").stat().st_size > 0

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
    monkeypatch,
) -> None:
    """H가 없으면 HER 행·키만 빠지고 나머지 저장 계약은 그대로여야 한다."""

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    original_subplots = plt.subplots
    axes_shapes: list[tuple[int, ...]] = []

    def recording_subplots(*args, **kwargs):
        figure, axes = original_subplots(*args, **kwargs)
        axes_shapes.append(tuple(axes.shape))
        return figure, axes

    monkeypatch.setattr(plt, "subplots", recording_subplots)
    output = tmp_path / "electrocatalysis"
    result = run_electrocatalysis(
        {"O": 2.0, "OH": 1.0, "OOH": 3.5},
        output_directory=output,
        method_id="oc20-d3",
    )

    assert axes_shapes == [(2, 2)]
    assert (output / "free_energy_diagram.png").stat().st_size > 0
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
