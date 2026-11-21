"""HER/OER/ORR 자유에너지 도식과 volcano 그림.

입력은 ``properties``가 이미 계산한 :class:`ElectrocatalysisResult`다. 전위에 따른 자유에너지,
과전압, volcano 한계선은 모두 :mod:`arcas.properties.electrocatalysis`가 계산하고 이 모듈은
배치하고 그리기만 한다. 저장은 workflow가 :func:`arcas.plots.sheet.save_sheet`로 한다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import (
    FreeEnergyDiagramConfig,
    SheetConfig,
    VolcanoConfig,
)
from arcas.plots.sheet import (
    PlotSheet,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.electrocatalysis import (
    ElectrocatalysisResult,
    volcano_apex,
    volcano_descriptor,
    volcano_overpotential,
)
from arcas.properties.property_config import ElectrocatalysisConfig

#: 자유에너지 도식의 열 순서. ``ElectrocatalysisResult``의 보정 조건 이름과 같다.
_CORRECTIONS = ("solv", "nonsolv")

#: 반응 이름의 그림 표기.
_REACTION_NAMES = {"her": "HER", "oer": "OER", "orr": "ORR"}

#: volcano 가로축 이름. 정의는 ``properties.volcano_descriptor``와 같아야 한다.
_DESCRIPTOR_LABELS = {
    "her": r"$\Delta G_\mathrm{H}$ (eV)",
    "oer": r"$\Delta G_\mathrm{O} - \Delta G_\mathrm{OH}$ (eV)",
    "orr": r"$\Delta G_\mathrm{OH}$ (eV)",
}

#: 상태 이름의 유니코드 첨자를 matplotlib 수식 첨자로 바꾸는 표. Arial에 첨자 글리프가
#: 없어도 아래·위첨자가 맞게 보이도록 한다(MANUAL Plot [6]).
_SCRIPT_GLYPHS = {
    **{chr(0x2080 + digit): f"$_{digit}$" for digit in range(10)},
    "⁺": "$^{+}$",
    "⁻": "$^{-}$",
}


def _script_label(label: str) -> str:
    """``O₂ + *`` 같은 상태 이름을 첨자가 맞는 그림용 문자열로 바꾼다."""
    return "".join(_SCRIPT_GLYPHS.get(character, character) for character in label)


def _draw_path(
    ax,
    energies_eV: tuple[float, ...],
    *,
    config: FreeEnergyDiagramConfig,
    color: str,
    label: str,
    pds_step_index: int | None = None,
):
    """각 상태는 수평 실선, 상태 사이는 점선 또는 PDS 화살표로 그린다.

    상태의 자유에너지는 그 intermediate가 머무는 plateau이므로 수평선으로 표시한다. 점선은
    계산한 transition-state barrier가 아니라 시각적 연결이다. PDS 화살표도 barrier가 아니라
    평형전위에서 가장 불리한 단계를 찾기 쉽게 표시할 뿐이다.
    """
    half = config.state_width_fraction / 2.0
    handle = None
    for index, energy in enumerate(energies_eV):
        (line,) = ax.plot(
            (index - half, index + half),
            (energy, energy),
            color=color,
            linewidth=config.state_line_width,
            solid_capstyle="butt",
            label=label if index == 0 else "_nolegend_",
        )
        handle = handle or line
        if index + 1 == len(energies_eV):
            continue
        start = (index + half, energy)
        end = (index + 1 - half, energies_eV[index + 1])
        if index == pds_step_index:
            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": config.pds_arrow_color,
                    "linewidth": config.pds_arrow_line_width,
                    "mutation_scale": config.pds_arrow_head_size,
                    "shrinkA": 0.0,
                    "shrinkB": 0.0,
                },
            )
        else:
            ax.plot(
                (start[0], end[0]),
                (start[1], end[1]),
                color=color,
                linestyle=config.connector_line_style,
                linewidth=config.connector_line_width,
            )
    return handle


def plot_free_energy_diagram(
    result: ElectrocatalysisResult,
    electrocatalysis_config: ElectrocatalysisConfig,
    *,
    config: FreeEnergyDiagramConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """반응을 행으로, solv/nonsolv를 열로 둔 자유에너지 도식 sheet를 만든다.

    입력값
    ------
    result
        :func:`arcas.properties.electrocatalysis.calculate_overpotentials`의 결과. H가 없으면
        HER 행이 빠져 2행이 된다.
    electrocatalysis_config
        평형전위를 읽는 물리 설정. 결과를 계산할 때 쓴 것과 같아야 한다.
    config, sheet_config
        그림 설정. ``None``이면 ``configs/plots/``의 기본값을 읽는다.

    기능
    ----
    같은 반응의 solv/nonsolv 패널만 y축을 공유한다. HER의 작은 에너지 차이가 OER/ORR의 큰
    축에 눌려 보이지 않는 것을 막으면서 두 보정 조건은 직접 비교할 수 있게 한다.

    반환값
    ------
    그림, 재현용 표(상태별 자유에너지), 설명을 담은 :class:`PlotSheet`.
    """
    config = config or FreeEnergyDiagramConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    reactions = result.reactions
    rows: list[dict[str, object]] = []
    legend: dict[str, object] = {}
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            len(reactions),
            len(_CORRECTIONS),
            height_mm=config.row_height_mm * len(reactions),
        )
        for row, reaction in enumerate(reactions):
            equilibrium = electrocatalysis_config.equilibrium_potential(reaction)
            potentials: list[tuple[float, str]] = []
            if config.show_zero_potential:
                potentials.append((0.0, config.zero_potential_color))
            # HER의 평형전위는 0 V이므로 같은 선을 두 번 그리지 않는다.
            if config.show_equilibrium_potential and not (
                config.show_zero_potential and equilibrium == 0.0
            ):
                potentials.append((equilibrium, config.equilibrium_potential_color))
            axes = sheet.axes[row * len(_CORRECTIONS) : (row + 1) * len(_CORRECTIONS)]
            for column, (ax, correction) in enumerate(
                zip(axes, _CORRECTIONS, strict=True)
            ):
                path = result.path(reaction, correction)
                for potential, color in potentials:
                    label = f"U = {potential:g} V"
                    pds = None
                    if (
                        config.pds_arrow_show
                        and reaction in {"oer", "orr"}
                        and potential == equilibrium
                    ):
                        pds = path.potential_determining_step_index
                    energies = path.free_energies_at_potential(potential)
                    handle = _draw_path(
                        ax,
                        energies,
                        config=config,
                        color=color,
                        label=label,
                        pds_step_index=pds,
                    )
                    legend.setdefault(label, handle)
                    for index, (state, energy) in enumerate(
                        zip(path.state_labels, energies, strict=True)
                    ):
                        rows.append(
                            {
                                "reaction": reaction,
                                "correction": correction,
                                "potential_V": potential,
                                "state_index": index,
                                "state_label": state,
                                "free_energy_eV": energy,
                                "overpotential_V": path.overpotential_V,
                                "potential_determining_step": (
                                    path.potential_determining_step
                                ),
                                "limiting_potential_V": path.limiting_potential_V,
                            }
                        )
                ax.set_xticks(
                    range(len(path.state_labels)),
                    [_script_label(state) for state in path.state_labels],
                )
                ax.set_title(f"{_REACTION_NAMES[reaction]}, {correction}")
                if column == 0:
                    ax.set_ylabel(r"$\Delta G$ (eV)")
                if row == len(reactions) - 1:
                    ax.set_xlabel("Reaction coordinate")
                if config.show_overpotential:
                    upper = config.annotation_location(reaction) == "upper_left"
                    margin = config.annotation_margin_fraction
                    ax.text(
                        margin,
                        1.0 - margin if upper else margin,
                        rf"$\eta$ = {path.overpotential_V:.2f} V",
                        transform=ax.transAxes,
                        ha="left",
                        va="top" if upper else "bottom",
                    )
            # 같은 반응의 두 보정 조건만 같은 y 범위로 비교한다.
            axes[1].sharey(axes[0])
            for ax in axes:
                ax.margins(y=config.vertical_margin)
            axes[1].tick_params(labelleft=False)
        sheet.figure.legend(
            handles=list(legend.values()),
            labels=list(legend),
            loc="outside upper center",
            ncols=len(legend),
            frameon=sheet_config.legend_frameon,
            handlelength=sheet_config.legend_handle_length,
        )
        panel_labels(sheet)
    description = format_description(
        "전위별 반응 자유에너지 도식",
        "행은 반응(HER/OER/ORR), 열은 흡착 자유에너지 보정 조건(solv, nonsolv)이다. "
        "같은 행의 두 패널은 y축을 공유한다.",
        [
            ("수평 실선", "각 intermediate의 자유에너지 ΔG (eV). 첫 상태가 0 eV"),
            ("점선", "상태 사이 시각적 연결. 계산한 barrier가 아님"),
            ("화살표", "평형전위에서의 전위 결정 단계(PDS). barrier가 아님"),
            ("색", "전위 U (범례). U는 RHE 기준"),
            ("η", "열역학적 과전압 (V). HER은 |ΔG_H|"),
        ],
        [
            ("reaction, correction", "반응과 보정 조건"),
            ("potential_V", "그 선을 그린 전위 U (V)"),
            ("state_index, state_label", "상태 순서와 이름"),
            ("free_energy_eV", "전위 U에서의 상태 자유에너지 (eV)"),
            ("overpotential_V", "그 경로의 과전압 (V)"),
            ("potential_determining_step", "PDS 이름"),
            ("limiting_potential_V", "limiting potential U_L (V). HER은 비어 있음"),
        ],
        [
            "ΔG = E_ads + G_corr. 보정값 출처는 electrocatalysis 설정의 correction_source를 따른다.",
            "HER의 |ΔG_H|는 CHE descriptor이며 kinetic overpotential이 아니다.",
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)


def plot_volcano(
    results: Mapping[str, ElectrocatalysisResult],
    reaction: str,
    correction: str,
    electrocatalysis_config: ElectrocatalysisConfig,
    *,
    config: VolcanoConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """여러 촉매의 과전압을 descriptor에 대해 찍고 scaling relation 한계선을 겹친다.

    입력값
    ------
    results
        촉매 이름 → :class:`ElectrocatalysisResult`. 같은 method·reference set의 결과여야 한다.
    reaction
        ``her``, ``oer``, ``orr``.
    correction
        ``solv`` 또는 ``nonsolv``.
    electrocatalysis_config
        평형전위와 scaling 값 c = ΔG_OOH − ΔG_OH를 가진 물리 설정.

    기능
    ----
    세로축은 −η(V)다. 위로 갈수록 좋은 촉매이므로 volcano 꼭대기가 위에 온다. 점은 네 단계
    전체로 계산한 과전압이고, 선은 :func:`volcano_overpotential`의 2-단계 한계선이다.

    반환값
    ------
    :class:`PlotSheet`. 표에는 점과 선을 ``kind`` 열로 구분해 함께 담는다.

    오류
    ----
    ``results``가 비었거나 반응·보정 이름이 틀리면 ``ValueError``.
    """
    if not results:
        raise ValueError("volcano requires at least one result")
    if reaction not in _REACTION_NAMES:
        raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")
    config = config or VolcanoConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    names = list(results)
    descriptors = np.array(
        [volcano_descriptor(results[name], reaction, correction) for name in names]
    )
    overpotentials = np.array(
        [results[name].path(reaction, correction).overpotential_V for name in names]
    )
    # 꼭대기(두 한계선이 만나는 descriptor)도 범위에 넣어 volcano 모양이 잘리지 않게 한다.
    apex = volcano_apex(reaction, config=electrocatalysis_config)
    low = min(descriptors.min(), apex) - config.descriptor_padding_eV
    high = max(descriptors.max(), apex) + config.descriptor_padding_eV
    line_x = np.linspace(low, high, config.line_points)
    line_y = volcano_overpotential(line_x, reaction, config=electrocatalysis_config)

    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        ax.plot(line_x, -line_y, color=config.line_color)
        ax.plot(
            descriptors,
            -overpotentials,
            linestyle="none",
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size,
            color=config.point_color,
        )
        if config.label_points:
            for name, x, y in zip(names, descriptors, overpotentials, strict=True):
                ax.annotate(
                    name,
                    (x, -y),
                    xytext=config.label_offset_points,
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                )
        ax.set_xlabel(_DESCRIPTOR_LABELS[reaction])
        ax.set_ylabel(rf"$-\eta_\mathrm{{{_REACTION_NAMES[reaction]}}}$ (V)")
    rows = [
        {
            "kind": "catalyst",
            "name": name,
            "descriptor_eV": float(x),
            "overpotential_V": float(y),
        }
        for name, x, y in zip(names, descriptors, overpotentials, strict=True)
    ] + [
        {
            "kind": "limit_line",
            "name": None,
            "descriptor_eV": float(x),
            "overpotential_V": float(y),
        }
        for x, y in zip(line_x, line_y, strict=True)
    ]
    description = format_description(
        f"{_REACTION_NAMES[reaction]} volcano ({correction})",
        "촉매별 열역학적 과전압을 descriptor에 대해 그리고 scaling relation 한계선을 겹친다. "
        "세로축은 −η이므로 위로 갈수록 과전압이 작다.",
        [
            ("x축", _DESCRIPTOR_LABELS[reaction].replace("$", "")),
            ("y축", "−η (V)"),
            ("점(○)", "촉매별 네 단계 전체로 계산한 과전압"),
            (
                "선",
                "scaling relation ΔG_OOH = ΔG_OH + c로 줄인 2-단계 한계선 "
                f"(c = {electrocatalysis_config.ooh_oh_scaling_eV:g} eV)",
            ),
        ],
        [
            ("kind", "catalyst(점) 또는 limit_line(선)"),
            ("name", "촉매 이름. 선은 비어 있음"),
            ("descriptor_eV", "가로축 값 (eV)"),
            ("overpotential_V", "과전압 η (V). 그림은 −η"),
        ],
        [
            f"c의 출처: {electrocatalysis_config.scaling_source}.",
            "점이 선에서 벗어나는 것은 그 촉매가 scaling relation에서 벗어난 정도를 뜻한다.",
        ],
    )
    return replace(sheet, table=pa.Table.from_pylist(rows), description=description)
