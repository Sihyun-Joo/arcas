"""DOS·pDOS와 band structure(+ 옆 DOS) 그림.

입력은 :mod:`arcas.properties.electronic_structure`가 이미 E − E_F로 정렬하고 합산한 결과다.
이 모듈은 Fermi level 정렬, 궤도 합산, gap 계산을 다시 하지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import (
    TOTAL_DOS_CURVE,
    BandStructurePlotConfig,
    DosPanelSpec,
    DosPlotConfig,
    DosStackPlotConfig,
    SheetConfig,
)
from arcas.plots.sheet import (
    PlotSheet,
    add_legend,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.electronic_structure import BandStructureSummary, DosSummary

_ENERGY_LABEL = r"$E - E_\mathrm{F}$ (eV)"
_DOS_LABEL = r"DOS (states $\mathrm{eV^{-1}}$)"

#: 고대칭점 이름의 그림 표기. VASP KPOINTS에서 흔히 쓰는 Γ 표기를 하나로 맞춘다.
_GAMMA_NAMES = {"G", "GAMMA", "Gamma", r"\Gamma", "Γ"}


def _kpoint_label(label: str) -> str:
    return "|".join("Γ" if part in _GAMMA_NAMES else part for part in label.split("|"))


def _spin_sign(spin: int, negative: bool) -> float:
    """spin-down을 음수 방향으로 그릴지 정한다(그림 표기일 뿐 DOS 값은 양수다)."""
    return -1.0 if (spin == 1 and negative) else 1.0


def _draw_dos(ax, dos: DosSummary, config: DosPlotConfig, sheet_config, *, vertical):
    """DOS를 그린다. ``vertical``이면 에너지가 세로축(band 옆 패널)이다."""
    energies = dos.energies_eV
    window = (energies >= config.energy_window_eV[0]) & (
        energies <= config.energy_window_eV[1]
    )

    def line(values, **kwargs):
        if vertical:
            return ax.plot(values, energies, **kwargs)
        return ax.plot(energies, values, **kwargs)

    colors = list(sheet_config.categorical_colors)
    for spin in range(dos.total.shape[0]):
        sign = _spin_sign(spin, config.spin_down_negative)
        values = sign * dos.total[spin]
        if vertical:
            ax.fill_betweenx(
                energies, 0.0, values, color=config.total_color,
                alpha=config.total_fill_alpha, linewidth=0.0,
            )  # fmt: skip
        else:
            ax.fill_between(
                energies, 0.0, values, color=config.total_color,
                alpha=config.total_fill_alpha, linewidth=0.0,
            )  # fmt: skip
        line(values, color=config.total_color, label="Total" if spin == 0 else None)
        for index, (name, density) in enumerate(dos.projections.items()):
            line(
                sign * density[spin],
                color=colors[index % len(colors)],
                label=name if spin == 0 else None,
            )
    peak = max(
        [np.abs(dos.total[:, window]).max()]
        + [np.abs(value[:, window]).max() for value in dos.projections.values()]
    )
    low = -peak if (dos.spin_polarized and config.spin_down_negative) else 0.0
    limits = (low * 1.05, peak * 1.05)
    if vertical:
        ax.set_xlim(*limits)
        ax.axhline(0.0, color=config.total_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip
    else:
        ax.set_xlim(*config.energy_window_eV)
        ax.set_ylim(*limits)
        ax.axvline(0.0, color=config.total_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip


def _dos_table(dos: DosSummary) -> pa.Table:
    spins = ["up", "down"][: dos.total.shape[0]]
    columns: dict[str, list[float]] = {
        "energy_minus_fermi_eV": dos.energies_eV.tolist()
    }
    for spin, name in enumerate(spins):
        columns[f"total_{name}"] = dos.total[spin].tolist()
        for label, density in dos.projections.items():
            columns[f"{label}_{name}"] = density[spin].tolist()
    return pa.table(columns)


def _centers_text(dos: DosSummary, names) -> str:
    """band center를 설명 문장으로 쓴다. DOS가 0이라 정의되지 않는 묶음은 그렇게 적는다."""
    parts = []
    for name in names:
        value = dos.band_centers_eV.get(name)
        parts.append(
            f"{name} = {'정의되지 않음' if value is None else f'{value:.4f} eV'}"
        )
    return ", ".join(parts) or "없음"


def _dos_elements(dos: DosSummary) -> list[tuple[str, str]]:
    elements = [
        ("x축", "E − E_F (eV)"),
        ("y축", "DOS (states eV⁻¹). spin-down은 음수 방향(ISPIN=2)"),
        ("옅은 면과 검은 선", "총 DOS"),
        ("색 선", "투영 DOS(범례 이름의 원자·궤도 합)"),
        ("파선", "E_F"),
    ]
    return elements


def plot_dos(
    dos: DosSummary,
    *,
    config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """총 DOS와 투영 DOS를 E − E_F에 대해 그린 sheet를 만든다.

    반환값
    ------
    :class:`PlotSheet`. 표에는 전체 에너지 격자의 DOS를 반올림 없이 담는다.
    """
    config = config or DosPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        _draw_dos(ax, dos, config, sheet_config, vertical=False)
        ax.set_xlabel(_ENERGY_LABEL)
        ax.set_ylabel(_DOS_LABEL)
        add_legend(ax, sheet_config, loc="best")
    description = format_description(
        "DOS와 투영 DOS",
        f"Fermi level(E_F = {dos.fermi_eV!r} eV) 기준 DOS. "
        f"band center: {_centers_text(dos, dos.projections)}.",
        _dos_elements(dos),
        [
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
            ("total_up, total_down", "총 DOS (states eV⁻¹). down은 ISPIN=2일 때만"),
            ("<이름>_up, <이름>_down", "투영 DOS (states eV⁻¹)"),
        ],
        [
            "band center는 투영 DOS의 1차 모멘트이며 적분 구간은 electronic_structure 설정을 따른다."
        ],
    )
    return replace(
        sheet,
        table=_dos_table(dos),
        description=description,
        metadata={"fermi_eV": dos.fermi_eV, "band_centers_eV": dos.band_centers_eV},
    )


def plot_dos_stack(
    dos: DosSummary,
    panels,
    *,
    config: DosStackPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """패널을 위아래로 쌓은 pDOS를 그린다. 보통 맨 위가 Total, 아래가 원소·원자 묶음이다.

    입력값
    ------
    dos
        :func:`arcas.properties.electronic_structure.summarize_dos` 결과. 곡선 이름은 그
        ``groups`` 이름이다.
    panels
        위에서부터의 :class:`DosPanelSpec` 목록(또는 같은 key의 dict). 곡선 이름 ``"total"``은
        총 DOS다. 같은 곡선을 여러 패널에 넣어도 된다.

    기능
    ----
    모든 패널이 같은 E − E_F 축을 공유하고 E_F에 파선을 긋는다. ISPIN=2이면 spin-down을 음수
    방향으로 그린다. ``independent_y``이면 패널마다 표시 구간의 최댓값으로 y 범위를 잡아 작은
    투영 DOS도 보이게 하므로, 패널 사이 세로 크기는 비교하지 않는다(설명 파일에 남긴다).

    반환값
    ------
    :class:`PlotSheet`. 표에는 그린 곡선 전부를 반올림 없이 담는다.

    오류
    ----
    패널이 없거나, ``dos``에 없는 곡선 이름을 쓰면 ``ValueError``.
    """
    config = config or DosStackPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    specs = [
        panel if isinstance(panel, DosPanelSpec) else DosPanelSpec(**panel)
        for panel in panels
    ]
    if not specs:
        raise ValueError("at least one DOS panel is required")
    known = {TOTAL_DOS_CURVE, *dos.projections}
    unknown = sorted({c for spec in specs for c in spec.curves} - known)
    if unknown:
        raise ValueError(
            f"DOS panels use unknown curves {unknown}; known: {sorted(known)}"
        )

    def curve(name: str) -> np.ndarray:
        return dos.total if name == TOTAL_DOS_CURVE else dos.projections[name]

    energies = dos.energies_eV
    window = (energies >= config.energy_window_eV[0]) & (
        energies <= config.energy_window_eV[1]
    )
    negative = dos.spin_polarized and config.spin_down_negative
    peaks = [
        max(float(np.abs(curve(name)[:, window]).max()) for name in spec.curves)
        for spec in specs
    ]
    shared_peak = max(peaks)
    ratios = [
        config.total_height_ratio if spec.curves == (TOTAL_DOS_CURVE,) else 1.0
        for spec in specs
    ]
    palette = list(sheet_config.categorical_colors)
    upper = config.title_location == "upper_left"
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            len(specs),
            1,
            height_mm=config.panel_height_mm * sum(ratios),
            height_ratios=ratios,
        )
        # 패널 사이 간격을 설정값으로 둔다(0이면 첨부 논문 그림처럼 붙인다).
        sheet.figure.get_layout_engine().set(h_pad=0.0, hspace=config.panel_spacing)
        first = sheet.axes[0]
        for ax, spec, peak in zip(sheet.axes, specs, peaks, strict=True):
            if ax is not first:
                ax.sharex(first)
            for index, name in enumerate(spec.curves):
                color = spec.colors[index] if spec.colors else None
                if color is None:
                    color = (
                        config.total_color
                        if name == TOTAL_DOS_CURVE
                        else palette[index % len(palette)]
                    )
                values = curve(name)
                for spin in range(values.shape[0]):
                    sign = _spin_sign(spin, config.spin_down_negative)
                    if name == TOTAL_DOS_CURVE and config.total_fill_alpha > 0:
                        ax.fill_between(
                            energies,
                            0.0,
                            sign * values[spin],
                            color=color,
                            alpha=config.total_fill_alpha,
                            linewidth=0.0,
                        )
                    ax.plot(
                        energies,
                        sign * values[spin],
                        color=color,
                        label=name if spin == 0 else None,
                    )
            ax.axvline(
                0.0,
                color=sheet_config.ink_color,
                linestyle=config.fermi_line_style,
                linewidth=config.fermi_line_width,
            )
            scale = (peak if config.independent_y else shared_peak) or 1.0
            scale *= 1.0 + config.y_margin_fraction
            ax.set_ylim(-scale if negative else 0.0, scale)
            margin = config.title_margin_fraction
            ax.text(
                margin if upper else 1.0 - margin,
                1.0 - margin,
                spec.title,
                transform=ax.transAxes,
                ha="left" if upper else "right",
                va="top",
            )
            if config.show_curve_legend and len(spec.curves) > 1:
                # 한 줄로 펴면 세로 공간을 덜 차지해 봉우리를 덜 가린다.
                add_legend(
                    ax,
                    sheet_config,
                    loc=config.legend_location,
                    ncols=len(spec.curves) if config.legend_one_row else 1,
                )
            if not config.show_y_ticks:
                ax.tick_params(axis="y", left=False, labelleft=False)
            if ax is not sheet.axes[-1]:
                # 안쪽 패널의 x 눈금은 바깥으로 튀어나와 패널 사이에 틈을 만들므로 숨긴다.
                ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        first.set_xlim(*config.energy_window_eV)
        sheet.axes[-1].set_xlabel(_ENERGY_LABEL)
        sheet.figure.supylabel(config.y_label, fontsize=sheet_config.label_size_pt)
    used = list(dict.fromkeys(c for spec in specs for c in spec.curves))
    spins = ["up", "down"][: dos.total.shape[0]]
    columns: dict[str, list[float]] = {"energy_minus_fermi_eV": energies.tolist()}
    for name in used:
        for spin, suffix in enumerate(spins):
            columns[f"{name}_{suffix}"] = curve(name)[spin].tolist()
    description = format_description(
        "위아래로 쌓은 DOS·pDOS",
        f"Fermi level(E_F = {dos.fermi_eV!r} eV) 기준. 위에서부터 "
        + ", ".join(f"{spec.title}({', '.join(spec.curves)})" for spec in specs)
        + f". band center: {_centers_text(dos, [c for c in used if c != TOTAL_DOS_CURVE])}.",
        [
            ("x축", "E − E_F (eV), 모든 패널 공통"),
            ("y축", f"{config.y_label}. spin-down은 음수 방향(ISPIN=2)"),
            ("패널", "위에서부터 panels 순서. 왼쪽 위 글자가 패널 이름"),
            ("선 색", "패널 안 곡선(범례). total은 총 DOS"),
            ("파선", "E_F"),
        ],
        [
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
            (
                "<곡선>_up, <곡선>_down",
                "그 곡선의 DOS (states eV⁻¹). down은 ISPIN=2일 때만",
            ),
        ],
        [
            "패널마다 y 범위를 따로 잡으면(independent_y) 패널 사이 높이를 비교할 수 없다."
            if config.independent_y
            else "모든 패널이 같은 y 범위를 쓴다.",
            "곡선의 원자·궤도 선택과 원자당 정규화 여부는 출처 기록의 groups에 있다.",
        ],
    )
    return replace(
        sheet,
        table=pa.table(columns),
        description=description,
        metadata={
            "fermi_eV": dos.fermi_eV,
            "panels": [spec.to_dict() for spec in specs],
            "band_centers_eV": {c: dos.band_centers_eV.get(c) for c in used},
        },
    )


def plot_band_structure(
    bands: BandStructureSummary,
    dos: DosSummary | None = None,
    *,
    config: BandStructurePlotConfig | None = None,
    dos_config: DosPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """band structure를 그리고, ``dos``를 주면 같은 에너지 축의 DOS를 오른쪽에 붙인다.

    입력값
    ------
    bands
        :func:`arcas.properties.electronic_structure.summarize_band_structure` 결과(SCF E_F 정렬).
    dos
        같은 E_F로 정렬한 :class:`DosSummary`. 다른 기준이면 두 패널의 0 eV가 어긋난다.

    오류
    ----
    ``dos``의 Fermi level이 band와 다르면 ``ValueError``.
    """
    config = config or BandStructurePlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    if dos is not None and dos.fermi_eV != bands.fermi_eV:
        raise ValueError("band and DOS panels must share the same Fermi level")
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            1,
            1 if dos is None else 2,
            height_mm=config.height_mm,
            width_ratios=None if dos is None else (1.0, config.side_dos_width_ratio),
        )
        ax = sheet.axes[0]
        colors = (config.band_color, config.spin_down_color)
        for spin in range(bands.energies_eV.shape[0]):
            for band in range(bands.energies_eV.shape[2]):
                ax.plot(
                    bands.distances,
                    bands.energies_eV[spin, :, band],
                    color=colors[spin],
                    label=(("Spin up", "Spin down")[spin] if band == 0 else None)
                    if bands.energies_eV.shape[0] == 2
                    else None,
                )
        for position, _ in bands.ticks:
            ax.axvline(position, color=sheet_config.ink_color,
                       linewidth=config.kpath_line_width)  # fmt: skip
        ax.axhline(0.0, color=sheet_config.ink_color, linestyle=config.fermi_line_style,
                   linewidth=config.fermi_line_width)  # fmt: skip
        ax.set_xticks(
            [position for position, _ in bands.ticks],
            [_kpoint_label(label) for _, label in bands.ticks],
        )
        ax.set_xlim(bands.distances[0], bands.distances[-1])
        ax.set_ylim(*config.energy_window_eV)
        ax.set_ylabel(_ENERGY_LABEL)
        if bands.energies_eV.shape[0] == 2:
            add_legend(ax, sheet_config, loc="lower left")
        if dos is not None:
            side = sheet.axes[1]
            side.sharey(ax)
            _draw_dos(side, dos, dos_config or DosPlotConfig.from_yaml(),
                      sheet_config, vertical=True)  # fmt: skip
            side.tick_params(labelleft=False)
            side.set_xlabel("DOS")
            panel_labels(sheet)
    rows = [
        {
            "spin": spin,
            "band": band,
            "k_index": k,
            "distance_inv_A": float(bands.distances[k]),
            "energy_minus_fermi_eV": float(bands.energies_eV[spin, k, band]),
        }
        for spin in range(bands.energies_eV.shape[0])
        for band in range(bands.energies_eV.shape[2])
        for k in range(bands.energies_eV.shape[1])
    ]
    gap = (
        "금속(E_F를 가로지르는 band 있음)"
        if bands.is_metal
        else f"gap {bands.band_gap_eV:.4f} eV ({'direct' if bands.is_direct else 'indirect'})"
    )
    description = format_description(
        "Band structure",
        f"SCF Fermi level(E_F = {bands.fermi_eV!r} eV) 기준 band. {gap}. "
        + ("오른쪽 패널은 같은 E_F로 정렬한 DOS다." if dos is not None else ""),
        [
            ("x축", "k 경로 누적 거리(Å⁻¹, 2π 포함). 눈금은 고대칭점"),
            ("y축", "E − E_F (eV)"),
            ("선", "band. ISPIN=2이면 spin마다 색이 다름"),
            ("세로선", "고대칭점"),
            ("파선", "E_F"),
        ],
        [
            ("spin", "0 = up, 1 = down"),
            ("band", "band 번호(0부터)"),
            ("k_index, distance_inv_A", "k점 번호와 경로 거리 (Å⁻¹)"),
            ("energy_minus_fermi_eV", "E − E_F (eV)"),
        ],
        ["non-SCF band 계산의 E_F가 아니라 SCF 계산의 E_F로 정렬했다."],
    )
    return replace(
        sheet,
        table=pa.Table.from_pylist(rows),
        description=description,
        metadata={
            "fermi_eV": bands.fermi_eV,
            "band_gap_eV": bands.band_gap_eV,
            "is_direct": bands.is_direct,
            "ticks": [list(tick) for tick in bands.ticks],
        },
    )
