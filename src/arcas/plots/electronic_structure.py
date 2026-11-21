"""DOS·pDOS와 band structure(+ 옆 DOS) 그림.

입력은 :mod:`arcas.properties.electronic_structure`가 이미 E − E_F로 정렬하고 합산한 결과다.
이 모듈은 Fermi level 정렬, 궤도 합산, gap 계산을 다시 하지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa

from arcas.plots.plot_config import BandStructurePlotConfig, DosPlotConfig, SheetConfig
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
    centers = ", ".join(f"{k} = {v:.4f} eV" for k, v in dos.band_centers_eV.items())
    description = format_description(
        "DOS와 투영 DOS",
        f"Fermi level(E_F = {dos.fermi_eV!r} eV) 기준 DOS. band center: {centers or '없음'}.",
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
