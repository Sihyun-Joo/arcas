"""Bader 순전하 색칠 구조, 평면 적분 Δρ(z) 그래프, Δρ 등치면(CDD) 그림.

순전하 q = ZVAL − N, Δρ, 평면 적분은 :mod:`arcas.properties.charge`가 계산한다. 원자구조는
:mod:`arcas.plots.render`의 같은 시점·크기 규칙으로 그린다.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, to_hex

from arcas.plots.plot_config import (
    BaderPlotConfig,
    ChargeProfilePlotConfig,
    IsosurfaceConfig,
    RenderConfig,
    SheetConfig,
)
from arcas.plots.render import (
    ATOM_ZORDER_BASE,
    atom_table,
    boundary_images,
    draw_structure,
    prepare_view,
)
from arcas.plots.sheet import (
    PlotSheet,
    format_description,
    new_sheet,
    panel_labels,
    style_context,
)
from arcas.properties.charge import ChargeProfile


def plot_bader_charges(
    structure,
    net_charges_e,
    *,
    role: str = "slab",
    mode: str | None = None,
    config: BaderPlotConfig | None = None,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
    workdir=None,
    python: str | None = None,
) -> PlotSheet:
    """원자별 Bader 순전하(또는 순전하 차이 Δq)를 원자 색으로 칠한 구조 sheet를 만든다.

    입력값
    ------
    structure
        Bader 계산과 같은 원자 순서의 구조.
    net_charges_e
        (atom,) q = ZVAL − N 또는 기준 구조 대비 Δq (e). :func:`arcas.properties.charge.
        bader_net_charges`의 결과를 넘긴다.
    mode
        ``light`` 또는 ``webgl``. 색은 두 mode가 같다.

    오류
    ----
    전하 개수가 원자 수와 다르면 ``ValueError``.
    """
    config = config or BaderPlotConfig.from_yaml()
    render_config = render_config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    charges = np.asarray(net_charges_e, dtype=float)
    limit = config.charge_limit_e or float(np.max(np.abs(charges))) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    cmap = colormaps[config.colormap]
    colors = [to_hex(cmap(norm(value))) for value in charges]
    view = prepare_view(structure, role=role, colors=colors, config=render_config)
    if len(charges) != len(view.symbols):
        raise ValueError("one Bader charge per atom is required")
    with style_context(sheet_config):
        sheet = new_sheet(
            sheet_config,
            config.width,
            1,
            2,
            height_mm=config.height_mm,
            width_ratios=(1.0, config.colorbar_width_ratio),
        )
        metadata = draw_structure(
            sheet.axes[0],
            view,
            mode=mode,
            config=render_config,
            workdir=workdir,
            python=python,
        )
        colorbar = sheet.figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=sheet.axes[1]
        )
        colorbar.set_label(r"$q$ (e)")
    description = format_description(
        "Bader 순전하 분포",
        "원자 색이 Bader 순전하 q = ZVAL − N이다. 양수(빨강)는 전자를 잃은 원자, 음수(파랑)는 "
        f"전자를 얻은 원자다. 색 범위 ±{limit:.4g} e.",
        [
            ("구 색", "원자별 q (e). 오른쪽 색 막대"),
            (
                "구 크기",
                f"표시 반지름 {render_config.display_radius_A:g} Å(물리 반지름 아님)",
            ),
            ("시점", f"{role}, {metadata['mode']} mode"),
            *(
                [
                    (
                        "경계 이미지",
                        "셀 면 위 원자를 반대편 면에도 같은 색으로 그린 복제 "
                        f"{metadata['boundary_image_count']}개",
                    )
                ]
                if metadata["boundary_image_count"]
                else []
            ),
        ],
        [
            ("atom_index, element", "원자 번호와 원소"),
            ("net_charge_e", "q = ZVAL − N (e)"),
            ("x_A, y_A, z_A", "표시 좌표 (Å)"),
            ("color", "그린 색(hex)"),
            (
                "image_a, image_b, image_c",
                "표시용 격자 이동(칸). 모두 0이면 원래 원자, 아니면 경계 이미지(원래 원자와 같은 q)",
            ),
        ],
        [
            "Bader 분할은 밀도 격자와 core 보정(AECCAR 합산 여부)에 민감하다. 출처 기록을 확인한다."
        ],
    )
    return replace(
        sheet,
        table=atom_table(view, render_config, {"net_charge_e": charges.tolist()}),
        description=description,
        metadata={**metadata, "charge_limit_e": limit, "colormap": config.colormap},
    )


def plot_charge_profile(
    profile: ChargeProfile,
    *,
    atom_heights_A=None,
    config: ChargeProfilePlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """평면 적분 Δρ λ(z)와 누적 Δq(z)를 위아래 두 패널로 그린다.

    입력값
    ------
    profile
        :func:`arcas.properties.charge.plane_integrated_profile` 결과.
    atom_heights_A
        원자 높이(Å, a×b 법선 방향). 주면 옅은 세로선으로 층 위치를 표시한다.
    """
    config = config or ChargeProfilePlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 2, 1, height_mm=config.height_mm)
        top, bottom = sheet.axes
        bottom.sharex(top)
        for ax, values in (
            (top, profile.line_density_e_per_A),
            (bottom, profile.cumulative_e),
        ):
            if config.show_atom_layers and atom_heights_A is not None:
                for height in np.unique(np.round(np.asarray(atom_heights_A), 3)):
                    ax.axvline(height, color=config.layer_line_color,
                               linewidth=config.layer_line_width, zorder=0)  # fmt: skip
            ax.axhline(0.0, color=sheet_config.ink_color, linestyle=config.zero_line_style,
                       linewidth=config.zero_line_width)  # fmt: skip
            ax.plot(profile.heights_A, values, color=config.line_color)
        top.set_ylabel(r"$\lambda$ (e $\mathrm{Å^{-1}}$)")
        top.tick_params(labelbottom=False)
        bottom.set_ylabel(r"$\Delta q$ (e)")
        bottom.set_xlabel(r"$z$ (Å)")
        top.set_xlim(profile.heights_A[0], profile.heights_A[-1])
        panel_labels(sheet)
    table = pa.table(
        {
            "z_A": profile.heights_A.tolist(),
            "line_density_e_per_A": profile.line_density_e_per_A.tolist(),
            "cumulative_charge_e": profile.cumulative_e.tolist(),
        }
    )
    description = format_description(
        "표면 법선 방향 전하 이동",
        "전하밀도 차이 Δρ를 a·b 평면에서 적분한 선밀도(a)와 0부터 쌓은 누적 전하(b)다.",
        [
            ("x축", "a×b 법선 방향 높이 z (Å). 0은 cell 원점 평면"),
            ("a의 y축", "λ(z) = ∬Δρ dx dy (e Å⁻¹). 양수 = 전자 증가"),
            ("b의 y축", "Δq(z) = ∫₀^z λ dz′ (e)"),
            ("옅은 세로선", "원자 높이"),
            ("점선", "0"),
        ],
        [
            ("z_A", "높이 (Å)"),
            ("line_density_e_per_A", "λ(z) (e Å⁻¹)"),
            ("cumulative_charge_e", "Δq(z) (e)"),
        ],
        [
            "Δρ = ρ_전체 − Σρ_부분. 부분 밀도는 같은 cell·격자·원자 위치로 계산해야 한다."
        ],
    )
    return replace(sheet, table=table, description=description)


def plot_charge_isosurface(
    structure,
    delta_density,
    *,
    role: str = "slab",
    config: IsosurfaceConfig | None = None,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Δρ의 ±등치면을 light mode 원자구조 위에 깊이 순서대로 겹친다.

    입력값
    ------
    structure
        Δρ를 계산한 구조(같은 cell).
    delta_density
        (nx, ny, nz) Δρ (e/Å³). :func:`arcas.properties.charge.density_difference` 결과.

    기능
    ----
    scikit-image marching cubes로 +iso(전자 증가)와 −iso(감소) 면을 만들고, 격자 끝을 주기적으로
    한 칸 이어 붙여 cell 경계에서 면이 끊기지 않게 한다. 각 삼각형을 원자와 같은 정사영 시점에
    투영하고, 삼각형 중심 깊이가 들어갈 원자 깊이 순위 사이에 zorder를 준다.

    주의
    ----
    webgl mode는 아직 지원하지 않는다. Crystal Toolkit isosurface 지원을 확인하지 않았다.

    오류
    ----
    scikit-image가 없으면 ``ImportError``. 격자에 등치면이 하나도 없으면 ``ValueError``.
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:  # pragma: no cover - 설치 환경에 따라 다름
        raise ImportError("charge isosurfaces require scikit-image") from exc
    config = config or IsosurfaceConfig.from_yaml()
    render_config = render_config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    rho = np.asarray(delta_density, dtype=float)
    view = prepare_view(structure, role=role, config=render_config)
    padded = np.pad(rho, [(0, 1)] * 3, mode="wrap")
    surfaces = []
    for sign, color in ((1.0, config.positive_color), (-1.0, config.negative_color)):
        level = sign * config.iso_value_e_per_A3
        if not padded.min() < level < padded.max():
            continue
        vertices, faces, _, _ = marching_cubes(
            padded, level=level, step_size=config.step_size
        )
        cartesian = (vertices / np.asarray(rho.shape)) @ view.cell_A
        surfaces.append((sign, color, cartesian[faces]))
    if not surfaces:
        raise ValueError("no isosurface at the requested iso value")
    # light mode가 그리는 구 전부(원래 원자 + 경계 이미지)의 깊이. render의 zorder 순위와 같은 목록이어야
    # 삼각형이 원자 사이 올바른 틈에 들어간다.
    spheres = np.concatenate(
        [view.positions_A, boundary_images(view, render_config)[1]]
    )
    atom_depth = np.sort((spheres @ view.basis.T)[:, 2])
    rows = []
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        metadata = draw_structure(ax, view, mode="light", config=render_config)
        for sign, color, triangles in surfaces:
            projected = triangles @ view.basis.T  # (tri, 3, 3): right, up, eye
            depth = projected[:, :, 2].mean(axis=1)
            # 삼각형보다 먼 원자 수 k → 그 원자들 위, 더 가까운 원자들 아래에 그린다.
            slot = np.searchsorted(atom_depth, depth)
            for k in np.unique(slot):
                chosen = np.flatnonzero(slot == k)
                chosen = chosen[np.argsort(depth[chosen])]
                ax.add_collection(
                    PolyCollection(
                        projected[chosen, :, :2],
                        facecolors=color,
                        edgecolors="none",
                        alpha=config.alpha,
                        zorder=ATOM_ZORDER_BASE + 2 * k - 0.5,
                    )
                )
            rows += [
                {
                    "sign": int(sign),
                    **{
                        f"{axis}{corner + 1}_A": float(triangle[corner, index])
                        for corner in range(3)
                        for index, axis in enumerate("xyz")
                    },
                }
                for triangle in triangles
            ]
    description = format_description(
        "전하밀도 차이 등치면",
        f"Δρ = ±{config.iso_value_e_per_A3:g} e Å⁻³ 등치면을 원자구조 위에 겹쳤다.",
        [
            ("노랑", "Δρ > 0, 전자 증가"),
            ("청록", "Δρ < 0, 전자 감소"),
            ("구", f"원자. 표시 반지름 {render_config.display_radius_A:g} Å"),
            ("시점", f"{role}, light mode 정사영"),
        ],
        [
            ("sign", "+1(증가 면) 또는 −1(감소 면)"),
            ("x1_A … z3_A", "삼각형 세 꼭짓점의 표시 좌표 (Å)"),
        ],
        [
            "Δρ 격자 원본은 크기 때문에 CSV에 넣지 않는다. 경로와 hash는 출처 기록에 있다.",
            "등치면 값에 따라 모양이 크게 달라진다. 비교하는 그림끼리 같은 값을 쓴다.",
        ],
    )
    return replace(
        sheet,
        table=pa.Table.from_pylist(rows),
        description=description,
        metadata={**metadata, "iso_value_e_per_A3": config.iso_value_e_per_A3},
    )
