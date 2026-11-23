"""Wulff 입자 그림: 시점·원근·조명·그림자를 조절하는 벡터 렌더링.

입력은 :func:`arcas.properties.wulff.wulff_geometry`가 만든 면별 다각형이다. 이 모듈은 기하를
바꾸지 않고 카메라로 투영해 그리기만 한다.

렌더링 방식
----------
- Wulff 다면체는 볼록하므로 카메라를 향한 면만 남기면(뒷면 제거) 면끼리 가리는 일이 없다.
  그래서 깊이 정렬만으로 정확한 그림이 되고, 결과가 PDF 벡터 다각형으로 남는다.
- 음영은 Blinn–Phong 모형이다. 면 색 × (ambient + diffuse·max(n·L, 0)) + specular·max(n·H, 0)^s.
  n은 면 법선, L은 빛 방향, H는 빛과 시선의 중간 방향이다.
- 그림자는 입자 꼭짓점을 빛 방향으로 바닥 평면(``up_direction``에 수직)에 투영한 볼록 껍질이다.
  크기를 조금씩 키운 여러 겹을 옅게 겹쳐 가장자리를 부드럽게 한다.
- 원근(perspective)은 카메라 거리 D(외접 반지름 배수)에서 화면 좌표에 D/(D − z)를 곱한다.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex, to_rgb
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull

from arcas.plots.plot_config import SheetConfig, WulffPlotConfig
from arcas.plots.sheet import PlotSheet, format_description, new_sheet, style_context
from arcas.properties.wulff import WulffGeometry


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def miller_label(miller, *, family: bool = True) -> str:
    """Miller 지수를 논문 표기로 쓴다. 음수는 윗줄(1̄), family는 중괄호 {hkl}."""
    wide = any(abs(int(value)) >= 10 for value in miller)
    parts = [
        rf"\bar{{{abs(int(value))}}}" if int(value) < 0 else str(int(value))
        for value in miller
    ]
    body = (r"\," if wide else "").join(parts)
    left, right = (r"\{", r"\}") if family else ("(", ")")
    return f"${left}{body}{right}$"


def camera_frame(geometry: WulffGeometry, config: WulffPlotConfig) -> np.ndarray:
    """카메라 (right, up, view) 행을 만든다. view는 입자에서 관찰자 쪽을 향한다.

    ``view_direction``이 있으면 conventional 격자 방향 ``[uvw]``에서 바라보고, 없으면
    직교좌표 elevation·azimuth 각도를 쓴다. 화면 위쪽은 ``up_direction``을 시선에 수직인
    평면에 투영한 방향이고, 그다음 ``roll_deg``만큼 화면 안에서 돌린다.

    오류
    ----
    위쪽 방향이 시선과 평행하면 화면 위쪽을 정할 수 없으므로 ``ValueError``.
    """
    if config.view_direction is not None:
        view = geometry.direction(config.view_direction)
    else:
        elevation, azimuth = np.deg2rad([config.elevation_deg, config.azimuth_deg])
        view = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
    up_hint = geometry.direction(config.up_direction)
    right = np.cross(up_hint, view)
    if np.linalg.norm(right) < 1e-8:
        raise ValueError("up_direction must not be parallel to the view direction")
    right = _unit(right)
    up = np.cross(view, right)
    roll = np.deg2rad(config.roll_deg)
    right, up = (
        np.cos(roll) * right + np.sin(roll) * up,
        -np.sin(roll) * right + np.cos(roll) * up,
    )
    return np.stack([right, up, view])


def _project(
    points: np.ndarray, frame: np.ndarray, config: WulffPlotConfig
) -> np.ndarray:
    """정규화 좌표를 화면 (X, Y)와 깊이 z(관찰자 쪽이 큼)로 바꾼다."""
    camera = points @ frame.T
    if config.projection == "perspective":
        distance = config.perspective_distance
        scale = distance / (distance - camera[:, 2])
        camera = np.column_stack([camera[:, :2] * scale[:, None], camera[:, 2]])
    return camera


def _shadow_outline(
    points: np.ndarray, ground_normal: np.ndarray, light: np.ndarray, gap: float
) -> np.ndarray:
    """꼭짓점을 빛 방향으로 바닥 평면에 투영한 볼록 껍질(3D, 순서대로)을 돌려준다."""
    floor = float((points @ ground_normal).min()) - gap
    toward_light = float(light @ ground_normal)
    # 빛이 바닥 위쪽에서 오지 않으면 바로 아래로 떨어뜨린다(그림자 길이가 무한히 늘지 않게).
    direction = light if toward_light > 1e-6 else ground_normal
    t = (points @ ground_normal - floor) / float(direction @ ground_normal)
    landed = points - t[:, None] * direction
    axis_u = _unit(np.cross(ground_normal, [1.0, 0.0, 0.0]))
    if not np.isfinite(axis_u).all() or np.linalg.norm(axis_u) < 0.5:
        axis_u = _unit(np.cross(ground_normal, [0.0, 1.0, 0.0]))
    axis_v = np.cross(ground_normal, axis_u)
    planar = np.column_stack([landed @ axis_u, landed @ axis_v])
    hull = ConvexHull(planar)
    return landed[hull.vertices]


def plot_wulff(
    geometry: WulffGeometry,
    *,
    config: WulffPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> PlotSheet:
    """Wulff 다면체 그림 sheet를 만든다.

    입력값
    ------
    geometry
        :func:`arcas.properties.wulff.wulff_geometry` 결과.
    config
        시점·원근·조명·그림자·색. ``None``이면 ``configs/plots/wulff.yaml``.

    반환값
    ------
    :class:`PlotSheet`. 표에는 면마다 꼭짓점(외접 반지름으로 나눈 좌표), family, γ, 보임 여부를
    담아 같은 기하를 다시 그릴 수 있게 한다.

    오류
    ----
    그릴 면이 없거나 시점 설정이 모순이면 ``ValueError``.
    """
    config = config or WulffPlotConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    if not geometry.facets:
        raise ValueError("Wulff geometry has no facets to draw")
    every = np.vstack([facet.vertices for facet in geometry.facets])
    center = every.mean(axis=0)
    radius = float(np.linalg.norm(every - center, axis=1).max())
    frame = camera_frame(geometry, config)
    right, up, view = frame
    light = _unit(config.light_direction @ frame)

    present = [i for i, area in enumerate(geometry.area_fractions) if area > 0]
    palette = list(sheet_config.categorical_colors)
    family_key = [",".join(str(v) for v in family) for family in geometry.families]
    if config.color_mode == "family":
        base = {
            index: config.family_colors.get(
                family_key[index], palette[rank % len(palette)]
            )
            for rank, index in enumerate(present)
        }
        norm = cmap = None
    else:
        gammas = [geometry.family_gamma[i] for i in present]
        norm = Normalize(vmin=min(gammas), vmax=max(gammas) or 1.0)
        cmap = colormaps[config.gamma_colormap]
        base = {i: to_hex(cmap(norm(geometry.family_gamma[i]))) for i in present}

    camera_position = view * config.perspective_distance
    drawn = []
    rows = []
    for facet_id, facet in enumerate(geometry.facets):
        points = (facet.vertices - center) / radius
        centroid = points.mean(axis=0)
        sight = (
            view
            if config.projection == "orthographic"
            else _unit(camera_position - centroid)
        )
        visible = bool(facet.normal @ sight > 0)
        screen = _project(points, frame, config)
        if visible:
            halfway = _unit(light + sight)
            shade = config.ambient + config.diffuse * max(
                float(facet.normal @ light), 0.0
            )
            highlight = config.specular * max(float(facet.normal @ halfway), 0.0) ** (
                config.shininess
            )
            rgb = np.clip(
                np.asarray(to_rgb(base[facet.family_index])) * shade + highlight, 0, 1
            )
            drawn.append((float(screen[:, 2].mean()), screen, rgb, facet, centroid))
        rows += [
            {
                "facet_id": facet_id,
                "family": miller_label(geometry.families[facet.family_index]),
                "miller": ",".join(str(v) for v in facet.miller),
                "gamma_J_m2": facet.gamma,
                "family_area_fraction": geometry.area_fractions[facet.family_index],
                "visible": visible,
                "vertex_index": index,
                "x": float(point[0]),
                "y": float(point[1]),
                "z": float(point[2]),
            }
            for index, point in enumerate(points)
        ]

    extents = [np.vstack([item[1][:, :2] for item in drawn])]
    shadow_drawn = False
    with style_context(sheet_config):
        colorbar = config.color_mode == "gamma"
        sheet = new_sheet(
            sheet_config,
            config.width,
            1,
            2 if colorbar else 1,
            height_mm=config.height_mm,
            width_ratios=(1.0, 0.05) if colorbar else None,
        )
        ax = sheet.axes[0]
        ground = geometry.direction(config.up_direction)
        if config.shadow and float(view @ ground) > 0:
            outline = _shadow_outline(
                (every - center) / radius, ground, light, config.shadow_gap
            )
            middle = outline.mean(axis=0)
            # 각 겹의 투명도: n겹이 모두 겹친 가운데가 shadow_alpha가 되도록 한다.
            layer_alpha = 1.0 - (1.0 - config.shadow_alpha) ** (
                1.0 / config.shadow_layers
            )
            for layer in range(config.shadow_layers):
                grow = 1.0 + config.shadow_softness * layer / max(
                    config.shadow_layers - 1, 1
                )
                ring = _project(middle + (outline - middle) * grow, frame, config)
                ax.add_patch(
                    Polygon(
                        ring[:, :2],
                        closed=True,
                        facecolor=config.shadow_color,
                        edgecolor="none",
                        alpha=layer_alpha,
                        zorder=1,
                    )
                )
                extents.append(ring[:, :2])
            shadow_drawn = True

        def screen_area(outline: np.ndarray) -> float:
            x, y = outline[:, 0], outline[:, 1]
            return 0.5 * abs(
                float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
            )

        # 화면에 보이는 전체 넓이. 얇게 보이는 면에는 이름을 쓰지 않으려고 비율을 잰다.
        total_screen = sum(screen_area(item[1]) for item in drawn) or 1.0
        for depth_rank, (_, screen, rgb, facet, centroid) in enumerate(
            sorted(drawn, key=lambda item: item[0])
        ):
            ax.add_patch(
                Polygon(
                    screen[:, :2],
                    closed=True,
                    facecolor=rgb,
                    edgecolor=config.edge_color,
                    linewidth=config.edge_width,
                    joinstyle="round",
                    zorder=10 + depth_rank,
                )
            )
            if (
                config.label_facets
                and screen_area(screen) / total_screen
                >= config.label_min_screen_fraction
            ):
                label_at = _project(centroid[None, :], frame, config)[0]
                # 어두운 면에는 흰 글자, 밝은 면에는 잉크 색 글자(상대 휘도 기준).
                luminance = float(np.dot(rgb, [0.2126, 0.7152, 0.0722]))
                ax.text(
                    label_at[0],
                    label_at[1],
                    miller_label(facet.miller, family=False),
                    ha="center",
                    va="center",
                    color="white" if luminance < 0.45 else sheet_config.ink_color,
                    zorder=100,
                )
        span = np.vstack(extents)
        low, high = span.min(axis=0), span.max(axis=0)
        pad = (high - low).max() * config.margin_fraction
        ax.set_xlim(low[0] - pad, high[0] + pad)
        ax.set_ylim(low[1] - pad, high[1] + pad)
        ax.set_aspect("equal")
        ax.set_axis_off()
        if colorbar:
            bar = sheet.figure.colorbar(
                ScalarMappable(norm=norm, cmap=cmap), cax=sheet.axes[1]
            )
            bar.set_label(r"$\gamma$ ($\mathrm{J\,m^{-2}}$)")
        elif config.show_legend:
            ax.legend(
                handles=[
                    Patch(
                        facecolor=base[i],
                        edgecolor=config.edge_color,
                        linewidth=config.edge_width,
                        label=miller_label(geometry.families[i]),
                    )
                    for i in present
                ],
                loc=config.legend_location,
                frameon=sheet_config.legend_frameon,
                handlelength=1.0,
                borderaxespad=sheet_config.legend_border_pad,
            )
    fractions = ", ".join(
        f"{miller_label(geometry.families[i]).strip('$')} {geometry.area_fractions[i]:.3f}"
        for i in present
    )
    view_text = (
        f"[uvw] = {list(config.view_direction)}"
        if config.view_direction is not None
        else f"elevation {config.elevation_deg:g}°, azimuth {config.azimuth_deg:g}°"
    )
    description = format_description(
        "Wulff 입자 형태",
        f"대표 γ로 만든 Wulff 다면체. 시점 {view_text}, 위쪽 {list(config.up_direction)}, "
        f"roll {config.roll_deg:g}°, {config.projection} 투영. 면 넓이 비율: {fractions}.",
        [
            (
                "면 색",
                "Miller family(범례)"
                if config.color_mode == "family"
                else "γ (색 막대)",
            ),
            (
                "음영",
                "Blinn–Phong 조명. 밝기는 면 방향에 따른 표시 효과이며 물리량이 아님",
            ),
            ("그림자", "빛 방향 바닥 투영(표시 효과)" if shadow_drawn else "없음"),
            ("크기", "γ 비례 길이를 외접 반지름으로 나눈 값. 실제 입자 크기 아님"),
        ],
        [
            (
                "facet_id, vertex_index",
                "면과 꼭짓점 번호(꼭짓점은 바깥에서 반시계 순서)",
            ),
            ("family, miller", "Miller family와 그 면의 등가 지수(Wulff 격자 기준)"),
            ("gamma_J_m2", "면의 γ (J m⁻²)"),
            ("family_area_fraction", "family 전체 넓이 비율"),
            ("visible", "이 시점에서 보이는 면인지"),
            ("x, y, z", "외접 반지름으로 나눈 꼭짓점 직교좌표(중심 원점)"),
        ],
        [
            "Wulff 형태는 대표 termination γ의 상대 크기만 반영한다. 흡착·환경 효과는 없다.",
            "R-trigonal 결정은 primitive 격자에서 만든 형태이며 family 표기는 conventional 기준이다.",
        ],
    )
    return replace(
        sheet,
        table=pa.Table.from_pylist(rows),
        description=description,
        metadata={
            "camera_right_up_view": frame.tolist(),
            "projection": config.projection,
            "shadow_drawn": shadow_drawn,
            "families": [list(family) for family in geometry.families],
            "area_fractions": list(geometry.area_fractions),
            "family_gamma_J_m2": list(geometry.family_gamma),
        },
    )
