"""실행기/모델과 분리한 중립 반응 경로 CSV·그림 출력."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary


def check_plot(config: ReactionPathConfig) -> None:
    """자동 그림을 요청했는데 의존성이 없으면 비싼 계산 전에 알린다."""
    if config.plot_enabled:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import is_color_like
        from matplotlib.figure import Figure

        if not all(is_color_like(c) for c in (config.path_color, config.maximum_color)):
            raise ValueError("reaction path plot colors are invalid")
        FigureCanvasAgg(Figure())


def _summary(value):
    """이미 properties에서 계산한 값만 출력하고 장벽 공식을 복제하지 않는다."""
    return value.to_dict() if isinstance(value, ReactionPathSummary) else dict(value)


def plot_path(
    summary, *, output_prefix, config: ReactionPathConfig, status="unknown"
) -> dict[str, Path]:
    """입력값: properties summary, 출력 prefix, 공통 그림 설정과 수치 상태.

    반환값: PNG/SVG 경로. 실제 이미지 점을 연결하며 TS 포물선 도식과 섞지 않는다.
    """
    if not config.plot_enabled:
        return {}
    check_plot(config)
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    values = _summary(summary)
    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    with mpl.rc_context({"font.size": config.font_size}):
        fig = Figure(figsize=config.figure_size_inches, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        x, y = values["cumulative_displacement_A"], values["relative_energies_eV"]
        ax.plot(
            x,
            y,
            "-o",
            color=config.path_color,
            linewidth=config.line_width,
            markersize=config.marker_size,
        )
        imax = values["maximum_index"]
        ax.plot(
            x[imax],
            y[imax],
            "o",
            color=config.maximum_color,
            markersize=config.marker_size,
            label="Path maximum",
        )
        ax.axhline(
            0, color=config.path_color, linestyle="--", linewidth=config.line_width
        )
        ax.set(
            xlabel="Cumulative path displacement (Å)",
            ylabel="E(image) - E(IS) (eV)",
            title="NEB potential-energy path [" + status + "]",
        )
        ax.text(
            0.02,
            0.98,
            "Forward = {:.4f} eV\nReverse = {:.4f} eV\nΔE = {:.4f} eV".format(
                values["forward_path_height_eV"],
                values["reverse_path_height_eV"],
                values["reaction_energy_eV"],
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        ax.grid(alpha=config.grid_alpha)
        ax.legend(fontsize=config.legend_font_size, loc="best")
        for extension in config.plot_formats:
            path = prefix.with_name(prefix.name + "." + extension)
            fig.savefig(path, dpi=config.dpi)
            paths[extension] = path
        fig.clear()
    return paths


def plot_convergence(
    history,
    *,
    output_prefix,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
) -> dict[str, Path]:
    """입력값: stage_id/step/residual 기록. 반환값: backend 독립 수렴 그림.

    주의: IDPP 목적함수는 물리 NEB residual이 아니므로 history에 섞지 않는다.
    """
    if not config.plot_enabled:
        return {}
    grouped = {}
    for row in history:
        stage, step, residual = row["stage_id"], row["step"], row["residual"]
        if not np.isfinite(residual) or not np.isfinite(step):
            raise ValueError("convergence history must be finite")
        entry = grouped.setdefault(stage, [[], []])
        entry[0].append(step)
        entry[1].append(residual)
    if not grouped:
        return {}
    check_plot(config)
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    with mpl.rc_context({"font.size": config.font_size}):
        fig = Figure(figsize=config.figure_size_inches, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for stage, (steps, residuals) in grouped.items():
            (line,) = ax.plot(
                steps, residuals, label=stage, linewidth=config.line_width
            )
            if thresholds and stage in thresholds:
                ax.axhline(
                    thresholds[stage],
                    color=line.get_color(),
                    linestyle="--",
                    linewidth=config.line_width,
                )
        ax.set(
            xlabel="Optimizer step within stage",
            ylabel="Maximum mobile NEB force residual (eV/Å)",
            title="NEB convergence [" + status + "]",
        )
        ax.grid(alpha=config.grid_alpha)
        ax.legend(fontsize=config.legend_font_size)
        for extension in config.plot_formats:
            path = prefix.with_name(prefix.name + "." + extension)
            fig.savefig(path, dpi=config.dpi)
            paths[extension] = path
        fig.clear()
    return paths


def export_report(
    summary,
    history,
    *,
    output_directory,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
) -> dict[str, Path]:
    """입력값: 저장된 summary/수렴 scalar 기록. 반환값: CSV와 PNG/SVG 경로.

    기능: backend별 repository를 모르고 중립 관측 값만 출력한다.
    주의: 수치 실패를 성공으로 승격하거나 ordinary path height를 CI 장벽으로 바꾸지 않는다.
    """
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    if summary is not None:
        values = _summary(summary)
        output = directory / "path_profile.csv"
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "image_index",
                    "cumulative_displacement_A",
                    "energy_eV",
                    "relative_energy_eV",
                    "is_path_maximum",
                ]
            )
            for index, (distance, energy, relative) in enumerate(
                zip(
                    values["cumulative_displacement_A"],
                    values["energies_eV"],
                    values["relative_energies_eV"],
                    strict=True,
                )
            ):
                writer.writerow(
                    [
                        index,
                        distance,
                        energy,
                        relative,
                        index == values["maximum_index"],
                    ]
                )
        paths["path_profile"] = output
        paths.update(
            {
                "energy_profile_" + key: value
                for key, value in plot_path(
                    values,
                    output_prefix=directory / "plots" / "energy_profile",
                    config=config,
                    status=status,
                ).items()
            }
        )
    paths.update(
        {
            "convergence_" + key: value
            for key, value in plot_convergence(
                history,
                output_prefix=directory / "plots" / "convergence",
                config=config,
                status=status,
                thresholds=thresholds,
            ).items()
        }
    )
    return paths


def plot_diagram(
    state_energies_eV,
    transition_state_energies_eV,
    *,
    state_labels,
    output_prefix,
    config: ReactionPathConfig,
    title="Reaction energy diagram",
    energy_label="Relative energy (eV)",
) -> dict[str, Path]:
    """같은 기준의 상태/TS 높이를 보존하며 TS를 포물선 모양으로 연결한다.

    입력값
    ------
    state_energies_eV: n개 중간 상태의 상대 에너지. CHE 보정과 공통 기준은 호출자가 정한다.
    transition_state_energies_eV: n-1개 구간의 TS 절대 높이 또는 None.
        activation barrier 자체가 아니라 해당 IS 높이에 barrier를 더한 높이를 받는다.
    state_labels: n개 상태 이름. output_prefix: 확장자를 제외한 출력 경로.
    config: YAML에서 읽은 그림 설정. energy_label: 계산 근거에 맞춘 축 이름.

    반환값
    ------
    PNG/SVG 형식별 경로. 입력 에너지와 실제 NEB 이미지의 표본값은 변경하지 않는다.

    주의
    ----
    두 이차함수 가지는 endpoint와 TS를 연결하는 도식이다. 곡률/가로축에는 kinetics 의미가 없다.
    None은 TS 미제공 구간으로 직선 연결만 한다. endpoint보다 낮은 TS는 임의로 올리지 않고 거부한다.
    전위/용매/진동 보정을 이 시각화 함수가 만들어 주지 않는다.
    """
    if not isinstance(config, ReactionPathConfig):
        raise TypeError("config must be ReactionPathConfig")
    states = np.asarray(state_energies_eV, dtype=float)
    peaks = list(transition_state_energies_eV)
    labels = list(state_labels)
    if states.ndim != 1 or len(states) < 2 or not np.isfinite(states).all():
        raise ValueError("state energies require at least two finite scalar values")
    if len(peaks) != len(states) - 1 or len(labels) != len(states):
        raise ValueError("TS and label counts must match the state sequence")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("state_labels must be nonempty strings")
    for i, peak in enumerate(peaks):
        if peak is not None:
            if (
                isinstance(peak, (bool, np.bool_))
                or not np.isscalar(peak)
                or not np.isfinite(float(peak))
                or float(peak) < max(states[i], states[i + 1])
            ):
                raise ValueError(
                    "TS height must be finite and at least both adjacent state energies"
                )
            peaks[i] = float(peak)
    if not config.plot_enabled:
        return {}
    check_plot(config)
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = {}
    with mpl.rc_context({"font.size": config.font_size}):
        fig = Figure(figsize=config.figure_size_inches, layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        half = config.diagram_plateau_width / 2
        for i, energy in enumerate(states):
            ax.plot(
                [i - half, i + half],
                [energy, energy],
                color=config.path_color,
                linewidth=config.line_width,
            )
        for i, peak in enumerate(peaks):
            left, right = i + half, i + 1 - half
            if peak is None:
                ax.plot(
                    [left, right],
                    states[i : i + 2],
                    color=config.path_color,
                    linestyle=config.diagram_line_style,
                    linewidth=config.line_width,
                )
                continue
            middle = (left + right) / 2
            # 가운데 꼭짓점을 공유하는 두 포물선: 서로 다른 IS/FS 높이에서도 peak를 정확히 보존한다.
            count = (config.diagram_curve_points + 1) // 2
            x_left = np.linspace(left, middle, count)
            x_right = np.linspace(middle, right, count)
            y_left = (
                peak - (peak - states[i]) * ((x_left - middle) / (left - middle)) ** 2
            )
            y_right = (
                peak
                - (peak - states[i + 1]) * ((x_right - middle) / (right - middle)) ** 2
            )
            x = np.concatenate([x_left, x_right[1:]])
            y = np.concatenate([y_left, y_right[1:]])
            ax.plot(
                x,
                y,
                color=config.maximum_color,
                linestyle=config.diagram_line_style,
                linewidth=config.line_width,
                label="Schematic TS connection" if i == 0 else None,
            )
            ax.annotate(
                f"TS {i + 1}: {peak:.3f} eV",
                (middle, peak),
                xytext=(0, config.font_size),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=config.legend_font_size,
            )
        ax.set(
            xticks=np.arange(len(states)),
            xticklabels=labels,
            xlabel="Reaction coordinate",
            ylabel=energy_label,
            title=title,
        )
        ax.grid(axis="y", alpha=config.grid_alpha)
        ax.margins(y=config.diagram_vertical_margin)
        fig.supxlabel(
            "Schematic curves; state and TS heights are supplied values",
            fontsize=config.legend_font_size,
        )
        for extension in config.plot_formats:
            path = prefix.with_name(prefix.name + "." + extension)
            fig.savefig(path, dpi=config.dpi)
            paths[extension] = path
        fig.clear()
    return paths
