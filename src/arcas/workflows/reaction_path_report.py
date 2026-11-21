"""실행기/모델과 분리한 중립 반응 경로 CSV·그림 출력.

그림은 :mod:`arcas.plots.reaction_path`가 만들고 이 모듈은 저장 위치와 형식만 정한다.
함수 이름과 반환값(형식 → 경로)은 기존 NEB workflow·Tower VASP 호출부를 위해 유지한다.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

from arcas.plots.plot_config import ReactionPathPlotConfig, SheetConfig
from arcas.plots.reaction_path import (
    check_diagram_inputs,
    plot_convergence_history,
    plot_path_profile,
    plot_reaction_diagram,
)
from arcas.plots.sheet import PlotSheet, save_sheet, style_context
from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary


def check_plot(config: ReactionPathConfig) -> None:
    """자동 그림을 요청했는데 그림 설정·글꼴·matplotlib이 없으면 비싼 계산 전에 알린다."""
    if config.plot_enabled:
        sheet_config = SheetConfig.from_yaml()
        ReactionPathPlotConfig.from_yaml()
        with style_context(sheet_config):
            pass


def _summary(value):
    """이미 properties에서 계산한 값만 출력하고 장벽 공식을 복제하지 않는다."""
    return value.to_dict() if isinstance(value, ReactionPathSummary) else dict(value)


def _save(
    sheet: PlotSheet, output_prefix, config: ReactionPathConfig, context: dict
) -> dict[str, Path]:
    """``ReactionPathConfig.plot_formats``로 저장하고 형식별 그림 경로만 돌려준다.

    같은 run을 다시 그리면(``regenerate_neb_outputs``) 이전 판을 ``archives/``로 옮긴다.
    """
    prefix = Path(output_prefix).expanduser()
    sheet = replace(sheet, config=replace(sheet.config, formats=config.plot_formats))
    paths = save_sheet(
        sheet,
        prefix.parent,
        prefix.name,
        provenance={"reaction_path_config": config.to_dict(), **context},
        archive_existing=True,
    )
    return {fmt: paths[fmt] for fmt in config.plot_formats}


def plot_path(
    summary,
    *,
    output_prefix,
    config: ReactionPathConfig,
    status="unknown",
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """입력값: properties summary, 출력 prefix, 공통 설정과 수치 상태.

    반환값: 형식별 그림 경로. 실제 이미지 점을 연결하며 TS 포물선 도식과 섞지 않는다.
    그림을 끈 설정이면 아무것도 만들지 않고 빈 dict를 반환한다.
    """
    if not config.plot_enabled:
        return {}
    sheet = plot_path_profile(
        _summary(summary), status=status, config=plot_config, sheet_config=sheet_config
    )
    return _save(sheet, output_prefix, config, {"status": status})


def plot_convergence(
    history,
    *,
    output_prefix,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """입력값: stage_id/step/residual 기록. 반환값: 형식별 수렴 그림 경로.

    기록이 없으면 그림을 만들지 않는다. IDPP 목적함수는 물리 NEB residual이 아니므로
    history에 섞지 않는다.
    """
    if not config.plot_enabled:
        return {}
    history = list(history)
    if not history:
        return {}
    sheet = plot_convergence_history(
        history,
        status=status,
        thresholds=thresholds,
        config=plot_config,
        sheet_config=sheet_config,
    )
    return _save(sheet, output_prefix, config, {"status": status})


def export_report(
    summary,
    history,
    *,
    output_directory,
    config: ReactionPathConfig,
    status="unknown",
    thresholds=None,
) -> dict[str, Path]:
    """입력값: 저장된 summary/수렴 scalar 기록. 반환값: CSV와 형식별 그림 경로.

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
    title=None,
    energy_label=r"$E$ (eV)",
    plot_config: ReactionPathPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, Path]:
    """같은 기준의 상태/TS 높이를 보존하며 TS를 포물선 모양으로 연결한 도식을 저장한다.

    입력값
    ------
    state_energies_eV, transition_state_energies_eV, state_labels, energy_label
        :func:`arcas.plots.reaction_path.plot_reaction_diagram`과 같다.
    output_prefix
        확장자를 제외한 출력 경로.
    title
        호환용 인자. MANUAL Plot [1]에 따라 그림에 쓰지 않고 출처 기록에만 남긴다.

    반환값
    ------
    형식별 그림 경로. 입력이 잘못되면 그림 설정과 무관하게 ``ValueError``를 낸다.
    """
    if not isinstance(config, ReactionPathConfig):
        raise TypeError("config must be ReactionPathConfig")
    if not config.plot_enabled:
        # 그림을 끈 설정에서도 입력 오류는 똑같이 알린다.
        check_diagram_inputs(
            state_energies_eV, transition_state_energies_eV, state_labels
        )
        return {}
    sheet = plot_reaction_diagram(
        state_energies_eV,
        transition_state_energies_eV,
        state_labels=state_labels,
        energy_label=energy_label,
        config=plot_config,
        sheet_config=sheet_config,
    )
    return _save(sheet, output_prefix, config, {"title": title})
