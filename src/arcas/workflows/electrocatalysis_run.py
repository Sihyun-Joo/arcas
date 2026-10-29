"""흡착에너지 한 묶음에서 electrocatalysis 결과와 반응 수 × 2 diagram을 만든다.

```text
O/OH/OOH (+ 선택 H) E_ads
 → ElectrocatalysisConfig 한 번 로드
 → properties.calculate_overpotentials
 → electrocatalysis_result.yaml
 → (HER/)OER/ORR × solv/nonsolv free_energy_diagram.png
```

어떤 반응이 있는지는 ``result.reactions``가 정한다. H가 없으면 HER 행이 빠져 2×2가 된다.

과전압과 전위 의존 자유에너지 공식은 :mod:`arcas.properties.electrocatalysis`에만 있다. 이
workflow는 계산 결과를 배치하고 저장할 뿐 물리식을 다시 쓰지 않는다.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from arcas.properties.electrocatalysis import (
    ADSORBATE_LABELS,
    ElectrocatalysisResult,
    calculate_overpotentials,
)
from arcas.properties.property_config import ElectrocatalysisConfig
from arcas.storage.atomic_documents import write_atomic_yaml

_CORRECTION_COLUMNS = ("solv", "nonsolv")


def _equilibrium_potential(
    reaction: str,
    config: ElectrocatalysisConfig,
) -> float:
    """그림에 표시할 반응별 평형전위를 설정에서 읽는다."""

    if reaction == "her":
        return float(config.her_equilibrium_potential_V)
    if reaction in {"oer", "orr"}:
        return float(config.oer_orr_equilibrium_potential_V)
    raise ValueError(f"unknown electrocatalysis reaction: {reaction!r}")


def _draw_flat_free_energy_path(
    axis,
    energies_eV: tuple[float, ...],
    *,
    state_width_fraction: float,
    color: str,
    label: str,
    pds_step_index: int | None = None,
    pds_arrow_color: str | None = None,
    pds_arrow_line_width: float | None = None,
    pds_arrow_head_size: float | None = None,
):
    """각 상태는 수평 실선, 상태 사이는 기울어진 점선 또는 PDS 화살표로 그린다.

    상태의 자유에너지는 한 점이 아니라 해당 intermediate가 머무는 plateau이므로 수평선으로
    표시한다. 점선은 계산한 transition-state barrier가 아니라 상태 사이의 시각적 연결일
    뿐이라는 점을 실선과 구분한다. PDS 화살표도 barrier를 뜻하지 않으며 평형전위에서 가장
    불리한 반응 단계를 눈으로 찾기 쉽게 표시할 뿐이다.
    """

    if pds_step_index is not None:
        if not 0 <= pds_step_index < len(energies_eV) - 1:
            raise ValueError("pds_step_index is outside the free-energy path")
        if (
            pds_arrow_color is None
            or pds_arrow_line_width is None
            or pds_arrow_head_size is None
        ):
            raise ValueError("PDS arrow style is required when pds_step_index is set")

    half_width = state_width_fraction / 2.0
    legend_handle = None
    for index, energy in enumerate(energies_eV):
        state_line = axis.plot(
            (index - half_width, index + half_width),
            (energy, energy),
            color=color,
            linewidth=2.0,
            label=label if index == 0 else "_nolegend_",
        )[0]
        if legend_handle is None:
            legend_handle = state_line
        if index + 1 < len(energies_eV):
            if index == pds_step_index:
                axis.annotate(
                    "",
                    xy=(index + 1 - half_width, energies_eV[index + 1]),
                    xytext=(index + half_width, energy),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": pds_arrow_color,
                        "linewidth": pds_arrow_line_width,
                        "mutation_scale": pds_arrow_head_size,
                    },
                )
            else:
                axis.plot(
                    (index + half_width, index + 1 - half_width),
                    (energy, energies_eV[index + 1]),
                    color=color,
                    linestyle=":",
                    linewidth=1.5,
                )
    return legend_handle


def _plot_free_energy_grid(
    result: ElectrocatalysisResult,
    *,
    config: ElectrocatalysisConfig,
    output_path: Path,
) -> Path:
    """결과가 가진 반응을 행으로, solv/nonsolv를 열로 가진 그림 한 장을 저장한다.

    기능
    ------
    같은 반응의 solv/nonsolv 패널만 y축을 공유한다. HER의 작은 에너지 차이가 4.92 eV 규모의
    OER/ORR 축에 눌려 보이지 않는 문제를 피하면서 두 correction 조건은 직접 비교할 수 있다.
    행 수는 ``result.reactions``가 정한다(H가 없는 결과는 OER/ORR 2행).

    주의
    ----
    ``matplotlib``은 이 함수 안에서만 import한다. 구조 생성이나 순수 물성 계산은 plotting
    선택 의존성이 없어도 import되어야 하기 때문이다.

    그림 크기는 행 수와 무관하게 YAML의 ``figure_size_inches``를 그대로 쓴다. 행 수에 따라
    크기를 바꾸는 규칙을 코드가 만들면 그 규칙이 config 밖의 숨은 상수가 되기 때문이다.
    2행에 맞는 크기가 필요하면 호출자가 다른 설정을 ``config=``로 넘긴다.
    """

    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "free-energy diagram generation requires matplotlib; install the "
            "ARCAS 'validation' extra in the multi conda environment"
        ) from exc

    figure, axes = plt.subplots(
        nrows=len(result.reactions),
        ncols=2,
        figsize=config.figure_size_inches,
        sharey="row",
        constrained_layout=True,
        squeeze=False,
    )
    # legend를 사용자가 요청한 위치로 조금 내리되 첫 행을 가리지 않도록, constrained-layout이
    # 사용할 영역의 위쪽 경계를 YAML 값으로 제한한다.
    figure.get_layout_engine().set(rect=(0.0, 0.0, 1.0, config.plot_area_top))
    legend_items: dict[str, object] = {}
    try:
        for row, reaction in enumerate(result.reactions):
            equilibrium_potential = _equilibrium_potential(reaction, config)
            for column, correction in enumerate(_CORRECTION_COLUMNS):
                axis = axes[row][column]
                path = result.path(reaction, correction)
                x_values = tuple(range(len(path.state_labels)))

                if config.show_zero_potential:
                    zero_line = _draw_flat_free_energy_path(
                        axis,
                        path.free_energies_at_potential(0.0),
                        state_width_fraction=config.state_width_fraction,
                        color="black",
                        label="U = 0 V",
                    )
                    legend_items.setdefault("U = 0 V", zero_line)

                show_distinct_equilibrium = config.show_equilibrium_potential and (
                    not config.show_zero_potential or equilibrium_potential != 0.0
                )
                if show_distinct_equilibrium:
                    label = f"U = {equilibrium_potential:g} V"
                    pds_step_index = None
                    if config.show_pds_arrow and reaction in {"oer", "orr"}:
                        pds_step_index = path.step_labels.index(
                            path.potential_determining_step
                        )
                    equilibrium_line = _draw_flat_free_energy_path(
                        axis,
                        path.free_energies_at_potential(equilibrium_potential),
                        state_width_fraction=config.state_width_fraction,
                        color="tab:orange",
                        label=label,
                        pds_step_index=pds_step_index,
                        pds_arrow_color=config.pds_arrow_color,
                        pds_arrow_line_width=config.pds_arrow_line_width,
                        pds_arrow_head_size=config.pds_arrow_head_size,
                    )
                    legend_items.setdefault(label, equilibrium_line)

                axis.set_xticks(x_values, path.state_labels)
                axis.set_title(
                    f"{reaction.upper()} — {correction}",
                    fontsize=config.font_size,
                )
                axis.set_xlabel("Reaction coordinate", fontsize=config.font_size)
                if column == 0:
                    axis.set_ylabel("Free energy (eV)", fontsize=config.font_size)
                axis.tick_params(axis="both", labelsize=config.font_size)
                axis.grid(axis="y", alpha=0.25)

                annotation = (
                    f"η = {path.overpotential_V:.3f} V\n"
                    f"PDS: {path.potential_determining_step}"
                )
                if path.limiting_potential_V is not None:
                    annotation += (
                        f"\n$U_{{\\mathrm{{L}}}}$ = {path.limiting_potential_V:.3f} V"
                    )
                annotation_location = config.annotation_location(reaction)
                annotation_is_upper = annotation_location == "upper_left"
                annotation_y = (
                    1.0 - config.annotation_margin_fraction
                    if annotation_is_upper
                    else config.annotation_margin_fraction
                )
                axis.text(
                    config.annotation_margin_fraction,
                    annotation_y,
                    annotation,
                    transform=axis.transAxes,
                    ha="left",
                    va="top" if annotation_is_upper else "bottom",
                    fontsize=config.font_size,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
                )

        if legend_items:
            figure.legend(
                handles=list(legend_items.values()),
                labels=list(legend_items),
                loc="outside upper center",
                bbox_to_anchor=config.legend_anchor,
                ncols=len(legend_items),
                fontsize=config.legend_font_size,
            )
        figure.savefig(output_path, dpi=config.dpi)
    finally:
        plt.close(figure)
    return output_path


def _result_document(
    result: ElectrocatalysisResult,
    *,
    adsorption_energies_eV: Mapping[str, float],
    config: ElectrocatalysisConfig,
    method_id: str | None,
    adsorbate_reference_set_id: str | None,
) -> dict[str, object]:
    """중복 ID나 plot metadata 없이 재현에 필요한 결과 문서를 만든다."""

    document: dict[str, object] = {
        "schema_version": 1,
        "correction_source": config.correction_source,
        "overpotential_unit": "V",
        "inputs": {
            "adsorption_energies_eV": {
                label: float(adsorption_energies_eV[label])
                for label in ADSORBATE_LABELS
                if label in adsorption_energies_eV  # 선택 입력 H는 넘긴 경우에만 기록
            },
            "free_energy_corrections_eV": {
                "solv": config.solv.as_dict(),
                "nonsolv": config.nonsolv.as_dict(),
            },
            "equilibrium_potentials_V": {
                "her": float(config.her_equilibrium_potential_V),
                "oer_orr": float(config.oer_orr_equilibrium_potential_V),
            },
        },
    }
    provenance = {
        key: value
        for key, value in {
            "method_id": method_id,
            "adsorbate_reference_set_id": adsorbate_reference_set_id,
        }.items()
        if value is not None
    }
    if provenance:
        document["provenance"] = provenance
    document.update(result.to_dict())
    return document


def run_electrocatalysis(
    adsorption_energies_eV: Mapping[str, float],
    *,
    output_directory: str | Path,
    config: ElectrocatalysisConfig | None = None,
    method_id: str | None = None,
    adsorbate_reference_set_id: str | None = None,
) -> ElectrocatalysisResult:
    """과전압을 계산하고 결과 YAML과 반응 수 × 2 free-energy diagram을 저장한다.

    입력값
    ------
    adsorption_energies_eV
        ``O``, ``OH``, ``OOH`` 흡착에너지(eV)와 선택적으로 ``H``. H가 없으면 HER 행과 HER
        과전압이 빠진다. 같은 method와 reference set으로 계산된 값이어야 한다.
    output_directory
        ``electrocatalysis_result.yaml``과 ``free_energy_diagram.png``를 새로 만들 directory.
    config
        실행 시작 시 읽은 immutable 설정. ``None``일 때만 기본 YAML을 한 번 읽는다.
    method_id, adsorbate_reference_set_id
        선택적인 계산 provenance. 제공한 값만 결과 문서에 한 번 기록하며 물리식에는 쓰지 않는다.

    반환값
    ------
    파일에 저장한 것과 동일한 :class:`ElectrocatalysisResult`.

    오류
    ----
    같은 이름의 결과 파일이 이미 있으면 덮어쓰지 않고 중단한다. 서로 다른 입력의 결과가 같은
    directory에서 조용히 섞이는 것을 막기 위해서다.
    """

    resolved_config = config or ElectrocatalysisConfig.from_yaml()
    result = calculate_overpotentials(
        adsorption_energies_eV,
        config=resolved_config,
    )
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "electrocatalysis_result.yaml"
    diagram_path = output / "free_energy_diagram.png"
    existing = [path.name for path in (result_path, diagram_path) if path.exists()]
    if existing:
        raise FileExistsError(
            f"electrocatalysis output already exists in {output}: {existing}"
        )

    try:
        _plot_free_energy_grid(
            result,
            config=resolved_config,
            output_path=diagram_path,
        )
        write_atomic_yaml(
            result_path,
            _result_document(
                result,
                adsorption_energies_eV=adsorption_energies_eV,
                config=resolved_config,
                method_id=method_id,
                adsorbate_reference_set_id=adsorbate_reference_set_id,
            ),
            replace_existing=False,
            inline_sequences=True,
        )
    except Exception:
        # 이 실행이 방금 만들기 시작한 그림만 지운다. plot/YAML 저장 실패 뒤 부분 그림만 정상
        # 결과처럼 남는 것을 막기 위한 정리이며 기존 사용자 파일은 preflight 때문에 대상이 아니다.
        diagram_path.unlink(missing_ok=True)
        raise
    return result
