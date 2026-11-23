"""모든 ARCAS 그림이 공유하는 논문 규격 sheet: 크기, 글꼴, 축, 패널 기호, 저장.

MANUAL Plot 원칙과 plot-sheet skill의 ``paper_plot.py``를 ARCAS 계층에 맞게 옮긴 모듈이다.
그림 종류별 모듈(``electrocatalysis``, ``reaction_path`` 등)은 이 모듈로 sheet를 만들고,
``workflows``는 :func:`save_sheet` 하나로 저장한다. 그림마다 저장 방식을 따로 구현하지 않는다.

사용 순서
--------
글꼴과 글씨 크기는 matplotlib가 글자를 **만드는 순간** 정해지므로, sheet 생성과 그리기는
반드시 :func:`style_context` 안에서 한다.

.. code-block:: python

    config = SheetConfig.from_yaml()
    with style_context(config):
        sheet = new_sheet(config, "single", 1, 2)
        ...                                  # sheet.axes에 그리기
        panel_labels(sheet)
    sheet = replace(sheet, table=table, description=text)
    save_sheet(sheet, output_directory, "01_free_energy")
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.csv as pa_csv

from arcas.config import describe_environment, file_sha256
from arcas.plots.plot_config import SheetConfig

try:
    import matplotlib as mpl
    from matplotlib import font_manager
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend
except ImportError as exc:  # pragma: no cover - 설치 환경에 따라 다름
    # matplotlib은 선택 의존성이다. 구조 생성·물성 계산만 하는 환경에는 설치하지 않아도 된다.
    raise ImportError(
        "arcas.plots requires matplotlib; install the ARCAS 'plots' extra"
    ) from exc

#: 1 inch = 25.4 mm (단위 정의). 물리 허용오차가 아니므로 YAML에 두지 않는다.
MM_PER_INCH = 25.4

#: 저장할 수 있는 그림 형식. ``SheetConfig``가 같은 목록을 검증한다.
_SUPPORTED_OUTPUTS = frozenset({"png", "pdf", "svg"})

#: 출처 기록에 버전을 남기는 그림 관련 배포 이름.
_PLOT_ENVIRONMENT_PACKAGES = ("matplotlib", "numpy", "pyarrow")


@dataclass(frozen=True, slots=True)
class PlotSheet:
    """그림 한 장과 그 그림을 다시 그릴 수 있는 데이터를 함께 담는다.

    MANUAL Plot [3]에 따라 모든 sheet는 재현용 표와 설명을 가져야 저장할 수 있다.
    그림 함수는 ``figure``에 그린 뒤 ``dataclasses.replace``로 ``table``과 ``description``을
    채워 반환한다.

    Attributes
    ----------
    figure
        mm 크기로 만든 matplotlib Figure.
    axes
        패널 순서(a, b, c …)대로 정렬한 Axes.
    config
        이 sheet에 적용한 스타일 설정. 저장할 때 같은 설정을 다시 적용하고 기록한다.
    table
        이 표만으로 같은 그림을 다시 그릴 수 있는 tidy 데이터. 열 이름에 단위를 붙인다
        (예: ``G_OH_eV``).
    description
        ``description.md``로 저장할 Markdown. 패널·축·선의 뜻과 데이터 처리 방법을 적는다.
    metadata
        그림을 만든 조건 중 그림 함수만 아는 것(예: 렌더링 시점, webgl 캡처 manifest).
        JSON으로 바꿀 수 있어야 하며 ``save_sheet``가 출처 기록에 넣는다.
    """

    figure: Figure
    axes: tuple[Axes, ...]
    config: SheetConfig
    table: pa.Table | None = None
    description: str | None = None
    metadata: dict[str, Any] | None = None


@contextmanager
def style_context(config: SheetConfig) -> Iterator[None]:
    """글꼴 등록, 글씨 크기, 글꼴 포함 설정을 적용한 matplotlib 설정 범위를 연다.

    입력값
    ------
    config
        적용할 :class:`SheetConfig`. ``font_files`` 중 실제로 있는 파일만 등록한다.

    기능
    ----
    축 이름·눈금·범례 크기를 통일하고, 수식(mathtext)도 같은 글꼴로 바로 세우며, 빼기 부호를
    "−"로 쓰고, PDF·SVG에 글꼴을 포함한다. ``with`` 범위를 벗어나면 이전 설정으로 돌아간다.

    오류
    ----
    지정한 글꼴을 어디서도 찾지 못하면 ``FileNotFoundError``. matplotlib 기본 글꼴로 조용히
    바뀌면 논문 그림의 글꼴 통일이 깨지기 때문이다.
    """
    for candidate in config.font_files:
        path = Path(candidate).expanduser()
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    family = config.font_family
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError as exc:
        raise FileNotFoundError(
            f"font {family!r} was not found; copy the font files to ~/.fonts "
            "(MANUAL 01_User_Instruction/06_manual_sync.md section 5)"
        ) from exc
    ink = config.ink_color
    with mpl.rc_context(
        {
            "font.family": family,
            "font.size": config.font_size_pt,
            "axes.labelsize": config.label_size_pt,
            "xtick.labelsize": config.tick_size_pt,
            "ytick.labelsize": config.tick_size_pt,
            "legend.fontsize": config.legend_size_pt,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "lines.linewidth": config.line_width,
            "lines.markersize": config.marker_size,
            "image.cmap": config.sequential_cmap,
            "axes.prop_cycle": mpl.cycler(color=list(config.categorical_colors)),
            # 수식 안의 글자도 본문과 같은 글꼴로 맞춘다. 물리량 기울임은 $G$, 첨자는 \mathrm로 쓴다.
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.sf": family,
            "mathtext.tt": family,
            "mathtext.cal": family,
            "axes.unicode_minus": True,
            # 42 = TrueType 포함. 3(Type 3)은 편집 프로그램에서 글자로 인식되지 않는다.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        yield


def _require_active_style(config: SheetConfig) -> None:
    """:func:`style_context` 밖에서 sheet를 만들면 기본 글꼴로 그려지므로 미리 막는다."""
    family = mpl.rcParams["font.family"]
    if (
        not family
        or family[0] != config.font_family
        or mpl.rcParams["font.size"] != config.font_size_pt
    ):
        raise RuntimeError("create and draw sheets inside style_context(config)")


def _close_box(ax: Axes, config: SheetConfig) -> None:
    """네 변 축선을 모두 그리고 축선·눈금 두께와 길이를 통일한다(MANUAL Plot [5])."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(config.spine_width)
    ax.tick_params(
        which="major",
        length=config.tick_length,
        width=config.spine_width,
        pad=config.tick_pad,
    )
    ax.tick_params(
        which="minor", length=config.minor_tick_length, width=config.spine_width
    )
    ax.xaxis.labelpad = config.label_pad
    ax.yaxis.labelpad = config.label_pad


def new_sheet(
    config: SheetConfig,
    width: str | float = "single",
    nrows: int = 1,
    ncols: int = 1,
    *,
    height_mm: float | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
) -> PlotSheet:
    """mm 크기의 빈 sheet를 만들고 모든 패널의 축 상자를 닫는다.

    입력값
    ------
    config
        적용할 스타일. 현재 열려 있는 :func:`style_context`와 같은 설정이어야 한다.
    width
        ``"single"``(1단), ``"double"``(2단) 또는 mm 숫자.
    nrows, ncols
        패널 행·열 수.
    height_mm
        sheet 높이. ``None``이면 패널 너비 × ``panel_aspect`` × ``nrows``.
    width_ratios
        열 너비 비율(예: band 패널과 옆 DOS 패널). ``None``이면 같은 너비.
    height_ratios
        행 높이 비율(예: 쌓은 pDOS의 Total 패널과 투영 패널). ``None``이면 같은 높이.

    반환값
    ------
    ``table``과 ``description``이 빈 :class:`PlotSheet`. 축은 행 우선 순서(a, b, c …)다.

    오류
    ----
    style 범위 밖에서 호출하면 ``RuntimeError``, 크기나 패널 수가 잘못되면 ``ValueError``.
    """
    _require_active_style(config)
    widths = {"single": config.single_width_mm, "double": config.double_width_mm}
    if isinstance(width, str):
        if width not in widths:
            raise ValueError("width must be 'single', 'double' or a length in mm")
        width_mm = widths[width]
    else:
        width_mm = width
    for name, value in (("nrows", nrows), ("ncols", ncols)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if height_mm is None:
        height_mm = width_mm / ncols * config.panel_aspect * nrows
    for name, value in (("width", width_mm), ("height_mm", height_mm)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be a positive length in mm")
    figure = Figure(
        figsize=(float(width_mm) / MM_PER_INCH, float(height_mm) / MM_PER_INCH),
        facecolor="white",
        layout="constrained",
    )
    # pyplot을 쓰지 않아야 GUI backend나 전역 figure 목록에 의존하지 않는다.
    FigureCanvasAgg(figure)
    gridspec = {}
    if width_ratios is not None:
        gridspec["width_ratios"] = list(width_ratios)
    if height_ratios is not None:
        gridspec["height_ratios"] = list(height_ratios)
    axes = tuple(
        figure.subplots(
            nrows, ncols, squeeze=False, gridspec_kw=gridspec or None
        ).ravel()
    )
    for ax in axes:
        _close_box(ax, config)
    return PlotSheet(figure=figure, axes=axes, config=config)


def add_legend(
    ax: Axes,
    config: SheetConfig,
    loc: str = "best",
    anchor: tuple[float, float] | None = None,
    ncols: int = 1,
) -> Legend:
    """테두리 없는 범례를 축 안 빈 곳에 둔다.

    입력값
    ------
    loc
        matplotlib 위치 이름. 데이터를 가리지 않는 위치를 고른다.
    anchor
        축 좌표 ``(x, y)``. ``loc``과 함께 범례의 기준점을 정한다.
    ncols
        범례 열 수. 항목 수와 같게 주면 한 줄로 펼친다.
    """
    kwargs: dict[str, Any] = {
        "loc": loc,
        "ncols": ncols,
        "frameon": config.legend_frameon,
        "handlelength": config.legend_handle_length,
        "borderaxespad": config.legend_border_pad,
    }
    if anchor is not None:
        kwargs["bbox_to_anchor"] = anchor
    return ax.legend(**kwargs)


def panel_labels(sheet: PlotSheet) -> None:
    """패널이 2개 이상이면 굵은 소문자 a, b, c를 각 패널 왼쪽 위에 붙인다(MANUAL Plot [10])."""
    if len(sheet.axes) < 2:
        return
    config = sheet.config
    for index, ax in enumerate(sheet.axes):
        ax.text(
            *config.panel_label_offset,
            chr(ord("a") + index),
            transform=ax.transAxes,
            fontsize=config.panel_label_size_pt,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


def format_description(
    title: str,
    summary: str,
    elements: Sequence[tuple[str, str]],
    columns: Sequence[tuple[str, str]],
    notes: Sequence[str] = (),
) -> str:
    """그림 함수들이 같은 형식의 ``description.md``를 만들도록 하는 공통 틀.

    입력값
    ------
    title
        sheet의 메시지 한 문장.
    summary
        그림이 보여 주는 것과 패널 구성.
    elements
        (요소, 뜻) 목록. 패널·축·선·점·색의 뜻(MANUAL Plot [3]).
    columns
        (CSV 열 이름, 뜻과 단위) 목록.
    notes
        해석 시 주의, 정제·통계 방법 등.

    반환값
    ------
    plot-sheet skill의 ``description_template.md``와 같은 절 구성의 Markdown. 데이터 원본 경로와
    실행 조건은 workflow가 ``save_sheet(provenance=...)``로 따로 남긴다.
    """
    lines = [f"# {title}", "", "## 그림이 보여 주는 것", "", summary, ""]
    lines += ["| 요소 | 뜻 |", "|---|---|"]
    lines += [f"| {name} | {meaning} |" for name, meaning in elements]
    lines += ["", "## 데이터", "", "`<stem>.csv` 열:", ""]
    lines += [f"- `{name}`: {meaning}" for name, meaning in columns]
    lines += ["", "원본 경로·설정·입력 hash는 `<stem>_provenance.json`에 있다."]
    if notes:
        lines += ["", "## 해석 시 주의", ""]
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def _output_paths(
    directory: Path, stem: str, formats: Sequence[str]
) -> dict[str, Path]:
    """한 sheet가 만드는 모든 파일 경로. 한 디렉터리에 여러 sheet가 있어도 겹치지 않게 stem을 붙인다."""
    paths = {fmt: directory / f"{stem}.{fmt}" for fmt in formats}
    paths["csv"] = directory / f"{stem}.csv"
    paths["description"] = directory / f"{stem}_description.md"
    paths["provenance"] = directory / f"{stem}_provenance.json"
    return paths


def _archive_outputs(directory: Path, stem: str) -> Path | None:
    """같은 stem의 이전 sheet 파일을 모두 ``archives/<시각>/``으로 옮기고 그 위치를 반환한다.

    지금 설정에 없는 형식(예: 예전에 저장한 svg)도 함께 옮겨, 새 판과 옛 판이 같은 폴더에
    섞이지 않게 한다. 옮길 파일이 없으면 아무것도 만들지 않고 ``None``을 반환한다.
    """
    candidates = _output_paths(directory, stem, sorted(_SUPPORTED_OUTPUTS))
    present = [path for path in candidates.values() if path.exists()]
    if not present:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = directory / "archives" / stamp
    target.mkdir(parents=True, exist_ok=True)
    for path in present:
        destination = target / path.name
        if destination.exists():
            raise FileExistsError(f"archive target already exists: {destination}")
        path.rename(destination)
    return target


def save_sheet(
    sheet: PlotSheet,
    directory: str | Path,
    stem: str,
    *,
    provenance: Mapping[str, Any] | None = None,
    archive_existing: bool = False,
    figure_only: bool = False,
) -> dict[str, Path]:
    """sheet를 그림 파일, 재현용 CSV, 설명, 출처 기록으로 저장한다.

    입력값
    ------
    sheet
        ``table``과 ``description``을 채운 :class:`PlotSheet`.
    directory
        저장할 디렉터리. 없으면 만든다. 위치는 호출하는 workflow가 정한다.
    stem
        파일 이름 앞부분. MANUAL Plot [11]에 따라 ``01_free_energy``처럼 번호를 붙이는 것을
        권장한다. 경로 구분자는 쓸 수 없다.
    provenance
        호출자가 아는 출처(입력 파일 경로·hash, 계산 조건 등). JSON으로 저장할 수 있어야 한다.
    archive_existing
        ``True``면 같은 stem의 이전 파일을 지우지 않고 ``<directory>/archives/<YYYYMMDD_HHMMSS>/``로
        옮긴 뒤 새로 저장한다(MANUAL Plot [12]). 결과를 다시 그리는 workflow가 쓴다.
    figure_only
        ``True``면 그림 파일만 쓴다. 호출자가 이미 재현용 표와 metadata를 따로 남기고 파일
        목록이 계약으로 고정된 경우(Tower VASP 검증 report)에만 쓴다.

    기능
    ----
    ``<stem>.<형식>``(설정의 png/pdf/svg), ``<stem>.csv``(반올림 없음),
    ``<stem>_description.md``, ``<stem>_provenance.json``을 쓴다. 출처 기록에는 실제 적용한
    스타일 설정, 출력 파일 SHA-256, Git commit과 패키지 버전, 호출자 출처가 들어간다.

    반환값
    ------
    형식 이름(``png``, ``pdf``, ``svg``, ``csv``, ``description``, ``provenance``) → 경로.

    오류
    ----
    ``table``이나 ``description``이 비었거나, ``stem``이 잘못되었거나, ``provenance``를 JSON으로
    바꿀 수 없으면 ``ValueError``. 쓸 파일 중 하나라도 이미 있으면 아무것도 쓰지 않고
    ``FileExistsError``. 이전 판은 덮어쓰지 않는다. ``archive_existing=True``이면 옮긴다.
    """
    if not isinstance(stem, str) or not stem.strip() or Path(stem).name != stem:
        raise ValueError("stem must be a nonempty file name without directories")
    if not figure_only and (
        not isinstance(sheet.table, pa.Table) or sheet.table.num_columns == 0
    ):
        raise ValueError("sheet.table must be a pyarrow Table with at least one column")
    if not figure_only and (
        not isinstance(sheet.description, str) or not sheet.description.strip()
    ):
        raise ValueError("sheet.description must be nonempty Markdown")
    context = dict(provenance or {})
    plot_metadata = dict(sheet.metadata or {})
    try:
        json.dumps([context, plot_metadata], allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "provenance and sheet.metadata must be JSON serializable"
        ) from exc

    config = sheet.config
    output = Path(directory).expanduser().resolve()
    paths = _output_paths(output, stem, config.formats)
    if figure_only:
        paths = {fmt: paths[fmt] for fmt in config.formats}
    if archive_existing:
        _archive_outputs(output, stem)
    existing = sorted(str(path) for path in paths.values() if path.exists())
    if existing:
        raise FileExistsError(f"sheet outputs already exist: {existing}")
    output.mkdir(parents=True, exist_ok=True)

    try:
        # 글꼴 포함(pdf.fonttype) 같은 설정은 저장 순간에 읽히므로 같은 스타일을 다시 적용한다.
        with style_context(config):
            for fmt in config.formats:
                sheet.figure.savefig(
                    paths[fmt],
                    format=fmt,
                    dpi=config.raster_dpi,
                    facecolor="white",
                    bbox_inches="tight",
                    pad_inches=config.pad_inches,
                )
        if figure_only:
            return paths
        pa_csv.write_csv(sheet.table, paths["csv"])
        paths["description"].write_text(
            sheet.description.rstrip() + "\n", encoding="utf-8"
        )

        record = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sheet_config": config.to_dict(),
            "environment": describe_environment(_PLOT_ENVIRONMENT_PACKAGES),
            "outputs": {
                name: {"path": str(path), "sha256": file_sha256(path)}
                for name, path in paths.items()
                if name != "provenance"
            },
            "plot_metadata": plot_metadata,
            "context": context,
        }
        paths["provenance"].write_text(
            json.dumps(record, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except BaseException:
        # 일부만 쓰인 sheet가 정상 결과처럼 남지 않게 이번 호출이 만든 파일만 지운다.
        # 쓰기 전에 같은 이름이 없음을 확인했으므로 사용자 파일은 대상이 아니다.
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    return paths
