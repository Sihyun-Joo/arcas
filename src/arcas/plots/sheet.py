"""Shared figure sizes, typography, axes, panel labels and export functions.

Create both the sheet and the artists within :func:`style_context`. Matplotlib
chooses fonts when it creates the text.

.. code-block:: python

    config = SheetConfig.from_yaml()
    with style_context(config):
        sheet = new_sheet(config, "single", 1, 2)
        # Draw on sheet.axes.
        panel_labels(sheet)
    sheet = replace(sheet, table=table, description=text)
    save_sheet(sheet, output_directory, "free_energy")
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
except ImportError as exc:  # pragma: no cover - varies by installation environment
    # Matplotlib is a optional dependency. It does not need to be installed in environments that
    # only perform structure generation and property calculations.
    raise ImportError(
        "arcas.plots requires matplotlib; install the ARCAS 'plots' extra"
    ) from exc

#: 1 inch = 25.4 mm (unit definition). Not within physical tolerance, so not included in YAML.
MM_PER_INCH = 25.4

#: Supported image formats. ``SheetConfig`` verifies the same list.
_SUPPORTED_OUTPUTS = frozenset({"png", "pdf", "svg"})

#: Record version in provenance for plot-related deployment name.
_PLOT_ENVIRONMENT_PACKAGES = ("matplotlib", "numpy", "pyarrow")


@dataclass(frozen=True, slots=True)
class PlotSheet:
    """A class that holds a diagram and the data to redraw it.

    Each sheet needs a data table and a description for reproducibility. After drawing on
    ``figure``, the plotting function fills ``table`` and ``description`` with
    ``dataclasses.replace`` and returns the updated sheet.

    Attributes
    ----------
    figure
        A matplotlib Figure created with mm size.
    axes
        Axes sorted in panel order (a, b, c …).
    config
        Style settings applied to this sheet. These settings are reapplied and recorded when
        saving.
    table
        Tidy data that allows reconstructing the same plot from this table. Append units to
        column names (e.g., ``G_OH_eV``).
    description
        Save a Markdown file named ``description.md`` containing the meanings of panels, axes,
        and lines, as well as the data processing methods.
    metadata
        Conditions for generating plots, specifically knowing only the plot function (e.g.,
        rendering time, WebGL capture manifest). Must be convertible to JSON and is recorded in
        the source attribution via ``save_sheet``.
    """

    figure: Figure
    axes: tuple[Axes, ...]
    config: SheetConfig
    table: pa.Table | None = None
    description: str | None = None
    metadata: dict[str, Any] | None = None


@contextmanager
def style_context(config: SheetConfig) -> Iterator[None]:
    """Apply matplotlib configuration scope with font registration, font size, and font inclusion
    settings.

    Parameters
    ----------
    config
        The :class:`SheetConfig` to apply. Only registers file entries that actually exist in
        ``font_files``.

    Behavior
    --------
    Unifies axis labels, tick marks, and legend sizes; aligns math text (mathtext) with the same
    font; uses "−" for minus signs; embeds fonts in PDF and SVG outputs. Restores previous
    settings when exiting the ``with`` block.

    Raises
    ------
    If the specified font cannot be found, a `FileNotFoundError` is raised because matplotlib
    silently falls back to its default font, which breaks font consistency in journal figures.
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
            f"Cannot find font {family!r}. Install the font or configure "
            "font.files in the sheet settings."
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
            # The font of characters in the equation matches that of the main text. Physical
            # quantities' slopes are written as $G$, and subscripts are written using \mathrm.
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.sf": family,
            "mathtext.tt": family,
            "mathtext.cal": family,
            "axes.unicode_minus": True,
            # 42 = TrueType included. 3 (Type 3) is not recognized as text by editing programs.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        yield


def _require_active_style(config: SheetConfig) -> None:
    """Prevent the creation of a sheet outside :func:`style_context` to ensure it is rendered with the
    specified font.
    """
    family = mpl.rcParams["font.family"]
    if (
        not family
        or family[0] != config.font_family
        or mpl.rcParams["font.size"] != config.font_size_pt
    ):
        raise RuntimeError("create and draw sheets inside style_context(config)")


def _close_box(ax: Axes, config: SheetConfig) -> None:
    """Draw all four spines and standardize line widths and tick lengths."""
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
    """Create a blank sheet of size mm and close all panel cell axes.

    Parameters
    ----------
    config
        The application style. The current style must match a previously active
        :func:`style_context` setting.
    width
        "single" (1-layer), "double" (2-layer) or mm integer.
    nrows, ncols
        Number of panel rows and columns.
    height_mm
        Sheet height. If None, it is panel width × `panel_aspect` × `nrows`.
    width_ratios
        Ratio of width (e.g., band panel to adjacent DOS panel). None means equal width.
    height_ratios
        Ratio of row heights (e.g., between the Total panel and projected panel of stacked
        pDOS). None implies equal heights.

    Returns
    -------
    The table and description are empty :class:`PlotSheet`. The axes follow row-major order (a,
    b, c ...).

    Raises
    ------
    Calling outside the style range raises ``RuntimeError``; incorrect size or panel count
    raises ``ValueError``.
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
    # Should not use pyplot to avoid dependency on GUI backend or global figure list.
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
    """Place a legend without borders in the area away from the axis.

    Parameters
    ----------
    loc
        Matplotlib location name. Selects a location that does not reference data.
    anchor
        Axes coordinates ``(x, y)``. Defines the legend's origin in conjunction with ``loc``.
    ncols
        Example list. If the number of items matches, it is displayed on a single line.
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
    """Label multiple panels with bold lowercase letters in the upper left."""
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
    """Generate a common template that makes diagram functions create a ``description.md`` file with
    the same format.

    Parameters
    ----------
    title
        A one-sentence description of the sheet.
    summary
        Illustration and panel composition shown.
    elements
        Pairs of elements and descriptions for panels, axes, lines, points and colors.
    columns
        List of (CSV column name, meaning and unit) tuples.
    notes
        Note on interpretation, purification, and statistical methods.

    Returns
    -------
    Markdown describing the figure. The caller records input paths and execution settings
    separately via ``save_sheet(provenance=...)``.
    """
    lines = [f"# {title}", "", "## Reading the figure", "", summary, ""]
    lines += ["| Element | Meaning |", "|---|---|"]
    lines += [f"| {name} | {meaning} |" for name, meaning in elements]
    lines += ["", "## Data", "", "Columns in `<stem>.csv`", ""]
    lines += [f"- `{name}`: {meaning}" for name, meaning in columns]
    lines += [
        "",
        "See `<stem>_provenance.json` for source paths, settings and input checksums.",
    ]
    if notes:
        lines += ["", "## Interpretation", ""]
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"


def _output_paths(
    directory: Path, stem: str, formats: Sequence[str]
) -> dict[str, Path]:
    """Generate all file paths created by a sheet. Append a unique stem to ensure no overlap even when
    multiple sheets exist in the same directory.
    """
    paths = {fmt: directory / f"{stem}.{fmt}" for fmt in formats}
    paths["csv"] = directory / f"{stem}.csv"
    paths["description"] = directory / f"{stem}_description.md"
    paths["provenance"] = directory / f"{stem}_provenance.json"
    return paths


def _archive_outputs(directory: Path, stem: str) -> Path | None:
    """Move existing outputs for the same stem to ``archives/<timestamp>/`` and return their location.

    Moves files in formats not currently configured (e.g., previously saved svg) to prevent
    mixing old and new versions within the same folder. Returns None if no files are to be
    moved.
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
    """Save the sheet as a plot file, reproducible CSV, description, and source record.

    Parameters
    ----------
    sheet
        A :class:`PlotSheet` filled with ``table`` and ``description``.
    directory
        Directory to save to. Created if it does not exist. Location is determined by the
        calling workflow.
    stem
        File stem, such as ``free_energy``. Path separators are not allowed.
    provenance
        Source information known to the caller (input file path/hash, calculation conditions,
        etc.) that should be storable in JSON format.
    archive_existing
        If ``True``, move existing files with the same stem to
        ``<directory>/archives/<YYYYMMDD_HHMMSS>/`` before saving the new version.
    figure_only
        If ``True``, save only figures. Use this when the caller already records the table and
        metadata separately.

    Behavior
    --------
    Writes ``<stem>.<format>`` (png/pdf/svg), ``<stem>.csv`` (unrounded),
    ``<stem>_description.md``, and ``<stem>_provenance.json``. The provenance record includes
    the actual style settings applied, SHA-256 hash of the output files, Git commit and package
    version, and the source of the caller.

    Returns
    -------
    Format name (``png``, ``pdf``, ``svg``, ``csv``, ``description``, ``provenance``) → path.

    Raises
    ------
    If ``table`` or ``description`` is empty, ``stem`` is invalid, or ``provenance`` cannot be
    converted to JSON, a ``ValueError`` is raised. If any output file already exists, no file is
    written and a ``FileExistsError`` is raised. Previous versions are not overwritten. If
    ``archive_existing=True``, existing files are moved.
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
        # Settings like pdf.fonttype are read at the time of saving, so the same style is
        # reapplied.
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
        # Only removes the file created in this call, ensuring that partially used sheets do not
        # leave abnormal results; since a file with the same name was not found prior to
        # writing, the user's file is not affected.
        for path in paths.values():
            path.unlink(missing_ok=True)
        raise
    return paths
