"""Check plot styling, exported data and provenance."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pa_csv
import pytest
import yaml

from arcas.plots.plot_config import SheetConfig

sheet_module = pytest.importorskip("arcas.plots.sheet")


@pytest.fixture(scope="module")
def config() -> SheetConfig:
    return SheetConfig.from_yaml()


@pytest.fixture(scope="module")
def font_ready(config: SheetConfig) -> None:
    """Use the configured family when it is available."""
    try:
        with sheet_module.style_context(config):
            pass
    except FileNotFoundError:
        pytest.skip("sheet font is not installed on this machine")


def _default_document() -> dict:
    path = Path(SheetConfig.from_yaml().source_path)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, document: dict) -> Path:
    path = tmp_path / "sheet.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_default_config_records_source(config: SheetConfig) -> None:
    assert config.source_path.endswith("plots/sheet.yaml")
    assert len(config.source_sha256) == 64
    assert config.marker == "o"
    assert set(config.formats) == {"png", "pdf", "svg"}
    assert config.raster_dpi == 600
    assert isinstance(config.categorical_colors, tuple)
    # The source record dictionary must be directly serializable to JSON.
    json.dumps(config.to_dict())


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("font", "size_pt", -6.0, "font_size_pt"),
        ("font", "size_pt", True, "font_size_pt"),
        ("output", "formats", ["png", "jpg"], "formats"),
        ("output", "formats", ["png", "png"], "formats"),
        ("output", "dpi", 600.0, "raster_dpi"),
        ("lines", "band_alpha", 1.5, "band_alpha"),
        ("panel_label", "offset", [0.0], "panel_label_offset"),
        ("colors", "categorical", [], "categorical_colors"),
    ],
)
def test_invalid_values_are_rejected(tmp_path, section, key, value, message) -> None:
    document = _default_document()
    document[section][key] = value
    with pytest.raises(ValueError, match=message):
        SheetConfig.from_yaml(_write(tmp_path, document))


def test_missing_font_files_use_only_an_explicit_fallback(tmp_path):
    doc = _default_document()
    font = doc["font"]
    font["files"] = [str(tmp_path / "missing.ttf")]
    resolved = SheetConfig.from_yaml(_write(tmp_path, doc))
    assert resolved.font_family == "DejaVu Sans"
    assert resolved.to_dict()["font_family"] == font["fallback_family"]
    del font["fallback_family"]
    assert SheetConfig.from_yaml(_write(tmp_path, doc)).font_family == font["family"]


def test_empty_font_file_list_keeps_the_requested_system_family(tmp_path):
    doc = _default_document()
    doc["font"]["files"] = []
    assert (
        SheetConfig.from_yaml(_write(tmp_path, doc)).font_family
        == doc["font"]["family"]
    )


def test_unknown_or_missing_keys_are_rejected(tmp_path) -> None:
    document = _default_document()
    document["axes"]["tick_width"] = 0.5
    with pytest.raises(ValueError, match="axes"):
        SheetConfig.from_yaml(_write(tmp_path, document))
    document = _default_document()
    del document["legend"]
    with pytest.raises(ValueError, match="missing"):
        SheetConfig.from_yaml(_write(tmp_path, document))
    document = _default_document()
    document["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        SheetConfig.from_yaml(_write(tmp_path, document))


def test_new_sheet_requires_style_context(config: SheetConfig) -> None:
    with pytest.raises(RuntimeError, match="style_context"):
        sheet_module.new_sheet(config)


def test_new_sheet_size_and_closed_axes(config: SheetConfig, font_ready) -> None:
    with sheet_module.style_context(config):
        sheet = sheet_module.new_sheet(config, "double", 1, 2)
    width, height = sheet.figure.get_size_inches() * sheet_module.MM_PER_INCH
    assert width == pytest.approx(config.double_width_mm)
    assert height == pytest.approx(config.double_width_mm / 2 * config.panel_aspect)
    assert len(sheet.axes) == 2
    for ax in sheet.axes:
        assert all(spine.get_visible() for spine in ax.spines.values())


def test_panel_labels_only_for_multiple_panels(config: SheetConfig, font_ready) -> None:
    with sheet_module.style_context(config):
        single = sheet_module.new_sheet(config)
        sheet_module.panel_labels(single)
        double = sheet_module.new_sheet(config, "double", 1, 2)
        sheet_module.panel_labels(double)
    assert [text.get_text() for text in single.axes[0].texts] == []
    labels = [ax.texts[0] for ax in double.axes]
    assert [label.get_text() for label in labels] == ["a", "b"]
    assert {label.get_fontweight() for label in labels} == {"bold"}
    assert {label.get_fontsize() for label in labels} == {config.panel_label_size_pt}


def _finished_sheet(config: SheetConfig):
    """Store a test sheet. Intentionally include a value that changes, such as 0.1 + 0.2, to
    demonstrate numerical variation.
    """
    x = [0.0, 1.0, 2.0]
    y = [0.1 + 0.2, -1.0 / 3.0, 2.0**0.5]
    with sheet_module.style_context(config):
        sheet = sheet_module.new_sheet(config)
        ax = sheet.axes[0]
        ax.plot(x, y, marker=config.marker, color=config.primary_color, label="Path")
        ax.set_xlabel("Reaction coordinate")
        ax.set_ylabel(r"$\Delta E$ (eV)")
        sheet_module.add_legend(ax, config, loc="upper right")
    table = pa.table({"step": x, "energy_eV": y})
    return dataclasses.replace(sheet, table=table, description="# Test sheet\n")


def test_save_sheet_writes_all_outputs(
    config: SheetConfig, font_ready, tmp_path
) -> None:
    sheet = _finished_sheet(config)
    paths = sheet_module.save_sheet(
        sheet, tmp_path / "out", "sample", provenance={"inputs": {"a.yaml": "0" * 64}}
    )
    assert set(paths) == {*config.formats, "csv", "description", "provenance"}
    assert all(path.is_file() for path in paths.values())

    # The reproduction CSV must return the original values unchanged, without rounding.
    restored = pa_csv.read_csv(paths["csv"])
    assert (
        restored.column("energy_eV").to_pylist()
        == sheet.table.column("energy_eV").to_pylist()
    )

    # The PDF must include fonts in TrueType format to remain as text in editing programs.
    pdf = paths["pdf"].read_bytes()
    expected_font = config.font_family.replace(" ", "").encode("ascii")
    assert b"/FontFile2" in pdf and expected_font in pdf
    assert b"Type3" not in pdf

    from PIL import Image

    with Image.open(paths["png"]) as image:
        assert image.info["dpi"][0] == pytest.approx(config.raster_dpi, rel=1e-3)

    record = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert record["sheet_config"]["source_sha256"] == config.source_sha256
    assert record["context"] == {"inputs": {"a.yaml": "0" * 64}}
    assert set(record["environment"]["versions"]) >= {"arcas", "matplotlib"}
    assert set(record["outputs"]) == set(paths) - {"provenance"}
    assert all(len(item["sha256"]) == 64 for item in record["outputs"].values())


def test_save_sheet_never_overwrites(config: SheetConfig, font_ready, tmp_path) -> None:
    sheet = _finished_sheet(config)
    (tmp_path / "sample.csv").write_text("old\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        sheet_module.save_sheet(sheet, tmp_path, "sample")
    # If any overlap occurs, nothing should be used.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sample.csv"]
    assert (tmp_path / "sample.csv").read_text(encoding="utf-8") == "old\n"


def test_save_sheet_requires_reproducible_data(
    config: SheetConfig, font_ready, tmp_path
) -> None:
    sheet = _finished_sheet(config)
    with pytest.raises(ValueError, match="table"):
        sheet_module.save_sheet(dataclasses.replace(sheet, table=None), tmp_path, "a")
    with pytest.raises(ValueError, match="description"):
        sheet_module.save_sheet(
            dataclasses.replace(sheet, description=" "), tmp_path, "a"
        )
    with pytest.raises(ValueError, match="stem"):
        sheet_module.save_sheet(sheet, tmp_path, "nested/a")
    with pytest.raises(ValueError, match="JSON serializable"):
        sheet_module.save_sheet(sheet, tmp_path, "a", provenance={"x": object()})
    assert list(tmp_path.iterdir()) == []
