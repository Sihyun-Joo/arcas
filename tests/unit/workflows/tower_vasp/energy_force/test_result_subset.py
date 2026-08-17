from __future__ import annotations

import csv
import shutil

import numpy as np
import pytest
import yaml

import arcas.workflows.tower_vasp.energy_force.result_subset as result_subset
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.workflows import export_energy_force_subset
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig


def _pair_row(adsorbate: str, index: int) -> dict[str, object]:
    """부분집합 export 계약 시험에 필요한 정상 pair 한 행을 만든다."""

    natoms = 2
    vasp_forces = np.asarray(
        [0.0, 0.5, -0.5, 0.0, 1.5 + index, -0.25], dtype=float
    )
    sevennet_forces = vasp_forces + np.asarray(
        [0.1, -0.1, 0.2, 0.0, 0.2, -0.2], dtype=float
    )
    force_error = sevennet_forces - vasp_forces
    vasp_per_atom = -12.0 + 0.1 * index
    sevennet_per_atom = vasp_per_atom + 0.05
    frame_id = f"{adsorbate}-frame-{index:02d}"
    return {
        "campaign_id": "source-campaign",
        "frame_id": frame_id,
        "task_id": f"task-{frame_id}",
        "surface_id": f"surface-{index}",
        "adsorbate": adsorbate,
        "natoms": natoms,
        "atomic_numbers": [29, 1],
        "tags": [1, 2],
        "primary_parity_included": True,
        "selected_anomaly_detected_codes": [],
        "audit_membership_codes": [],
        "sevennet_energy_eV": sevennet_per_atom * natoms,
        "vasp_e0_eV": vasp_per_atom * natoms,
        "vasp_free_energy_eV": vasp_per_atom * natoms - 0.01,
        "sevennet_energy_per_atom_eV": sevennet_per_atom,
        "vasp_e0_per_atom_eV": vasp_per_atom,
        "energy_per_atom_error_sevennet_minus_vasp_e0_eV": 0.05,
        "sevennet_forces_eV_A": sevennet_forces.tolist(),
        "vasp_forces_eV_A": vasp_forces.tolist(),
        "force_error_eV_A": force_error.tolist(),
        "method_id": "rpbe-d3",
        "sevennet_protocol_id": "single-point-with-forces-v1",
        "vasp_protocol_id": "oc20-rpbe-d3-static-v1",
    }


def _write_subset_config(path, source, output) -> None:
    """같은 seed와 수동 parity 축을 가진 작은 export YAML을 쓴다."""

    write_atomic_yaml(
        path,
        {
            "schema_version": 1,
            "source": {"result_directory": str(source)},
            "sampling": {
                "structures_per_adsorbate": {
                    "H": 2,
                    "O": 2,
                    "OH": 2,
                    "OOH": 2,
                },
                "random_seed": 20260817,
            },
            "plot": {
                "energy_per_atom_axis_limits_eV": [-10.0, 10.0],
                "force_component_axis_limits_eV_A": [-1.0, 1.0],
            },
            "output": {"directory": str(output)},
        },
        replace_existing=False,
    )


def _csv_rows(path) -> list[dict[str, str]]:
    """시험에서 명시적 CSV header와 data row를 표준 라이브러리로 읽는다."""

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_export_energy_force_subset_is_balanced_reproducible_and_auditable(
    tmp_path,
    monkeypatch,
) -> None:
    """구조를 seed 선택한 뒤 모든 force와 수동축 clipping 감사를 함께 보존한다."""

    source = tmp_path / "source-result"
    repository = VaspValidationRepository.create_new(source)
    root_config = TowerVaspConfig.from_yaml_paths()
    shutil.copyfile(
        root_config.energy_force.source_path,
        source / "configs/energy_force.yaml",
    )
    write_atomic_yaml(
        source / "manifest.yaml",
        {
            "schema_version": 1,
            "campaign_id": "source-campaign",
            "arcas_source": {
                "commit": "1" * 40,
                "remote_url": "git@example/arcas.git",
            },
        },
        replace_existing=False,
    )
    pairs = [
        _pair_row(adsorbate, index)
        for adsorbate in ("H", "O", "OH", "OOH")
        for index in range(3)
    ]
    repository.write_energy_force_pairs("finalize", pairs)
    write_atomic_yaml(
        source / "reports/summary.yaml",
        {
            "schema_version": 1,
            "campaign_id": "source-campaign",
            "paired_result_count": len(pairs),
        },
        replace_existing=False,
    )
    monkeypatch.setattr(result_subset, "verify_nurion_bundle", lambda *args, **kwargs: None)
    monkeypatch.setattr(result_subset, "find_arcas_git_repository", lambda: tmp_path)
    monkeypatch.setattr(
        result_subset,
        "read_clean_arcas_git_identity",
        lambda path: {
            "commit": "2" * 40,
            "remote_url": "git@example/arcas.git",
        },
    )

    first_output = tmp_path / "subset-first"
    first_config = tmp_path / "subset-first.yaml"
    _write_subset_config(first_config, source, first_output)
    assert export_energy_force_subset(config_path=first_config) == first_output

    energy_rows = _csv_rows(first_output / "tables/energy_pairs.csv")
    force_rows = _csv_rows(first_output / "tables/force_atom_pairs.csv")
    metric_rows = _csv_rows(first_output / "tables/metrics.csv")
    assert len(energy_rows) == 8
    assert len(force_rows) == 16
    assert {
        adsorbate: sum(row["adsorbate"] == adsorbate for row in energy_rows)
        for adsorbate in ("H", "O", "OH", "OOH")
    } == {"H": 2, "O": 2, "OH": 2, "OOH": 2}
    component_mae = next(
        row
        for row in metric_rows
        if row["metric_scope"] == "normal_force"
        and row["group_key"] == "all"
        and row["metric_name"] == "force_component_mae_eV_A"
    )
    assert int(component_mae["n"]) == 48

    plot_metadata = yaml.safe_load(
        (first_output / "reports/parity_plot_metadata.yaml").read_text()
    )
    energy_plot = plot_metadata["plot_details"]["energy_per_atom"]
    force_plot = plot_metadata["plot_details"]["force_component"]
    assert energy_plot["axis_mode"] == "manual"
    assert energy_plot["axis_limits"] == [-10.0, 10.0]
    assert energy_plot["full_data_outside_axis_count"] == 8
    assert "N_structures = 8" in energy_plot["annotation_lines"]
    assert force_plot["axis_limits"] == [-1.0, 1.0]
    assert force_plot["full_point_count"] == 48
    assert force_plot["full_data_outside_axis_count"] > 0

    second_output = tmp_path / "subset-second"
    second_config = tmp_path / "subset-second.yaml"
    _write_subset_config(second_config, source, second_output)
    export_energy_force_subset(config_path=second_config)
    replay = _csv_rows(second_output / "tables/energy_pairs.csv")
    assert [row["frame_id"] for row in replay] == [
        row["frame_id"] for row in energy_rows
    ]
    with pytest.raises(FileExistsError):
        export_energy_force_subset(config_path=first_config)
