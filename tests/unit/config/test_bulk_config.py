from __future__ import annotations

from arcas.config import default_config_path, load_yaml_mapping
from arcas.structures import BulkConfig


def test_bulk_config_matches_structure_contract() -> None:
    document = load_yaml_mapping(default_config_path("structures/bulk.yaml"))
    bulk = document["bulk"]

    assert bulk["symprec_A"] == 0.1
    assert bulk["angle_tolerance_deg"] == 0.1
    assert bulk["allow_missing_bulk_id_in_memory"] is True
    assert bulk["require_bulk_id_on_persist"] is True
    assert bulk["invalid_pbc"] == "raise"


def test_spacegroup_tolerances_can_be_changed_in_yaml(tmp_path) -> None:
    config_path = tmp_path / "bulk.yaml"
    config_path.write_text(
        """\
bulk:
  symprec_A: 0.23
  angle_tolerance_deg: 0.47
  allow_missing_bulk_id_in_memory: true
  require_bulk_id_on_persist: true
  invalid_pbc: raise
""",
        encoding="utf-8",
    )

    config = BulkConfig.from_yaml(config_path)

    assert config.symprec_A == 0.23
    assert config.angle_tolerance_deg == 0.47
