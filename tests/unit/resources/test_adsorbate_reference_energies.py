from __future__ import annotations

import hashlib

from arcas.config import config_root, load_yaml_mapping


def test_reference_lookup_schema_and_artifact_record_are_consistent() -> None:
    package_root = config_root().parent
    lookup_path = package_root / "assets/lookups/adsorbate_reference_energies.yaml"
    lookup = load_yaml_mapping(lookup_path)
    reference_sets = lookup["reference_sets"]
    assert lookup["schema_version"] == 3
    assert set(reference_sets) == {
        "oc20_no_d3_atom_refs_v1",
        "rpbe_d3bj_rhe_refs_v1",
    }
    assert "examples" not in reference_sets["oc20_no_d3_atom_refs_v1"]
    assert "examples" not in reference_sets["rpbe_d3bj_rhe_refs_v1"]
    assert "known_no_d3_mismatch" not in lookup

    manifest = load_yaml_mapping(package_root / "resources/artifacts.yaml")
    record = manifest["artifacts"]["oc20_adsorbate_reference_energies"]
    assert record["schema_version"] == 3
    assert record["size_bytes"] == lookup_path.stat().st_size
    assert record["sha256"] == hashlib.sha256(lookup_path.read_bytes()).hexdigest()
    assert set(record["reference_set_ids"]) == set(reference_sets)
