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
        "mpa_pbe_gas_molecule_refs_v1",
        "oc20_rpbe_sevennet_gas_molecule_refs_v1",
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


def test_gas_molecule_reference_sets_follow_their_definition() -> None:
    """The gas molecule set elements' energies must match the defined molecular energy via the
    governing equation.

    Definition: H = ½ H₂, O = H₂O − H₂, C = CH₄ − 2 H₂. Values are stored with six decimal
    places, allowing only rounding differences.
    """

    package_root = config_root().parent
    lookup = load_yaml_mapping(
        package_root / "assets/lookups/adsorbate_reference_energies.yaml"
    )
    for set_id in (
        "mpa_pbe_gas_molecule_refs_v1",
        "oc20_rpbe_sevennet_gas_molecule_refs_v1",
    ):
        reference = lookup["reference_sets"][set_id]
        molecules = reference["provenance"]["molecule_energies_eV"]
        elements = reference["element_energies_eV"]
        assert set(elements) == {"H", "O", "C"}
        expected = {
            "H": 0.5 * molecules["H2"],
            "O": molecules["H2O"] - molecules["H2"],
            "C": molecules["CH4"] - 2.0 * molecules["H2"],
        }
        for element, value in expected.items():
            assert abs(elements[element] - value) <= 2.0e-6, (set_id, element)


def test_gas_molecule_database_record_matches_lookup_provenance() -> None:
    """Return the gas molecule DB referenced by the reference energy must be present in the artifact
    list with a checksum.

    The *.db file is not committed to Git and checksum verification occurs only in environments
    where the file is present.
    """

    package_root = config_root().parent
    manifest = load_yaml_mapping(package_root / "resources/artifacts.yaml")
    record = manifest["artifacts"]["gas_molecules_g2"]
    lookup = load_yaml_mapping(
        package_root / "assets/lookups/adsorbate_reference_energies.yaml"
    )
    for set_id in (
        "mpa_pbe_gas_molecule_refs_v1",
        "oc20_rpbe_sevennet_gas_molecule_refs_v1",
    ):
        asset = lookup["reference_sets"][set_id]["provenance"]["gas_geometry_asset"]
        assert asset.startswith(record["packaged_path"])
    path = package_root / record["packaged_path"]
    if path.is_file():
        assert record["size_bytes"] == path.stat().st_size
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
