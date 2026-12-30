from __future__ import annotations

import pytest
from ase import Atoms

from arcas.calculations import resolve_model_artifact
from arcas.calculations.sevennet import _calculate_d3_in_batches


class _FakeD3Calculator:
    """A band that checks external batch splitting and input order without GPU for D3."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, tuple[str, ...]]] = []

    def batch_calculate(self, *, atoms_list, properties):
        self.calls.append((len(atoms_list), tuple(properties)))
        return [{"energy": float(len(atoms))} for atoms in atoms_list]


def test_sevennet_artifact_is_resolved_from_manifest_without_loading_gpu() -> None:
    """Verify the artifact path, size, and SHA provenance before model generation."""

    from arcas.calculations.sevennet import default_artifact_manifest_path
    from arcas.config.loader import load_yaml_mapping

    manifest = default_artifact_manifest_path()
    entry = load_yaml_mapping(manifest)["artifacts"]["sevennet_omni"]
    checkpoint = manifest.parent.parent / entry["packaged_path"]
    if not checkpoint.is_file():
        # A public checkout omits model weights. Test the missing-file path too.
        with pytest.raises(FileNotFoundError, match="sevennet_omni"):
            resolve_model_artifact("sevennet_omni")
        assert checkpoint.name == "omni.pth"
        assert entry["size_bytes"] == 309492047
        assert (
            entry["sha256"]
            == "076197d71e5ef49c03441f073b45e5763f78f71b093f95b13b83a3b9d60ebc04"
        )
        return
    artifact = resolve_model_artifact("sevennet_omni")

    assert artifact.path.is_file()
    assert artifact.path.name == "omni.pth"
    assert artifact.path.stat().st_size == artifact.size_bytes
    assert artifact.sha256 == (
        "076197d71e5ef49c03441f073b45e5763f78f71b093f95b13b83a3b9d60ebc04"
    )


def test_d3_uses_the_requested_external_batch_size_and_preserves_order() -> None:
    """Return the full bucket in one go to prevent OOM during regression."""

    calculator = _FakeD3Calculator()
    atoms = [Atoms("H" * natoms) for natoms in range(1, 8)]

    results = _calculate_d3_in_batches(
        calculator,
        atoms,
        properties=("energy",),
        batch_size=3,
    )

    assert calculator.calls == [
        (3, ("energy",)),
        (3, ("energy",)),
        (1, ("energy",)),
    ]
    assert [result["energy"] for result in results] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
    ]
