from __future__ import annotations

import pickle

import pytest
from ase import Atoms

from arcas.adsorption import Adsorbate
from arcas.storage import AdsorbateRepository


def test_default_repository_reads_4_tuple_without_reference_energy() -> None:
    repository = AdsorbateRepository()
    oxygen = repository.get(0)

    # OC20 86 entries (id 0–85) + *CO2(86), doubly bonded formate *OCH*O(87). Refer to
    # resources/artifacts.yaml.
    assert len(repository) == 88
    assert repository.get(86).smiles == "*CO2"
    assert repository.get(87).smiles == "*OCH*O"
    assert oxygen.smiles == "*O"
    assert oxygen.binding_indices == (0,)
    assert not hasattr(oxygen, "E_ref")
    assert not hasattr(oxygen, "E_adsorbate")


def test_repository_returns_independent_atoms_and_exact_smiles_lookup() -> None:
    repository = AdsorbateRepository()
    first = repository.get_by_smiles("*O")
    first.to_atoms(copy=False).positions[0, 0] += 10.0
    second = repository.get_by_smiles("*O")

    assert first.to_atoms().positions[0, 0] != second.to_atoms().positions[0, 0]
    with pytest.raises(KeyError, match="unknown adsorbate smiles"):
        repository.get_by_smiles("does-not-exist")


def test_repository_rejects_legacy_five_tuple(tmp_path) -> None:
    path = tmp_path / "legacy.pkl"
    with path.open("wb") as handle:
        pickle.dump(
            {0: (Atoms("H"), "*H", [0], "reaction", -3.477)},
            handle,
        )

    with pytest.raises(ValueError, match="4-tuple without reference energy"):
        AdsorbateRepository(path)


def test_adsorbate_requires_explicit_valid_binding_indices() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Adsorbate(Atoms("H"), binding_indices=())
    with pytest.raises(ValueError, match="between 0 and 0"):
        Adsorbate(Atoms("H"), binding_indices=(1,))
