"""Verifies that recovery after a retry does not override the original NEB run or structural
history.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from ase import Atoms
from ase.constraints import FixAtoms

from arcas.calculations.neb.results import NEBResult
from arcas.config.checksums import file_sha256, text_sha256
from arcas.storage import neb_repository
from arcas.storage.neb_repository import NEBRunRepository


def test_retry_state_roundtrip_preserves_generations_and_original_results(tmp_path):
    repo = NEBRunRepository(tmp_path)
    assert repo.read_retry_state("OH/case") is None
    with repo.calculation_lock("primary"):
        _, original = repo.allocate_run("primary", physics_signature="frozen")
        repo.write_result(original, {"status": "unconverged"})
        primary = (original / "result.yaml").read_bytes()
        first = repo.write_retry_state("OH/case", {"cursor": 0, "attempts": []})
        first_bytes = first.read_bytes()
        second = repo.write_retry_state(
            "OH/case", {"cursor": 1, "attempts": [{"result": "unconverged"}]}
        )
    assert first != second
    assert first.read_bytes() == first_bytes
    assert repo.read_retry_state("OH/case") == {
        "cursor": 1,
        "attempts": [{"result": "unconverged"}],
    }
    assert (original / "result.yaml").read_bytes() == primary
    assert first.parent.parent == tmp_path / "retries" / text_sha256("OH/case")


def test_incomplete_pointer_publish_keeps_old_state_and_orphan_generation(
    tmp_path, monkeypatch
):
    repo = NEBRunRepository(tmp_path)
    repo.write_retry_state("case", {"cursor": 1})
    native_write = neb_repository.write_atomic_yaml

    def stop_pointer(path, document, **kwargs):
        if Path(path).name == "latest.yaml":
            raise RuntimeError("interrupted before pointer publication")
        return native_write(path, document, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(neb_repository, "write_atomic_yaml", stop_pointer)
        with pytest.raises(RuntimeError, match="interrupted"):
            repo.write_retry_state("case", {"cursor": 2})
    assert repo.read_retry_state("case") == {"cursor": 1}
    directory = tmp_path / "retries" / text_sha256("case") / "generations"
    orphan = directory / "generation-00000002.yaml"
    assert orphan.is_file()
    raw = orphan.read_bytes()
    final = repo.write_retry_state("case", {"cursor": 3})
    assert final.name == "generation-00000003.yaml"
    assert orphan.read_bytes() == raw
    assert repo.read_retry_state("case") == {"cursor": 3}


def test_retry_generation_corruption_does_not_get_silently_overwritten(tmp_path):
    repo = NEBRunRepository(tmp_path)
    path = repo.write_retry_state("case", {"cursor": 0})
    path.write_text(path.read_text() + "\ncorrupted: true\n")
    with pytest.raises(ValueError, match="checksum"):
        repo.read_retry_state("case")
    with pytest.raises(ValueError, match="checksum"):
        repo.write_retry_state("case", {"cursor": 1})


def test_retry_state_checks_inner_hash_and_case_identity(tmp_path):
    repo = NEBRunRepository(tmp_path)
    target = repo.write_retry_state("case", {"cursor": 0})
    state = yaml.safe_load(target.read_text())
    state["document"]["cursor"] = 9
    target.write_text(yaml.safe_dump(state))
    latest = target.parent.parent / "latest.yaml"
    pointer = yaml.safe_load(latest.read_text())
    pointer["data"]["sha256"] = file_sha256(target)
    latest.write_text(yaml.safe_dump(pointer))
    with pytest.raises(ValueError, match="content checksum"):
        repo.read_retry_state("case")
    pointer["case_id"] = "other"
    latest.write_text(yaml.safe_dump(pointer))
    with pytest.raises(ValueError, match="identity"):
        repo.read_retry_state("case")


def test_retry_structure_roundtrip_keeps_uid_constraints_and_native_inputs(tmp_path):
    repo = NEBRunRepository(tmp_path)
    atoms = Atoms(
        "OH", positions=[[0, 0, 0], [0, 0, 1]], cell=[5, 5, 7], pbc=[True, True, False]
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    atoms.set_array("atom_uid", np.array(["surface-O", "transfer-H"]))
    atoms.info["parent_case"] = "source"
    original = atoms.positions.copy()
    first = repo.write_retry_structure("case", atoms)
    assert first == repo.write_retry_structure("case", atoms.copy())
    restored = repo.read_retry_structure("case", first)
    assert restored is not atoms
    np.testing.assert_array_equal(restored.positions, original)
    assert restored.arrays["atom_uid"].tolist() == ["surface-O", "transfer-H"]
    assert restored.constraints[0].get_indices().tolist() == [0]
    assert restored.pbc.tolist() == [True, True, False]
    assert restored.info == atoms.info
    changed = atoms.copy()
    changed.positions[1, 0] += 1
    assert repo.write_retry_structure("case", changed) != first
    np.testing.assert_array_equal(atoms.positions, original)
    repo.write_retry_state("case", {"selected": first})
    selected = repo.read_retry_state("case")["selected"]
    np.testing.assert_array_equal(
        repo.read_retry_structure("case", selected).positions, original
    )


def test_retry_structure_corruption_and_cross_case_reference_are_rejected(tmp_path):
    repo = NEBRunRepository(tmp_path)
    first = repo.write_retry_structure("first", Atoms("H", positions=[[0, 0, 0]]))
    repo.write_retry_structure("second", Atoms("H", positions=[[1, 0, 0]]))
    with pytest.raises(FileNotFoundError):
        repo.read_retry_structure("second", first)
    target = tmp_path / "retries" / text_sha256("first") / first["path"]
    target.write_text(target.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        repo.read_retry_structure("first", first)


@pytest.mark.parametrize("path_kind", ["absolute", "parent", "symlink"])
def test_retry_structure_reference_cannot_escape_case(tmp_path, path_kind):
    repo = NEBRunRepository(tmp_path / "repo")
    reference = repo.write_retry_structure("case", Atoms("H", positions=[[0, 0, 0]]))
    directory = repo.root / "retries" / text_sha256("case")
    source = directory / reference["path"]
    outside = tmp_path / "outside.json"
    outside.write_bytes(source.read_bytes())
    if path_kind == "absolute":
        reference = {**reference, "path": str(outside)}
    elif path_kind == "parent":
        reference = {**reference, "path": "../../../../outside.json"}
    else:
        alias = directory / "structures" / "alias.json"
        alias.symlink_to(outside)
        reference = {**reference, "path": "structures/alias.json"}
    with pytest.raises(ValueError, match="escapes"):
        repo.read_retry_structure("case", reference)


def test_retry_latest_reference_cannot_escape_case_even_with_valid_hash(tmp_path):
    repo = NEBRunRepository(tmp_path / "repo")
    target = repo.write_retry_state("case", {"cursor": 0})
    outside = tmp_path / "outside.yaml"
    outside.write_bytes(target.read_bytes())
    latest = target.parent.parent / "latest.yaml"
    pointer = yaml.safe_load(latest.read_text())
    pointer["data"] = {"path": str(outside), "sha256": file_sha256(outside)}
    latest.write_text(yaml.safe_dump(pointer))
    with pytest.raises(ValueError, match="escapes"):
        repo.read_retry_state("case")


def test_retry_symlinked_case_is_rejected_before_any_write(tmp_path):
    repo = NEBRunRepository(tmp_path / "repo")
    outside = tmp_path / "outside"
    outside.mkdir()
    directory = repo.root / "retries"
    directory.mkdir()
    (directory / text_sha256("case")).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        repo.write_retry_state("case", {"cursor": 0})
    with pytest.raises(ValueError, match="symlink"):
        repo.write_retry_structure("case", Atoms("H", positions=[[0, 0, 0]]))
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("case_id", ["", "   ", None])
def test_retry_rejects_invalid_case_identity(tmp_path, case_id):
    repo = NEBRunRepository(tmp_path)
    with pytest.raises(ValueError, match="case_id"):
        repo.read_retry_state(case_id)


def test_broken_latest_symlink_cannot_redirect_retry_write(tmp_path):
    repo = NEBRunRepository(tmp_path / "repo")
    directory = repo.root / "retries" / text_sha256("case")
    directory.mkdir(parents=True)
    outside = tmp_path / "missing-outside.yaml"
    (directory / "latest.yaml").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        repo.write_retry_state("case", {"cursor": 0})
    assert not outside.exists()


def _stored_result(repository, calculation_id, *, converged=False, height=1.0):
    """Reference check uses actual repository API-generated different run results."""
    with repository.calculation_lock(calculation_id):
        _, run = repository.allocate_run(
            calculation_id, physics_signature=calculation_id
        )
    numerical = NEBResult(
        execution_status="completed",
        numerical_status="converged" if converged else "unconverged",
        endpoint_status="checked_converged",
        input_metadata={"physics_signature": calculation_id},
    ).metadata_dict()
    repository.write_input_manifest(
        run,
        {
            "run_id": run.name,
            "calculation_id": calculation_id,
            "physics_signature": calculation_id,
        },
    )
    summary = {"forward_path_height_eV": height}
    repository.write_result(
        run,
        {**numerical, "run_id": run.name, "calculation_id": calculation_id},
        summary,
    )
    return {
        "run_directory": str(run),
        "run_id": run.name,
        "numerical": numerical,
        "summary": summary,
        "result_sha256": file_sha256(run / "result.yaml"),
    }


def test_retry_result_uses_real_same_run_and_preserves_raw_document(tmp_path):
    repo = NEBRunRepository(tmp_path)
    record = _stored_result(repo, "first", converged=True)
    result_path = Path(record["run_directory"]) / "result.yaml"
    original = result_path.read_bytes()
    document = repo._retry_result(record)
    assert document["result"]["run_id"] == record["run_id"]
    assert document["result"]["calculation_id"] == "first"
    assert document["summary"] == record["summary"]
    assert result_path.read_bytes() == original


@pytest.mark.parametrize("field", ["run_id", "numerical", "summary"])
def test_retry_result_rejects_mixed_other_run_record(tmp_path, field):
    repo = NEBRunRepository(tmp_path)
    first = _stored_result(repo, "first", converged=True, height=1.0)
    second = _stored_result(repo, "second", converged=False, height=2.0)
    corrupted = {**first, field: second[field]}
    with pytest.raises(ValueError, match="identity|metadata|summary"):
        repo._retry_result(corrupted)


@pytest.mark.parametrize(
    "target", ["input_manifest.yaml", "run_identity.yaml", "result.yaml"]
)
def test_retry_result_rejects_mismatched_calculation_identity(tmp_path, target):
    repo = NEBRunRepository(tmp_path)
    record = _stored_result(repo, "first")
    path = Path(record["run_directory"]) / target
    document = yaml.safe_load(path.read_text())
    values = document["result"] if target == "result.yaml" else document
    values["calculation_id"] = "different-calculation"
    path.write_text(yaml.safe_dump(document))
    if target == "result.yaml":
        record["result_sha256"] = file_sha256(path)
    with pytest.raises(ValueError, match="identity"):
        repo._retry_result(record)


def test_retry_result_rejects_mismatched_physics_signature(tmp_path):
    repo = NEBRunRepository(tmp_path)
    record = _stored_result(repo, "first")
    path = Path(record["run_directory"]) / "input_manifest.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["physics_signature"] = "changed"
    path.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="identity"):
        repo._retry_result(record)


def test_retry_result_rejects_partial_numerical_inventory(tmp_path):
    repo = NEBRunRepository(tmp_path)
    record = _stored_result(repo, "first")
    record["numerical"] = {}
    with pytest.raises(ValueError, match="inventory"):
        repo._retry_result(record)


def test_retry_result_rejects_corruption_even_if_record_metadata_is_unchanged(tmp_path):
    repo = NEBRunRepository(tmp_path)
    record = _stored_result(repo, "first")
    path = Path(record["run_directory"]) / "result.yaml"
    path.write_text(path.read_text() + "\\nextra: invalid\\n")
    with pytest.raises(ValueError, match="checksum"):
        repo._retry_result(record)


def test_retry_result_checks_repository_boundary_before_hash_read(
    tmp_path, monkeypatch
):
    repo = NEBRunRepository(tmp_path / "repository")
    record = {
        "run_directory": str(tmp_path / "outside"),
        "run_id": "outside",
        "result_sha256": "untrusted",
        "numerical": {},
        "summary": None,
    }

    def no_external_read(path):
        pytest.fail("repository boundary must reject before reading a result hash")

    monkeypatch.setattr(neb_repository, "file_sha256", no_external_read)
    with pytest.raises(ValueError, match="immediate run"):
        repo._retry_result(record)


@pytest.mark.parametrize(
    "target", ["run_identity.yaml", "input_manifest.yaml", "result.yaml"]
)
def test_retry_result_rejects_symlinked_identity_or_result(tmp_path, target):
    repo = NEBRunRepository(tmp_path / "repository")
    record = _stored_result(repo, "first")
    path = Path(record["run_directory"]) / target
    outside = tmp_path / ("external-" + target)
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        repo._retry_result(record)


def test_retry_result_does_not_accept_synthetic_endpoint_record(tmp_path):
    repo = NEBRunRepository(tmp_path)
    directory = repo._retry_directory("case")
    directory.mkdir(parents=True)
    with pytest.raises(ValueError, match="immediate run"):
        repo._retry_result(
            {
                "run_directory": str(directory),
                "run_id": "retry:case",
                "result_sha256": None,
                "numerical": {},
                "summary": None,
            }
        )
