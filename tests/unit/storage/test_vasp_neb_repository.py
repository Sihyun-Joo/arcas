from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml

from arcas.storage.vasp_neb_repository import BandRepository


def _commit(repository, *, iteration=1, attempt="a1", generation=1, checkpoint=False):
    return repository.commit(
        "band",
        "ordinary",
        attempt,
        generation=generation,
        snapshot={
            "step": iteration,
            "images": [
                {
                    "step": iteration,
                    "positions": [[0.0, 0.0, 0.0]],
                    "forces": [[0.0, 0.0, 0.0]],
                    "free_energy_eV": -1.0,
                }
            ],
        },
        provenance={"physics_sha256": "p", "source_sha256": "s"},
        iteration=iteration,
        checkpoint=checkpoint,
    )


def test_commit_is_immutable_and_history_retains_all_attempts(tmp_path):
    repository = BandRepository(tmp_path)
    first = _commit(repository)
    assert _commit(repository) == first
    _commit(repository, iteration=2, checkpoint=True)
    _commit(repository, iteration=1, attempt="a2", generation=2)
    assert len(repository.history("band", "ordinary")) == 3
    assert (
        repository.read(first["commit_id"])["snapshot"]["images"][0]["free_energy_eV"]
        == -1.0
    )


def test_read_rejects_tampering_and_uncommitted_partial_files(tmp_path):
    repository = BandRepository(tmp_path)
    receipt = _commit(repository)
    path = repository.directory / "commits" / f"{receipt['commit_id']}.yaml"
    document = yaml.safe_load(path.read_text())
    document["snapshot"]["images"][0]["free_energy_eV"] = 0.0
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="checksum"):
        repository.read(receipt["commit_id"])
    path.unlink()
    (path.parent / ".partial.yaml.tmp").write_text("unfinished")
    assert repository.history("band", "ordinary") == ()


def test_atomic_write_failure_does_not_expose_a_commit(tmp_path, monkeypatch):
    import arcas.storage.vasp_neb_repository as module

    repository = BandRepository(tmp_path)

    def interrupted(*args, **kwargs):
        raise OSError("simulated power loss")

    monkeypatch.setattr(module, "write_atomic_yaml", interrupted)
    with pytest.raises(OSError, match="power loss"):
        _commit(repository)
    assert repository.history("band", "ordinary") == ()


def test_mixed_evaluation_and_non_finite_values_are_rejected(tmp_path):
    repository = BandRepository(tmp_path)
    for snapshot in ({"step": 2}, {"images": [{"step": 2}]}, {"energy": float("nan")}):
        with pytest.raises(ValueError):
            repository.commit(
                "b",
                "ci",
                "a",
                generation=1,
                snapshot=snapshot,
                provenance={"source": "outcar"},
                iteration=1,
            )


def test_fixed_endpoints_have_linked_separate_evaluations(tmp_path):
    repository = BandRepository(tmp_path)
    receipt = repository.commit(
        "b",
        "ci",
        "a",
        generation=1,
        snapshot={
            "step": 4,
            "endpoint_refs": ["is-commit", "fs-commit"],
            "images": [{"step": 0}, {"step": 4}, {"step": 0}],
        },
        provenance={"source": "outcar"},
        iteration=4,
    )
    assert repository.read(receipt["commit_id"])["snapshot"]["endpoint_refs"] == [
        "is-commit",
        "fs-commit",
    ]


def test_stage_budget_is_cumulative_and_polling_is_idempotent(tmp_path):
    repository = BandRepository(tmp_path)
    assert (
        repository.charge(
            "b", "ordinary", "a1", maximum=10, consumed=3, reason="parsed"
        )["remaining"]
        == 7
    )
    assert (
        repository.charge(
            "b", "ordinary", "a1", maximum=10, consumed=3, reason="parsed"
        )["remaining"]
        == 7
    )
    assert (
        repository.charge(
            "b", "ordinary", "a1", maximum=10, consumed=5, reason="parsed"
        )["remaining"]
        == 5
    )
    assert (
        repository.charge(
            "b", "ordinary", "a2", maximum=10, consumed=2, reason="restart"
        )["remaining"]
        == 3
    )
    with pytest.raises(ValueError, match="decrease"):
        repository.charge(
            "b", "ordinary", "a1", maximum=10, consumed=4, reason="stale parser"
        )
    with pytest.raises(ValueError, match="reset"):
        repository.budget("b", "ordinary", maximum=20)
    assert repository.budget("b", "climbing", maximum=12)["remaining"] == 12


def test_unknown_consumption_blocks_restart_until_evidence_resolves_it(tmp_path):
    repository = BandRepository(tmp_path)
    ledger = repository.charge(
        "b", "ci", "a1", maximum=10, consumed=None, reason="incomplete output"
    )
    assert ledger["blocked"] is True
    with pytest.raises(ValueError, match="resolution evidence"):
        repository.charge("b", "ci", "a1", maximum=10, consumed=6, reason="guess")
    ledger = repository.charge(
        "b",
        "ci",
        "a1",
        maximum=10,
        consumed=6,
        reason="parsed complete records",
        evidence={"outcar_sha256": "abc"},
    )
    assert ledger["blocked"] is False and ledger["remaining"] == 4


def test_parallel_attempt_charges_do_not_lose_consumption(tmp_path):
    repository = BandRepository(tmp_path)

    def charge(attempt):
        repository.charge("b", "ci", attempt, maximum=20, consumed=3, reason="parsed")

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(charge, ["a1", "a2"]))
    assert repository.budget("b", "ci", maximum=20)["remaining"] == 14


def test_unknown_resolution_cannot_erase_previously_observed_steps(tmp_path):
    repository = BandRepository(tmp_path)
    repository.charge("b", "ci", "a", maximum=10, consumed=5, reason="observed output")
    ledger = repository.charge(
        "b", "ci", "a", maximum=10, consumed=None, reason="output interrupted"
    )
    assert ledger["blocked"] and ledger["consumed"] == 5
    with pytest.raises(ValueError, match="decrease"):
        repository.charge(
            "b",
            "ci",
            "a",
            maximum=10,
            consumed=0,
            reason="attempted reset",
            evidence={"parser": "bad"},
        )
    assert len(repository.budget("b", "ci", maximum=10)["history"]) == 2


def test_every_step_parquet_history_keeps_endpoint_and_evaluation_identity(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    repository = BandRepository(tmp_path)

    def frame(step):
        return {
            "step": step,
            "endpoint_refs": ["is", "fs"],
            "images": [
                {
                    "step": image_step,
                    "positions": [[0.0, 0.0, float(step)]],
                    "forces": [[0.0, 0.0, 0.0]],
                    "free_energy_eV": -float(step),
                    "e0_energy_eV": -float(step),
                    "electronic_converged": True,
                }
                for image_step in [0, step, 0]
            ],
        }

    frames = [frame(step) for step in range(4)]
    path = repository.write_frames(
        "b",
        "ci",
        "a",
        frames,
        generation=1,
        provenance={"cell": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
    )
    assert (
        repository.write_frames(
            "b",
            "ci",
            "a",
            frames,
            generation=1,
            provenance={"cell": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        )
        == path
    )
    rows = repository.read_frames("b", "ci").to_pylist()
    assert len(rows) == 12 and set(row["step"] for row in rows) == {0, 1, 2, 3}
    assert rows[0]["fixed_endpoint"] and rows[0]["endpoint_reference"] == "is"
    assert not rows[1]["fixed_endpoint"]
    table = pq.read_table(path)
    changed = table.to_pylist()
    changed[1]["free_energy_eV"] = 99.0
    pq.write_table(pa.Table.from_pylist(changed, schema=table.schema), path)
    with pytest.raises(ValueError, match="checksum"):
        repository.read_frames("b", "ci")


def test_trajectory_interval_is_configurable_but_first_last_always_remain(tmp_path):
    repository = BandRepository(tmp_path)
    frames = [
        {
            "step": step,
            "images": [
                {
                    "step": step,
                    "positions": [[0.0, 0.0, 0.0]],
                    "forces": [[0.0, 0.0, 0.0]],
                    "free_energy_eV": 0.0,
                }
            ],
        }
        for step in range(6)
    ]
    repository.write_frames("b", "ordinary", "a", frames, generation=1, interval=3)
    assert set(repository.read_frames("b", "ordinary")["step"].to_pylist()) == {0, 3, 5}
