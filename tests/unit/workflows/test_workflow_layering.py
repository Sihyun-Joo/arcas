"""Fixes workflow layer rules and end-to-end wiring without GPU."""

from __future__ import annotations

import inspect
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from arcas.adsorption import Adsorbate
from arcas.adsorption.adsorption_config import AdsorptionConfig
from arcas.calculations import CalculationConfig, CalculationExecutor
from arcas.storage import PropertyRepository
from arcas.structures import Bulk, CellType, Slab
from arcas.workflows import (
    build_surface_ranking_rows,
    prepare_clean_slab_reference,
    run_adsorption,
    run_surface_energy,
    run_wulff,
)
from arcas.workflows.adsorption_run import store_adsorption_results


def _synthetic_energy(atoms) -> float:
    """Add a surface energy of +5 eV to structures with vacuum only if the energy E is less than -10 *
    natoms.

    Single-point and relaxation paths must yield the same values to compare their γ; this is for
    mesh verification, not physical quantities.
    """

    surface_term = 5.0 if float(atoms.cell.array[2, 2]) > 12.0 else 0.0
    return -10.0 * len(atoms) + surface_term


class FlatCalculator(Calculator):
    """A CPU test potential where forces are zero and BFGS converges immediately."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": _synthetic_energy(atoms),
            "forces": np.zeros((len(atoms), 3), dtype=float),
        }


class SurfacePenaltyBackend:
    """A synthetic backend that adds positive surface terms only to structures with vacuum.

    E = -10 * natoms, and an additional +5 eV is added if c_z exceeds 12 Å (i.e., for a slab
    with vacuum); this ensures the excess energy above bulk is always positive, enabling
    verification of γ and Wulff construction without GPU usage. This is for construction
    verification only, not for physical accuracy.
    """

    model_artifact_id = "sevennet_omni"
    model_artifact_sha256 = "b" * 64

    def energies(self, atoms_list, *, batch_size: int):
        return [_synthetic_energy(atoms) for atoms in atoms_list]

    def energies_and_forces(self, atoms_list, *, batch_size: int):
        return [
            (_synthetic_energy(atoms), np.zeros((len(atoms), 3), dtype=float))
            for atoms in atoms_list
        ]

    def ase_calculator(self):
        return FlatCalculator()

    def recover_after_oom(self) -> None:
        return None

    def close(self) -> None:
        return None


def _cpu_config() -> CalculationConfig:
    """Replace only the fields required for CPU test from the basic YAML with immutable values."""

    config = CalculationConfig.from_yaml()
    return replace(
        config,
        execution=replace(
            config.execution,
            device="cpu",
            flash_tp_enabled=False,
            cpu_batch_size=4,
        ),
        relaxation=replace(config.relaxation, max_steps=5, trajectory_interval=1),
    )


@pytest.fixture
def executor() -> CalculationExecutor:
    return CalculationExecutor(
        "oc20",
        config=_cpu_config(),
        backend=SurfacePenaltyBackend(),
    )


@pytest.fixture
def cubic_bulk() -> Bulk:
    atoms = Atoms(
        "Cu4",
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        cell=[3.6, 3.6, 3.6],
        pbc=True,
    )
    return Bulk(atoms, bulk_id="test-cu", cell_type=CellType.CONVENTIONAL, check=False)


# Layer rules


def test_wulff_workflow_cannot_take_an_executor() -> None:
    """Do not execute Wulff since it involves analysis of γ results rather than computation.

    Enforces it as a signature rather than a comment. If this test fails, the layer has been
    flipped.
    """

    parameters = inspect.signature(run_wulff).parameters
    assert "executor" not in parameters
    assert "backend" not in parameters
    assert "method" not in parameters


def test_wulff_reports_missing_gamma_instead_of_computing_it(
    tmp_path, cubic_bulk
) -> None:
    """If gamma is not provided, indicate what is missing instead of proceeding to direct calculation."""

    repository = PropertyRepository(tmp_path / "properties", create=True)
    with pytest.raises(ValueError, match="run_surface_energy first"):
        run_wulff(
            cubic_bulk,
            property_repository=repository,
            part_name="w0001",
            expected_surface_ids=("test-cu_h1k1l1_t1",),
            on_missing_gamma="error",
        )

    reported = run_wulff(
        cubic_bulk,
        property_repository=repository,
        part_name="w0001",
        expected_surface_ids=("test-cu_h1k1l1_t1",),
        on_missing_gamma="report",
    )
    assert reported.result is None
    assert reported.missing_surface_ids == ("test-cu_h1k1l1_t1",)


# ------------------------------------------------------------------ surface energy


def test_surface_energy_workflow_fills_gamma_then_wulff_consumes_it(
    tmp_path, cubic_bulk, executor
) -> None:
    """Cut a bulk into all Miller×termination combinations and fill γ with Wulff data."""

    repository = PropertyRepository(tmp_path / "properties", create=True)
    result = run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=repository,
        part_name="g0001",
        millers=[(1, 0, 0), (1, 1, 1)],
    )

    assert len(result.surfaces) >= 2
    assert set(result.energies) == set(result.surface_ids)
    assert all(value.gamma > 0.0 for value in result.energies.values())

    stage = repository.read_stage("surface_energy")
    assert stage.num_rows == len(result.energies)
    assert repository.missing_stages() == {"bulk_stability": 1, "bulk_wulff": 1}

    wulff = run_wulff(
        cubic_bulk,
        property_repository=repository,
        part_name="g0001",
        method_id="oc20",
        expected_surface_ids=result.surface_ids,
        on_missing_gamma="error",
    )
    assert wulff.result is not None
    assert wulff.n_facets == len(result.energies)
    assert repository.missing_stages() == {"bulk_stability": 1}

    stability = repository.build_stability_table()
    assert stability.num_rows == len(result.energies)
    assert all(value is not None for value in stability.column("wulff_ok").to_pylist())


def test_wulff_figure_reads_the_same_stored_gamma(
    tmp_path, cubic_bulk, executor, font_ready
) -> None:
    """Generate a diagram using the same γ·representative rule as run_wulff and ensure the facet area
    ratios are equal.
    """

    from arcas.workflows.wulff_run import run_wulff_figure

    repository = PropertyRepository(tmp_path / "properties", create=True)
    run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=repository,
        part_name="g0001",
        millers=[(1, 0, 0), (1, 1, 1)],
    )
    wulff = run_wulff(cubic_bulk, property_repository=repository, part_name="g0001")
    paths = run_wulff_figure(
        cubic_bulk, property_repository=repository, output_directory=tmp_path / "fig"
    )
    assert paths["png"].is_file() and paths["pdf"].is_file()
    if wulff.result.wulff_ok:
        import json

        record = json.loads(paths["provenance"].read_text(encoding="utf-8"))
        fractions = record["plot_metadata"]["area_fractions"]
        assert sum(fractions) == pytest.approx(1.0, abs=1e-6)
        assert sorted(f for f in fractions if f > 0) == pytest.approx(
            sorted(wulff.result.to_dict()["stable_area"])
        )


def test_relaxed_gamma_cuts_slabs_from_the_relaxed_bulk(
    tmp_path, cubic_bulk, executor, monkeypatch
) -> None:
    """Relax the bulk first and then cut the slab from the relaxed bulk.

    When cutting a slab from the bulk before relaxation, the internal configuration of the slab
    retains the pre-relaxation bulk arrangement; however, the relaxation energy γ includes
    internal relaxation energy unrelated to the surface, which mixes with the surface energy.
    Since this order would alter physical values, it is fixed here.
    """

    from arcas.workflows import surface_energy_run as module

    seen: list[Bulk] = []
    original = module.enumerate_gamma_surfaces

    def spy(bulk, **kwargs):
        seen.append(bulk)
        return original(bulk, **kwargs)

    monkeypatch.setattr(module, "enumerate_gamma_surfaces", spy)

    module.run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=PropertyRepository(tmp_path / "relaxed", create=True),
        part_name="g0001",
        millers=[(1, 0, 0)],
        relax=True,
    )
    assert len(seen) == 1
    cut_from = seen[0]
    assert cut_from.metadata.get("bulk_relaxed") is True
    assert (
        cut_from.bulk_id == cubic_bulk.bulk_id
    )  # The identity is preserved → the surface_id remains unchanged
    assert (
        cubic_bulk.metadata.get("bulk_relaxed") is None
    )  # The original bulk is not modified.

    # If relaxation is False, no relaxation step is performed, so the original bulk is used as
    # is.
    seen.clear()
    module.run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=PropertyRepository(tmp_path / "static", create=True),
        part_name="g0001",
        millers=[(1, 0, 0)],
    )
    assert seen[0] is cubic_bulk


def test_relaxed_bulk_keeps_identity_and_cell(cubic_bulk, executor) -> None:
    """Relaxing the bulk changes only its coordinates. Identity, lattice and standardization status
    must be preserved.
    """

    from arcas.workflows.surface_energy_run import _relaxed_bulk

    result = executor.relaxation(
        cubic_bulk, purpose="bulk_reference", mobility="all", case_id="gamma-bulk"
    )
    relaxed = _relaxed_bulk(cubic_bulk, result)

    # relaxation fixes the cell, so the lattice must remain exactly as intended without
    # floating-point errors.
    assert np.array_equal(
        relaxed.to_atoms().cell.array, cubic_bulk.to_atoms().cell.array
    )
    assert np.allclose(relaxed.to_atoms().positions, result.final_atoms.positions)

    # Maintains identity to allow comparison of the surface before and after relaxation.
    assert relaxed.bulk_id == cubic_bulk.bulk_id
    # The cell is not changed, so the standard state remains unchanged.
    assert relaxed.standardization is cubic_bulk.standardization

    assert relaxed.metadata["bulk_relaxed"] is True
    assert relaxed.metadata["bulk_relaxation_run_id"] == result.run_id


def test_surface_ranking_marks_one_best_termination_per_miller() -> None:
    rows = [
        {
            "surface_id": "b_m_t1",
            "bulk_id": "b",
            "miller": "(1,1,1)",
            "t_idx": 1,
            "gamma": 4.0,
        },
        {
            "surface_id": "b_m_t3",
            "bulk_id": "b",
            "miller": "(1,1,1)",
            "t_idx": 3,
            "gamma": 3.5,
        },
        {
            "surface_id": "b_n_t1",
            "bulk_id": "b",
            "miller": "(1,0,0)",
            "t_idx": 1,
            "gamma": 2.0,
        },
    ]
    ranking = {row["surface_id"]: row for row in build_surface_ranking_rows(rows)}
    assert ranking["b_m_t3"]["is_best_termination"] is True
    assert ranking["b_m_t1"]["is_best_termination"] is False
    assert ranking["b_m_t1"]["gamma_min_in_miller"] == pytest.approx(3.5)
    assert ranking["b_n_t1"]["is_best_termination"] is True


def test_surface_ranking_keeps_negative_gamma_as_the_representative() -> None:
    """Keep negative γ as it represents actual information of low dimensionality and is not removed
    from L4.
    """

    rows = [
        {
            "surface_id": "b_m_t1",
            "bulk_id": "b",
            "miller": "(1,1,1)",
            "t_idx": 1,
            "gamma": 1.5,
        },
        {
            "surface_id": "b_m_t2",
            "bulk_id": "b",
            "miller": "(1,1,1)",
            "t_idx": 2,
            "gamma": -0.2,
        },
    ]
    ranking = {row["surface_id"]: row for row in build_surface_ranking_rows(rows)}
    assert ranking["b_m_t2"]["is_best_termination"] is True
    assert ranking["b_m_t1"]["gamma_min_in_miller"] == pytest.approx(-0.2)


def test_surface_ranking_and_wulff_always_pick_the_same_termination() -> None:
    """L4's is_best_termination and L5's Wulff termination must always be the same.

    If two layers choose their representatives independently, the database will respond to the
    same query with two different answers. We fix this by defining the sorting key in one place
    at `arcas.properties.wulff.representative_order_key` and here.
    """

    from ase.build import bulk as ase_bulk

    from arcas.properties import FacetEnergy, PropertyConfig, build_wulff_result

    # The minimum γ is not based on t_idx 1 but on a mixture of Miller indices, equal Miller
    # indices, and single termination Miller indices.
    facets = [
        FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.50),
        FacetEnergy((1, 0, 0), 3, 0.5, "cu_h1k0l0_t3", 1.00),
        FacetEnergy((1, 1, 0), 2, 0.2, "cu_h1k1l0_t2", 1.10),
        FacetEnergy((1, 1, 0), 5, 0.7, "cu_h1k1l0_t5", 1.10),
        FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.20),
    ]
    rows = [
        {
            "surface_id": facet.surface_id,
            "bulk_id": "cu",
            "miller": f"({facet.miller[0]},{facet.miller[1]},{facet.miller[2]})",
            "t_idx": facet.t_idx,
            "gamma": facet.gamma,
        }
        for facet in facets
    ]

    result = build_wulff_result(
        bulk_id="cu",
        spacegroup=225,
        conventional_cell=ase_bulk("Cu", "fcc", a=3.6, cubic=True).cell.array,
        facets=facets,
        config=PropertyConfig.from_yaml().wulff,
    ).to_dict()

    # L5 is the representative Miller index = the first entry in the list of equivalent Miller
    # indices.
    wulff_representative = {}
    wulff_gamma = {}
    for group in ("stable", "unstable"):
        for miller, ids, gamma in zip(
            result[f"{group}_miller"],
            result[f"{group}_surface_id"],
            result[f"{group}_gamma"],
        ):
            wulff_representative[miller] = ids[0]
            wulff_gamma[miller] = gamma

    ranking = build_surface_ranking_rows(rows)
    l4_gamma = {row["miller"]: row["gamma_min_in_miller"] for row in ranking}
    l4_best = {}
    for row in ranking:
        if row["is_best_termination"]:
            l4_best.setdefault(row["miller"], set()).add(row["surface_id"])

    # The γ values used for the Miller indices of the two layers must be exactly the same.
    assert l4_gamma == wulff_gamma

    # L5 representative must always be within the set where L4 is indicated as best.
    #     L4 sets all equalities to True, so the correct relationship is "includes" rather than
    #     "equals".
    for miller, representative in wulff_representative.items():
        assert representative in l4_best[miller]

    assert wulff_representative["(1,0,0)"] == "cu_h1k0l0_t3"  # Minimum is at t_idx 3
    assert l4_best["(1,0,0)"] == {"cu_h1k0l0_t3"}  # Not equivalent → one only
    assert l4_best["(1,1,0)"] == {"cu_h1k1l0_t2", "cu_h1k1l0_t5"}  # Equivalent → both
    assert (
        wulff_representative["(1,1,0)"] == "cu_h1k1l0_t2"
    )  # The representative is a small t_idx


# --------------------------------------------------------------------- adsorption


@pytest.fixture
def tagged_slab() -> Slab:
    """Tag a small adsorption slab containing surface atoms."""

    positions = []
    tags = []
    for layer, z in enumerate((3.0, 5.0, 7.0)):
        for x in (0.0, 3.0):
            for y in (0.0, 3.0):
                positions.append([x, y, z])
                tags.append(1 if layer == 2 else 0)
    atoms = Atoms(
        f"Cu{len(positions)}",
        positions=positions,
        cell=[6.0, 6.0, 30.0],
        pbc=True,
        tags=tags,
    )
    return Slab(
        atoms,
        purpose="adsorption",
        surface_id="test-cu_h1k1l1_t1",
        vacuum_A=15.0,
    )


def test_adsorption_workflow_reuses_one_clean_slab_energy(
    tagged_slab, executor, tmp_path
) -> None:
    """Clean the slab energy by computing it once per configuration using a single-point calculation,
    reusing the result across configurations.
    """

    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
        adsorbate_id=0,  # Generates a persistent configuration ID required for property storage.
    )
    clean = prepare_clean_slab_reference(tagged_slab, executor=executor)
    assert clean.energy_eV == pytest.approx(-10.0 * len(tagged_slab.to_atoms()) + 5.0)
    assert clean.relaxed_atoms is None  # Default is no relaxation, similar to legacy.

    config = AdsorptionConfig.from_yaml()
    config = replace(
        config, anomalies=replace(config.anomalies, desorption_contact_multiplier=1.6)
    )
    result = run_adsorption(
        tagged_slab,
        adsorbate,
        executor=executor,
        n_heuristic=2,
        n_random=1,
        base_seed=2026,
        adsorbate_label="O",
        clean_slab=clean,
        adsorption_config=config,
    )

    assert result.surface_id == "test-cu_h1k1l1_t1"
    assert result.configurations, "At least one configuration must succeed"
    # All configurations must reuse the same clean slab reference energy.
    assert {item.evaluation for item in result.configurations}
    assert all(result.slab_energy_eV == clean.energy_eV for _ in result.configurations)
    # E_ads = E_adslab - E_slab - E_ref must hold as is.
    for record in result.configurations:
        expected = (
            float(record.relaxation.final_energy_eV)
            - result.slab_energy_eV
            - result.adsorbate_reference_energy_eV
        )
        assert record.evaluation.adsorption_energy_eV == pytest.approx(expected)

    import pyarrow.parquet as pq
    import yaml

    repository = PropertyRepository(tmp_path / "adsorption-properties", create=True)
    options = dict(
        property_repository=repository,
        bulk_id="test-cu",
        miller="(1,1,1)",
        adsorbates={"O": adsorbate},
        method_id="oc20",
        adsorbate_reference_set_id="test-refs",
    )
    store_adsorption_results([result], part_name="settings", **options)
    table = pq.read_table(repository.stage_parts("adsorption")[0])
    metadata = table.schema.metadata
    assert (
        yaml.safe_load(metadata[b"arcas_adsorption_anomaly_config_yaml"])[
            "desorption_contact_multiplier"
        ]
        == 1.6
    )
    assert metadata[b"arcas_desorption_rule"] == b"covalent_contact_v1"
    assert metadata[b"arcas_ase_version"]
    assert "desorption_contact_multiplier" not in table.column_names
    other = replace(
        result,
        anomaly_config=replace(
            result.anomaly_config, desorption_contact_multiplier=1.5
        ),
    )
    with pytest.raises(ValueError, match="separate property parts"):
        store_adsorption_results([result, other], part_name="mixed", **options)
    assert len(repository.stage_parts("adsorption")) == 1


def test_archival_config_is_rejected_before_relaxation(
    tagged_slab, executor, monkeypatch
) -> None:
    config = AdsorptionConfig.from_yaml()
    adsorbate = Adsorbate(Atoms("O"), binding_indices=(0,), smiles="*O")

    def forbidden(*args, **kwargs):
        pytest.fail("archival config must be rejected before calculation")

    monkeypatch.setattr(executor, "relaxation", forbidden)
    for anomalies in (
        None,
        replace(
            config.anomalies,
            desorption_contact_multiplier=None,
            desorption_height_A=1.5,
        ),
    ):
        with pytest.raises(ValueError, match="archival"):
            run_adsorption(
                tagged_slab,
                adsorbate,
                executor=executor,
                n_heuristic=1,
                n_random=1,
                base_seed=2026,
                adsorbate_label="O",
                adsorption_config=replace(config, anomalies=anomalies),
            )


def test_adsorption_best_excludes_anomalies(tagged_slab, executor) -> None:
    """The best must have the lowest E_ads among the anomaly code 1-4 excluded."""

    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
    )
    result = run_adsorption(
        tagged_slab,
        adsorbate,
        executor=executor,
        n_heuristic=2,
        n_random=1,
        base_seed=7,
        adsorbate_label="O",
    )
    valid = [
        item.evaluation
        for item in result.configurations
        if not item.evaluation.is_anomalous
    ]
    if valid:
        assert result.best is not None
        assert result.best.adsorption_energy_eV == pytest.approx(
            min(item.adsorption_energy_eV for item in valid)
        )
    else:
        assert result.best is None


# relaxation option (2026-08-06)


def test_gamma_can_be_computed_with_or_without_relaxation(
    tmp_path, cubic_bulk, executor
) -> None:
    """Fix the workflow to use different executors based on the relax option."""

    static_repo = PropertyRepository(tmp_path / "static", create=True)
    static = run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=static_repo,
        part_name="s0001",
        millers=[(1, 0, 0)],
        relax=False,
    )

    relaxed_repo = PropertyRepository(tmp_path / "relaxed", create=True)
    relaxed = run_surface_energy(
        cubic_bulk,
        executor=executor,
        property_repository=relaxed_repo,
        part_name="r0001",
        millers=[(1, 0, 0)],
        relax=True,
        relax_mobility="all",
    )

    assert set(static.energies) == set(relaxed.energies)
    # The synthesis backend does not relax coordinates if forces are zero. Thus, the γ values
    # for both paths must be equal, confirming that the alignment is correct.
    for surface_id, value in static.energies.items():
        assert relaxed.energies[surface_id].gamma == pytest.approx(value.gamma)


def test_adsorbate_only_uses_the_original_slab_for_placement(
    tagged_slab, executor
) -> None:
    """Place the legacy default path on the original without relaxing the clean slab."""

    clean = prepare_clean_slab_reference(
        tagged_slab, executor=executor, mobility="adsorbate_only"
    )
    assert clean.mobility == "adsorbate_only"
    assert clean.relaxed_atoms is None
    assert clean.slab_for_placement is tagged_slab
    assert clean.energy_eV == pytest.approx(-10.0 * len(tagged_slab.to_atoms()) + 5.0)


def test_surface_and_adsorbate_relaxes_the_slab_before_placement(
    tagged_slab, executor
) -> None:
    """When moving tag=1,2 together, first relax the slab before placing the adsorbate on top."""

    clean = prepare_clean_slab_reference(
        tagged_slab, executor=executor, mobility="surface_and_adsorbate"
    )
    assert clean.mobility == "surface_and_adsorbate"
    assert clean.relaxed_atoms is not None
    placement = clean.slab_for_placement
    assert placement is not tagged_slab
    assert placement.metadata["clean_slab_relaxed"] is True
    # The tag and cell must be preserved.
    original = tagged_slab.to_atoms()
    assert np.array_equal(placement.to_atoms().get_tags(), original.get_tags())
    assert np.array_equal(placement.to_atoms().cell.array, original.cell.array)
    # The reference energy of E_ads should also be that of the relaxed clean slab.
    assert clean.energy_eV == pytest.approx(-10.0 * len(original) + 5.0)


def test_mismatched_mobility_reference_is_rejected(tagged_slab, executor) -> None:
    """Do not mix mobility-specific slab preparation methods, as doing so will cause errors."""

    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
    )
    clean = prepare_clean_slab_reference(
        tagged_slab, executor=executor, mobility="adsorbate_only"
    )
    with pytest.raises(ValueError, match="prepared for mobility"):
        run_adsorption(
            tagged_slab,
            adsorbate,
            executor=executor,
            n_heuristic=1,
            n_random=0,
            base_seed=3,
            adsorbate_label="O",
            clean_slab=clean,
            mobility="surface_and_adsorbate",
        )


def test_unsupported_mobility_is_rejected(tagged_slab, executor) -> None:
    with pytest.raises(ValueError, match="mobility must be one of"):
        prepare_clean_slab_reference(
            tagged_slab, executor=executor, mobility="surface_only"
        )


# --------------------------------------------------- energy above hull (2026-08-06)


def test_energy_above_hull_rejects_a_non_pbe_method(cubic_bulk, executor) -> None:
    """Reject RPBE series methods because the hull reference is PBE DFT.

    The calculation itself works, but it acts as a mechanism to prevent silent errors by
    ensuring the hull and indices match, thus avoiding incorrect results.
    """

    from arcas.workflows import run_energy_above_hull

    class _FakeHullReference:
        path = __import__("pathlib").Path("fake.parquet")
        reference_id = "fake.parquet"

        def missing_elemental_references(self, elements):
            return ()

        def entries_for_elements(self, elements):
            return ()

        def get(self, entry_id):
            return None

    with pytest.raises(ValueError, match="requires a 'pbe' method"):
        run_energy_above_hull(
            [cubic_bulk],
            executor=executor,  # rpbe
            hull_reference=_FakeHullReference(),
        )


def test_bulk_only_method_has_no_adsorbate_reference_set() -> None:
    """Return an error if querying the adsorbate reference energy with the PBE method without
    replacement.
    """

    from arcas.calculations import CalculationMethodRegistry
    from arcas.storage import AdsorbateReferenceEnergyRepository

    method = CalculationMethodRegistry.from_yaml().get("mpa")
    assert method.adsorbate_reference_set_id is None
    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
    )
    with pytest.raises(ValueError, match="no adsorbate reference set"):
        AdsorbateReferenceEnergyRepository().get_for_method(method, adsorbate)
