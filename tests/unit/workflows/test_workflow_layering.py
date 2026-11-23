"""workflow 계층 규칙과 end-to-end 배선을 GPU 없이 고정한다."""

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
    """``E = -10 * natoms``에 vacuum이 있는 구조만 표면 항 +5 eV를 더한다.

    single-point 경로와 relaxation 경로가 **같은** 값을 내야 두 경로의 γ를 비교할 수 있다.
    실제 물리값이 아니라 배선 검증용이다.
    """

    surface_term = 5.0 if float(atoms.cell.array[2, 2]) > 12.0 else 0.0
    return -10.0 * len(atoms) + surface_term


class FlatCalculator(Calculator):
    """force가 0이라 BFGS가 즉시 수렴하는 CPU test potential."""

    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {
            "energy": _synthetic_energy(atoms),
            "forces": np.zeros((len(atoms), 3), dtype=float),
        }


class SurfacePenaltyBackend:
    """vacuum이 있는 구조에만 양의 표면 항을 더하는 합성 backend.

    ``E = -10 * natoms``이고, ``c_z``가 12 Å을 넘는 구조(= vacuum이 있는 slab)에만 +5 eV를
    더한다. 이렇게 하면 bulk 기준 초과에너지가 항상 양수라서 γ와 Wulff 배선을 GPU 없이
    검증할 수 있다. 실제 물리값이 아니라 배선 검증용이다.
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
    """기본 YAML에서 CPU test에 필요한 필드만 immutable replace한다."""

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


# --------------------------------------------------------------------- 계층 규칙


def test_wulff_workflow_cannot_take_an_executor() -> None:
    """Wulff는 계산이 아니라 γ 결과 분석이므로 실행기에 의존해서는 안 된다.

    주석이나 규율이 아니라 시그니처로 강제한다. 이 테스트가 깨지면 계층이 뒤집힌 것이다.
    """

    parameters = inspect.signature(run_wulff).parameters
    assert "executor" not in parameters
    assert "backend" not in parameters
    assert "method" not in parameters


def test_wulff_reports_missing_gamma_instead_of_computing_it(
    tmp_path, cubic_bulk
) -> None:
    """γ가 없으면 직접 계산하러 가지 않고 무엇이 부족한지 알려야 한다."""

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
    """bulk 하나를 모든 Miller×termination으로 잘라 γ를 채우고 Wulff가 그것만 읽는다."""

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
    """그림도 run_wulff와 같은 저장 γ·대표 규칙으로 만들고, 면 넓이 비율이 같아야 한다."""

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
    """relax=True 면 Bulk 를 먼저 완화하고 **그 완화된 Bulk 에서** Slab 을 잘라야 한다.

    Slab 을 완화 전 Bulk 에서 자르면 Slab 내부는 완화 전 배치인데 빼주는 기준은 완화된
    Bulk 가 되어, 표면과 무관한 내부 완화 에너지가 γ 에 섞인다. 순서가 물리값을 바꾸므로
    여기서 고정한다.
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
    )  # 신원은 그대로 → surface_id 도 그대로
    assert (
        cubic_bulk.metadata.get("bulk_relaxed") is None
    )  # 원본 Bulk 는 건드리지 않는다

    # relax=False 면 완화 단계가 없으므로 원본 Bulk 를 그대로 쓴다.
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
    """완화된 Bulk 는 좌표만 바뀌고 신원·격자·표준화 상태는 그대로여야 한다."""

    from arcas.workflows.surface_energy_run import _relaxed_bulk

    result = executor.relaxation(
        cubic_bulk, purpose="bulk_reference", mobility="all", case_id="gamma-bulk"
    )
    relaxed = _relaxed_bulk(cubic_bulk, result)

    # relaxation 은 cell 을 고정하므로 격자는 부동소수 오차 없이 그대로여야 한다.
    assert np.array_equal(
        relaxed.to_atoms().cell.array, cubic_bulk.to_atoms().cell.array
    )
    assert np.allclose(relaxed.to_atoms().positions, result.final_atoms.positions)

    # 같은 표면을 완화 전후로 비교할 수 있도록 신원을 유지한다.
    assert relaxed.bulk_id == cubic_bulk.bulk_id
    # cell 을 바꾸지 않으므로 표준화 상태도 그대로다.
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
    """음수 γ 는 저차원성의 실제 정보이므로 L4 에서 지우지 않는다."""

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
    """L4 의 is_best_termination 과 L5 가 Wulff 에 쓴 termination 은 언제나 같아야 한다.

    두 계층이 대표를 각자 고르면 DB 가 같은 질문에 두 가지로 답하게 된다. 정렬 키를
    ``arcas.properties.wulff.representative_order_key`` 한 곳에 두어 막고, 그 사실을
    여기서 고정한다.
    """

    from ase.build import bulk as ase_bulk

    from arcas.properties import FacetEnergy, PropertyConfig, build_wulff_result

    # γ 최솟값이 t_idx 1 이 아닌 Miller, 동률 Miller, 단일 termination Miller 를 섞는다.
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

    # L5 가 각 Miller 에 쓴 대표 = 그 Miller 동률 목록의 첫 항목.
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

    # (1) 두 계층이 그 Miller 에 쓰는 γ 는 정확히 같아야 한다.
    assert l4_gamma == wulff_gamma

    # (2) L5 대표는 언제나 L4 가 best 로 표시한 집합 안에 있어야 한다.
    #     L4 는 동률을 모두 True 로 두므로 "같다" 가 아니라 "포함된다" 가 옳은 관계다.
    for miller, representative in wulff_representative.items():
        assert representative in l4_best[miller]

    assert wulff_representative["(1,0,0)"] == "cu_h1k0l0_t3"  # 최솟값이 t_idx 3
    assert l4_best["(1,0,0)"] == {"cu_h1k0l0_t3"}  # 동률 아님 → 하나만
    assert l4_best["(1,1,0)"] == {"cu_h1k1l0_t2", "cu_h1k1l0_t5"}  # 동률 → 둘 다
    assert wulff_representative["(1,1,0)"] == "cu_h1k1l0_t2"  # 대표는 작은 t_idx


# --------------------------------------------------------------------- adsorption


@pytest.fixture
def tagged_slab() -> Slab:
    """tag=1 표면 원자를 가진 작은 adsorption Slab."""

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
    """clean Slab 에너지는 legacy처럼 single-point 1회로 구해 전 configuration이 재사용한다."""

    adsorbate = Adsorbate(
        Atoms("O", positions=[[0.0, 0.0, 0.0]]),
        binding_indices=(0,),
        smiles="*O",
        adsorbate_id=0,  # property 저장에 필요한 영속 configuration ID를 생성한다.
    )
    clean = prepare_clean_slab_reference(tagged_slab, executor=executor)
    assert clean.energy_eV == pytest.approx(-10.0 * len(tagged_slab.to_atoms()) + 5.0)
    assert clean.relaxed_atoms is None  # 기본값은 legacy와 같이 relaxation 없음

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
    assert result.configurations, "적어도 한 configuration은 성공해야 한다"
    # 모든 configuration이 같은 clean slab 에너지를 재사용해야 한다.
    assert {item.evaluation for item in result.configurations}
    assert all(result.slab_energy_eV == clean.energy_eV for _ in result.configurations)
    # E_ads = E_adslab - E_slab - E_ref 가 그대로 성립해야 한다.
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
    """best는 anomaly code 1-4를 제외한 것 중 최저 E_ads여야 한다."""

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


# ------------------------------------------------------- relaxation 옵션 (2026-08-06)


def test_gamma_can_be_computed_with_or_without_relaxation(
    tmp_path, cubic_bulk, executor
) -> None:
    """gamma workflow가 relax 옵션에 따라 서로 다른 실행기를 쓰는지 고정한다."""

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
    # 합성 backend는 force가 0이라 relaxation이 좌표를 바꾸지 않는다. 따라서 두 경로의
    # γ가 같아야 하고, 그것으로 배선이 맞았음을 확인한다.
    for surface_id, value in static.energies.items():
        assert relaxed.energies[surface_id].gamma == pytest.approx(value.gamma)


def test_adsorbate_only_uses_the_original_slab_for_placement(
    tagged_slab, executor
) -> None:
    """legacy 기본 경로는 clean slab을 완화하지 않고 원본 위에 배치한다."""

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
    """tag=1,2를 함께 움직이면 slab을 먼저 완화하고 그 위에 흡착종을 올려야 한다."""

    clean = prepare_clean_slab_reference(
        tagged_slab, executor=executor, mobility="surface_and_adsorbate"
    )
    assert clean.mobility == "surface_and_adsorbate"
    assert clean.relaxed_atoms is not None
    placement = clean.slab_for_placement
    assert placement is not tagged_slab
    assert placement.metadata["clean_slab_relaxed"] is True
    # tag와 cell은 보존되어야 한다.
    original = tagged_slab.to_atoms()
    assert np.array_equal(placement.to_atoms().get_tags(), original.get_tags())
    assert np.array_equal(placement.to_atoms().cell.array, original.cell.array)
    # E_ads 의 기준 에너지도 relaxed clean slab 값이어야 한다.
    assert clean.energy_eV == pytest.approx(-10.0 * len(original) + 5.0)


def test_mismatched_mobility_reference_is_rejected(tagged_slab, executor) -> None:
    """mobility마다 clean slab 준비 방식이 다르므로 섞어 쓰면 오류여야 한다."""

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
    """hull reference가 PBE DFT이므로 RPBE 계열 method는 거부해야 한다.

    계산 자체는 되지만 hull과 눈금이 달라 결과가 **조용히** 틀리는 것을 막는 장치다.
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
    """pbe method로 흡착종 기준 에너지를 조회하면 대체하지 않고 오류여야 한다."""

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
