from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk as ase_bulk
from pymatgen.analysis.wulff import WulffShape as PymatgenWulffShape

import arcas.properties.wulff as wulff_module
from arcas.properties import (
    FAIL_NEGATIVE_GAMMA,
    FAIL_ZERO_GAMMA,
    FacetEnergy,
    PropertyConfig,
    build_wulff_result,
    calculate_surface_energy,
    flatten_by_miller,
    is_surface_on_wulff,
    select_representative,
    surface_hull_distances,
)


def _cu_cell() -> np.ndarray:
    return ase_bulk("Cu", "fcc", a=3.6, cubic=True).cell.array


def _wulff(facets: list[FacetEnergy]) -> dict:
    return build_wulff_result(
        bulk_id="cu",
        spacegroup=225,
        conventional_cell=_cu_cell(),
        facets=facets,
        config=PropertyConfig.from_yaml().wulff,
    ).to_dict()


def test_surface_energy_uses_two_surfaces_and_ab_area_from_yaml() -> None:
    config = PropertyConfig.from_yaml().gamma
    slab = Atoms(
        "Cu4",
        positions=np.zeros((4, 3)),
        cell=[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 20.0]],
        pbc=True,
    )
    result = calculate_surface_energy(
        bulk_energy_eV=-4.0,
        bulk_natoms=1,
        slab_energy_eV=-14.8,
        slab_atoms=slab,
        config=config,
    )

    assert result.area_A2 == 6.0
    # Excess energy = -14.8 - 4×(-4.0) = 1.2 eV, area = 2×3 = 6 Å², facet 2
    #   → 1.2 / (2 × 6) = 0.1 eV/Å²
    # SurfaceEnergy is compared in J/m² without multiplying by a conversion constant.
    assert np.isclose(result.gamma, 0.1 * config.eV_A2_to_J_m2)
    assert not hasattr(result, "gamma_eV_A2")


def test_wulff_result_preserves_ties_and_computes_neighbor_hulls() -> None:
    config = PropertyConfig.from_yaml().wulff
    cell = ase_bulk("Cu", "fcc", a=3.6, cubic=True).cell.array
    facets = [
        FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.0),
        FacetEnergy((1, 0, 0), 2, 0.5, "cu_h1k0l0_t2", 1.00005),
        FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
        FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
    ]
    result = build_wulff_result(
        bulk_id="cu",
        spacegroup=225,
        conventional_cell=cell,
        facets=facets,
        config=config,
    ).to_dict()

    assert result["wulff_ok"] is True
    assert result["n_millers"] == 3
    assert result["stable_miller"] == ["(1,0,0)", "(1,1,0)", "(1,1,1)"]
    assert result["stable_term_idx"][0] == [1, 2]
    assert len(result["stable_gamma_hull_neighbors"]) == result["n_stable"]
    assert np.isclose(sum(result["stable_area"]), 1.0)


def test_main_and_neighbor_wulff_use_configured_reciprocal_symprec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Main and leave-one-Miller-out shapes must share the trainset tolerance."""

    seen: list[float] = []

    def recording_wulff(*args, **kwargs):
        seen.append(float(kwargs["symprec"]))
        return PymatgenWulffShape(*args, **kwargs)

    monkeypatch.setattr(wulff_module, "WulffShape", recording_wulff)
    config = PropertyConfig.from_yaml().wulff
    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.0),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )

    assert result["wulff_ok"] is True
    assert len(seen) > 1  # main shape plus stable-Miller neighbor shapes
    assert seen == [config.reciprocal_symmetry_symprec] * len(seen)
    assert config.reciprocal_symmetry_symprec == pytest.approx(0.01)


def test_representative_is_the_smallest_gamma_even_when_negative() -> None:
    """Return a negative γ as the representative of Miller indices. Do not silently discard it."""

    facets = [
        FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.5),
        FacetEnergy((1, 0, 0), 2, 0.5, "cu_h1k0l0_t2", -0.2),
    ]
    assert select_representative(facets).surface_id == "cu_h1k0l0_t2"


def test_negative_gamma_rejects_the_whole_bulk_instead_of_dropping_the_facet() -> None:
    """Do not remove γ<0 facets and do not generate a Wulff construction when the bulk has
    wulff_ok=False.
    """

    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", -0.2),
            FacetEnergy((1, 0, 0), 2, 0.5, "cu_h1k0l0_t2", 1.5),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )

    assert result["wulff_ok"] is False
    assert result["fail_reason"] == FAIL_NEGATIVE_GAMMA
    # Keeps track of how negative the cause was, so it can be understood by just looking at the
    # DB.
    assert result["gamma_min"] == -0.2
    assert result["n_millers"] == 3
    assert result["stable_miller"] == []


def test_zero_gamma_is_rejected_before_wulff_shape_produces_nan() -> None:
    """If γ is 0, the radius in that direction becomes 0, causing the WulffShape to produce a NaN
    vertex.
    """

    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 0.0),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )

    assert result["wulff_ok"] is False
    assert result["fail_reason"] == FAIL_ZERO_GAMMA


def test_small_positive_gamma_is_no_longer_a_failure() -> None:
    """Set the minimum γ threshold to zero, allowing small positive values to be handled normally."""

    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 0.005),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )

    assert result["wulff_ok"] is True
    assert result["gamma_min"] == 0.005


def test_negative_gamma_is_recorded_as_an_observation_not_an_interpretation() -> None:
    """Return whether the bulk gamma value is negative, based solely on observed facts and filled in
    even if the bulk calculation succeeds.
    """

    negative = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", -0.2),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )
    healthy = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.0),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )
    assert negative["is_negative_gamma_in_bulk"] is True
    assert healthy["is_negative_gamma_in_bulk"] is False


def test_surface_hull_distances_split_into_two_non_negative_terms() -> None:
    """Return both terms are non-negative and their sum is zero only when both terms are zero."""

    # Wulff plot shows Miller: gamma_min is smaller than neighboring hull → Miller term is 0
    termination, miller, total = surface_hull_distances(
        gamma=1.30,
        gamma_min_in_miller=1.00,
        gamma_hull_neighbors=1.50,
    )
    assert termination == pytest.approx(0.30)
    assert miller == pytest.approx(0.0)
    assert total == pytest.approx(0.30)

    # Missing Miller: gamma_min is larger than the neighboring hull → the difference is the
    # miller term
    termination, miller, total = surface_hull_distances(
        gamma=1.30,
        gamma_min_in_miller=1.00,
        gamma_hull_neighbors=0.80,
    )
    assert termination == pytest.approx(0.30)
    assert miller == pytest.approx(0.20)
    assert total == pytest.approx(0.50)

    # best termination while satisfying the Wulff construction yields exactly 0
    _, _, total = surface_hull_distances(
        gamma=1.00, gamma_min_in_miller=1.00, gamma_hull_neighbors=1.50
    )
    assert total == pytest.approx(0.0)


def test_surface_hull_distances_propagate_unknown_neighbor_hull_as_nan() -> None:
    """If the neighboring Wulff construction fails, it must be 'unknown'; if it becomes infinitely
    stable, it must not.
    """

    termination, miller, total = surface_hull_distances(
        gamma=1.30,
        gamma_min_in_miller=1.00,
        gamma_hull_neighbors=float("nan"),
    )
    assert termination == pytest.approx(0.30)  # The L4 term is still calculated.
    assert np.isnan(miller)
    assert np.isnan(total)
    assert is_surface_on_wulff(total, tolerance=1.0e-4) is None


def test_is_surface_on_wulff_absorbs_convex_hull_noise() -> None:
    """Return positive values below the convex hull noise level as Wulff-based, and nothing beyond
    that.
    """

    assert is_surface_on_wulff(0.0, tolerance=1.0e-4) is True
    assert is_surface_on_wulff(9.9e-5, tolerance=1.0e-4) is True
    assert is_surface_on_wulff(1.1e-4, tolerance=1.0e-4) is False

    values = np.array([0.0, 5.0e-5, 1.0e-2, np.nan])
    decided = is_surface_on_wulff(values, tolerance=1.0e-4)
    assert list(decided) == [True, True, False, None]


def test_flatten_by_miller_expands_wulff_lists_into_one_row_per_miller() -> None:
    """Expand the bulk_wulff list columns to contain values by Miller index."""

    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", 1.0),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )
    flat = flatten_by_miller(result)

    assert set(flat) == {"(1,0,0)", "(1,1,0)", "(1,1,1)"}
    assert flat["(1,0,0)"]["gamma_min_in_miller"] == pytest.approx(1.0)
    for values in flat.values():
        if values["is_miller_on_wulff"]:
            # The appearing facet forms a contact with its own plane, so the hull is equivalent
            # to its own γ.
            assert values["gamma_hull_in_miller"] == pytest.approx(
                values["gamma_min_in_miller"]
            )
            assert values["gamma_hull_neighbors_in_miller"] is not None
        else:
            assert values["wulff_area_ratio_in_miller"] == 0.0

    # If wulff_ok is False, there are no Miller indices to expand.
    failed = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", -0.2),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )
    assert flatten_by_miller(failed) == {}


def test_non_finite_gamma_is_missing_data_not_bad_data() -> None:
    """Skip NaN Miller indices and continue with Wulff."""

    result = _wulff(
        [
            FacetEnergy((1, 0, 0), 1, 0.0, "cu_h1k0l0_t1", float("nan")),
            FacetEnergy((1, 1, 0), 1, 0.0, "cu_h1k1l0_t1", 1.1),
            FacetEnergy((1, 1, 1), 1, 0.0, "cu_h1k1l1_t1", 1.2),
        ]
    )

    assert result["wulff_ok"] is True
    assert result["n_millers"] == 2
    assert result["n_millers_invalid"] == 1
