from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk as ase_bulk
from pymatgen.core import Lattice, Structure

from arcas.structures import Bulk, OrientedBulk, StructureConfig, TerminationConfig
from arcas.structures.canonicalize import canonicalize_periodic_c_origin
from arcas.structures.orientation import _reduce_inplane


def _manual_oriented_bulk() -> OrientedBulk:
    atoms = Atoms(
        symbols=["H", "He", "Li", "Be", "B"],
        scaled_positions=[
            [0.10, 0.10, 0.90],
            [0.20, 0.30, 0.80],
            [0.30, 0.50, 0.70],
            [0.40, 0.70, 0.685],
            [0.50, 0.90, 0.50],
        ],
        cell=np.diag([4.0, 4.0, 10.0]),
        pbc=True,
    )
    return OrientedBulk(
        atoms,
        bulk_id="demo",
        oriented_bulk_id="demo_h0k0l1",
        miller=(0, 0, 1),
        lattice_transform=np.eye(3, dtype=int),
        reduction_transform=np.eye(3),
        cartesian_rotation=np.eye(3),
        c_origin_shift=0.0,
    )


def test_primitive_and_conventional_inputs_make_same_oriented_cu() -> None:
    primitive = Bulk(
        ase_bulk("Cu", "fcc", a=3.6),
        bulk_id="cu-prim",
        cell_type="primitive",
    )
    conventional = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu-conv",
        cell_type="conventional",
    )
    from_primitive = primitive.orient((1, 1, 1)).to_atoms(copy=False)
    from_conventional = conventional.orient((1, 1, 1)).to_atoms(copy=False)

    assert len(from_primitive) == len(from_conventional) == 3
    assert from_primitive.cell.array == pytest.approx(from_conventional.cell.array)


def test_c_origin_canonicalization_is_translation_invariant() -> None:
    atoms = _manual_oriented_bulk().to_atoms()
    translated = atoms.copy()
    fractional = translated.get_scaled_positions(wrap=True)
    fractional[:, 2] += 0.237
    translated.set_scaled_positions(fractional)
    translated.wrap()

    first, _ = canonicalize_periodic_c_origin(atoms)
    second, _ = canonicalize_periodic_c_origin(translated)
    first_sites = sorted(
        zip(first.numbers.tolist(), np.round(first.get_scaled_positions(), 9).tolist())
    )
    second_sites = sorted(
        zip(
            second.numbers.tolist(), np.round(second.get_scaled_positions(), 9).tolist()
        )
    )
    assert first_sites == second_sites


def test_inplane_reduction_allows_negative_determinant_and_preserves_normal() -> None:
    """If c is opposite to the normal, a negative determinant may yield the correct result."""

    structure = Structure(
        Lattice([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -2.0]]),
        ["Cu"] * 4,
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]],
    )
    config = StructureConfig.from_yaml()
    original_normal = np.array([0.0, 0.0, 1.0])

    result = _reduce_inplane(
        structure,
        original_normal,
        config=config.orientation,
        determinant_tolerance=config.validation.lattice_determinant_tolerance,
    )
    matrix = np.asarray(result.structure.lattice.matrix)

    assert result.reason == "reduced"
    assert np.linalg.det(matrix) < 0.0
    assert np.dot(np.cross(matrix[0], matrix[1]), original_normal) > 0.0


def _layer_top_config(token: str = "t") -> TerminationConfig:
    """Set the legacy lineage (atomic layer cut). To be used only for reproducibility controls."""

    return TerminationConfig(
        height_tolerance_A=0.2,
        grouping="greedy_from_top_representative",
        ranking_decimals=12,
        equivalence_decimals=10,
        top_endpoint_tolerance_A=1.0e-8,
        scan="layer_top",
        scan_tolerance_A=MappingProxyType({"layer_top": 0.2, "mid_gap": 0.01}),
        height_decimals=9,
        surface_id_token=token,
    )


def _mid_gap_config() -> TerminationConfig:
    """Set the selected lineage (midpoint cut spacing)."""

    return TerminationConfig(
        height_tolerance_A=0.2,
        grouping="greedy_from_top_representative",
        ranking_decimals=12,
        equivalence_decimals=10,
        top_endpoint_tolerance_A=1.0e-8,
        scan="mid_gap",
        scan_tolerance_A=MappingProxyType({"layer_top": 0.2, "mid_gap": 0.01}),
        height_decimals=9,
        surface_id_token="c",
    )


def test_t_idx_is_dense_and_top_layer_ranks_survive_in_metadata() -> None:
    """Assign t_idx sequentially starting from 1 according to the cutting position order (changed on
    2026-08-08).

    Previously, "the candidate_rank of the topmost atom" was a sparse index that only made sense
    under the assumption of cutting across an atomic layer; it is not applicable for a central
    cut. The rank of merged atoms remains unchanged in `metadata['candidate_group_ranks']`.
    """

    result = _manual_oriented_bulk().build_terminations(_layer_top_config())

    assert [plane.t_idx for plane in result.slab_units] == [1, 2, 3, 4]
    assert [round(plane.shift, 6) for plane in result.slab_units] == [
        0.5,
        0.7,
        0.8,
        0.9,
    ]
    # Ranks 4 within 0.2 Å are included in the surface layer of the rank 3 cut.
    assert result.slab_units[2].metadata["candidate_group_ranks"] == (3, 4)
    assert result.slab_units[0].metadata["termination_scan"] == "layer_top"


def test_scan_rule_changes_where_the_cut_lands() -> None:
    """Cut focuses at a different location than the atomic layer cut — the rules are actually
    redefined.
    """

    oriented = _manual_oriented_bulk()
    layer = oriented.build_terminations(_layer_top_config())
    mid = oriented.build_terminations(_mid_gap_config())

    layer_shifts = {round(plane.shift, 6) for plane in layer.slab_units}
    mid_shifts = {round(plane.shift, 6) for plane in mid.slab_units}
    assert layer_shifts.isdisjoint(mid_shifts)
    assert all(
        plane.metadata["termination_scan"] == "mid_gap" for plane in mid.slab_units
    )


def test_exact_equivalent_shift_is_audited_not_stored_twice() -> None:
    copper = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu",
        cell_type="conventional",
    )
    result = copper.orient((0, 0, 1)).build_terminations()

    assert [plane.t_idx for plane in result.slab_units] == [1]
    assert result.slab_units[0].surface_id == "cu_h0k0l1_c1"
    assert result.candidates[1].skip_reason == "duplicate_structure:c1"
