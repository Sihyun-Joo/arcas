from __future__ import annotations

from ase.build import bulk as ase_bulk

from arcas.properties import PropertyConfig
from arcas.structures import Bulk, enumerate_symmetrically_distinct_millers


def test_cubic_miller_enumeration_is_deterministic_and_symmetry_reduced() -> None:
    config = PropertyConfig.from_yaml().wulff
    bulk = Bulk(
        ase_bulk("Cu", "fcc", a=3.6, cubic=True),
        bulk_id="cu",
        cell_type="conventional",
    )
    first = enumerate_symmetrically_distinct_millers(
        bulk,
        max_index=config.max_miller_index,
        equivalence_tolerance=config.miller_equivalence_tolerance,
    )
    second = enumerate_symmetrically_distinct_millers(
        bulk,
        max_index=config.max_miller_index,
        equivalence_tolerance=config.miller_equivalence_tolerance,
    )

    assert first == second
    assert first == (
        (1, 1, 1),
        (1, 1, 0),
        (1, 0, 0),
        (2, 2, 1),
        (2, 1, 1),
        (2, 1, 0),
    )
