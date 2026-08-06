from __future__ import annotations

import pytest

from arcas.structures import (
    make_oriented_bulk_id,
    make_surface_id,
    normalize_miller,
)


def test_miller_is_gcd_reduced_and_sign_canonicalized() -> None:
    assert normalize_miller((2, 2, 0)) == (1, 1, 0)
    assert normalize_miller((-3, 0, 3)) == (1, 0, -1)


def test_zero_miller_is_invalid() -> None:
    with pytest.raises(ValueError, match="does not define"):
        normalize_miller((0, 0, 0))


def test_readable_structure_ids_require_bulk_id() -> None:
    assert make_oriented_bulk_id("mp-1", (2, 2, 0)) == "mp-1_h1k1l0"
    assert make_surface_id("mp-1", (1, 0, -1), 3) == "mp-1_h1k0l-1_t3"
    with pytest.raises(ValueError, match="bulk_id is required"):
        make_surface_id(None, (1, 0, 0), 1)
