"""Rules for determining where to cut a termination in a slab.

Why several rules are available
-------------------------------
The surface obtained from cutting an OrientedBulk depends on the cutting position, leading to
two distinct generations.

```text
layer_top   Cut directly above an atomic layer (legacy and pre-August 2026 ARCAS).
mid_gap     Cut halfway between adjacent layers (adopted 2026-08-08).
```

The reason for choosing ``mid_gap`` is not γ quality, but rather determinism and stability.
Experimental evidence:

```text                                     layer_top      mid_gap
Geometry changes at shift + 1e-13 (50 facets)       40–44/50 unstable   0/50
Reproducibility across repeated scans              76–81%              100%
Changed termination count after bulk reconstruction (200 facets)   11.0%   2.0%
Unchanged γ_min after bulk reconstruction (≤1e-3)                92.0%  97.5%
```

The issue arises because the `frac_c` coordinates of atoms within the same physical layer differ
by floating-point noise (measured at 1e-16 ~ 1e-32). When cutting across the layer, that point
becomes a periodic boundary, causing `mod` to map some atoms to the bottom and others to the
top, splitting the layer. `mid_gap` places the boundary at the farthest point from any atom,
thus avoiding the noise.

How tolerance depends on the rule
---------------------------------
Combining the tolerances from two rules is not valid. They have different meanings.

```text
layer_top   Heights within this tolerance form one layer (primarily a numerical tolerance).
mid_gap     Only gaps wider than this threshold can be cut (a physical criterion).
```

Therefore, each termination is separately defined in ``configs/structures/termination.yaml``.

Common interface
----------------
All rules follow the same signature.

```text
(atomic heights [Å], normal cell height c_z [Å], tolerance [Å]) → shifts (fractional c)
```

``shift`` means the same as in ARCAS — when ``mod(frac_c - shift, 1)`` is applied, that point
becomes the cell bottom, and the layer below it becomes the top surface.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

#: A signature for one rule. ``(heights, c_z, tolerance_A) -> list of shifts``.
TerminationScan = Callable[[np.ndarray, float, float], list[float]]


def unique_heights(heights: np.ndarray, *, decimals: int) -> np.ndarray:
    """Sort atomic heights in ascending order. Treat noise level differences as equivalent.

    Since the height differences within the same physical layer are measured to be 1e-16 ~ 1e-32
    Å, values below this range are not physical layer separations but floating-point noise. The
    `decimals` parameter defines this boundary.
    """

    return np.unique(np.round(np.asarray(heights, dtype=np.float64), decimals))


def layer_top(
    heights: np.ndarray, c_z: float, tolerance_A: float, *, decimals: int
) -> list[float]:
    """Truncate the layer above tolerance_A and cut the layer from above.

    ⚠️ This greedy merging is dependent on the **starting point (highest atom)**. If the cell's
    c-origin changes, the merging boundary shifts, leading to different cut lists even for the
    same crystal—this is exactly what the table's "re-scan determinism 76~81%" refers to. Use
    only for legacy comparisons where reproducibility is required.
    """

    values = unique_heights(heights, decimals=decimals)[::-1]
    representatives = [values[0]]
    current = values[0]
    for value in values[1:]:
        if current - value > tolerance_A:
            representatives.append(value)
            current = value
    return sorted(float(value) / c_z for value in representatives)


def mid_gap(
    heights: np.ndarray, c_z: float, tolerance_A: float, *, decimals: int
) -> list[float]:
    """Cut at the centroid of intervals between atomic heights wider than tolerance_A.

    If the spacing is less than or equal to ``tolerance_A``, the gap is not cut — that is,
    tolerance represents a physical judgment that "two layers closer than this distance are
    considered a single surface," not a numerical error adsorption mechanism.

    The distance across the periodic boundaries (from the top layer to the bottom layer) is also
    included in the candidates, so the same cut list is obtained regardless of where the
    c-origin of the cell is placed.
    """

    values = unique_heights(heights, decimals=decimals)
    gaps = np.diff(values, append=values[0] + c_z)
    return sorted(
        float((values[index] + gap / 2.0) % c_z) / c_z
        for index, gap in enumerate(gaps)
        if gap > tolerance_A
    )


#: Name → rule. The name is selected by the ``scan`` in ``configs/structures/termination.yaml``.
TERMINATION_SCANS: dict[str, TerminationScan] = {
    "layer_top": layer_top,
    "mid_gap": mid_gap,
}


def resolve_scan(name: str) -> TerminationScan:
    """Find the rule by name; if not available, provide an optional name."""

    try:
        return TERMINATION_SCANS[name]
    except KeyError:
        raise ValueError(
            f"unknown termination scan {name!r}; "
            f"choose from {sorted(TERMINATION_SCANS)}"
        ) from None
