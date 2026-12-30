"""Pure arithmetic analysis of the potential-energy path for atomic conservation bands.

Maintains the boundary between numerical execution and physical interpretation by not accepting
computational state, GPU settings, or storage paths. The module's key advantage is not that it
computes saddle points or potential-energy-corrected activation free energies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from arcas.properties.property_config import ReactionPathConfig


@dataclass(frozen=True, slots=True)
class ReactionPathSummary:
    """Observation of a finite completed band. Convergence/reactivity/saddle assessment is separately
    coupled in the workflow.
    """

    n_images: int
    energies_eV: tuple[float, ...]
    relative_energies_eV: tuple[float, ...]
    cumulative_displacement_A: tuple[float, ...]
    initial_energy_eV: float
    final_energy_eV: float
    path_max_energy_eV: float
    forward_path_height_eV: float
    reverse_path_height_eV: float
    reaction_energy_eV: float
    maximum_index: int
    maximum_indices: tuple[int, ...]
    has_internal_maximum: bool
    internal_maximum_status: str
    is_plateau: bool
    peak_energy_tolerance_eV: float
    mobility_mask: tuple[bool, ...]
    pbc: tuple[bool, bool, bool]
    coordinate_convention: str = "unwrapped_mobile_frobenius"

    def to_dict(self) -> dict:
        """Export YAML/JSON-compatible values without recomputing the same values."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


def analyze_reaction_path(
    energies_eV: Sequence[float],
    positions_A: Sequence,
    *,
    cell_A: Sequence,
    pbc: Sequence[bool],
    mobility_mask: Sequence[bool],
    config: ReactionPathConfig,
) -> ReactionPathSummary:
    """Compute and return the stored image maximum and forward and backward path heights in their
    original values.

    Parameters
    ----------
    energies_eV, positions_A
        Physical energies of M images including the endpoint, and (M,N,3) coordinates. The
        images must be prepared with the same atomic order and unwrapped path, and must use the
        same calculator.
    cell_A, pbc, mobility_mask
        Common cell/PBC and N-atom movement mask. Does not apply separate MIC to coordinates.
    config
        Tolerance for energy equality judgment. This is not a threshold for clipping original
        energies or barriers.

    Returns
    -------
    ReactionPathSummary
        Difference in potential energy and Frobenius accumulated distance of moving atomic
        coordinates. Uses only the moving mask to prevent reaction coordinates from increasing
        due to residual motion of fixed atoms.

    Raises
    ------
    Missing/finite energy, shape errors, or missing moving atoms result in a ValueError. The
    workflow must leave the summary as null and preserve the original result in such cases.
    Failure should not be treated as a zero barrier.

    Notes
    -----
    This function can analyze non-converged bands for diagnostic purposes since convergence is
    not guaranteed. The availability of nominal usage must be evaluated in conjunction with
    execution and endpoint states, and TS validation is not within the scope of this function.
    """
    energy = np.asarray(energies_eV, dtype=float)
    positions = np.asarray(positions_A, dtype=float)
    cell = np.asarray(cell_A, dtype=float)
    periodic = np.asarray(pbc)
    mobile = np.asarray(mobility_mask)
    if energy.ndim != 1 or len(energy) < 3 or not np.isfinite(energy).all():
        raise ValueError(
            "energies_eV must contain at least three finite image energies"
        )
    if (
        positions.ndim != 3
        or positions.shape[0] != len(energy)
        or positions.shape[1] < 1
        or positions.shape[2] != 3
        or not np.isfinite(positions).all()
    ):
        raise ValueError("positions_A must be finite with shape (images, atoms, 3)")
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("cell_A must be finite with shape (3, 3)")
    if periodic.shape != (3,) or periodic.dtype.kind != "b":
        raise ValueError("pbc must contain exactly three booleans")
    if (
        mobile.shape != (positions.shape[1],)
        or mobile.dtype.kind != "b"
        or not mobile.any()
    ):
        raise ValueError(
            "mobility_mask must contain one boolean per atom and at least one True"
        )
    if not isinstance(config, ReactionPathConfig):
        raise TypeError("config must be ReactionPathConfig")

    maximum_index = int(np.argmax(energy))
    path_maximum = float(energy[maximum_index])
    tolerance = config.peak_energy_tolerance_eV
    tied_indices = tuple(
        int(index) for index in np.flatnonzero(path_maximum - energy <= tolerance)
    )
    internal_candidates = [
        index for index in tied_indices if 0 < index < len(energy) - 1
    ]
    # tolerance is applied only to states; it does not overwrite small positive real heights
    # with zero.
    has_internal = bool(np.max(energy[1:-1]) - max(energy[0], energy[-1]) > tolerance)
    if not internal_candidates:
        peak_status = "no_internal_maximum_resolved"
    elif len(tied_indices) > 1:
        peak_status = "tied"
    else:
        peak_status = "resolved"
    displacement = np.linalg.norm(np.diff(positions[:, mobile, :], axis=0), axis=(1, 2))
    coordinate = np.concatenate(([0.0], np.cumsum(displacement)))
    relative = energy - energy[0]

    return ReactionPathSummary(
        n_images=len(energy),
        energies_eV=tuple(float(value) for value in energy),
        relative_energies_eV=tuple(float(value) for value in relative),
        cumulative_displacement_A=tuple(float(value) for value in coordinate),
        initial_energy_eV=float(energy[0]),
        final_energy_eV=float(energy[-1]),
        path_max_energy_eV=path_maximum,
        forward_path_height_eV=path_maximum - float(energy[0]),
        reverse_path_height_eV=path_maximum - float(energy[-1]),
        reaction_energy_eV=float(energy[-1]) - float(energy[0]),
        maximum_index=maximum_index,
        maximum_indices=tied_indices,
        has_internal_maximum=has_internal,
        internal_maximum_status=peak_status,
        is_plateau=any(
            right == left + 1 for left, right in zip(tied_indices, tied_indices[1:])
        ),
        peak_energy_tolerance_eV=tolerance,
        mobility_mask=tuple(bool(value) for value in mobile),
        pbc=tuple(bool(value) for value in periodic),
    )
