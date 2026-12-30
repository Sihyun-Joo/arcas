"""NEB pure input layer for verifying identical atomic sets, fixed cell, and explicit
correspondence.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import find_mic

from arcas.calculations.neb.configuration import BandConfig, NEBConfig


def _mic_displacement(positions, reference_positions, *, cell, pbc) -> np.ndarray:
    """Compare atomic equivalence in periodic systems without path changes by performing MIC
    calculations in a single location.

    Parameters
    ----------
    positions, reference_positions: identical (N, 3) Cartesian coordinate arrays. An empty
    atomic set is also allowed. cell, pbc: the (3, 3) cell to compare against and a boolean
    array of length 3 specifying the periodic axes.

    Behavior
    --------
    ASE find_mic compares periodic aliases in non-orthogonal cells by passing the same atomic
    pairwise displacements, without wrapping or modifying the input coordinates, and neglecting
    displacements in non-periodic directions.

    Returns
    -------
    positions - array of minimum-image displaced positions relative to reference_positions.
    Units and shape are identical to the input.

    Raises
    ------
    The coordinate shape/finite, cell shape/finite/accuracy of singular values, and PBC data
    type/length must be valid; otherwise, a ValueError is raised. NumPy errors from inputs that
    cannot be converted to numerical arrays are propagated unchanged.

    Notes
    -----
    This function does not establish physical tolerance or equivalence criteria; the caller must
    first verify atomic correspondence and cell/PBC alignment and apply YAML tolerance values.
    It is not intended for use in converting winding paths or adjacent image tangents in mobile
    paths to shortest paths.
    """
    actual = np.asarray(positions, dtype=float)
    reference = np.asarray(reference_positions, dtype=float)
    lattice = np.asarray(cell, dtype=float)
    periodic = np.asarray(pbc)
    if (
        actual.ndim != 2
        or actual.shape[-1] != 3
        or actual.shape != reference.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("MIC coordinates must be finite matching (N,3) arrays")
    if (
        lattice.shape != (3, 3)
        or not np.isfinite(lattice).all()
        or np.linalg.det(lattice) == 0
    ):
        raise ValueError("MIC cell must be finite nonsingular (3,3)")
    if periodic.dtype != bool or periodic.shape != (3,):
        raise ValueError("MIC PBC must be boolean (3,)")
    delta = actual - reference
    if len(delta) == 0:
        return delta.copy()
    mic, _ = find_mic(delta, lattice, pbc=periodic)
    return np.asarray(mic, dtype=float)


def _canonicalize_fixed_coordinates(atoms, reference, *, mobility_mask, tolerance):
    """Restore only fixed atoms with confirmed equivalence to distinguish wrapping expression
    differences from actual displacements.

    Parameters
    ----------
    atoms, reference: Atom correspondence and cell/PBC validated against a pre-screened
    candidate and reference ASE Atoms. mobility_mask: Boolean mask indicating atomic mobility;
    only atoms with False values are normalized. tolerance: positional tolerance read by the
    user from YAML, applied to each component of MIC displacement.

    Behavior
    --------
    Distinguishes between raw atomic displacements and MIC residuals, aligns only allowed atoms
    to reference coordinates, and returns the normalization rationale to preserve the provenance
    between original and corrected coordinates.

    Returns
    -------
    Dict containing fixed atom indices, raw/MIC displacements, integer lattice corrections,
    Cartesian corrections, and normalization status. Returns an empty array for the same fields
    even if no fixed atoms are present.

    Raises
    ------
    Raises a ValueError if any component of the MIC residual exceeds tolerance. Errors from
    invalid coordinates, cell, or PBC in MIC checking and from inverse matrix calculation are
    forwarded to the caller.

    Notes
    -----
    Modifies atoms' fixed coordinates directly; callers must provide a copy if original
    preservation is required. Mobile coordinates and reference are left unaltered. This function
    does not verify the validity of atom mapping, mask shape, cell equivalence, or tolerance
    itself.
    """
    fixed = ~np.asarray(mobility_mask, dtype=bool)
    original = atoms.positions[fixed].copy()
    reference_positions = reference.positions[fixed]
    raw = original - reference_positions
    residual = _mic_displacement(
        original, reference_positions, cell=reference.cell.array, pbc=reference.pbc
    )
    if residual.size and np.max(np.abs(residual)) > tolerance:
        raise ValueError(
            "fixed atoms differ beyond periodic-equivalent position tolerance"
        )
    correction = np.rint((residual - raw) @ np.linalg.inv(reference.cell.array)).astype(
        int
    )
    atoms.positions[fixed] = reference_positions
    return {
        "atom_indices": np.flatnonzero(fixed).tolist(),
        "raw_displacements_A": raw.tolist(),
        "mic_displacements_A": residual.tolist(),
        "lattice_corrections": correction.tolist(),
        "cartesian_corrections_A": (-raw).tolist(),
        "normalized": bool(np.any(raw)),
    }


def _check_atoms(atoms: Atoms, config: BandConfig | NEBConfig) -> None:
    """Check whether the fixed atom constraints are consistent with the backend's common geometric
    integrity.
    """
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise ValueError("NEB images must be nonempty ase.Atoms")
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise ValueError("NEB coordinates/cell must be finite")
    if np.linalg.matrix_rank(atoms.cell.array, tol=config.cell_tolerance_A) != 3:
        raise ValueError("NEB v1 requires a rank-three fixed cell")
    if "atom_uid" in atoms.arrays:
        uids = atoms.arrays["atom_uid"]
        if uids.ndim != 1 or len(set(uids.tolist())) != len(atoms):
            raise ValueError(
                "canonical atom_uid values must be unique scalar identities"
            )
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("NEB v1 only supports FixAtoms constraints")
    # Only rejects overlap; does not include bond length thresholds per chemical species in the
    # generic core.
    if len(atoms) > 1:
        distance = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distance, np.inf)
        if np.min(distance) <= config.duplicate_tolerance_A:
            raise ValueError("duplicate or periodic-coincident atoms in NEB image")


def _check_sevennet_state(atoms: Atoms) -> None:
    """Condition only the electronic states when not present in SevenNet."""
    for key in ("initial_charges", "initial_magmoms"):
        if key in atoms.arrays and np.any(atoms.arrays[key] != 0):
            raise ValueError(
                f"SevenNet NEB does not condition on {key}; electronic state unsupported"
            )
    for key in (
        "electrode_potential",
        "electrode_potential_V",
        "applied_potential",
        "total_charge",
        "spin_multiplicity",
        "electronic_state",
    ):
        if atoms.info.get(key) is not None:
            raise ValueError(f"electronic-state control {key!r} is unsupported")


def _fixed_indices(atoms: Atoms) -> set[int]:
    return {int(i) for c in atoms.constraints for i in c.get_indices()}


def _matching_identity(atoms: Atoms, reference: Atoms) -> None:
    if not np.array_equal(atoms.numbers, reference.numbers):
        raise ValueError("atom count/order/elements differ")
    if not np.array_equal(atoms.get_tags(), reference.get_tags()):
        raise ValueError("canonical per-atom tags identity differs")
    for key in ("atom_uid", "tags"):
        if key == "atom_uid" and (key in atoms.arrays) != (key in reference.arrays):
            raise ValueError("canonical per-atom atom_uid presence differs")
        if key in atoms.arrays and key in reference.arrays:
            if not np.array_equal(atoms.arrays[key], reference.arrays[key]):
                raise ValueError(f"canonical per-atom {key} identity differs")


def _apply_constraints(atoms: Atoms, mask: np.ndarray) -> None:
    fixed = set(np.flatnonzero(~mask).tolist())
    if atoms.constraints and _fixed_indices(atoms) != fixed:
        raise ValueError(
            "input FixAtoms constraints conflict with declared mobility mask"
        )
    atoms.set_constraint(FixAtoms(mask=~mask))


def endpoint_mobile_displacement(
    initial: Atoms, final: Atoms, *, mobility_mask
) -> dict[str, Any]:
    """Return the energy difference between IS and FS configurations with the same atomic order and
    boolean mobility_mask.

    Function: returns the atom that has undergone the largest displacement from IS to FS
    (minimum image) in a mobile atom system. Why: if the adsorbate in the FS state moves far
    away from the dissociation site and surface migration, the NEB band will be disrupted.
        Because it must be preserved, convergence is significantly reduced. The signal is
        retained as a number during the preparation stage.
    Returns: {"maximum_A": maximum displacement, "atom_index": atom index, "per_atom_A":
    displacement per mobile atom}. Error: ValueError if number of atoms differs or mask is not
    boolean (natoms,). Note: rejection judgment is not performed; threshold comparison and
    warnings are set by the caller (workflow).
    """
    n = len(initial)
    if len(final) != n:
        raise ValueError("IS and FS must contain the same number of atoms")
    mask = np.asarray(mobility_mask)
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError("mobility_mask must be boolean (natoms,)")
    delta = _mic_displacement(
        final.positions, initial.positions, cell=initial.cell.array, pbc=initial.pbc
    )
    norms = np.linalg.norm(delta, axis=1)
    norms[~mask] = 0.0
    index = int(np.argmax(norms))
    return {
        "maximum_A": float(norms[index]),
        "atom_index": index,
        "per_atom_A": {int(i): float(norms[i]) for i in np.flatnonzero(mask)},
    }


def prepare_band(
    initial: Atoms,
    final: Atoms,
    *,
    config: BandConfig,
    mobility_mask,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images: Sequence[Atoms] | None = None,
) -> tuple[list[Atoms], dict[str, Any]]:
    """Return the original endpoints, IS-order mask/mapping, and selected seed.

    Function: Creates a canonical band without altering the caller's structure. Returns: A list
    of independent Atoms images and normalized provenance. Errors: Fails closed on ambiguous
    mappings, moving fixed atoms, or MIC branch conflicts.
    """
    _check_atoms(initial, config)
    _check_atoms(final, config)
    n = len(initial)
    if len(final) != n:
        raise ValueError("IS and FS must contain the same number of atoms")
    raw_mask = np.asarray(mobility_mask)
    if raw_mask.dtype != bool or raw_mask.shape != (n,) or not raw_mask.any():
        raise ValueError("mobility_mask must be boolean (natoms,) with a mobile atom")
    mask = raw_mask.copy()
    mapping = np.arange(n) if atom_mapping is None else np.asarray(atom_mapping)
    if mapping.shape != (n,) or mapping.dtype.kind not in "iu":
        raise ValueError("atom_mapping must be an integer permutation")
    if not np.array_equal(np.sort(mapping), np.arange(n)):
        raise ValueError("atom_mapping must be a bijection")
    first, last = initial.copy(), final[mapping]
    _matching_identity(last, first)
    if not np.array_equal(first.pbc, last.pbc):
        raise ValueError("endpoint PBC values differ")
    if not np.allclose(
        first.cell.array, last.cell.array, rtol=0, atol=config.cell_tolerance_A
    ):
        raise ValueError("endpoint cells differ")
    cell_changed = not np.array_equal(last.cell.array, first.cell.array)
    last.set_cell(first.cell, scale_atoms=False)
    shifts = (
        np.zeros((n, 3), dtype=int)
        if final_image_shifts is None
        else np.asarray(final_image_shifts)
    )
    if shifts.shape != (n, 3) or shifts.dtype.kind not in "iu":
        raise ValueError("final_image_shifts must be integer (natoms,3)")
    if np.any(shifts[:, ~first.pbc]):
        raise ValueError("nonperiodic axes cannot have image shifts")
    if config.periodic_policy == "per_atom_mic" and np.any(shifts):
        raise ValueError("explicit shifts cannot be combined with per_atom_mic")
    last.positions += shifts @ first.cell.array
    for atoms in (first, last):
        _apply_constraints(atoms, mask)
    # The wrap of the fixed layer is not a mobile path. The explicit winding of mobile atoms is
    # not affected.
    fixed_normalization = _canonicalize_fixed_coordinates(
        last, first, mobility_mask=mask, tolerance=config.position_tolerance_A
    )
    if config.periodic_policy == "per_atom_mic":
        delta, _ = find_mic(last.positions - first.positions, first.cell, first.pbc)
        last.positions[:] = first.positions + delta
    if initial_images is None:
        images = [first.copy() for _ in range(config.n_images_total)]
        for k, image in enumerate(images):
            image.positions[:] = first.positions + k / (len(images) - 1) * (
                last.positions - first.positions
            )
        images[0], images[-1] = first.copy(), last.copy()
    else:
        if len(initial_images) != config.n_images_total:
            raise ValueError(
                "seed must contain exactly n_images_total including endpoints"
            )
        images = [a.copy() for a in initial_images]
        for image in images:
            _check_atoms(image, config)
            _matching_identity(image, first)
            _apply_constraints(image, mask)
        for image, endpoint in ((images[0], first), (images[-1], last)):
            if not np.allclose(
                image.positions,
                endpoint.positions,
                rtol=0,
                atol=config.position_tolerance_A,
            ):
                raise ValueError("seed endpoints do not match prepared endpoints")
        images[0], images[-1] = first.copy(), last.copy()
    metadata = {
        "atom_mapping": mapping.tolist(),
        "inverse_atom_mapping": np.argsort(mapping).tolist(),
        "final_image_shifts": shifts.tolist(),
        "periodic_policy": config.periodic_policy,
        "cell_normalized": cell_changed,
        "fixed_coordinates_normalized": fixed_normalization["normalized"],
        "fixed_coordinate_normalization": fixed_normalization,
        "seed_supplied": initial_images is not None,
        "electronic_state_conditioning": "backend_owned",
        "mapping_policy": "index_identity"
        if atom_mapping is None
        else "explicit_permutation",
    }
    validate_band(
        images, reference=first, final_reference=last, mobility_mask=mask, config=config
    )
    return images, metadata


def prepare_neb_inputs(
    initial: Atoms,
    final: Atoms,
    *,
    config: NEBConfig,
    mobility_mask,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images: Sequence[Atoms] | None = None,
) -> tuple[list[Atoms], dict[str, Any]]:
    """Maintain the electron state constraints and return format of the existing SevenNet input API.

    Function: Separates common geometry and backend support scope while ensuring existing users
    undergo the same validation.
    """
    for atoms in (initial, final, *(initial_images or ())):
        _check_atoms(atoms, config)
        _check_sevennet_state(atoms)
    images, metadata = prepare_band(
        initial,
        final,
        config=BandConfig.from_neb(config),
        mobility_mask=mobility_mask,
        atom_mapping=atom_mapping,
        final_image_shifts=final_image_shifts,
        initial_images=initial_images,
    )
    metadata["electronic_state_conditioning"] = "not_supported"
    return images, metadata


def validate_band(
    images,
    *,
    reference: Atoms,
    final_reference: Atoms,
    mobility_mask,
    config: BandConfig | NEBConfig,
) -> None:
    """Verify that the invariant conditions at each evaluation and the adjacent image's MIC branch are
    satisfied.

    Abort if ASE tangent explicitly unwrapped path is interpreted as a shorter branch by another
    branch; also checks branch changes within optimizer, so final seed is not just finely
    initialized.
    """
    if len(images) != config.n_images_total:
        raise ValueError("band image count changed")
    mask = np.asarray(mobility_mask, dtype=bool)
    for image in images:
        _check_atoms(image, config)
        _matching_identity(image, reference)
        if not np.array_equal(image.pbc, reference.pbc):
            raise ValueError("band PBC changed")
        if not np.allclose(
            image.cell.array, reference.cell.array, rtol=0, atol=config.cell_tolerance_A
        ):
            raise ValueError("band cell changed")
        if _fixed_indices(image) != set(np.flatnonzero(~mask).tolist()):
            raise ValueError("band constraints changed")
        if not np.allclose(
            image.positions[~mask],
            reference.positions[~mask],
            rtol=0,
            atol=config.position_tolerance_A,
        ):
            raise ValueError("fixed coordinates changed within band")
    for image, endpoint in ((images[0], reference), (images[-1], final_reference)):
        if not np.allclose(
            image.positions,
            endpoint.positions,
            rtol=0,
            atol=config.position_tolerance_A,
        ):
            raise ValueError("NEB endpoint coordinates changed")
    for left, right in zip(images[:-1], images[1:]):
        delta = right.positions - left.positions
        if np.linalg.norm(delta[mask]) <= config.position_tolerance_A:
            raise ValueError("degenerate adjacent images; supply a nondegenerate seed")
        mic, _ = find_mic(delta, reference.cell, reference.pbc)
        if not np.allclose(mic, delta, rtol=0, atol=config.periodic_branch_tolerance_A):
            raise ValueError(
                "periodic tangent branch ambiguous; provide a denser unwrapped seed"
            )


def physics_signature(
    images, *, config: NEBConfig, mobility_mask, provenance=None, input_metadata=None
) -> str:
    """Compute the NEB full contract checksum. It does not perform reverse-direction import of storage.

    Output spacing and runtime batch are not physical paths and are excluded. The original seed
    is hashed, and checkpoint-moved coordinates are not treated as new inputs.
    """
    cfg = config.to_dict()
    cfg.pop("trajectory_interval_steps")
    cfg.pop("checkpoint_interval_steps")
    cfg.pop("source_path")
    cfg.pop("source_sha256")
    identities = []
    for image in images:
        identities.append(
            {
                "arrays": {
                    name: {
                        "dtype": str(arr.dtype),
                        "shape": arr.shape,
                        "values": arr.tolist(),
                    }
                    for name, arr in sorted(image.arrays.items())
                },
                "cell": image.cell.array.tolist(),
                "pbc": image.pbc.tolist(),
                "fixed_indices": sorted(_fixed_indices(image)),
            }
        )
    provenance = {} if provenance is None else dict(provenance)
    value = {
        "images": identities,
        "config": cfg,
        "mobility_mask": np.asarray(mobility_mask, bool).tolist(),
        "physics": provenance.get("physics", provenance),
        "input_metadata": dict(input_metadata or {}),
    }
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _endpoint_fmax(raw_forces, mobility_mask):
    """Share the raw mobile-force definition of the endpoint between the numerical engine and the
    workflow.

    Parameters
    ----------
    raw_forces: (number of structures, number of atoms, 3) array of raw physical forces in eV/Å.
    mobility_mask: boolean array of length number of atoms. At least one atom must be True.

    Behavior
    --------
    Computes the norm of the force vector for each moving atom and returns only the maximum
    value per structure. This is a common computation to exclude fixed atom raw forces from
    endpoint convergence residuals.

    Returns
    -------
    Array of the number of structural configurations containing the maximum atomic displacement
    forces. The input force is not modified.

    Raises
    ------
    Raises a ValueError if the force shape/finite, mask data type, length, or condition for
    moving atoms is incorrect. Also propagates native NumPy errors for inputs that cannot be
    converted to numeric arrays.

    Notes
    -----
    The tolerance and acceptance criteria are determined by the caller from the settings. This
    function does not verify whether the passed force is a genuine raw physical force, so spring
    or projected NEB forces must not be substituted.
    """
    forces = np.asarray(raw_forces, dtype=float)
    mask = np.asarray(mobility_mask)
    if (
        forces.ndim != 3
        or forces.shape[-1] != 3
        or mask.dtype != bool
        or mask.shape != (forces.shape[1],)
        or not mask.any()
        or not np.isfinite(forces).all()
    ):
        raise ValueError("invalid raw endpoint forces or mobility mask")
    return np.linalg.norm(forces[:, mask], axis=-1).max(axis=1)


def _validate_retry_candidate(atoms, reference, *, mobility_mask, config):
    """Preserve the original atomic and fixed-layer agreement of the new geometry candidate and ensure
    that retries do not transition to a different cell.

    Parameters
    ----------
    atoms, reference: ASE Atoms candidates and reference prepared in original atomic order.
    mobility_mask: boolean array of length equal to the number of atoms indicating whether at
    least one mobile atom is present. config: existing BandConfig or NEBConfig with cell,
    position, and overlap tolerance specifications.

    Behavior
    --------
    Verifies candidate finite geometry, atomic identity, cell/PBC, and fixed conditions along
    with mask; periodic aliases of identical fixed atoms are delegated to the existing
    normalization function, and actual fixed-layer movements are disallowed.

    Returns
    -------
    Dictionary containing the basis for raw/MIC displacements and lattice corrections generated
    by the fixed-coordinate normalization function.

    Raises
    ------
    Raises a ValueError if atomic/UID/tags, cell/PBC, constraint/mask, or fixed atomic positions
    differ from the contract. Adds a retry candidate context to fixed coordinate errors.

    Notes
    -----
    Modifies the candidate's constraints and fixed coordinates directly, so the original is
    preserved by the caller. It does not reconfigure mobile coordinates or automatically remap
    atoms. This function is not responsible for electronic state conditioning, reaction-specific
    chemical identity, relaxation, or NEB convergence criteria.
    """
    _check_atoms(atoms, config)
    _matching_identity(atoms, reference)
    if not np.array_equal(atoms.pbc, reference.pbc):
        raise ValueError("retry candidate PBC changed")
    if not np.allclose(
        atoms.cell.array, reference.cell.array, rtol=0, atol=config.cell_tolerance_A
    ):
        raise ValueError("retry candidate cell changed")
    mask = np.asarray(mobility_mask)
    if mask.dtype != bool or mask.shape != (len(atoms),) or not mask.any():
        raise ValueError(
            "retry mobility_mask must be boolean (natoms,) with a mobile atom"
        )
    _apply_constraints(atoms, mask)
    try:
        return _canonicalize_fixed_coordinates(
            atoms, reference, mobility_mask=mask, tolerance=config.position_tolerance_A
        )
    except ValueError as error:
        raise ValueError("retry candidate moved fixed atoms: " + str(error)) from error
