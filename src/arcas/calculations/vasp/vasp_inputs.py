"""Generates static VASP input files and atom order mappings."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Kpoints

from arcas.calculations.vasp.vasp_config import (
    LengthDensityKpoints,
    ReciprocalDensityKpoints,
    VaspProtocolConfig,
)
from arcas.calculations.vasp.vasp_results import VaspInputRecord
from arcas.config import file_sha256
from arcas.structures.base import AtomicStructure


def _unique_in_order(values: Sequence[str]) -> tuple[str, ...]:
    """Return a unique tuple from a string sequence while preserving the first appearance order."""

    return tuple(dict.fromkeys(values))


def _potcar_variant(symbol: str, protocol: VaspProtocolConfig) -> str:
    """Convert element symbol to POTCAR variant directory name for the protocol.

    minimal profile(oc20) allows bare element names without a table entry, similar to legacy,
    but profile(mp_like) immediately rejects elements not in the list to prevent silent
    calculation using different POTCAR files as in MP.
    """

    variants = protocol.potcar_element_variants
    if protocol.contract.require_potcar_variant_listing and symbol not in variants:
        raise ValueError(
            f"POTCAR profile {protocol.potcar_setup_profile!r} requires an explicit "
            f"element_variants entry for element {symbol!r}"
        )
    return f"{symbol}{variants.get(symbol, '')}"


def _find_potcar_component(potcar_root: Path, variant: str) -> Path:
    """Find the actual component among two POTCAR layout formats, legacy or otherwise."""

    candidates = (
        potcar_root / variant / "POTCAR",
        potcar_root / f"POTCAR.{variant}",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"POTCAR component {variant!r} was not found; tried={tried}"
    )


def _potcar_title(path: Path) -> str:
    """Read a single line of TITEL from the POTCAR component for human inspection."""

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "TITEL" in line.upper():
                return line.strip()
    raise ValueError(f"POTCAR component has no TITEL line: {path}")


def _concatenated_potcar_bytes(component_paths: Sequence[Path]) -> bytes:
    """Ensure newline at component boundary to generate actual POTCAR bytes."""

    chunks: list[bytes] = []
    for path in component_paths:
        data = path.read_bytes()
        chunks.append(data)
        if not data.endswith(b"\n"):
            chunks.append(b"\n")
    return b"".join(chunks)


def build_potcar_snapshot(
    chemical_symbols: Sequence[str],
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
) -> dict[str, Any]:
    """Fix the identity of POTCAR components required for a campaign.

    Parameters
    ----------
    chemical_symbols
        Chemical symbols appearing in the campaign structure. Duplicates and order are allowed.
    protocol
        Immutable VASP setup with POTCAR family and variant mapping.
    potcar_root
        Root directory containing the PBE POTCAR files.

    Behavior
    --------
    Computes the SHA-256 of the element-wise variant, TITEL, and component SHA-256 in that
    order. The original POTCAR file is not returned or included in the bundle.

    Returns
    -------
    Plain dictionary compatible with :func:`write_atomic_yaml`.

    Raises
    ------
    A clear error occurs if the element is missing or if component/TITEL is not present.
    """

    if not isinstance(protocol, VaspProtocolConfig):
        raise TypeError("protocol must be VaspProtocolConfig")
    symbols = _unique_in_order(tuple(str(value) for value in chemical_symbols))
    if not symbols or any(not value for value in symbols):
        raise ValueError("chemical_symbols must contain non-empty element symbols")
    root = Path(potcar_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"POTCAR root is not a directory: {root}")

    components: list[dict[str, str]] = []
    paths: list[Path] = []
    for symbol in symbols:
        variant = _potcar_variant(symbol, protocol)
        path = _find_potcar_component(root, variant)
        paths.append(path)
        components.append(
            {
                "symbol": symbol,
                "variant": variant,
                "title": _potcar_title(path),
                "sha256": file_sha256(path),
            }
        )
    concatenated = _concatenated_potcar_bytes(paths)
    return {
        "schema_version": 1,
        "protocol_id": protocol.protocol_id,
        "potcar_family": protocol.potcar_family,
        "potcar_setup_profile": protocol.potcar_setup_profile,
        "components": components,
        "concatenated_sha256": hashlib.sha256(concatenated).hexdigest(),
    }


def make_right_handed_cell_copy(
    structure: AtomicStructure,
    protocol: VaspProtocolConfig,
) -> tuple[AtomicStructure, tuple[int, int, int]]:
    """Create a right-handed cell copy suitable for VASP comparison.

    Parameters
    ----------
    structure
        Already completed Slab/AdsorbateSlab structures in ARCAS.
    protocol
        VASP setup with a minimum allowable cell volume.

    Behavior
    --------
    Exchanges a/b basis vectors only when the determinant is negative. Keeps Cartesian atomic
    positions, tags, PBC, and atomic order unchanged. Creates one copy and inserts it into both
    SevenNet and VASP to ensure both engines see the same cell representation.

    Returns
    -------
    ``(comparison_structure, basis_permutation)``. If no exchange, ``(0,1,2)``, otherwise
    ``(1,0,2)``.

    Raises
    ------
    Error if the cell volume is less than or equal to the protocol tolerance or if the
    coordinates/cell are not finite.

    Notes
    -----
    This does not perform surface orientation or canonicalization. It only modifies the basis
    representation of the final calculated structure without reevaluating the surface normal or
    tag.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structure must be an ARCAS AtomicStructure")
    if not isinstance(protocol, VaspProtocolConfig):
        raise TypeError("protocol must be VaspProtocolConfig")
    atoms = structure.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    if (
        cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("structure cell and Cartesian positions must be finite")
    determinant = float(np.linalg.det(cell))
    if abs(determinant) < protocol.minimum_abs_cell_volume_A3:
        raise ValueError(
            "absolute cell volume is below VASP input tolerance: "
            f"{abs(determinant):.6g} A^3"
        )
    permutation = (0, 1, 2)
    if determinant < 0:
        permutation = (1, 0, 2)
        atoms.set_cell(cell[list(permutation), :], scale_atoms=False)
    comparison = AtomicStructure(
        atoms,
        structure_id=structure.structure_id,
        metadata=structure.metadata,
    )
    return comparison, permutation


def _format_incar_value(value: Any) -> str:
    """Convert a Python scalar or list to a VASP INCAR representation."""

    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, (tuple, list)):
        return " ".join(_format_incar_value(item) for item in value)
    return str(value)


def _write_incar(
    path: Path, protocol: VaspProtocolConfig, *, incar: Mapping[str, Any] | None = None
) -> None:
    """List only the INCAR tags that actually exist in YAML, in alphabetical order."""

    lines = [
        f"{name} = {_format_incar_value(value)}"
        for name, value in sorted((protocol.incar if incar is None else incar).items())
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _length_density_grid(
    structure: AtomicStructure,
    policy: LengthDensityKpoints,
) -> tuple[int, int, int]:
    """Compute the Monkhorst-Pack grid using the length density formula (OC20 lineage).

    The expression ``k_i = max(minimum_grid, round(density/‖a_i‖∞))`` is identical to the legacy
    OC20 surface formula. The surface uses a fixed z_grid along the vacuum axis z instead of a
    formula, and isotropic applies the same formula to all axes—only the axis treatment policy
    differs, with no new constants introduced.
    """

    cell = np.asarray(structure.to_atoms(copy=False).cell.array, dtype=float)
    formula_axes = 2 if policy.grid_mode == "surface" else 3
    norms = np.max(np.abs(cell[:formula_axes]), axis=1)
    if np.any(norms <= 0):
        raise ValueError("cell vectors require non-zero infinity norm for KPOINTS")
    grids = [
        max(policy.minimum_grid, int(round(policy.density_multiplier / float(norm))))
        for norm in norms
    ]
    if policy.grid_mode == "surface":
        grids.append(int(policy.z_grid))
    return grids[0], grids[1], grids[2]


def _reciprocal_density_kpoints(
    structure: AtomicStructure,
    policy: ReciprocalDensityKpoints,
) -> tuple[tuple[int, int, int], str]:
    """Return a grid and centering using MPRelaxSet rules (MPtrj lineage).

    MPRelaxSet calls ``Kpoints.automatic_density_by_vol(structure, reciprocal_density)``. Due to
    potential minor discrepancies when ARCAS re-implements floor boundaries, odd grid
    transitions, and hexagonal/face-centered lattice detection, it directly invokes the same
    function unchanged.
    """

    pymatgen_structure = AseAtomsAdaptor.get_structure(structure.to_atoms(copy=False))
    kpoints = Kpoints.automatic_density_by_vol(
        pymatgen_structure, policy.reciprocal_density
    )
    grid = tuple(int(value) for value in kpoints.kpts[0])
    if len(grid) != 3 or tuple(float(v) for v in kpoints.kpts_shift) != (0.0, 0.0, 0.0):
        raise RuntimeError("pymatgen returned an unexpected automatic KPOINTS shape")
    centering = (
        "Gamma" if kpoints.style == Kpoints.supported_modes.Gamma else "Monkhorst-Pack"
    )
    return (grid[0], grid[1], grid[2]), centering


def _write_kpoints(
    path: Path,
    structure: AtomicStructure,
    protocol: VaspProtocolConfig,
) -> tuple[tuple[int, int, int], str]:
    """Return a tuple of (grid, centering) using the KPOINTS policy of the protocol."""

    policy = protocol.kpoints
    if isinstance(policy, ReciprocalDensityKpoints):
        grid, centering = _reciprocal_density_kpoints(structure, policy)
    else:
        grid, centering = _length_density_grid(structure, policy), policy.centering
    path.write_text(
        "KPOINTS created by ARCAS\n"
        "0\n"
        f"{centering}\n"
        f"{grid[0]} {grid[1]} {grid[2]}\n"
        "0 0 0\n",
        encoding="utf-8",
    )
    return grid, centering


def _validated_snapshot_components(
    symbols: tuple[str, ...],
    protocol: VaspProtocolConfig,
    potcar_root: Path,
    potcar_snapshot: Mapping[str, Any],
) -> tuple[tuple[Path, ...], tuple[dict[str, str], ...], str]:
    """Verify that the snapshot and current POTCAR tree are identical component by component."""

    if potcar_snapshot.get("schema_version") != 1:
        raise ValueError("unsupported POTCAR snapshot schema_version")
    if potcar_snapshot.get("protocol_id") != protocol.protocol_id:
        raise ValueError("POTCAR snapshot protocol_id does not match VASP protocol")
    raw_components = potcar_snapshot.get("components")
    if not isinstance(raw_components, list):
        raise ValueError("POTCAR snapshot requires components list")
    by_symbol: dict[str, Mapping[str, Any]] = {}
    for raw in raw_components:
        if not isinstance(raw, dict):
            raise ValueError("POTCAR snapshot components must be mappings")
        symbol = str(raw.get("symbol", ""))
        if not symbol or symbol in by_symbol:
            raise ValueError(
                "POTCAR snapshot component symbols must be non-empty and unique"
            )
        by_symbol[symbol] = raw
    missing_symbols = sorted(set(symbols).difference(by_symbol))
    if missing_symbols:
        raise ValueError(f"POTCAR snapshot is missing task elements: {missing_symbols}")

    paths: list[Path] = []
    components: list[dict[str, str]] = []
    for requested_symbol in symbols:
        raw = by_symbol[requested_symbol]
        symbol = str(raw["symbol"])
        variant = _potcar_variant(symbol, protocol)
        if raw.get("variant") != variant:
            raise ValueError(f"POTCAR variant changed for {symbol}")
        path = _find_potcar_component(potcar_root, variant)
        title = _potcar_title(path)
        digest = file_sha256(path)
        if raw.get("title") != title or raw.get("sha256") != digest:
            raise ValueError(f"POTCAR identity changed for {symbol}")
        paths.append(path)
        components.append(
            {"symbol": symbol, "variant": variant, "title": title, "sha256": digest}
        )
    payload = _concatenated_potcar_bytes(paths)
    concatenated_sha256 = hashlib.sha256(payload).hexdigest()
    # The campaign snapshot is the union of all campaign elements. The hash, reconstructed from
    # the POSCAR species order or subset of individual tasks, is recalculated here and stored in
    # the input record.
    snapshot_order = tuple(by_symbol)
    if (
        snapshot_order == symbols
        and potcar_snapshot.get("concatenated_sha256") != concatenated_sha256
    ):
        raise ValueError("concatenated POTCAR hash does not match campaign snapshot")
    return tuple(paths), tuple(components), concatenated_sha256


def write_inputs(
    structure: AtomicStructure,
    output_directory: str | Path,
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    source_to_comparison_cell_basis_permutation: tuple[int, int, int],
    incar: Mapping[str, Any] | None = None,
) -> VaspInputRecord:
    """Generate a single structure's POSCAR/INCAR/KPOINTS/POTCAR files.

    Parameters
    ----------
    structure
        Prepare the ARCAS structure that has already been converted to a right-handed comparison
        cell in the prepare step.
    output_directory
        Pre-created empty task directory. Existing files are not overwritten.
    protocol
        immutable VASP protocol.
    potcar_root, potcar_snapshot
        POTCAR directory and the file identity snapshot recorded during validation.
    source_to_comparison_cell_basis_permutation
        Basis order used when converting from source cell to comparison cell.

    Behavior
    --------
    Reuses common ``AtomicStructure.vasp_atom_order`` and ``write_vasp`` to perform element-wise
    stable sort only for output copies. Reads the POSCAR again to verify consistency of cell,
    atomic indices, and Cartesian coordinates, and returns all hashes and bidirectional atom
    mappings.

    Returns
    -------
    :class:`VaspInputRecord`.

    Raises
    ------
    Aborts the calculation if the directory is not empty or if cell/POTCAR/snapshot/round-trip
    do not match.

    Notes
    -----
    This function does not change the handedness. It only checks for a positive determinant here
    to prevent creating different cells in prepare and worker.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structure must be an ARCAS AtomicStructure")
    if incar is not None:
        if protocol.protocol_type != "oc20-rpbe-d3-neb":
            raise ValueError("dynamic INCAR is reserved for native NEB protocol")
        if any(
            tag not in incar or incar[tag] != value
            for tag, value in protocol.incar.items()
        ):
            raise ValueError("dynamic INCAR cannot change electronic protocol tags")
        allowed = {
            "IMAGES",
            "LCLIMB",
            "ICHAIN",
            "IBRION",
            "POTIM",
            "ISIF",
            "IOPT",
            "SPRING",
            "EDIFFG",
            "NSW",
            "TIMESTEP",
            "MAXMOVE",
            "NCORE",
            "KPAR",
            "NPAR",
        }
        if set(incar) - set(protocol.incar) - allowed:
            raise ValueError("unsupported dynamic native INCAR tags")
    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise FileNotFoundError(f"VASP output directory does not exist: {output}")
    if any(output.iterdir()):
        raise FileExistsError(f"VASP output directory must be empty: {output}")
    if tuple(source_to_comparison_cell_basis_permutation) not in ((0, 1, 2), (1, 0, 2)):
        raise ValueError("unsupported source-to-comparison cell basis permutation")

    atoms = structure.to_atoms(copy=False)
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    determinant = float(np.linalg.det(cell))
    if determinant < protocol.minimum_abs_cell_volume_A3:
        raise ValueError("comparison structure must have a positive right-handed cell")
    if not np.isfinite(cell).all() or not np.isfinite(positions).all():
        raise ValueError("VASP input cell and positions must be finite")

    poscar_to_arcas = tuple(int(index) for index in structure.vasp_atom_order())
    arcas_to_poscar_array = np.empty(len(structure), dtype=int)
    arcas_to_poscar_array[np.asarray(poscar_to_arcas, dtype=int)] = np.arange(
        len(structure)
    )
    arcas_to_poscar = tuple(int(value) for value in arcas_to_poscar_array)
    sorted_atoms = atoms[list(poscar_to_arcas)]
    sorted_symbols = tuple(sorted_atoms.get_chemical_symbols())
    species = _unique_in_order(sorted_symbols)

    root = Path(potcar_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"POTCAR root is not a directory: {root}")
    component_paths, components, expected_potcar_sha256 = (
        _validated_snapshot_components(
            species,
            protocol,
            root,
            potcar_snapshot,
        )
    )

    # The common writer appends .vasp to a name without an extension. It invokes a temporary
    # name, copies a verified writer, and replaces the atomic structure with the VASP standard
    # file name POSCAR.
    temporary_poscar = structure.write_vasp(
        output / "POSCAR.vasp", direct=True, sort=True
    )
    poscar = output / "POSCAR"
    os.replace(temporary_poscar, poscar)
    _write_incar(output / "INCAR", protocol, incar=incar)
    kpoint_grid, kpoint_centering = _write_kpoints(
        output / "KPOINTS", structure, protocol
    )
    # shift is always written as 0 0 0 by the writer, so only the grid needs to be considered,
    # but the contract specifies "a single k-point".
    is_gamma_only = kpoint_grid == (1, 1, 1)
    if is_gamma_only and int(protocol.incar.get("KPAR", 1)) > 1:
        # If only one k-point is used, KPAR>1 merely wastes rank without altering results;
        # silently wastes resources and immediately alerts to a protocol configuration error.
        raise ValueError(
            f"KPOINTS is Gamma-only but INCAR KPAR={protocol.incar['KPAR']} "
            "would idle MPI ranks; use KPAR=1 for this protocol"
        )
    (output / "POTCAR").write_bytes(_concatenated_potcar_bytes(component_paths))

    restored = read(poscar, format="vasp")
    tolerance = protocol.poscar_roundtrip_tolerance_A
    if not np.array_equal(restored.numbers, sorted_atoms.numbers):
        raise RuntimeError("POSCAR atomic numbers changed during round trip")
    if not np.allclose(
        restored.cell.array, sorted_atoms.cell.array, rtol=0.0, atol=tolerance
    ):
        raise RuntimeError("POSCAR cell changed beyond round-trip tolerance")
    if not np.allclose(
        restored.positions, sorted_atoms.positions, rtol=0.0, atol=tolerance
    ):
        raise RuntimeError(
            "POSCAR Cartesian positions changed beyond round-trip tolerance"
        )
    actual_potcar_sha256 = file_sha256(output / "POTCAR")
    if actual_potcar_sha256 != expected_potcar_sha256:
        raise RuntimeError("written POTCAR hash differs from preflight snapshot")

    return VaspInputRecord(
        protocol_id=protocol.protocol_id,
        poscar_to_arcas_atom_index=poscar_to_arcas,
        arcas_to_poscar_atom_index=arcas_to_poscar,
        source_to_comparison_cell_basis_permutation=tuple(
            int(value) for value in source_to_comparison_cell_basis_permutation
        ),
        atomic_numbers_vasp=tuple(int(value) for value in sorted_atoms.numbers),
        chemical_symbols_vasp=sorted_symbols,
        potcar_component_symbols=tuple(item["symbol"] for item in components),
        potcar_component_variants=tuple(item["variant"] for item in components),
        potcar_component_titles=tuple(item["title"] for item in components),
        potcar_component_sha256=tuple(item["sha256"] for item in components),
        kpoint_grid=kpoint_grid,
        kpoint_centering=kpoint_centering,
        is_gamma_only=is_gamma_only,
        poscar_sha256=file_sha256(poscar),
        incar_sha256=file_sha256(output / "INCAR"),
        kpoints_sha256=file_sha256(output / "KPOINTS"),
        potcar_sha256=actual_potcar_sha256,
    )


def write_vasp_single_point_inputs(
    structure: AtomicStructure,
    output_directory: str | Path,
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    source_to_comparison_cell_basis_permutation: tuple[int, int, int],
) -> VaspInputRecord:
    """Preserve static contracts with a common writer entry point.

    Inputs and behavior
    -------------------
    Accepts inputs identical to the existing static call but rejects misuse of the native NEB
    protocol.
    Returns and exceptions
    ----------------------
    Returns a validation error for an input identity record or common writer.
    """
    if protocol.protocol_type == "oc20-rpbe-d3-neb":
        raise ValueError("native NEB protocol requires write_band or write_endpoint")
    return write_inputs(
        structure,
        output_directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=potcar_snapshot,
        source_to_comparison_cell_basis_permutation=source_to_comparison_cell_basis_permutation,
    )
