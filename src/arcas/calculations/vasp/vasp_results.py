"""Immutable record crossing the VASP module boundary."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VaspInputRecord:
    """Actual input used and atom order recovery information for a task.

    Inputs and behavior
    -------------------
    Preserves POSCAR orientation, comparison cell basis exchange, hash of four input files,
    POTCAR component identity and actual KPOINTS usage (grid, centering, Γ-only status); this is
    a passive transfer record and does not perform any computation or retain knowledge of the
    execution environment (e.g., which VASP executable was used).

    Returns
    -------
    An immutable object that ensures workers and storage use the same field name.
    """

    protocol_id: str
    poscar_to_arcas_atom_index: tuple[int, ...]
    arcas_to_poscar_atom_index: tuple[int, ...]
    source_to_comparison_cell_basis_permutation: tuple[int, int, int]
    atomic_numbers_vasp: tuple[int, ...]
    chemical_symbols_vasp: tuple[str, ...]
    potcar_component_symbols: tuple[str, ...]
    potcar_component_variants: tuple[str, ...]
    potcar_component_titles: tuple[str, ...]
    potcar_component_sha256: tuple[str, ...]
    # Actual values of the automatically generated KPOINTS for a given structure. The MPtrj rule
    # causes the grid to vary with cell size, so it is recorded as a task-level fact rather than
    # a protocol.
    kpoint_grid: tuple[int, int, int]
    kpoint_centering: str
    # Only the Γ point (1×1×1, shift 0) is True. This is the only justification for selecting
    # the real-space wavefunction executable (vasp_gam), and 3×3×3 Gamma-centered is not Γ-only.
    is_gamma_only: bool
    poscar_sha256: str
    incar_sha256: str
    kpoints_sha256: str
    potcar_sha256: str


@dataclass(frozen=True, slots=True)
class VaspProcessResult:
    """VASP subprocess execution result.

    Instead of storing queue state, it only holds the process exit code, elapsed time, and
    locations of stdout/stderr.
    """

    return_code: int
    started_at_utc: str
    finished_at_utc: str
    walltime_s: float
    stdout_path: str
    stderr_path: str


@dataclass(frozen=True, slots=True)
class VaspSinglePointResult:
    """Static VASP physics results read from OSZICAR/OUTCAR.

    The reference energy is ``e0_energy_eV`` and ``free_energy_eV`` (OSZICAR F) is preserved
    separately for audit purposes. Forces are currently in POSCAR order and are reordered to
    ARCAS order by the worker via explicit permutation.
    """

    e0_energy_eV: float
    free_energy_eV: float
    e0_minus_free_energy_eV: float
    forces_poscar_order_eV_A: tuple[tuple[float, float, float], ...]
    electronic_step_count: int
    electronic_converged: bool
    normal_termination: bool
    vasp_version: str
    outcar_maximum_memory_kB: float | None
    vasp_mpi_rank0_memory_kB: float | None


@dataclass(frozen=True, slots=True)
class IonicFrame:
    """A class that bundles ionic evaluation E/F/coordinates and SCF criteria.

    Inputs, behavior and results
    ----------------------------
    force_source prevents misinterpretation of raw, unverified NEB TOTAL-FORCE. It retains only
    the coordinates and forces read from a single OUTCAR evaluation, without mixing in CONTCAR
    data.
    """

    step: int
    free_energy_eV: float
    e0_energy_eV: float
    positions: tuple[tuple[float, float, float], ...]
    forces: tuple[tuple[float, float, float], ...]
    electronic_converged: bool
    force_source: str
    outcar_sha256: str
    cell: tuple[tuple[float, float, float], ...] | None = None
    native_positions: tuple[tuple[float, float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class VaspDosData:
    """DOS atomic data read from VASP output. Physical interpretation (Fermi level alignment,
    summation) is not performed.

    Attributes
    ----------
    energies_eV
        VASP absolute energy lattice (n,): values without subtracting the Fermi level.
    total_dos
        Total DOS (states/eV) for (spin, n). If ISPIN=1, the spin axis length is 1.
    projected_dos
        Atomic, spin, orbital, and n-specific DOS or None (if LORBIT is not used).
    orbital_labels
        ``projected_dos`` The orbital axis name. If LORBIT=11, it is s, py, pz, px, dxy, …
        (pymatgen notation).
    symbols
        Element symbols in atomic order (same order as POSCAR).
    fermi_eV
        The Fermi level reported by this calculation (in eV).
    source_files
        File path → SHA-256.
    """

    energies_eV: object
    total_dos: object
    projected_dos: object | None
    orbital_labels: tuple[str, ...]
    symbols: tuple[str, ...]
    fermi_eV: float
    source_files: dict[str, str]


@dataclass(frozen=True, slots=True)
class VaspBandData:
    """Band eigenvalues atomic data read from VASP output. Fermi level and gap calculation is not
    performed.

    Attributes
    ----------
    kpoints_frac
        (k, 3) reciprocal lattice fractional coordinates.
    reciprocal_lattice
        (3, 3) reciprocal lattice vector row (including 2π, Å⁻¹).
    eigenvalues_eV
        Absolute eigenvalues of (spin, k, band).
    labels
        List of (index, name) pairs. Names of high-symmetry points in line-mode KPOINTS.
    fermi_eV
        This calculation reports the Fermi level; the non-SCF band calculation value is
        inaccurate and thus the SCF calculation value is used for alignment.
    source_files
        File path → SHA-256.
    """

    kpoints_frac: object
    reciprocal_lattice: object
    eigenvalues_eV: object
    labels: tuple[tuple[int, str], ...]
    fermi_eV: float
    source_files: dict[str, str]


@dataclass(frozen=True, slots=True)
class BaderData:
    """Atomic values from the Bader program's ``ACF.dat`` file. Physical interpretation (pure charge)
    is not performed.

    Attributes
    ----------
    electron_counts
        (atom,) Number of electrons within the Bader domain (``CHARGE`` column). Not a pure
        charge.
    atomic_volumes
        (atom,) Volume of the Bader domain. Units are as output by the Bader program.
    minimum_distances
        Minimum distance from the atom to the domain boundary. Units are as output.
    total_electrons
        The number of electrons in the line (None if not present).
    source_files
        File path → SHA-256.
    """

    electron_counts: object
    atomic_volumes: object
    minimum_distances: object
    total_electrons: float | None
    source_files: dict[str, str]


@dataclass(frozen=True, slots=True)
class VaspVolumetricData:
    """3D lattice values from CHGCAR-like files.

    Attributes
    ----------
    density
        (nx, ny, nz) electron density (e/Å³). This is the value of ρ × V_cell divided by the
        cell volume from the VASP file.
    cell_A
        (3, 3) lattice vector rows (Å).
    symbols, positions_A
        Atomic element and orthogonal coordinates (Å).
    source_files
        File path → SHA-256.
    """

    density: object
    cell_A: object
    symbols: tuple[str, ...]
    positions_A: object
    source_files: dict[str, str]
