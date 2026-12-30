"""Creates one reproducible arrangement structure from one site coordinate and one adsorbate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import PlacementConfig
from arcas.adsorption.collision import solve_scaled_normal
from arcas.adsorption.sites import Site
from arcas.structures import Slab


@dataclass(frozen=True, slots=True)
class PlacementProvenance:
    """A complete record needed to randomly regenerate a single adsorbate configuration.

    The new ``random_delaunay`` and ``heuristic`` placements both place the selected binding
    atom onto a site similarly to ``random_site_heuristic_placement`` in production legacy. The
    COM anchor from the initial ARCAS test manifest is read only for provenance reconstruction.

    ``tilt_target_unit_vector`` is a Cartesian unit vector indicating the direction in which the
    surface normal is rotated after the first z-rotation, serving as a clearer alternative to
    the ambiguous legacy ``tilt_rotvec``.
    """

    mode: str
    site_type: str
    site_xyz: tuple[float, float, float]
    binding_idx: int | None
    placement_anchor: str
    z_rotation_deg: float
    tilt_target_unit_vector: tuple[float, float, float]
    interstitial_gap_A: float
    scaled_normal_A: float
    unit_normal: tuple[float, float, float]
    normal_was_flipped: bool
    had_no_candidate_pairs: bool
    base_seed: int
    configuration_seed: int

    def __post_init__(self) -> None:
        """Validate the combination of mode and anchor as well as the validity of all vectors."""

        if self.mode == "random_delaunay":
            valid_binding = (
                self.binding_idx is not None and self.placement_anchor == "binding_atom"
            )
            legacy_arcas_com = (
                self.binding_idx is None and self.placement_anchor == "center_of_mass"
            )
            if not (valid_binding or legacy_arcas_com):
                raise ValueError(
                    "random_delaunay provenance requires a binding-atom anchor; "
                    "center_of_mass is accepted only for existing ARCAS manifests"
                )
        elif self.mode == "heuristic":
            if self.binding_idx is None or self.placement_anchor != "binding_atom":
                raise ValueError(
                    "heuristic provenance requires an integer binding_idx and "
                    "placement_anchor='binding_atom'"
                )
        else:
            raise ValueError(f"unknown placement mode: {self.mode!r}")
        for seed_name in ("base_seed", "configuration_seed"):
            seed = getattr(self, seed_name)
            if not isinstance(seed, (int, np.integer)) or int(seed) < 0:
                raise ValueError(f"{seed_name} must be a non-negative integer")
        if self.interstitial_gap_A < 0.0 or self.scaled_normal_A < 0.0:
            raise ValueError("placement distances cannot be negative")
        for name, vector in (
            ("site_xyz", self.site_xyz),
            ("tilt_target_unit_vector", self.tilt_target_unit_vector),
            ("unit_normal", self.unit_normal),
        ):
            values = np.asarray(vector, dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must contain three finite values")
            object.__setattr__(self, name, tuple(float(value) for value in values))
        object.__setattr__(self, "base_seed", int(self.base_seed))
        object.__setattr__(self, "configuration_seed", int(self.configuration_seed))
        if self.binding_idx is not None:
            object.__setattr__(self, "binding_idx", int(self.binding_idx))

    def to_dict(self) -> dict[str, Any]:
        """Return a Python built-in dictionary suitable for storing in DB/JSON metadata."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PlacementProvenance":
        """Reconstruct a provenance from a plain dictionary read from a Parquet row."""

        return cls(**values)


@dataclass(frozen=True, slots=True)
class _RotationParameters:
    """Sampled rotation and anchor selection shared by placement and rebuild."""

    binding_idx: int | None
    placement_anchor: str
    z_rotation_deg: float
    tilt_target_unit_vector: tuple[float, float, float]


def _surface_unit_normal(
    slab_atoms: Atoms,
    config: PlacementConfig,
) -> tuple[np.ndarray, bool]:
    """Return the cross product a×b normalized such that the normal points in the vacuum direction
    (+Cartesian z).
    """

    normal = np.cross(slab_atoms.cell.array[0], slab_atoms.cell.array[1])
    magnitude = float(np.linalg.norm(normal))
    if magnitude <= config.normal_magnitude_tolerance_A2:
        raise ValueError("slab a and b vectors cannot define a surface normal")
    unit_normal = normal / magnitude
    was_flipped = bool(unit_normal[2] < 0.0)
    if was_flipped:
        unit_normal = -unit_normal
    return unit_normal, was_flipped


def _orthonormal_basis_around(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute two orthogonal unit vectors normal to the lattice plane."""

    # Projects the plane onto the Cartesian axis least parallel to it. For an ARCAS slab with
    # normal = +z, this results in first = +x, second = +y, preserving exactly the same
    # coordinate convention as the legacy (cos(phi), sin(phi), z) sampling.
    reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
    first = reference - float(np.dot(reference, normal)) * normal
    first /= float(np.linalg.norm(first))
    second = np.cross(normal, first)
    second /= float(np.linalg.norm(second))
    return first, second


def _target_direction(
    normal: np.ndarray,
    z_component: float,
    phi_rad: float,
) -> np.ndarray:
    """Convert normal reference spherical coordinates ``(z_component, phi)`` to Cartesian unit vectors."""

    first, second = _orthonormal_basis_around(normal)
    radial = float(np.sqrt(max(0.0, 1.0 - z_component * z_component)))
    target = (
        z_component * normal
        + radial * np.cos(phi_rad) * first
        + radial * np.sin(phi_rad) * second
    )
    return target / float(np.linalg.norm(target))


def _sample_rotation(
    adsorbate: Adsorbate,
    site: Site,
    rng: np.random.Generator,
    unit_normal: np.ndarray,
    config: PlacementConfig,
) -> _RotationParameters:
    """Sample anchor and rotation angles according to the mode; the structure is not yet relaxed."""

    if site.mode in {"random_delaunay", "heuristic"}:
        binding_idx = int(rng.choice(np.asarray(adsorbate.binding_indices, dtype=int)))
        anchor = "binding_atom"
    else:
        raise ValueError(f"unsupported placement mode: {site.mode!r}")

    # A monatomic adsorbate has no rotational degrees of freedom. Skip the rotation without
    # drawing a random number.
    if len(adsorbate) == 1:
        return _RotationParameters(
            binding_idx=binding_idx,
            placement_anchor=anchor,
            z_rotation_deg=0.0,
            tilt_target_unit_vector=tuple(float(value) for value in unit_normal),
        )

    z_rotation_deg = float(rng.uniform(0.0, 360.0))
    # The heuristic and random_site_heuristic_placement in production legacy used the same
    # binding-atom/20-degree cone rotation; random site exploration uses Delaunay triangulation
    # and is not a fully 3D random placement.
    cone_radians = float(np.deg2rad(config.heuristic_tilt_cone_deg))
    z_component = float(rng.uniform(np.cos(cone_radians), 1.0))
    phi_rad = float(rng.uniform(0.0, 2.0 * np.pi))
    target = _target_direction(unit_normal, z_component, phi_rad)
    return _RotationParameters(
        binding_idx=binding_idx,
        placement_anchor=anchor,
        z_rotation_deg=z_rotation_deg,
        tilt_target_unit_vector=tuple(float(value) for value in target),
    )


def _rotate_adsorbate(
    adsorbate: Adsorbate,
    rotation: _RotationParameters,
    unit_normal: np.ndarray,
) -> Atoms:
    """Rotate an adsorbate copy using only recorded numbers."""

    atoms = adsorbate.to_atoms()
    if len(atoms) == 1:
        return atoms
    if rotation.placement_anchor == "center_of_mass":
        center = atoms.get_center_of_mass()
    else:
        assert rotation.binding_idx is not None
        center = atoms.positions[rotation.binding_idx].copy()
    atoms.rotate(rotation.z_rotation_deg, unit_normal, center=center)
    atoms.rotate(
        a=unit_normal,
        v=np.asarray(rotation.tilt_target_unit_vector, dtype=float),
        center=center,
    )
    return atoms


def _translate_anchor_to_site(
    atoms: Atoms,
    rotation: _RotationParameters,
    site_xyz: np.ndarray,
) -> None:
    """Translate the center of mass or binding atom of a rotated structure parallelly to a site."""

    if rotation.placement_anchor == "center_of_mass":
        anchor_position = atoms.get_center_of_mass()
    else:
        assert rotation.binding_idx is not None
        anchor_position = atoms.positions[rotation.binding_idx]
    atoms.translate(site_xyz - anchor_position)


def _combine(
    slab: Slab,
    adsorbate: Adsorbate,
    placed_adsorbate: Atoms,
    provenance: PlacementProvenance,
    config: PlacementConfig,
) -> AdsorbateSlab:
    """Preserve the parent tag/cell and attach an adsorbate tag=2 using legacy PBC."""

    slab_atoms = slab.to_atoms()
    combined = slab_atoms + placed_adsorbate
    combined.set_cell(slab_atoms.cell, scale_atoms=False)
    # Completed AdsorbateSlab is set to disable z PBC similarly to legacy calculation inputs;
    # the parent clean slab's PBC and the input object itself are not modified.
    combined.set_pbc((True, True, False))
    combined.set_tags(
        np.concatenate(
            [slab_atoms.get_tags(), np.full(len(placed_adsorbate), 2, dtype=int)]
        )
    )
    return AdsorbateSlab(
        combined,
        parent_slab=slab,
        adsorbate=adsorbate,
        provenance=provenance,
        placement_config=config,
    )


def place_adsorbate(
    slab: Slab,
    adsorbate: Adsorbate,
    site: Site,
    rng: np.random.Generator,
    *,
    base_seed: int,
    configuration_seed: int | None = None,
    config: PlacementConfig | None = None,
) -> AdsorbateSlab:
    """Create a single adsorbate at one site on a slab.

    Parameters
    ----------
    slab, adsorbate, site
        Parent ARCAS object classes. This function modifies no input.
    rng
        A generator created by the caller using ``numpy.random.default_rng(seed)``; used only
        for rotation and binding atom selection, and not for the global ``np.random``.
    base_seed
        The seed for the start of the entire sampling process.
    configuration_seed
        The child seed of the current configuration's ``rng``. When only a single structure is
        generated, it is omitted and recorded as the same value as ``base_seed``.
    config
        Immutable placement settings read at startup.

    Behavior
    --------
    Rotate according to mode, align with site anchor, then move in the vacuum direction by the
    fsolve collision-avoidance distance, keeping parent tag 0/1 unchanged and assigning tag 2 to
    the adsorbate.

    Returns
    -------
    A single :class:`AdsorbateSlab` with provenance and parent reference.
    """

    if not isinstance(slab, Slab):
        raise TypeError("slab must be arcas.structures.Slab")
    if not isinstance(adsorbate, Adsorbate):
        raise TypeError("adsorbate must be arcas.adsorption.Adsorbate")
    if not isinstance(site, Site):
        raise TypeError("site must be arcas.adsorption.sites.Site")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")
    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError("base_seed must be a non-negative integer")
    if configuration_seed is None:
        configuration_seed = int(base_seed)
    if (
        not isinstance(configuration_seed, (int, np.integer))
        or int(configuration_seed) < 0
    ):
        raise ValueError("configuration_seed must be a non-negative integer")

    cfg = config or PlacementConfig.from_yaml()
    slab_atoms = slab.to_atoms(copy=False)
    unit_normal, normal_was_flipped = _surface_unit_normal(slab_atoms, cfg)
    rotation = _sample_rotation(adsorbate, site, rng, unit_normal, cfg)
    placed = _rotate_adsorbate(adsorbate, rotation, unit_normal)
    site_xyz = np.asarray(site.xyz, dtype=float)
    _translate_anchor_to_site(placed, rotation, site_xyz)

    collision = solve_scaled_normal(
        placed,
        slab_atoms,
        site_xyz,
        unit_normal,
        config=cfg,
    )
    placed.translate(collision.scaled_normal_A * unit_normal)

    provenance = PlacementProvenance(
        mode=site.mode,
        site_type=site.site_type,
        site_xyz=site.xyz,
        binding_idx=rotation.binding_idx,
        placement_anchor=rotation.placement_anchor,
        z_rotation_deg=rotation.z_rotation_deg,
        tilt_target_unit_vector=rotation.tilt_target_unit_vector,
        interstitial_gap_A=cfg.interstitial_gap_A,
        scaled_normal_A=collision.scaled_normal_A,
        unit_normal=tuple(float(value) for value in unit_normal),
        normal_was_flipped=normal_was_flipped,
        had_no_candidate_pairs=collision.had_no_candidate_pairs,
        base_seed=int(base_seed),
        configuration_seed=int(configuration_seed),
    )
    return _combine(slab, adsorbate, placed, provenance, cfg)


def rebuild_from_provenance(
    slab: Slab,
    adsorbate: Adsorbate,
    provenance: PlacementProvenance,
    *,
    config: PlacementConfig | None = None,
) -> AdsorbateSlab:
    """Reconstruct a deterministic AdsorbateSlab configuration from stored provenance data without
    randomness.

    The input is the original parent slab, adsorbate, and :class:`PlacementProvenance`. The
    recorded rotation angle, target vector, and ``scaled_normal_A`` are applied unchanged, and
    the collision solver is not re-called. The output is a structure with exactly the same
    original configuration and coordinates.
    """

    if not isinstance(provenance, PlacementProvenance):
        raise TypeError("provenance must be PlacementProvenance")
    cfg = config or PlacementConfig.from_yaml()
    unit_normal = np.asarray(provenance.unit_normal, dtype=float)
    rotation = _RotationParameters(
        binding_idx=provenance.binding_idx,
        placement_anchor=provenance.placement_anchor,
        z_rotation_deg=provenance.z_rotation_deg,
        tilt_target_unit_vector=provenance.tilt_target_unit_vector,
    )
    placed = _rotate_adsorbate(adsorbate, rotation, unit_normal)
    _translate_anchor_to_site(placed, rotation, np.asarray(provenance.site_xyz))
    placed.translate(provenance.scaled_normal_A * unit_normal)
    return _combine(slab, adsorbate, placed, provenance, cfg)
