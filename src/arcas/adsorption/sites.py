"""Finds Cartesian site coordinates on a slab without placing an adsorbate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from ase import Atoms
from ase.geometry import wrap_positions

from arcas.adsorption.adsorption_config import SiteConfig
from arcas.structures import Slab


@dataclass(frozen=True, slots=True)
class Site:
    """An adsorption coordinate and its search provenance.

    Fields
    ------
    xyz
        Cartesian ``(x, y, z)`` coordinates in Å units.
    mode
        Either "heuristic" or "random_delaunay".
    site_type
        If heuristic, one of ``ontop``, ``bridge``, or ``hollow``; if random Delaunay, then
        ``random``.
    """

    xyz: tuple[float, float, float]
    mode: str
    site_type: str

    def __post_init__(self) -> None:
        """Check field combinations and coordinates at generation time."""

        if (
            len(self.xyz) != 3
            or not np.isfinite(np.asarray(self.xyz, dtype=float)).all()
        ):
            raise ValueError("Site.xyz must contain three finite Cartesian coordinates")
        object.__setattr__(self, "xyz", tuple(float(value) for value in self.xyz))
        allowed = {
            "heuristic": {"ontop", "bridge", "hollow"},
            "random_delaunay": {"random"},
        }
        if self.mode not in allowed:
            raise ValueError(f"unknown site mode: {self.mode!r}")
        if self.site_type not in allowed[self.mode]:
            raise ValueError(
                f"site_type {self.site_type!r} is invalid for mode {self.mode!r}"
            )


def _slab_atoms_with_surface(slab: Slab) -> Atoms:
    """Return a copy of the ASE object with tag=1 if it is an ARCAS slab."""

    if not isinstance(slab, Slab):
        raise TypeError(
            f"slab must be arcas.structures.Slab, got {type(slab).__name__}"
        )
    atoms = slab.to_atoms()
    if not np.any(atoms.get_tags() == 1):
        raise ValueError("site search requires at least one surface atom with tag=1")
    return atoms


def _sorted_coordinates(points: list[np.ndarray]) -> np.ndarray:
    """Return a sorted array of x/y/z coordinates in lexicographic order."""

    if not points:
        return np.empty((0, 3), dtype=float)
    coordinates = np.asarray(points, dtype=float).reshape((-1, 3))
    order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0]))
    return coordinates[order]


def _verify_heuristic_union(
    categorized: list[np.ndarray],
    all_sites: list[np.ndarray],
    *,
    tolerance_A: float,
) -> None:
    """Check whether a multiset of coordinates for three site types is equivalent to pymatgen's
    ``all``.
    """

    expected = _sorted_coordinates(all_sites)
    actual = _sorted_coordinates(categorized)
    if expected.shape != actual.shape or not np.allclose(
        expected,
        actual,
        rtol=0.0,
        atol=tolerance_A,
    ):
        raise RuntimeError(
            "pymatgen adsorption-site output changed: ontop/bridge/hollow union "
            "does not match found['all']"
        )


def find_heuristic_sites(
    slab: Slab,
    *,
    config: SiteConfig | None = None,
) -> list[Site]:
    """Find deterministic ontop/bridge/hollow coordinates using pymatgen.

    Parameters
    ----------
    slab
        This is a slab with surface atoms already determined by tag=1 in the ARCAS
        :class:`Slab`.
    config
        The coordinate comparison tolerance is an immutable setting. Passing the same object
        across multiple calls avoids repeatedly reading YAML.

    Behavior
    --------
    The existing tag is not re-evaluated using pymatgen's ``surface_properties``. Sites are
    found solely with ``distance=0``, and the adsorbate height is calculated later during the
    placement step. pymatgen import is performed only within this function.

    Returns
    -------
    A list of :class:`Site` tuples ordered as (site_type, x, y, z). Since no randomization is
    used, the same order is returned for the same slab and setup.
    """

    cfg = config or SiteConfig.from_yaml()
    atoms = _slab_atoms_with_surface(slab)

    # Users who only use structure generation do not need to import the pymatgen adsorption
    # module, delaying heavy dependencies until runtime.
    from pymatgen.analysis.adsorption import AdsorbateSiteFinder
    from pymatgen.io.ase import AseAtomsAdaptor

    properties = {
        "surface_properties": [
            "surface" if tag == 1 else "subsurface" for tag in atoms.get_tags()
        ]
    }
    structure = AseAtomsAdaptor.get_structure(atoms).copy(site_properties=properties)
    found = AdsorbateSiteFinder(structure).find_adsorption_sites(distance=0)

    required = ("ontop", "bridge", "hollow", "all")
    missing = [name for name in required if name not in found]
    if missing:
        raise RuntimeError(
            f"pymatgen adsorption-site output is missing keys: {missing}"
        )

    labeled: list[Site] = []
    categorized_coordinates: list[np.ndarray] = []
    for site_type in ("ontop", "bridge", "hollow"):
        for raw_xyz in found[site_type]:
            xyz = np.asarray(raw_xyz, dtype=float)
            categorized_coordinates.append(xyz)
            labeled.append(
                Site(
                    xyz=tuple(float(value) for value in xyz),
                    mode="heuristic",
                    site_type=site_type,
                )
            )

    _verify_heuristic_union(
        categorized_coordinates,
        [np.asarray(value, dtype=float) for value in found["all"]],
        tolerance_A=cfg.coordinate_match_tolerance_A,
    )
    return sorted(labeled, key=lambda site: (site.site_type, *site.xyz))


def _tile_atoms_inplane(atoms: Atoms, config: SiteConfig) -> Atoms:
    """Create a 3x3 surface tile while preserving the central atom index and coordinates.

    Input is the original ASE structure and site settings; output is a new ASE structure with
    atoms placed initially at the center of the cell. The original structure is not modified.
    """

    inplane_vectors = [
        vector.copy()
        for vector in np.asarray(atoms.cell.array, dtype=float)
        if np.linalg.norm(vector[:2]) > config.inplane_vector_tolerance_A
    ]
    if len(inplane_vectors) < 2:
        raise ValueError(
            "slab cell must provide two vectors with nonzero xy components"
        )
    vector_a, vector_b = inplane_vectors[:2]

    tiled = atoms.copy()
    original_positions = atoms.get_positions()
    translations = list(product((-1, 0, 1), repeat=2))
    translations.remove((0, 0))
    for repeat_a, repeat_b in translations:
        image = atoms.copy()
        # Delaunay may choose different diagonals even with arithmetic differences as small as
        # 1e-15 Å at face/corner points, reproducing the triangulation from the reference
        # database using computational order similar to legacy ``custom_tile_atoms``.
        image.set_positions(
            original_positions + repeat_a * vector_a + repeat_b * vector_b
        )
        tiled += image
    return tiled


def _sample_triangle(
    vertices: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return uniformly distributed Cartesian points over a triangular area for n_samples.

    Use a barycentric formula similar to ``sqrt(U)`` from legacy, but draw all random numbers
    only from the input ``rng``.
    """

    r1_sqrt = np.sqrt(rng.uniform(0.0, 1.0, n_samples))[:, np.newaxis]
    r2 = rng.uniform(0.0, 1.0, n_samples)[:, np.newaxis]
    return (
        (1.0 - r1_sqrt) * vertices[0]
        + r1_sqrt * (1.0 - r2) * vertices[1]
        + r1_sqrt * r2 * vertices[2]
    )


def find_random_sites(
    slab: Slab,
    n_sites: int,
    rng: np.random.Generator,
    *,
    config: SiteConfig | None = None,
) -> list[Site]:
    """Find a random site using the legacy method on the Delaunay triangulation of the surface.

    Parameters
    ----------
    slab
        An ARCAS slab containing a surface atom with tag=1.
    n_sites
        The maximum number of sites to return. Must be a positive integer.
    rng
        A :class:`numpy.random.Generator` created by the caller using a seed. The global random
        state is not used.
    config
        Set tiling, oversampling, and cell boundary tolerance.

    Behavior
    --------
    Perform Delaunay triangulation on a 3x3 face tile and keep only triangles with the central
    cell atom at their vertices. Sample points uniformly from each triangle, discard points
    outside the central cell, and shuffle the remaining points using ``rng``.

    Returns
    -------
    A list of up to ``n_sites`` sites with ``mode='random_delaunay'``. Instead of returning an
    empty list when no valid triangles exist, it raises a clear error.
    """

    if not isinstance(n_sites, (int, np.integer)) or int(n_sites) < 1:
        raise ValueError("n_sites must be a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be numpy.random.Generator")

    cfg = config or SiteConfig.from_yaml()
    atoms = _slab_atoms_with_surface(slab)
    central_atom_count = len(atoms)
    tiled = _tile_atoms_inplane(atoms, cfg)
    surface_atom_indices = np.flatnonzero(tiled.get_tags() == 1)
    if len(surface_atom_indices) < 3:
        raise ValueError(
            "random site search requires at least three tiled surface atoms"
        )
    surface_positions = tiled.positions[surface_atom_indices]

    from scipy.spatial import Delaunay, QhullError

    try:
        simplices = Delaunay(surface_positions[:, :2]).simplices
    except QhullError as exc:
        raise ValueError(
            "surface atoms cannot form a 2D Delaunay triangulation"
        ) from exc

    central_simplices = np.asarray(
        [
            triangle
            for triangle in simplices
            if np.any(surface_atom_indices[triangle] < central_atom_count)
        ],
        dtype=int,
    )
    if len(central_simplices) == 0:
        raise ValueError("no Delaunay triangle contains a central-cell surface atom")

    samples_per_triangle = int(
        math.ceil(
            cfg.random_oversampling_factor * int(n_sites) / len(central_simplices)
        )
    )
    sampled = np.concatenate(
        [
            _sample_triangle(
                surface_positions[triangle],
                samples_per_triangle,
                rng,
            )
            for triangle in central_simplices
        ],
        axis=0,
    )

    wrapped = wrap_positions(
        sampled,
        atoms.cell,
        pbc=(True, True, False),
        eps=cfg.wrap_epsilon_frac,
    )
    keep = np.all(
        np.isclose(
            sampled,
            wrapped,
            rtol=0.0,
            atol=cfg.central_cell_tolerance_A,
        ),
        axis=1,
    )
    central_samples = sampled[keep]
    rng.shuffle(central_samples)
    return [
        Site(
            xyz=tuple(float(value) for value in xyz),
            mode="random_delaunay",
            site_type="random",
        )
        for xyz in central_samples[: int(n_sites)]
    ]
