"""3D particle structure object cut from bulk."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, composition_of, replace_symbols
from arcas.structures.inplane_frames import pick_shortest, reduced_basis
from arcas.structures.millers import miller_normal, reduce_integer_vector

#: Contact face (xy) lattice vector judgment: |z| ≤ this value × length (for floating-point
#: comparison).
_INPLANE_EPS = 1e-6
#: Upper limit of the denominator when finding the Miller indices as a ratio of integers for the
#: xy plane.
_MAX_DENOMINATOR = 100
#: Upper limit on the number of listed contact face lattice vectors (memory protection).
#: Exceeding this limit raises an error indicating that the index corresponds to a face with
#: excessively large indices.
_MAX_ENUMERATED = 4_000_000


def _plane_miller(cell: np.ndarray) -> np.ndarray:
    """Return the conventional Miller indices (coprime integers) for the xy plane. Since z = h·b*, it
    follows that h ∝ (a_z, b_z, c_z).

    Raises a ``ValueError`` if the plane is not a lattice plane (i.e., cannot be expressed as a
    set of integers).
    """

    from fractions import Fraction
    from math import lcm

    w = np.asarray(cell, dtype=float)[:, 2]
    w = w / np.abs(w).max()
    ratios = [Fraction(float(v)).limit_denominator(_MAX_DENOMINATOR) for v in w]
    scale = lcm(*(r.denominator for r in ratios))
    h = np.array(reduce_integer_vector(tuple(int(r * scale) for r in ratios)))
    if (
        np.linalg.norm(np.cross(h / np.linalg.norm(h), w / np.linalg.norm(w)))
        > _INPLANE_EPS
    ):
        raise ValueError(
            f"the xy plane is not a lattice plane of the particle, or its Miller index exceeds {_MAX_DENOMINATOR}; "
            "orient it on a facet (contact_facet) or use an (x, y) direction"
        )
    return h


def contact_plane_basis(
    conventional_cell: np.ndarray, centering_vectors: np.ndarray
) -> np.ndarray:
    """Return the reduced basis vectors of the crystal primitive lattice on the xy contact surface (2,
    3).

    Parameters
    ----------
    conventional_cell
        row = conventional a, b, c (in current coordinate system).
    centering_vectors
        Centering translation of the conventional cell (orthogonal coordinates, ``(k, 3)``,
        excluding the zero vector). Primitive lattice = integer combination of conventional cell
        + centering.

    Behavior
    --------
    1. Compute the Miller index h for the xy plane. The integer vector eᵢ × h is a conventional
       lattice vector lying on the plane, and it provides the length scale of the lattice
       vectors on the plane.
    2. Select the shortest vector with z-component 0 and the shortest non-collinear vector (2D
       lattice basis) from the integer combinations + centering within the range covering that
       length.
    3. After Lagrange–Gauss contraction, a follows the
       :func:`~arcas.structures.inplane_frames.pick_shortest` rule (independent of lattice
       direction); the "shortest" side of the slab follows the same rule, ensuring alignment and
       compatibility between equivalent lattice planes in the base configuration.

    Raises
    ------
    if the xy face is not a lattice plane (e.g., an undefined contact surface) or if the index
    is too large and exceeds the upper limit of the range
    ``ValueError``.
    """

    cell = np.asarray(conventional_cell, dtype=float)
    h = _plane_miller(cell)
    generators = [np.cross(np.eye(3, dtype=int)[i], h) @ cell for i in range(3)]
    reach = max(float(np.linalg.norm(g)) for g in generators)
    widths = 1.0 / np.linalg.norm(
        np.linalg.inv(cell), axis=0
    )  # Lattice plane spacing along the c-axis
    span = int(np.ceil(reach / widths.min())) + 1
    extras = np.vstack(
        [np.zeros((1, 3)), np.asarray(centering_vectors, dtype=float).reshape(-1, 3)]
    )
    if (2 * span + 1) ** 3 * len(extras) > _MAX_ENUMERATED:
        raise ValueError(
            f"the contact plane {tuple(int(v) for v in h)} has too high an index to find its lattice"
        )
    steps = np.arange(-span, span + 1)
    grid = np.array(np.meshgrid(steps, steps, steps, indexing="ij")).reshape(3, -1).T
    vectors = ((grid @ cell)[:, None, :] + extras[None]).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    flat = vectors[
        (lengths > _INPLANE_EPS)
        & (np.abs(vectors[:, 2]) <= _INPLANE_EPS * np.maximum(lengths, 1.0))
    ]
    order = np.argsort(np.linalg.norm(flat, axis=1), kind="stable")
    first = flat[order[0]]
    second = next(
        v
        for v in flat[order[1:]]
        if abs(first[0] * v[1] - first[1] * v[0]) > _INPLANE_EPS * float(v @ v)
    )
    basis = reduced_basis(np.array([first[:2], second[:2]]))
    a = pick_shortest([basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1]])
    b = basis[1] if abs(a @ basis[0]) > abs(a @ basis[1]) else basis[0]
    if a[0] * b[1] - a[1] * b[0] < 0.0:
        b = -b
    return np.array([[a[0], a[1], 0.0], [b[0], b[1], 0.0]])


def _rotation_onto(vector: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the minimum rotation matrix (using Rodrigues' formula) that transforms vector to target."""

    v = vector / np.linalg.norm(vector)
    t = target / np.linalg.norm(target)
    cross = np.cross(v, t)
    sine, cosine = float(np.linalg.norm(cross)), float(v @ t)
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3)
        # Opposite direction: axis perpendicular to v, around 180°
        axis = np.cross(v, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(v, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = cross / sine
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + sine * skew + (1.0 - cosine) * skew @ skew


class Particle(AtomicStructure):
    """Particles confined in a vacuum box cut from bulk. x/y/z PBC is enabled.

    - ``conventional_cell``: working conventional a, b, c (current coordinate system). Rotated
      to match the termination, it rotates together.
    - ``planes``: cut face. Each entry contains ``miller``, ``family``, ``normal`` (current
      coordinate system outward normal), ``distance_A`` (actual cut distance),
      ``requested_distance_A``.
    - ``center``: cutting center (box coordinates, Å).
    - ``facet_tolerance_A``: Atomic detection width on a facet (:meth:`facet_atom_counts`, set
      value).
    - ``centering_vectors``: centering translation of the conventional cell (orthogonal
      coordinates, current coordinate system); used to define the primitive lattice from the
      contact surface lattice (:attr:`frame_cell`); treats non-face-centered lattices as
      primitive.
    """

    structure_type = "particle"

    def __init__(
        self,
        atoms: Atoms,
        *,
        conventional_cell: np.ndarray,
        center: Sequence[float],
        facet_tolerance_A: float,
        planes: Sequence[Mapping[str, Any]] = (),
        centering_vectors: np.ndarray | None = None,
        particle_id: str | None = None,
        bulk_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        check: bool = True,
    ) -> None:
        """Create a Particle object. Parameters are referenced in the class docstring."""

        super().__init__(atoms, structure_id=particle_id, metadata=metadata)
        self.particle_id = particle_id
        self.bulk_id = bulk_id
        self.conventional_cell = np.array(conventional_cell, dtype=float).reshape(3, 3)
        self.center = np.asarray(center, dtype=float).reshape(3)
        self.facet_tolerance_A = float(facet_tolerance_A)
        self.centering_vectors = (
            np.zeros((0, 3))
            if centering_vectors is None
            else np.asarray(centering_vectors, dtype=float).reshape(-1, 3)
        )
        self.planes = tuple(
            {
                "miller": tuple(int(v) for v in plane["miller"]),
                "family": tuple(int(v) for v in plane.get("family", plane["miller"])),
                "normal": np.asarray(plane["normal"], dtype=float),
                "distance_A": float(plane["distance_A"]),
                "requested_distance_A": float(
                    plane.get("requested_distance_A", plane["distance_A"])
                ),
            }
            for plane in planes
        )
        if check:
            self.validate()

    def validate(self) -> None:
        """Perform common checks and PBC checks."""

        super().validate()
        if not np.all(self._atoms.pbc):
            raise ValueError(
                "a particle is stored in a vacuum box with PBC enabled in x, y, and z"
            )

    @property
    def composition(self) -> dict[str, int]:
        """Return the count of each element."""

        return composition_of(self._atoms.get_chemical_symbols())

    @property
    def frame_cell(self) -> np.ndarray:
        """Specify the direction "a", "b", or "shortest" frame: reduced basis a, b + z of the primitive
        lattice in the contact surface (xy) plane.

        This is equivalent to the frame of a flake·slab (in-plane lattice vectors). `a` is the
        shortest in-plane lattice vector according to the
        :func:`~arcas.structures.inplane_frames.pick_shortest` rule, aligning the atomic chain
        direction with the default "shortest"/"shortest" setting (:func:`contact_plane_basis`).
        A ValueError is raised if xy does not form a lattice plane.
        """

        basis = contact_plane_basis(self.conventional_cell, self.centering_vectors)
        return np.vstack([basis, [0.0, 0.0, 1.0]])

    # facet
    def facet_normal(self, miller: Sequence[int]) -> np.ndarray:
        """Return the unit normal vector of the current coordinate system outside the Miller plane."""

        return miller_normal(miller, self.conventional_cell)

    def facet_atom_counts(self) -> dict[tuple[int, int, int], int]:
        """For each facet, count the number of atoms within `facet_tolerance_A` along the normal direction
        from the outermost atom.
        """

        positions = self._atoms.positions - self.center
        counts = {}
        for plane in self.planes:
            projection = positions @ plane["normal"]
            counts[plane["miller"]] = int(
                np.sum(projection >= projection.max() - self.facet_tolerance_A)
            )
        return counts

    def largest_facet(self) -> tuple[int, int, int] | None:
        """Return the facet where atoms are most densely packed. If no facet exists (i.e., a sphere),
        return None. In case of ties, return the one with the smaller Miller indices.
        """

        counts = self.facet_atom_counts()
        if not counts:
            return None
        best = max(counts.values())
        return min(m for m, c in counts.items() if c == best)

    def oriented_for_contact(self, miller: Sequence[int] | None) -> "Particle":
        """Rotate a Particle so its normal vector pointing outward from the Miller plane faces −z, with
        rotation center at `center`.

        If None, uses :meth:`largest_facet`; if the structure has no facet, it remains
        unchanged. The conventional cell and facet normal are rotated accordingly, and recorded
        in ``metadata['contact_facet']``. If the facet already faces −z, the rotation is
        trivial.
        """

        facet = (
            self.largest_facet() if miller is None else tuple(int(v) for v in miller)
        )
        rotation = (
            np.eye(3)
            if facet is None
            else _rotation_onto(self.facet_normal(facet), np.array([0.0, 0.0, -1.0]))
        )
        atoms = self._atoms.copy()
        atoms.positions = (atoms.positions - self.center) @ rotation.T + self.center
        metadata = dict(self.metadata)
        metadata["contact_facet"] = None if facet is None else list(facet)
        return Particle(
            atoms,
            conventional_cell=self.conventional_cell @ rotation.T,
            center=self.center,
            facet_tolerance_A=self.facet_tolerance_A,
            planes=[
                {**plane, "normal": rotation @ plane["normal"]} for plane in self.planes
            ],
            centering_vectors=self.centering_vectors @ rotation.T,
            bulk_id=self.bulk_id,
            metadata=metadata,
        )

    def with_symbols(
        self,
        symbols: Sequence[str],
        *,
        metadata_update: Mapping[str, Any] | None = None,
    ) -> "Particle":
        """Return a new Particle with only one element changed (substitutional)."""

        atoms, metadata = replace_symbols(
            self._atoms, symbols, self.metadata, metadata_update
        )
        return Particle(
            atoms,
            conventional_cell=self.conventional_cell,
            center=self.center,
            facet_tolerance_A=self.facet_tolerance_A,
            planes=self.planes,
            centering_vectors=self.centering_vectors,
            bulk_id=self.bulk_id,
            metadata=metadata,
        )
