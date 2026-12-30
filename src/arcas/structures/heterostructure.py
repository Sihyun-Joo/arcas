"""Objects and layout settings resulting from placing other structures (flake, particle, slab) on a
slab surface.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping, Sequence, Union

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, replace_symbols
from arcas.structures.inplane_frames import DirectionSpec, check_direction_spec
from arcas.structures.slab import Slab
from arcas.structures.structure_config import AssemblyConfig

#: Per-atom configuration array (0 = slab, 1 = relaxed structure). Does not mix with ARCAS
#: ``tags`` (surface atom labeling).
COMPONENT_ARRAY = "component"
#: Index (in atom-by-atom component object) of slab/SlabUnit atoms (slab_on_slab is the index of
#: slab/slab unit atoms before repetition).
SOURCE_INDEX_ARRAY = "source_index"
SUBSTRATE = 0
OVERLAYER = 1

AnchorSpec = Union[str, int]


class AssemblyKind(str, Enum):
    """Assembly type."""

    FLAKE_ON_SLAB = "flake_on_slab"
    PARTICLE_ON_SLAB = "particle_on_slab"
    SLAB_ON_SLAB = "slab_on_slab"


@dataclass(frozen=True)
class Placement:
    """Placement of the adsorbate on the slab surface, in which direction, and at what distance.

    Order: (1) align the origin of the strained structure and the substrate origin (with +
    offset) along the same vertical axis → (2) align the orientation directions → (3) rotate an
    additional ``rotation_deg`` degrees around that axis → (4) adjust the height.

    Parameters
    ----------
    anchor_overlayer
        Reference point of the loaded structure. ``"center"`` (default): atom closest to the
        center of the xy plane among interface atoms. ``"axis"``: center axis of flake shape
        (:attr:`Flake.axis_xy`, the atom need not be on top). A non-negative integer: atom
        index.
    anchor_substrate
        Slab reference point. ``"center"`` (default): atom closest to the cell center among
        top-layer atoms. Non-negative integer: atom index.
    offset_frac
        Set the axis at a point translated by fractional units (a/nx, b/ny) of the slab unit
        cell from the slab reference point. Example: hollow ``(1/3, 2/3)``.
    offset_xy_A
        Additional orthogonal coordinate displacement (Å).
    align_overlayer, align_substrate
        In-plane direction aligned parallel to a given face. "shortest" (default), "a", "b", [u,
        v, w], (x, y) (:func:`arcas.structures.inplane_frames.resolve_inplane_direction`).
    rotation_deg
        Add a perimeter along the sorted axis with counterclockwise rotation (°). The rotation
        angle in scan is changed only here: :func:`rotate_overlayer`.
    height_A
        Average interfacial distance (Å) = average z-coordinate of surface atoms in the relaxed
        structure's bottom surface − average z-coordinate of surface atoms in the substrate's
        top surface.
    gap_A
        The minimum atomic distance between two structures (Å). Cannot be used together with
        ``height_A``. If both are None, uses the gap set by ``default_gap_A``.
    """

    anchor_overlayer: AnchorSpec = "center"
    anchor_substrate: AnchorSpec = "center"
    offset_frac: tuple[float, float] = (0.0, 0.0)
    offset_xy_A: tuple[float, float] = (0.0, 0.0)
    align_overlayer: DirectionSpec = "shortest"
    align_substrate: DirectionSpec = "shortest"
    rotation_deg: float = 0.0
    height_A: float | None = None
    gap_A: float | None = None

    def __post_init__(self) -> None:
        if self.height_A is not None and self.gap_A is not None:
            raise ValueError("give either height_A or gap_A, not both")
        # NaN·inf sets all atomic coordinates to NaN and passes the image check (NaN < x is
        # false)
        for name in ("rotation_deg", "height_A", "gap_A"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.gap_A is not None and self.gap_A <= 0.0:
            raise ValueError("gap_A must be positive")
        for name, allowed in (
            ("anchor_overlayer", ("center", "axis")),
            ("anchor_substrate", ("center",)),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (str, int, np.integer)):
                raise ValueError(
                    f"{name} must be one of {allowed} or a non-negative atom index"
                )
            if isinstance(value, str) and value not in allowed:
                raise ValueError(
                    f"{name} must be one of {allowed} or a non-negative atom index"
                )
            if not isinstance(value, str) and int(value) < 0:
                raise ValueError(f"{name} index must be non-negative")
        for name in ("offset_frac", "offset_xy_A"):
            values = tuple(getattr(self, name))
            if len(values) != 2 or not np.all(
                np.isfinite(np.asarray(values, dtype=float))
            ):
                raise ValueError(f"{name} needs two finite numbers")
        for name in ("align_overlayer", "align_substrate"):
            try:
                # Store as a tuple even if received as a list (to enable hashing for frozen
                # dataclass)
                object.__setattr__(
                    self, name, check_direction_spec(getattr(self, name))
                )
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict (JSON compatible). Integers remain integers, floats remain floats, and
        distinguish ``[uvw]`` from ``(x, y)``.
        """

        def plain(value: Any) -> Any:
            if isinstance(value, (tuple, list, np.ndarray)):
                return [plain(v) for v in value]
            if isinstance(value, (bool, np.bool_)):
                return bool(value)
            if isinstance(value, (int, np.integer)):
                return int(value)
            if isinstance(value, (float, np.floating)):
                return float(value)
            return value

        return {key: plain(value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "Placement":
        """Return a dictionary representation of the placement, restoring the same placement from results
        such as ``metadata['placement']``.

        The result is returned as a tuple. A ``TypeError`` is raised if an unknown key is
        provided.
        """

        return cls(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in values.items()
            }
        )


def structure_lineage(structure: AtomicStructure) -> dict[str, Any]:
    """Return a component lineage: type, ID, parent information, creation metadata."""

    record: dict[str, Any] = {
        "structure_type": getattr(structure, "structure_type", type(structure).__name__)
    }
    for name in (
        "structure_id",
        "surface_id",
        "parent_structure_id",
        "bulk_id",
        "oriented_bulk_id",
        "miller",
        "t_idx",
    ):
        value = getattr(structure, name, None)
        if value is not None:
            record[name] = list(value) if isinstance(value, tuple) else value
    if isinstance(structure, Slab):
        record.update(
            purpose=structure.purpose.value,
            repeat=list(structure.repeat),
            vacuum_A=structure.vacuum_A,
        )
    record["metadata"] = dict(structure.metadata)
    return record


class Heterostructure(AtomicStructure):
    """A structure with a slab (component 0) topped by another configuration (component 1) with x/y/z
    periodic boundary conditions enabled.

    - Atomic order: all slab atoms → all atoms in the relaxed structure. The order within each
      component remains unchanged.
    - The ``tags`` and slab atom arrangement (e.g., ``atom_uid``) are kept unchanged, while the
      tag of the added structure atoms is 0.
    - Finds the component using ``component`` and the index of the original component using
      ``source_index``.
    - :meth:`substrate_atoms` and :meth:`overlayer_atoms` represent independent structures
      within the same cell (used for calculating attachment energy E(total) − E(substrate) −
      E(overlayer)).
    - Stores the components used in assembly (`substrate`, `overlayer`), placement,
      configuration (`config`), and add_on arguments (`options`), and reassembles under the same
      conditions using :func:`~arcas.structures.assembly.rotate_overlayer`.

    Limitation: The components consist of two (the slab and one relaxed structure). The top
    surface of the relaxed structure has no surface tag.
    """

    structure_type = "heterostructure"

    def __init__(
        self,
        atoms: Atoms,
        *,
        substrate: AtomicStructure,
        overlayer: AtomicStructure,
        placement: Placement,
        kind: AssemblyKind | str,
        config: AssemblyConfig,
        options: Mapping[str, Any] | None = None,
        heterostructure_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        check: bool = True,
    ) -> None:
        """Create a Heterostructure object. Parameters are referenced in the class docstring."""

        super().__init__(atoms, structure_id=heterostructure_id, metadata=metadata)
        self.substrate = substrate
        self.overlayer = overlayer
        self.placement = placement
        self.kind = AssemblyKind(kind)
        self.config = config
        self.options = dict(options or {})
        if check:
            self.validate()

    def validate(self) -> None:
        """Check PBC and component array configuration."""

        super().validate()
        atoms = self._atoms
        if not np.all(atoms.pbc):
            raise ValueError("a heterostructure must have PBC enabled in x, y, and z")
        for name in (COMPONENT_ARRAY, SOURCE_INDEX_ARRAY):
            if name not in atoms.arrays:
                raise ValueError(f"heterostructure atoms must carry the {name!r} array")
        if set(np.unique(atoms.arrays[COMPONENT_ARRAY]).tolist()) != {
            SUBSTRATE,
            OVERLAYER,
        }:
            raise ValueError(
                "a heterostructure needs both substrate (0) and overlayer (1) atoms"
            )

    @property
    def overlayer_indices(self) -> np.ndarray:
        """Return the atomic index of the structure."""

        return np.flatnonzero(self._atoms.arrays[COMPONENT_ARRAY] == OVERLAYER)

    @property
    def substrate_indices(self) -> np.ndarray:
        """Return the slab atom index."""

        return np.flatnonzero(self._atoms.arrays[COMPONENT_ARRAY] == SUBSTRATE)

    def substrate_atoms(self) -> Atoms:
        """Return a subset of Atoms containing only the substrate atoms within the same cell."""

        return self._atoms[self.substrate_indices]

    def overlayer_atoms(self) -> Atoms:
        """Keep only the atoms from the same cell in the ``Atoms``."""

        return self._atoms[self.overlayer_indices]

    def with_symbols(
        self,
        symbols: Sequence[str],
        *,
        metadata_update: Mapping[str, Any] | None = None,
    ) -> "Heterostructure":
        """Return a new Heterostructure with one element substituted.

        In particle assembly, the replaced element is reflected in the component object via
        `source_index`. Thus, the substitution is preserved even after reassembling with
        :func:`rotate_overlayer`. Since slab_on_slab only modifies one supercell image, it
        cannot reflect the change to the original components. In such cases,
        `metadata['components_stale']` is enabled, and reassembly is rejected.

        The substitution record (`metadata['substitutions']`) is appended only to the existing
        record of the component where atoms were actually replaced, without altering the overall
        heterostructure record (substitution records prior to assembly are preserved).

        Raises
        ------
        If the length of ``symbols`` differs from the number of atoms, a ``ValueError`` is
        raised. If there is no ``with_symbols`` for the modified component.
        ``TypeError``.
        """

        atoms, metadata = replace_symbols(
            self._atoms, symbols, self.metadata, metadata_update
        )
        previous = list(self.metadata.get("substitutions", []))
        history = list(metadata.get("substitutions", []))
        added = (
            history[len(previous) :]
            if history[: len(previous)] == previous
            else history
        )
        new_symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
        old_symbols = np.asarray(self._atoms.get_chemical_symbols(), dtype=str)
        substrate, overlayer = self.substrate, self.overlayer
        if self.kind is AssemblyKind.SLAB_ON_SLAB:
            if np.any(new_symbols != old_symbols):
                metadata["components_stale"] = True
        else:
            source = self._atoms.arrays[SOURCE_INDEX_ARRAY]
            for component, current in ((OVERLAYER, overlayer), (SUBSTRATE, substrate)):
                picked = np.flatnonzero(
                    self._atoms.arrays[COMPONENT_ARRAY] == component
                )
                if not np.any(new_symbols[picked] != old_symbols[picked]):
                    continue
                ordered = np.asarray(
                    current.to_atoms().get_chemical_symbols(), dtype=object
                )
                ordered[source[picked]] = new_symbols[picked]
                # Append only the records added this time to the substitution history of the
                # component itself (including substitutions before assembly).
                carried = {
                    "substitutions": [
                        *current.metadata.get("substitutions", []),
                        *added,
                    ]
                }
                if not hasattr(current, "with_symbols"):
                    raise TypeError(
                        f"cannot apply substitutions to a {type(current).__name__} component"
                    )
                updated = current.with_symbols(ordered, metadata_update=carried)
                if component == OVERLAYER:
                    overlayer = updated
                else:
                    substrate = updated
        return Heterostructure(
            atoms,
            substrate=substrate,
            overlayer=overlayer,
            placement=self.placement,
            kind=self.kind,
            config=self.config,
            options=self.options,
            metadata=metadata,
        )
