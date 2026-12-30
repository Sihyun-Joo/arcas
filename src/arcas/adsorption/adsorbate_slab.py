"""ARCAS structure object representing a single adsorbate configuration on a parent slab."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorption_config import PlacementConfig
from arcas.structures import Slab, SlabPurpose
from arcas.structures.base import AtomicStructure


class AdsorbateSlab(AtomicStructure):
    """Reproducible single adsorption configuration.

    Parameters
    ----------
    atoms
        ASE ``Atoms`` object representing an adsorbate atom attached to the parent slab atoms.
        The slab tag ``0/1`` is preserved and the adsorbate must have ``tag=2``.
    parent_slab
        The original ARCAS slab used to create the structure.
    adsorbate
        The original adsorbate placed in the batch.
    provenance
        A record containing the site, rotation, and normal displacement used to reconstruct the
        structure.
    placement_config
        Criteria for vacuum and geometry validation. It is recommended to pass the same
        immutable settings read during execution.
    adsorbate_slab_id
        Memory structures without an assigned ID can use None.
    metadata
        Additional information that the user should preserve, beyond provenance.
    check
        If True, immediately checks the parent structure, tag, height, and remaining vacuum upon
        creation.

    Periodic boundary conditions
    ----------------------------
    The completed AdsorbateSlab always follows the legacy adsorption calculation contract as
    [True, True, False]. The parent clean slab maintains [True, True, True], intentionally
    resulting in different periodic boundary conditions. The cell and parent slab atomic
    coordinates are not modified.
    """

    structure_type = "adsorbate_slab"

    def __init__(
        self,
        atoms: Atoms,
        *,
        parent_slab: Slab,
        adsorbate: Adsorbate,
        provenance: "PlacementProvenance",
        placement_config: PlacementConfig | None = None,
        adsorbate_slab_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        check: bool = True,
    ) -> None:
        if not isinstance(parent_slab, Slab):
            raise TypeError("parent_slab must be arcas.structures.Slab")
        if parent_slab.purpose is not SlabPurpose.ADSORPTION:
            raise ValueError(
                "AdsorbateSlab requires a parent Slab with purpose='adsorption'"
            )
        if not isinstance(adsorbate, Adsorbate):
            raise TypeError("adsorbate must be arcas.adsorption.Adsorbate")

        self.parent_slab = parent_slab
        self.adsorbate = adsorbate
        self.provenance = provenance
        self.placement_config = placement_config or PlacementConfig.from_yaml()
        combined_metadata = dict(metadata or {})
        combined_metadata.update(
            {
                "parent_surface_id": parent_slab.surface_id,
                "adsorbate_id": adsorbate.adsorbate_id,
                "adsorbate_smiles": adsorbate.smiles,
                "placement_provenance": provenance.to_dict(),
            }
        )
        super().__init__(
            atoms,
            structure_id=adsorbate_slab_id,
            metadata=combined_metadata,
        )
        self.adsorbate_slab_id = adsorbate_slab_id
        if check:
            self.validate()

    @property
    def slab_atom_count(self) -> int:
        """Return the number of parent slab atoms occupying the front part of the bonded structure."""

        return len(self.parent_slab)

    @property
    def adsorbate_atom_count(self) -> int:
        """Return the number of adsorbate atoms that must be tagged as 2."""

        return len(self.adsorbate)

    def validate(self) -> None:
        """Check that parent is preserved, verify tag and residual vacuum in z.

        Accepts no input or output; terminates immediately upon satisfying the contract. Raises
        a ``ValueError`` describing which contract was violated if an issue occurs.

        The adsorbate position above the slab top is not checked. This condition, not present in
        legacy production, was removed on 2026-08-06.
        """

        super().validate()
        config = self.placement_config
        parent = self.parent_slab.to_atoms(copy=False)
        adsorbate = self.adsorbate.to_atoms(copy=False)
        n_slab = len(parent)
        n_adsorbate = len(adsorbate)

        if len(self._atoms) != n_slab + n_adsorbate:
            raise ValueError(
                "AdsorbateSlab atom count must equal parent Slab plus Adsorbate"
            )
        expected_pbc = np.asarray((True, True, False), dtype=bool)
        if not np.array_equal(np.asarray(self._atoms.pbc), expected_pbc):
            raise ValueError("AdsorbateSlab PBC must be [True, True, False]")
        if not np.array_equal(self._atoms.cell.array, parent.cell.array):
            raise ValueError("AdsorbateSlab cell must be identical to parent Slab cell")
        if not np.array_equal(self._atoms.numbers[:n_slab], parent.numbers):
            raise ValueError("parent Slab atomic numbers changed during placement")
        if not np.array_equal(self._atoms.positions[:n_slab], parent.positions):
            raise ValueError("parent Slab positions changed during placement")
        if not np.array_equal(self._atoms.numbers[n_slab:], adsorbate.numbers):
            raise ValueError("adsorbate atomic-number order changed during placement")

        parent_tags = parent.get_tags()
        combined_tags = self._atoms.get_tags()
        if not set(int(value) for value in parent_tags).issubset({0, 1}):
            raise ValueError("parent Slab tags must contain only 0 and 1")
        if not np.array_equal(combined_tags[:n_slab], parent_tags):
            raise ValueError("parent Slab tags 0/1 changed during placement")
        if int(np.count_nonzero(combined_tags == 2)) != n_adsorbate:
            raise ValueError("tag=2 atom count must equal Adsorbate atom count")
        if not np.all(combined_tags[n_slab:] == 2):
            raise ValueError("every Adsorbate atom must have tag=2")

        # Legacy production (`adslab_v1.AdsorbateSlabConfig.place_adsorbate_on_site`) does not
        # check whether the adsorbate is above the slab's top surface, causing it to reject
        # configurations where the adsorbate is placed on a low-tagged site even on a corrugated
        # surface, and thus ARCAS also avoids the global top gate. Actual overlap is determined
        # instead by the clearance/periodic-image check (`adsorption_validation.py`) based on
        # covalent radius.

        z_min_all = float(self._atoms.positions[:, 2].min())
        z_max_all = float(self._atoms.positions[:, 2].max())
        cell_height_z = float(self._atoms.cell.array[2, 2])
        gap = cell_height_z - (z_max_all - z_min_all)
        if gap + config.geometry_tolerance_A < config.min_vacuum_after_adsorption_A:
            raise ValueError(
                "insufficient z gap after adsorption: "
                f"{gap:.6f} A < {config.min_vacuum_after_adsorption_A:.6f} A"
            )


if TYPE_CHECKING:
    from arcas.adsorption.placement import PlacementProvenance
