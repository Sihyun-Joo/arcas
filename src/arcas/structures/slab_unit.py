"""Termination is fixed, but tiling and vacuum are not yet applied in the surface structure."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from ase import Atoms

from arcas.structures.base import AtomicStructure


class SlabUnit(AtomicStructure):
    """A slab structure prior to termination generation.

    Structural requirements
    -----------------------
    - A vector points in the +x direction of Cartesian coordinates.
    - The b vector lies in the xy plane and satisfies b_y > 0.
    - The surface normal calculated using ``a × b`` points in the +z direction.
    - c_z > 0.
    - Enable PBC in x/y directions and disable PBC in z direction.
    - Atoms do not exceed the ceiling at ``z = c_z`` and have sufficient vertical margin within
      the validation setting.
    - ``mid_gap`` allows the gap between the topmost atom and the ceiling.
    """

    structure_type = "slab_unit"

    def __init__(
        self,
        atoms: Atoms,
        *,
        surface_id: str | None = None,
        bulk_id: str | None = None,
        oriented_bulk_id: str | None = None,
        miller: tuple[int, int, int] | None = None,
        t_idx: int | None = None,
        shift: float | None = None,
        metadata: Mapping[str, Any] | None = None,
        structure_config: "StructureConfig | None" = None,
        check: bool = True,
    ) -> None:
        """Create a SlabUnit object.

        Parameters
        ----------
        atoms
            ASE ``Atoms`` with specified termination; no vacuum should be present.
        surface_id
            The ID of this surface. Example: ``mp-103_h1k1l0_c1``. A value must be assigned only
            if a ``bulk_id`` is also provided.
        bulk_id
            ID of the parent bulk material.
        oriented_bulk_id
            The ID of the previous step, OrientedBulk.
        miller
            A tuple (h, k, l) representing Miller indices.
        t_idx
            The termination number within the same OrientedBulk. Starts from 1.
        shift
            The termination scan specifies the fractional c-coordinate of the selected cut
            position. The meanings of ``mid_gap`` and ``layer_top`` are distinguished in the
            metadata under ``termination_scan``.
        metadata
            Additional information to preserve besides this field.
        check
            If True, the coordinate system and PBC conditions are checked immediately upon
            generation. It is recommended to use True for external inputs. Only internal code
            that has already performed separate checks may use False.

        Returns
        -------
        A new ``SlabUnit`` object. Since this is Python's ``__init__``, no value is directly
        returned.
        """

        if structure_config is None:
            from arcas.structures.structure_config import StructureConfig

            structure_config = StructureConfig.from_yaml()
        self.structure_config = structure_config
        if surface_id is not None and bulk_id is None:
            raise ValueError("bulk_id is required when assigning surface_id")

        super().__init__(atoms, structure_id=surface_id, metadata=metadata)
        if t_idx is not None and t_idx < 1:
            raise ValueError("t_idx must start at 1")
        if miller is not None and len(miller) != 3:
            raise ValueError("miller must contain exactly three integers")

        self.surface_id = surface_id
        self.bulk_id = bulk_id
        self.oriented_bulk_id = oriented_bulk_id
        self.miller = (
            tuple(int(value) for value in miller) if miller is not None else None
        )
        self.t_idx = t_idx
        self.shift = float(shift) if shift is not None else None

        if check:
            self.validate()

    def validate(self) -> None:
        """Validate the slab's canonical coordinates, PBC, cap, and top margin.

        Returns nothing if no error occurs. A ``ValueError`` is raised if conditions are
        violated, with a message explaining the cause.
        """

        super().validate()
        from arcas.structures.structure_validation import assert_canonical_slab_unit

        assert_canonical_slab_unit(
            self._atoms,
            validation_config=self.structure_config.validation,
        )

    def build_slab(
        self,
        purpose: "SlabPurpose | str",
        config: "SlabBuildConfig | None" = None,
        tagging_config: "SurfaceTaggingConfig | None" = None,
        *,
        tag_surface: bool = True,
    ) -> "Slab":
        """Create a slab unit for adsorption or gamma slab.

        Parameters
        ----------
        purpose
            Either ``SlabPurpose.ADSORPTION`` or ``SlabPurpose.GAMMA``. The strings
            `"adsorption"` or `"gamma"` are also acceptable.
        config
            Minimum xy size, minimum slab thickness, vacuum size. If None, uses the default
            values from :class:`SlabBuildConfig`: 8 Å, 10 Å, 15 Å.
        tagging_config
            Configuration read from surface tagging YAML. Uses default configuration if None.
        tag_surface
            If True, attaches a top-height tag equivalent to the existing DB immediately upon
            generation.

        Returns
        -------
        A new :class:`Slab` object with tiling and vacuum applied.
        """

        from arcas.structures.builders import build_slab

        return build_slab(
            self,
            purpose=purpose,
            config=config,
            tagging_config=tagging_config,
            tag_surface=tag_surface,
            structure_config=self.structure_config,
        )

    def build_flake(self, shape: "FlakeShape", **options: Any) -> "Flake":
        """Cut a finite-size flake from this SlabUnit.

        A convenience method that passes arguments directly to
        :func:`arcas.structures.flake_builder.build_flake`. ``shape`` is a shape object from
        :mod:`arcas.structures.flake_shapes`, and ``options`` includes thickness, composition,
        and flipping settings.
        """

        from arcas.structures.flake_builder import build_flake

        return build_flake(self, shape, **options)


if TYPE_CHECKING:
    from arcas.structures.flake import Flake
    from arcas.structures.flake_shapes import FlakeShape
    from arcas.structures.slab import Slab, SlabPurpose
    from arcas.structures.structure_config import (
        SlabBuildConfig,
        StructureConfig,
        SurfaceTaggingConfig,
    )
