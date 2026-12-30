"""Surface atom tagging based on top-height surface atoms, similar to existing adsorption database
tracking.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from arcas.structures.structure_config import SurfaceTaggingConfig


def tag_surface_atoms(
    slab_atoms: Atoms,
    *,
    purpose: str,
    config: SurfaceTaggingConfig | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """Tag atoms with 0/1 following the same Cartesian top-height rule as the existing database.

    Considers atoms within ``surface_height_A`` of the topmost atom as part of the top surface.
    The default value is 2.5 Å, matching the existing adsorption database, and atom counting
    clamping is not applied.
    """

    cfg = config or SurfaceTaggingConfig.from_yaml()
    policy = cfg.policy_for(purpose)
    output = slab_atoms.copy()
    if not policy.enabled:
        output.set_tags(np.zeros(len(output), dtype=int))
        return output, {
            "surface_tagging_requested": cfg.strategy,
            "surface_tagging_applied": "disabled",
        }

    tags = _height_tags(
        output,
        depth_A=cfg.surface_height_A,
        tag_top=policy.tag_top,
        tag_bottom=policy.tag_bottom,
    )
    output.set_tags(tags)
    return output, {
        "surface_tagging_requested": cfg.strategy,
        "surface_tagging_applied": cfg.strategy,
        "surface_tagging_surface_height_A": cfg.surface_height_A,
        "surface_tagging_tag_top": policy.tag_top,
        "surface_tagging_tag_bottom": policy.tag_bottom,
    }


def _height_tags(
    atoms: Atoms,
    *,
    depth_A: float,
    tag_top: bool,
    tag_bottom: bool,
) -> np.ndarray:
    z = atoms.positions[:, 2]
    tags = np.zeros(len(atoms), dtype=int)
    if tag_top:
        tags[z >= float(z.max()) - depth_A] = 1
    if tag_bottom:
        tags[z <= float(z.min()) + depth_A] = 1
    return tags
