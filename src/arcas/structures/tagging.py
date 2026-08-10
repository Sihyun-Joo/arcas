"""기존 adsorption DB 계보와 같은 top-height surface atom tagging."""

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
    """기존 DB와 같은 Cartesian top-height 규칙으로 tag 0/1을 붙인다.

    최상단 원자 높이에서 ``surface_height_A`` 이내인 원자를 top surface로 본다.
    기본값은 기존 adsorption DB와 동일한 2.5 Å이며 원자 수 clamp는 사용하지 않는다.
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
