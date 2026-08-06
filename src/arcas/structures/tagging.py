"""기존 adsorption DB 계보와 같은 top-height surface atom tagging."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from ase import Atoms


@dataclass(frozen=True, slots=True)
class SurfaceSidePolicy:
    """하나의 Slab purpose에서 tagging할 surface 방향."""

    enabled: bool
    tag_top: bool
    tag_bottom: bool


@dataclass(frozen=True, slots=True)
class SurfaceTaggingConfig:
    """상단/하단 Cartesian 높이 범위와 purpose별 방향 설정."""

    strategy: str
    surface_height_A: float
    purposes: Mapping[str, SurfaceSidePolicy]

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "SurfaceTaggingConfig":
        """``configs/structures/surface_tagging.yaml``을 읽는다."""

        from arcas.config import default_config_path, load_yaml_mapping

        source = (
            default_config_path("structures/surface_tagging.yaml")
            if path is None
            else Path(path)
        )
        document = load_yaml_mapping(source)
        values = document.get("surface_tagging")
        if not isinstance(values, dict):
            raise ValueError(f"YAML must contain a 'surface_tagging' mapping: {source}")
        purpose_values = values.get("purposes")
        if not isinstance(purpose_values, dict):
            raise ValueError(f"surface_tagging.purposes must be a mapping: {source}")
        policies: dict[str, SurfaceSidePolicy] = {}
        for purpose in ("adsorption", "gamma"):
            policy = purpose_values.get(purpose)
            if not isinstance(policy, dict):
                raise ValueError(f"missing surface tagging purpose {purpose!r}: {source}")
            policies[purpose] = SurfaceSidePolicy(
                enabled=bool(policy["enabled"]),
                tag_top=bool(policy["tag_top"]),
                tag_bottom=bool(policy["tag_bottom"]),
            )
        return cls(
            strategy=str(values["strategy"]),
            surface_height_A=float(values["surface_height_A"]),
            purposes=MappingProxyType(policies),
        )

    def __post_init__(self) -> None:
        object.__setattr__(self, "purposes", MappingProxyType(dict(self.purposes)))
        if self.strategy != "top_height":
            raise ValueError("the structure contract requires strategy='top_height'")
        if self.surface_height_A <= 0.0:
            raise ValueError("surface_height_A must be positive")

    def policy_for(self, purpose: str) -> SurfaceSidePolicy:
        """``adsorption`` 또는 ``gamma``의 독립적인 방향 정책을 반환한다."""

        try:
            return self.purposes[purpose]
        except KeyError as exc:
            raise ValueError(f"unknown slab purpose for tagging: {purpose!r}") from exc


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
