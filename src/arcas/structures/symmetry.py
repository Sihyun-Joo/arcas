"""Space-group analysis setup and classification function shared across all structural steps."""

from __future__ import annotations

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from arcas.structures.structure_config import BulkConfig


def make_spacegroup_analyzer(
    structure: Structure,
    *,
    config: BulkConfig | None = None,
) -> SpacegroupAnalyzer:
    """Return a Pymatgen analyzer with common YAML tolerance applied.

    Parameters
    ----------
    structure
        A Pymatgen ``Structure`` for analyzing space group or symmetry.
    config
        Configuration with symprec_A and angle_tolerance_deg; if None, reads from
        configs/structures/bulk.yaml.

    Returns
    -------
    Accepts both length and angle tolerances explicitly
    :class:`pymatgen.symmetry.analyzer.SpacegroupAnalyzer`.

    This function ensures that Pymatgen's internal default angle tolerance is not mixed across
    different paths.
    """

    cfg = config or BulkConfig.from_yaml()
    return SpacegroupAnalyzer(
        structure,
        symprec=float(cfg.symprec_A),
        angle_tolerance=float(cfg.angle_tolerance_deg),
    )
