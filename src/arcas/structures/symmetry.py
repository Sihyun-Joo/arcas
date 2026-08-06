"""모든 구조 단계가 공유하는 space-group 분석 설정과 판정 함수."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def make_spacegroup_analyzer(
    structure: Structure,
    *,
    config: "BulkConfig | None" = None,
) -> SpacegroupAnalyzer:
    """공통 YAML tolerance가 적용된 Pymatgen 분석기를 만든다.

    입력값
    ------
    structure
        space group 또는 symmetry를 분석할 Pymatgen ``Structure``.
    config
        ``symprec_A``와 ``angle_tolerance_deg``가 들어 있는 설정. ``None``이면
        ``configs/structures/bulk.yaml``을 읽는다.

    반환값
    ------
    길이 tolerance와 각도 tolerance를 모두 명시적으로 받은
    :class:`pymatgen.symmetry.analyzer.SpacegroupAnalyzer`.

    이 함수를 거치게 하면 Pymatgen의 숨은 기본 각도 tolerance가 경로마다 섞이지 않는다.
    """

    from arcas.structures.bulk import BulkConfig

    cfg = config or BulkConfig.from_yaml()
    return SpacegroupAnalyzer(
        structure,
        symprec=float(cfg.symprec_A),
        angle_tolerance=float(cfg.angle_tolerance_deg),
    )


if TYPE_CHECKING:
    from arcas.structures.bulk import BulkConfig
