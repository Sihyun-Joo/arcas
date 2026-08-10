"""부모 Slab과 흡착종 배치 한 개를 나타내는 ARCAS 구조 객체."""

from __future__ import annotations

from typing import Any, Mapping, TYPE_CHECKING

import numpy as np
from ase import Atoms

from arcas.adsorption.adsorbate import Adsorbate
from arcas.adsorption.adsorption_config import PlacementConfig
from arcas.structures import Slab, SlabPurpose
from arcas.structures.base import AtomicStructure


class AdsorbateSlab(AtomicStructure):
    """재현 가능한 단일 adsorption configuration.

    입력값
    ------
    atoms
        부모 Slab 원자 뒤에 adsorbate 원자를 붙인 ASE ``Atoms``입니다. Slab tag
        ``0/1``은 유지되고 adsorbate에는 ``tag=2``가 있어야 합니다.
    parent_slab
        구조를 만들 때 사용한 원본 ARCAS Slab입니다.
    adsorbate
        배치한 원본 Adsorbate입니다.
    provenance
        site, 회전, 법선 이동량을 담아 구조를 다시 만들 수 있는 기록입니다.
    placement_config
        vacuum과 geometry 검증 기준입니다. 실행에서 읽은 같은 immutable 설정을
        전달하는 것을 권장합니다.
    adsorbate_slab_id
        아직 ID를 만들지 않은 메모리 구조에는 ``None``을 사용할 수 있습니다.
    metadata
        위 provenance 외에 사용자가 보존할 추가 정보입니다.
    check
        ``True``이면 생성 즉시 부모 구조, tag, 높이와 잔여 vacuum을 검사합니다.

    PBC 정책
    --------
    legacy adsorption 계산 계약을 따라 완성된 AdsorbateSlab은 항상
    ``[True, True, False]``입니다. 부모 clean Slab은 ``[True, True, True]``를 유지하므로
    둘의 PBC가 다른 것은 의도적입니다. cell과 부모 Slab 원자 좌표는 바꾸지 않습니다.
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
            raise ValueError("AdsorbateSlab requires a parent Slab with purpose='adsorption'")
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
        """결합 구조 앞부분을 차지하는 부모 Slab 원자 수를 반환한다."""

        return len(self.parent_slab)

    @property
    def adsorbate_atom_count(self) -> int:
        """tag=2여야 하는 흡착종 원자 수를 반환한다."""

        return len(self.adsorbate)

    def validate(self) -> None:
        """부모 보존, tag와 z 잔여 vacuum을 검사한다.

        입력과 출력은 없으며, 계약을 만족하면 그대로 종료합니다. 문제가 있으면 어떤
        계약이 깨졌는지 설명하는 ``ValueError``를 냅니다.

        흡착종이 slab 최상단보다 위인지는 검사하지 않습니다. legacy production에 없는
        조건이라 2026-08-06에 삭제했습니다.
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

        # legacy production(`adslab_v1.AdsorbateSlabConfig.place_adsorbate_on_site`)은
        # 흡착종이 slab 최상단보다 위에 있는지 검사하지 않는다. corrugated surface에서
        # 낮은 tagged site에 정상적으로 배치된 구조까지 거부하게 되므로 ARCAS도 이
        # global top gate를 두지 않는다. 실제 겹침은 아래 clearance/periodic-image
        # 검사(`adsorption_validation.py`)가 covalent radius 기준으로 판정한다.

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
