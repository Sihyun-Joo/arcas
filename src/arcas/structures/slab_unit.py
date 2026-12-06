"""Termination은 정해졌지만 tiling과 vacuum은 아직 적용하지 않은 표면 구조."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from ase import Atoms

from arcas.structures.base import AtomicStructure


class SlabUnit(AtomicStructure):
    """하나의 termination을 나타내는 slab 생성 직전 구조.

    구조 조건
    ---------
    - a 벡터는 Cartesian +x 방향이다.
    - b 벡터는 xy 평면에 있고 ``b_y > 0``이다.
    - ``a × b``로 계산한 표면 법선은 +z 방향이다.
    - ``c_z > 0``이다.
    - x/y 방향 PBC는 켜고 z 방향 PBC는 끈다.
    - 원자는 천장 ``z = c_z``를 넘지 않으며 최상단 여유는 validation 설정 이내다.
    - ``mid_gap``은 최상단 원자와 천장 사이의 간격을 허용한다.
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
        """SlabUnit 객체를 만든다.

        입력값
        ------
        atoms
            termination이 정해진 ASE ``Atoms``. vacuum이 없어야 한다.
        surface_id
            이 surface의 ID. 예: ``mp-103_h1k1l0_c1``. 값을 부여하려면
            ``bulk_id``도 반드시 있어야 한다.
        bulk_id
            최초 부모 bulk의 ID.
        oriented_bulk_id
            바로 이전 단계인 OrientedBulk의 ID.
        miller
            ``(h, k, l)`` 형태의 Miller index.
        t_idx
            동일 OrientedBulk 안에서의 termination 번호. 1부터 시작한다.
        shift
            termination scan이 선택한 절단 위치의 fractional c 좌표.
            ``mid_gap``과 ``layer_top``의 의미는 metadata의 ``termination_scan``으로 구분한다.
        metadata
            위 필드 외에 보존할 추가 정보.
        check
            ``True``이면 생성 즉시 좌표계와 PBC 조건을 검사한다. 외부 입력에는
            ``True`` 사용을 권장한다. 이미 별도로 검사한 내부 코드만 ``False``를
            사용할 수 있다.

        반환값
        ------
        새 ``SlabUnit`` 객체. Python의 ``__init__``이므로 직접 반환되는 값은 없다.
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
        self.miller = tuple(int(value) for value in miller) if miller is not None else None
        self.t_idx = t_idx
        self.shift = float(shift) if shift is not None else None

        if check:
            self.validate()

    def validate(self) -> None:
        """SlabUnit의 정준 좌표계, PBC, 천장과 최상단 여유를 검사한다.

        문제가 없으면 아무 값도 반환하지 않는다. 조건을 위반하면 원인을 설명하는
        ``ValueError``가 발생한다.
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
        """현재 SlabUnit으로 adsorption 또는 gamma Slab을 만든다.

        입력값
        ------
        purpose
            ``SlabPurpose.ADSORPTION`` 또는 ``SlabPurpose.GAMMA``.
            문자열 ``"adsorption"`` 또는 ``"gamma"``도 사용할 수 있다.
        config
            최소 xy 길이, 최소 slab 두께, vacuum 크기. ``None``이면
            ``SlabBuildConfig``의 기본값 8 Å, 10 Å, 15 Å를 사용한다.
        tagging_config
            surface tagging YAML을 읽은 설정. ``None``이면 기본 설정을 사용한다.
        tag_surface
            ``True``이면 생성 직후 기존 DB와 같은 top-height tag를 붙인다.

        반환값
        ------
        tiling과 vacuum이 적용된 새 :class:`Slab` 객체.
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
        """이 SlabUnit에서 유한 크기 flake를 자른다.

        :func:`arcas.structures.flake_builder.build_flake`에 인자를 그대로 넘기는 편의 메서드다.
        ``shape``는 :mod:`arcas.structures.flake_shapes`의 모양 객체, ``options``는 두께·조성·뒤집기 등이다.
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
