"""기판 위에 다른 구조(flake, 입자, slab)를 올린 결과 객체와 배치 설정."""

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

#: 원자별 구성 요소 배열(0 = 기판, 1 = 올린 구조). ARCAS ``tags``(표면 원자 표시)와 섞지 않는다.
COMPONENT_ARRAY = "component"
#: 원자별 원 구성 요소 객체 안에서의 index(slab_on_slab은 반복 전 Slab/SlabUnit 원자 index).
SOURCE_INDEX_ARRAY = "source_index"
SUBSTRATE = 0
OVERLAYER = 1

AnchorSpec = Union[str, int]


class AssemblyKind(str, Enum):
    """조립 종류."""

    FLAKE_ON_SLAB = "flake_on_slab"
    PARTICLE_ON_SLAB = "particle_on_slab"
    SLAB_ON_SLAB = "slab_on_slab"


@dataclass(frozen=True)
class Placement:
    """올린 구조를 기판 위 어디에, 어떤 방향으로, 얼마나 떨어뜨려 둘지.

    순서: (1) 올린 구조의 기준점과 기판 기준점(+ offset)을 같은 수직축 위에 둔다 → (2) 정렬 방향을 서로
    맞춘다 → (3) 그 축 둘레로 ``rotation_deg``만큼 더 돌린다 → (4) 높이를 맞춘다.

    입력값
    ------
    anchor_overlayer
        올린 구조의 기준점. ``"center"``(기본): 계면 원자 중 xy 중심에 가장 가까운 원자.
        ``"axis"``: flake 모양 중심축(:attr:`Flake.axis_xy`, 원자 위가 아니어도 됨). 0 이상 정수: 원자 index.
    anchor_substrate
        기판 기준점. ``"center"``(기본): 윗면 원자 중 cell 중심에 가장 가까운 원자. 0 이상 정수: 원자 index.
    offset_frac
        기판 기준점에서 기판 단위 cell(a/nx, b/ny) 분율만큼 옮긴 점에 축을 둔다. 예: hollow ``(1/3, 2/3)``.
    offset_xy_A
        추가 직교좌표 이동(Å).
    align_overlayer, align_substrate
        서로 평행하게 맞출 면내 방향. ``"shortest"``(기본), ``"a"``, ``"b"``, ``[u, v, w]``, ``(x, y)``
        (:func:`arcas.structures.inplane_frames.resolve_inplane_direction`).
    rotation_deg
        정렬 뒤 축 둘레 추가 반시계 회전(°). 회전각 scan은 이 값만 바꾼다(:func:`rotate_overlayer`).
    height_A
        계면 평균면 사이 거리(Å) = 올린 구조 아랫면 계면 원자 평균 z − 기판 윗면 계면 원자 평균 z.
    gap_A
        두 구조 사이 가장 가까운 원자 간 거리(Å). ``height_A``와 함께 줄 수 없다. 둘 다 ``None``이면 설정
        ``default_gap_A``를 간격으로 쓴다.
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
        # NaN·inf는 원자 좌표 전체를 NaN으로 만들고 image 검사도 통과시킨다(NaN < x는 거짓)
        for name in ("rotation_deg", "height_A", "gap_A"):
            value = getattr(self, name)
            if value is not None and not np.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.gap_A is not None and self.gap_A <= 0.0:
            raise ValueError("gap_A must be positive")
        for name, allowed in (("anchor_overlayer", ("center", "axis")), ("anchor_substrate", ("center",))):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (str, int, np.integer)):
                raise ValueError(f"{name} must be one of {allowed} or a non-negative atom index")
            if isinstance(value, str) and value not in allowed:
                raise ValueError(f"{name} must be one of {allowed} or a non-negative atom index")
            if not isinstance(value, str) and int(value) < 0:
                raise ValueError(f"{name} index must be non-negative")
        for name in ("offset_frac", "offset_xy_A"):
            values = tuple(getattr(self, name))
            if len(values) != 2 or not np.all(np.isfinite(np.asarray(values, dtype=float))):
                raise ValueError(f"{name} needs two finite numbers")
        for name in ("align_overlayer", "align_substrate"):
            try:
                # list로 받아도 tuple로 저장한다(frozen dataclass의 hash가 되게)
                object.__setattr__(self, name, check_direction_spec(getattr(self, name)))
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """metadata용 plain dict(JSON 가능). 정수는 정수로, 실수는 실수로 남겨 ``[uvw]``와 ``(x, y)``를 구분한다."""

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
        """:meth:`to_dict` 결과(예: ``metadata['placement']``)에서 같은 Placement를 되살린다.

        목록은 tuple로 되돌린다. 모르는 key가 있으면 ``TypeError``.
        """

        return cls(**{key: tuple(value) if isinstance(value, list) else value for key, value in values.items()})


def structure_lineage(structure: AtomicStructure) -> dict[str, Any]:
    """구성 요소 계보: 종류, ID, 부모 정보, 생성 metadata."""

    record: dict[str, Any] = {"structure_type": getattr(structure, "structure_type", type(structure).__name__)}
    for name in ("structure_id", "surface_id", "parent_structure_id", "bulk_id", "oriented_bulk_id", "miller", "t_idx"):
        value = getattr(structure, name, None)
        if value is not None:
            record[name] = list(value) if isinstance(value, tuple) else value
    if isinstance(structure, Slab):
        record.update(purpose=structure.purpose.value, repeat=list(structure.repeat), vacuum_A=structure.vacuum_A)
    record["metadata"] = dict(structure.metadata)
    return record


class Heterostructure(AtomicStructure):
    """기판(component 0) 위에 다른 구조(component 1)를 올린 구조. x/y/z PBC를 켠다.

    - 원자 순서: 기판 원자 전부 → 올린 구조 원자 전부. 각 구성 요소 안 순서는 원래대로다.
    - ``tags``와 기판 원자 배열(``atom_uid`` 등)은 기판 것을 그대로 두고, 올린 구조 원자의 tag는 0이다.
    - ``component``로 구성 요소를, ``source_index``로 원 구성 요소 안 index를 찾는다.
    - :meth:`substrate_atoms`, :meth:`overlayer_atoms`는 같은 cell의 단독 구조다(부착 에너지
      E(전체) − E(기판) − E(올린 구조) 계산용).
    - 조립에 쓴 구성 요소(``substrate``, ``overlayer``), ``placement``, 설정(``config``)과 add_on 인자
      (``options``)를 보관한다. :func:`~arcas.structures.assembly.rotate_overlayer`가 같은 조건으로 다시 조립한다.

    한계: 구성 요소는 둘(기판 + 올린 구조 하나)이다. 올린 구조의 윗면에는 표면 tag가 없다.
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
        """Heterostructure 객체를 만든다. 인자는 클래스 docstring을 참고한다."""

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
        """PBC와 구성 요소 배열을 검사한다."""

        super().validate()
        atoms = self._atoms
        if not np.all(atoms.pbc):
            raise ValueError("a heterostructure must have PBC enabled in x, y, and z")
        for name in (COMPONENT_ARRAY, SOURCE_INDEX_ARRAY):
            if name not in atoms.arrays:
                raise ValueError(f"heterostructure atoms must carry the {name!r} array")
        if set(np.unique(atoms.arrays[COMPONENT_ARRAY]).tolist()) != {SUBSTRATE, OVERLAYER}:
            raise ValueError("a heterostructure needs both substrate (0) and overlayer (1) atoms")

    @property
    def overlayer_indices(self) -> np.ndarray:
        """올린 구조 원자 index."""

        return np.flatnonzero(self._atoms.arrays[COMPONENT_ARRAY] == OVERLAYER)

    @property
    def substrate_indices(self) -> np.ndarray:
        """기판 원자 index."""

        return np.flatnonzero(self._atoms.arrays[COMPONENT_ARRAY] == SUBSTRATE)

    def substrate_atoms(self) -> Atoms:
        """같은 cell에 기판 원자만 남긴 ``Atoms``."""

        return self._atoms[self.substrate_indices]

    def overlayer_atoms(self) -> Atoms:
        """같은 cell에 올린 구조 원자만 남긴 ``Atoms``."""

        return self._atoms[self.overlayer_indices]

    def with_symbols(
        self, symbols: Sequence[str], *, metadata_update: Mapping[str, Any] | None = None
    ) -> "Heterostructure":
        """원소만 바꾼 새 Heterostructure(치환용).

        flake·입자 조립에서는 바뀐 원소를 ``source_index``로 구성 요소 객체에도 반영한다. 그래서
        :func:`rotate_overlayer`로 다시 조립해도 치환이 유지된다. slab_on_slab은 supercell image 하나만
        바꾼 것이므로 반복 전 구성 요소에 반영할 수 없다. 이때는 ``metadata['components_stale']``를 켜고,
        다시 조립을 거부한다.

        치환 기록(``metadata['substitutions']``)은 Heterostructure 전체 기록과 별도로, 원자가 실제로 바뀐 구성
        요소의 기존 기록 뒤에 이번 기록만 덧붙인다(조립 전 치환 기록은 유지된다).

        오류
        ----
        ``symbols`` 길이가 원자 수와 다르면 ``ValueError``. 바뀐 구성 요소에 ``with_symbols``가 없으면
        ``TypeError``.
        """

        atoms, metadata = replace_symbols(self._atoms, symbols, self.metadata, metadata_update)
        previous = list(self.metadata.get("substitutions", []))
        history = list(metadata.get("substitutions", []))
        added = history[len(previous):] if history[: len(previous)] == previous else history
        new_symbols = np.asarray(atoms.get_chemical_symbols(), dtype=str)
        old_symbols = np.asarray(self._atoms.get_chemical_symbols(), dtype=str)
        substrate, overlayer = self.substrate, self.overlayer
        if self.kind is AssemblyKind.SLAB_ON_SLAB:
            if np.any(new_symbols != old_symbols):
                metadata["components_stale"] = True
        else:
            source = self._atoms.arrays[SOURCE_INDEX_ARRAY]
            for component, current in ((OVERLAYER, overlayer), (SUBSTRATE, substrate)):
                picked = np.flatnonzero(self._atoms.arrays[COMPONENT_ARRAY] == component)
                if not np.any(new_symbols[picked] != old_symbols[picked]):
                    continue
                ordered = np.asarray(current.to_atoms().get_chemical_symbols(), dtype=object)
                ordered[source[picked]] = new_symbols[picked]
                # 구성 요소 자신의 치환 기록(조립 전 치환 포함)에 이번에 더해진 기록만 덧붙인다
                carried = {"substitutions": [*current.metadata.get("substitutions", []), *added]}
                if not hasattr(current, "with_symbols"):
                    raise TypeError(f"cannot apply substitutions to a {type(current).__name__} component")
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
