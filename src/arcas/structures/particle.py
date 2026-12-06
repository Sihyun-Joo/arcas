"""Bulk에서 잘라 낸 3차원 입자 구조 객체."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure, composition_of, replace_symbols
from arcas.structures.inplane_frames import pick_shortest, reduced_basis
from arcas.structures.millers import miller_normal, reduce_integer_vector

#: 접촉면(xy) 격자 벡터 판정: |z| ≤ 이 값 × 길이(부동소수 비교용).
_INPLANE_EPS = 1e-6
#: xy 면의 Miller 지수를 정수비로 찾을 때 허용하는 분모 상한(수치 탐색 범위).
_MAX_DENOMINATOR = 100
#: 접촉면 격자 벡터 나열 개수 상한(메모리 보호). 넘으면 지수가 너무 큰 면이라는 오류를 낸다.
_MAX_ENUMERATED = 4_000_000


def _plane_miller(cell: np.ndarray) -> np.ndarray:
    """xy 면의 conventional Miller 지수(서로소 정수). z = h·b*이므로 h ∝ (a_z, b_z, c_z)다.

    격자면이 아니면(정수비로 나타낼 수 없으면) ``ValueError``.
    """

    from fractions import Fraction
    from math import lcm

    w = np.asarray(cell, dtype=float)[:, 2]
    w = w / np.abs(w).max()
    ratios = [Fraction(float(v)).limit_denominator(_MAX_DENOMINATOR) for v in w]
    scale = lcm(*(r.denominator for r in ratios))
    h = np.array(reduce_integer_vector(tuple(int(r * scale) for r in ratios)))
    if np.linalg.norm(np.cross(h / np.linalg.norm(h), w / np.linalg.norm(w))) > _INPLANE_EPS:
        raise ValueError(
            f"the xy plane is not a lattice plane of the particle, or its Miller index exceeds {_MAX_DENOMINATOR}; "
            "orient it on a facet (contact_facet) or use an (x, y) direction"
        )
    return h


def contact_plane_basis(conventional_cell: np.ndarray, centering_vectors: np.ndarray) -> np.ndarray:
    """xy 면(접촉면)에 놓인 결정 원시 격자 벡터의 축소 기저 ``(2, 3)``.

    입력값
    ------
    conventional_cell
        행 = conventional a, b, c(현재 좌표계).
    centering_vectors
        conventional cell의 centering 병진(직교좌표, ``(k, 3)``, 0 벡터 제외). 원시 격자 = conventional 정수
        조합 + centering.

    기능
    ----
    1. xy 면의 Miller 지수 h를 구한다. 정수 벡터 eᵢ × h는 그 면에 놓인 conventional 격자 벡터이고, 면 위 격자
       벡터의 길이 척도를 준다.
    2. 그 길이를 덮는 정수 범위에서 conventional 정수 조합 + centering을 나열해 z 성분이 0인 벡터 중 가장 짧은 것과
       그와 나란하지 않은 가장 짧은 것(2차원 격자의 기저)을 고른다.
    3. Lagrange–Gauss 축소 후 a는 :func:`~arcas.structures.inplane_frames.pick_shortest` 규칙(격자 방향과 무관)을
       따른다. 기판 쪽 ``"shortest"``도 같은 규칙이라, 같은 격자면끼리는 기본 정렬에서 정합이 된다.

    오류
    ----
    xy 면이 격자면이 아니면(접촉면이 정해지지 않은 구 등), 또는 지수가 너무 커 나열 범위가 상한을 넘으면
    ``ValueError``.
    """

    cell = np.asarray(conventional_cell, dtype=float)
    h = _plane_miller(cell)
    generators = [np.cross(np.eye(3, dtype=int)[i], h) @ cell for i in range(3)]
    reach = max(float(np.linalg.norm(g)) for g in generators)
    widths = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)  # 축별 격자면 간격
    span = int(np.ceil(reach / widths.min())) + 1
    extras = np.vstack([np.zeros((1, 3)), np.asarray(centering_vectors, dtype=float).reshape(-1, 3)])
    if (2 * span + 1) ** 3 * len(extras) > _MAX_ENUMERATED:
        raise ValueError(f"the contact plane {tuple(int(v) for v in h)} has too high an index to find its lattice")
    steps = np.arange(-span, span + 1)
    grid = np.array(np.meshgrid(steps, steps, steps, indexing="ij")).reshape(3, -1).T
    vectors = ((grid @ cell)[:, None, :] + extras[None]).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    flat = vectors[(lengths > _INPLANE_EPS) & (np.abs(vectors[:, 2]) <= _INPLANE_EPS * np.maximum(lengths, 1.0))]
    order = np.argsort(np.linalg.norm(flat, axis=1), kind="stable")
    first = flat[order[0]]
    second = next(
        v for v in flat[order[1:]] if abs(first[0] * v[1] - first[1] * v[0]) > _INPLANE_EPS * float(v @ v)
    )
    basis = reduced_basis(np.array([first[:2], second[:2]]))
    a = pick_shortest([basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1]])
    b = basis[1] if abs(a @ basis[0]) > abs(a @ basis[1]) else basis[0]
    if a[0] * b[1] - a[1] * b[0] < 0.0:
        b = -b
    return np.array([[a[0], a[1], 0.0], [b[0], b[1], 0.0]])


def _rotation_onto(vector: np.ndarray, target: np.ndarray) -> np.ndarray:
    """단위 벡터 ``vector``를 ``target``으로 보내는 최소 회전 행렬(Rodrigues 공식)."""

    v = vector / np.linalg.norm(vector)
    t = target / np.linalg.norm(target)
    cross = np.cross(v, t)
    sine, cosine = float(np.linalg.norm(cross)), float(v @ t)
    if sine < 1e-12:
        if cosine > 0:
            return np.eye(3)
        # 반대 방향: v에 수직인 축 둘레 180°
        axis = np.cross(v, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(v, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    k = cross / sine
    skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + sine * skew + (1.0 - cosine) * skew @ skew


class Particle(AtomicStructure):
    """Bulk에서 잘라 진공 상자에 담은 입자. x/y/z PBC는 켠다.

    - ``conventional_cell``: 작업 conventional a, b, c(현재 좌표계). 접촉면에 맞춰 돌리면 함께 돈다.
    - ``planes``: 자른 면. 항목마다 ``miller``, ``family``, ``normal``(현재 좌표계 바깥 법선),
      ``distance_A``(실제 자른 거리), ``requested_distance_A``.
    - ``center``: 자르기 중심(상자 좌표, Å).
    - ``facet_tolerance_A``: 면 위 원자 판정 폭(:meth:`facet_atom_counts`, 설정값).
    - ``centering_vectors``: conventional cell의 centering 병진(직교좌표, 현재 좌표계). 접촉면 격자
      (:attr:`frame_cell`)를 원시 격자로 정하는 데 쓴다. 비면 conventional 격자로 본다.
    """

    structure_type = "particle"

    def __init__(
        self,
        atoms: Atoms,
        *,
        conventional_cell: np.ndarray,
        center: Sequence[float],
        facet_tolerance_A: float,
        planes: Sequence[Mapping[str, Any]] = (),
        centering_vectors: np.ndarray | None = None,
        particle_id: str | None = None,
        bulk_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        check: bool = True,
    ) -> None:
        """Particle 객체를 만든다. 인자는 클래스 docstring을 참고한다."""

        super().__init__(atoms, structure_id=particle_id, metadata=metadata)
        self.particle_id = particle_id
        self.bulk_id = bulk_id
        self.conventional_cell = np.array(conventional_cell, dtype=float).reshape(3, 3)
        self.center = np.asarray(center, dtype=float).reshape(3)
        self.facet_tolerance_A = float(facet_tolerance_A)
        self.centering_vectors = (
            np.zeros((0, 3)) if centering_vectors is None else np.asarray(centering_vectors, dtype=float).reshape(-1, 3)
        )
        self.planes = tuple(
            {
                "miller": tuple(int(v) for v in plane["miller"]),
                "family": tuple(int(v) for v in plane.get("family", plane["miller"])),
                "normal": np.asarray(plane["normal"], dtype=float),
                "distance_A": float(plane["distance_A"]),
                "requested_distance_A": float(plane.get("requested_distance_A", plane["distance_A"])),
            }
            for plane in planes
        )
        if check:
            self.validate()

    def validate(self) -> None:
        """공통 검사와 PBC 검사."""

        super().validate()
        if not np.all(self._atoms.pbc):
            raise ValueError("a particle is stored in a vacuum box with PBC enabled in x, y, and z")

    @property
    def composition(self) -> dict[str, int]:
        """원소별 개수."""

        return composition_of(self._atoms.get_chemical_symbols())

    @property
    def frame_cell(self) -> np.ndarray:
        """방향 지정 ``"a"``, ``"b"``, ``"shortest"``용 frame: 접촉면(xy) 원시 격자의 축소 기저 a, b + z.

        flake·slab의 frame과 같은 뜻(면내 격자 벡터)이다. a는 :func:`~arcas.structures.inplane_frames.pick_shortest`
        규칙의 최단 면내 격자 벡터라, 기본 정렬 ``"shortest"``/``"shortest"``가 원자열 방향을 맞춘다
        (:func:`contact_plane_basis`). xy가 격자면이 아니면 ``ValueError``.
        """

        basis = contact_plane_basis(self.conventional_cell, self.centering_vectors)
        return np.vstack([basis, [0.0, 0.0, 1.0]])

    # ------------------------------------------------------------------ 면
    def facet_normal(self, miller: Sequence[int]) -> np.ndarray:
        """Miller 면의 현재 좌표계 바깥 법선(단위 벡터)."""

        return miller_normal(miller, self.conventional_cell)

    def facet_atom_counts(self) -> dict[tuple[int, int, int], int]:
        """자른 면마다, 그 법선 방향으로 가장 바깥 원자에서 ``facet_tolerance_A`` 안에 있는 원자 수."""

        positions = self._atoms.positions - self.center
        counts = {}
        for plane in self.planes:
            projection = positions @ plane["normal"]
            counts[plane["miller"]] = int(np.sum(projection >= projection.max() - self.facet_tolerance_A))
        return counts

    def largest_facet(self) -> tuple[int, int, int] | None:
        """원자가 가장 많이 놓인 면. 면이 없으면(구) ``None``. 동률이면 Miller 순서로 앞선 것."""

        counts = self.facet_atom_counts()
        if not counts:
            return None
        best = max(counts.values())
        return min(m for m, c in counts.items() if c == best)

    def oriented_for_contact(self, miller: Sequence[int] | None) -> "Particle":
        """접촉면 ``miller``의 바깥 법선이 −z를 보도록 돌린 새 Particle(회전 중심 ``center``).

        ``None``이면 :meth:`largest_facet`. 면이 없는 구는 그대로 둔다. conventional cell·면 법선도 함께
        돌고, ``metadata['contact_facet']``에 기록한다. 이미 그 면이 −z를 보면 회전은 항등이다.
        """

        facet = self.largest_facet() if miller is None else tuple(int(v) for v in miller)
        rotation = (
            np.eye(3)
            if facet is None
            else _rotation_onto(self.facet_normal(facet), np.array([0.0, 0.0, -1.0]))
        )
        atoms = self._atoms.copy()
        atoms.positions = (atoms.positions - self.center) @ rotation.T + self.center
        metadata = dict(self.metadata)
        metadata["contact_facet"] = None if facet is None else list(facet)
        return Particle(
            atoms,
            conventional_cell=self.conventional_cell @ rotation.T,
            center=self.center,
            facet_tolerance_A=self.facet_tolerance_A,
            planes=[{**plane, "normal": rotation @ plane["normal"]} for plane in self.planes],
            centering_vectors=self.centering_vectors @ rotation.T,
            bulk_id=self.bulk_id,
            metadata=metadata,
        )

    def with_symbols(
        self, symbols: Sequence[str], *, metadata_update: Mapping[str, Any] | None = None
    ) -> "Particle":
        """원소만 바꾼 새 Particle(치환용)."""

        atoms, metadata = replace_symbols(self._atoms, symbols, self.metadata, metadata_update)
        return Particle(
            atoms,
            conventional_cell=self.conventional_cell,
            center=self.center,
            facet_tolerance_A=self.facet_tolerance_A,
            planes=self.planes,
            centering_vectors=self.centering_vectors,
            bulk_id=self.bulk_id,
            metadata=metadata,
        )
