"""Flake의 면내 모양(2차원 영역).

모든 모양은 자기 중심을 원점에 두고, 기준 방향을 +x로 둔 "모양 좌표"에서 정의한다.
flake builder가 기준 방향을 결정 방향(예: 최근접 원자 방향)에 맞춰 돌린 뒤 이 영역 안의
기준 원자를 고른다.

| 모양 | 크기 인자 | 기준 방향(+x)에 놓이는 것 | 회전 대칭 차수 |
| --- | --- | --- | --- |
| :class:`Circle` | 반지름 | (없음) | 연속(0으로 표기) |
| :class:`Hexagon` | 외접원 반지름 | 꼭짓점 | 6 |
| :class:`Triangle` | 외접원 반지름 | 꼭짓점 | 3 |
| :class:`Square` | 한 변 | 변의 법선 | 4 |
| :class:`Rectangle` | 가로(x), 세로(y) | 가로 변의 방향 | 2 (정사각형이면 4) |
| :class:`Polygon` | 꼭짓점 목록(볼록) | 사용자 정의 | 꼭짓점에서 계산 |

육각 격자에서 ``Hexagon``의 꼭짓점을 최근접 방향에 두면 여섯 변이 모두 조밀 원자열과 나란하다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from arcas.structures.inplane_frames import rotation_matrix_2d


def _positive_length(value: float, name: str) -> None:
    """모양 크기는 양의 유한수여야 한다(NaN·inf는 조용히 잘못된 flake를 만든다)."""

    if not np.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


def _regular_vertices(n: int, radius: float) -> np.ndarray:
    angles = 2.0 * np.pi * np.arange(n) / n
    return radius * np.c_[np.cos(angles), np.sin(angles)]


def _convex_contains(vertices: np.ndarray, xy: np.ndarray, tolerance: float) -> np.ndarray:
    """볼록 다각형(반시계 꼭짓점)을 ``tolerance``만큼 바깥으로 넓힌 영역 안의 점."""

    inside = np.ones(len(xy), dtype=bool)
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        edge = end - start
        outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
        inside &= (xy - start) @ outward <= tolerance
    return inside


def _rotational_order(vertices: np.ndarray, tolerance: float = 1e-6) -> int:
    """꼭짓점 집합을 자기 자신에 겹치는 가장 큰 회전 차수 n (360°/n 회전)."""

    centered = vertices - vertices.mean(axis=0)
    for n in range(len(vertices), 1, -1):
        rotated = centered @ rotation_matrix_2d(360.0 / n).T
        distance = np.linalg.norm(rotated[:, None, :] - centered[None, :, :], axis=2)
        if np.all(distance.min(axis=1) < tolerance * max(1.0, np.abs(centered).max())):
            return n
    return 1


class FlakeShape:
    """모든 flake 모양의 공통 인터페이스."""

    name = "shape"

    def vertices(self) -> np.ndarray | None:
        """볼록 다각형이면 반시계 꼭짓점 ``(n, 2)``, 원이면 ``None``."""

        raise NotImplementedError

    def contains(self, xy: np.ndarray, *, tolerance: float = 0.0) -> np.ndarray:
        """모양 좌표의 점 ``xy (n, 2)``가 경계를 ``tolerance``(Å)만큼 넓힌 영역 안에 있는지."""

        vertices = self.vertices()
        return _convex_contains(vertices, np.asarray(xy, dtype=float), tolerance)

    @property
    def circumradius(self) -> float:
        """중심에서 가장 먼 경계까지 거리(Å)."""

        return float(np.linalg.norm(self.vertices(), axis=1).max())

    @property
    def rotational_order(self) -> int:
        """윤곽의 회전 대칭 차수. 원은 0(연속 대칭)."""

        return _rotational_order(self.vertices())

    def describe(self) -> dict[str, Any]:
        """metadata에 저장할 plain dict."""

        raise NotImplementedError


@dataclass(frozen=True)
class Circle(FlakeShape):
    """반지름 ``radius_A``(Å)의 원."""

    radius_A: float
    name = "circle"

    def __post_init__(self) -> None:
        _positive_length(self.radius_A, "radius_A")

    def vertices(self) -> None:
        return None

    def contains(self, xy: np.ndarray, *, tolerance: float = 0.0) -> np.ndarray:
        return np.linalg.norm(np.asarray(xy, dtype=float), axis=1) <= self.radius_A + tolerance

    @property
    def circumradius(self) -> float:
        return float(self.radius_A)

    @property
    def rotational_order(self) -> int:
        return 0

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "radius_A": float(self.radius_A)}


@dataclass(frozen=True)
class Hexagon(FlakeShape):
    """외접원 반지름 ``radius_A``(Å)의 정육각형. 꼭짓점 하나가 +x에 있다."""

    radius_A: float
    name = "hexagon"

    def __post_init__(self) -> None:
        _positive_length(self.radius_A, "radius_A")

    def vertices(self) -> np.ndarray:
        return _regular_vertices(6, self.radius_A)

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "radius_A": float(self.radius_A)}


@dataclass(frozen=True)
class Triangle(FlakeShape):
    """외접원 반지름 ``radius_A``(Å)의 정삼각형. 꼭짓점 하나가 +x에 있다."""

    radius_A: float
    name = "triangle"

    def __post_init__(self) -> None:
        _positive_length(self.radius_A, "radius_A")

    def vertices(self) -> np.ndarray:
        return _regular_vertices(3, self.radius_A)

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "radius_A": float(self.radius_A)}


@dataclass(frozen=True)
class Rectangle(FlakeShape):
    """가로 ``length_x_A``(+x 방향), 세로 ``length_y_A``(Å)의 직사각형."""

    length_x_A: float
    length_y_A: float
    name = "rectangle"

    def __post_init__(self) -> None:
        _positive_length(self.length_x_A, "length_x_A")
        _positive_length(self.length_y_A, "length_y_A")

    def vertices(self) -> np.ndarray:
        hx, hy = self.length_x_A / 2.0, self.length_y_A / 2.0
        return np.array([[hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])

    def describe(self) -> dict[str, Any]:
        return {
            "shape": self.name,
            "length_x_A": float(self.length_x_A),
            "length_y_A": float(self.length_y_A),
        }


@dataclass(frozen=True)
class Square(FlakeShape):
    """한 변 ``side_A``(Å)의 정사각형. 변이 x, y축과 나란하다."""

    side_A: float
    name = "square"

    def __post_init__(self) -> None:
        _positive_length(self.side_A, "side_A")

    def vertices(self) -> np.ndarray:
        h = self.side_A / 2.0
        return np.array([[h, -h], [h, h], [-h, h], [-h, -h]])

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "side_A": float(self.side_A)}


@dataclass(frozen=True)
class Polygon(FlakeShape):
    """사용자가 꼭짓점을 준 볼록 다각형. 좌표는 모양 중심 기준(Å)이고 순서는 상관없다."""

    points: tuple[tuple[float, float], ...]
    name = "polygon"

    def __post_init__(self) -> None:
        from scipy.spatial import ConvexHull

        points = np.asarray(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError("polygon needs at least three (x, y) points")
        if not np.all(np.isfinite(points)):
            raise ValueError("polygon points must be finite")
        try:
            hull = ConvexHull(points)
        except Exception as exc:  # scipy QhullError: 한 직선 위의 점 등
            raise ValueError("polygon points must span a two-dimensional convex polygon") from exc
        if len(hull.vertices) != len(points):
            raise ValueError("polygon points must be the vertices of a convex polygon")
        object.__setattr__(self, "points", tuple(map(tuple, points[hull.vertices].tolist())))

    def vertices(self) -> np.ndarray:
        return np.asarray(self.points, dtype=float)

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "points": [list(p) for p in self.points]}
