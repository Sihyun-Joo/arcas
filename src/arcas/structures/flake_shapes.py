"""In-plane shape of a flake (2D region).

All shapes are defined in "shape coordinates" with the center at the origin and the reference
direction along +x. The flake builder rotates the reference direction to align with the
designated direction (e.g., toward the nearest atom) and then selects a reference atom within
the defined region.

| Shape | Size parameter | Alignment with +x | Rotational order |
| --- | --- | --- | --- |
| :class:`Circle` | Radius | None | Continuous (denoted by 0) |
| :class:`Hexagon` | Circumradius | Vertex | 6 |
| :class:`Triangle` | Circumradius | Vertex | 3 |
| :class:`Square` | Side length | Edge normal | 4 |
| :class:`Rectangle` | Width (x), height (y) | Horizontal edge | 2 (4 for a square) |
| :class:`Polygon` | Vertices of a convex polygon | User-defined | Computed from vertices |

When the vertices of ``Hexagon`` are placed along the nearest-neighbor direction in a hexagonal
lattice, all six edges are parallel to dense atomic rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from arcas.structures.inplane_frames import rotation_matrix_2d


def _positive_length(value: float, name: str) -> None:
    """Return a positive finite number; NaN or inf silently creates an invalid flake."""

    if not np.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")


def _regular_vertices(n: int, radius: float) -> np.ndarray:
    angles = 2.0 * np.pi * np.arange(n) / n
    return radius * np.c_[np.cos(angles), np.sin(angles)]


def _convex_contains(
    vertices: np.ndarray, xy: np.ndarray, tolerance: float
) -> np.ndarray:
    """Return the points within the expanded region of a convex polygon (with vertices ordered
    counterclockwise) by a tolerance amount.
    """

    inside = np.ones(len(xy), dtype=bool)
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        edge = end - start
        outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
        inside &= (xy - start) @ outward <= tolerance
    return inside


def _rotational_order(vertices: np.ndarray, tolerance: float = 1e-6) -> int:
    """Return the largest rotational symmetry order n (such that a 360°/n rotation maps the vertex set
    onto itself).
    """

    centered = vertices - vertices.mean(axis=0)
    for n in range(len(vertices), 1, -1):
        rotated = centered @ rotation_matrix_2d(360.0 / n).T
        distance = np.linalg.norm(rotated[:, None, :] - centered[None, :, :], axis=2)
        if np.all(distance.min(axis=1) < tolerance * max(1.0, np.abs(centered).max())):
            return n
    return 1


class FlakeShape:
    """Common interface for all flake-shaped structures."""

    name = "shape"

    def vertices(self) -> np.ndarray | None:
        """Return the vertices of a convex polygon in counter-clockwise order as ``(n, 2)``, or None for a
        circle.
        """

        raise NotImplementedError

    def contains(self, xy: np.ndarray, *, tolerance: float = 0.0) -> np.ndarray:
        """Check whether points in the shape coordinates `xy (n, 2)` lie within a region expanded by
        `tolerance` (Å) from the boundary.
        """

        vertices = self.vertices()
        return _convex_contains(vertices, np.asarray(xy, dtype=float), tolerance)

    @property
    def circumradius(self) -> float:
        """Return the distance from the center to the farthest boundary (Å)."""

        return float(np.linalg.norm(self.vertices(), axis=1).max())

    @property
    def rotational_order(self) -> int:
        """Return the rotational symmetry number of the outline. A circle has 0 (continuous symmetry)."""

        return _rotational_order(self.vertices())

    def describe(self) -> dict[str, Any]:
        """Return a plain dict to be stored in metadata."""

        raise NotImplementedError


@dataclass(frozen=True)
class Circle(FlakeShape):
    """A circle with radius ``radius_A`` (Å)."""

    radius_A: float
    name = "circle"

    def __post_init__(self) -> None:
        _positive_length(self.radius_A, "radius_A")

    def vertices(self) -> None:
        return None

    def contains(self, xy: np.ndarray, *, tolerance: float = 0.0) -> np.ndarray:
        return (
            np.linalg.norm(np.asarray(xy, dtype=float), axis=1)
            <= self.radius_A + tolerance
        )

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
    """A hexagonal slab with circumradius ``radius_A`` (Å) and one vertex located at +x."""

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
    """Equilateral triangle with circumradius ``radius_A``(Å) and one vertex at +x."""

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
    """A rectangular slab with length ``length_x_A`` in the +x direction and length ``length_y_A`` in
    Å.
    """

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
    """A square slab with side length ``side_A`` (Å) and edges parallel to the x and y axes."""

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
    """A user-defined convex polygon given by vertices. Coordinates are referenced from the shape
    center (Å) and order is irrelevant.
    """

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
        except Exception as exc:  # scipy QhullError: Points lying on a straight line
            raise ValueError(
                "polygon points must span a two-dimensional convex polygon"
            ) from exc
        if len(hull.vertices) != len(points):
            raise ValueError("polygon points must be the vertices of a convex polygon")
        object.__setattr__(
            self, "points", tuple(map(tuple, points[hull.vertices].tolist()))
        )

    def vertices(self) -> np.ndarray:
        return np.asarray(self.points, dtype=float)

    def describe(self) -> dict[str, Any]:
        return {"shape": self.name, "points": [list(p) for p in self.points]}
