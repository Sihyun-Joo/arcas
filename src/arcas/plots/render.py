"""원자구조 렌더링: 한 API에서 ``mode="light" | "webgl"``로 방식을 바꾼다.

두 mode가 공유하는 것
--------------------
- 좌표 프레임: 원자와 격자를 함께 강체 회전해 a → +x, a×b → +z(표면 법선이 위)로 맞춘다.
  분수좌표는 그대로다. surface 역할은 a·b 분수좌표만 [0, 1)로 감싸고 c는 감싸지 않는다.
- 시점: 정사영. ``configs/plots/render.yaml``의 역할별 elevation·frame·yaw. ``b_edge`` frame은
  b 벡터가 화면에서 거의 수평이 되도록 azimuth를 구조마다 계산한다.
- 색: ``render.yaml``의 ``color_scheme``(pymatgen ``ElementColorSchemes.yaml``의 VESTA 또는 Jmol).
  원자별 색(``colors``)을 주면 그 색을 쓴다(예: :mod:`arcas.plots.charge`의 Bader 전하 색칠).
- 크기: 모든 원자 같은 표시 반지름 0.8 Å(물리적 반지름 아님), 결합 0.1 Å.
- 결합 표시: ``show_bonds``가 false면 두 mode 모두 결합을 그리지 않는다.
- 경계 원자: ``show_boundary_atoms``가 참이면 셀 면 위 원자를 반대편 면에도 복제해 그린다
  (:func:`boundary_images`). 표면 역할은 a·b, bulk 역할은 a·b·c 방향이다. webgl mode도 이 목록을
  그대로 받아 그리고, 꺼져 있으면 두 mode 모두 복제하지 않는다.

mode 차이
---------
- ``light``: matplotlib로 원·결합·cell을 깊이 순서대로 그린 **벡터** 그림. 기본 의존성만 쓴다.
  결합은 공유결합 반지름 합 × ``bond_cutoff_scale`` 이하이고 같은 cell 안의 원래 원자 쌍만 그린다.
- ``webgl``: SCALAR kit(``webgl_kit/``)을 별도 Python으로 실행해 Crystal Toolkit WebGL 화면을
  캡처한 **raster** 그림. 결합은 CrystalNN이다. ``show_outside_atoms``가 참(기본)이면 결합을 따라
  cell 밖 이웃 원자도 그리고, 거짓이면 그려진 원자끼리의 결합만 남는다(light와 같은 방식).
  논문 그림용이며 수 초 이상 걸린다.

이 모듈은 구조를 바꾸지 않는다. slab 생성·완화·대칭화는 ``structures``와 계산 계층의 몫이다.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import yaml
from ase import Atoms
from ase.neighborlist import natural_cutoffs, neighbor_list
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

from arcas.plots.plot_config import RENDER_MODES, RenderConfig, SheetConfig, ViewSpec
from arcas.plots.sheet import PlotSheet, format_description, new_sheet, style_context
from arcas.structures.base import AtomicStructure

#: webgl mode 진입점. ``webgl_kit/``은 import하지 않는 package resource다.
_WEBGL_DRIVER = Path(__file__).resolve().parent / "webgl_kit" / "arcas_webgl.py"

#: webgl Python 경로를 YAML 대신 줄 때 쓰는 환경변수.
WEBGL_PYTHON_ENV = "ARCAS_WEBGL_PYTHON"

#: light mode에서 원자의 zorder 시작값. 깊이 순위 r인 원자는 BASE + 2r, 그 결합 반쪽은 한 칸 밑.
#: 다른 그림(예: 전하밀도 등치면)이 원자 사이 깊이에 끼어들 때 같은 규칙을 쓴다.
ATOM_ZORDER_BASE = 10

#: 격자 평행육면체의 12개 모서리(분수좌표 꼭짓점 번호 쌍).
_CELL_CORNERS = np.array(
    [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
)
_CELL_EDGES = [
    (a, b)
    for a in range(8)
    for b in range(a + 1, 8)
    if np.abs(_CELL_CORNERS[a] - _CELL_CORNERS[b]).sum() == 1
]


@lru_cache(maxsize=None)
def _element_palette(scheme: str) -> dict[str, str]:
    """pymatgen이 배포하는 원소 색표(RGB 0–255)를 hex로 읽는다."""
    import pymatgen.vis

    path = Path(pymatgen.vis.__file__).with_name("ElementColorSchemes.yaml")
    table = yaml.safe_load(path.read_text(encoding="utf-8"))[scheme]
    return {element: to_hex(np.asarray(rgb) / 255.0) for element, rgb in table.items()}


def element_colors(symbols, scheme: str = "VESTA") -> tuple[str, ...]:
    """원소 기호마다 색표의 hex 색을 반환한다. 색표에 없는 원소는 추정하지 않고 오류를 낸다."""
    palette = _element_palette(scheme)
    missing = sorted({symbol for symbol in symbols if symbol not in palette})
    if missing:
        raise ValueError(f"{scheme} palette has no color for {missing}")
    return tuple(palette[symbol] for symbol in symbols)


def _as_atoms(structure) -> Atoms:
    """ASE Atoms, ARCAS 구조 객체, pymatgen Structure를 모두 ASE Atoms 사본으로 바꾼다."""
    if isinstance(structure, Atoms):
        return structure.copy()
    if isinstance(structure, AtomicStructure):
        return structure.to_atoms()
    try:
        from pymatgen.core import Structure
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError:  # pragma: no cover - pymatgen은 기본 의존성
        Structure = None
    if Structure is not None and isinstance(structure, Structure):
        return AseAtomsAdaptor.get_atoms(structure)
    raise TypeError(
        "structure must be ase.Atoms, an ARCAS structure or a pymatgen Structure"
    )


def view_basis(view: ViewSpec, cell_A: np.ndarray) -> tuple[np.ndarray, float]:
    """정렬된 격자에서 카메라의 (right, up, eye) 행과 실제 azimuth(도)를 계산한다.

    SCALAR kit ``camera.basis``·``resolve_view``와 같은 식이다. ``eye``는 화면 밖(관찰자) 방향이다.

    오류
    ----
    ``b_edge`` frame인데 a·b가 xy 평면에 있지 않으면(정렬 전 격자) ``ValueError``.
    """
    azimuth = float(view.azimuth_deg)
    if view.frame == "b_edge":
        if np.max(np.abs(cell_A[:2, 2])) > 1e-7:
            raise ValueError(
                "the b-edge view requires the aligned surface-normal frame"
            )
        b = cell_A[1]
        azimuth = -float(np.rad2deg(np.arctan2(b[1], b[0]))) - float(view.yaw_deg)
    elevation, azimuth_rad = np.deg2rad([view.elevation_deg, azimuth])
    right = np.array([np.cos(azimuth_rad), -np.sin(azimuth_rad), 0.0])
    up = np.array(
        [
            np.sin(azimuth_rad) * np.sin(elevation),
            np.cos(azimuth_rad) * np.sin(elevation),
            np.cos(elevation),
        ]
    )
    return np.stack([right, up, np.cross(right, up)]), azimuth


@dataclass(frozen=True)
class StructureView:
    """두 mode가 공유하는 표시용 구조와 시점.

    Attributes
    ----------
    source
        입력 구조 사본(webgl mode는 이것을 kit에 넘겨 kit이 같은 정렬을 다시 한다).
    symbols, positions_A, cell_A
        a·b를 감싸고 a → x, a×b → z로 회전한 표시용 좌표(Å)와 격자.
    rotation
        원래 직교좌표에 곱한 회전 행렬의 행(u, v, n).
    basis, azimuth_deg
        카메라 (right, up, eye) 행과 실제 azimuth.
    colors
        원자별 hex 색. ``custom_colors``가 참이면 호출자가 준 색이다.
    """

    source: Atoms
    role: str
    view: ViewSpec
    symbols: tuple[str, ...]
    positions_A: np.ndarray
    cell_A: np.ndarray
    rotation: np.ndarray
    basis: np.ndarray
    azimuth_deg: float
    colors: tuple[str, ...]
    custom_colors: bool


def prepare_view(
    structure,
    *,
    role: str = "slab",
    colors=None,
    config: RenderConfig | None = None,
) -> StructureView:
    """구조를 표시용 프레임으로 정렬하고 시점·색을 정한다.

    입력값
    ------
    structure
        ``ase.Atoms``, ARCAS 구조 객체(``to_atoms()``), pymatgen ``Structure``.
    role
        ``render.yaml``의 시점 이름(slab, slab_unit, top, bulk, oriented_bulk). 구조를 변환하는
        옵션이 아니다. 예를 들어 ``top``은 최상층을 자동으로 뽑지 않는다.
    colors
        원자별 matplotlib 색 목록. ``None``이면 원소 색표를 쓴다.

    오류
    ----
    원자가 없거나, 격자가 3차원이 아니거나, 색 개수가 원자 수와 다르면 ``ValueError``.
    """
    config = config or RenderConfig.from_yaml()
    view = config.view(role)
    atoms = _as_atoms(structure)
    if len(atoms) == 0:
        raise ValueError("cannot render an empty structure")
    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(np.linalg.det(cell)) < 1e-12:
        raise ValueError("rendering requires a full three-dimensional cell")
    fractional = atoms.cell.scaled_positions(atoms.positions)
    if view.surface:
        # kit의 export_structure와 같은 규칙: a·b만 감싸고 c는 그대로 둔다. 정수에 아주 가까운
        # 값은 먼저 정수로 맞춰 1.0이 0.0과 다른 쪽으로 튀지 않게 한다.
        ab = fractional[:, :2]
        nearest = np.rint(ab)
        snap = np.abs(ab - nearest) <= config.wrap_tolerance
        ab[snap] = nearest[snap]
        fractional[:, :2] = np.mod(ab, 1.0)
    a = cell[0] / np.linalg.norm(cell[0])
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    rotation = np.stack([a, np.cross(normal, a), normal])
    aligned_cell = cell @ rotation.T
    positions = fractional @ aligned_cell
    basis, azimuth = view_basis(view, aligned_cell)
    symbols = tuple(atoms.get_chemical_symbols())
    if colors is None:
        resolved = element_colors(symbols, config.color_scheme)
    else:
        colors = list(colors)
        if len(colors) != len(symbols):
            raise ValueError("colors must contain one entry per atom")
        resolved = tuple(to_hex(color) for color in colors)
    return StructureView(
        source=atoms,
        role=role,
        view=view,
        symbols=symbols,
        positions_A=positions,
        cell_A=aligned_cell,
        rotation=rotation,
        basis=basis,
        azimuth_deg=azimuth,
        colors=resolved,
        custom_colors=colors is not None,
    )


def boundary_images(
    view: StructureView, config: RenderConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """셀 면 위 원자(경계 원자)의 반대편 면 복제(경계 이미지)를 계산한다. 두 mode의 공통 규칙.

    입력값
    ------
    view
        :func:`prepare_view` 결과(표면 역할은 a·b를 감싼 표시 좌표, bulk 역할은 입력 그대로).
    config
        ``show_boundary_atoms``와 ``boundary_atom_tolerance``를 읽는다.

    기능
    ----
    분율 f가 0 면에서 ``tol`` 안(``|f| ≤ tol``)이면 +1, 1 면에서 ``tol`` 안(``|f − 1| ≤ tol``)이면
    −1 칸 방향으로 복제한다. 면 위인 축들의 모든 조합으로 만든다: 한 축이면 1개, 두 축(모서리)이면
    3개, 세 축(꼭짓점)이면 7개. 표면 역할(``surface: true``)은 a·b만 보고 c 방향은 만들지 않는다
    (진공 slab의 바닥층을 위로 복제하지 않기 위해). bulk 역할은 a·b·c를 모두 본다.

    반환값
    ------
    ``(atom_indices, positions_A, images)``: 원래 원자 번호 (M,), 표시 좌표 (M, 3) Å, 격자 이동
    (M, 3) 정수. 표면 역할이면 c 성분은 항상 0이다. 옵션이 꺼져 있으면 M = 0이다.

    주의
    ----
    webgl mode는 이 목록을 그대로 kit에 넘긴다. 두 mode가 같은 복제를 그리게 하는 유일한 규칙이므로
    kit에 판정 규칙을 따로 두지 않는다(Crystal Toolkit의 0.05 규칙도 쓰지 않는다).
    """
    indices: list[int] = []
    images: list[tuple[int, int, int]] = []
    if config.show_boundary_atoms:
        tolerance = config.boundary_atom_tolerance
        axes = (0, 1) if view.view.surface else (0, 1, 2)
        fractional = view.positions_A @ np.linalg.inv(view.cell_A)
        # 면까지의 거리로 판정한다. bulk는 감싸지 않은 좌표이므로 cell 밖 원자(예: f = −0.3)를 면 위로
        # 보지 않게 하려는 것이다. 역행렬 반올림으로 0이 1e-16 수준의 음수가 되어도 0 면으로 판정된다.
        sides = np.where(
            np.abs(fractional) <= tolerance,
            1,
            np.where(np.abs(fractional - 1) <= tolerance, -1, 0),
        )
        for index, side in enumerate(sides.tolist()):
            on_faces = [axis for axis in axes if side[axis]]
            # 축 하나씩, 두 개씩, 세 개씩 순서로 만든다(표면 역할이면 a, b, a+b 순서).
            for count in range(1, len(on_faces) + 1):
                for chosen in combinations(on_faces, count):
                    image = [0, 0, 0]
                    for axis in chosen:
                        image[axis] = side[axis]
                    indices.append(index)
                    images.append(tuple(image))
    atom_indices = np.asarray(indices, dtype=int)
    shifts = np.asarray(images, dtype=int).reshape(-1, 3)
    positions = view.positions_A[atom_indices] + shifts @ view.cell_A
    return atom_indices, positions, shifts


def _bond_pairs(view: StructureView, config: RenderConfig) -> list[tuple[int, int]]:
    """light mode 결합: 같은 cell 안에서 공유결합 반지름 합 × 배율 이하인 원자 쌍."""
    atoms = Atoms(
        symbols=view.symbols,
        positions=view.positions_A,
        cell=view.cell_A,
        pbc=[True, True, not view.view.surface],
    )
    cutoffs = natural_cutoffs(atoms, mult=config.bond_cutoff_scale)
    first, second, shifts = neighbor_list("ijS", atoms, cutoffs)
    keep = (first < second) & np.all(shifts == 0, axis=1)
    return list(zip(first[keep].tolist(), second[keep].tolist(), strict=True))


def _darken(color: str, factor: float) -> tuple[float, float, float]:
    return tuple(channel * factor for channel in to_rgb(color))


def _draw_light(ax, view: StructureView, config: RenderConfig) -> dict[str, Any]:
    """원·결합·cell을 화면 투영 좌표(Å)에 깊이 순서대로 그린다.

    구는 원래 원자 다음에 경계 이미지(:func:`boundary_images`)를 이어 붙인 목록이다. 앞 N개가 원래
    원자이므로 결합 반쪽은 원래 원자 번호로 그대로 깊이 순위를 찾는다.
    """
    image_owner, image_positions, _ = boundary_images(view, config)
    # 구마다 색을 가져올 원래 원자 번호. 경계 이미지는 원래 원자의 색을 쓴다.
    owner = np.concatenate([np.arange(len(view.symbols)), image_owner])
    sphere_positions = np.concatenate([view.positions_A, image_positions])
    projected = sphere_positions @ view.basis.T  # 열: right, up, eye(관찰자 쪽이 큼)
    order = np.argsort(projected[:, 2], kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    radius = config.display_radius_A
    # 먼 원자부터 그리도록 zorder를 깊이 순위로 정한다. 결합 반쪽은 자기 원자 바로 밑에 둔다.
    base = ATOM_ZORDER_BASE
    extents = [
        projected[:, :2].min(axis=0) - radius,
        projected[:, :2].max(axis=0) + radius,
    ]
    if config.show_cell:
        corners = (_CELL_CORNERS @ view.cell_A) @ view.basis.T
        for start, end in _CELL_EDGES:
            ax.plot(
                corners[[start, end], 0],
                corners[[start, end], 1],
                color=config.cell_color,
                linewidth=config.cell_line_width,
                zorder=1,
            )
        extents = [
            np.minimum(extents[0], corners[:, :2].min(axis=0)),
            np.maximum(extents[1], corners[:, :2].max(axis=0)),
        ]
    bonds = _bond_pairs(view, config) if config.show_bonds else []
    for first, second in bonds:
        start, end = projected[first, :2], projected[second, :2]
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1e-9:
            continue
        normal = np.array([-direction[1], direction[0]]) / length * config.bond_radius_A
        middle = (start + end) / 2.0
        for index, (p0, p1) in ((first, (start, middle)), (second, (middle, end))):
            ax.add_patch(
                Polygon(
                    [p0 + normal, p1 + normal, p1 - normal, p0 - normal],
                    closed=True,
                    facecolor=view.colors[index],
                    edgecolor="none",
                    zorder=base + 2 * rank[index] - 1,
                )
            )
    for index in order:
        color = view.colors[owner[index]]
        ax.add_patch(
            Circle(
                projected[index, :2],
                radius,
                facecolor=color,
                edgecolor=_darken(color, config.atom_edge_darken),
                linewidth=config.atom_edge_width,
                zorder=base + 2 * rank[index],
            )
        )
    ax.set_xlim(extents[0][0], extents[1][0])
    ax.set_ylim(extents[0][1], extents[1][1])
    return {
        "bond_count": len(bonds),
        "bond_rule": "covalent radii sum x scale, same cell",
    }


def _webgl_python(config: RenderConfig, python: str | None) -> str:
    resolved = python or os.environ.get(WEBGL_PYTHON_ENV) or config.webgl_python
    if not resolved:
        raise RuntimeError(
            "webgl mode needs the SCALAR rendering Python; set render.yaml webgl.python "
            f"or the {WEBGL_PYTHON_ENV} environment variable"
        )
    if not Path(resolved).expanduser().is_file():
        raise FileNotFoundError(f"webgl Python not found: {resolved}")
    return str(Path(resolved).expanduser())


def render_webgl_png(
    view: StructureView,
    *,
    config: RenderConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """SCALAR kit을 별도 Python으로 실행해 WebGL 캡처 PNG를 만든다.

    입력값
    ------
    view
        :func:`prepare_view` 결과. kit에는 원래 구조(``view.source``)와 같은 시점·색을 넘긴다.
    workdir
        새로 만들 작업 디렉터리. ``None``이면 임시 디렉터리를 만든다. 이미 있으면 kit이 멈춘다.
    python
        kit 전용 Python. ``None``이면 환경변수 → YAML 순서로 찾는다.

    반환값
    ------
    ``(PNG 경로, kit 캡처 manifest)``. manifest에는 kit에 넘긴 표시 설정(``show_bonds``,
    ``show_outside_atoms``, ``show_boundary_atoms``, ``boundary_atom_tolerance``,
    ``wrap_tolerance``, ``bond_radius_A``, ``show_cell``, ``cell_color``, ``cell_radius_A``)과
    ``boundary_image_count``를 더해 돌려준다.

    오류
    ----
    kit 실행이 실패하거나 시간을 넘기면 ``RuntimeError``. 대체 렌더러로 조용히 바꾸지 않는다.

    주의
    ----
    경계 이미지는 kit이 다시 판정하지 않는다. :func:`boundary_images`의 (원자 번호, 격자 이동)
    목록을 request에 넣어 넘기고, 목록이 비어도 kit은 Crystal Toolkit의 자체 복제(0.05 규칙)를
    쓰지 않는다. kit도 같은 ``wrap_tolerance``로 a·b를 감싸므로 원자 번호와 이동이 그대로 맞는다.
    ``show_outside_atoms``가 false면 결합을 따라 붙는 cell 밖 원자를 그리지 않는다. 색은 원자별 색(:attr:`StructureView.colors`)을 넘겨 구와 결합 반쪽에 칠한다.
    ``cell_line_width``, ``atom_edge_*``, ``bond_cutoff_scale``은 light 전용이다(WebGL 선 굵기 한계,
    webgl 결합은 CrystalNN). webgl의 cell 굵기는 ``cell_radius_A``(Å, 원기둥 반지름)로 정한다.
    """
    config = config or RenderConfig.from_yaml()
    from pymatgen.io.ase import AseAtomsAdaptor

    executable = _webgl_python(config, python)
    output = (
        Path(tempfile.mkdtemp(prefix="arcas_webgl_")) / "run"
        if workdir is None
        else Path(workdir).expanduser().resolve()
    )
    image_owner, _, image_shifts = boundary_images(view, config)
    # light mode와 같은 render.yaml 값을 kit에 넘긴다. kit 원본은 이 값들을 고정해 두었다.
    display = {
        "show_bonds": config.show_bonds,
        "show_outside_atoms": config.show_outside_atoms,
        "show_boundary_atoms": config.show_boundary_atoms,
        "boundary_atom_tolerance": config.boundary_atom_tolerance,
        "wrap_tolerance": config.wrap_tolerance,
        "bond_radius_A": config.bond_radius_A,
        "show_cell": config.show_cell,
        # 'black' 같은 matplotlib 색 이름도 kit이 받는 hex로 바꾼다.
        "cell_color": to_hex(config.cell_color),
        "cell_radius_A": config.cell_radius_A,
    }
    request = {
        "structure": AseAtomsAdaptor.get_structure(view.source).as_dict(),
        "role": view.role,
        "radius_A": config.display_radius_A,
        "view": {
            "elevation_deg": view.view.elevation_deg,
            "frame": view.view.frame,
            "azimuth_deg": view.view.azimuth_deg,
            "yaw_deg": view.view.yaw_deg,
        },
        # 원소 색표(color_scheme)든 원자별 지정 색이든 light와 같은 원자별 색을 항상 넘긴다.
        # kit은 이 색으로 구와 결합 반쪽을 칠하므로 Crystal Toolkit의 VESTA 고정 색표를 쓰지 않는다.
        "colors": list(view.colors),
        "port": config.webgl_port,
        **display,
        "boundary_images": [
            [index, shift]
            for index, shift in zip(
                image_owner.tolist(), image_shifts.tolist(), strict=True
            )
        ],
    }
    request_file = output.parent / f"{output.name}_request.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    # ASE에서 온 site property(tags 등)는 numpy 배열이므로 pymatgen이 쓰는 monty encoder로 쓴다.
    from monty.json import MontyEncoder

    request_file.write_text(json.dumps(request, cls=MontyEncoder), encoding="utf-8")
    try:
        completed = subprocess.run(
            [
                executable,
                str(_WEBGL_DRIVER),
                "--request",
                str(request_file),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=config.webgl_timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"webgl render timed out after {config.webgl_timeout_s} s"
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            "webgl render failed:\n" + (completed.stderr or completed.stdout)[-4000:]
        )
    png = output / "render" / "sample.png"
    manifest = json.loads((output / "render" / "manifest.json").read_text())
    manifest.update(display, boundary_image_count=len(image_owner))
    return png, manifest


def draw_structure(
    ax,
    view: StructureView,
    *,
    mode: str | None = None,
    config: RenderConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> dict[str, Any]:
    """준비한 구조를 축 하나에 그린다. 여러 패널 sheet에 구조를 넣을 때 쓴다.

    입력값
    ------
    mode
        ``light`` 또는 ``webgl``. ``None``이면 ``render.yaml``의 ``default_mode``.

    반환값
    ------
    출처 기록용 metadata(mode, 시점, 결합·경계 원자 표시 설정과 경계 이미지 수, 결합 규칙 또는
    webgl PNG·manifest).

    주의
    ----
    축은 같은 가로세로 비율로 고정하고 눈금과 테두리를 끈다. 구조 그림에는 축이 없다.
    """
    config = config or RenderConfig.from_yaml()
    mode = mode or config.default_mode
    if mode not in RENDER_MODES:
        raise ValueError(f"mode must be one of {RENDER_MODES}")
    metadata: dict[str, Any] = {
        "mode": mode,
        "role": view.role,
        "view": {
            "elevation_deg": view.view.elevation_deg,
            "frame": view.view.frame,
            "azimuth_deg": view.azimuth_deg,
            "yaw_deg": view.view.yaw_deg,
        },
        "show_bonds": config.show_bonds,
        "show_boundary_atoms": config.show_boundary_atoms,
        "boundary_atom_tolerance": config.boundary_atom_tolerance,
        "boundary_image_count": len(boundary_images(view, config)[0]),
    }
    if mode == "light":
        metadata.update(_draw_light(ax, view, config))
    else:
        from PIL import Image

        png, manifest = render_webgl_png(
            view, config=config, workdir=workdir, python=python
        )
        with Image.open(png) as image:
            ax.imshow(np.asarray(image.convert("RGBA")), interpolation="lanczos")
        metadata.update({"webgl_png": str(png), "webgl_manifest": manifest})
    ax.set_aspect("equal")
    ax.set_axis_off()
    return metadata


def element_legend(ax, view: StructureView, sheet_config: SheetConfig):
    """구조에 실제 있는 원소만 원소 색 ○와 기호로 범례를 단다(SCALAR guide 7절)."""
    elements = list(dict.fromkeys(view.symbols))
    colors = dict(zip(view.symbols, view.colors, strict=True))
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=sheet_config.marker,
            markersize=sheet_config.marker_size * 2.0,
            markerfacecolor=colors[element],
            markeredgecolor="none",
            label=element,
        )
        for element in elements
    ]
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        frameon=sheet_config.legend_frameon,
        handlelength=1.0,
        borderaxespad=0.0,
    )


def atom_table(
    view: StructureView, config: RenderConfig, extra: dict | None = None
) -> pa.Table:
    """구조 그림의 재현용 원자 표를 만든다. 원자구조를 그리는 모든 sheet가 이 표를 쓴다.

    입력값
    ------
    view
        :func:`prepare_view` 결과.
    config
        그림에 쓴 설정. 경계 이미지(:func:`boundary_images`)를 그렸으면 그 행도 넣는다.
    extra
        원자별 값 열 ``{열 이름: 원자 수 길이의 목록}``(예: Bader ``net_charge_e``). 원소 열 뒤에 놓는다.

    기능
    ----
    그린 구 하나가 한 행이다. 원래 원자 행 뒤에 경계 이미지 행을 붙인다. 이미지 행의 원자 번호·원소·
    extra 값·색은 원래 원자의 값이고, 좌표만 격자 이동만큼 옮긴 표시 좌표다. 그래서 이 표만으로 같은
    그림을 다시 그릴 수 있다(MANUAL Plot [3]).

    반환값
    ------
    ``atom_index``, ``element``, (extra), ``x_A``, ``y_A``, ``z_A``, ``color``, ``image_a``,
    ``image_b``, ``image_c`` 열의 pyarrow 표. 표면 역할이면 ``image_c``는 항상 0이다.

    오류
    ----
    extra 열 길이가 원자 수와 다르면 ``ValueError``.
    """
    count = len(view.symbols)
    image_owner, image_positions, image_shifts = boundary_images(view, config)
    owner = np.concatenate([np.arange(count), image_owner]).tolist()
    positions = np.concatenate([view.positions_A, image_positions])
    shifts = np.concatenate([np.zeros((count, 3), dtype=int), image_shifts])

    def per_sphere(name: str, values) -> list:
        # 원자별 값을 구별 값으로 펼친다. 길이가 다르면 다른 구조의 값이 섞인 것이므로 멈춘다.
        values = list(values)
        if len(values) != count:
            raise ValueError(f"{name} must contain one entry per atom")
        return [values[index] for index in owner]

    return pa.table(
        {
            "atom_index": owner,
            "element": per_sphere("element", view.symbols),
            **{
                name: per_sphere(name, values) for name, values in (extra or {}).items()
            },
            "x_A": positions[:, 0].tolist(),
            "y_A": positions[:, 1].tolist(),
            "z_A": positions[:, 2].tolist(),
            "color": per_sphere("color", view.colors),
            "image_a": shifts[:, 0].tolist(),
            "image_b": shifts[:, 1].tolist(),
            "image_c": shifts[:, 2].tolist(),
        }
    )


def render_structure(
    structure,
    *,
    role: str = "slab",
    mode: str | None = None,
    colors=None,
    config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
    workdir: str | Path | None = None,
    python: str | None = None,
) -> PlotSheet:
    """구조 하나를 그린 sheet를 만든다. light·webgl은 ``mode``로만 바꾼다.

    입력값
    ------
    structure, role, colors
        :func:`prepare_view`와 같다.
    mode
        ``light``(기본, 벡터) 또는 ``webgl``(SCALAR 캡처, raster).
    workdir, python
        webgl mode의 작업 디렉터리와 kit Python. light mode는 쓰지 않는다.

    반환값
    ------
    그림, 원자 표(:func:`atom_table`), 설명을 담은 :class:`PlotSheet`.
    """
    config = config or RenderConfig.from_yaml()
    sheet_config = sheet_config or SheetConfig.from_yaml()
    view = prepare_view(structure, role=role, colors=colors, config=config)
    with style_context(sheet_config):
        sheet = new_sheet(sheet_config, config.width, 1, 1, height_mm=config.height_mm)
        ax = sheet.axes[0]
        metadata = draw_structure(
            ax, view, mode=mode, config=config, workdir=workdir, python=python
        )
        if config.show_legend and not view.custom_colors:
            element_legend(ax, view, sheet_config)
    table = atom_table(view, config)
    marks = [
        (
            "구",
            f"원자. 표시 반지름 {config.display_radius_A:g} Å(모든 원소 동일, 물리 반지름 아님)",
        ),
        (
            "색",
            "원자별 지정 색"
            if view.custom_colors
            else f"{config.color_scheme} 원소 색",
        ),
    ]
    if metadata["boundary_image_count"]:
        marks.append(
            (
                "경계 이미지",
                f"분율이 셀 면에서 {config.boundary_atom_tolerance:g} 안인 원자를 반대편 면에도 "
                f"같은 색으로 그린 복제 {metadata['boundary_image_count']}개"
                + ("(a·b 방향만)" if view.view.surface else "(a·b·c 방향)"),
            )
        )
    if config.show_bonds:
        marks.append(
            (
                "막대",
                "CrystalNN 연결(webgl)"
                if metadata["mode"] == "webgl"
                else f"공유결합 반지름 합 × {config.bond_cutoff_scale:g} 이하, 같은 cell 안의 쌍",
            )
        )
    marks.append(("선", "unit cell"))
    description = format_description(
        f"원자구조 ({view.role}, {metadata['mode']} mode)",
        "원자와 격자를 함께 강체 회전해 a를 화면 기준 x, a×b(표면 법선)를 z로 맞춘 뒤 정사영으로 "
        f"그렸다. 시점: elevation {view.view.elevation_deg:g}°, frame {view.view.frame}, "
        f"azimuth {view.azimuth_deg:.3f}°.",
        marks,
        [
            ("atom_index", "입력 구조의 원자 번호"),
            ("element", "원소"),
            ("x_A, y_A, z_A", "정렬·a·b 감싸기 후 표시 좌표 (Å)"),
            ("color", "그린 색(hex)"),
            (
                "image_a, image_b, image_c",
                "표시용 격자 이동(칸). 모두 0이면 원래 원자, 아니면 경계 이미지",
            ),
        ],
        [
            *(
                ["결합 막대는 표시 규칙이며 결합 차수나 반응 경로의 근거가 아니다."]
                if config.show_bonds
                else []
            ),
            "구조 좌표는 바꾸지 않았다. a·b 주기 이동과 경계 이미지는 표시용이다.",
        ],
    )
    metadata.update(
        render_config=config.to_dict(),
        rotation_rows=view.rotation.tolist(),
        custom_colors=view.custom_colors,
    )
    return replace(sheet, table=table, description=description, metadata=metadata)
