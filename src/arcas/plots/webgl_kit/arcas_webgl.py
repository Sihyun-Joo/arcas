"""ARCAS ``render.py``의 webgl mode가 SCALAR 전용 Python으로 실행하는 진입점.

이 파일과 같은 폴더의 kit 파일은 ``crystal_toolkit``을 import하므로 ARCAS 기본 환경(multi)에서
import하지 않는다. ``arcas.plots.render``가 경로로 찾아 subprocess로 실행한다.

입력값
------
--request
    JSON 파일. ``structure``(pymatgen ``Structure.as_dict()``), ``role``, ``radius_A``,
    ``view``(elevation_deg, frame, azimuth_deg, yaw_deg), ``colors``(원자별 hex), ``port``,
    ``show_bonds``, ``show_outside_atoms``, ``show_boundary_atoms``, ``boundary_atom_tolerance``,
    ``boundary_images``(``[[원자 번호, [ia, ib, ic]], ...]``, ARCAS ``render.boundary_images``가 만든 목록),
    ``wrap_tolerance``, ``bond_radius_A``, ``show_cell``, ``cell_color``(``#rrggbb``),
    ``cell_radius_A``(Å 또는 null). 모두 ARCAS ``render.yaml`` 값이다.
--output
    새로 만들 작업 디렉터리. 이미 있으면 덮어쓰지 않고 멈춘다.

기능
----
1. kit의 ``export_structure.py``로 scene을 만든다(a·b만 감싸기, a→x·a×b→z 강체 회전, CrystalNN).
   ``--wrap-tolerance``로 ARCAS와 같은 감싸기 오차를 쓴다. ``show_bonds``가 false면 ``--no-bonds``,
   ``show_outside_atoms``가 false면 ``--no-outside-atoms``를 넘긴다. ``boundary_images``는 비어 있어도
   ``<output>/boundary_images.json``으로 쓰고 ``--boundary-images``로 넘긴다. 경계 판정은 ARCAS가 이미
   했으므로 여기서 다시 하지 않고, Crystal Toolkit의 자체 복제도 쓰지 않는다.
2. scene을 render.yaml 값으로 다시 꾸민다. 좌표는 바꾸지 않는다.
   - 구: tooltip ``index:N``으로 원자를 찾아 ``colors``의 색을 칠한다(원소 색표 또는 원자별 색).
   - 결합: Crystal Toolkit은 결합 하나를 두 원자에서 시작하는 반쪽 원기둥 두 개로 그린다. 반쪽마다
     시작점과 같은 자리의 구 색을 칠하고(light mode의 결합 반쪽과 같은 규칙), 반지름을 ``bond_radius_A``로 한다.
   - cell: ``show_cell``이 false면 cell 선을 원자 중심의 길이 0 선 하나로 바꿔 보이지 않게 한다(캡처가 cell
     그룹을 검사하므로 그룹은 남긴다). ``cell_radius_A``가 있으면 cell 모서리를 그 반지름의 ``cell_color``
     원기둥으로 바꾼다. WebGL 선은 브라우저가 1 px로 고정하므로 굵기는 원기둥으로만 줄 수 있다.
   값이 하나도 바뀌지 않으면 scene 파일을 다시 쓰지 않는다. 바꿨으면 scene SHA-256을 manifest에 다시 쓴다.
3. manifest의 ``review_camera``를 요청 시점으로 바꾸고 kit의 ``capture_family_review.py``로 캡처한다.
   1 px cell 선의 색은 ``--cell-color``로 넘긴다(native app이 선에만 칠한다).

출력
----
``<output>/scene/``(scene·metadata·manifest), ``<output>/render/sample.png``와 ``manifest.json``.
``<output>/boundary_images.json``(kit에 넘긴 경계 이미지 목록 그대로, 비어 있을 수 있음).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent

#: kit의 ``export_structure.py``가 쓰는 scene 이름. ``capture_family_review.py --only``에 넘긴다.
SAMPLE_ID = "sample"

#: CT scene 구 tooltip에서 원래 원자 번호를 읽는 패턴(Crystal Toolkit 2026.7.20 형식).
_INDEX = re.compile(r"index:(\d+)")


def _recolor(node, colors: list[str | None]) -> int:
    """scene의 ``atoms`` 구 색을 원자 번호별로 바꾸고 바꾼 구 개수를 반환한다."""
    changed = 0
    if isinstance(node, dict):
        if node.get("type") == "spheres":
            match = _INDEX.search(str(node.get("tooltip", "")))
            if match and colors[int(match.group(1))] is not None:
                node["color"] = colors[int(match.group(1))]
                changed += 1
        for value in node.values():
            changed += _recolor(value, colors)
    elif isinstance(node, list):
        for value in node:
            changed += _recolor(value, colors)
    return changed


def _primitives(node, kind: str):
    """scene 안에서 ``type``이 ``kind``인 primitive dict를 모두 내놓는다."""
    if isinstance(node, dict):
        if node.get("type") == kind:
            yield node
        for value in node.values():
            yield from _primitives(value, kind)
    elif isinstance(node, list):
        for value in node:
            yield from _primitives(value, kind)


def _restyle_bonds(node, atom_colors: dict, radius: float) -> int:
    """결합 반쪽을 시작 원자의 색별로 다시 묶고 반지름을 바꾼다. 색이 바뀐 반쪽 수를 반환한다.

    Crystal Toolkit은 결합 반쪽을 색별 cylinders primitive로 묶는다. 원자 색을 바꾸면 한 묶음 안에
    여러 색이 생기므로 시작점의 구 색으로 다시 나눈다. 시작점은 그 원자의 구 중심과 같은 float이다
    (Crystal Toolkit이 같은 site 좌표로 쓴다). 맞는 구가 없으면 추정하지 않고 멈춘다.
    """
    changed = 0
    if isinstance(node, dict):
        for value in node.values():
            changed += _restyle_bonds(value, atom_colors, radius)
    elif isinstance(node, list):
        rebuilt = []
        for item in node:
            if not (isinstance(item, dict) and item.get("type") == "cylinders"):
                changed += _restyle_bonds(item, atom_colors, radius)
                rebuilt.append(item)
                continue
            pairs = item["positionPairs"]
            meta = item.get("_meta")
            by_color: dict[str, list[int]] = {}
            for position, pair in enumerate(pairs):
                start = tuple(pair[0])
                if start not in atom_colors:
                    raise RuntimeError(
                        f"bond half starting at {start} does not start at a drawn atom"
                    )
                by_color.setdefault(atom_colors[start], []).append(position)
            for color, positions in by_color.items():
                changed += len(positions) if color != item.get("color") else 0
                part = dict(
                    item,
                    color=color,
                    radius=radius,
                    positionPairs=[pairs[i] for i in positions],
                )
                if isinstance(meta, list):
                    part["_meta"] = [meta[i] for i in positions]
                rebuilt.append(part)
        node[:] = rebuilt
    return changed


def _restyle(scene: dict, request: dict) -> dict:
    """scene을 render.yaml 값(원자 색, 결합 반지름, cell 표시·굵기)으로 다시 꾸미고 바꾼 양을 반환한다."""
    spheres = _recolor(scene, request["colors"])
    if spheres == 0:
        raise RuntimeError("no scene sphere carried an atom index; cannot recolor")
    atom_colors = {
        tuple(position): sphere["color"]
        for sphere in _primitives(scene, "spheres")
        for position in sphere["positions"]
    }
    bond_halves = 0
    hidden_cell_lines = 0
    cell_cylinder_edges = 0
    # cell을 숨길 때 선을 지우면 캡처의 화면 맞춤이 무한대 bounding box로 멈추고, 그룹을 지우면 캡처의
    # cell 검사에서 멈춘다. 그래서 선을 첫 원자 중심에 놓인 길이 0 선 하나로 바꾼다. 구 안에 가려 보이지
    # 않고, 화면 맞춤은 cell이 아니라 원자에 맞춰진다.
    hidden_at = next(iter(atom_colors))
    for group in scene["contents"]:
        if group.get("name") == "bonds":
            bond_halves += _restyle_bonds(group, atom_colors, request["bond_radius_A"])
        elif group.get("name") == "unit_cell" and not request["show_cell"]:
            for lines in _primitives(group, "lines"):
                hidden_cell_lines += len(lines["positions"]) // 2
                lines["positions"] = [list(hidden_at), list(hidden_at)]
        elif group.get("name") == "unit_cell" and request["cell_radius_A"] is not None:
            # lines는 점을 두 개씩 이은 선분 목록이다. 같은 선분을 원기둥 쌍으로 바꾼다. 그룹은 그대로 두어
            # 캡처의 cell 검사를 통과한다. 원기둥이라 앞쪽 모서리가 원자를 올바르게 가린다.
            for primitive in list(_primitives(group, "lines")):
                points = primitive["positions"]
                pairs = [[points[i], points[i + 1]] for i in range(0, len(points), 2)]
                primitive.clear()
                primitive.update(
                    type="cylinders",
                    positionPairs=pairs,
                    color=request["cell_color"],
                    radius=request["cell_radius_A"],
                    clickable=False,
                )
                cell_cylinder_edges += len(pairs)
    return {
        "recolored_spheres": spheres,
        "recolored_bond_halves": bond_halves,
        "hidden_cell_lines": hidden_cell_lines,
        "cell_cylinder_edges": cell_cylinder_edges,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    structure_file = args.output / "structure.json"
    structure_file.write_text(json.dumps(request["structure"]))
    scene_dir = args.output / "scene"
    render_dir = args.output / "render"
    export = [
        sys.executable,
        str(KIT / "export_structure.py"),
        str(structure_file),
        "--role",
        request["role"],
        "--output",
        str(scene_dir),
        "--radius",
        str(request["radius_A"]),
        "--wrap-tolerance",
        repr(request["wrap_tolerance"]),
    ]
    if not request["show_bonds"]:
        export.append("--no-bonds")
    if not request["show_outside_atoms"]:
        export.append("--no-outside-atoms")
    # 경계 이미지는 비어 있어도 항상 넘긴다. 그래야 kit이 Crystal Toolkit의 자체 복제(0.05 규칙, bulk에서
    # 켜져 있음)를 쓰지 않고 두 mode가 같은 원자를 그린다. 표면 역할의 기본 scene은 이전과 같다.
    images_file = args.output / "boundary_images.json"
    images_file.write_text(json.dumps(request["boundary_images"]))
    export += ["--boundary-images", str(images_file)]
    subprocess.run(export, check=True)
    manifest_path = scene_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    (entry,) = manifest["entries"]
    scene_file = scene_dir / entry["scene_file"]
    scene = json.loads(scene_file.read_text())
    original = json.dumps(scene, sort_keys=True)
    entry.update(_restyle(scene, request))
    # 기본 VESTA 색·결합 반지름 0.1·cell 표시면 값이 그대로이므로 kit이 쓴 파일을 건드리지 않는다.
    if json.dumps(scene, sort_keys=True) != original:
        scene_file.write_text(json.dumps(scene, indent=2) + "\n")
    view = request["view"]
    entry["review_camera"] = {
        "elevation": view["elevation_deg"],
        "frame": view["frame"],
        "azimuth": view["azimuth_deg"],
        "yaw": view["yaw_deg"],
    }
    entry["scene_sha256"] = hashlib.sha256(scene_file.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    subprocess.run(
        [
            sys.executable,
            str(KIT / "capture_family_review.py"),
            "--figure1-code",
            str(KIT),
            "--scene-dir",
            str(scene_dir),
            "--output",
            str(render_dir),
            "--families",
            "--only",
            SAMPLE_ID,
            "--serve",
            "--port",
            str(request["port"]),
            "--cell-color",
            request["cell_color"].lstrip("#"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
