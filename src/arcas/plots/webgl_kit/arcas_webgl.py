"""ARCAS ``render.py``의 webgl mode가 SCALAR 전용 Python으로 실행하는 진입점.

이 파일과 같은 폴더의 kit 파일은 ``crystal_toolkit``을 import하므로 ARCAS 기본 환경(multi)에서
import하지 않는다. ``arcas.plots.render``가 경로로 찾아 subprocess로 실행한다.

입력값
------
--request
    JSON 파일. ``structure``(pymatgen ``Structure.as_dict()``), ``role``, ``radius_A``,
    ``view``(elevation_deg, frame, azimuth_deg, yaw_deg), ``colors``(원자별 hex 또는 null), ``port``,
    ``show_bonds``, ``show_boundary_atoms``, ``boundary_atom_tolerance``, ``boundary_images``
    (``[[원자 번호, [ia, ib, 0]], ...]``, ARCAS ``render.boundary_images``가 만든 목록).
--output
    새로 만들 작업 디렉터리. 이미 있으면 덮어쓰지 않고 멈춘다.

기능
----
1. kit의 ``export_structure.py``로 scene을 만든다(a·b만 감싸기, a→x·a×b→z 강체 회전, CrystalNN).
   ``show_bonds``가 false면 ``--no-bonds``를 넘긴다. ``boundary_images``가 비어 있지 않으면
   ``<output>/boundary_images.json``으로 쓰고 ``--boundary-images``로 넘긴다. 경계 판정은 ARCAS가
   이미 했으므로 여기서 다시 하지 않는다. 기본 설정(결합 켬, 목록 없음)의 실행 인자는 이전과 같다.
2. ``colors``가 있으면 scene 구의 tooltip ``index:N``으로 원자를 찾아 색만 바꾼다. 좌표·반지름은
   그대로다. 바꾼 뒤 scene SHA-256을 manifest에 다시 쓴다.
3. manifest의 ``review_camera``를 요청 시점으로 바꾸고 kit의 ``capture_family_review.py``로 캡처한다.

출력
----
``<output>/scene/``(scene·metadata·manifest), ``<output>/render/sample.png``와 ``manifest.json``.
경계 이미지가 있으면 ``<output>/boundary_images.json``(kit에 넘긴 목록 그대로).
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
    ]
    # 기본값(결합 켬, 경계 이미지 없음)에서는 인자를 더하지 않아 이전과 같은 scene이 나온다.
    if not request["show_bonds"]:
        export.append("--no-bonds")
    if request["boundary_images"]:
        images_file = args.output / "boundary_images.json"
        images_file.write_text(json.dumps(request["boundary_images"]))
        export += ["--boundary-images", str(images_file)]
    subprocess.run(export, check=True)
    manifest_path = scene_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    (entry,) = manifest["entries"]
    scene_file = scene_dir / entry["scene_file"]
    colors = request.get("colors")
    if colors is not None:
        scene = json.loads(scene_file.read_text())
        changed = _recolor(scene, colors)
        if changed == 0:
            raise RuntimeError("no scene sphere carried an atom index; cannot recolor")
        scene_file.write_text(json.dumps(scene, indent=2) + "\n")
        entry["recolored_spheres"] = changed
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
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
