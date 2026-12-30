"""Render a structure in WebGL using a separate Python environment.

Files in the same folder as this one contain a kit file that enables importing of
``crystal_toolkit``, so it is not imported in the ARCAS base environment (multi); instead,
``arcas.plots.render`` is executed as a subprocess via the path.

Parameters
----------
--request
    JSON file. ``structure`` (pymatgen ``Structure.as_dict()``), ``role``, ``radius_A``,
    ``view`` (elevation_deg, frame, azimuth_deg, yaw_deg), ``colors`` (atom-wise hex), ``port``,
    ``show_bonds``, ``show_outside_atoms``, ``show_boundary_atoms``,
    ``boundary_atom_tolerance``, ``boundary_images`` (``[[atom_index, [ia, ib, ic]], ...]``,
    list created by ARCAS ``render.boundary_images``), ``wrap_tolerance``, ``bond_radius_A``,
    ``show_cell``, ``cell_color`` (``#rrggbb``), ``cell_radius_A`` (Å or null). All values from
    ARCAS ``render.yaml``.
--output
    Creates a new working directory. If it already exists, does not overwrite and stops.

Behavior
--------
1. Create the scene using `export_structure.py` of the kit (only enclose a·b, perform rigid
   rotation a→x·a×b→z, CrystalNN); use `--wrap-tolerance` to apply wrapping tolerance as in
   ARCAS; if `show_bonds` is false, pass `--no-bonds`; if `show_outside_atoms` is false, pass
   `--no-outside-atoms`; even if `boundary_images` is empty, write it to
   `<output>/boundary_images.json` and pass it via `--boundary-images`; boundary detection is
   already handled by ARCAS, so it is not repeated here, and the built-in boundary module of
   Crystal Toolkit is not used.
2. Rewrite the scene using the render.yaml values without changing the coordinates.
   - Find the atom using tooltip `index:N` and color it with `colors` (element color map or
     atom-specific color).
   - Bonding: Crystal Toolkit draws two half-cylinders starting from one bond between two atoms.
     Each half is colored with the same shade as the bond half in light mode and has a radius of
     ``bond_radius_A``.
   - If ``show_cell`` is false, the cell line is replaced with a single line of length 0
     centered at each atom, making the cell invisible (capture still checks the cell group, so
     the group remains). If ``cell_radius_A`` is provided, the cell edges are replaced with
     cylinders of radius ``cell_radius_A`` colored with ``cell_color``. WebGL lines are fixed to
     1 px by the browser, so line thickness can only be set via cylinders.
   Does not rewrite the scene file if no values have changed; if values have changed, updates
   the scene SHA-256 in the manifest.
3. When requesting manifest's ``review_camera`` at the time of request, capture it using kit's
   ``capture_family_review.py``. The color of the 1 px cell line is set via ``--cell-color``
   (the native app fills only the line).

Output
------
(scene·metadata·manifest) at ``<output>/scene/``, ``<output>/render/sample.png``, and
``manifest.json``. Boundary images list (exactly as passed to the kit, possibly empty) at
``<output>/boundary_images.json``.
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

#: Scene name used by the `export_structure.py` script in the kit. Passed to
#: `capture_family_review.py --only`.
SAMPLE_ID = "sample"

#: Pattern for reading original atomic numbers in the tooltip of a CT scene (Crystal Toolkit
#: 2026.7.20 format).
_INDEX = re.compile(r"index:(\d+)")


def _recolor(node, colors: list[str | None]) -> int:
    """Return the number of atoms in the scene's ``atoms`` with element-specific colors based on atomic
    numbers.
    """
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
    """Return all primitive dicts in scene where type is kind."""
    if isinstance(node, dict):
        if node.get("type") == kind:
            yield node
        for value in node.values():
            yield from _primitives(value, kind)
    elif isinstance(node, list):
        for value in node:
            yield from _primitives(value, kind)


def _restyle_bonds(node, atom_colors: dict, radius: float) -> int:
    """Rebind the half-union atoms by color and modify the radius. Return the count of rebound
    half-unions.

    Crystal Toolkit groups bonded half-atoms into color-based cylinders primitive. When atom
    colors change, multiple colors may appear within a group, so the group is split back to the
    original color of the starting point. The starting point is a float identical to the sphere
    center of the atom (Crystal Toolkit uses the same site coordinates). If no matching sphere
    is found, it stops without estimation.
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
    """Render the scene using render.yaml values (atom color, bond radius, cell display and thickness)
    and return the modified amount.
    """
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
    # When hiding a cell, removing the line causes the capture's screen fitting to stall with an
    # infinite bounding box; when hiding a group, it stalls in the cell check. Thus, replace the
    # line with a single line of length 0 centered at the first atom. The line remains invisible
    # within the atom, and screen fitting now aligns with atoms rather than the cell.
    hidden_at = next(iter(atom_colors))
    for group in scene["contents"]:
        if group.get("name") == "bonds":
            bond_halves += _restyle_bonds(group, atom_colors, request["bond_radius_A"])
        elif group.get("name") == "unit_cell" and not request["show_cell"]:
            for lines in _primitives(group, "lines"):
                hidden_cell_lines += len(lines["positions"]) // 2
                lines["positions"] = [list(hidden_at), list(hidden_at)]
        elif group.get("name") == "unit_cell" and request["cell_radius_A"] is not None:
            # Lines are lists of line segments connecting pairs of points. Each segment is
            # converted into a cylindrical pair. Groups are preserved to pass the cell capture
            # check. Cylindrical pairs properly truncate the front edge to align with atoms.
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
    # Boundary images are always passed even if empty, otherwise the kit would not use its own
    # copy of Crystal Toolkit (0.05 rule, bulk enabled) and both modes would draw the same atom
    # configuration. The basic scene for surface role remains unchanged.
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
    # The basic VESTA color and bond radius values of 0.1·cell are preserved as-is, so the kit
    # does not modify the input file.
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
