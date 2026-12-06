"""Export a CIF/POSCAR/pymatgen JSON to the SCALAR native CT scene format.

Works both inside SCALAR and in the accompanying portable rendering kit.
This is a renderer input adapter, not a slab generator or relaxation tool.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE if (HERE / 'native_scene.py').exists() else HERE.parent / 'figure1' / 'code'
sys.path.insert(0, str(CODE))
import numpy as np
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.core import Structure
from native_scene import canonical_scene_kind, canonical_structure, crystalnn_graph, export_scene, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--output', type=Path, required=True, help='New scene directory; do not reuse.')
    p.add_argument('--role', choices=['slab_unit', 'oriented_bulk', 'slab', 'bulk', 'top', 'primitive'],
                   default='slab',
                   help='Input structure role; primitive is a legacy alias for slab_unit.')
    p.add_argument('--radius', type=float, default=.8)
    # ARCAS 추가(2026-11-30): 결합 끄기와 a·b 경계 이미지. 둘 다 없으면 원본과 같은 scene을 만든다.
    p.add_argument('--no-bonds', action='store_true',
                   help='ARCAS: draw no bonds (empty graph), hence no bonded atoms outside the cell.')
    p.add_argument('--boundary-images', type=Path,
                   help='ARCAS: JSON [[atom index, [ia, ib, ic]], ...] of the only lattice images to draw '
                        '(from arcas.plots.render.boundary_images; ic is 0 for surface roles). '
                        'Crystal Toolkit\'s own 0.05 image rule is then not used, even for an empty list.')
    # ARCAS 추가(2026-12-05): 결합을 따라 붙는 셀 밖 원자를 그리지 않는다(render.yaml show_outside_atoms: false).
    p.add_argument('--no-outside-atoms', action='store_true',
                   help='ARCAS: keep bonds only between drawn atoms; draw no bonded atoms outside the cell.')
    # ARCAS 추가(2026-12-01): a·b 감싸기 오차. ARCAS는 render.yaml의 wrap_tolerance를 항상 넘겨 두 mode가
    # 같은 감싸기를 하게 한다(경계 이미지의 원자 번호·이동이 맞아야 하므로). 기본값은 원본 kit의 값이다.
    p.add_argument('--wrap-tolerance', type=float, default=1e-10,
                   help='ARCAS: a/b fractions this close to an integer are snapped before wrapping.')
    args = p.parse_args()
    if args.radius <= 0:
        p.error('--radius must be positive')
    if not args.wrap_tolerance > 0:
        p.error('--wrap-tolerance must be positive')
    # Preserve the caller's explicit JSON cell/coordinates. CIF loading may
    # expand symmetry; record both file hash and the parsed structure.
    if args.input.suffix.lower() == '.json':
        data = json.loads(args.input.read_text())
        structure = Structure.from_dict(data.get('structure', data))
    else:
        structure = Structure.from_file(str(args.input))
    if not structure.is_ordered or not len(structure):
        p.error('Supply a non-empty ordered structure (resolve partial occupancy scientifically).')
    source = structure.copy()
    # Legacy CLI input is accepted only at this adapter boundary. New scene output
    # always uses canonical names, while both bulk roles retain c-periodic neighbors.
    role = canonical_scene_kind(args.role)
    surface = role in {'slab_unit', 'slab', 'top'}
    if surface:
        frac = structure.frac_coords.copy()
        ab = frac[:, :2].copy()
        nearest = np.rint(ab)
        snap = np.abs(ab-nearest) <= args.wrap_tolerance  # ARCAS 수정: 원본은 1e-10 고정
        ab[snap] = nearest[snap]
        frac[:, :2] = np.mod(ab, 1.)
        structure = Structure(structure.lattice, structure.species, frac,
                              to_unit_cell=False, site_properties=structure.site_properties)
        assert np.array_equal(structure.frac_coords[:, 2], source.frac_coords[:, 2])
    aligned, rotation = canonical_structure(structure)
    # ARCAS 추가: 빈 graph면 결합도, 결합을 따라 붙는 셀 밖 원자도 생기지 않는다.
    if args.no_bonds:
        graph = StructureGraph.from_empty_graph(aligned)
        graph_info = {'algorithm': 'none: bonds disabled (ARCAS --no-bonds)',
                      'edge_count_after_display_filter': 0}
    else:
        graph, graph_info = crystalnn_graph(aligned, exclude_c_images=surface)
    draw_image_atoms = not surface
    if args.boundary_images is not None or args.no_outside_atoms:
        # ARCAS 추가: 경계 판정은 ARCAS(render.boundary_images)가 하고 여기서는 받은 목록만 그린다.
        # 두 mode가 같은 복제를 그리게 하려고 규칙을 이 파일에 두지 않는다. 잘못된 목록은 그리지 않고 멈춘다.
        # 표면 역할은 진공 slab을 c로 복제하지 않으므로 c 이동이 0이어야 한다. bulk 역할은 a·b·c 모두 받는다.
        extra = set()
        listed = [] if args.boundary_images is None else json.loads(args.boundary_images.read_text())
        for index, image in listed:
            # JSON의 list·실수를 Crystal Toolkit이 비교하는 (int, (int, int, int)) 꼴로 맞춘다.
            index, image = int(index), tuple(int(value) for value in image)
            if (not 0 <= index < len(aligned) or len(image) != 3 or image == (0, 0, 0)
                    or (surface and image[2] != 0)):
                p.error(f'invalid boundary image {index} {image}: need an atom index and a nonzero '
                        'lattice shift (no c shift for surface roles)')
            extra.add((index, image))
        original = graph._get_sites_to_draw
        outside = not args.no_outside_atoms

        def sites_to_draw(draw_image_atoms=True, bonded_sites_outside_unit_cell=False):
            # Crystal Toolkit의 이미지 판정(셀 면 0.05 고정, c 포함)은 쓰지 않는다. 셀 안 원자와
            # 셀 밖 결합 원자(결합을 켜고 outside일 때)에 ARCAS 목록만 더한다.
            return original(draw_image_atoms=False,
                            bonded_sites_outside_unit_cell=bonded_sites_outside_unit_cell and outside) | extra

        # get_scene과 export_scene이 self._get_sites_to_draw로 부르므로 인스턴스 속성이 먼저 쓰인다.
        graph._get_sites_to_draw = sites_to_draw
        graph_info['arcas_boundary_images'] = len(extra)
        graph_info['arcas_outside_atoms'] = outside
        draw_image_atoms = bool(extra)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = dict(source_file=str(args.input.resolve()),
                      source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                      parsed_source_structure=source.as_dict(),
                      display_ab_lattice_translations=(structure.frac_coords-source.frac_coords).tolist(),
                      rigid_rotation_rows=rotation.tolist(),
                      note='No relaxation, symmetrization, slab construction, or c wrapping.')
    entry = export_scene(graph, graph_info, identifier='sample',
                         label=f'{source.composition.reduced_formula} | {role}',
                         kind=role, output_dir=args.output, provenance=provenance,
                         radius=args.radius, scalar=surface, draw_image_atoms=draw_image_atoms)
    view = ({'elevation':35.26438968, 'frame':'custom', 'azimuth':45, 'yaw':0}
            if not surface else
            {'elevation':90 if role == 'top' else 16, 'frame':'b_edge',
             'azimuth':0, 'yaw':0 if role == 'top' else 5})
    entry['review_camera'] = view
    entry['scene_sha256'] = hashlib.sha256((args.output/entry['scene_file']).read_bytes()).hexdigest()
    write_json(args.output/'manifest.json', {'entries':[entry]})
    print(f'Scenes: {args.output.resolve()}\nCamera: {view}')


if __name__ == '__main__':
    main()
