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
    args = p.parse_args()
    if args.radius <= 0:
        p.error('--radius must be positive')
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
        ab[np.abs(ab-nearest) <= 1e-10] = nearest[np.abs(ab-nearest) <= 1e-10]
        frac[:, :2] = np.mod(ab, 1.)
        structure = Structure(structure.lattice, structure.species, frac,
                              to_unit_cell=False, site_properties=structure.site_properties)
        assert np.array_equal(structure.frac_coords[:, 2], source.frac_coords[:, 2])
    aligned, rotation = canonical_structure(structure)
    graph, graph_info = crystalnn_graph(aligned, exclude_c_images=surface)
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
                         radius=args.radius, scalar=surface, draw_image_atoms=not surface)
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
