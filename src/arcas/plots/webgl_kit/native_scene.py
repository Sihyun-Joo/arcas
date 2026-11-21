"""Native crystal geometry and graph-to-scene export helpers."""
from __future__ import annotations
import hashlib
import json
import re
import warnings
import crystal_toolkit
from crystal_toolkit.core.legend import Legend
from monty.json import MontyEncoder
import numpy as np
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Lattice, Structure

def canonical_scene_kind(kind):
    """Normalize legacy input roles without changing the stored source asset."""
    return {
        'primitive': 'slab_unit',
        'primitive_plane': 'slab_unit',
        'prim_plane_terminated': 'slab_unit',
        'prim_plane': 'oriented_bulk',
    }.get(kind, kind)


def canonical_scene_identifier(identifier):
    """Map the rendering kit's legacy surface sample alias at the input boundary."""
    if identifier is None:
        return None
    return (identifier.replace('_prim_plane_terminated_', '_slab_unit_')
            .replace('_primitive_plane_', '_slab_unit_')
            .replace('_primitive_', '_slab_unit_')
            .replace('_prim_plane_', '_oriented_bulk_'))


def canonical_scene_label(label, kind):
    """Expose current display terms while retaining original provenance text."""
    label = re.sub(r'primitive[- _]?planes?', 'slab unit', label, flags=re.IGNORECASE)
    if canonical_scene_kind(kind) == 'oriented_bulk':
        label = re.sub(r'\bprim_plane\b', 'oriented_bulk', label)
    if canonical_scene_kind(kind) == 'slab_unit':
        label = re.sub(r'\bprim_plane_terminated\b', 'slab_unit', label)
        label = re.sub(r'(?<=\| )primitive\b', 'slab_unit', label)
    return label


def sha_json(data):
    return hashlib.sha256(json.dumps(data, cls=MontyEncoder, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()

def write_json(path, data):
    path.write_text(json.dumps(data, cls=MontyEncoder, indent=2) + '\n')

def camera_basis(elevation=45, azimuth=32):
    """Return orthonormal right/up/eye vectors for a shared browser camera."""
    e, a = np.deg2rad([elevation, azimuth])
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    up = np.array([np.sin(a) * np.sin(e), np.cos(a) * np.sin(e), np.cos(e)])
    return np.stack([right, up, np.cross(right, up)])

def canonical_structure(structure):
    """Rigidly align a with x and a×b with z; preserve every fraction."""
    cell = structure.lattice.matrix
    a = cell[0] / np.linalg.norm(cell[0])
    n = np.cross(cell[0], cell[1])
    n /= np.linalg.norm(n)
    rotation = np.stack([a, np.cross(n, a), n])
    result = Structure(Lattice(cell @ rotation.T), structure.species,
                       structure.frac_coords.copy(), to_unit_cell=False,
                       site_properties=structure.site_properties,
                       properties=structure.properties)
    assert np.allclose(result.frac_coords, structure.frac_coords, atol=1e-12)
    assert np.allclose(result.cart_coords, structure.cart_coords @ rotation.T,
                       atol=1e-10)
    return result, rotation

def crystalnn_graph(structure, exclude_c_images):
    """Use CrystalNN, optionally retaining only edges inside the saved c cut."""
    fractional = structure.frac_coords.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        graph = StructureGraph.from_local_env_strategy(structure, CrystalNN())
    assert np.allclose(graph.structure.frac_coords, fractional, atol=1e-12)
    total = graph.graph.number_of_edges()
    c_edges = [(u, v, key) for u, v, key, data in graph.graph.edges(keys=True, data=True)
               if int(data.get('to_jimage', (0, 0, 0))[2]) != 0]
    if exclude_c_images:
        graph.graph.remove_edges_from(c_edges)
    return graph, {
        'algorithm': 'pymatgen.analysis.local_env.CrystalNN',
        'algorithm_parameters': 'Installed package defaults; no distance-cutoff substitution.',
        'CrystalNN_edge_count_before_display_filter': total,
        'c_image_edge_count': len(c_edges),
        'c_image_edges_removed': len(c_edges) if exclude_c_images else 0,
        'edge_count_after_display_filter': graph.graph.number_of_edges(),
        'warnings': sorted({str(w.message) for w in caught}),
    }

def export_scene(graph, graph_metadata, *, identifier, label, kind,
                 output_dir, provenance, radius=0.5, scalar=True,
                 draw_image_atoms=None):
    """Export the official CT Scene JSON with standard display parameters."""
    # Legacy renderer input is normalized here; source coordinates/provenance stay intact.
    label = canonical_scene_label(label, kind)
    kind = canonical_scene_kind(kind)
    identifier = canonical_scene_identifier(identifier)
    source_fractional = graph.structure.frac_coords.copy()
    draw_image_atoms = not scalar if draw_image_atoms is None else draw_image_atoms
    # display_radius is a supported Legend override, not a coordinate change.
    graph.structure.add_site_property('display_radius', [float(radius)] * len(graph.structure))
    legend = Legend(graph.structure, color_scheme='VESTA', radius_scheme='uniform')
    scene = graph.get_scene(
        legend=legend,
        draw_image_atoms=draw_image_atoms,
        bonded_sites_outside_unit_cell=True,
        hide_incomplete_edges=True,
        bond_radius=0.1,
    )
    assert np.allclose(graph.structure.frac_coords, source_fractional, atol=1e-12)
    scene_json = scene.to_json()
    sites = sorted(graph._get_sites_to_draw(
        draw_image_atoms=draw_image_atoms, bonded_sites_outside_unit_cell=True))
    if scalar:
        assert all(image[2] == 0 for _, image in sites)
    scene_file = output_dir / f'{identifier}.scene.json'
    metadata_file = output_dir / f'{identifier}.metadata.json'
    write_json(scene_file, scene_json)
    metadata = {
        'id': identifier, 'label': label, 'kind': kind,
        'renderer': 'Official Crystal Toolkit StructureGraph.get_scene; browser CrystalToolkitScene WebGL.',
        'provenance': provenance, 'graph': graph_metadata,
        'input_site_count': len(graph.structure), 'displayed_site_count': len(sites),
        'displayed_source_indices_and_lattice_images': sites,
        'scene_sha256': hashlib.sha256(scene_file.read_bytes()).hexdigest(),
        'rendered_structure': graph.structure.as_dict(),
        'rendered_fractional_coordinates': graph.structure.frac_coords.tolist(),
        'rendered_cartesian_coordinates_A': graph.structure.cart_coords.tolist(),
        'display': {'color_scheme': 'VESTA', 'radius_strategy': 'uniform',
                    'uniform_radius_A': radius, 'supported_radius_override': 'display_radius site property',
                    'bond_radius_A': 0.1, 'draw_image_atoms': draw_image_atoms,
                    'bonded_sites_outside_unit_cell': True,
                    'hide_incomplete_edges': True,
                    'polyhedra': 'Official CT default; no manually constructed polyhedra.',
                    'c_periodic_neighbor_images': not scalar},
        'suggested_camera': {'projection': 'orthographic',
                   'elevation_degrees': 45 if scalar else 90,
                   'azimuth_degrees': 32 if scalar else 0,
                   'right_up_eye_rows': camera_basis(45 if scalar else 90, 32 if scalar else 0).tolist(),
                   'coordinate_frame': 'a→+x; normal a×b→+z' if scalar else 'authors-released conventional CIF frame',
                   'axisView': 'HIDDEN',
                   'actual_camera_source': 'Browser capture metadata; this scene contains no camera.'},
    }
    write_json(metadata_file, metadata)
    print(f'{identifier}: {len(graph.structure)} source sites, {len(sites)} displayed, '
          f'{graph.graph.number_of_edges()} graph edges', flush=True)
    return {'id': identifier, 'label': label, 'kind': kind,
            'scene_file': scene_file.name, 'metadata_file': metadata_file.name,
            'source_atom_count': len(graph.structure), 'displayed_atom_count': len(sites),
            'radius_A': radius, 'surface_id': provenance.get('surface_id')}
