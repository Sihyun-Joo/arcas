"""Assembly (add_on), cell alignment, particle, substitution, and shape index compatibility
testing.

Distance and spacing are separately verified using ASE's ``get_distances`` (with minimum image)
rather than being handled by the assembly module.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk as ase_bulk
from ase.geometry import get_distances

from arcas.structures.assembly import (
    add_on_flake_to_slab,
    add_on_particle_to_slab,
    add_on_slab_to_slab,
    rotate_overlayer,
    size_substrate,
)
from arcas.structures.bulk import Bulk
from arcas.structures.coincidence import (
    find_coincidence_cell,
    hnf_matrices,
    list_coincidence_cells,
    matrix_sqrt_2x2,
)
from arcas.structures.flake_builder import build_flake
from arcas.structures.flake_shapes import Circle, Hexagon, Rectangle
from arcas.structures.heterostructure import (
    COMPONENT_ARRAY,
    SOURCE_INDEX_ARRAY,
    Placement,
)
from arcas.structures.inplane_frames import reduced_basis, resolve_inplane_direction
from arcas.structures.particle_builder import build_particle
from arcas.structures.particle_shapes import Polyhedron, Sphere, wulff_polyhedron
from arcas.structures.shape_assessment import (
    assess_flake_shapes,
    substrate_rotational_order,
)
from arcas.structures.slicing import shortest_inplane_translation, slice_slab_unit
from arcas.structures.structure_config import AssemblyConfig, SlabBuildConfig
from arcas.structures.substitution import substitute_random

THIN = replace(SlabBuildConfig.from_yaml(), min_thickness_A=1.0)
HEX = np.array([[3.16, 0.0], [-1.58, 3.16 * np.sqrt(3) / 2]])


@lru_cache(maxsize=None)
def _bulk(name: str) -> Bulk:
    if (
        name == "MoS2"
    ):  # Set 1H-MoS₂ monolayer as a slice with bulk c = 20 Å (one slice = one monolayer)
        a, t = 3.16, 3.13
        atoms = Atoms(
            "MoS2",
            positions=[
                (0, 0, 10.0),
                (a / 2, a / (2 * np.sqrt(3)), 10.0 + t / 2),
                (a / 2, a / (2 * np.sqrt(3)), 10.0 - t / 2),
            ],
            cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]],
            pbc=True,
        )
    else:
        kind = {
            "Pt": "fcc",
            "Au": "fcc",
            "Cu": "fcc",
            "CeO2": "fluorite",
            "MgO": "rocksalt",
        }[name]
        a = {"Pt": 3.92, "Au": 4.08, "Cu": 3.61, "CeO2": 5.41, "MgO": 4.21}[name]
        atoms = ase_bulk(name, kind, a=a, cubic=True)
    return Bulk(atoms, bulk_id=None, cell_type="unknown")


@lru_cache(maxsize=None)
def _unit(name: str, miller: tuple[int, int, int]):
    units = _bulk(name).orient(miller).build_terminations().slab_units
    if (
        name == "MoS2"
    ):  # termination = atom with the smallest z-range that is not cut from the layer (within vdW gap)
        return min(
            units, key=lambda unit: float(np.ptp(unit.to_atoms().positions[:, 2]))
        )
    return units[0]


@lru_cache(maxsize=None)
def _flake():
    return build_flake(_unit("CeO2", (1, 1, 1)), Hexagon(8.0))


def _true_min_distance(atoms: Atoms) -> float:
    over = atoms.arrays[COMPONENT_ARRAY] == 1
    _, d = get_distances(
        atoms.positions[over],
        atoms.positions[~over],
        cell=atoms.cell,
        pbc=[True, True, False],
    )
    return float(d.min())


def _true_image_clearance(atoms: Atoms) -> float:
    over = atoms.positions[atoms.arrays[COMPONENT_ARRAY] == 1]
    cell = atoms.cell.array
    best = np.inf
    for i in range(-3, 4):
        for j in range(-3, 4):
            if i == j == 0:
                continue
            shift = i * cell[0] + j * cell[1]
            best = min(
                best,
                float(
                    np.linalg.norm(over[:, None] - (over[None] + shift), axis=2).min()
                ),
            )
    return best


# ------------------------------------------------------------------ flake → slab
def test_full_period_scan_keeps_order_anchor_gap_and_clearance():
    flake = _flake()
    first = add_on_flake_to_slab(
        flake,
        _unit("MoS2", (0, 0, 1)),
        Placement(anchor_overlayer="axis", gap_A=2.7),
        slab_config=THIN,
    )
    config = AssemblyConfig.from_yaml()
    reference = first.to_atoms()
    for angle in range(0, 120, 20):
        result = rotate_overlayer(first, to_deg=float(angle))
        atoms = result.to_atoms()
        assert np.array_equal(atoms.numbers, reference.numbers)
        assert np.array_equal(
            atoms.arrays[SOURCE_INDEX_ARRAY], reference.arrays[SOURCE_INDEX_ARRAY]
        )
        assert result.metadata["assembly"]["axis_xy_A"] == pytest.approx(
            first.metadata["assembly"]["axis_xy_A"]
        )
        assert _true_min_distance(atoms) == pytest.approx(2.7, abs=1e-6)
        assert _true_image_clearance(atoms) >= config.image_gap_A


def test_height_mode_offsets_and_offset_xy_do_not_resize_the_substrate():
    flake = _flake()
    substrate = _unit("MoS2", (0, 0, 1))
    base = add_on_flake_to_slab(
        flake, substrate, Placement(height_A=3.1), slab_config=THIN
    )
    assert base.metadata["assembly"]["measured_height_A"] == pytest.approx(
        3.1, abs=1e-9
    )
    moved = add_on_flake_to_slab(
        flake,
        substrate,
        Placement(height_A=3.1, offset_frac=(1 / 3, 2 / 3)),
        slab_config=THIN,
    )
    shift = np.array(moved.metadata["assembly"]["axis_xy_A"]) - np.array(
        base.metadata["assembly"]["axis_xy_A"]
    )
    assert shift == pytest.approx(np.array([1 / 3, 2 / 3]) @ HEX, abs=1e-6)
    pushed = add_on_flake_to_slab(
        flake,
        substrate,
        Placement(height_A=3.1, offset_xy_A=(5.0, 0.0)),
        slab_config=THIN,
    )
    assert (
        pushed.metadata["assembly"]["substrate_repeat"]
        == base.metadata["assembly"]["substrate_repeat"]
    )


def test_rotate_overlayer_keeps_custom_config_and_options():
    config = replace(
        AssemblyConfig.from_yaml(), default_gap_A=3.0, vacuum_A=25.0, image_gap_A=6.0
    )
    first = add_on_flake_to_slab(
        _flake(), _unit("MoS2", (0, 0, 1)), config=config, slab_config=THIN
    )
    turned = rotate_overlayer(first, by_deg=10.0)
    assert _true_min_distance(turned.to_atoms()) == pytest.approx(3.0, abs=1e-6)
    assert turned.to_atoms().cell[2, 2] == pytest.approx(
        first.to_atoms().cell[2, 2], abs=1.0
    )
    again = rotate_overlayer(first, by_deg=0.0)
    assert np.allclose(again.to_atoms().positions, first.to_atoms().positions)
    with pytest.raises(ValueError):
        rotate_overlayer(first)


def test_substitutions_survive_rotation():
    first = add_on_flake_to_slab(_flake(), _unit("MoS2", (0, 0, 1)), slab_config=THIN)
    atoms = first.to_atoms()
    doped = substitute_random(
        first,
        replace="Ce",
        by="Zr",
        count=5,
        seed=2,
        mask=atoms.arrays[COMPONENT_ARRAY] == 1,
    )
    doped = substitute_random(
        doped,
        replace="Mo",
        by="W",
        count=4,
        seed=2,
        mask=atoms.arrays[COMPONENT_ARRAY] == 0,
    )
    turned = rotate_overlayer(doped, by_deg=15.0)
    assert (
        turned.to_atoms().get_chemical_symbols()
        == doped.to_atoms().get_chemical_symbols()
    )
    assert len(turned.metadata["substitutions"]) == 2


def test_components_tags_and_lineage_are_kept():
    pt = Bulk(
        ase_bulk("Pt", "fcc", a=3.92, cubic=True),
        bulk_id="mp-126",
        cell_type="conventional",
    )
    unit = pt.orient((1, 1, 1)).build_terminations().slab_units[0]
    flake = _flake()
    slab = size_substrate(unit, 12.0)
    result = add_on_flake_to_slab(flake, slab, check_images=False)
    atoms = result.to_atoms()
    assert len(result.substrate_atoms()) == len(slab) and len(
        result.overlayer_atoms()
    ) == len(flake)
    assert np.array_equal(atoms.get_tags()[: len(slab)], slab.to_atoms().get_tags())
    assert np.all(atoms.get_tags()[len(slab) :] == 0)
    assert np.array_equal(
        atoms.arrays["atom_uid"][: len(slab)], slab.to_atoms().arrays["atom_uid"]
    )
    assert result.metadata["substrate_lineage"]["surface_id"] == slab.surface_id


def test_too_small_slab_is_rejected_and_placement_is_validated():
    small = _unit("MoS2", (0, 0, 1)).build_slab("adsorption", config=THIN)
    with pytest.raises(ValueError, match="image"):
        add_on_flake_to_slab(_flake(), small)
    for bad in (
        dict(height_A=3.0, gap_A=2.0),
        dict(anchor_substrate="axis"),
        dict(anchor_overlayer=True),
        dict(anchor_overlayer=-1),
    ):
        with pytest.raises(ValueError):
            Placement(**bad)
    with pytest.raises(ValueError):
        resolve_inplane_direction(
            (0, 0, 1), frame_cell=None, conventional_cell=np.eye(3)
        )


def test_uvw_alignment_on_the_substrate_side():
    pt = _bulk("Pt").orient((1, 1, 1))
    unit = pt.build_terminations().slab_units[0]
    result = add_on_flake_to_slab(
        _flake(),
        unit,
        Placement(align_substrate=(1, -1, 0)),
        substrate_oriented_bulk=pt,
    )
    # The a-axis of the rolled flake should be parallel to the in-plane projection of the
    # substrate [1-10] facet.
    from arcas.structures.slicing import conventional_cell_in_frame

    target = np.array([1, -1, 0]) @ conventional_cell_in_frame(pt)
    flake_a = _flake().frame_cell[0, :2]
    turned = (
        np.degrees(np.arctan2(flake_a[1], flake_a[0]))
        + result.metadata["assembly"]["rotation_applied_deg"]
    )
    difference = (turned - np.degrees(np.arctan2(target[1], target[0]))) % 360.0
    assert min(difference, 360.0 - difference) == pytest.approx(0.0, abs=1e-6)


# Lattice helper and compatible cell
def test_reduction_terminates_on_exact_half_ratios():
    for det in range(1, 101):
        for hnf in hnf_matrices(det):
            basis = reduced_basis(hnf @ HEX)
            assert abs(np.linalg.det(basis)) == pytest.approx(
                det * abs(np.linalg.det(HEX))
            )
    assert np.linalg.norm(
        reduced_basis(np.array([[23, 0], [0, 1]]) @ HEX)[0]
    ) == pytest.approx(3.16)


def test_hnf_enumerates_every_sublattice():
    assert (
        len(list(hnf_matrices(2))) == 3
        and len(list(hnf_matrices(3))) == 4
        and len(list(hnf_matrices(4))) == 7
    )
    root3 = find_coincidence_cell(
        HEX,
        HEX
        * np.sqrt(3)
        @ np.array(
            [
                [np.cos(np.pi / 6), np.sin(np.pi / 6)],
                [-np.sin(np.pi / 6), np.cos(np.pi / 6)],
            ]
        ),
        max_area_A2=50.0,
        max_strain=1e-6,
        max_rotation_deg=1e-6,
    )
    assert root3.area_A2 == pytest.approx(3 * abs(np.linalg.det(HEX)))


def test_matrix_square_root_is_exact():
    theta = np.radians(0.8)
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    deformation = rotation @ np.array([[1.03, 0.01], [0.01, 0.98]])
    root = matrix_sqrt_2x2(deformation)
    assert root @ root == pytest.approx(deformation, abs=1e-12)


def test_slab_on_identical_slab_needs_no_strain():
    pt = _unit("Pt", (1, 1, 1))
    info = add_on_slab_to_slab(pt, pt).metadata["assembly"]
    assert info["max_abs_strain"] == pytest.approx(0.0, abs=1e-9)
    assert info["substrate_matrix"] == [[1, 0], [0, 1]]


@pytest.mark.parametrize("strain_on", ["overlayer", "substrate", "both"])
def test_slab_on_slab_lattices_match_exactly(strain_on):
    au, pt = _unit("Au", (1, 1, 1)), _unit("Pt", (1, 1, 1))
    # Rotating by 3° to align introduces a deformation with a rotational component
    # (approximately −3°): verify whether the square root distribution accurately accounts for
    # the rotation.
    result = add_on_slab_to_slab(
        au,
        pt,
        Placement(rotation_deg=3.0),
        strain_on=strain_on,
        max_strain=0.05,
        max_area_A2=200.0,
        max_rotation_deg=5.0,
    )
    info = result.metadata["assembly"]
    atoms = result.to_atoms()
    cell2d = atoms.cell.array[:2, :2]
    pt_area = abs(
        np.linalg.det(
            np.array(info["substrate_matrix"]) @ pt.to_atoms().cell.array[:2, :2]
        )
    )
    if strain_on == "overlayer":
        assert abs(np.linalg.det(cell2d)) == pytest.approx(pt_area, rel=1e-9)
    # Shifting the surface atoms by the cell vector exactly overlaps with the same layer atoms
    # (no misalignment at the boundary).
    over = atoms.positions[atoms.arrays[COMPONENT_ARRAY] == 1]
    for vector in cell2d:
        moved = over + np.r_[vector, 0.0]
        _, d = get_distances(moved, over, cell=atoms.cell, pbc=[True, True, False])
        assert d.min(axis=1).max() < 1e-6
    assert _true_min_distance(atoms) == pytest.approx(
        AssemblyConfig.from_yaml().default_gap_A, abs=1e-6
    )


def test_slab_on_slab_on_monolayer_finishes_and_reports_failures():
    mos2 = slice_slab_unit(_unit("MoS2", (0, 0, 1)), 1)
    result = add_on_slab_to_slab(
        _unit("Pt", (1, 1, 1)),
        mos2,
        Placement(rotation_deg=7.0),
        max_area_A2=600.0,
        max_strain=0.05,
    )
    assert result.metadata["assembly"]["max_abs_strain"] <= 0.05
    with pytest.raises(ValueError, match="least-strained"):
        add_on_slab_to_slab(
            _unit("Au", (1, 1, 1)),
            _unit("Pt", (1, 1, 1)),
            max_strain=0.001,
            max_area_A2=30.0,
        )


def test_slab_on_slab_substitution_blocks_rotation():
    pt = _unit("Pt", (1, 1, 1))
    result = add_on_slab_to_slab(pt, pt)
    doped = substitute_random(result, replace="Pt", by="Ni", count=1, seed=0)
    with pytest.raises(ValueError, match="edited after assembly"):
        rotate_overlayer(doped, by_deg=5.0)


# Particle
def test_particle_shapes_symmetry_and_facets():
    pt = _bulk("Pt")
    sphere = build_particle(pt, Sphere(6.0))
    assert sphere.composition == {"Pt": len(sphere)}
    octa = build_particle(pt, Polyhedron({(1, 1, 1): 6.0}))
    assert len(octa.planes) == 8 and len(set(octa.facet_atom_counts().values())) == 1
    cubo = build_particle(pt, Polyhedron({(1, 0, 0): 7.0, (1, 1, 1): 10.0}))
    assert (
        sum(cubo.largest_facet()) in (-1, 1)
        and cubo.facet_atom_counts()[cubo.largest_facet()] > 3
    )
    wulff = build_particle(
        pt, wulff_polyhedron({(1, 1, 1): 1.0, (1, 0, 0): 1.1}, inradius_A=6.0)
    )
    assert {tuple(p["family"]) for p in wulff.metadata["planes"]} == {
        (1, 1, 1),
        (1, 0, 0),
    }
    assert max(wulff.metadata["family_distance_spread_A"].values()) == pytest.approx(
        0.0, abs=1e-6
    )
    with pytest.raises(ValueError, match="polar point group"):
        build_particle(pt, Polyhedron({(0, 0, 1): 5.0}, expand_symmetry="none"))


def test_compound_particle_contact_and_placement():
    particle = build_particle(_bulk("MgO"), Polyhedron({(1, 0, 0): 5.0}))
    assert particle.composition["Mg"] == particle.composition["O"]
    turned = particle.oriented_for_contact((1, 1, 1))
    assert turned.facet_normal((1, 1, 1)) == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
    result = add_on_particle_to_slab(
        particle, _unit("MoS2", (0, 0, 1)), contact_facet=(0, 0, 1), slab_config=THIN
    )
    assert result.metadata["contact_facet"] == [0, 0, 1]
    assert _true_min_distance(result.to_atoms()) == pytest.approx(
        AssemblyConfig.from_yaml().default_gap_A, abs=1e-6
    )
    turned_again = rotate_overlayer(result, by_deg=30.0)
    assert turned_again.metadata["contact_facet"] == [0, 0, 1]


# Substitution
def test_substitution_quotas_seed_and_mask():
    flake = build_flake(
        _unit("CeO2", (1, 1, 1)), Hexagon(8.0), thickness=2, slice_alignment="translate"
    )
    doped = substitute_random(
        flake, replace="Ce", by="Zr", fraction=0.5, seed=3, group_by="slice_index"
    )
    record = doped.metadata["substitutions"][-1]
    per_slice = np.bincount(
        flake.to_atoms().arrays["slice_index"][
            np.array(flake.to_atoms().get_chemical_symbols()) == "Ce"
        ]
    )
    total = int(np.floor(0.5 * per_slice.sum() + 0.5))
    expected = [int(np.floor(0.5 * n)) for n in per_slice]
    for k in range(len(expected)):
        if sum(expected) < total and expected[k] < per_slice[k]:
            expected[k] += 1
    assert [record["per_group"][k] for k in range(len(per_slice))] == expected
    assert doped.composition["Zr"] == total
    again = substitute_random(
        flake, replace="Ce", by="Zr", fraction=0.5, seed=3, group_by="slice_index"
    )
    assert (
        again.to_atoms().get_chemical_symbols()
        == doped.to_atoms().get_chemical_symbols()
    )
    atoms = flake.to_atoms()
    bottom = atoms.arrays["slice_index"] == 0
    partial = substitute_random(
        atoms, replace="Ce", by="Hf", count=2, seed=0, mask=bottom
    )
    symbols = np.array(partial.get_chemical_symbols())
    assert np.sum(symbols == "Hf") == 2 and np.all(bottom[symbols == "Hf"])
    for bad in (
        dict(replace="Pt", by="Hf", count=1),
        dict(replace="Ce", by="Hf", count=1, fraction=0.1),
        dict(replace="Ce", by="Hf", fraction=1.5),
    ):
        with pytest.raises(ValueError):
            substitute_random(atoms, seed=0, **bad)


# Miller indices
def test_substrate_rotational_order_follows_the_placement_axis():
    mos2 = slice_slab_unit(_unit("MoS2", (0, 0, 1)), 1)
    assert substrate_rotational_order(mos2) == 3
    cu = _unit("Cu", (1, 0, 0))
    assert substrate_rotational_order(cu) == 4
    assert (
        substrate_rotational_order(cu, placement=Placement(offset_frac=(0.5, 0.0))) == 2
    )


def test_assessment_flags_rectangles_and_duplicates():
    unit = _unit("CeO2", (1, 1, 1))
    nn = float(np.linalg.norm(shortest_inplane_translation(unit, symprec_A=0.01)))
    hexagon = build_flake(unit, Hexagon(3 * nn))
    same = build_flake(unit, Hexagon(3 * nn + 0.1))
    rectangle = build_flake(unit, Rectangle(20.0, 14.0))
    circle = build_flake(unit, Circle(10.0))
    rows = assess_flake_shapes(
        [hexagon, same, rectangle, circle],
        slice_slab_unit(_unit("MoS2", (0, 0, 1)), 1),
        labels=["hex", "hex_copy", "rect", "circle"],
        slab_config=THIN,
    )
    by_label = {row.label: row for row in rows}
    assert by_label["rect"].symmetry_compatible is False
    assert (
        by_label["hex"].symmetry_compatible and by_label["circle"].symmetry_compatible
    )
    assert by_label["hex_copy"].duplicate_of == "hex"
    assert rows[-1].label == "rect"
    assert by_label["hex"].scan_period_deg == pytest.approx(120.0)


# Second review regression test
def test_slab_on_slab_keeps_the_layer_order_of_both_slabs():
    mos2 = slice_slab_unit(_unit("MoS2", (0, 0, 1)), 1)
    pt = _unit("Pt", (1, 1, 1))
    result = add_on_slab_to_slab(pt, mos2, max_area_A2=600.0, max_strain=0.05)
    atoms = result.to_atoms()
    sub = atoms[atoms.arrays[COMPONENT_ARRAY] == 0]
    z_mo = sub.positions[np.array(sub.get_chemical_symbols()) == "Mo", 2]
    z_s = sub.positions[np.array(sub.get_chemical_symbols()) == "S", 2]
    assert z_s.min() < z_mo.min() and z_s.max() > z_mo.max()  # Maintain S–Mo–S sequence
    over = atoms.positions[atoms.arrays[COMPONENT_ARRAY] == 1, 2]
    layers = np.unique(np.round(over - over.min(), 2))
    reference = np.unique(
        np.round(pt.to_atoms().positions[:, 2] - pt.to_atoms().positions[:, 2].min(), 2)
    )
    assert layers == pytest.approx(reference, abs=0.02)
    assert over.min() > z_s.max()


def test_overlayer_arrays_follow_into_the_heterostructure():
    pt = Bulk(
        ase_bulk("Pt", "fcc", a=3.92, cubic=True),
        bulk_id="mp-126",
        cell_type="conventional",
    )
    unit = pt.orient((1, 1, 1)).build_terminations().slab_units[0]
    flake = build_flake(unit, Hexagon(6.0), thickness=2)
    result = add_on_flake_to_slab(flake, _unit("MoS2", (0, 0, 1)), slab_config=THIN)
    atoms = result.to_atoms()
    over = atoms.arrays[COMPONENT_ARRAY] == 1
    assert np.array_equal(
        atoms.arrays["parent_atom_uid"][over],
        flake.to_atoms().arrays["parent_atom_uid"],
    )
    assert np.array_equal(
        atoms.arrays["slice_index"][over], flake.to_atoms().arrays["slice_index"]
    )
    assert np.all(atoms.arrays["slice_index"][~over] == -1)
    doped = substitute_random(
        result,
        replace="Pt",
        by="Ni",
        fraction=0.5,
        seed=0,
        group_by="slice_index",
        mask=over,
    )
    assert doped.overlayer.metadata["substitutions"][-1]["by"] == "Ni"


def test_trim_is_fast_on_large_flakes():
    import time

    unit = _unit("CeO2", (1, 1, 1))
    start = time.perf_counter()
    flake = build_flake(unit, Circle(25.0), thickness=2, stoichiometry="trim")
    assert time.perf_counter() - start < 5.0
    assert flake.composition["O"] == 2 * flake.composition["Ce"]


def test_slice_slab_unit_rejects_terminations_that_cut_a_layer():
    units = _bulk("MoS2").orient((0, 0, 1)).build_terminations().slab_units
    intact = [unit for unit in units if np.ptp(unit.to_atoms().positions[:, 2]) < 4.0]
    broken = [unit for unit in units if np.ptp(unit.to_atoms().positions[:, 2]) >= 4.0]
    assert intact and broken
    assert len(slice_slab_unit(intact[0], 1)) == 3
    for unit in broken:
        with pytest.raises(ValueError, match="cuts through a bonded layer"):
            slice_slab_unit(unit, 1)
    # 3D-coupled crystals do not reject any termination.
    for unit in _bulk("CeO2").orient((1, 1, 1)).build_terminations().slab_units:
        assert len(slice_slab_unit(unit, 1)) > 0


def test_slab_substitution_keeps_slab_attributes_and_survives_assembly():
    """Return the slab with symbolic representations of atoms while preserving original slab properties
    and structure in the assembled result.
    """

    from arcas.structures.slab import Slab

    slab = size_substrate(
        _unit("Pt", (1, 1, 1)), 12.0
    )  # CeO2 hex 8 Å flake + image spacing added to accommodate size
    doped = substitute_random(slab, replace="Pt", by="Au", fraction=0.25, seed=1)
    assert isinstance(doped, Slab)
    assert (doped.purpose, doped.repeat, doped.vacuum_A, doped.parent_structure_id) == (
        slab.purpose,
        slab.repeat,
        slab.vacuum_A,
        slab.parent_structure_id,
    )
    # The substituted structure does not use the clean surface ID.
    assert (
        doped.surface_id is None
        and doped.metadata["parent_surface_id"] == slab.surface_id
    )
    before, after = slab.to_atoms(), doped.to_atoms()
    assert np.array_equal(before.get_tags(), after.get_tags())
    assert np.allclose(before.positions, after.positions)
    assert after.get_chemical_symbols().count("Au") == round(0.25 * len(after))
    assert doped.metadata["substitutions"][0]["by"] == "Au"
    with pytest.raises(ValueError):
        slab.with_symbols(["Pt"])
    assembled = add_on_flake_to_slab(_flake(), doped)
    substrate = assembled.to_atoms()[assembled.substrate_indices]
    assert substrate.get_chemical_symbols() == after.get_chemical_symbols()
    assert isinstance(assembled.substrate, Slab)


# Sixth review incorporated
def _pyrite() -> Bulk:
    from ase.spacegroup import crystal

    atoms = crystal(
        ["Fe", "S"],
        basis=[(0, 0, 0), (0.385, 0.385, 0.385)],
        spacegroup=205,
        cellpar=[5.417] * 3 + [90] * 3,
    )
    return Bulk(atoms, bulk_id=None)


def test_family_symmetry_point_group_vs_lattice():
    """Return the {210} facet of pyrite (Pa-3) as 12 faces in point group and 24 faces in lattice
    (ARCAS Wulff definition); issue a warning when unfolding in point group.
    """

    from arcas.structures.millers import equivalent_millers

    pyrite = _pyrite()
    assert len(equivalent_millers(pyrite, (2, 1, 0))) == 12
    assert len(equivalent_millers(pyrite, (2, 1, 0), symmetry="lattice")) == 24
    pt = _bulk("Pt")
    for miller, count in (((1, 1, 1), 8), ((1, 0, 0), 6), ((1, 1, 0), 12)):
        assert (
            len(equivalent_millers(pt, miller))
            == len(equivalent_millers(pt, miller, symmetry="lattice"))
            == count
        )
    with pytest.warns(UserWarning, match="lattice-equivalent"):
        build_particle(
            pyrite, Polyhedron({(1, 0, 0): 6.0, (2, 1, 0): 6.5}), stoichiometry="none"
        )
    wulff = build_particle(
        pyrite,
        wulff_polyhedron({(1, 0, 0): 1.0, (2, 1, 0): 1.05}, inradius_A=6.0),
        stoichiometry="none",
    )
    assert len(wulff.planes) == 6 + 24


def test_particle_default_alignment_is_epitaxial():
    """Align Pt (111) slab termination with Pt(111): in the "a"/"a" basic alignment, the particle
    contact surface aligns with the substrate's nearest-neighbor atomic rows.
    """

    octa = build_particle(_bulk("Pt"), Polyhedron({(1, 1, 1): 8.0}))
    atoms = add_on_particle_to_slab(
        octa, _unit("Pt", (1, 1, 1)), contact_facet=(1, 1, 1)
    ).to_atoms()
    component = atoms.arrays[COMPONENT_ARRAY]

    def row_angles(positions):
        delta = positions[None, :, :2] - positions[:, None, :2]
        length = np.linalg.norm(delta, axis=2)
        nearest = (length > 0.1) & (length < length[length > 0.1].min() + 0.1)
        return set(
            np.round(
                np.degrees(np.arctan2(delta[nearest][:, 1], delta[nearest][:, 0]))
                % 60.0,
                3,
            )
            % 60.0
        )

    over = atoms.positions[component == 1]
    sub = atoms.positions[component == 0]
    assert row_angles(over[over[:, 2] < over[:, 2].min() + 0.5]) == row_angles(
        sub[sub[:, 2] > sub[:, 2].max() - 0.5]
    )
    frame = octa.oriented_for_contact((1, 1, 1)).frame_cell
    assert np.linalg.norm(frame[0]) == pytest.approx(
        3.92 / np.sqrt(2.0), abs=1e-6
    )  # Primitive lattice nearest distance


def test_component_substitution_histories_stay_separate():
    slab = size_substrate(_unit("Pt", (1, 1, 1)), 12.0)
    slab = substitute_random(slab, replace="Pt", by="Au", count=3, seed=0)
    flake = substitute_random(_flake(), replace="Ce", by="Zr", count=2, seed=0)
    result = add_on_flake_to_slab(flake, slab)
    atoms = result.to_atoms()
    doped = substitute_random(
        result,
        replace="O",
        by="S",
        count=2,
        seed=0,
        mask=atoms.arrays[COMPONENT_ARRAY] == 1,
    )
    assert [r["by"] for r in doped.substrate.metadata["substitutions"]] == ["Au"]
    assert [r["by"] for r in doped.overlayer.metadata["substitutions"]] == ["Zr", "S"]
    turned = rotate_overlayer(doped, by_deg=10.0)
    assert (
        turned.to_atoms().get_chemical_symbols()
        == doped.to_atoms().get_chemical_symbols()
    )


def test_placement_rejects_non_finite_values_and_round_trips():
    import json

    for bad in (
        {"gap_A": float("nan")},
        {"height_A": float("inf")},
        {"rotation_deg": float("nan")},
        {"offset_frac": (float("nan"), 0.0)},
        {"align_overlayer": (float("inf"), 0.0)},
    ):
        with pytest.raises(ValueError):
            Placement(**bad)
    with pytest.raises(ValueError):
        Sphere(float("inf"))
    with pytest.raises(ValueError):
        wulff_polyhedron({(1, 1, 1): float("nan")}, inradius_A=5.0)
    placement = Placement(
        anchor_overlayer="axis",
        offset_frac=(1 / 3, 2 / 3),
        align_substrate="b",
        gap_A=2.2,
    )
    result = add_on_flake_to_slab(
        _flake(), _unit("MoS2", (0, 0, 1)), placement, slab_config=THIN
    )
    stored = json.loads(json.dumps(dict(result.metadata), allow_nan=False))["placement"]
    assert Placement.from_dict(stored) == placement
    uvw = Placement(align_substrate=(1, -1, 0), align_overlayer=(0.5, 1.0))
    assert uvw.to_dict()["align_substrate"] == [
        1,
        -1,
        0,
    ]  # Integers [uvw] remain integers, while (x, y) remain real numbers.
    assert Placement.from_dict(json.loads(json.dumps(uvw.to_dict()))) == uvw


def test_slab_on_slab_records_the_strain_each_side_carries():
    au, pt = _unit("Au", (1, 1, 1)), _unit("Pt", (1, 1, 1))
    for strain_on in ("overlayer", "substrate"):
        info = add_on_slab_to_slab(
            au, pt, strain_on=strain_on, max_strain=0.06
        ).metadata["assembly"]
        stretched, still = (
            ("overlayer_applied_strains", "substrate_applied_strains")
            if strain_on == "overlayer"
            else ("substrate_applied_strains", "overlayer_applied_strains")
        )
        assert np.allclose(info[still], 0.0, atol=1e-12)
        # Au(4.08) > Pt(3.92): decrease the top (negative) or increase the bottom (positive)
        assert (
            (np.array(info[stretched]) < 0).all()
            if strain_on == "overlayer"
            else (np.array(info[stretched]) > 0).all()
        )


def test_carry_arrays_moves_magnetic_moments_and_uids():
    from arcas.structures.formula_units import carry_arrays

    parent = Atoms(
        "Fe2", positions=[(0, 0, 0), (1.4, 1.4, 1.4)], cell=[2.8] * 3, pbc=True
    )
    parent.set_initial_magnetic_moments([2.0, -2.0])
    parent.new_array("atom_uid", np.array(["u0", "u1"]))
    parent.set_tags([1, 1])
    child = Atoms("Fe3", positions=np.zeros((3, 3)))
    carry_arrays(child, parent, np.array([1, 0, 1]))
    assert child.get_initial_magnetic_moments().tolist() == [-2.0, 2.0, -2.0]
    assert child.arrays["parent_atom_uid"].tolist() == ["u1", "u0", "u1"]
    assert "tags" not in child.arrays or not child.get_tags().any()


# 7th review incorporation
def _fe() -> Bulk:
    return Bulk(
        ase_bulk("Fe", "bcc", a=2.87, cubic=True), bulk_id=None, cell_type="unknown"
    )


def test_pick_shortest_is_independent_of_lattice_orientation():
    """Return the same lattice vectors (±) regardless of rotation for a rhombic bcc(110) lattice with
    70.53° angles.
    """

    from arcas.structures.inplane_frames import pick_shortest, rotation_matrix_2d

    gamma = np.radians(70.528779)
    basis = np.array([[1.0, 0.0], [np.cos(gamma), np.sin(gamma)]]) * 2.485
    reference = pick_shortest(
        [basis[0], basis[1], basis[0] + basis[1], basis[0] - basis[1]]
    )
    for angle in (0.0, 17.0, 70.528779, 123.0, 250.0):
        turn = rotation_matrix_2d(angle)
        turned = basis @ turn.T
        chosen = pick_shortest(
            [turned[0], turned[1], turned[0] + turned[1], turned[0] - turned[1]]
        )
        expected = turn @ reference
        assert np.allclose(chosen, expected, atol=1e-9) or np.allclose(
            chosen, -expected, atol=1e-9
        )


@pytest.mark.parametrize(
    "facet", [(0, 1, 1), (1, 1, 0), (1, 0, 1), (-1, 1, 0), (0, -1, -1)]
)
def test_equivalent_bcc110_contact_facets_are_all_epitaxial_by_default(facet):
    """Return a slab configuration where Fe {110} atoms are placed on the Fe(110) surface such that,
    regardless of the chosen equivalent facet, the same elemental atoms occupy the substrate
    lattice positions.
    """

    from arcas.structures.assembly import slab_frame

    fe = _fe()
    particle = build_particle(fe, Polyhedron({(1, 1, 0): 7.0}))
    unit = fe.orient((1, 1, 0)).build_terminations().slab_units[0]
    result = add_on_particle_to_slab(particle, unit, contact_facet=facet)
    atoms = result.to_atoms()
    over = np.flatnonzero(atoms.arrays[COMPONENT_ARRAY] == 1)
    bottom = over[atoms.positions[over, 2] < atoms.positions[over, 2].min() + 0.3]
    anchor = result.metadata["assembly"]["anchor_overlayer_index"]
    frac = (atoms.positions[bottom, :2] - atoms.positions[anchor, :2]) @ np.linalg.inv(
        slab_frame(result.substrate)[:2, :2]
    )
    assert np.abs(frac - np.round(frac)).max() < 1e-6


@pytest.mark.parametrize(
    ("name", "facet"),
    [
        ("Pt", (1, 1, 0)),
        ("Pt", (3, 1, 1)),
        ("Pt", (1, 0, 0)),
        ("Fe", (2, 1, 1)),
        ("Fe", (1, 1, 0)),
        ("MgO", (1, 1, 1)),
    ],
)
def test_contact_plane_basis_matches_brute_force(name, facet):
    """Return the primitive lattice basis of the contact surface: it enumerates over a wide range and
    has the same vector length and area as the shortest vectors.
    """

    from arcas.structures.particle import contact_plane_basis

    bulk = _fe() if name == "Fe" else _bulk(name)
    particle = build_particle(bulk, Sphere(4.0), stoichiometry="none")
    rotated = particle.oriented_for_contact(
        None
    )  # The sphere does not rotate, so we directly rotate the facet.
    from arcas.structures.particle import _rotation_onto

    turn = _rotation_onto(rotated.facet_normal(facet), np.array([0.0, 0.0, -1.0]))
    cell = particle.conventional_cell @ turn.T
    centering = particle.centering_vectors @ turn.T
    basis = contact_plane_basis(cell, centering)
    steps = np.arange(-8, 9)
    grid = np.array(np.meshgrid(steps, steps, steps, indexing="ij")).reshape(3, -1).T
    vectors = (
        (grid @ cell)[:, None, :] + np.vstack([np.zeros(3), centering])[None]
    ).reshape(-1, 3)
    flat = vectors[
        (np.abs(vectors[:, 2]) < 1e-6) & (np.linalg.norm(vectors, axis=1) > 1e-6)
    ]
    order = np.argsort(np.linalg.norm(flat, axis=1))
    first = flat[order[0]]
    second = next(v for v in flat[order[1:]] if abs(np.cross(first, v)[2]) > 1e-6)
    # The basis consists of the shortest vector and the shortest vector orthogonal to it in a 2D
    # lattice.
    assert np.linalg.norm(basis[0]) == pytest.approx(np.linalg.norm(first), abs=1e-6)
    assert abs(np.cross(basis[0], basis[1])[2]) == pytest.approx(
        abs(np.cross(first, second)[2]), rel=1e-6
    )


def test_distances_match_brute_force_on_skewed_cells():
    """Adjust KD-tree spacing and minimum distance: equivalent to ASE calculations for tilted cells,
    atoms outside the cell, or gaps larger than the cell.
    """

    from arcas.structures.assembly import _gap_shift, _image_clearance, _min_distance

    rng = np.random.default_rng(3)
    for _ in range(20):
        cell2d = np.array(
            [
                [rng.uniform(2.0, 6.0), 0.0],
                [rng.uniform(-5.0, 5.0), rng.uniform(1.0, 6.0)],
            ]
        )
        cell = np.array([[*cell2d[0], 0.0], [*cell2d[1], 0.0], [0.0, 0.0, 40.0]])
        sub = np.c_[rng.uniform(-10, 10, (6, 2)), rng.uniform(0, 3, 6)]
        over = np.c_[rng.uniform(-10, 10, (5, 2)), rng.uniform(5, 8, 5)]
        gap = rng.uniform(1.5, 7.0)
        over[:, 2] += _gap_shift(over, sub, cell2d, gap)
        _, d = get_distances(over, sub, cell=cell, pbc=[True, True, False])
        brute = d.min()
        assert _min_distance(over, sub, cell2d) == pytest.approx(brute, abs=1e-9)
        assert brute == pytest.approx(gap, abs=1e-9)
    # Long ribbon on a small cell: accurately resolves all the way to the distant image
    ribbon = np.c_[np.linspace(0.0, 60.0, 31), np.zeros(31), np.zeros(31)]
    cell2d = np.array([[47.0, 0.0], [15.0, 46.0]])
    shifts = [
        i * cell2d[0] + j * cell2d[1]
        for i in range(-6, 7)
        for j in range(-6, 7)
        if (i, j) != (0, 0)
    ]
    brute = min(
        np.linalg.norm(ribbon[:, None, :2] - (ribbon[None, :, :2] + s), axis=2).min()
        for s in shifts
    )
    assert _image_clearance(ribbon, cell2d) == pytest.approx(brute, abs=1e-9)


def test_lattice_family_of_a_rhombohedral_crystal():
    """Return the lattice (−3m) family consisting of (104) 6 faces and (001) 2 faces (hexagonal
    conventional indices).
    """

    from ase.spacegroup import crystal

    from arcas.structures.millers import equivalent_millers

    corundum = crystal(
        ["Al", "O"],
        basis=[(0, 0, 0.352), (0.306, 0, 0.25)],
        spacegroup=167,
        cellpar=[4.76, 4.76, 12.99, 90, 90, 120],
    )
    bulk = Bulk(corundum, bulk_id=None, cell_type="unknown")
    assert len(equivalent_millers(bulk, (1, 0, 4), symmetry="lattice")) == 6
    assert len(equivalent_millers(bulk, (0, 0, 1), symmetry="lattice")) == 2


def test_placement_checks_directions_when_built():
    for bad in ("c", (0.0, 0.0), (1.5, 0.0, 0.0), (1.0, 2.0, 3.0, 4.0)):
        with pytest.raises(ValueError):
            Placement(align_overlayer=bad)
    with pytest.raises(ValueError):
        build_flake(_unit("Pt", (1, 1, 1)), Hexagon(5.0), center_atom=True)


def test_uvw_alignment_fixes_the_parallel_orientation_of_a_particle():
    """Align particles on Pt(111) with [1-10] orientation: particle lattice extends parallel to
    substrate lattice.

    The rotation applied to the particle conventional axes must result in a matrix expressed in
    the slab conventional axes that is an integer (signed permutation).
    """

    from arcas.structures.inplane_frames import rotation_matrix_z
    from arcas.structures.slicing import conventional_cell_in_frame

    oriented = _bulk("Pt").orient((1, 1, 1))
    unit = oriented.build_terminations().slab_units[0]
    octa = build_particle(_bulk("Pt"), Polyhedron({(1, 1, 1): 7.0}))
    result = add_on_particle_to_slab(
        octa,
        unit,
        Placement(align_overlayer=(1, -1, 0), align_substrate=(1, -1, 0)),
        contact_facet=(1, 1, 1),
        substrate_oriented_bulk=oriented,
    )
    turn = rotation_matrix_z(result.metadata["assembly"]["rotation_applied_deg"])
    particle_axes = result.overlayer.conventional_cell @ turn.T
    relation = particle_axes @ np.linalg.inv(conventional_cell_in_frame(oriented))
    assert np.allclose(relation, np.round(relation), atol=1e-6)
    assert Placement(align_substrate=[1, 1]).align_substrate == (1, 1)
    hash(Placement(align_substrate=[1, 1]))


def test_list_coincidence_cells_returns_area_strain_pareto_front():
    """Build a hexagonal cell with b = 8a/7 allowing 3% deviation: consider only candidates from the
    smallest cell (7×7 = 6×6, 2.08%) up to the exact 8×8 = 7×7 configuration, where distortions
    decrease.
    """

    over = HEX * 8.0 / 7.0
    limits = dict(
        max_area_A2=100 * abs(np.linalg.det(HEX)),
        max_strain=0.03,
        max_rotation_deg=1e-6,
    )
    front = list_coincidence_cells(HEX, over, **limits)
    assert (
        front[0].substrate_matrix.tolist()
        == find_coincidence_cell(HEX, over, **limits).substrate_matrix.tolist()
    )
    assert abs(round(np.linalg.det(front[0].substrate_matrix))) == 49
    assert front[0].max_abs_strain == pytest.approx(1.0 / 48.0)
    exact = front[-1]
    assert abs(round(np.linalg.det(exact.substrate_matrix))) == 64
    assert abs(round(np.linalg.det(exact.overlayer_matrix))) == 49
    assert exact.max_abs_strain < 1e-9
    strains = [c.max_abs_strain for c in front]
    areas = [c.area_A2 for c in front]
    assert strains == sorted(strains, reverse=True) and len(set(strains)) == len(
        strains
    )
    assert areas == sorted(areas)


def test_list_coincidence_cells_raises_like_find_when_nothing_fits():
    with pytest.raises(ValueError, match="no coincidence supercell"):
        list_coincidence_cells(
            HEX,
            HEX * 1.3,
            max_area_A2=5 * abs(np.linalg.det(HEX)),
            max_strain=1e-3,
            max_rotation_deg=1e-6,
        )
