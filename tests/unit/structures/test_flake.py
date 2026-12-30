"""Contract testing for flake cutting (`flake_builder`, `flake_shapes`, `formula_units`)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk as ase_bulk

from arcas.structures.bulk import Bulk
from arcas.structures.flake_builder import build_flake
from arcas.structures.flake_shapes import (
    Circle,
    Hexagon,
    Polygon,
    Rectangle,
    Square,
    Triangle,
)
from arcas.structures.formula_units import assign_formula_units, reduced_composition
from arcas.structures.inplane_frames import rotational_order
from arcas.structures.slicing import (
    periodic_slice_translation,
    shortest_inplane_translation,
    slice_slab_unit,
)
from arcas.structures.structure_config import FlakeConfig

# o-ZrO2 (Pca2₁) — Materials Project structure. Reference for (111) trilayer flake regression.
ORTHO_ZRO2_CELL = np.diag([5.07466648, 5.10110803, 5.28340254])
ORTHO_ZRO2_FRAC = [
    ("Zr", 0.73353745, 0.74905537, 0.03027406),
    ("Zr", 0.26646255, 0.74905537, 0.53027406),
    ("Zr", 0.26646255, 0.24905537, 0.96972594),
    ("Zr", 0.73353745, 0.24905537, 0.46972594),
    ("O", 0.46329811, 0.50083504, 0.22987690),
    ("O", 0.93263965, 0.60611058, 0.36503085),
    ("O", 0.06736035, 0.60611058, 0.86503085),
    ("O", 0.53670189, 0.50083504, 0.72987690),
    ("O", 0.93263965, 0.10611058, 0.13496915),
    ("O", 0.53670189, 0.00083504, 0.77012310),
    ("O", 0.06736035, 0.10611058, 0.63496915),
    ("O", 0.46329811, 0.00083504, 0.27012310),
]


def _bulk(atoms: Atoms) -> Bulk:
    return Bulk(atoms, bulk_id=None, cell_type="unknown")


@lru_cache(maxsize=None)
def _units(name: str, miller: tuple[int, int, int]):
    if name == "Pt":
        atoms = ase_bulk("Pt", "fcc", a=3.92, cubic=True)
    elif name == "CeO2":
        atoms = ase_bulk("CeO2", "fluorite", a=5.41, cubic=True)
    elif name == "oZrO2":
        atoms = Atoms(
            [s for s, *_ in ORTHO_ZRO2_FRAC],
            scaled_positions=[xyz for _, *xyz in ORTHO_ZRO2_FRAC],
            cell=ORTHO_ZRO2_CELL,
            pbc=True,
        )
    else:  # 2H-MoS2
        a, c, z = 3.16, 12.29, 0.621
        atoms = Atoms(
            "Mo2S4",
            scaled_positions=[
                (1 / 3, 2 / 3, 1 / 4),
                (2 / 3, 1 / 3, 3 / 4),
                (1 / 3, 2 / 3, z),
                (1 / 3, 2 / 3, 0.5 - z),
                (2 / 3, 1 / 3, 0.5 + z),
                (2 / 3, 1 / 3, 1 - z),
            ],
            cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]],
            pbc=True,
        )
    oriented = _bulk(atoms).orient(miller)
    return oriented, oriented.build_terminations().slab_units


def _o_terminated_trilayer_unit(name: str):
    """Return a termination (O–M–O trilayer cut) where both the bottom and top atoms are O on the (111)
    facet.
    """

    oriented, units = _units(name, (1, 1, 1))
    for unit in units:
        atoms = unit.to_atoms()
        order = np.argsort(atoms.positions[:, 2])
        if atoms[order[0]].symbol == "O" and atoms[order[-1]].symbol == "O":
            return oriented, unit
    raise AssertionError("no O-terminated (111) unit")


# Periodic slice
@pytest.mark.parametrize(
    ("miller", "height", "per_unit"),
    [((1, 0, 0), 3.92 / 2, 2), ((1, 1, 1), 3.92 / np.sqrt(3), 3)],
)
def test_periodic_slice_uses_centering_translations(miller, height, per_unit):
    _, units = _units("Pt", miller)
    translation, count = periodic_slice_translation(units[0], symprec_A=0.01)
    assert translation[2] == pytest.approx(height, abs=1e-6)
    assert count == per_unit


def test_shortest_translation_is_nearest_neighbour_direction_for_fcc111():
    _, units = _units("Pt", (1, 1, 1))
    vector = shortest_inplane_translation(units[0], symprec_A=0.01)
    assert np.linalg.norm(vector) == pytest.approx(3.92 / np.sqrt(2), abs=1e-6)


def test_slice_slab_unit_makes_one_atomic_layer_of_fcc111():
    _, units = _units("Pt", (1, 1, 1))
    thin = slice_slab_unit(units[0], 1)
    assert len(thin) == 1
    assert thin.metadata["n_slices"] == 1
    assert len(slice_slab_unit(units[0], 4)) == 4


# Shape and count
@pytest.mark.parametrize("shells", [1, 2, 3, 4])
def test_hexagon_on_fcc111_gives_centred_hexagonal_numbers(shells):
    _, units = _units("Pt", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01))
    flake = build_flake(
        units[0], Hexagon(shells * nn), thickness=2, slice_alignment="translate"
    )
    per_slice = np.bincount(flake.to_atoms().arrays["slice_index"])
    assert per_slice.tolist() == [1 + 3 * shells * (shells + 1)] * 2


def test_orthorhombic_zro2_trilayer_flake_reproduces_reference_counts():
    """Return the Zr atom count per layer (61) and total ZrO₂ stoichiometry based on the o-ZrO₂(111)
    hex4 2-trilayer reference configuration.
    """

    _, units = _units("oZrO2", (1, 1, 1))
    nn = (
        np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    )  # Similar hexagonal nearest-neighbor distance
    flake = build_flake(
        units[0], Hexagon(4 * nn), thickness=2, slice_alignment="translate"
    )
    atoms = flake.to_atoms()
    symbols = np.asarray(atoms.get_chemical_symbols())
    zr_slices = atoms.arrays["slice_index"][symbols == "Zr"]
    assert np.bincount(zr_slices).tolist() == [61, 61]
    assert int(np.sum(symbols == "O")) == 2 * int(np.sum(symbols == "Zr"))
    assert flake.metadata["shape_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    d111 = 1.0 / np.sqrt(
        np.sum(1.0 / np.diag(ORTHO_ZRO2_CELL) ** 2)
    )  # Orthogonal lattice (111) facet spacing
    assert flake.metadata["slice_translation_A"][2] == pytest.approx(d111, abs=1e-6)


@pytest.mark.parametrize(
    "shape",
    [
        Circle(9.0),
        Hexagon(9.0),
        Triangle(11.0),
        Square(14.0),
        Rectangle(16.0, 11.0),
        Polygon(((8, 0), (0, 8), (-8, 0), (0, -6))),
    ],
)
def test_units_keep_exact_stoichiometry_for_every_shape(shape):
    _, unit = _o_terminated_trilayer_unit("CeO2")
    flake = build_flake(unit, shape, thickness=2)
    composition = flake.metadata["composition"]
    assert composition["O"] == 2 * composition["Ce"]
    assert flake.metadata["stoichiometry"] == "units"
    atoms = flake.to_atoms()
    assert atoms[flake.axis_index].symbol == "Ce"
    assert np.allclose(atoms.positions[flake.axis_index, :2], flake.axis_xy)
    assert atoms.arrays["slice_index"][flake.axis_index] == 0


def test_common_axis_keeps_threefold_symmetry_and_translate_keeps_slices_congruent():
    _, units = _units("Pt", (1, 1, 1))
    common = build_flake(
        units[0], Hexagon(8.0), thickness=3, slice_alignment="common_axis"
    )
    atoms = common.to_atoms()
    assert (
        rotational_order(
            atoms.positions, atoms.numbers, common.axis_xy, tolerance_A=1e-3
        )
        >= 3
    )
    shifted = build_flake(
        units[0], Hexagon(8.0), thickness=3, slice_alignment="translate"
    )
    counts = np.bincount(shifted.to_atoms().arrays["slice_index"])
    assert len(set(counts.tolist())) == 1


def test_parent_atom_uids_follow_the_slab_unit():
    pt = Bulk(
        ase_bulk("Pt", "fcc", a=3.92, cubic=True),
        bulk_id="mp-126",
        cell_type="conventional",
    )
    unit = pt.orient((1, 1, 1)).build_terminations().slab_units[0]
    flake = build_flake(unit, Hexagon(6.0))
    parents = flake.to_atoms().arrays["parent_atom_uid"]
    assert set(parents.tolist()) <= set(
        np.asarray(unit.to_atoms().arrays["atom_uid"]).tolist()
    )
    assert (
        flake.surface_id == unit.surface_id
        and flake.oriented_bulk_id == unit.oriented_bulk_id
    )


def test_build_is_deterministic():
    _, unit = _o_terminated_trilayer_unit("CeO2")
    first, second = (
        build_flake(unit, Hexagon(9.0), thickness=2),
        build_flake(unit, Hexagon(9.0), thickness=2),
    )
    assert np.array_equal(first.to_atoms().numbers, second.to_atoms().numbers)
    assert np.array_equal(first.to_atoms().positions, second.to_atoms().positions)


def test_trim_and_none_modes():
    _, unit = _o_terminated_trilayer_unit("CeO2")
    trimmed = build_flake(unit, Hexagon(9.0), stoichiometry="trim")
    composition = trimmed.metadata["composition"]
    assert composition["O"] == 2 * composition["Ce"]
    assert set(trimmed.metadata["trimmed"]) == {"Ce", "O"}
    raw = build_flake(unit, Hexagon(9.0), stoichiometry="none")
    assert raw.metadata["trimmed"] == {}


def test_flip_reverses_slices_and_keeps_composition():
    _, unit = _o_terminated_trilayer_unit("CeO2")
    up = build_flake(unit, Hexagon(9.0), thickness=2)
    down = build_flake(unit, Hexagon(9.0), thickness=2, flip=True)
    assert up.metadata["composition"] == down.metadata["composition"]
    atoms = down.to_atoms()
    bottom = atoms.positions[:, 2] < atoms.positions[:, 2].min() + 0.1
    assert set(atoms.arrays["slice_index"][bottom]) == {0}
    assert np.allclose(down.frame_cell[1, 1], -up.frame_cell[1, 1])


def test_layer_mode_for_2h_and_cut_detection():
    _, units = _units("MoS2", (0, 0, 1))
    good = None
    for unit in units:
        try:
            good = build_flake(unit, Hexagon(7.0), thickness=1, thickness_unit="layer")
            break
        except ValueError as error:
            assert "cuts through a bonded layer" in str(error)
    assert good is not None
    atoms = good.to_atoms()
    assert set(atoms.arrays["layer_index"]) == {0}
    assert good.metadata["composition"]["S"] == 2 * good.metadata["composition"]["Mo"]


def test_formula_units_reject_non_integer_ratios_and_unbalanced_groups():
    atoms = Atoms(
        "Fe3O4",
        positions=np.random.default_rng(0).random((7, 3)) * 5,
        cell=np.eye(3) * 6,
        pbc=True,
    )
    with pytest.raises(ValueError, match="exactly once per formula unit"):
        assign_formula_units(atoms, max_unit_radius_A=4.0)
    mixed = Atoms(
        "MgO2Mg",
        positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (3, 3, 3)],
        cell=np.eye(3) * 6,
        pbc=True,
    )
    with pytest.raises(ValueError, match="not a multiple of the formula"):
        assign_formula_units(
            mixed, groups=np.array([0, 0, 0, 1]), max_unit_radius_A=4.0
        )
    assert reduced_composition(["Zr"] * 4 + ["O"] * 8) == {"Zr": 1, "O": 2}


def test_invalid_arguments():
    _, units = _units("Pt", (1, 1, 1))
    with pytest.raises(ValueError):
        build_flake(units[0], Hexagon(5.0), thickness=0)
    with pytest.raises(ValueError):
        build_flake(units[0], Hexagon(5.0), stoichiometry="exact")
    with pytest.raises(ValueError):
        Polygon(((0, 0), (1, 0), (0.2, 0.2), (0, 1)))
    with pytest.raises(ValueError):
        build_flake(
            units[0], Hexagon(5.0), orientation=(1, 1, 0)
        )  # [uvw] requires oriented_bulk
    with pytest.raises(ValueError):
        build_flake(units[0], Hexagon(5.0), slice_alignment="per_slice")
    with pytest.raises(ValueError):
        Polygon(((0, 0), (1, 1), (2, 2)))  # On a straight line


def test_uvw_orientation_with_oriented_bulk():
    oriented, units = _units("Pt", (1, 1, 1))
    flake = build_flake(
        units[0], Hexagon(6.0), orientation=(1, -1, 0), oriented_bulk=oriented
    )
    direction = np.array([1, -1, 0]) @ flake.conventional_cell
    assert direction[2] == pytest.approx(0.0, abs=1e-6)
    assert flake.metadata["shape_angle_deg"] == pytest.approx(
        np.degrees(np.arctan2(direction[1], direction[0]))
    )


def test_trim_falls_back_to_a_bottom_reference_atom_and_works_with_flip():
    _, unit = _o_terminated_trilayer_unit("CeO2")
    flake = build_flake(
        unit,
        Hexagon(9.0),
        stoichiometry="trim",
        flip=True,
        center_offset_frac=(0.5, 0.0),
    )
    atoms = flake.to_atoms()
    assert (
        atoms[flake.axis_index].symbol == "Ce"
        and atoms.arrays["slice_index"][flake.axis_index] == 0
    )
    assert flake.metadata["composition"]["O"] == 2 * flake.metadata["composition"]["Ce"]


def test_shape_rotational_orders():
    assert Circle(1).rotational_order == 0
    assert Hexagon(1).rotational_order == 6
    assert Triangle(1).rotational_order == 3
    assert Square(1).rotational_order == 4
    assert Rectangle(2, 1).rotational_order == 2


def test_flake_config_defaults_load():
    config = FlakeConfig.from_yaml()
    assert 0.0 <= config.boundary_tolerance_fraction < 0.5


def test_finite_cell_shift_keeps_neighbours():
    from ase.neighborlist import natural_cutoffs, neighbor_list

    from arcas.structures.formula_units import _with_finite_cell

    _, unit = _o_terminated_trilayer_unit("CeO2")
    atoms = build_flake(unit, Hexagon(9.0)).to_atoms()
    atoms.positions -= atoms.positions.mean(axis=0)  # Negative coordinate
    atoms.set_cell(np.zeros((3, 3)))
    atoms.pbc = False
    shifted = _with_finite_cell(atoms)
    cutoffs = natural_cutoffs(atoms, mult=1.2)
    reference = sorted(zip(*neighbor_list("ij", atoms, cutoffs)))
    assert sorted(zip(*neighbor_list("ij", shifted, cutoffs))) == reference


def test_common_axis_warns_when_slices_differ():
    _, units = _units("oZrO2", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    with pytest.warns(UserWarning, match="different numbers of units"):
        flake = build_flake(
            units[0], Hexagon(4 * nn), thickness=2, slice_alignment="common_axis"
        )
    assert flake.metadata["units_per_slice"][0] == 61
    assert flake.metadata["units_per_slice"][1] < 61


@pytest.mark.parametrize("miller", [(1, 0, 0), (1, 1, 0), (1, 0, 2)])
def test_slice_check_ignores_layers_that_are_not_parallel_to_the_surface(miller):
    _, units = _units("MoS2", miller)
    for unit in units:
        assert len(slice_slab_unit(unit, 1)) > 0


def test_slice_check_rejects_basal_cuts_through_a_layer():
    _, units = _units("MoS2", (0, 0, 1))
    accepted = rejected = 0
    for unit in units:
        try:
            slice_slab_unit(unit, 1)
            accepted += 1
        except ValueError as error:
            assert "cuts through a bonded layer" in str(error)
            rejected += 1
    assert accepted >= 1 and rejected >= 1


def test_default_alignment_is_translate_and_keeps_slices_congruent(monkeypatch):
    """Set the basic configuration: o-ZrO₂(111) 2 slice with no warnings, each slice having Zr at 61."""

    import warnings

    # Ask spglib to raise its own errors before checking for geometry warnings.
    monkeypatch.setenv("SPGLIB_OLD_ERROR_HANDLING", "0")
    _, units = _units("oZrO2", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flake = build_flake(units[0], Hexagon(4 * nn), thickness=2)
    assert flake.metadata["slice_alignment"] == "translate"
    assert flake.metadata["units_per_slice"] == [61, 61]


@pytest.mark.parametrize("flip", [False, True])
def test_axis_is_the_interface_slice_center_under_translate(flip):
    """Return the shape center of the interface slice (slice_index 0) along axis_xy; it is unchanged
    under inversion.
    """

    _, units = _units("oZrO2", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    flake = build_flake(units[0], Hexagon(4 * nn), thickness=2, flip=flip)
    atoms = flake.to_atoms()
    centers = np.asarray(flake.metadata["slice_centers_xy"])
    assert np.allclose(flake.axis_xy, centers[0], atol=1e-9)
    # Weight center at the center of the interface slice = shape center (hexagonal lattice
    # points are center-symmetric)
    picked = (atoms.arrays["slice_index"] == 0) & atoms.arrays["is_unit_center"].astype(
        bool
    )
    assert np.allclose(
        atoms.positions[picked, :2].mean(axis=0), flake.axis_xy, atol=0.5
    )
    assert not np.allclose(
        centers[0], centers[1], atol=1.0
    )  # o-ZrO₂(111): the c-axis actually grows


# Sixth review incorporated
def test_trim_breaks_ties_by_distance_in_the_original_coordinates():
    """Remove the atom farthest from the center in the original coordinates if the coordination number
    and isolation effect are identical.
    """

    from arcas.structures.formula_units import trim_to_stoichiometry

    atoms = Atoms(
        "ZrO3",
        positions=[
            (0.0, 0.0, 30.0),
            (-6.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (5.0, 0.0, 0.0),
        ],
    )
    keep, removed = trim_to_stoichiometry(
        atoms, {"Zr": 1, "O": 2}, center=np.zeros(2), bond_scale=1.2
    )
    assert removed == {"O": 1, "Zr": 0}
    assert not keep[1] and keep[2] and keep[3]


def test_trim_leaves_no_isolated_atoms_and_no_spurious_slice_warning(monkeypatch):
    """Trim the edge Zr atoms from an o-ZrO₂(111) hexagon: no isolated O atoms remain (previously 7)."""

    import warnings

    # Ask spglib to raise its own errors before checking for geometry warnings.
    monkeypatch.setenv("SPGLIB_OLD_ERROR_HANDLING", "0")
    _, units = _units("oZrO2", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flake = build_flake(
            units[0], Hexagon(4 * nn), thickness=2, stoichiometry="trim"
        )
    assert flake.metadata["isolated_atoms"] == 0
    assert flake.metadata["min_coordination"] >= 1
    assert flake.composition["O"] == 2 * flake.composition["Zr"]


@pytest.mark.parametrize("thickness", [1, 2, 3])
@pytest.mark.parametrize("flip", [False, True])
def test_layer_mode_axis_sits_on_the_interface_layer(thickness, flip):
    """Return the Mo atom at the interface layer (layer_index 0) along the c-axis."""

    _, units = _units("MoS2", (0, 0, 1))
    for unit in units:
        try:
            flake = build_flake(
                unit,
                Triangle(9.0),
                thickness=thickness,
                thickness_unit="layer",
                flip=flip,
            )
        except ValueError:  # Terminate the layer
            continue
        atoms = flake.to_atoms()
        assert atoms.arrays["layer_index"][flake.axis_index] == 0
        assert np.linalg.norm(
            atoms.positions[flake.axis_index, :2] - flake.axis_xy
        ) == pytest.approx(0.0, abs=1e-9)


def test_flake_metadata_is_json_and_records_its_frame():
    import json

    _, units = _units("Pt", (1, 1, 1))
    flake = build_flake(units[0], Hexagon(6.0), thickness=2, flip=True)
    restored = json.loads(json.dumps(dict(flake.metadata), allow_nan=False))
    assert np.allclose(restored["frame_cell"], flake.frame_cell)
    assert (
        np.allclose(restored["axis_xy"], flake.axis_xy)
        and restored["axis_index"] == flake.axis_index
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Circle(float("nan")),
        lambda: Hexagon(float("inf")),
        lambda: Square(-1.0),
        lambda: Rectangle(1.0, float("nan")),
        lambda: Polygon(((0, 0), (1, 0), (0, float("inf")))),
    ],
)
def test_shapes_reject_non_finite_sizes(factory):
    with pytest.raises(ValueError):
        factory()


def test_build_flake_rejects_wrong_types():
    _, units = _units("Pt", (1, 1, 1))
    with pytest.raises(TypeError):
        build_flake(units[0].build_slab("adsorption"), Hexagon(5.0))
    with pytest.raises(TypeError):
        build_flake(units[0], "hexagon")
    with pytest.raises(ValueError):
        build_flake(units[0], Hexagon(5.0), center_offset_frac=(0.0, 0.0, 0.0))


def test_trim_removes_only_undercoordinated_atoms():
    """Trim only removes adsorbates from the surface without eliminating fully coordinated internal
    atoms (e.g., o-ZrO₂(111) hexagon).
    """

    from arcas.structures.formula_units import (
        coordination_numbers,
        trim_to_stoichiometry,
    )

    _, units = _units("oZrO2", (1, 1, 1))
    nn = np.linalg.norm(shortest_inplane_translation(units[0], symprec_A=0.01)) / 2.0
    raw = build_flake(
        units[0], Hexagon(5 * nn), thickness=2, stoichiometry="none"
    ).to_atoms()
    raw.pbc = False
    coordination = coordination_numbers(raw, bond_scale=1.2)
    keep, removed = trim_to_stoichiometry(
        raw, {"Zr": 1, "O": 2}, center=raw.positions[:, :2].mean(axis=0), bond_scale=1.2
    )
    symbols = np.asarray(raw.get_chemical_symbols())
    assert sum(removed.values()) > 0
    for index in np.flatnonzero(~keep):
        assert coordination[index] < coordination[symbols == symbols[index]].max()
