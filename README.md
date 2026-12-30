# ARCAS

**ARCAS** (**A**tomic **R**esearch for **CA**talysis and **S**urface) is a
general-purpose Python package for atomistic simulations in **catalysis and
surface science**. You can compare crystal facets, build a supported
nanoparticle, search for adsorption geometries, or follow a reaction path
between two surface structures.

ARCAS works with [ASE](https://ase-lib.org/) `Atoms` objects. Use its structure
builders with your own calculator, pass existing energies to the analysis
functions, or run a series of calculations with a pretrained interatomic
potential.

[Installation](#installation) · [Data and models](#data-and-models) · [SCALAR methods guide](#scalar-methods-guide) · [Project structure](#project-structure) · [Citation](#citation-and-license) · [Examples](#examples)

## Key features

- **Surfaces and interfaces.** Enumerate symmetry-distinct orientations and
  terminations, construct slabs, and place flakes, particles or overlayers on
  a substrate.
- **Adsorption.** Sample geometric sites and random positions, orient
  adsorbates, and screen relaxed configurations for dissociation, desorption,
  intercalation and surface reconstruction.
- **Atomistic calculations.** Run single-point calculations, fixed-cell
  relaxations and nudged elastic band (NEB) calculations with SevenNet.
  Prepare VASP inputs and parse results for density functional theory (DFT)
  calculations.
- **Stability and reactivity.** Compute surface energies, construct Wulff
  shapes, evaluate bulk and surface stability, and derive reaction barriers
  and thermodynamic overpotentials.
- **Results and visualization.** Store structures, energies, forces and
  trajectories with their calculation settings. Plot reaction paths,
  free-energy diagrams, Wulff shapes and electronic densities of states.

## Installation

Use Python 3.11 or later. Run the following commands in a Linux shell.

```bash
git clone https://github.com/Sihyun-Joo/arcas.git
cd arcas
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The base installation includes ASE, NumPy, pymatgen, PyArrow, PyYAML and SciPy.
See [pyproject.toml](pyproject.toml) for supported versions. To run all four
[examples](#examples) on a CPU, install the SOAP and plotting extras from the
repository root.

```bash
python -m pip install -e ".[soap,plots]"
```

<details>
<summary>Tested environment and optional dependencies</summary>

The examples and CPU tests run on Linux with Python 3.11. See
[uv.lock](uv.lock) for the full set of tested dependencies.

Install the extras you need from the repository root.

```bash
python -m pip install -e ".[gpu]"    # SevenNet and dispersion corrections
python -m pip install -e ".[soap]"   # SOAP descriptors for duplicate detection
python -m pip install -e ".[plots]"  # Plotting and structure visualization
```

**For NEB calculations**, run `python -m pip install "ase==3.27.0"` in the
calculation environment. The [NEB implementation](src/arcas/calculations/neb/execution.py)
checks this exact version at runtime.

</details>

## Data and models

| Task | Inputs and setup |
| --- | --- |
| Build structures | Supply an ASE `Atoms` object, a crystal file or an ASE database. An [adsorbate library](assets/databases/adsorbates) is included. |
| Run SevenNet | Install the `gpu` extra and obtain the corresponding [pretrained model](https://sevennet.readthedocs.io/en/latest/user_guide/pretrained.html). |
| Evaluate bulk stability | Supply a phase reference covering the relevant chemical system on the same energy scale as the candidate. |
| Run NEB | Supply initial and final structures with matching cells and atom ordering. See [NEB settings](configs/calculations/neb.yaml). |

Supply bulk databases, phase references and model weights separately.
The [artifact manifest](resources/artifacts.yaml) lists the expected file
sizes, checksums and locations of external inputs. For each checkpoint, use
the repository-relative `packaged_path`. Before running SevenNet, copy
[execution.yaml](configs/calculations/execution.yaml) and set the device,
batch profile and FlashTP options for your hardware. The defaults assume CUDA.

### Choosing a calculation method

The [method registry](configs/methods/calculation_methods.yaml) links a method
ID to a model, a dispersion treatment and, where applicable, a set of
[adsorbate reference energies](assets/lookups/adsorbate_reference_energies.yaml).
Use a consistent method for every energy entering the same energy difference.

| Method ID | Potential and settings | Example use |
| --- | --- | --- |
| `oc20` | SevenNet-Omni, OC20 channel | Slab and bulk energies for surface energy calculations |
| `oc20-d3` | OC20 channel with RPBE-D3(BJ) | Adsorption energies with matched reference energies |
| `mpa` | SevenNet-Omni, MPA channel | Bulk stability against a compatible PBE/PBE+U reference |
| `zero` | SevenNet-0 | Bulk energy and force comparisons |

## SCALAR methods guide

The SCALAR study uses ARCAS for the atomistic steps of catalyst screening.
This table connects the **Methods** sections to the corresponding Python
functions and settings. The [examples](#examples) illustrate these operations
on small systems. Training the generative model and reproducing the full
screening run require separate study code, data and checkpoints.

| Methods section | What to look for in ARCAS |
| --- | --- |
| Surface enumeration | [Orientation and termination selection](src/arcas/workflows/surface_energy_run.py) and [slab dimensions](configs/structures/slab.yaml). The default minimum slab thickness is 10 Å, with 15 Å of vacuum. Adsorption cells span at least 8 Å along each in-plane lattice vector. |
| Adsorption configuration search | [Site sampling](src/arcas/adsorption/sampling.py), [geometry checks](configs/adsorption/anomalies.yaml) and [selection of the lowest-energy valid configuration](src/arcas/adsorption/adsorption_results.py). |
| Energy calculations | [Method IDs](#choosing-a-calculation-method), [BFGS relaxation](configs/calculations/execution.yaml) and [energy and force error metrics](src/arcas/properties/energy_force_metrics.py). |
| Surface energy and Wulff construction | [Surface energy](src/arcas/properties/gamma.py) and [facet competition](src/arcas/properties/wulff.py). The lowest-energy termination represents each orientation in the Wulff construction. |
| Adsorption free energies and overpotentials | [Adsorption energy](src/arcas/properties/adsorption_energy.py), [free-energy corrections](configs/properties/electrocatalysis.yaml) and [reaction steps](src/arcas/properties/electrocatalysis.py). |
| Stability evaluation | Bulk energy above hull (bEAH) corresponds to [`e_above_hull_eV_atom`](src/arcas/properties/stability.py) in eV/atom. Surface energy above hull (sEAH) corresponds to [`gamma_above_hull`](src/arcas/properties/wulff.py) in J/m². |

**When comparing results with the paper**, check the selection rules as well
as the energies. For a search restricted to converged structures, set
`require_converged=True` in [`run_adsorption`](src/arcas/workflows/adsorption_run.py).
The default is `False`. For stability screening, compare the numerical hull
distances with the study's cutoffs. The [package defaults](configs/properties/gamma_wulff.yaml)
distinguish stability on the bulk hull from metastability.

## Project structure

```text
arcas/
├── src/arcas/
│   ├── structures/      Bulk crystals, slabs, flakes, particles and interfaces
│   ├── adsorption/      Site search, placement and configuration checks
│   ├── calculations/    SevenNet execution, NEB and VASP interfaces
│   ├── properties/      Energies, stability, reaction paths and electronic structure
│   ├── workflows/       Multi-step calculations and analysis
│   ├── storage/         Structure, calculation and property records
│   └── plots/           Structure and property visualization
├── configs/             YAML settings for structures, calculations and analysis
├── assets/              Adsorbate structures and lookup tables
├── resources/           Manifest of external datasets and model weights
├── examples/            Executed Jupyter notebooks for the four workflows
├── docs/examples/       Figures and data for the examples
└── tests/               Unit and integration tests
```

To test the package and launch the notebooks with the dependency versions in
[uv.lock](uv.lock), use [uv](https://docs.astral.sh/uv/) from the repository root.

```bash
uv sync --locked --python 3.11 --extra test --extra soap --extra plots --extra notebooks
uv run --no-sync pytest -q
uv run --no-sync jupyter lab examples
```

Plots use Arial when a listed font file is present and Matplotlib’s bundled
DejaVu Sans otherwise. See [sheet settings](configs/plots/sheet.yaml) to choose
your own font or disable the fallback.

The [CI workflow](https://github.com/Sihyun-Joo/arcas/actions/workflows/ci.yml)
builds the wheel, runs the CPU tests and executes each notebook from a fresh kernel.

## Citation and license

If you use ARCAS, cite the software using [CITATION.cff](CITATION.cff) and
record the exact revision with `git rev-parse HEAD`. Please also cite the
models and datasets used in your calculations.

ARCAS is distributed under the [MIT License](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for the origin and terms of
the included external material. Report bugs via the [issue tracker](https://github.com/Sihyun-Joo/arcas/issues).

## Examples

Each example runs independently on a CPU. Examples 2 and 3 use ASE's
effective medium theory (EMT) calculator to keep the calculations small.
Use a model validated for your material and adsorbates before drawing
quantitative conclusions.

For a guided walkthrough, open an executed notebook below or launch it locally.
The notebooks include intermediate tables, figures and checks. Run these commands
from the repository root in your active Python environment.

```bash
python -m pip install -e ".[soap,plots,notebooks]"
jupyter lab examples
```

| Example | Result | Extras for the snippet | Notebook |
| --- | --- | --- | --- |
| [1. Surface enumeration](#1-enumerate-miller-indices-and-terminations) | A list of slab units for an ordered alloy | Base | [Open](examples/surface_enumeration.ipynb) |
| [2. Wulff construction](#2-build-a-wulff-shape-and-calculate-surface-energy-above-hull) | Facet areas and surface energy above hull (sEAH) | `plots` | [Open](examples/wulff_construction.ipynb) |
| [3. Adsorption search](#3-estimate-the-global-minimum-adsorption-energy) | The lowest-energy valid O\* geometry and its adsorption energy | `soap` | [Open](examples/oxygen_adsorption.ipynb) |
| [4. Electrochemistry](#4-plot-free-energy-diagrams-and-calculate-overpotentials) | OER and ORR free-energy diagrams and overpotentials | `plots` | [Open](examples/oxygen_electrochemistry.ipynb) |

The plotting snippets below save figures and data under `plots/` and stop if the
output files already exist. The notebooks display results inline.

### 1. Enumerate Miller indices and terminations

A single orientation can expose different atomic layers. Start with an
ordered Pt₃Ni bulk crystal and enumerate all symmetry-distinct Miller
families with $\max(|h|, |k|, |l|) \leq 2$, excluding (0, 0, 0). Keep
**every distinct termination** of each family in one list of `SlabUnit` objects.

```python
from ase.build import bulk

from arcas.properties import PropertyConfig
from arcas.structures import Bulk, enumerate_symmetrically_distinct_millers, miller_text

atoms = bulk("Pt", "fcc", a=3.86, cubic=True)
atoms[0].symbol = "Ni"  # Ni at the corners, Pt at the face centers
crystal = Bulk(atoms, bulk_id="pt3ni", cell_type="conventional")

millers = enumerate_symmetrically_distinct_millers(
    crystal,
    max_index=2,
    equivalence_tolerance=PropertyConfig.from_yaml().wulff.miller_equivalence_tolerance,
)
slab_units = []
for hkl in millers:
    terminations = crystal.orient(hkl).build_terminations()
    slab_units.extend(terminations.slab_units)

print(f"{len(millers)} Miller families, {len(slab_units)} slab units")
print("Miller   Term.   Shift   Surface ID")
for unit in slab_units:
    print(
        f"{miller_text(unit.miller)}  {unit.t_idx:4}   "
        f"{unit.shift:.4f}  {unit.surface_id}"
    )
```

The (111) family has one termination and the other five families have two
each. The numbers in the `Term.` column identify cuts within a Miller
family and carry no stability ranking. `Shift` gives the fractional cut
position along the oriented cell’s third lattice vector.

```text
6 Miller families, 11 slab units
Miller   Term.   Shift   Surface ID
(1,1,1)     1   0.1667  pt3ni_h1k1l1_c1
(1,1,0)     1   0.1250  pt3ni_h1k1l0_c1
(1,1,0)     2   0.3750  pt3ni_h1k1l0_c2
(1,0,0)     1   0.2500  pt3ni_h1k0l0_c1
(1,0,0)     2   0.7500  pt3ni_h1k0l0_c2
(2,2,1)     1   0.0500  pt3ni_h2k2l1_c1
(2,2,1)     2   0.1500  pt3ni_h2k2l1_c2
(2,1,1)     1   0.0625  pt3ni_h2k1l1_c1
(2,1,1)     2   0.1875  pt3ni_h2k1l1_c2
(2,1,0)     1   0.0833  pt3ni_h2k1l0_c1
(2,1,0)     2   0.2500  pt3ni_h2k1l0_c2
```

To use your own conventional cell, replace the two lines that define
`atoms` with `atoms = ase.io.read("bulk.cif")` after importing `ase.io`, and
change `bulk_id`. For a primitive cell, set `cell_type="primitive"` and call
`crystal = crystal.to_conventional()` before enumeration.

Each unit describes a cut before slab repetition and vacuum are added.
Use `unit.build_slab("gamma")` for a surface energy calculation or
`unit.build_slab("adsorption")` for a larger in-plane cell.

### 2. Build a Wulff shape and calculate surface energy above hull

Which faces of a Pt crystal appear at equilibrium? Here we use pure fcc Pt
and the [default Miller index limit of 2](configs/properties/gamma_wulff.yaml).
We evaluate the unrelaxed slabs and bulk with EMT. ARCAS constructs the
Wulff shape from the lowest surface energy in each family, then evaluates
**surface energy above hull (sEAH)** for every termination.

<details>
<summary>Run the full Pt calculation and draw the Wulff shape</summary>

```python
from math import isfinite

from ase.build import bulk
from ase.calculators.emt import EMT
from pymatgen.io.ase import AseAtomsAdaptor

from arcas.plots.plot_config import SheetConfig
from arcas.plots.sheet import save_sheet
from arcas.plots.wulff import plot_wulff
from arcas.properties import (
    FacetEnergy,
    PropertyConfig,
    build_wulff_result,
    calculate_surface_energy,
    flatten_by_miller,
    surface_hull_distances,
)
from arcas.properties.wulff import wulff_geometry
from arcas.structures import Bulk, miller_text
from arcas.workflows import enumerate_gamma_surfaces

atoms = bulk("Pt", "fcc", cubic=True)
crystal = Bulk(atoms, bulk_id="pt", cell_type="conventional")
config = PropertyConfig.from_yaml()
surfaces, failures = enumerate_gamma_surfaces(crystal, property_config=config)
if failures:
    raise RuntimeError(f"Incomplete facet set: {failures}")

# Use the same calculator and lattice parameter for the bulk and all slabs.
atoms.calc = EMT()
e_bulk = atoms.get_potential_energy()
facets = []
for surface in surfaces:
    slab = surface.slab.to_atoms()
    slab.calc = EMT()
    energy = calculate_surface_energy(
        bulk_energy_eV=e_bulk,
        bulk_natoms=len(atoms),
        slab_energy_eV=slab.get_potential_energy(),
        slab_atoms=slab,
        config=config.gamma,
    )
    facets.append(
        FacetEnergy(
            surface.miller,
            surface.t_idx,
            surface.shift,
            surface.surface_id,
            energy.gamma,
        )
    )

# Construct the Wulff shape once all terminations have an energy.
_, spacegroup = AseAtomsAdaptor.get_structure(atoms).get_space_group_info()
inputs = dict(
    spacegroup=spacegroup,
    conventional_cell=atoms.cell.array,
    facets=facets,
    config=config.wulff,
)
shape = build_wulff_result(bulk_id=crystal.bulk_id, **inputs)
if not shape.wulff_ok:
    raise RuntimeError(shape.fail_reason)

by_miller = flatten_by_miller(shape.to_dict())
print("Miller   Term.    Area    sEAH (J/m²)")
for facet in facets:
    hkl = miller_text(facet.miller)
    row = by_miller[hkl]
    _, _, seah = surface_hull_distances(
        gamma=facet.gamma,
        gamma_min_in_miller=row["gamma_min_in_miller"],
        gamma_hull_neighbors=row["gamma_hull_neighbors_in_miller"],
    )
    if not isfinite(seah):
        raise RuntimeError(f"Undefined hull distance for {hkl}")
    area = row["wulff_area_ratio_in_miller"]
    print(f"{hkl}  {facet.t_idx:4}   {area:6.2%}  {seah:7.4f}")

style = SheetConfig.from_yaml()
sheet = plot_wulff(wulff_geometry(**inputs), sheet_config=style)
save_sheet(
    sheet,
    "plots/pt_wulff",
    "pt_wulff",
    provenance={"material": "fcc Pt", "calculator": "EMT", "relaxed": False},
)
```

</details>

<p align="center">
  <img src="docs/examples/pt_wulff.png" width="390" alt="Pt Wulff shape with gold {111} faces and blue {100} faces">
</p>

```text
Miller   Term.    Area    sEAH (J/m²)
(1,1,1)     1   81.34%   0.0000
(1,1,0)     1    0.00%   0.0885
(1,0,0)     1   18.66%   0.0000
(2,2,1)     1    0.00%   0.0425
(2,1,1)     1    0.00%   0.0374
(2,1,0)     1    0.00%   0.1071
```

The {111} and {100} families cover the entire particle. Both have zero
sEAH even though their surface energies differ. The (211) surface lies
0.0374 J/m² above the hull in this calculation.

For a surface with multiple terminations, `surface_hull_distances` returns
the energy penalty relative to the best termination of that family, the
penalty for the family relative to competing orientations, and their sum,
`gamma_above_hull`. The area fraction belongs to the whole family.

### 3. Estimate the global minimum adsorption energy

Where does a single O atom bind most strongly on stepped Pt₃Ni(211)?
Of the two terminations in [Example 1](#1-enumerate-miller-indices-and-terminations),
choose the one with **both Pt and Ni in the topmost atomic row**.
Compare **30 distinct starting geometries** on this surface.

1. Sample on-top, bridge and hollow sites with the heuristic search and
   draw random positions by Delaunay sampling.
2. Compare local environments using Smooth Overlap of Atomic Positions
   (SOAP) descriptors. Keep 15 heuristic and 15 random starts after
   deduplication, including comparisons between the two pools. Stop if
   either quota cannot be met.
3. Relax O with BFGS while holding the slab fixed. Use the same clean
   slab and the same relaxed H₂O and H₂ references for every start.
4. Keep only converged, non-anomalous results and select the lowest
   adsorption energy. If no geometry qualifies, report the failure.

![Oxygen adsorption on Pt₃Ni(211). The heuristic and random searches each test 15 starting positions. Trial O-22 gives the lowest relaxed energy.](docs/examples/pt3ni_adsorption.png)

**Reading the figure.** The left and middle panels overlay 15 independent
starts each. Every calculation places one O atom (red) on Pt (silver) and
Ni (blue). Periodic images separate nearby sites for clarity. The ticks
mark individual relaxed energies in eV and the curves show their smoothed
distributions. Blue lines connect two example starts to their energies.
The red line connects the lowest energy across all 30 trials to the
**relaxed** O position.

[Watch the search (MP4)](docs/examples/pt3ni_adsorption.mp4) · [Figure (PDF)](docs/examples/pt3ni_adsorption.pdf) · [Trial coordinates and energies (CSV)](docs/examples/pt3ni_adsorption.csv)

<details>
<summary>Run the 30 relaxations and retrieve the lowest-energy structure</summary>

```python
from collections import Counter
from dataclasses import replace

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from arcas.adsorption import (
    Adsorbate,
    AdsorptionConfig,
    evaluate_relaxed_adsorption_configuration,
    sample_soap_distinct_adsorbate_slabs,
    select_best_adsorption_configuration,
)
from arcas.calculations import CalculationConfig, resolve_mobility_mask
from arcas.structures import Bulk

atoms = bulk("Pt", "fcc", a=3.86, cubic=True)
atoms[0].symbol = "Ni"
crystal = Bulk(atoms, bulk_id="pt3ni", cell_type="conventional")


def top_layer_elements(unit):
    surface = unit.to_atoms()
    z = surface.positions[:, 2]
    return set(surface.symbols[np.isclose(z, z.max())])


units = crystal.orient((2, 1, 1)).build_terminations().slab_units
(unit,) = [u for u in units if top_layer_elements(u) == {"Pt", "Ni"}]
slab = unit.build_slab("adsorption")
oxygen = Adsorbate(Atoms("O"), binding_indices=(0,))

# Check the split explicitly because ARCAS can reassign unused heuristic slots.
cfg = AdsorptionConfig.from_yaml()
cfg = replace(cfg, sampling=replace(cfg.sampling, soap_allow_count_fallback=False))
selection = sample_soap_distinct_adsorbate_slabs(
    slab, oxygen, n_heuristic=15, n_random=15, base_seed=7, config=cfg
)
starts = selection.configurations
counts = Counter(item.site.mode for item in starts)
if selection.used_count_fallback or counts != {"heuristic": 15, "random_delaunay": 15}:
    raise RuntimeError(f"Insufficient distinct sites after SOAP filtering: {counts}")

print(
    f"After SOAP: {counts['heuristic']} heuristic, {counts['random_delaunay']} random"
)
settings = CalculationConfig.from_yaml().relaxation


def relax(atoms):
    atoms.calc = EMT()
    optimizer = BFGS(
        atoms, logfile=None, maxstep=settings.maxstep_A, alpha=settings.alpha_eV_A2
    )
    return bool(optimizer.run(fmax=settings.fmax_eV_A, steps=settings.max_steps))


# Keep the same slab fixed in every calculation and relax both gas references.
clean = slab.to_atoms()
clean.calc = EMT()
e_slab = clean.get_potential_energy()
water, h2 = molecule("H2O"), molecule("H2")
if not relax(water) or not relax(h2):
    raise RuntimeError("A gas-phase reference did not converge.")
e_ref = water.get_potential_energy() - h2.get_potential_energy()

results = []
relaxed = {}
for item in starts:
    structure = item.adsorbate_slab
    initial = structure.to_atoms()
    final = initial.copy()
    mobile = resolve_mobility_mask(structure, "adsorbate_only")
    final.set_constraint(FixAtoms(mask=~mobile))
    converged = relax(final)
    result = evaluate_relaxed_adsorption_configuration(
        f"O-{item.configuration_index:02d}",
        initial,
        final,
        adslab_energy_eV=final.get_potential_energy(),
        slab_energy_eV=e_slab,
        adsorbate_reference_energy_eV=e_ref,
        converged=converged,
        reference_slab_atoms=clean,
        anomaly_config=cfg.anomalies,
    )
    results.append(result)
    relaxed[result.configuration_id] = final

# ARCAS excludes anomalies. Require force convergence as well.
best = select_best_adsorption_configuration(results, require_converged=True)
if best is None:
    raise RuntimeError("No converged, non-anomalous configurations.")
best_atoms = relaxed[best.configuration_id]
eligible = sum(r.converged and not r.is_anomalous for r in results)
print(f"Relaxed {len(results)} starts, retained {eligible}")
print(f"Minimum E_ads = {best.adsorption_energy_eV:.3f} eV ({best.configuration_id})")
```

</details>

```text
After SOAP: 15 heuristic, 15 random
Relaxed 30 starts, retained 30
Minimum E_ads = -1.040 eV (O-22)
```

The reference reaction is H₂O + \* → O\* + H₂. The corresponding adsorption energy is

$$
E_{\mathrm{ads}} = E_{\mathrm{slab+O}} - E_{\mathrm{slab}} - E_{\mathrm{H_2O}} + E_{\mathrm{H_2}}.
$$

`best_atoms` holds the relaxed ASE structure and
`best.adsorption_energy_eV` gives its adsorption energy. O-22 is the
numerical minimum in this run. O-02 differs by only about 0.000001 eV,
so the two are effectively tied. A finite search estimates the global
minimum. Try other seeds or larger pools to test whether it changes.

The [sampling settings](configs/adsorption/sampling.yaml) control the SOAP
distance threshold. ARCAS checks for [structural anomalies](configs/adsorption/anomalies.yaml)
separately from [force convergence](configs/calculations/execution.yaml).
For a SevenNet calculation, [`run_adsorption`](src/arcas/workflows/adsorption_run.py)
combines sampling, relaxation and selection. Set `require_converged=True`
to apply the same convergence filter.

### 4. Plot free-energy diagrams and calculate overpotentials

Start with adsorption energies in eV for OH\*, O\* and OOH\* on the same
surface, using a consistent reference for all three. The illustrative
inputs below are independent of the EMT calculation in Example 3.
ARCAS builds the oxygen evolution reaction (OER) pathway and reverses
it for the four-electron oxygen reduction reaction (4e-ORR).

Run this block from the repository root to import the
[example helper](scripts/oxygen_reactions.py).

```python
from arcas.plots.sheet import save_sheet
from arcas.properties import ElectrocatalysisConfig
from scripts.oxygen_reactions import oxygen_reaction_diagram

energies = {"OH": 1.10, "O": 2.10, "OOH": 3.55}
config = ElectrocatalysisConfig.from_yaml()
oer, orr, sheet = oxygen_reaction_diagram(energies, config=config)

print("Reaction  Overpotential  Potential-determining step")
for name, path in (("OER", oer), ("4e-ORR", orr)):
    eta = f"{path.overpotential_V:.2f} V"
    print(f"{name:<10}{eta:<15}{path.potential_determining_step}")

files = save_sheet(sheet, "plots/free_energy", "free_energy_diagram")
```

```text
Reaction  Overpotential  Potential-determining step
OER       0.59 V         O* → OOH*
4e-ORR    0.51 V         O* → OH*
```

![OER and four-electron ORR free-energy diagrams at 0 and 1.23 V vs RHE. Arrows mark the potential-determining steps.](docs/examples/free_energy_diagram.png)

At 1.23 V vs the reversible hydrogen electrode (RHE), the arrows mark
the largest uphill step in each direction. Both start at O\* (−0.29 eV).
Reaching OOH\* (+0.30 eV) costs 0.59 eV for OER. Reaching OH\* (+0.22 eV)
costs 0.51 eV for 4e-ORR. Each step transfers one electron, so the
thermodynamic overpotentials are **0.59 V** and **0.51 V**, respectively.

Open `files["csv"]` for the free energy of each state at both potentials,
the limiting potentials and the overpotentials. The figure and data are
saved under `plots/free_energy/`.
