"""Automatically checks the internal import hierarchy within ``arcas``.

Layer blurring is hard to prevent by review. Here, we directly construct an import graph and
mechanically enforce the following three rules.

1. There will be no bidirectional dependencies between packages (subpackages).
2. ``structures.structure_config`` is a leaf (i.e., no other module in the same package needs to
   be imported) containing all ``*Config`` dataclasses
3. Bidirectional connections between modules exist only for facade pairs specified in the
   allowed list
4. There will be no module name identical to the package name. The filename context is owned by
   the subpackage path, not by a prefix (updated 2026-08-14).
5. Import directly from the defined module using any name (direct import only; re-exporting is
   prohibited)
6. plots only imports config, structures, adsorption, and properties, and the only package that
   imports plots is workflows (added 2026-11-21)
7. ``plots.plot_config`` is a leaf of ``plots`` and will contain all of ``plots``'s ``*Config``.
8. Import plotting libraries such as Matplotlib only inside ``plots``.
"""

from __future__ import annotations

import ast
import collections
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3] / "src" / "arcas"

#: Intentionally allowed bidirectional pairs and the rationale behind them.
#:
#: This is a facade pattern where the structure object provides convenient methods, with the
#: actual logic delegated to a transformation module. ``X.method()`` delays import of
#: ``module.function()``, and the module imports ``X`` at the top level. Since only the top
#: level is visible, no circular import occurs, ensuring safe execution while keeping the user
#: API concise and consolidating physical logic into a single location.
ALLOWED_FACADE_PAIRS = {
    # SlabUnit.build_slab()  →  builders.build_slab()
    ("arcas.structures.builders", "arcas.structures.slab_unit"),
    # Bulk.orient()                →  orientation.build_oriented_bulk()
    ("arcas.structures.bulk", "arcas.structures.orientation"),
    # OrientedBulk.build_terminations() → terminations.build_terminations()
    ("arcas.structures.oriented_bulk", "arcas.structures.terminations"),
    # SlabUnit.build_flake()       →  flake_builder.build_flake()
    ("arcas.structures.flake_builder", "arcas.structures.slab_unit"),
}


def _import_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Create two graphs.

    The ``TYPE_CHECKING`` block is independent of runtime and can be omitted.
    """

    top: dict[str, set[str]] = collections.defaultdict(set)
    lazy: dict[str, set[str]] = collections.defaultdict(set)

    for path in sorted(ROOT.rglob("*.py")):
        name = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")]
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def collect(node: ast.AST, target: dict[str, set[str]]) -> None:
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.ImportFrom)
                    and child.module
                    and child.module.startswith("arcas")
                ):
                    target[name].add(child.module)
                elif isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name.startswith("arcas"):
                            target[name].add(alias.name)

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                collect(node, top)
            elif (
                isinstance(node, ast.If)
                and getattr(node.test, "id", "") == "TYPE_CHECKING"
            ):
                continue
            else:
                collect(node, lazy)
    return dict(top), dict(lazy)


def _subpackage(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else "arcas"


def test_subpackages_have_no_bidirectional_dependency() -> None:
    """Do not make packages depend on each other, such as in adsorption ↔ storage."""

    top, lazy = _import_graph()
    package_edges: dict[str, set[str]] = collections.defaultdict(set)
    for source, targets in list(top.items()) + list(lazy.items()):
        for target in targets:
            if _subpackage(source) != _subpackage(target):
                package_edges[_subpackage(source)].add(_subpackage(target))

    cycles = sorted(
        {
            tuple(sorted((a, b)))
            for a in package_edges
            for b in package_edges[a]
            if a in package_edges.get(b, set())
        }
    )
    assert cycles == [], f"Circular dependencies between packages: {cycles}"


def test_structure_config_is_a_leaf_module() -> None:
    """All *Config must be leaves in structure_config.py.

    Using the config class in a module causes a circular import between `structure_config ↔ that
    module`, leading to a blurred hierarchy; this test fails if a new config is created in
    another file.
    """

    top, lazy = _import_graph()
    name = "arcas.structures.structure_config"
    internal = {
        target
        for target in top.get(name, set()) | lazy.get(name, set())
        if target.startswith("arcas.structures")
    }
    assert internal == set(), (
        f"structure_config.py imports sibling modules: {sorted(internal)}. "
        "Keep all *Config dataclasses in structure_config.py."
    )


def test_all_structure_config_classes_live_in_structure_config() -> None:
    """Ensure that definitions of *Config within structures are not located outside of
    structure_config.py.
    """

    offenders: list[str] = []
    for path in sorted((ROOT / "structures").glob("*.py")):
        if path.name == "structure_config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Config"):
                offenders.append(f"{path.name}::{node.name}")
    assert offenders == [], (
        f"Configuration classes defined outside structure_config.py: {offenders}"
    )


def test_only_allowed_facade_pairs_are_bidirectional() -> None:
    """Allow only facade pairs listed in the allowed list for bidirectional module interactions."""

    top, lazy = _import_graph()
    combined = {
        key: top.get(key, set()) | lazy.get(key, set()) for key in set(top) | set(lazy)
    }
    pairs = {
        tuple(sorted((a, b)))
        for a in combined
        for b in combined[a]
        if a < b and a in combined.get(b, set())
    }
    unexpected = sorted(pairs - ALLOWED_FACADE_PAIRS)
    assert unexpected == [], (
        f"Unapproved circular imports: {unexpected}. "
        "Document any intentional facade in ALLOWED_FACADE_PAIRS and explain the dependency."
    )


def test_no_true_import_cycle_at_module_level() -> None:
    """Ensure that there is no genuine cycle composed solely of top-level imports."""

    top, _ = _import_graph()
    cycles = sorted(
        {tuple(sorted((a, b))) for a in top for b in top[a] if a in top.get(b, set())}
    )
    assert cycles == [], f"Circular top-level imports: {cycles}"


@pytest.mark.parametrize(
    "module",
    [
        "arcas.structures.structure_config",
        "arcas.structures.canonicalize",
        "arcas.structures.structure_validation",
        "arcas.structures.builders",
        "arcas.structures.transforms",
        "arcas.structures.orientation",
        "arcas.structures.terminations",
        "arcas.structures.formula_units",
        "arcas.structures.inplane_frames",
        "arcas.structures.slicing",
        "arcas.structures.flake_shapes",
        "arcas.structures.flake",
        "arcas.structures.flake_builder",
        "arcas.structures.particle_shapes",
        "arcas.structures.particle",
        "arcas.structures.particle_builder",
        "arcas.structures.heterostructure",
        "arcas.structures.coincidence",
        "arcas.structures.assembly",
        "arcas.structures.substitution",
        "arcas.structures.shape_assessment",
    ],
)
def test_each_module_imports_standalone(module: str) -> None:
    """Import any module without causing circular imports."""

    __import__(module)


def test_no_module_shadows_a_package_name() -> None:
    """Do not make the module name identical to the package name.

    Prevents the issue where both `from arcas.storage import structures` and `from arcas import
    structures` refer to entirely different objects (storage/structures.py →
    ``storage/structure_repository.py``, ``workflows/adsorption.py`` →
    ``workflows/adsorption_run.py``).
    """

    packages = {
        path.name
        for path in ROOT.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted(ROOT.rglob("*.py"))
        if path.name != "__init__.py"
        and "__pycache__" not in str(path)
        and path.stem in packages
    ]
    assert offenders == [], f"Modules shadowing package names: {offenders}"


def test_names_are_imported_from_the_module_that_defines_them() -> None:
    """Do not circumvent import by re-exporting.

    If ``builders.py`` imports ``SlabBuildConfig`` from ``structure_config``, it can also be
    accessed as ``builders.SlabBuildConfig``. The functionality works, but two issues arise.

    1. A ghost bidirectional edge appears, causing ``ALLOWED_FACADE_PAIRS`` to be inflated
       compared to reality.
    2. The rule that ``structure_config.py`` is the single source of all ``*Config`` has
       silently broken down.

    Actually, prior to 2026-08-07, six instances were circumventing this, and the previous
    tests, which only checked defined locations, failed to detect them. The re-export of the
    package ``__init__`` is part of public API assembly and thus is excluded from testing.
    """

    defined: dict[str, set[str]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        module = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        defined[module] = names

    offenders: list[str] = []
    search = [ROOT, ROOT.parents[1] / "scripts", ROOT.parents[1] / "tests"]
    for base in search:
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in str(path) or path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module not in defined:
                    continue
                if (
                    node.module.count(".") < 2
                ):  # Package __init__ reexporting is a public API
                    continue
                for alias in node.names:
                    if alias.name in defined[node.module]:
                        continue
                    home = sorted(m for m, n in defined.items() if alias.name in n)
                    offenders.append(
                        f"{path.name}:{node.lineno} {alias.name} "
                        f"from {node.module} (defined in {home[0] if home else '?'})"
                    )
    assert offenders == [], (
        "Import directly from the defining modules instead of following re-exports:\n  "
        + "\n  ".join(offenders)
    )


#: `plots` is a package that can be imported. It accepts only computed result objects and
#: structure objects, thus it does not need to know about file reading (`calculations`), storage
#: (`storage`), or execution workflows (`workflows`).
PLOTS_ALLOWED_PACKAGES = {"plots", "config", "structures", "adsorption", "properties"}

#: A package that imports ``plots``. It only calls plotting functions through defined
#: ``workflows`` that enforce the read → calculate → plot → save sequence, decoupling the
#: physical and storage layers from the plotting library.
PLOTS_IMPORTERS = {"plots", "workflows"}

#: Top-level name of the plotting library that must not be imported outside of ``plots``.
PLOTTING_LIBRARIES = {"matplotlib", "pyvista"}

#: Import that only checks for installation status, not for execution; this is for preflight
#: validation of remote workflow dependencies, not for plotting code and not intended to be
#: moved.
PLOTTING_AVAILABILITY_CHECKS: set[str] = set()


def _module_name(path: pathlib.Path) -> str:
    name = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
    return name[: -len(".__init__")] if name.endswith(".__init__") else name


def test_plots_imports_only_allowed_packages() -> None:
    """Do not import ``plots`` alongside ``calculations``, ``storage``, or ``workflows``."""

    top, lazy = _import_graph()
    offenders = sorted(
        f"{source} → {target}"
        for source, targets in list(top.items()) + list(lazy.items())
        if _subpackage(source) == "plots"
        for target in targets
        if _subpackage(target) not in PLOTS_ALLOWED_PACKAGES | {"arcas"}
    )
    assert offenders == [], f"Unexpected package imports in plots: {offenders}"


def test_only_workflows_import_plots() -> None:
    """Do not depend on the image package for lower layers such as ``properties``."""

    top, lazy = _import_graph()
    offenders = sorted(
        f"{source} → {target}"
        for source, targets in list(top.items()) + list(lazy.items())
        if _subpackage(source) not in PLOTS_IMPORTERS
        for target in targets
        if _subpackage(target) == "plots"
    )
    assert offenders == [], f"Imports of plots from outside workflows: {offenders}"


def test_plot_config_is_a_leaf_module() -> None:
    """Import or compute the plot_config function without importing the same package or graphics
    library.

    It must be possible for all plot modules to retrieve settings without cycles, and to
    validate settings even in environments without matplotlib.
    """

    top, lazy = _import_graph()
    name = "arcas.plots.plot_config"
    internal = {
        target
        for target in top.get(name, set()) | lazy.get(name, set())
        if target.startswith("arcas.plots")
    }
    assert internal == set(), (
        f"plot_config.py imports sibling modules: {sorted(internal)}"
    )
    tree = ast.parse((ROOT / "plots" / "plot_config.py").read_text(encoding="utf-8"))
    libraries = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert libraries.isdisjoint(PLOTTING_LIBRARIES), (
        "plot_config.py must be importable without plotting libraries"
    )


def test_all_plot_config_classes_live_in_plot_config() -> None:
    """Define all *Config definitions within plots in plot_config.py."""

    offenders: list[str] = []
    for path in sorted((ROOT / "plots").glob("*.py")):
        if path.name == "plot_config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{path.name}::{node.name}"
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name.endswith("Config")
        )
    assert offenders == [], (
        f"Configuration classes defined outside plot_config.py: {offenders}"
    )


def test_plotting_libraries_are_imported_only_in_plots() -> None:
    """Check that the plotting library is imported only within the `plots` module, including
    function-level lazy imports.
    """

    importers: set[str] = set()
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                roots = {node.module.split(".")[0]}
            else:
                continue
            if roots & PLOTTING_LIBRARIES:
                importers.add(_module_name(path))
    outside = {name for name in importers if _subpackage(name) != "plots"}
    allowed = PLOTTING_AVAILABILITY_CHECKS
    unexpected = sorted(outside - allowed)
    stale = sorted(allowed - outside)
    assert unexpected == [], (
        f"Imports of plotting libraries from outside plots: {unexpected}"
    )
    assert stale == [], (
        f"Remove modules that no longer import plotting libraries from the allowlist: {stale}"
    )
