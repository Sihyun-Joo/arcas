"""A visualization package for plotting computed results.

Position in the dependency hierarchy
------------------------------------
plots only imports config, structures, adsorption, and properties, and merely plots result and
structure objects; it does not handle file reading (calculations), storage (storage), or
workflow execution order and storage location determination (workflows). Conversely, all
packages except workflows do not import plots. Physical calculations (overvoltage, Fermi level
alignment, integration, etc.) are exclusively located in properties. This rule is verified by
tests/unit/structures/test_layering.py.

- :mod:`arcas.plots.plot_config` — All plot style settings (leaf, matplotlib unnecessary)
- :mod:`arcas.plots.sheet` — Generate and save paper-sized sheet plots (matplotlib required)

Matplotlib is optional. Import individual plotting modules only when needed to keep the base
installation usable without the ``plots`` extra.
"""
