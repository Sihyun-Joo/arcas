"""Reads stored γ values to construct a Wulff configuration.

Why this module has no ``executor``
-----------------------------------
Wulff is a post-analysis of the γ results, not a calculation. Depending on the calculation
layer, the layer may flip, so :func:`run_wulff`'s signature does not include
:class:`CalculationExecutor`. It is enforced through the signature, not comments or conventions.

If a termination without γ is encountered, it does not proceed to direct calculation but reports
what is missing; the missing component must be filled by first running
:mod:`arcas.workflows.surface_energy_run`.

```text
surface_energy stage (γ)
 → Choose one representative termination per orientation.
 → Construct the Wulff shape.                    (properties.wulff)
 → Store the bulk_wulff stage.                   (storage.property_repository)
```
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pymatgen.io.ase import AseAtomsAdaptor

from arcas.properties import (
    FacetEnergy,
    PropertyConfig,
    WulffResult,
    build_wulff_result,
)
from arcas.properties.wulff import wulff_geometry
from arcas.storage import PropertyRepository
from arcas.structures import Bulk, make_spacegroup_analyzer

if TYPE_CHECKING:
    from arcas.plots.plot_config import SheetConfig, WulffPlotConfig


@dataclass(frozen=True, slots=True)
class WulffRunResult:
    """A Wulff construction result with one outcome and missing γ."""

    bulk_id: str
    result: WulffResult | None
    n_facets: int
    missing_surface_ids: tuple[str, ...]


def collect_facet_energies(
    property_repository: PropertyRepository,
    bulk_id: str,
) -> tuple[FacetEnergy, ...]:
    """Collect all termination γ values of a bulk from the stored `surface_energy` stage.

    Parameters
    ----------
    property_repository
        A :class:`PropertyRepository` containing stored γ values.
    bulk_id
        The Bulk ID to retrieve.

    Returns
    -------
    A tuple of :class:`FacetEnergy` sorted lexicographically by surface_id.
    """

    table = property_repository.read_stage("surface_energy")
    if table.num_rows == 0:
        return ()
    facets: list[FacetEnergy] = []
    for row in table.to_pylist():
        if str(row["bulk_id"]) != str(bulk_id):
            continue
        miller = tuple(
            int(value) for value in str(row["miller"]).strip("()").split(",")
        )
        facets.append(
            FacetEnergy(
                miller=miller,
                t_idx=int(row["t_idx"]),
                shift=float(row["shift"]),
                surface_id=str(row["surface_id"]),
                gamma=float(row["gamma"]),
            )
        )
    return tuple(sorted(facets, key=lambda item: item.surface_id))


def _wulff_lattice(bulk: Bulk):
    """Compute and return the Wulff construction and its plot using the same space group and
    conventional lattice.
    """
    conventional = bulk.to_conventional()
    analyzer = make_spacegroup_analyzer(
        AseAtomsAdaptor.get_structure(conventional.to_atoms(copy=False)),
        config=conventional.config,
    )
    return (
        int(analyzer.get_space_group_number()),
        conventional.to_atoms(copy=False).cell.array,
    )


def run_wulff(
    bulk: Bulk,
    *,
    property_repository: PropertyRepository,
    part_name: str,
    property_config: PropertyConfig | None = None,
    method_id: str | None = None,
    expected_surface_ids: tuple[str, ...] = (),
    on_missing_gamma: str = "error",
) -> WulffRunResult:
    """Save the stored γ to construct a bulk Wulff and store it in the ``bulk_wulff`` stage.

    Parameters
    ----------
    bulk
        Reads the conventional cell and space group of :class:`Bulk`, which are not used in the
        calculation.
    property_repository
        Read γ and save Wulff results to the repository.
    part_name
        Name of the newly created part.
    property_config
        Reads the configuration once at startup; if None, reads the default YAML.
    method_id
        ID of the method used to generate γ. Stored together with provenance.
    expected_surface_ids
        List of required surface_id values. If empty, proceeds using only the stored values.
    on_missing_gamma
        If ``error``, abort when deficient; if ``skip``, assemble only what is present; if
        ``report``, return only the list of deficient items without constructing the Wulff
        shape.

    Returns
    -------
    :class:`WulffRunResult`.

    Notes
    -----
    This function does not compute γ. If missing, first run
    :func:`arcas.workflows.surface_energy_run.run_surface_energy`.

    Bulk systems that cannot form a Wulff shape (e.g., lower-dimensional crystals with γ < 0)
    are stored as a row with wulff_ok=False and fail_reason. Failing to record such cases would
    make it impossible to distinguish between "bulk systems not yet computed" and "bulk systems
    computed but where Wulff construction does not hold."
    """

    if on_missing_gamma not in {"error", "skip", "report"}:
        raise ValueError("on_missing_gamma must be 'error', 'skip', or 'report'")
    bulk.require_persistent_identity()
    bulk_id = str(bulk.bulk_id)

    missing = (
        property_repository.missing_gamma(expected_surface_ids)
        if expected_surface_ids
        else ()
    )
    if missing and on_missing_gamma == "error":
        raise ValueError(
            f"{bulk_id}: gamma is missing for {len(missing)} surfaces; run "
            "arcas.workflows.surface_energy_run.run_surface_energy first "
            f"(first missing: {missing[:3]})"
        )

    facets = collect_facet_energies(property_repository, bulk_id)
    if on_missing_gamma == "report":
        return WulffRunResult(bulk_id, None, len(facets), missing)
    if not facets:
        raise ValueError(f"no stored gamma for bulk {bulk_id!r}")

    analysis = property_config or PropertyConfig.from_yaml()
    spacegroup, conventional_cell = _wulff_lattice(bulk)
    result = build_wulff_result(
        bulk_id=bulk_id,
        spacegroup=spacegroup,
        conventional_cell=conventional_cell,
        facets=facets,
        config=analysis.wulff,
    )

    row = dict(result.to_dict())
    row["method_id"] = method_id
    property_repository.write_stage("bulk_wulff", part_name, [row])
    return WulffRunResult(bulk_id, result, len(facets), missing)


def run_wulff_figure(
    bulk: Bulk,
    *,
    property_repository: PropertyRepository,
    output_directory,
    stem: str = "wulff",
    property_config: PropertyConfig | None = None,
    plot_config: WulffPlotConfig | None = None,
    sheet_config: SheetConfig | None = None,
):
    """Save a Wulff particle diagram for a bulk using stored γ.

    Parameters
    ----------
    bulk, property_repository, property_config
        Similar to :func:`run_wulff`. Uses the same representative termination rules and lattice
        transformation.
    output_directory, stem
        Path and prefix for saving the figure.
    plot_config, sheet_config
        Set common sheet settings for perspective, distance, lighting, shadows, and color. None
        uses default YAML.

    Returns
    -------
    File path mapping created by :func:`arcas.plots.sheet.save_sheet`.

    Raises
    ------
    Raises ``ValueError`` if no stored γ is available or if input (e.g., γ ≤ 0) makes Wulff
    construction impossible. Raises ``FileExistsError`` if a plot file already exists.
    """
    # Matplotlib dependency is optional, so the plotting functions are imported only within the
    # plotting functions themselves, allowing the module to be imported even in environments
    # that perform only Wulff calculations.
    from arcas.plots.plot_config import WulffPlotConfig
    from arcas.plots.sheet import save_sheet
    from arcas.plots.wulff import plot_wulff

    bulk.require_persistent_identity()
    bulk_id = str(bulk.bulk_id)
    facets = collect_facet_energies(property_repository, bulk_id)
    if not facets:
        raise ValueError(f"no stored gamma for bulk {bulk_id!r}")
    analysis = property_config or PropertyConfig.from_yaml()
    plot_config = plot_config or WulffPlotConfig.from_yaml()
    spacegroup, conventional_cell = _wulff_lattice(bulk)
    geometry = wulff_geometry(
        spacegroup=spacegroup,
        conventional_cell=conventional_cell,
        facets=facets,
        config=analysis.wulff,
    )
    sheet = plot_wulff(geometry, config=plot_config, sheet_config=sheet_config)
    return save_sheet(
        sheet,
        output_directory,
        stem,
        provenance={
            "workflow": "arcas.workflows.wulff_run.run_wulff_figure",
            "bulk_id": bulk_id,
            "spacegroup": spacegroup,
            "surface_ids": sorted({facet.surface_id for facet in facets}),
            "wulff_plot_config": plot_config.to_dict(),
        },
    )
