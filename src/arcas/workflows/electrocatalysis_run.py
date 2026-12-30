"""Generates an electrocatalysis result and reaction number × 2 diagram from a batch of adsorption
energies.

```text
Adsorption energies E_ads for O, OH, OOH and optionally H
 → Load ElectrocatalysisConfig once.
 → properties.calculate_overpotentials
 → electrocatalysis_result.yaml
 → plots.plot_free_energy_diagram → free_energy_diagram.{png,pdf,svg,csv}, description and provenance
```

Whether a reaction exists is determined by `result.reactions`; if H is absent, the HER row is
missing and the system becomes 2×2.

The overpotential and potential-dependent free energy formulas are available only in
:mod:`arcas.properties.electrocatalysis`, while the plots are available only in
:mod:`arcas.plots.electrocatalysis`. This workflow only specifies the order of calculation,
plotting, and saving.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from arcas.plots.electrocatalysis import plot_free_energy_diagram
from arcas.plots.plot_config import FreeEnergyDiagramConfig, SheetConfig
from arcas.plots.sheet import save_sheet
from arcas.properties.electrocatalysis import (
    ADSORBATE_LABELS,
    ElectrocatalysisResult,
    calculate_overpotentials,
)
from arcas.properties.property_config import ElectrocatalysisConfig
from arcas.storage.atomic_documents import write_atomic_yaml

#: Prefix for figure file name. Maintains the original result directory's
#: ``free_energy_diagram.png`` name.
_DIAGRAM_STEM = "free_energy_diagram"


def _result_document(
    result: ElectrocatalysisResult,
    *,
    adsorption_energies_eV: Mapping[str, float],
    config: ElectrocatalysisConfig,
    method_id: str | None,
    adsorbate_reference_set_id: str | None,
) -> dict[str, object]:
    """Generate reproducible result documentation without duplicate IDs or plot metadata."""

    document: dict[str, object] = {
        "schema_version": 1,
        "correction_source": config.correction_source,
        "overpotential_unit": "V",
        "inputs": {
            "adsorption_energies_eV": {
                label: float(adsorption_energies_eV[label])
                for label in ADSORBATE_LABELS
                if label
                in adsorption_energies_eV  # Record selected input H only if passed.
            },
            "free_energy_corrections_eV": {
                "solv": config.solv.as_dict(),
                "nonsolv": config.nonsolv.as_dict(),
            },
            "equilibrium_potentials_V": {
                "her": float(config.her_equilibrium_potential_V),
                "oer_orr": float(config.oer_orr_equilibrium_potential_V),
            },
        },
    }
    provenance = {
        key: value
        for key, value in {
            "method_id": method_id,
            "adsorbate_reference_set_id": adsorbate_reference_set_id,
        }.items()
        if value is not None
    }
    if provenance:
        document["provenance"] = provenance
    document.update(result.to_dict())
    return document


def run_electrocatalysis(
    adsorption_energies_eV: Mapping[str, float],
    *,
    output_directory: str | Path,
    config: ElectrocatalysisConfig | None = None,
    method_id: str | None = None,
    adsorbate_reference_set_id: str | None = None,
    diagram_config: FreeEnergyDiagramConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> ElectrocatalysisResult:
    """Compute the overpotential and save the results as a YAML file and a reaction number × 2
    free-energy diagram.

    Parameters
    ----------
    adsorption_energies_eV
        Adsorption energies (eV) for O, OH, OOH, and selectively for H; H is required to compute
        the HER pathway and overpotential. Values must be computed using the same method and
        reference set.
    output_directory
        Create a new directory to store ``electrocatalysis_result.yaml`` and
        ``free_energy_diagram.*``.
    config
        Immutable physical settings read at startup; the default YAML is read only once when
        None.
    method_id, adsorbate_reference_set_id
        Optional calculation provenance. Only the provided values are recorded once in the
        result document and are not used in the physical model.
    diagram_config, sheet_config
        Plot configuration. If None, reads the default from ``configs/plots/``.

    Returns
    -------
    A :class:`ElectrocatalysisResult` identical to the one saved in the file.

    Raises
    ------
    Does not overwrite existing result files with the same name; prevents silently mixing
    results from different inputs within the same directory.
    """

    resolved_config = config or ElectrocatalysisConfig.from_yaml()
    result = calculate_overpotentials(
        adsorption_energies_eV,
        config=resolved_config,
    )
    output = Path(output_directory).expanduser().resolve()
    result_path = output / "electrocatalysis_result.yaml"
    if result_path.exists():
        raise FileExistsError(
            f"electrocatalysis output already exists in {output}: {result_path.name}"
        )
    # Read the default values here to keep track of the actual applied plot settings in the
    # source.
    resolved_diagram = diagram_config or FreeEnergyDiagramConfig.from_yaml()
    sheet = plot_free_energy_diagram(
        result,
        resolved_config,
        config=resolved_diagram,
        sheet_config=sheet_config,
    )
    document = _result_document(
        result,
        adsorption_energies_eV=adsorption_energies_eV,
        config=resolved_config,
        method_id=method_id,
        adsorbate_reference_set_id=adsorbate_reference_set_id,
    )
    # If a plot of the same name exists, ``save_sheet`` stops before writing any files.
    saved = save_sheet(
        sheet,
        output,
        _DIAGRAM_STEM,
        provenance={
            "workflow": "arcas.workflows.electrocatalysis_run.run_electrocatalysis",
            "result_document": str(result_path),
            "inputs": document["inputs"],
            "provenance": document.get("provenance", {}),
            "diagram_config": resolved_diagram.to_dict(),
        },
    )
    try:
        write_atomic_yaml(
            result_path,
            document,
            replace_existing=False,
            inline_sequences=True,
        )
    except Exception:
        # This execution only removes the just-created plot. It serves as a cleanup to prevent
        # plots from remaining as "normal results" after YAML save failure, and existing user
        # files are not affected due to prior validation in save_sheet.
        for path in saved.values():
            path.unlink(missing_ok=True)
        raise
    return result
