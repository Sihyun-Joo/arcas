from __future__ import annotations

from typing import Any

from arcas.structures import BulkConfig
from arcas.structures import symmetry as symmetry_module


def test_common_analyzer_passes_both_configured_tolerances(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class AnalyzerSpy:
        def __init__(
            self,
            structure,
            *,
            symprec: float,
            angle_tolerance: float,
        ) -> None:
            captured.update(
                structure=structure,
                symprec=symprec,
                angle_tolerance=angle_tolerance,
            )

    monkeypatch.setattr(symmetry_module, "SpacegroupAnalyzer", AnalyzerSpy)
    config = BulkConfig(
        symprec_A=0.23,
        angle_tolerance_deg=0.47,
        allow_missing_bulk_id_in_memory=True,
        require_bulk_id_on_persist=True,
        invalid_pbc="raise",
    )
    structure = object()

    analyzer = symmetry_module.make_spacegroup_analyzer(structure, config=config)

    assert isinstance(analyzer, AnalyzerSpy)
    assert captured == {
        "structure": structure,
        "symprec": 0.23,
        "angle_tolerance": 0.47,
    }
