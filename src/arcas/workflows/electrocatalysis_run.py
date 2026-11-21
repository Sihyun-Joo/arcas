"""흡착에너지 한 묶음에서 electrocatalysis 결과와 반응 수 × 2 diagram을 만든다.

```text
O/OH/OOH (+ 선택 H) E_ads
 → ElectrocatalysisConfig 한 번 로드
 → properties.calculate_overpotentials
 → electrocatalysis_result.yaml
 → plots.plot_free_energy_diagram → free_energy_diagram.{png,pdf,svg,csv} + 설명·출처
```

어떤 반응이 있는지는 ``result.reactions``가 정한다. H가 없으면 HER 행이 빠져 2×2가 된다.

과전압과 전위 의존 자유에너지 공식은 :mod:`arcas.properties.electrocatalysis`에만, 그림은
:mod:`arcas.plots.electrocatalysis`에만 있다. 이 workflow는 계산·그림·저장 순서만 정한다.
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

#: 그림 파일 이름 앞부분. 기존 결과 디렉터리의 ``free_energy_diagram.png`` 이름을 유지한다.
_DIAGRAM_STEM = "free_energy_diagram"


def _result_document(
    result: ElectrocatalysisResult,
    *,
    adsorption_energies_eV: Mapping[str, float],
    config: ElectrocatalysisConfig,
    method_id: str | None,
    adsorbate_reference_set_id: str | None,
) -> dict[str, object]:
    """중복 ID나 plot metadata 없이 재현에 필요한 결과 문서를 만든다."""

    document: dict[str, object] = {
        "schema_version": 1,
        "correction_source": config.correction_source,
        "overpotential_unit": "V",
        "inputs": {
            "adsorption_energies_eV": {
                label: float(adsorption_energies_eV[label])
                for label in ADSORBATE_LABELS
                if label in adsorption_energies_eV  # 선택 입력 H는 넘긴 경우에만 기록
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
    """과전압을 계산하고 결과 YAML과 반응 수 × 2 free-energy diagram을 저장한다.

    입력값
    ------
    adsorption_energies_eV
        ``O``, ``OH``, ``OOH`` 흡착에너지(eV)와 선택적으로 ``H``. H가 없으면 HER 행과 HER
        과전압이 빠진다. 같은 method와 reference set으로 계산된 값이어야 한다.
    output_directory
        ``electrocatalysis_result.yaml``과 ``free_energy_diagram.*``을 새로 만들 directory.
    config
        실행 시작 시 읽은 immutable 물리 설정. ``None``일 때만 기본 YAML을 한 번 읽는다.
    method_id, adsorbate_reference_set_id
        선택적인 계산 provenance. 제공한 값만 결과 문서에 한 번 기록하며 물리식에는 쓰지 않는다.
    diagram_config, sheet_config
        그림 설정. ``None``이면 ``configs/plots/`` 기본값을 읽는다.

    반환값
    ------
    파일에 저장한 것과 동일한 :class:`ElectrocatalysisResult`.

    오류
    ----
    같은 이름의 결과 파일이 이미 있으면 덮어쓰지 않고 중단한다. 서로 다른 입력의 결과가 같은
    directory에서 조용히 섞이는 것을 막기 위해서다.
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
    # 실제 적용한 그림 설정을 출처에 남기려고 기본값도 여기서 한 번 읽어 넘긴다.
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
    # save_sheet가 같은 이름의 그림이 있으면 아무것도 쓰지 않고 멈춘다.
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
        # 이 실행이 방금 만든 그림만 지운다. YAML 저장 실패 뒤 그림만 정상 결과처럼 남는 것을
        # 막기 위한 정리이며, 기존 사용자 파일은 save_sheet의 사전 검사 때문에 대상이 아니다.
        for path in saved.values():
            path.unlink(missing_ok=True)
        raise
    return result
