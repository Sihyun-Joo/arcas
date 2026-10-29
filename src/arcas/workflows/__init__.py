"""용도별 orchestration 계층 — "무엇을 어떤 순서로 계산할 것인가".

계층 규칙
--------
```text
scripts/       얇은 CLI. argparse + workflow 호출.          ← 물리 없음
   ↓
workflows/     이 패키지. 순서와 재사용을 정한다.            ← 물리 공식 모름
   ↓                     ↓
calculations/         properties/
"어떻게 계산"         "결과 → 물성"                          ← 실행 방식 모름
```

두 방향의 무지가 계층을 지킨다.

- workflow는 γ 공식이나 anomaly 판정식을 직접 쓰지 않고 ``properties``/``adsorption``을 호출만
  한다.
- ``properties``는 GPU, batch, OOM을 모른다.

특히 :func:`arcas.workflows.wulff_run.run_wulff`의 시그니처에는 ``executor``가 **없다**. Wulff는
계산이 아니라 γ 결과에 대한 후속 분석이므로, 계산 계층에 의존하면 계층이 뒤집힌다. γ가 없으면
직접 계산하지 않고 무엇이 부족한지 보고한다.

용도 → 실행기 대응
-----------------
| workflow          | 사용하는 실행기                  | 이유                       |
|-------------------|----------------------------------|----------------------------|
| ``surface_energy``| ``single_point_without_forces``  | relaxation 없음 → force 불필요 |
| ``wulff``         | 없음                             | γ property만 소비          |
| ``adsorption``    | ``single_point_without_forces`` + ``relaxation`` | clean slab 1회 + 배치마다 relaxation |
| ``energy_above_hull`` | ``single_point_without_forces`` 또는 ``relaxation`` | **``mpa`` method 전용** (hull이 PBE DFT) |
| ``relaxation``    | ``relaxation``                   | 범용                        |
| ``electrocatalysis`` | 없음                          | 저장된 E_ads를 물성으로 변환 |
"""

from arcas.workflows.adsorption_run import (
    AdsorptionConfigurationRecord,
    AdsorptionRunResult,
    CleanSlabReference,
    build_adsorption_rows,
    prepare_clean_slab_reference,
    run_adsorption,
    store_adsorption_results,
)
from arcas.workflows.electrocatalysis_run import run_electrocatalysis
from arcas.workflows.energy_above_hull_run import (
    EnergyAboveHullRunResult,
    run_energy_above_hull,
)
from arcas.workflows.neb_run import (
    NEBRunResult,
    plot_reaction_energy_diagram,
    regenerate_neb_outputs,
    run_neb,
)
from arcas.workflows.reaction_path_report import (
    export_report,
    plot_convergence,
    plot_diagram,
    plot_path,
)
from arcas.workflows.relaxation_run import RelaxationBatchResult, relax_structures
from arcas.workflows.surface_energy_run import (
    GammaSurface,
    SurfaceEnergyRunResult,
    build_surface_ranking_rows,
    enumerate_gamma_surfaces,
    run_surface_energy,
)
from arcas.workflows.tower_vasp import (
    collect_tower_vasp_single_point_results,
    create_energy_force_vasp_bundle,
    create_tower_vasp_single_point_bundle,
    export_energy_force_subset,
    run_energy_force_validation,
    run_tower_vasp_campaign,
)
from arcas.workflows.tower_vasp.neb import collect_neb, finalize_neb, prepare_neb
from arcas.workflows.wulff_run import (
    WulffRunResult,
    collect_facet_energies,
    run_wulff,
)

__all__ = [
    "AdsorptionConfigurationRecord",
    "AdsorptionRunResult",
    "CleanSlabReference",
    "EnergyAboveHullRunResult",
    "GammaSurface",
    "RelaxationBatchResult",
    "SurfaceEnergyRunResult",
    "WulffRunResult",
    "build_adsorption_rows",
    "build_surface_ranking_rows",
    "collect_facet_energies",
    "collect_tower_vasp_single_point_results",
    "enumerate_gamma_surfaces",
    "export_energy_force_subset",
    "prepare_clean_slab_reference",
    "create_energy_force_vasp_bundle",
    "create_tower_vasp_single_point_bundle",
    "relax_structures",
    "run_adsorption",
    "run_energy_above_hull",
    "run_electrocatalysis",
    "run_energy_force_validation",
    "run_tower_vasp_campaign",
    "run_surface_energy",
    "run_wulff",
    "store_adsorption_results",
]

__all__ += [
    "NEBRunResult",
    "run_neb",
    "regenerate_neb_outputs",
    "plot_reaction_energy_diagram",
]

__all__ += ["export_report", "plot_path", "plot_convergence", "plot_diagram"]

__all__ += ["prepare_neb", "collect_neb", "finalize_neb"]
