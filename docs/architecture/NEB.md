# 원자 보존 흡착 NEB

작성·갱신: 2026-10-29 (Asia/Seoul).

ARCAS NEB는 사용자가 설계한 동일 원자 집합의 IS/FS를 받아, 고정 cell에서 endpoint 확인 → IDPP → ordinary NEB → climbing-image NEB를 실행한다. 흡착종·금속·반응 이름에 따른 분기는 없다. 에너지는 선택한 calculator의 potential energy이며 자동 CHE·ZPE·엔트로피·용매·전위 보정은 없다.

이 문서는 [계산 실행 계층](CALCULATION_EXECUTION.md), [workflow 계층](WORKFLOWS.md), [계산 방법과 reference](CALCULATION_METHODS_AND_REFERENCES.md)의 기존 계약을 확장한다. 기존 single-point/relaxation 설정과 저장 schema는 변경하지 않는다.

## 1. 책임과 공개 API

| 위치 | 역할 |
|---|---|
| `calculations/execution.py::CalculationExecutor.neb` | 기존 SevenNet+D3 force batch·OOM 정책을 수치 엔진에 주입 |
| `calculations/neb/validation.py` | 원자 대응·cell·PBC·constraints·주기 경로 불변성 검사 |
| `calculations/neb/execution.py` | ASE NEB/MDMin 단계, image별 cache, snapshot과 checkpoint 반환 |
| `properties/reaction_path.py::analyze_reaction_path` | 배열에서 경로 높이·반응에너지·누적거리·peak 상태 분석 |
| `storage/neb_repository.py::NEBRunRepository` | run ID·lock·완결 band·checkpoint·trajectory 저장 |
| `workflows/neb_run.py::run_neb` | endpoint 정책, 실행 순서, provenance, 저장, plot 조율 |
| `workflows/neb_run.py::regenerate_neb_outputs` | 저장된 결과에서 모델 없이 파생 출력을 재생성 |

계산 엔진은 storage/workflows를 import하지 않고 callback으로 완결 snapshot을 전달한다. properties는 calculator·GPU·저장 위치를 모른다. workflow와 storage는 장벽 공식을 다시 작성하지 않는다.

`executor.neb()`는 `AtomicStructure` endpoint를 받는 메모리 API다. 파일을 자동 생성하지 않으며 필요할 때 `snapshot_callback`을 전달한다. 저장형 `run_neb()`는 `ase.Atoms | AtomicStructure`를 받고, 복사하여 정규화한 뒤 동일 수치 엔진을 사용한다. `NEBRunResult`에는 `numerical_result`, `summary`, `run_id`, `run_directory`, `output_paths`, `output_errors`가 있다.

## 2. 입력과 범용성의 경계

- IS/FS의 원자수·대응 원소·cell·PBC가 같아야 한다. 다른 원자수의 CHE 상태를 직접 연결하지 않는다.
- `atom_mapping[i] = j`는 IS 원자 `i`가 원본 FS 원자 `j`와 같다는 선언이다. 생략은 index identity이며 자동 화학적 mapping이 아니다.
- `custom_mask`는 IS 순서의 길이 N boolean 배열이다. `True` 원자만 이동한다. 모든 원자가 고정된 band는 거부한다.
- `FixAtoms`만 지원한다. 이미 존재하는 고정 조건과 선언한 mobility가 충돌하면 오류이며 제약을 조용히 삭제하지 않는다.
- substrate/adsorbate는 원소 조성으로 추론하지 않는다. ARCAS tag가 있으면 기존 `adsorbate_only` 등의 정책을 사용할 수 있고, 일반 구조는 `custom` 또는 `all`을 명시한다.
- `final_image_shifts`는 mapping 후 IS 순서 `(N,3)` 정수 배열이다. FS에 `shift @ cell`을 더하며 비주기 축에는 0만 허용한다.
- 기본 `periodic_policy: explicit`은 unwrapped 경로를 보존한다. 인접 이미지의 경로를 ASE의 MIC tangent가 다른 분기로 해석하면 중단한다. 더 촘촘하거나 더 적절한 seed를 사용자가 제공해야 한다.
- `initial_images`는 endpoint 포함 `n_images_total`개의 ASE `Atoms`다. 이미 IS 순서·unwrapped 좌표이어야 하며, mapping/shifts를 seed에 다시 적용하지 않는다. 양 끝점은 준비된 IS/FS와 일치해야 한다.
- 사용자 seed를 linear interpolation으로 덮지 않는다. seed에 IDPP를 적용하려면 `idpp_on_seed`를 명시적으로 켠다.

고정 cell·원자 보존·단일 모델 PES가 v1의 범위다. 전극 전위나 전하·스핀을 지정하여 그 상태의 에너지를 계산하는 기능은 없다. 비영 초기 전하/자기모멘트와 인식 가능한 전자상태 제어 요청은 거부한다. 원자 생성·삭제, grand-canonical PCET, variable-cell NEB, spin crossing, 자동 반응 발견, 자동 saddle 검증은 지원하지 않는다.

## 3. SevenNet-Omni OC20+D3 사용 예제

아래 예제는 **같은 method로 충분히 이완한 `initial.traj`와 `final.traj`가 존재한다는 전제**의 실행 예다. 고정 slab 원자는 입력 구조의 `FixAtoms`에 지정한다. 제약이 없으면 예제의 모든 원자가 이동하므로 frozen slab 용도에서는 반드시 입력 고정 조건을 준비해야 한다.

```python
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read

from arcas.calculations.calculation_config import CalculationConfig
from arcas.calculations.execution import CalculationExecutor
from arcas.calculations.neb.configuration import NEBConfig
from arcas.properties.property_config import ReactionPathConfig
from arcas.workflows.neb_run import run_neb

initial = read("initial.traj")
final = read("final.traj")
mobile_mask = np.ones(len(initial), dtype=bool)
for constraint in initial.constraints:
    if not isinstance(constraint, FixAtoms):
        raise ValueError("This example supports only FixAtoms")
    mobile_mask[constraint.get_indices()] = False

execution = CalculationConfig.from_yaml()
neb = NEBConfig.from_yaml()
analysis = ReactionPathConfig.from_yaml()
options = dict(
    neb_config=neb,
    analysis_config=analysis,
    output_dir=Path("results/neb-example"),
    case_id="path-001",
    mobility="custom",
    custom_mask=mobile_mask,
    endpoint_policy="require_converged",
)
with CalculationExecutor("oc20-d3", config=execution) as executor:
    result = run_neb(initial, final, executor=executor, **options)

print(result.run_directory)
print(result.numerical_result.metadata_dict())
print(None if result.summary is None else result.summary.to_dict())
print(result.output_errors)
```

`CalculationExecutor`가 기존 registry에서 `oc20-d3`를 선택한다. NEB가 별도의 SevenNet/D3를 생성하거나 parameter를 바꾸지 않는다. 기존 execution YAML의 CUDA 장치·FlashTP·정확한 GPU profile이 실행 환경과 맞아야 한다. 현재 GPU와 맞지 않는 profile을 대신 쓰거나 CPU로 조용히 전환하지 않는다. 모델과 선택 의존성이 설치되어 있어야 하며, 위 예제 자체를 실제 GPU로 검증했다는 뜻은 아니다.

FS 원자 순서가 다르면 `options["atom_mapping"]`에 명시적인 permutation을 넣는다. `options["initial_images"]`에 seed를 줄 수도 있다. 같은 원소끼리라도 서로 다른 원자 identity를 자동으로 정렬하지 않는다.

## 4. Endpoint 정책과 단계 설정

기본 `endpoint_policy="require_converged"`는 같은 calculator와 mobility로 두 endpoint의 raw force를 검사한다. 이동 원자 fmax가 기준을 넘으면 **NEB를 시작하지 않고** endpoint 미수렴 상태를 반환한다. 자동 relaxation은 없다. 사용자는 기존 relaxation API를 따로 실행하거나, 저장형 workflow 호출에서 `endpoint_policy="relax"`를 명시할 수 있다.

명시적 relaxation은 기존 BFGS 설정과 repository를 사용한다. 그 수렴 기준은 NEB endpoint 기준보다 느슨할 수 없다. endpoint 변경 후 기존 seed가 맞지 않으면 자동 보간하지 않고 중단한다.

기본 `configs/calculations/neb.yaml`의 시작 profile:

| 항목 | 값 |
|---|---|
| 전체 이미지 | 10개 = IS·FS + 내부 8개 |
| tangent / spring | `improvedtangent` / 0.1 eV/Å² |
| endpoint 확인 | fmax 0.03 eV/Å |
| relaxation | BFGS, fmax 0.03 eV/Å, 최대 500 steps |
| IDPP | MDMin, fmax 0.1, 최대 500 steps |
| ordinary NEB | MDMin, fmax 0.03 eV/Å, 최대 500 steps, dt 0.05 |
| CI | MDMin, fmax 0.03 eV/Å, 최대 500 steps, dt 0.05 |

relaxation 기본값은 `configs/calculations/execution.yaml`에서 소유한다.
VASP native workflow도 `configs/workflows/tower_vasp/neb.yaml`에서 endpoint relaxation·NEB·CI를 각각 0.03 eV/Å와 500 steps로 설정한다.
IDPP는 실제 PES가 아닌 보간용 인공 objective이므로 물리 힘 기준과 구별하여 기존 설정을 유지한다.

이는 모든 화학 반응에서 검증된 최적 설정이 아니라 시작 profile이다. physical stage의 fmax는 CI를 포함하여 optimizer에 전달된 이동 원자 NEB force의 최댓값이다. 고정 원자의 raw force는 보존하지만 수렴 잔차에 포함하지 않는다. IDPP의 인공 objective와 gradient는 물리 에너지·물리 힘과 별도로 기록한다. MDMin의 `dt`는 물리 MD 시간이 아니다.

기본 흐름은 ordinary NEB → CI이다. `continue_on_step_limit`은 physical stage가 step limit에 도달했을 때 다음 설정 단계로 갈지를 정한다. 최종 수렴은 마지막 설정 stage의 실제 힘 기준 충족 여부로 판정하며, 앞 단계가 단순히 종료되었다고 수렴으로 처리하지 않는다.

2026-10-29 기본 protocol은 `fixed-cell-idpp-mdmin-cineb-v3`, relaxation protocol은 `fixed-cell-bfgs-v2`이다. 현재 CI stage ID는 `climbing`이며, 기본값·stage 선택·retry 횟수를 Python 상수로 중복 정의하지 않는다. 설정 변경 자체가 기존 결과와의 수치 동등성이나 속도 향상을 보장하지 않는다.

실행 엔진은 YAML의 stage 목록을 따른다. 과거 configuration fixture와 checkpoint는 당시 설정을 읽기 위한 기록으로 보존한다. 설정·protocol을 변경한 결과를 과거 checkpoint의 exact `continue`로 혼합하지 않는다. 변경된 설정에서 이어 계산할 때는 새 calculation의 `warm_start`를 사용하고, 이전 run과 결과는 보존한다.

## 5. 매 step 이력 저장과 산출물

저장 간격은 YAML에서 변경하며 기본값은 매 step이다.

```yaml
trajectory_interval_steps: 1
checkpoint_interval_steps: 10
```

두 값은 bool을 제외한 1 이상의 정수다. 이력 간격을 5로 바꾸면 각 stage의 완료 step 5, 10, …에서 전체 band를 저장한다. 초기·단계 종료·최종 band는 간격과 무관하게 보존한다. 체크포인트는 별도의 주기를 사용하며, checkpoint 전용 band가 trajectory 간격을 임의로 촘촘하게 만들지 않는다. step은 완료된 optimizer step이며 calculator 호출 횟수가 아니다.

```text
<output_dir>/
  registry.yaml
  locks/
  endpoint_runs/                      # 명시적 endpoint relaxation 때 사용
  runs/<run_id>/
    run_identity.yaml
    input_manifest.yaml
    inputs/structures.json
    inputs/manifest.yaml
    events/
    bands/part-*.parquet
    commits/band-*.yaml
    checkpoints/generation-*/
    result.yaml
    output_status.yaml
    final_band.traj
    trajectories/<stage_id>.traj
    path_profile.csv
    plots/energy_profile.png
    plots/energy_profile.svg
    plots/convergence.png
    plots/convergence.svg
```

- **기준 원본:** commit이 가리키는 완결 band와 checkpoint, 결과 summary다. 중간에 남은 불완전 파일은 완료 결과로 사용하지 않는다.
- `final_band.traj`: 마지막 물리 평가 band의 IS→내부 이미지→FS. 마지막 band가 미수렴일 수도 있으므로 `result.yaml`의 수렴 상태를 확인한다.
- `trajectories/<stage_id>.traj`: 저장 간격에 해당하는 band들을 step→image 순서로 기록한다. 각 frame에 stage·step·image 번호와 이동/고정 조건을 담는다.
- physical trajectory에는 계산된 energy와 constraint 적용 전 raw force가 들어 있다. 이를 읽을 때 모델을 다시 실행하지 않는다. ASE `get_forces()`는 기본적으로 constraint를 적용하므로 **저장 raw force를 읽으려면 `get_forces(apply_constraint=False)`**를 사용한다.
- IDPP trajectory에는 인공 값을 물리 calculator energy/force로 위장해 넣지 않는다.
- `.traj`, CSV, PNG, SVG는 파생 출력이다. 이 파일을 편집해도 재시작 상태나 기준 원본을 수정한 것이 아니다.

`configs/properties/reaction_path.yaml`의 `plot.enabled`, `plot.formats`, 크기·색·선·폰트 설정으로 그림을 제어한다. 기본은 PNG와 SVG 둘 다 자동 저장이다. plotting 의존성이 없으면 비싼 계산 전에 중단한다. 수치 결과 저장 후 그림 생성만 실패하면 `output_status.yaml`과 `output_errors`에 남기며 numerical convergence를 바꾸거나 NEB를 재계산하지 않는다.

## 6. 결과 해석과 유효성

에너지 산술의 유일한 구현은 `properties/reaction_path.py`다.

```text
Emax = max(E[0], ..., E[N-1])          # 양 endpoint 포함
forward_path_height = Emax - E[0]
reverse_path_height = Emax - E[N-1]
reaction_energy = E[N-1] - E[0]
forward_path_height - reverse_path_height = reaction_energy
```

경로 좌표는 이동 원자들의 인접 image 좌표 차이에 대한 Frobenius norm을 누적한 길이(Å)다. 입력의 unwrapped 경로를 그대로 사용하며 plot에서만 MIC를 다시 적용하거나 mass weighting하지 않는다.

`ReactionPathSummary`는 원래 에너지·상대 에너지·경로 좌표, 정·역 높이·반응에너지, 정확한 첫 argmax와 허용오차 내 동률 이미지들을 보존한다. 동률 tolerance는 상태 판정에만 사용하며 작은 양의 장벽을 0으로 자르지 않는다. endpoint가 실제 최대라면 관측된 한 방향 경로 높이가 0일 수 있지만, 이는 검증된 무장벽 반응이라는 뜻이 아니다.

| 출력 구분 | 의미 |
|---|---|
| `observed` | 마지막 유한 band의 진단값. 미수렴 band도 포함할 수 있음 |
| `nominal` | 실행 완료 + 수치 수렴 + endpoint 검사 통과 상태의 저장 image 기준 값 |
| `validated` | 별도 saddle·연결성 검증 결과. v1에서는 `null` |
| `execution_status` | 실행 정상 종료·실패·중단 |
| `numerical_status` | 수렴·미수렴·입력/평가 오류 또는 미평가 |
| `endpoint_status` | endpoint 검사 통과·미수렴·미평가 |
| `internal_maximum_status` | 내부 최대점 resolved / tied / no_internal_maximum_resolved |
| `reaction_identity_status`, `saddle_validation_status` | 기본 `not_checked` |

`result.summary`는 수치 수렴을 보장하지 않는다. screening에는 `result.yaml`의 상태와 `nominal`을 함께 사용한다. 결측·NaN 에너지는 0으로 대체하지 않는다. 반응 metadata를 주어도 엔진이 반응의 성공이나 saddle을 자동 판정하지 않는다. 기본 plot은 최대점을 **Path maximum**으로 표시한다.

## 7. 계산 없이 출력 재생성

```python
from arcas.workflows.neb_run import regenerate_neb_outputs

paths, errors = regenerate_neb_outputs(result.run_directory)
```

이 함수에는 executor가 없으며 원래 저장된 분석 설정을 복원한다. `analysis_config=ReactionPathConfig.from_yaml("my_plot.yaml")`로 표시 설정을 바꿀 수 있다. 재생성은 저장된 summary를 사용하므로 새 peak tolerance로 물리 분석을 다시 수행하거나 기존 수치 summary를 바꾸는 동작은 아니다.

## 8. 중단 후 재개와 warm start

일반 trajectory만으로 MDMin을 정확히 재개할 수 없다. checkpoint에는 동일 generation의 좌표·속도·dt·stage·step·global counter·물리 서명 등이 함께 들어간다. 매 step trajectory를 남겨도 그 step의 checkpoint가 없으면 마지막 완결 checkpoint에서 재개하며 일부 구간을 다시 계산할 수 있다.

```python
with CalculationExecutor("oc20-d3", config=execution) as executor:
    resumed = run_neb(
        initial, final, executor=executor, **options,
        resume_from=result.run_directory,
        restart_mode="continue",
    )
```

`continue`는 ARCAS source hash와 ASE/SevenNet/PyTorch/D3/NumPy 버전, backend 종류·장치·FlashTP 설정도 확인한다. 복원 band의 physical energy/raw force를 다시 평가해 YAML 허용오차 안에 들어오는지 검사한 뒤 optimizer를 진행한다. 라이브러리나 코드가 바뀌면 새 warm start를 사용한다. 저장 주기나 batch 크기 변경은 물리 서명에서 분리하되 복원 band의 재평가 일치를 요구한다.

`continue`에는 원래 endpoints·mapping·mask·seed 정책·method/model·수치 protocol의 동일성이 필요하다. 남은 stage budget만 사용하며 완료된 step 수를 초기화하지 않는다. 동일 calculation의 새 run 번호를 할당하여 이전 시도를 덮어쓰지 않는다. run directory에서 checkpoint를 선택하면 최신 완결 generation을 검증하며, 손상이 있으면 정상 이전 generation을 선택하고 이유를 기록한다. 특정 checkpoint의 `commit.yaml`을 직접 지정하면 해당 generation을 엄격히 검사한다.

```python
warm_options = {**options, "case_id": "path-001-warm"}
with CalculationExecutor("oc20-d3", config=execution) as executor:
    warm = run_neb(
        initial, final, executor=executor, **warm_options,
        resume_from=result.run_directory,
        restart_mode="warm_start",
    )
```

`warm_start`는 checkpoint 좌표를 새 seed로 사용할 뿐 optimizer 상태를 이어받지 않는다. 새로운 case ID를 사용하고 source의 준비된 endpoints와 일치하는 입력을 제공한다. 이미 이완된 endpoint가 원본과 달라진 경우 그 prepared endpoints를 명시적으로 읽어 사용해야 한다. `initial_images`를 동시에 주거나 warm start에서 `endpoint_policy="relax"`를 요청하지 않는다. 이미지 수를 바꾸려면 별도로 resample한 seed를 사용하여 새 실행을 설계한다.

## 9. 검증 범위와 운영 제한

가벼운 CPU analytic tests로 입력 불변성·명시 mapping·PBC·force cache·CI 잔차·정역 에너지 항등식·MDMin checkpoint 복원·저장 round-trip·PNG/SVG 생성·모델 없는 재생성 등을 검사한다. 이 테스트는 실제 ARCAS 함수를 호출하며 생산 코드를 시험 파일에 복제하지 않는다. 계층 검사는 기존 `tests/unit/structures/test_layering.py`를 유지한다.

**실제 SevenNet 모델을 이용한 GPU NEB의 속도·수렴·화학적 정확도는 이 구현 단계에서 검증했다고 주장하지 않는다.** 실제 모델 검사는 별도 opt-in integration과 소규모 pilot의 대상이다. CPU analytic 경로의 재현성이 모든 GPU·library 환경에서 bitwise 동일성을 보증하지 않는다. ASE 실행 계약의 검증 기준은 3.27.0이며, 지원 여부는 현재 엔진의 호환성 검사를 따른다.

NEB는 기존 force-batch profile로 한 band의 image들을 평가한다. 이 profile을 독립 band 동시 실행 수로 해석하지 않는다. 여러 band가 같은 mutable backend를 thread로 공유하지 않으며, 대규모 scheduler는 프로젝트 계층에서 관리한다.


## 10. 자유에너지 상태도에서 TS를 곡선으로 표시하기

실제 NEB image의 energy profile과, 선택한 중간 상태·TS 높이를 배열한 반응 상태도는 다른 그림이다. `energy_profile.png/svg`는 계산된 이미지 점을 그대로 보여 준다. 상태도에는 다음 별도 helper를 사용한다.

```python
from arcas.properties.property_config import ReactionPathConfig
from arcas.workflows.neb_run import plot_reaction_energy_diagram

# 그림 API 설명용 임의 숫자이며 특정 재료의 계산값이 아니다.
# 실사용에서는 모든 상태와 TS를 같은 에너지 기준·전위·보정 수준으로 준비한다.
paths = plot_reaction_energy_diagram(
    state_energies_eV=[0.0, 0.4, -0.2],
    transition_state_energies_eV=[0.8, None],
    state_labels=["IS", "Intermediate", "FS"],
    output_prefix="plots/reaction_energy_diagram",
    config=ReactionPathConfig.from_yaml(),
    title="Illustrative reaction energy diagram",
    energy_label="Relative energy (eV)",
)
```

`transition_state_energies_eV`는 **각 구간의 국소 활성화 장벽이 아니라 전체 그림의 공통 기준에 대한 TS 높이**다. N개 상태에 N−1개 TS 높이 또는 `None`을 전달한다. 명시한 TS는 인접한 두 상태보다 낮을 수 없으며, 잘못된 값을 임의로 높여 그리지 않는다. `None` 구간은 TS를 모른다는 뜻이며, 상태 사이를 직선으로 연결할 뿐 0 장벽으로 기록하지 않는다.

TS를 준 구간은 가운데 꼭짓점을 공유하는 두 이차함수 가지로 그려 IS·FS·TS 높이를 정확히 유지한다. 위로 솟는 매끄러운 장벽 모양은 **도식적 연결**이며, 곡률·가로 폭·중간의 모든 점을 계산된 PES나 반응 속도로 해석하지 않는다. 기존 NEB 표본의 수치나 경로는 바꾸지 않는다.

표시 설정은 `configs/properties/reaction_path.yaml`의 `plot` 아래에 있다.

```yaml
diagram_plateau_width: 0.35
diagram_curve_points: 81
diagram_line_style: '--'
diagram_vertical_margin: 0.18
```

CHE로 일관되게 보정한 자유에너지를 입력할 때는 `energy_label="Relative free energy (eV)"`처럼 실제 근거에 맞춘 축 이름을 지정한다. CHE 상태 높이에 무용매 NEB potential-energy offset을 더한 혼합 그림이라면 `energy_label="CHE level + NEB potential-energy offset (eV)"`처럼 혼합 근사임을 표시하고, 전위 의존성·엔트로피·용매 보정의 적용 범위를 별도로 밝힌다. 이 helper는 CHE 상태나 전위 보정, TS 자유에너지를 계산하지 않는다. 포물선 모양만으로 미검증 경로 최대점이 검증된 TS가 되는 것도 아니다.


## 11. neb_run의 두 계층 geometry retry (2026-10-29)

사용자는 수치 설정과 geometry 재시도 횟수를 각각 입력한다. 수치의 단일 소유자는 기존
NEBConfig.stages와 executor.config.relaxation이다. 일반 NEB만 쓸 때는 ordinary stage만
두고, CI를 쓸 때는 climbing stage를 포함한다. 각 stage의 fmax_eV_A, max_steps, dt,
maxstep_A를 YAML 또는 immutable config에서 조절한다. workflow가 숨은 CI나 별도 힘
문턱을 추가하지 않는다. native Tower VASP의 별도 DAG에는 이 Python callback retry를
자동 이식하지 않는다.

workflow 기본 파일 configs/workflows/neb.yaml은 다음과 같다.

~~~yaml
schema_version: 1
is_fs_retries: 0
fs_retries: 0
~~~

두 값은 **최초 시도를 제외한 추가 횟수**이며, bool을 제외한 0 이상 정수다.
run_neb(..., retry_config={"is_fs_retries": 1, "fs_retries": 2}) 또는
retry_config="/path/to/workflow.yaml"로 지정한다. 0/0이면 기존 단일 NEB 실행을
그대로 사용하며 생성기를 호출하거나 retry journal을 만들지 않는다.

1/2이면 기존 IS·FS → 같은 IS/새 FS → 같은 IS/새 FS → 새 IS/새 FS → 같은 새 IS/새 FS
→ 같은 새 IS/새 FS로 최대 6조합을 시도한다. 첫 수렴 결과에서 종료하므로 항상 6개를
계산하는 것은 아니다. 모든 후보 중 최저 장벽을 고르는 기능이 아니다.

생성기는 다음 keyword 계약을 따른다. 회차 index는 0부터 시작한다.

~~~python
def build_is(*, is_fs_attempt, previous_initial):
    # 이전 IS의 복사와 회차로 새로운 IS를 만든다.
    # 반환형: ase.Atoms 또는 AtomicStructure
    ...

def build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final):
    # initial은 이 바깥 시도에서 검사를 통과한 prepared IS의 복사다.
    # endpoint_policy="relax"일 때는 실제 relaxation 결과이며, 기본 정책은 힘 확인만 한다.
    # 이 IS에 종속된 새 FS를 반환한다.
    ...
~~~

FS만 바꾸는 동안 통과한 IS를 다시 relaxation하지 않는다. IS 수렴 실패면 FS 반복을
건너뛰고 다음 IS·FS 시도로 이동한다. FS 또는 마지막 configured NEB/CI 단계의 수치
미수렴이면 다음 FS 후보를 사용하며, FS 횟수가 소진되면 IS·FS를 모두 바꾼다.
최초 시도에는 사용자가 준 endpoint를 사용한다. 새 geometry에는 이전 band/seed를
조용히 재사용하지 않는다. 생성기는 모델 평가나 숨은 relaxation을 하지 않고 회차와
입력에 대해 결정적이어야 한다. 생성 seed와 설정은 reaction_metadata에 기록한다.

중복 IS 또는 같은 IS–FS 후보는 journal에 duplicate_initial / duplicate_final로 남기고
다시 계산하지 않는다. 후보 수 상한을 늘려 추가 검색하지 않는다. mapping/cell/고정층
계약 오류, calculator·저장 오류를 geometry 미수렴으로 바꿔 재시도하지 않는다.

반환형은 기존 NEBRunResult를 유지한다. 선택된 실제 결과의 기존 필드 외에 attempts에는
각 시도의 회차·상태·실패 이유·결과 위치가 있고 retry_state_path는 latest journal을
가리킨다. endpoint만 실패한 경우 summary는 None이고 실제 band 결과가 있는 것처럼
만들지 않는다. 실패 장벽을 0으로 채우지 않는다.

retries/<case SHA256>/ 아래에 모든 상태 generation과 입력 구조를 hash와 함께 보존한다.
resume_from=result.retry_state_path로 동일 case를 명시적으로 재개한다. 입력·설정·모델·
source·생성기 코드가 달라지면 거부한다. 완료/소진 journal은 모델을 재호출하지 않고
저장 결과를 반환한다. 같은 band의 중단은 기존 checkpoint와 남은 stage budget으로만
이어가며 geometry retry 횟수를 초기화하지 않는다.

기존 endpoint BFGS에는 정확한 optimizer checkpoint가 없으므로 그 계산 도중 중단되어
소비 예산이 불명확한 journal은 자동 재실행하지 않는다. 임의로 새 max_steps를 주어
예산을 초기화하는 대신 명시적으로 진단해야 한다. output error는 수치 미수렴과
분리되며 그림 실패 때문에 새 geometry를 계산하지 않는다.

## 12. 주기적 고정 좌표와 native 출력

VASP native 고정 좌표 판정은 원자 대응과 cell·PBC가 같은지 먼저 확인한 뒤, 고정 원자의 변위에 ASE MIC를 적용한다. 주기 방향의 분수좌표 0과 1은 같은 위치로 인정하지만 기존 위치 허용오차는 늘리지 않는다. 실제 고정층 이동, 비주기축 이동, cell 변경, 원자 대응 오류는 계속 거부한다. cell 근거가 없는 native 출력은 MIC로 구제하지 않는다.

허용된 주기적 별칭은 계산 입력의 고정 좌표로 정규화한다. 이동 원자의 unwrapped 경로와 tangent 분기 검사는 유지하며, raw native 좌표·에너지·힘·원본 해시는 보존한다. 일반 NEB 입력 정규화도 고정 원자에 같은 원칙을 적용하고 raw/MIC 변위·격자 보정 내역을 metadata에 남긴다.

retry journal에는 최초 원본 IS/FS와 각 생성 후보의 raw 좌표, 정규화 좌표 reference, 생성 metadata를 함께 기록한다. 동일 회차의 중단·재개 기록이 여러 행이어도 새 geometry 시도 예산으로 세지 않는다.


## 13. 메모리 입력과 실행 출처

run_neb()는 파일 경로가 아니라 ase.Atoms 또는 AtomicStructure를 받는다.
따라서 패키지가 작성하는 paths.input_mode는 memory이며,
paths.source_inputs.initial과 final은 null이다. 알 수 없는 원본 파일 경로를
현재 작업 디렉터리나 생성 파일 경로로 대신 기록하지 않는다. 이유는 source_reason에
남기며, 호출자가 제공한 원본 metadata는 별도로 보존한다.

단일 run의 input_manifest.yaml과 result.yaml에는 다음 출처를 함께 기록한다.

- environment.versions: 패키지와 계산 관련 라이브러리 버전.
- environment.arcas_source_sha256: 실제 적용한 ARCAS 소스의 해시.
- environment.git: commit, worktree_clean, repository, unavailable_reason.
  Git을 읽을 수 없으면 commit을 만들어 넣지 않고 null과 실패 이유를 남긴다.
  수정된 working tree에서는 commit만으로 현재 코드를 완전히 식별할 수 없으므로
  clean 여부와 소스 해시를 함께 확인한다.
- neb_config, analysis_config와 기존 executor provenance: 실제 적용한 설정값과
  calculator·모델·수치 실행 조건.
- paths.saved_inputs: 실제 저장한 inputs/structures.json과 inputs/manifest.yaml의
  절대 경로. paths.outputs에는 run 디렉터리, 결과 YAML, 출력 상태 YAML의 절대 경로.

retry journal도 최상위 environment와 paths를 보존한다. 여기의 saved_inputs는
최초 IS·FS의 실제 저장 JSON 경로인 original_initial과 original_final이며,
outputs는 retry 디렉터리와 latest 상태 파일이다. 원본 파일의 출처와 패키지가
재현을 위해 저장한 입력 파일의 경로는 서로 다른 개념이다.

NEB band를 만들기 전에 endpoint에서 실패한 결과에도 공용 패키지 함수가 출처를
기록한다. 이 경우 수치 결과의 provenance에는 환경·경로와 실제 NEB·executor·retry
설정이 남는다. 실제 band run이 없는 결과를 성공한 NEB 경로로 표시하지 않는다.

재개 호환성을 비교하는 request.environment에서는 Git 상태만 제외한다. 결과 저장이나
문서 수정으로 working tree 상태가 달라졌다는 이유만으로 같은 계산을 거부하지 않기
위해서다. 최초의 전체 Git 증거는 journal의 environment에 그대로 남기며, 실제 소스
해시·설정·입력·모델 조건의 호환성 검사는 유지한다. 완료된 journal을 복원할 때 현재의
Git 상태로 원래 출처를 덮어쓰거나 계산을 다시 실행하지 않는다.

이 경로 schema는 generic run_neb()와 해당 Python retry journal의 계약이다.
Native Tower VASP는 자체 campaign source snapshot·입력 commit·출력 provenance를
사용하며, 두 저장 형식을 같은 문서로 간주하지 않는다.
