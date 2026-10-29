# 계산 실행 계층

ARCAS의 가장 기본적인 계산 실행기는 다음 세 가지다.

```text
single_point_without_forces  energy만 계산
single_point_with_forces     energy와 모든 원자의 raw force 계산
relaxation                   원자 위치만 ASE BFGS로 relaxation
```

Wulff construction이나 gamma처럼 force가 필요 없는 작업은
`single_point_without_forces`를 사용한다. 구조 최적화나 force 분석이 필요한 경우에만 force가 있는
경로를 사용한다. 전체 task 이름은 `calculation_id`와 저장 metadata에도 그대로 기록한다.

## 1. 가장 짧은 사용법

```python
from arcas.calculations import CalculationExecutor

# 기본 YAML은 CUDA + RTX 6000 Ada profile을 사용한다.
executor = CalculationExecutor("oc20")

energy_results = executor.single_point_without_forces(
    [bulk, slab],
    purpose=["bulk_reference", "gamma"],
    case_ids=["bulk", "gamma"],
    run_numbers=[1, 1],
)

force_results = executor.single_point_with_forces(
    [adsorbate_slab],
    purpose="adsorption",
    mobility="adsorbate_only",
    case_ids="OH-s01",
    run_numbers=1,
)

relaxed = executor.relaxation(
    adsorbate_slab,
    purpose="adsorption",
    mobility="adsorbate_only",
    case_id="OH-s01",
    run_number=1,
)

executor.close()
```

`with CalculationExecutor(...) as executor:` 형태를 사용하면 block을 나갈 때 model 참조를
명시적으로 해제한다.

`purpose`는 `bulk_reference`, `gamma`, `adsorption` 중 하나를 명시한다. Wulff는 별도 계산
purpose가 아니라 `gamma` 결과를 사용하는 후속 분석이다.

## 2. 설정은 한 번만 읽는다

`configs/calculations/execution.yaml`은 다음을 관리한다.

- CPU/CUDA와 FlashTP 사용 여부
- CPU 기능 시험용 batch 크기
- OOM batch 축소 규칙
- 세 task의 protocol ID
- BFGS `fmax`, `max_steps`, `maxstep`, `alpha`
- trajectory 저장 간격과 기본 mobility

Python에서는 실행 시작 시 `CalculationConfig.from_yaml()`을 한 번 호출하고 같은 immutable 객체를
모든 계산에 전달한다. 함수마다 YAML을 다시 읽지 않는다.

## 3. 계산 방법과 calculator

사용자는 `method_id`만 선택한다. `CalculationMethodRegistry`가 모델 artifact, modal,
D3 조건과 adsorbate reference set을 결정한다.

```text
oc20      SevenNet omni / oc20 modal / FlashTP
oc20-d3   위 SevenNet energy·force + TorchDFTD3Calculator RPBE-D3(BJ)
mpa       SevenNet omni / mpa  modal          ← bulk energy-above-hull 전용
```

`mpa`의 modal이 `mpa`인 이유는 hull reference가 PBE(+U) DFT라서다. 자세한 것은
`CALCULATION_METHODS_AND_REFERENCES.md` §1.

모델은 `resources/artifacts.yaml`의 `sevennet_omni` 항목으로 찾는다. 결과에는 model artifact ID와
manifest SHA-256을 기록한다. CUDA를 요청했는데 사용할 수 없으면 CPU로 바꾸지 않고 오류를 낸다.
입력 구조의 cell과 x/y/z PBC는 계산 실행기가 바꾸지 않고 calculator에 그대로 전달한다.

## 4. force 없는 경로

`single_point_without_forces`는 legacy gamma production의 빠른 경로를 보존한다.

1. ASE 구조를 SevenNet graph로 변환한다.
2. atom 수 lookup table로 batch를 나눈다.
3. model의 `force_output` module을 제거한다.
4. `torch.no_grad()`에서 batched forward한다.
5. `oc20-d3`이면 torch-dftd의 energy-only `batch_calculate(properties=["energy"])`를
   SevenNet과 같은 batch 크기로 나누어 더한다. torch-dftd는 전달된 구조 목록을 내부에서
   다시 나누지 않으므로, 이 외부 분할이 있어야 OOM retry에서 batch를 낮추는 효과가 D3에도
   적용된다.

정상 실행 중에는 `gc.collect()`를 호출하지 않는다. CUDA OOM이 발생한 경우에만 Python cycle과 CUDA
cache를 정리하고 같은 bucket의 batch를 설정된 배수만큼 낮춰 재시도한다. 결과에는 lookup의 요청
batch와 실제 성공 batch를 모두 저장하므로, 실증 후 YAML 값을 수정할 근거가 남는다.

## 5. force가 있는 rolling batch

`single_point_with_forces`는 legacy 계획의 초기값을 실제 batched forward에 사용한다.

| 원자 수 | 초기 active batch |
|---:|---:|
| 1–59 | 64 |
| 60–119 | 32 |
| 120–199 | 12 |
| 200 이상 | 4 |

이 값은 RTX 6000 Ada 48 GB 기준의 `initial_unvalidated` 값이다. force는 energy의 gradient로 만들어야
하므로 이 경로에는 `torch.no_grad()`를 사용하지 않는다. 모델 학습은 하지 않지만 SevenNet
`force_output` 내부 autograd는 켜 둔다.

`oc20-d3`는 같은 구조 묶음에 TorchDFTD3Calculator의 batched energy/force를 계산하여 SevenNet 값에
더한다.

## 6. mobility와 raw force

tag와 mobility는 별개다.

```text
tag=0  내부 slab 원자
tag=1  surface 원자
tag=2  adsorbate 원자
```

지원 mobility 정책:

- `none`
- `adsorbate_only`
- `surface_only`
- `surface_and_adsorbate`
- `all`
- `custom`

force 결과는 mobility와 관계없이 모든 원자의 constraint 적용 전 raw force를 저장한다. mobility mask는
별도 bool 배열로 저장한다. relaxation 수렴 판정에만 mask가 True인 원자의 force를 사용한다.

## 7. relaxation

현재 relaxation은 legacy와 동일한 ASE BFGS이며 cell은 고정한다. 원자 위치만 움직인다.

- 기본 `fmax`: 0.03 eV/Å
- 기본 `max_steps`: 100
- BFGS `maxstep`: 0.2 Å
- BFGS `alpha`: 70.0 eV/Å²
- 기본 trajectory 간격: 매 step

초기 frame은 `step=0`으로 저장한다. 설정 간격에 해당하는 frame과 마지막 frame을 저장하며, 각
frame은 positions, cell, energy와 모든 원자의 raw force를 가진다. `max_steps`에 도달했는데 움직이는
원자의 `fmax`가 기준보다 크면 실패로 숨기지 않고 `status=unconverged`로 반환한다.

## 8. batch profile을 해석하는 규칙

lookup은 `assets/lookups/execution_batch_profiles.yaml`에 있다. 다음 값이 모두 맞아야 자동 선택한다.

- GPU profile
- model artifact
- modal
- FlashTP on/off
- method (`oc20` / `oc20-d3` / `mpa`)
- task 전체 이름
- relaxation scheduler에서는 MPS on/off

비슷한 다른 profile을 조용히 대신 사용하지 않는다. RTX 6000 Ada의 명목 VRAM 48 GB와 legacy
calibration 환경 보고값 50,962 MB를 YAML에 함께 기록했다.

중요하게도 lookup의 값은 모두 같은 뜻이 아니다.

```text
without forces  batch_size          한 model forward의 구조 수
with forces     active_batch_size   한 force forward의 구조 수
relaxation      workers_per_gpu     GPU당 독립 ASE worker 수
```

따라서 relaxation의 `workers_per_gpu`를 단일 BFGS의 model batch로 사용하지 않는다. 상위 campaign
scheduler가 `executor.recommended_parallelism(...)`으로 조회한다.

## 9. ID와 저장

Calculation ID 형식:

```text
{structure_id}__{full_task_name}__{case_id}__{method_id}__{protocol_id}
```

Run ID는 중앙 campaign registry가 할당한 번호를 붙인다.

```text
{calculation_id}__r01
```

메모리 시험에서는 `run_number=None`이 허용되지만 Parquet 저장에는 run ID가 필수다.

```python
from arcas.storage import CalculationRunRepository

repository = CalculationRunRepository("/path/to/run-data", create=True)
repository.write_batch(
    "shard0001",
    [*energy_results, relaxed],
    method=executor.method,
    config=executor.config,
)
```

repository는 개별 run마다 디렉터리를 만들지 않는다.

```text
run-data/
├── calculations/part-shard0001.parquet
└── trajectories/part-shard0001.parquet
```

Calculation part에는 최종 energy, raw force, mobility mask, 상태, method/model/profile provenance가
들어간다. Relaxation frame은 별도 trajectory part에 저장한다. 기존 part나 run ID를 덮어쓰지 않는다.

## 10. 현재 검증 범위

CPU fake calculator 단위 테스트로 다음 계약을 검증한다.

- 입력 순서 보존
- OOM batch 축소와 실제 batch 기록
- raw force와 mobility mask 분리
- 고정 원자 불변 및 움직이는 원자만의 수렴 판정
- step 0부터 마지막까지 trajectory 저장
- `unconverged` 상태
- Parquet force/mask/trajectory round trip과 최종 구조 복원

실제 SevenNet/FlashTP/TorchDFTD3 GPU 수치와 RTX 6000 Ada 초기 force batch의 OOM 여부는 별도 GPU
실증 단계에서 확인해야 한다.

## NEB 확장 (2026-10-24)

`CalculationExecutor.neb()`는 기존 `single_point_with_forces()` batch/backend를 재사용하고,
고정 cell NEB 수치 알고리즘은 `calculations/neb/`에 위임합니다. 저장은 callback으로 분리하며
기존 세 기본 task의 YAML·결과 schema를 변경하지 않습니다. 상세 API와 검증 범위는
[NEB](NEB.md)에 정리했습니다.


## Backend 중립 band/IDPP 경계 (2026-10-27)

`calculations.neb.configuration.BandConfig`는 이미지 수, cell/좌표/겹침/PBC tolerance와
periodic policy만 소유한다. `validation.prepare_band`는 원본 IS/FS를 바꾸지 않고 동일 원자 대응,
UID, cell/PBC, 고정 원자와 명시적 주기 image shift를 검증해 독립 band를 반환한다.
seed가 있으면 DFT endpoint와 일치해야 한다. 양 끝만 조용히 교체하거나 자동 morphing하지 않는다.

`IDPPConfig`는 tangent method, spring, fmax, 최대 step, MDMin dt/maxstep, MIC를 명시적으로 받는다.
`execution.idpp_band`는 같은 목표 거리의 ASE IDPP band를 만들고, `relax_idpp`는 복사한 band를
최적화해 `(images, record)`를 반환한다. record의 `converged`, `steps`, `residual`,
`stage_complete`, `event`, `termination_reason`은 물리 에너지/force 수렴과 구분된 IDPP 기록이다.
callback은 초기·각 step·종료의 `(images, record)`를 받는다. IDPP stage 상한 소진은 수렴이 아니다.

기존 SevenNet 엔진도 같은 `idpp_band`를 호출한다. 기존 NEB YAML, 전자상태 guard,
매-step trajectory, native exact E/F 재시작 허용오차는 변경하지 않았다.
VASP는 SevenNet config를 가장해 만들지 않고 중립 typed 설정만 전달한다.
native ionic frame/SCF/raw force와 band task의 구체 계약은
[TOWER_VASP_NEB.md](TOWER_VASP_NEB.md)를 본다.
