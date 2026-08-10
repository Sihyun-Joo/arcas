# ARCAS Tower VASP 편입 계획

> 상태: **설계 단계**. 이 문서는 구현 계획이며, 아직 아래 모듈과 YAML을 만들었다는 뜻이 아니다.
>
> Legacy 기준: `/home/users/sihyun/03_GEN/15_Tower_vasp_v3/02_Package_v3`
>
> 1차 목표: relaxation trajectory에서 구조를 표본 추출하여 동일 구조의
> **SevenNet energy/force와 VASP E0/force를 비교**한다.
>
> Legacy 실행 경로와 보존/폐기 판단의 근거는
> [`LEGACY_TOWER_VASP_REVIEW.md`](LEGACY_TOWER_VASP_REVIEW.md)에 별도로 기록했다.

## 1. 목적과 범위

Tower VASP는 VASP 자체를 새로 구현하는 패키지가 아니다. ARCAS가 만든 구조와 계산 결과를
누리온의 대량 VASP 계산으로 검증하기 위한 상위 workflow다.

장기적으로 지원할 검증 종류는 다음 세 가지다.

1. `energy_force`: 같은 원자 구조에서 SevenNet과 VASP의 절대 energy 및 force 비교
2. `adsorption_energy`: `E_adslab - E_slab - E_reference` 비교
3. `surface_energy`: Bulk와 Slab energy로 계산한 surface energy 비교

첫 구현에서는 **`energy_force`만 만든다**. 나머지 두 파일이나 빈 class를 미리 만들지 않는다.
실제 요구가 생길 때 공통 부분을 확인한 후 확장한다.

사용자는 parity plot에 넣을 **데이터포인트 목표 수**를 YAML에서 먼저 정한다. 데이터포인트와
실제 VASP SCF task 수는 같은 개념이 아니다.

- `energy_force`: 1 data point = 동일 구조의 static SCF 1회
- `adsorption_energy`: 1 data point = `E_adslab`, `E_slab`의 SCF 2종
- 같은 clean slab을 여러 adsorption data point가 공유하면 `E_slab` SCF는 한 번만 실행한다.

따라서 준비 단계는 요청한 data point 수와 중복 제거 후 실제 SCF task 수를 모두 보고한다.

## 2. 코드 대원칙 적용

### 2.1 처음 보는 사람이 읽을 수 있어야 한다

- 공개 함수와 자료구조에는 한국어 docstring으로 입력, 출력, 기능, 오류 조건을 적는다.
- 복잡한 수식이나 주기경계, 원자 순서 복원에는 “무엇”뿐 아니라 “왜”도 주석으로 남긴다.
- 코드 한 줄마다 번역식 주석을 붙이지 않는다. 코드보다 주석이 더 길어져 흐름을 가리는 것도
  피한다.

### 2.2 물리·수치 설정을 하드코딩하지 않는다

INCAR 값, KPOINTS 밀도, POTCAR variant, KPAR 정책, sampling seed, 표본 수, 비교 tolerance,
timeout, retry, PBS 자원, 보존할 산출물은 versioned YAML에서 읽는다. 실행 시작 시 YAML을 한 번
읽어 `frozen=True`인 config 객체로 변환한 후 전체 과정에 전달한다.

다음은 설정값이 아니라 자료구조나 알고리즘의 정의이므로 코드에 둔다.

- Cartesian 좌표가 3차원이라는 사실
- ARCAS tag `0/1/2`의 의미
- mode의 정식 이름
- schema version
- OSZICAR/OUTCAR 문법
- 원자 순서를 되돌리는 permutation 알고리즘

### 2.3 같은 기능을 중복 작성하지 않는다

- YAML 읽기: `arcas.config.load_yaml_mapping` 재사용
- checksum: `arcas.config`의 기존 checksum 기능 재사용
- 원자 구조와 mobility: 기존 ARCAS 구조 및 계산 기능 재사용
- 원자 단위 계산: 기존 `CalculationExecutor.single_point_with_forces` 재사용
- Parquet part 원자적 쓰기: `arcas.storage.parquet_parts` 재사용
- VASP 입력 작성, 실행, 출력 해석은 workflow가 아니라 `arcas.calculations.vasp`에 한 번만 구현

### 2.4 Legacy는 검증된 동작을 보존하되 구조는 그대로 복사하지 않는다

Legacy의 Lustre/PBS 운용 경험은 적극 보존한다. 반면 흡착 에너지 전용 ASE DB 계약,
숫자 mode 별칭, HDF5와 SQLite를 동시에 쓰는 출력 구조는 가져오지 않는다.

## 3. 용어

| 용어 | 의미 | 예시 |
|---|---|---|
| `validation_type` | 무엇을 비교하는가 | `energy_force`, `adsorption_energy` |
| `engine` | energy/force를 실제로 계산한 프로그램 | `sevennet`, `vasp` |
| `method_id` | 물리적 계산 방법 | `rpbe-d3` |
| `protocol_id` | 같은 method 안의 세부 수치 설정 묶음 | `oc20-rpbe-d3-static-v1` |
| `frame_id` | trajectory에서 뽑은 원자 구조 하나의 안정적 ID | source/config/step 기반 |
| `task_id` | 누리온에서 실행할 VASP 작업 하나의 ID | `frame_id + protocol_id` |
| `campaign_id` | 같은 sampling과 protocol로 만든 검증 묶음 | 사람이 읽을 수 있는 이름 |

`engine`과 `protocol`은 새로운 거대한 class hierarchy를 만들기 위한 말이 아니다. 우선 결과
column과 config의 명시적 필드로만 사용한다.

## 4. 계층과 의존 방향

### 4.1 목표 구조

```text
src/arcas/
├── workflows/
│   └── tower_vasp/
│       ├── __init__.py
│       ├── tower_vasp_config.py
│       ├── energy_force_run.py
│       ├── tower_vasp_queue.py
│       ├── tower_vasp_controller.py
│       ├── tower_vasp_worker.py
│       └── tower_vasp_pbs.py
│
├── calculations/
│   └── vasp/
│       ├── __init__.py
│       ├── vasp_config.py
│       ├── vasp_inputs.py
│       ├── vasp_parser.py
│       └── vasp_runner.py
│
├── storage/
│   ├── dbv5_adsorption_trajectory_repository.py
│   └── vasp_validation_repository.py
│
└── properties/
    └── model_validation.py

configs/
├── calculations/
│   └── vasp/
│       ├── oc20_rpbe_d3_static.yaml
│       └── nurion.yaml
└── workflows/
    └── tower_vasp/
        └── energy_force.yaml

scripts/
└── tower_vasp/
    ├── prepare_energy_force.py
    ├── run_energy_force.py
    └── package_for_nurion.sh

tests/
├── unit/
│   ├── calculations/vasp/
│   ├── storage/
│   └── workflows/tower_vasp/
└── integration/
    └── test_tower_vasp_fake_campaign.py
```

`scripts/`는 인자 해석과 공개 workflow 호출만 담당한다. 물리 설정, sampling, queue 상태 전이는
script 안에 구현하지 않는다.

### 4.2 의존 방향

```text
scripts
   ↓
workflows.tower_vasp       무엇을 어떤 순서로 검증할지 결정
   ├── storage             구조를 읽고 결과를 저장
   ├── calculations        SevenNet/VASP를 어떻게 실행할지 담당
   └── properties          두 결과의 차이와 통계를 계산

calculations, storage, properties  ─X→  workflows
```

`calculations/vasp`에는 한 구조의 VASP 입력을 쓰고, 한 계산을 실행하고, 결과를 파싱하는 순수
계산 기능만 둔다. queue/controller/worker/PBS는 어떤 task를 언제 어느 서버에서 실행할지 정하는
orchestration이므로 `workflows/tower_vasp`의 내부 모듈로 둔다. 이렇게 해야 worker가 `storage`를
사용해도 `calculations → storage` 역방향 의존이 생기지 않는다.

이 orchestration 모듈들은 `energy_force`뿐 아니라 향후 `adsorption_energy`, `surface_energy`가
같은 Tower VASP 경로를 사용할 때 그대로 공유한다. VASP와 무관한 두 번째 HPC workflow에서도
동일한 queue가 실제로 필요해질 때만 공통 infrastructure 패키지를 새로 검토한다.

파일명은 패키지 전체에서 의미가 드러나고 유일하도록 generic `inputs.py`, `parser.py`,
`runner.py` 대신 `vasp_inputs.py`, `vasp_parser.py`, `vasp_runner.py`로 정한다. workflow 진입 파일도
기존 ARCAS 규칙에 맞춰 `energy_force_run.py`로 쓴다.

## 5. 두 서버 단계와 공개 workflow API

Tower VASP의 사용자 관점 실행은 서버 간 전달을 기준으로 **정확히 두 단계**다.

```text
[1] 현재 GPU 서버
    trajectory 읽기 → 표본/구조 복원 → SevenNet 계산 → 독립 실행 bundle 생성

                              bundle 전달
                                   ↓

[2] 누리온
    bundle 검증 → VASP 실행 → parsing/join/metric → 정형화된 result bundle 생성
```

사용자가 직접 호출하는 공개 함수도 이 두 단계에 맞춘다.

```python
prepare_energy_force_validation(...)  # 현재 서버
run_energy_force_validation(...)      # 누리온
```

1. `prepare_energy_force_validation`
   - trajectory에서 frame을 결정론적으로 표본 추출한다.
   - 전체 원자 구조를 복원한다.
   - 현재 SevenNet으로 같은 구조의 energy와 전체 raw force를 계산한다.
   - 누리온으로 옮길 self-contained campaign bundle과 manifest를 만든다.
2. `run_energy_force_validation`
   - bundle의 checksum과 누리온 VASP/POTCAR/PBS 환경을 먼저 검사한다.
   - controller/worker가 task를 VASP로 실행하고 worker별 append-only part를 남긴다.
   - VASP force의 원자 순서를 복원하고 SevenNet 결과와 `frame_id`로 join한다.
   - energy/force 지표, anomaly audit, 실패 목록을 정해진 Parquet/result bundle로 정리한다.

결과 수집과 finalize는 두 번째 함수 내부의 재시작 가능한 하위 과정이지 별도의 세 번째 서버
단계가 아니다. controller 장애 복구용 내부 finalize 명령은 둘 수 있지만 공개 workflow로
노출하지 않는다. CLI는 위 두 함수의 얇은 입구다.

1단계 bundle에는 선택된 구조와 SevenNet 결과, manifest, VASP protocol YAML 및 실행에 필요한
ARCAS 코드 snapshot을 넣는다. 원본 수십 GB trajectory와 POTCAR 원문은 넣지 않는다. 2단계는
현재 서버의 절대경로나 원본 DB에 접근하지 않고 bundle만으로 끝나야 한다.

## 6. `energy_force` 전체 흐름

### 6.1 1단계 — 현재 GPU 서버: campaign 준비

1. config 세 개를 한 번 읽는다.
2. legacy DB_v5 trajectory와 static structure schema를 명시적으로 검사한다.
3. 흡착종별 configuration을 고른다.
4. 각 configuration에서 frame을 고른다.
5. static slab과 mobile atom frame을 결합해 전체 `ase.Atoms`를 복원한다.
6. `numbers`, `positions`, `cell`, `pbc`, `tags`, 원자 UID를 검증한다.
7. initial frame과 선택 frame을 ARCAS anomaly 판정기로 비교한다.
8. 고정된 seed와 선택 결과를 manifest에 기록한다.
9. 동일 구조를 현재 SevenNet `single_point_with_forces`로 다시 계산한다.
10. 구조와 SevenNet 결과를 Parquet로 쓰고 누리온 bundle을 만든다.

Legacy trajectory에는 움직인 원자의 좌표와 force만 저장된 경우가 있다. 과거 force를 DFT와
직접 비교하지 않고, **복원한 전체 구조에서 현재 SevenNet의 모든 원자 force를 다시 계산**한다.
그래야 고정 원자까지 같은 정의로 비교할 수 있다.

DB_v5의 `anomaly_raw`는 configuration 전체에 붙은 원본 판정이며 임의로 고른 중간 frame의
판정이 아니다. 그래서 이를 주 통계 filter로 그대로 쓰지 않고, initial frame과 선택 frame으로
`selected_frame_anomaly`를 새로 판정한다. 원본 문자열은 `source_anomaly_raw`로 보존한다.

### 6.2 2단계 — 누리온: VASP 실행

1. controller가 pending task 수와 queue 여유를 확인한다.
2. PBS worker를 필요한 만큼 제출한다.
3. worker가 task를 원자적으로 claim한다.
4. POSCAR를 원소별로 정렬해 쓰고 그 permutation을 저장한다.
5. 같은 원소 순서로 POTCAR를 연결한다.
6. static VASP를 실행한다.
7. OSZICAR의 최종 `E0`와 `F`, OUTCAR의 마지막 전체 force vector를 읽는다.
8. 수렴 여부, 종료 코드, 입력 파일 hash, VASP version을 결과 part에 기록한다.
9. 성공한 raw work directory는 보존 정책에 따라 정리하고 필요한 artifact만 남긴다.

POTCAR 원문은 bundle이나 artifact에 복사하지 않는다. 사용한 원소별 variant/TITEL과 각 component
및 연결된 POTCAR의 SHA256만 남긴다. 누리온의 검증된 POTCAR root에서 task 시작 전에 조립하고,
없거나 hash가 기대값과 다르면 계산을 시작하지 않는다.

### 6.3 2단계 내부 — 누리온: 결과 finalize

1. 모든 result part를 읽고 `task_id` 중복과 누락을 검사한다.
2. POSCAR 정렬의 inverse permutation으로 force를 ARCAS 원자 순서로 되돌린다.
3. `frame_id`로 SevenNet과 VASP 결과를 1:1 join한다.
4. VASP `E0`를 주 energy target으로 사용한다. VASP `F`도 보존하되 주 지표와 섞지 않는다.
5. 전체 원자와 tag별 force 오차를 모두 계산한다.
6. 성공, 미수렴, parser 실패, 실행 실패를 분리해 저장한다.

여기까지 누리온에서 끝내 정형화된 result bundle을 만든다. 이후 결과 bundle을 현재 서버로 다시
가져와 추가 그림을 그리는 작업은 가능하지만, 이는 Tower VASP 계산의 필수 세 번째 단계가 아니다.

Legacy parser는 `E0`도 읽었지만 대표 `energy`와 흡착에너지 산술에는 `F`를 사용했다. ARCAS는
사용자 결정에 따라 `E0`를 주 비교값으로 쓰고 `F` 및 `E0-F`를 audit column으로 보존한다.
모호한 단일 `energy` 필드로 두 값을 합치지 않는다.

## 7. PBC 계약

VASP는 항상 3차원 주기경계 계산이다. ASE의 `pbc=False`가 POSCAR에서 VASP의 z 주기경계를
끄지 못한다. 따라서 공정한 parity의 주 비교에서는 다음 계약을 권장한다.

- cell과 Cartesian positions는 바꾸지 않는다.
- VASP 계산은 본질적으로 `TTT`로 기록한다.
- 같은 구조의 SevenNet 재계산도 비교용 복사본에서 `TTT`로 맞춘다.
- 원본 ARCAS/legacy 구조의 PBC는 별도 provenance로 보존한다.
- `TTF` SevenNet 결과가 필요하면 보조 audit column으로만 추가한다.

이렇게 해야 SevenNet과 VASP가 동일한 periodic image를 본다. 특히 D3는 장거리 periodic pair에
민감하므로 한쪽만 `TTF`이면 구조 좌표가 같아도 완전히 같은 계산 protocol이 아니다.

## 8. VASP protocol

1차 protocol은 legacy가 조사한 OC20 정렬 설정을 기준으로 한다.

- method: `rpbe-d3`
- static: `IBRION=-1`, `NSW=0`
- RPBE: `GGA=RP`
- D3(BJ): `IVDW=12`
- `ENCUT=350 eV`
- `ISPIN=1`, `ISYM=0`, `LREAL=Auto`
- `SYMPREC=1e-10`
- `LAECHG=False`, `LWAVE=False`
- `NCORE=4`
- Monkhorst-Pack KPOINTS
- `k_i = round(40 / max(abs(cell_vector_i)))`, z는 1
- ASE VASP `setups="minimal"`과 같은 POTCAR variant
- 기본 `KPAR=off`; 성능 검증 후에만 `auto` 또는 `fixed`

위 숫자와 POTCAR mapping은 코드 상수가 아니라
`configs/calculations/vasp/oc20_rpbe_d3_static.yaml`에 둔다. YAML에는 각 값의 출처와 이유를
한국어 주석으로 적고, 실행 결과에 protocol ID와 YAML SHA256을 저장한다.

`rpbe-d3`라는 이름만 같다고 계산이 동일하다고 가정하지 않는다. SevenNet 쪽 model artifact
hash와 VASP 쪽 protocol/POTCAR hash를 모두 남긴다.

## 9. 원자 순서와 force

ARCAS 구조 내부의 원자 순서는 바꾸지 않는다. VASP 입력을 쓸 때만 원소별 stable sort를 한다.

```text
ARCAS atom order
   └─ sort_permutation ─→ POSCAR/POTCAR order
                              └─ VASP force
   ← inverse_permutation ──────┘
```

각 task에 반드시 저장할 값:

- `atomic_numbers_original`
- `atom_uids_original` 또는 원본 atom index
- `sort_permutation`
- `inverse_permutation`
- `atomic_numbers_vasp`
- 전체 VASP force `(natoms, 3)`
- 전체 SevenNet force `(natoms, 3)`
- tag와 mobility mask

Legacy parser는 마지막 force block에서 주로 max force만 계산한다. ARCAS에서는 마지막 전체
force vector를 저장해야 한다. max force는 저장된 vector로부터 파생한다.

## 10. 표본 추출과 재현성

모든 난수는 YAML의 `base_seed`로 만든 `numpy.random.Generator` 하나에서만 나온다.
`np.random` 전역 함수와 파일 순서에 의존한 sampling은 금지한다.

권장 기본 단위는 다음과 같다.

1. 흡착종별로 configuration을 균등 표본 추출한다.
2. 선택된 configuration 안에서 frame 하나를 균등 표본 추출한다.

전체 frame을 한꺼번에 놓고 sampling하면 trajectory가 긴 configuration이 과대표집되므로 피한다.
선택된 source row, configuration, frame step, seed를 모두 manifest에 남긴다. 같은 입력과 seed면
좌표가 bitwise 동일한 campaign을 다시 만들어야 한다.

H/O/OH trajectory는 각각 수십 GB이므로 전체 frame 배열을 pandas로 읽지 않는다. 먼저 Parquet의
가벼운 식별·`n_frames`·anomaly column만 streaming scan해 후보를 정하고, 선택된 row의 큰
좌표·force column만 읽는다. 이 책임은 `Dbv5AdsorptionTrajectoryRepository` 한 곳에 둔다.

Anomaly 구조는 정상 정확도 통계와 섞지 않는다. 정상 구조를 주 통계로 쓰고 anomaly 종류별
audit 결과를 별도로 남긴다는 정책은 확정됐다.

확정 정책은 “anomaly를 계산 전에 버린다”가 아니다. 선택된 구조는 우선 계산하고 raw pair를
전부 저장한다. 그 뒤 `selected_frame_anomaly`가 있는 점만 주 parity metric의 분자·분모에서
제외하고 anomaly 종류별 audit table로 분리한다. 1차 source trajectory는 slab 전체가 고정된
campaign이므로 surface reconstruction(code 4) 표본이 없을 수 있으며, 이를 억지로 채우지 않는다.

`energy_force`는 static SCF라 원자 좌표가 움직이지 않는다. 이 mode의 CONTCAR는 VASP가 쓰지
않으면 POSCAR 사본으로 보존되므로 “계산 후 CONTCAR anomaly”는 새로운 물리 판정이 아니다.
향후 VASP relaxation을 추가할 때만 `vasp_final_anomaly`를 CONTCAR에서 새로 판정한다.

## 11. 결과 저장 계약

기존 `CalculationRunRepository`를 VASP 저장소로 억지로 재사용하지 않는다. 현재 schema에는
SevenNet의 `model_artifact_id`, `model_artifact_sha256`가 필수 의미로 들어 있어 VASP binary와
POTCAR를 그 필드에 넣으면 용어가 거짓이 된다.

`VaspValidationRepository`는 SevenNet–VASP 쌍을 위한 Parquet part를 저장하되, 원자적 쓰기와
part 이름 검사는 기존 `parquet_parts.py`를 재사용한다.

권장 campaign 결과 구조:

```text
campaign_root/
├── manifest.yaml
├── inputs/
│   ├── frames.parquet
│   └── sevennet_results.parquet
├── queue/
│   ├── pending.jsonl
│   ├── task_claims/
│   └── worker_logs/
├── results/
│   ├── parts/
│   ├── failures/
│   └── energy_force_pairs.parquet
├── artifacts/
│   └── <task_id>/
└── reports/
    ├── energy_metrics.parquet
    ├── force_metrics.parquet
    └── summary.yaml
```

Queue JSONL에는 전체 원자 좌표나 force를 넣지 않는다. 작은 append record라는 FileQueue의
안전성 전제를 지키기 위해 `task_id`, `frame_id`, protocol reference만 두고 실제 구조는
`inputs/frames.parquet`에서 읽는다.

`energy_force_pairs.parquet`에는 최소한 다음을 둔다.

- campaign/frame/task/source/config/step ID
- adsorbate, `source_anomaly_raw`, `selected_frame_anomaly`, 주 통계 포함 여부
- 원자 수, 원소 조성, tags, PBC
- method/protocol/engine와 config hash
- SevenNet total energy
- VASP `E0`와 `F`
- VASP `E0-F`
- SevenNet/VASP 전체 force vector
- force의 원래 순서 복원 정보
- VASP 수렴 상태와 오류 종류
- POSCAR/INCAR/KPOINTS/POTCAR hash
- VASP binary version, SevenNet model artifact hash

최종 지표는 최소한 다음을 계산한다.

- total energy error, energy/atom error의 MAE, RMSE, bias
- force Cartesian component MAE/RMSE
- 원자별 force vector error norm
- force direction cosine 통계
- tag `0`, `1`, `2`별 동일 지표
- 원소별·흡착종별 동일 지표

## 12. Lustre와 PBS에서 Legacy로부터 반드시 보존할 것

다음은 단순 스타일이 아니라 실제 장애를 겪고 얻은 운용 규칙이므로 회귀 테스트와 함께 옮긴다.

1. SQLite queue 대신 append-only file queue를 기본으로 사용한다.
2. task claim directory의 원자적 `mkdir`로 중복 VASP 실행을 막는다.
3. worker마다 별도의 결과 part를 써서 동시 writer 충돌을 피한다.
4. lease와 heartbeat로 죽은 worker의 task를 회수한다.
5. controller가 queue별 사용자 제한과 현재 상태를 확인해 제출한다.
6. controller walltime 종료 전에 자기 자신을 재제출할 수 있다.
7. worker는 남은 walltime과 관측한 task 시간을 보고 새 task를 가져올지 판단한다.
8. fake VASP로 input → queue → parse → merge 전체 smoke test가 가능해야 한다.
9. 성공과 실패의 artifact 보존 정책을 구분한다.

누리온 queue 제한과 ACL은 시간에 따라 변한다. legacy `nurion.yaml` 값은 출발점이지 영구적인
사실이 아니다. production 제출 전 `qstat -Qf` 등으로 다시 확인하고 snapshot 날짜를 YAML에
기록한다.

## 13. Legacy에서 가져오지 않을 것

- `0`, `1`, `2`, `3` 숫자 mode와 여러 alias
- 한 class에 입력 DB 해석, VASP 실행, 결과 merge를 모두 넣은 `VaspTask`
- adsorption 전용 `data['slab']`, `final_adslab` 계약을 범용 계약처럼 사용하는 방식
- HDF5와 summary SQLite에 같은 결과를 중복 저장하는 방식
- 전역 mutable class attribute config
- full force를 버리고 max force만 최종값으로 남기는 방식
- 원자 sort permutation을 저장하지 않는 방식
- 환경변수가 없을 때 다른 Python이나 VASP를 조용히 선택하는 fallback
- 사용하지 않는 Slurm adapter와 실제 검증하지 않은 mode를 선제적으로 포함하는 방식

## 14. 설정 파일 책임

### `oc20_rpbe_d3_static.yaml`

- `protocol_id`
- INCAR 전체 값
- static override
- KPOINTS scheme와 density multiplier
- POTCAR family와 원소별 variant
- KPAR policy
- 입력 검증 규칙

### `nurion.yaml`

- Python/conda 환경
- VASP binary와 POTCAR root의 필수 환경변수 이름
- module load
- MPI command template
- PBS account, queue, node/core/walltime
- controller/worker lease, timeout, retry
- queue policy snapshot 날짜
- output retention

### `energy_force.yaml`

- `campaign_id`
- `base_seed`
- 흡착종 목록
- 흡착종별 목표 data point 수
- configuration당 frame 선택 방법과 수
- anomaly 포함 정책
- SevenNet method ID
- VASP protocol ID
- parity PBC 정책
- force/energy 통계 그룹
- 결과 검증 tolerance

준비 결과 manifest에는 설정값과 별도로 다음 실측 개수를 기록한다.

- `requested_data_points`
- `selected_data_points`
- `naive_scf_count`
- `unique_scf_task_count`
- 흡착종별 shortfall와 제외 사유

세 YAML을 `TowerVaspConfig` 같은 하나의 immutable root config로 묶어 workflow 전체에 전달한다.
단, 모든 것을 한 YAML 파일로 합치지 않는다. 물리 protocol, 서버 자원, campaign 표본은 변경
주기와 책임이 다르다.

## 15. 오류 처리 원칙

- 입력 schema가 예상과 다르면 즉시 오류를 내고 어떤 column이 부족한지 표시한다.
- frame 복원 후 원자 수, 원자 번호, UID가 맞지 않으면 계산하지 않는다.
- POTCAR 하나라도 없으면 task를 시작하지 않는다.
- VASP 종료 코드 0만으로 성공 처리하지 않고 `E0`, 전체 force, 정상 종료를 함께 검사한다.
- 미수렴과 실행 실패를 구분한다.
- retry는 같은 오류를 무한 반복하지 않는다. 최대 횟수와 재시도 가능한 오류를 YAML로 정한다.
- 누락 task를 최종 통계에서 조용히 빼지 않고 failure table과 분모에 기록한다.
- 기존 결과나 artifact를 자동으로 덮어쓰지 않는다.

## 16. 시험 계획

### 단위 시험

- YAML → immutable config 및 잘못된 설정 거부
- KPOINTS 공식과 Monkhorst-Pack 출력
- OC20 INCAR snapshot
- POTCAR variant와 POSCAR 원소 순서 일치
- sort/inverse permutation 왕복
- OSZICAR `E0`, `F` parsing
- OUTCAR 마지막 전체 force vector parsing
- file queue claim, lease 만료, 중복 실행 방지
- frame sampling seed 재현성
- DB_v5 static + mobile frame 복원
- energy/force metric의 작은 수기 예제

### 통합 시험

1. 인공 trajectory와 fake VASP로 전체 campaign 수행
2. 같은 seed로 두 번 준비하여 manifest와 좌표 동일성 확인
3. worker 두 개가 같은 task를 동시에 시작하지 못하는지 확인
4. 원소 정렬이 필요한 구조에서 force가 원래 atom UID로 정확히 돌아오는지 확인
5. 실패 task가 최종 report에 남는지 확인
6. 소수 실제 구조로 누리온 preflight 수행 후에만 대량 제출

Legacy test 59개는 이식의 출발점으로 참고하되, legacy module import를 그대로 유지하는 시험이
아니라 ARCAS의 공개 계약을 검증하도록 다시 작성한다.

## 17. 구현 순서

1. config schema와 immutable config 작성 및 시험
2. trajectory frame 복원·sampling·manifest 작성 및 시험
3. VASP input writer와 원자 permutation 작성 및 OC20 회귀 시험
4. VASP parser가 전체 force를 보존하도록 작성 및 시험
5. local runner와 fake VASP end-to-end 시험
6. file queue, worker, controller, PBS adapter를 legacy에서 분리 이식
7. 전용 Parquet 저장과 결과 수집/metric 구현
8. 작은 local fake campaign
9. 누리온 1~2개 실제 VASP preflight
10. 표본 수를 늘린 production campaign

각 단계에서 legacy와 달라진 동작을 이 문서 또는 별도 변경 기록에 남긴다. 실제 결과가 맞지
않으면 가장 먼저 구조, PBC, 원자 순서, protocol hash를 비교하고 계산값만 보고 추측하지 않는다.

## 18. 사용자 결정 반영 상태

### 18.1 확정된 D1–D7

| 항목 | 결정 | 코드 계약 |
|---|---|---|
| D1 | A | 흡착종별 configuration을 먼저 균등 선택하고 각 configuration에서 frame 하나를 균등 선택한다. 목표 data point 수는 YAML로 변경할 수 있다. |
| D2 | B | 1차 목표는 흡착종당 50점이다. OOH까지 준비되면 H/O/OH/OOH 총 200점이며 이후 YAML 숫자만 늘린다. |
| D3 | A | SevenNet 비교용 구조와 VASP는 TTT로 맞추고 원본 PBC를 provenance에 보존한다. |
| D4 | 계산 후 filter | 성공한 계산은 모두 raw result로 저장한다. anomaly 구조는 주 parity 통계에서 제외하고 종류별 audit table로 분리한다. |
| D5 | OOH 대기 | 완성된 OOH trajectory를 사용자에게 받은 뒤 4종 production manifest를 완성한다. 공통 코드와 H/O/OH 입력 시험은 그 전에 진행할 수 있다. |
| D6 | A | 입력 파일, OSZICAR, CONTCAR, 압축 OUTCAR를 보존하고 성공 시 WAVECAR/CHGCAR를 삭제한다. |
| D7 | A | legacy 누리온 설정을 초기값으로 옮기되 production 직전에 queue/ACL을 재조회한다. |

실제 대량 실행 전에는 표본 수와 무관하게 1~2개 task를 먼저 실제 VASP로 검증한다.

### 18.2 확정된 R1–R4

| 항목 | 결정 | 코드 계약 |
|---|---|---|
| R1 | A | 1차 production protocol에 `NELM=200`을 명시한다. EDIFF는 바꾸지 않는다. |
| R2 | A | `vasprun.xml.gz`를 기본 보존하며 YAML에서 비활성화할 수 있다. |
| R3 | A | 목표 수보다 유효 구조가 적으면 가능한 것을 모두 사용하고 shortfall 수·원인을 manifest에 기록한다. |
| R4 | A | 흡착종당 정상 parity point 50개를 확보하고, campaign 전체에서 anomaly 종류별 5개를 별도 audit 표본으로 추가 계산한다. 두 수는 YAML로 변경할 수 있다. |

D1–D7과 R1–R4가 모두 확정됐으므로 1차 `energy_force` 구현을 막는 설계 결정은 없다. OOH
trajectory 미완성은 4종 production bundle의 외부 입력 blocker일 뿐 공통 코드 구현 blocker가
아니다. 자세한 legacy 근거는 [`LEGACY_TOWER_VASP_REVIEW.md`](LEGACY_TOWER_VASP_REVIEW.md)에 있다.

## 19. 이미 확정된 사항

- 1차 구현은 `energy_force`다.
- energy는 VASP `E0`를 주 비교값으로 사용하고 `F`도 함께 보존한다.
- 사용자가 정하는 표본 수는 data point 수다. 준비 단계에서 실제 고유 SCF task 수도 별도로
  계산해 보여준다.
- 1차 목표는 흡착종당 50점이며 YAML로 늘릴 수 있다.
- anomaly 구조도 계산 결과는 보존하되 주 parity metric에서는 제외하고 종류별 audit로 분리한다.
- force는 max 값만이 아니라 모든 원자의 raw vector를 저장한다.
- POSCAR 출력에서만 원소 정렬을 하며 ARCAS 구조 자체는 재정렬하지 않는다.
- method는 `rpbe-d3`로 시작한다.
- OC20에 맞춘 VASP 설정은 YAML의 명시적 protocol로 관리한다.
- ARCAS unit/fake integration 시험은 저장소의 `.venv/bin/python`으로 실행한다. Legacy 대용량
  Parquet 조회와 현재 SevenNet GPU 실행처럼 `multi`가 필요한 단계만 목적을 명시해 사용한다.
- 누리온에서는 시스템 Python으로 조용히 fallback하지 않고 검증한 별도 환경을 명시한다.
- 최종 결과는 Parquet를 기준으로 하며 HDF5/SQLite 이중 저장은 하지 않는다.
- `tower_vasp_v3`의 코드를 그대로 복사하지 않고 ARCAS 계층과 용어에 맞춰 직접 작성한다.
