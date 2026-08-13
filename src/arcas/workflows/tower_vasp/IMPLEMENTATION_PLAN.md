# ARCAS Tower VASP 편입 계획

> 상태: **1차 `energy_force` 구현 완료, 실제 누리온 preflight 전** (2026-08-11).
> Phase 1–2와 Phase 3 핵심인 config/VASP 입출력, trajectory 선택 복원, 현재 서버 prepare,
> file queue, worker/controller/PBS, finalize·metric·plot·bundle을 구현했다. CPU fake VASP 1건,
> 동시 claim·lease/crash window와 finalize 회귀시험을 통과했다. 다중 worker+fake qsub의 전체
> failure-injection 시험, 실제 누리온 binary/POTCAR/queue 1–2건 시험(Phase 4), production 제출은
> 아직 하지 않았다.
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

INCAR 값, KPOINTS 밀도, POTCAR variant, sampling seed, 표본 수, 비교 tolerance,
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
- checksum: `arcas.config`의 기존 checksum 기능을 재사용하고, 문자열 ID용 `text_sha256`만 같은
  공통 모듈에 한 번 추가
- 원자 구조와 mobility: 기존 ARCAS 구조 및 계산 기능 재사용
- 원자 단위 계산: 기존 `CalculationExecutor.single_point_with_forces` 재사용
- Parquet part 원자적 쓰기: `arcas.storage.parquet_parts` 재사용
- 작은 YAML state 원자적 쓰기: `arcas.storage.atomic_documents.write_atomic_yaml` 한 곳만 사용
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
| `frame_id` | trajectory에서 뽑은 원자 구조 하나의 안정적 ID | surface/adsorbate/source/config/frame 기반 |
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
│       ├── tower_vasp_bundle.py
│       ├── energy_force_run.py
│       ├── energy_force_sampling.py
│       ├── energy_force_finalize.py
│       ├── energy_force_report.py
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
│       ├── vasp_results.py
│       ├── vasp_parser.py
│       └── vasp_runner.py
│
├── storage/
│   ├── atomic_documents.py
│   ├── adsorption_trajectory_repository.py
│   └── vasp_validation_repository.py
│
└── properties/
    └── energy_force_metrics.py

configs/
├── calculations/
│   └── vasp/
│       └── oc20_rpbe_d3_static.yaml
└── workflows/
    └── tower_vasp/
        ├── energy_force.yaml
        └── nurion.yaml

scripts/
└── tower_vasp/
    ├── prepare_energy_force.py
    ├── run_energy_force.py
    ├── run_controller.py
    ├── run_worker.py
    └── finalize_energy_force.py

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
prepare_energy_force_validation(output_directory, *, tower_config=None)  # 현재 서버
run_energy_force_validation(bundle_path, campaign_parent_directory)      # 누리온
```

1. `prepare_energy_force_validation`
   - trajectory에서 frame을 결정론적으로 표본 추출한다.
   - 전체 원자 구조를 복원한다.
   - 현재 SevenNet으로 같은 구조의 energy와 전체 raw force를 계산한다.
   - 누리온으로 옮길 self-contained campaign bundle과 manifest를 만든다.
2. `run_energy_force_validation`
   - bundle의 checksum과 누리온 VASP/POTCAR/PBS 환경을 먼저 검사한다.
   - campaign directory와 queue를 만들고 controller PBS job을 제출한다.
   - 제출된 controller job ID를 `submission.yaml`에 원자적으로 쓰고 campaign directory를 반환한다.
   - 이후 controller/worker가 비동기로 VASP를 실행하고, controller가 완료를 확인하면 내부
     finalize 함수가 join/metric/result bundle 생성을 끝낸다.

PBS는 비동기 시스템이므로 두 번째 함수가 최종 result bundle을 즉시 반환한다고 약속하면 안 된다.
반환 시점에는 “제출 완료”이고 최종 결과는 campaign directory에 나중에 원자적으로 생성된다.
결과 수집과 finalize는 누리온 단계 내부의 재시작 가능한 하위 과정이지 별도의 세 번째 서버
단계가 아니다. controller 장애 복구용 내부 finalize 명령은 둘 수 있지만 일반 공개 API로
노출하지 않는다. CLI는 위 두 함수의 얇은 입구다.

1단계 bundle에는 선택된 구조와 SevenNet 결과, manifest, VASP protocol YAML 및 실행에 필요한
ARCAS 코드 snapshot을 넣는다. 원본 수십 GB trajectory와 POTCAR 원문은 넣지 않는다. 2단계는
현재 서버의 절대경로나 원본 DB에 접근하지 않고 bundle만으로 끝나야 한다.

## 6. `energy_force` 전체 흐름

### 6.1 1단계 — 현재 GPU 서버: campaign 준비

1. 새 workflow/VASP/Nurion YAML과 기존 calculation/method/anomaly YAML을 각각 한 번 읽는다.
2. legacy DB_v5 trajectory와 static structure schema를 명시적으로 검사한다.
3. 흡착종별 configuration을 고른다.
4. 각 configuration에서 frame을 고른다.
5. static slab과 mobile atom frame을 결합해 전체 `ase.Atoms`를 복원한다.
6. `numbers`, `positions`, `cell`, `pbc`, `tags`, 원자 UID를 검증한다.
7. initial frame과 선택 frame을 ARCAS anomaly 판정기로 비교한다.
8. 고정된 seed와 선택 결과를 manifest에 기록한다.
9. 선택된 비교 구조 전체를 현재 SevenNet `single_point_with_forces` 한 번에 넘겨 기존 natoms
   bucket/batch 정책으로 다시 계산한다.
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
2. worker가 저장한 POSCAR/ARCAS index mapping과 복원 force를 다시 검증한다.
3. `frame_id`로 SevenNet과 VASP 결과를 1:1 join한다.
4. VASP `E0`를 주 energy target으로 사용한다. VASP `F`도 보존하되 주 지표와 섞지 않는다.
5. 전체 원자와 tag별 force 오차를 모두 계산한다.
6. normal/anomaly parity plot과 metric sidecar를 쓴다.
7. 성공, 미수렴, parser 실패, 실행 실패를 분리해 저장한다.

여기까지 누리온에서 정형화된 result bundle과 1차 parity plot을 모두 만든다. 이후 result bundle을
현재 서버로 다시 가져와 추가 분석을 할 수 있지만, 이는 Tower VASP의 필수 세 번째 단계가 아니다.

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
- `KPAR`를 INCAR에 쓰지 않음(legacy의 `off`와 같은 효과)
- `LCHARG`는 legacy/OC20처럼 쓰지 않아 VASP 기본 `.TRUE.`를 사용하고, 생성된 CHGCAR는 성공 후
  artifact 정책에 따라 제거

위 숫자와 POTCAR mapping은 코드 상수가 아니라
`configs/calculations/vasp/oc20_rpbe_d3_static.yaml`에 둔다. YAML에는 각 값의 출처와 이유를
한국어 주석으로 적고, 실행 결과에 protocol ID와 YAML SHA256을 저장한다.
INCAR renderer는 YAML mapping에 실제로 적힌 tag만 쓴다. `KPAR`, `LCHARG`, `PREC`, `ALGO`처럼
legacy가 생략한 tag를 Python default로 몰래 추가하지 않는다. 단, `EDIFF=1e-4`는 이번 사용자 A
결정에 따라 legacy의 암묵 기본값을 명시값으로 바꾼 예외다. 생략 tag의 실제 VASP 기본 동작은
VASP version과 함께 protocol 문서에 기록한다.

`rpbe-d3`라는 이름만 같다고 계산이 동일하다고 가정하지 않는다. SevenNet 쪽 model artifact
hash와 VASP 쪽 protocol/POTCAR hash를 모두 남긴다.

## 9. 원자 순서와 force

ARCAS 구조 내부의 원자 순서는 바꾸지 않는다. VASP 입력을 쓸 때만 원소별 stable sort를 한다.
source cell이 left-handed이면 prepare가 별도 comparison 복사본의 `a`, `b`만 교환하고 그 복사본을
SevenNet과 VASP가 함께 사용한다. source 구조 자체는 바꾸지 않고 basis permutation을 저장한다.

```text
ARCAS atom order
   └─ poscar_to_arcas_atom_index ─→ POSCAR/POTCAR order
                                         └─ VASP force
   ← arcas_to_poscar_atom_index ──────────┘
```

각 task에 반드시 저장할 값:

- `atomic_numbers_original`
- `atom_uids_original` 또는 원본 atom index
- `poscar_to_arcas_atom_index`: POSCAR의 각 행이 원래 어느 ARCAS atom index였는지
- `arcas_to_poscar_atom_index`: ARCAS 각 atom이 POSCAR의 어느 행으로 갔는지
- `atomic_numbers_vasp`
- 전체 VASP force `(natoms, 3)`
- 전체 SevenNet force `(natoms, 3)`
- tag와 mobility mask

Legacy parser는 마지막 force block에서 주로 max force만 계산한다. ARCAS에서는 마지막 전체
force vector를 저장해야 한다. max force는 저장된 vector로부터 파생한다.

## 10. 표본 추출과 재현성

모든 난수는 YAML의 `base_seed`로 만든 `numpy.random.Generator` 하나에서만 나온다.
`np.random` 전역 함수와 파일 순서에 의존한 sampling은 금지한다.

확정 sampling 단위는 다음과 같다.

1. 흡착종별로 아직 쓰지 않은 surface를 선택한다.
2. 선택된 surface 안에서 configuration 하나를 균등 선택한다.
3. 선택된 configuration의 실제 `n_frames` 범위에서 frame 하나를 균등 선택한다.

전체 frame을 한꺼번에 놓고 sampling하면 trajectory가 긴 configuration이 과대표집되므로 피한다.
선택된 source row, configuration, frame index, seed를 모두 manifest에 남긴다. archive에는 각
저장 frame의 optimizer step이 없으므로 `frame_index`를 `step`이라고 잘못 부르지 않는다. 같은 입력과 seed면
좌표가 bitwise 동일한 campaign을 다시 만들어야 한다.

H/O/OH/OOH trajectory는 각각 수천만 행·수십~수백 GB이므로 전체 frame 배열이나 가벼운 column
전수를 pandas로 읽지 않는다. workflow가 row-group 전체 범위를 `ceil(sqrt(N))`개 구간으로
나누고 각 구간에서 group 하나를 고른다. repository는 선택 group의 metadata와 큰 좌표 column을
각각 한 번만 읽는다. 이 책임은
`AdsorptionTrajectoryRepository` 한 곳에 둔다.

Anomaly 구조는 sampling 단계에서 제외한다. screened/0-frame/anomaly 후보가 나오면 다음 고유
surface로 자동 보충하여 `datapoints_per_adsorbate`의 정상 구조 목표를 정확히 채운다. 제외된 anomaly
종류와 수는 sampling audit에 기록하지만 SevenNet/VASP task는 만들지 않는다.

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
│   └── <task_path_key>/
└── reports/
    ├── energy_metrics.parquet
    ├── force_metrics.parquet
    ├── energy_per_atom_parity.png
    ├── force_component_parity.png
    ├── anomaly_audit_parity.png
    └── summary.yaml
```

Queue JSONL에는 전체 원자 좌표나 force를 넣지 않는다. 작은 append record라는 FileQueue의
안전성 전제를 지키기 위해 `task_id`, `frame_id`, protocol reference만 두고 실제 구조는
`inputs/frames.parquet`에서 읽는다.

`energy_force_pairs.parquet`에는 최소한 다음을 둔다.

- campaign/frame/task/source/config/frame index
- adsorbate, `source_anomaly_raw`, `selected_frame_anomaly`, 주 통계 포함 여부
- 원자 수, 원소 조성, tags, PBC
- method/protocol/engine와 config hash
- SevenNet raw total energy와 `energy/atom`
- VASP raw `E0`, `F`와 `E0/atom`
- validation용 `SevenNet/atom - VASP(E0)/atom`
- SevenNet/VASP 전체 force vector
- force의 원래 순서 복원 정보
- VASP 수렴 상태와 오류 종류
- POSCAR/INCAR/KPOINTS/POTCAR hash
- VASP binary version, SevenNet model artifact hash

최종 지표는 최소한 다음을 계산한다.

Energy validation 단위는 `eV/atom`, force validation 단위는 `eV/A`로 고정한다. 엔진이 반환한
raw total energy(`eV`)는 재현·감사용 열일 뿐 metric이나 parity plot의 비교값으로 사용하지 않는다.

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
3. 여러 worker가 같은 결과 파일을 공유하지 않는다. 1차 구현은 run당 part 하나를 원자적으로 써
   crash recovery와 동시 writer 충돌을 함께 막는다.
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
- INCAR에 명시적으로 기록할 tag mapping
- static override
- KPOINTS scheme와 density multiplier
- POTCAR family와 원소별 variant
- 입력 검증 규칙

### `configs/workflows/tower_vasp/nurion.yaml`

누리온 설정은 VASP 물리 계산법이 아니라 서버 자원과 대량 실행 방법을 정한다. 따라서
`configs/calculations/vasp/`가 아니라 상위 workflow 설정에 둔다.

- Python executable과 module 환경
- VASP binary와 POTCAR root의 필수 환경변수 이름
- module load
- MPI launcher 경로와 argument token 목록
- PBS account, queue, node/core/walltime
- controller/worker lease, timeout, retry
- queue policy snapshot 날짜
- output retention

### `energy_force.yaml`

- `campaign_id`
- `base_seed`
- 흡착종 목록
- 흡착종별 목표 data point 수
- anomaly 포함 정책
- SevenNet method ID
- VASP protocol ID
- parity PBC 정책
- parity plot 출력 설정

준비 결과 manifest에는 설정값과 별도로 다음 실측 개수를 기록한다.

- `requested_data_points`
- `selected_data_points`
- `naive_scf_count`
- `unique_scf_task_count`
- `inspected_candidate_count`
- `excluded_screened_out_candidate_count`
- 흡착종별 shortfall와 제외 사유

세 YAML과 기존 SevenNet/anomaly/method/batch-profile 설정을 `TowerVaspConfig` 하나의 immutable
root config로 묶어
workflow 전체에 전달한다.
단, 모든 것을 한 YAML 파일로 합치지 않는다. 물리 protocol, 서버 자원, campaign 표본은 변경
주기와 책임이 다르다.

## 15. 오류 처리 원칙

- 입력 schema가 예상과 다르면 즉시 오류를 내고 어떤 column이 부족한지 표시한다.
- frame 복원 후 원자 수, 원자 번호, UID가 맞지 않으면 계산하지 않는다.
- POTCAR 하나라도 없으면 task를 시작하지 않는다.
- VASP 종료 코드 0만으로 성공 처리하지 않고 `E0`, 전체 force, 정상 종료를 함께 검사한다.
- 미수렴과 실행 실패를 구분한다.
- retry는 같은 오류를 무한 반복하지 않는다. 최대 횟수와 재시도 가능한 오류를 YAML로 정한다.
- 기본 retry 대상은 node/process interruption이나 일시적 I/O처럼 다시 실행할 의미가 있는 운영
  실패뿐이다. 같은 입력의 미수렴, input validation, deterministic parser 오류는 자동 retry하지 않는다.
- 누락 task를 최종 통계에서 조용히 빼지 않고 failure table과 분모에 기록한다.
- 기존 결과나 artifact를 자동으로 덮어쓰지 않는다.

## 16. 시험 계획

### 단위 시험

- YAML → immutable config 및 잘못된 설정 거부
- KPOINTS 공식과 Monkhorst-Pack 출력
- OC20 INCAR snapshot
- POTCAR variant와 POSCAR 원소 순서 일치
- sort/inverse permutation 왕복
- left-handed source에서 SevenNet/VASP comparison cell과 Cartesian 위치가 완전히 같은지 확인
- OSZICAR `E0`, `F` parsing
- OUTCAR 마지막 전체 force vector parsing
- file queue claim, lease 만료, 중복 실행 방지
- 긴 ID의 path key가 queue/work/result에서 같고 원문 ID는 row에 보존되는지 확인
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
| D1 | A | 서로 다른 surface를 먼저 선택하고 그 surface의 configuration 하나, 실제 frame 하나를 차례로 균등 선택한다. 목표 수는 흡착종별 YAML mapping으로 정한다. |
| D2 | B | pilot은 H/O/OH/OOH 흡착종당 50점, 최종 목표는 흡착종당 정상 3,000점이다. |
| D3 | A | SevenNet 비교용 구조와 VASP는 TTT로 맞추고 원본 PBC를 provenance에 보존한다. |
| D4 | 계산 전 제외 | anomaly 구조는 sampling audit에만 집계하고 SevenNet/VASP 입력에서 제외한다. 정상 목표 수까지 다른 surface로 자동 보충한다. |
| D5 | OOH 포함 | 2026-08-11 완성·검증된 OOH trajectory를 포함해 4종 production manifest를 사용한다. |
| D6 | A | 입력 파일, OSZICAR, CONTCAR, 압축 OUTCAR를 보존하고 성공 시 WAVECAR/CHGCAR를 삭제한다. |
| D7 | A | legacy 누리온 설정을 초기값으로 옮기되 production 직전에 queue/ACL을 재조회한다. |

실제 대량 실행 전에는 표본 수와 무관하게 1~2개 task를 먼저 실제 VASP로 검증한다.

### 18.2 확정된 R1–R4

| 항목 | 결정 | 코드 계약 |
|---|---|---|
| R1 | A | 1차 production protocol에 `NELM=200`, legacy 유효 기본값과 같은 `EDIFF=1e-4`를 명시한다. |
| R2 | A | `vasprun.xml.gz`를 기본 보존하며 YAML에서 비활성화할 수 있다. |
| R3 | 갱신 | 모든 row-group을 소진해도 정상 목표가 부족하면 부분 결과를 쓰지 않고 오류로 중단한다. |
| R4 | 갱신 | anomaly 별도 SCF quota는 두지 않는다. 제외된 종류와 수만 sampling audit에 기록한다. |

D1–D7, R1–R4와 29절 A/A/A까지 확정됐다. OOH trajectory도 준비되어 4종 production bundle의
입력 blocker가 해소되었다. 자세한 legacy 근거는
[`LEGACY_TOWER_VASP_REVIEW.md`](LEGACY_TOWER_VASP_REVIEW.md)에 있다.

## 19. 이미 확정된 사항

- 1차 구현은 `energy_force`다.
- energy는 VASP `E0`를 주 비교값으로 사용하고 `F`도 함께 보존한다.
- 사용자가 정하는 표본 수는 data point 수다. 준비 단계에서 실제 고유 SCF task 수도 별도로
  계산해 보여준다.
- pilot은 흡착종당 50점, 최종 목표는 정상 구조 흡착종당 3,000점이다.
- anomaly 구조는 계산 전에 제외하고 종류별 제외 수를 sampling audit에 기록한다.
- force는 max 값만이 아니라 모든 원자의 raw vector를 저장한다.
- POSCAR 출력에서만 원소 정렬을 하며 ARCAS 구조 자체는 재정렬하지 않는다.
- method는 `rpbe-d3`로 시작한다.
- OC20에 맞춘 VASP 설정은 YAML의 명시적 protocol로 관리한다.
- ARCAS unit/fake integration 시험은 저장소의 `.venv/bin/python`으로 실행한다. Legacy 대용량
  Parquet 조회와 현재 SevenNet GPU 실행처럼 `multi`가 필요한 단계만 목적을 명시해 사용한다.
- 누리온에서는 시스템 Python으로 조용히 fallback하지 않고 검증한 별도 환경을 명시한다.
- 최종 결과는 Parquet를 기준으로 하며 HDF5/SQLite 이중 저장은 하지 않는다.
- `tower_vasp_v3`의 코드를 그대로 복사하지 않고 ARCAS 계층과 용어에 맞춰 직접 작성한다.

## 20. 구현 전 상세 설계 — 최소 class 원칙

이 절부터는 실제 Python 파일을 만들기 전에 합의한 **구현 계약**이다. class·함수 이름과 29절
A/A/A는 2026-08-11 사용자 확인을 반영한다.

class는 다음 세 경우에만 만든다.

1. 실행 시작 시 한 번 읽어 여러 함수에 전달할 immutable config
2. 서로 다른 모듈 또는 서버 사이를 건너는 자료의 필드를 고정할 때
3. 파일·DB처럼 수명과 상태를 가진 자원을 한 곳에서 관리할 때

반대로 한 번 호출하고 끝나는 작업은 함수로 둔다. 그래서 `VaspEngine`, `SchedulerBase`,
`WorkerManager`, `CalculatorFactory`, validation type별 상속 class는 만들지 않는다. 첫 구현에서
실제로 쓰지 않는 adsorption-energy/surface-energy용 빈 class도 만들지 않는다.

### 20.1 만들 class

| class | 위치 | 필요한 이유 |
|---|---|---|
| `VaspProtocolConfig` | `calculations/vasp/vasp_config.py` | INCAR/KPOINTS/POTCAR 계약을 immutable하게 전달 |
| `VaspInputRecord` | `calculations/vasp/vasp_results.py` | 입력 hash, 원자 정렬, POTCAR variant를 parser와 storage에 전달 |
| `VaspProcessResult` | `calculations/vasp/vasp_results.py` | subprocess 종료 코드·시간·stdout/stderr 위치를 명확히 전달 |
| `VaspSinglePointResult` | `calculations/vasp/vasp_results.py` | E0/F/full force/수렴 근거를 모호하지 않게 전달 |
| `EnergyForceValidationConfig` | `workflows/tower_vasp/tower_vasp_config.py` | 표본 수·seed·비교 정책을 고정 |
| `EnergyForceReportConfig` | `workflows/tower_vasp/tower_vasp_config.py` | parity plot의 크기·표현값만 고정 |
| `NurionConfig` | `workflows/tower_vasp/tower_vasp_config.py` | PBS·runtime·lease·artifact 정책을 고정 |
| `TowerVaspConfig` | `workflows/tower_vasp/tower_vasp_config.py` | 위 설정과 기존 Calculation/anomaly 설정을 한 번만 읽어 연결 |
| `ReconstructedAdsorptionFrame` | `storage/adsorption_trajectory_repository.py` | initial/selected 구조와 source provenance를 함께 반환 |
| `AdsorptionTrajectoryRepository` | 같은 파일 | 대용량 adsorption trajectory Parquet 읽기와 frame 복원을 한 곳에 한정 |
| `VaspValidationRepository` | `storage/vasp_validation_repository.py` | 전송 bundle과 결과 Parquet schema·append-only 쓰기를 한 곳에 한정 |
| `TowerVaspTaskReference` | `workflows/tower_vasp/tower_vasp_queue.py` | queue에 넣을 작은 참조 record의 필드를 고정 |
| `TowerVaspFileQueue` | 같은 파일 | claim/lease/heartbeat/requeue라는 상태를 안전하게 관리 |

이 목록보다 class가 더 필요해지면 “어느 경계를 안전하게 만들기 위해 필요한가”를 먼저
설명하고 추가한다. 단순히 dictionary가 보기 싫다는 이유만으로 class를 늘리지 않는다.
설정과 전달 record는 `@dataclass(frozen=True, slots=True)`로 만들고, repository와 queue처럼
실제 I/O 상태를 가진 class만 mutable하게 둔다.

`TowerVaspConfig`가 묶을 실제 항목은 다음과 같다.

```text
energy_force       EnergyForceValidationConfig
nurion             NurionConfig
vasp_protocol      VaspProtocolConfig
calculation        기존 CalculationConfig
anomaly            기존 AdsorptionAnomalyConfig
method_registry    기존 CalculationMethodRegistry
batch_profiles     기존 ExecutionBatchProfileRegistry
```

현재 서버와 누리온은 이 root object에서 자기 단계에 필요한 child config만 각 함수에 넘긴다.
하위 `calculations.vasp` 함수가 거대한 root config를 받게 하지 않는다.
현재 GPU 서버에서 `NurionConfig`를 읽을 때는 경로 문법·양수·시간 관계만 검사하고, 누리온에만
존재하는 VASP/POTCAR/module 경로를 현재 서버에서 찾으려 하지 않는다. 환경변수와 실행 파일의
실재 여부는 누리온 `run_energy_force_validation()` preflight에서만 검사한다.

### 20.2 만들지 않을 class

- `EnergyForceStructure`: 기존 `AtomicStructure`로 충분하다.
- `SevenNetValidationCalculator`: 기존 `CalculationExecutor`를 그대로 쓴다.
- `TowerVaspAnomalyDetector`: 기존 `assess_adsorption_anomaly`를 그대로 쓴다.
- `VaspCalculationMethod`: 이미 `CalculationMethod`와 method registry가 있다.
- `EnergyForceWorker`, `EnergyForceController`: 상태를 소유하지 않는 실행 절차이므로 함수가 낫다.
- `AdsorptionEnergyMode`, `SurfaceEnergyMode`: 아직 구현하지 않으므로 만들지 않는다.
- scheduler 추상 base class와 Slurm adapter: 1차 대상은 누리온 PBS 하나다.

### 20.3 한국어 설명 계약

새 공개 class·함수와 복잡한 내부 함수에는 현재 ARCAS 규칙대로 한국어 docstring의
`입력값 / 기능 / 반환값 / 오류 / 주의`를 적는다. 함수 이름을 번역하는 주석이 아니라 PBC를
왜 TTT로 복사하는지, 원자 순서를 왜 되돌리는지, task claim을 왜 원자적으로 해야 하는지처럼
설계 이유를 설명한다.

## 21. 파일별 책임과 함수 계약

### 21.1 `workflows/tower_vasp/tower_vasp_config.py`

#### `TowerVaspConfig.from_yaml_paths(...) -> TowerVaspConfig`

인자는 `energy_force_config_path`, `nurion_config_path`, `vasp_protocol_config_path`,
`calculation_config_path`, `anomaly_config_path`, `method_registry_path`,
`batch_profile_path`처럼 전체 의미를 쓴다. 생략한 경로만 package 기본 YAML을 사용한다. 일곱
설정 source를 한 번 읽고 서로의 method/protocol/PBC
계약을 교차 검증한 뒤 nested 값까지 immutable한 root config를 반환한다.

`EnergyForceValidationConfig.from_yaml()`는 같은 YAML의 `report` section을
`EnergyForceReportConfig`로 만들고, `NurionConfig.from_yaml()`은 자기 YAML만 읽고 검사한다.
하위 함수는 `TowerVaspConfig` 전체가 아니라 필요한 child config만 받는다. 누리온
환경변수의 실제 값과 binary 존재 검사는 여기서 하지 않고 누리온 preflight에서 한다.
root 교차 검증에서는 enabled queue의 MPI rank 수와 `NCORE`가 양립하는지, PBS
`ncpus/mpiprocs/ompthreads` 관계가 맞는지도 확인한다. 각각의 YAML만 따로 유효하고 조합하면 VASP가
실패하는 설정을 제출 단계까지 보내지 않는다.

### 21.2 `calculations/vasp/vasp_config.py`

#### `VaspProtocolConfig.from_yaml(path=None) -> VaspProtocolConfig`

- 입력: VASP protocol YAML 경로
- 기능: YAML을 한 번 읽고 schema와 값을 검사한다.
- 출력: 수정할 수 없는 static VASP 설정
- 오류: 알 수 없는 INCAR tag, 비양수 cutoff/grid/tolerance, 지원하지 않는 protocol이면 즉시 오류
- 주의: 이 class는 PBS queue나 trajectory sampling을 모른다.

`to_dict()`도 제공해 manifest에 실제 resolved 값을 저장한다. YAML 원문 SHA256도 함께 보존한다.

### 21.3 `calculations/vasp/vasp_results.py`

VASP 경계를 건너는 세 record만 정의한다.

- `VaspInputRecord`: 입력 hash, POSCAR/ARCAS 원자 index mapping, cell basis permutation,
  POTCAR component identity
- `VaspProcessResult`: subprocess 종료 코드, 시각, walltime, stdout/stderr 경로
- `VaspSinglePointResult`: VASP `E0`, `F`, `E0-F`, POSCAR 순서 full force, 수렴 근거와 version

이 record들은 계산하거나 파일을 읽지 않는 immutable 전달 자료구조다. `dict[str, Any]`를 모듈
사이에서 넘기다 필드명 오타가 runtime까지 숨어드는 문제를 막는다. 다만 storage용 별도 DTO를
또 만들지는 않고 repository가 이 record의 명시적 필드를 Arrow column으로 변환한다.

### 21.4 `calculations/vasp/vasp_inputs.py`

#### `make_right_handed_cell_copy(structure, protocol) -> tuple[AtomicStructure, tuple[int, int, int]]`

cell determinant가 양수면 독립 복사본과 identity basis permutation을 반환한다. 음수면 `a`, `b`
basis만 교환하고 Cartesian 원자 위치는 유지한 복사본을 반환한다. cell volume이 YAML 최소값보다
작으면 변환하지 않고 오류를 낸다. prepare가 이 함수를 **SevenNet 계산 전** 한 번 호출하고 같은
반환 구조를 SevenNet과 VASP 입력 양쪽에 사용한다.

이 보정을 VASP worker에서만 수행하면 두 engine이 물리적으로 동등하지만 배열 표현이 다른 cell을
보게 된다. 따라서 worker writer는 handedness를 새로 고치지 않고 이미 준비된 cell이 right-handed인지
검증만 한다.

이 함수는 OrientedBulk canonicalization이나 slab 생성에 재사용하지 않는다. 과거 surface 코드의
“determinant를 양수로 강제하면 surface normal이 뒤집힐 수 있다”는 경고와 충돌하지 않도록, 최종
Slab/AdsorbateSlab이 이미 완성된 뒤 VASP 비교용 cell 표현만 바꾸며 surface/tag metadata는
재판정하지 않는다.

#### `write_vasp_single_point_inputs(structure, output_directory, protocol, *, potcar_root, potcar_snapshot, source_to_comparison_cell_basis_permutation) -> VaspInputRecord`

- 입력: `AtomicStructure` 한 개, 빈 task directory, immutable VASP protocol, 누리온 POTCAR root와
  campaign preflight에서 고정한 POTCAR snapshot
- 기능:
  1. structure/cell/finite 좌표를 검사한다.
  2. cell이 이미 right-handed인지 검사한다. 여기서 cell을 다시 바꾸지 않는다.
  3. 기존 `AtomicStructure.vasp_atom_order()`로 POSCAR 출력 순서만 정한다.
  4. 기존 `AtomicStructure.write_vasp()`로 POSCAR를 쓰고, INCAR/KPOINTS/POTCAR를 쓴다.
  5. POSCAR를 다시 읽어 원자번호·cell·Cartesian 위치가 출력 전 구조와 tolerance 내에서 같은지
     확인한다.
  6. 입력 hash, 원자 permutation, POTCAR variant/TITEL/hash를 반환한다.
- 출력: `VaspInputRecord`
- 오류: 기존 파일이 있는 directory, 0에 가까운 cell volume, POTCAR 누락/불일치, 원자 정렬 왕복 실패

중요하게도 ARCAS structure 자체의 원자 순서와 cell을 수정하지 않는다. `np.argsort`를 다시
작성하지 않고 `vasp_atom_order()`를 호출해 정렬 규칙을 한 곳에 유지한다.

초기 구현은 static SCF 하나뿐이므로 `mode="scf"`, `mode="full_relax"` 같은 문자열 분기 인자를
두지 않는다. 향후 실제 VASP relaxation을 구현할 때 별도 함수와 별도 protocol을 추가한다.

#### `build_potcar_snapshot(chemical_symbols, protocol, *, potcar_root) -> Mapping`

누리온 preflight에서 campaign에 실제 필요한 원소만 찾아 POTCAR variant, TITEL, component
SHA256을 `potcar_snapshot.yaml`로 고정한다. 이후 모든 worker는 이 snapshot과 현재 POTCAR가
같은지 확인한 뒤 연결한다. 첫 task마다 서로 다른 POTCAR tree를 조용히 쓰는 일을 막는다.
POTCAR 원문은 snapshot이나 bundle에 넣지 않는다.

### 21.5 `calculations/vasp/vasp_runner.py`

#### `run_vasp_single_point(command_tokens, calculation_directory, *, timeout_s, poll_interval_s, progress_callback=None) -> VaspProcessResult`

- 입력: 이미 완성된 command token, 계산 directory, 실행 제한 시간, polling 간격
- 기능: VASP subprocess 하나만 실행하고 stdout/stderr를 파일에 남긴다.
- 출력: 종료 코드, 시작/종료 시각, walltime, stdout/stderr 경로
- 오류: binary 부재, timeout, process 시작 실패

`progress_callback`은 worker가 heartbeat를 남길 때만 사용한다. runner는 queue를 import하지 않고,
worker가 넘긴 callback을 정해진 polling 시점에 호출한다. shell 문자열을 그대로 실행하지 않고
token sequence를 사용해 경로 escaping과 command injection을 막는다.

### 21.6 `calculations/vasp/vasp_parser.py`

#### `parse_vasp_single_point(calculation_directory, *, expected_natoms) -> VaspSinglePointResult`

- 입력: 끝난 VASP directory와 예상 원자 수
- 기능:
  - OSZICAR 최종 `E0`, `F`, `E0-F`를 각각 읽는다.
  - OUTCAR의 **마지막** 전체 force block을 읽는다.
  - 정상 종료 문구와 EDIFF 도달의 positive evidence를 확인한다.
  - VASP version과 전자 step 수를 읽는다.
- 출력: POSCAR 순서의 full force를 가진 `VaspSinglePointResult`
- 오류: E0 누락, force 행 수 불일치, NaN/inf, 비정상 종료, 미수렴

parser는 force 원자 순서를 되돌리지 않는다. 그것은
`VaspInputRecord.arcas_to_poscar_atom_index`를 가진 worker가 수행한다. 이렇게 parser는 VASP
파일 문법만 알고 ARCAS storage를 모르게 한다.
수 GB OUTCAR를 `read_text()`로 한 번에 메모리에 올리지 않고 line streaming 또는 제한된 tail
scan으로 마지막 force block과 종료 근거를 찾는다. 문자열에 `EDIFF`가 들어갔다는 이유만으로
수렴 처리하지 않고, legacy parser의 positive marker와 `EDIFF was not reached` 부정 marker를
회귀 fixture로 함께 고정한다.

### 21.7 `storage/adsorption_trajectory_repository.py`

#### `AdsorptionTrajectoryRepository`

생성자는 static structure Parquet, 흡착종별 trajectory Parquet, campaign tag sidecar 경로와
명시적인 source PBC를 받는다. 이 값은 `energy_force.yaml`에서 오며 코드에 절대경로나
`TTF`를 넣지 않는다. 실제 trajectory Parquet에는 PBC column이 없으므로 config에 이를 쓰지
않으면 원본 PBC를 복원할 수 없다.

주요 sampling 메소드는 다음과 같다.

```text
candidate_row_count(adsorbate) -> int
candidate_row_group_count(adsorbate) -> int
read_candidate_row_group_metadata(adsorbate, row_group_index) -> light records
read_candidate_rows_from_group(adsorbate, row_group_index, local_indices) -> records
reconstruct_frame(adsorbate, candidate, frame_index) -> ReconstructedAdsorptionFrame
```

metadata 조회는 surface ID, frame 수, screening 여부만 읽고 큰 좌표 배열을 읽지 않는다.
선택된 group의 전체 trajectory column chunk는 한 번만 읽고 필요한 local row를 요청 순서로
반환한다. light/heavy column cache key를 분리하여 metadata table이 좌표 table인 것처럼 잘못
재사용되지 않게 한다.

실제 파일은 H 2,615만 행/25 GB, O 4,069만 행/43 GB, OH 3,560만 행/105 GB,
OOH 5,717만 행/346 GB다. OOH는 공통 schema에 원본 `campaign` 열만 추가되어 있으며
ARCAS에서는 Tower campaign과 구분되는 `trajectory_campaign`으로 보존한다. 따라서
“가벼운 column만 전수 streaming scan”도 기본 경로로 쓰지 않는다. 목표가 `N`이면
`K=ceil(sqrt(N))`개 구간으로 row-group 전체 범위를 나누고 각 구간에서 seeded random group
하나를 고른 뒤 **선택된 row-group만** 읽는다.
같은 row-group은 설정된 메모리 한도 안에서만 cache한다. 파일이 `surface_id`로 정렬되어 있다는
통계도 시작 시 검사하고, static row는 `surface_id == ...` predicate로 row-group pruning한다.
metadata의 예상 비압축 크기가 YAML 상한을 넘는 row-group은 읽기 전에 명확히 중단한다.
static lookup 결과가 0개 또는 2개 이상이면 임의 row를 고르지 않고 source consistency 오류를 낸다.
이번 mode는 복원 좌표에서 SevenNet을 다시 계산하므로 legacy `mobile_forces_frames`,
`E_ads_frames`, `E_adslab_frames`를 기본 read column에 넣지 않는다.

`reconstruct_frame`은 static row의 `atom_index`와 trajectory row의 `mobile_atom_index`를 실제
배치 index로 사용한다. “slab이 앞, adsorbate가 뒤”라고 가정하여 단순 concatenate하지 않는다.
두 index 집합이 겹치지 않고 합집합이 `0..natoms-1`인지, 원자 수·frame 배열 길이가 맞는지 전부
검사한다. mobile 원자의 tag는 ARCAS의 확정 정의에 따라 2로 둔다.

OH campaign에는 static DB tag와 당시 실행 tag가 다른 11개 slab/22 sidecar row가 이미 확인돼
있다. 그래서 sidecar에 `(adsorbate, surface_id)`가 있으면 그 tag를 우선하고, 없으면 static tag를
쓴다. 어떤 출처를 썼는지 `tag_source`로 저장한다. tag는 SevenNet/VASP energy를 바꾸지는 않지만
anomaly와 tag별 force metric을 바꾸므로 생략하면 안 된다.

공식 archive reconstruction 계약대로 static 원자는 `static_structure.parquet`의 f64 좌표를 쓰고,
mobile frame의 f32 값은 그 값을 정확히 표현하는 f64로 올린다. H 원본 HDF5의 static slab이 f32였던
이력은 provenance로 남긴다. 이번 비교는 과거 저장 energy를 재현하는 것이 아니라 이 **같은
재구성 좌표**를 SevenNet과 VASP 양쪽에 넣으므로 두 engine 사이 구조 차이는 생기지 않는다.

`ReconstructedAdsorptionFrame`에는 다음이 들어간다.

- initial `AtomicStructure`
- selected `AtomicStructure`
- adsorbate/source file/source row/trajectory campaign/configuration/frame index
- surface ID와 원본 구조 ID
- source PBC, tags, `tag_source`, atom UID 또는 원본 index
- `source_anomaly_raw`, screening/failure provenance

이 repository는 RNG, quota, anomaly, SevenNet, VASP를 모른다. workflow가 고른 row-group의
metadata와 local row를 효율적으로 읽고 구조를 복원하는 것까지만 storage 책임이다.

### 21.8 `workflows/tower_vasp/energy_force_sampling.py`

#### `select_energy_force_frames(repository, validation_config, anomaly_config, rng) -> tuple[tuple[ReconstructedAdsorptionFrame, ...], dict]`

- 흡착종 목표 `N`으로부터 `ceil(sqrt(N))` 초기 row-group 수를 자동 계산한다.
- 전체 group 범위를 같은 수의 구간으로 나눠 각 구간에서 group 하나를 seeded random 선택한다.
- 아직 쓰지 않은 surface, 그 surface의 configuration 하나, 실제 frame 하나를 차례로 선택한다.
- initial/selected 구조를 기존 `assess_adsorption_anomaly`에 넣는다.
- screened/0-frame/anomaly는 제외하고 정상 목표가 찰 때까지 같은 group 또는 추가 group에서 보충한다.
- 모든 row-group을 소진해도 목표를 못 채우면 부분 결과를 반환하지 않고 오류를 낸다.

선택 frame tuple과 함께 실제 검사/제외/row-group/SCF 수를 담은 manifest summary를 반환한다.
별도 sampling 결과 class를 늘리지 않고 선택 정본과 요약을 한 호출에서 고정한다.

수천만 행짜리 `np.arange(total_rows)`나 전체 row permutation을 만들지 않는다. row-group index는
수천 개 수준이므로 초기 stratified group과 부족 시 사용할 나머지 group 순서만 메모리에 둔다.

DB_v5 adapter에서 configuration identity는
`(adsorbate, surface_id, trajectory_campaign, source, config_idx)`다. H/O/OH의
`trajectory_campaign`은 빈 문자열이고 OOH는 `yet/residue/single` 중 하나다. 한
Parquet row가 configuration 하나라는 archive 계약을 schema 검사와 선택 row의 key 중복 검사로
확인한다. `config_idx`만으로 heuristic/random을 합치지 않는다. archive 전체의 uniqueness를 매번
1억 행 scan하여 증명하지는 않으며, 선택 표본에서 같은 identity가 다른 row로 나오면 즉시 source
오류로 중단한다.

`is_screened_out=True` 또는 `n_frames=0`인 row는 결과에서 제외한다.
`is_fallback`과 `in_db_position=-1`은 계산 실패를 뜻하지 않으므로 자동 제외하지 않고 provenance로
남긴다. 고정 `maximum_candidate_checks`는 두지 않으며 목표를 채우거나 모든 group을 소진할 때까지
진행한다. manifest에는 읽은 metadata 행, 실제 anomaly 판정을 수행한 frame, 제외 사유와 사용한
row-group을 구분해 기록한다.

anomaly는 **원본 trajectory PBC 계약**에서 먼저 판정한다. 그 뒤 SevenNet/VASP 비교용 복사본만
TTT로 바꾼다. cell과 Cartesian positions는 그대로 둔다. `source_anomaly_raw`는 provenance일 뿐
selected frame의 filter로 직접 사용하지 않는다.

이번 DB_v5 adapter에서는 initial adslab의 tag 0/1 부분을 code 4 reference로 쓰는 기존
`reference_slab_atoms=None` 경로를 명시적으로 사용하고 `surface_reference`를 저장한다. 현재
campaign은 slab 원자가 고정되어 code 4가 구조적으로 발생하지 않는다. 향후 surface-mobile
trajectory에 별도 relaxed clean slab reference가 생기면 그때 입력 schema와 정책을 새로 합의한다.

난수는 호출자가 전달한 `numpy.random.Generator`만 사용하고 `np.random` 전역 함수는 금지한다.
흡착종별 seed stream은 고정된 adsorbate identifier로 분리해, 나중에 OOH를 추가하거나 YAML의
흡착종 순서를 바꿔도 이미 선택한 H/O/OH 표본이 바뀌지 않게 한다. Python의 process별 random
`hash()`는 seed 재료로 쓰지 않는다.
준비 workflow는 `numpy.random.PCG64` bit generator를 명시하고 NumPy version을 provenance에
기록한다. `default_rng`의 미래 기본 algorithm이 바뀌어 표본이 조용히 달라지는 일을 피한다.

#### `make_energy_force_frame_id(surface_id, adsorbate, source, config_idx, frame_index, trajectory_campaign="") -> str`

workflow-specific frame ID를 한 곳에서 만든다. source row 번호나 optimizer step을 쓰지 않고
의미 필드를 사람이 읽을 수 있게 조합한다. OOH에는 `trajcamp-yet`처럼 source campaign을 넣고
해당 열이 없는 H/O/OH ID는 기존 형태를 유지한다. 같은 입력에서 중복 ID가 나오면 뒤에 임의 suffix를
붙이지 않고 source schema 위반으로 오류를 낸다.

### 21.9 `storage/atomic_documents.py`

#### `write_atomic_yaml(document_path, document, *, replace_existing) -> Path`

manifest, config snapshot, submission, runtime/POTCAR snapshot처럼 작은 YAML document를 쓰는 공통
함수다. 대상 부모 directory가 이미 있어야 하며, 같은 directory의 임시 파일에 `safe_dump`한 뒤
다시 읽어 내용 검증과 file `fsync`를 마치고 `os.replace`한다. immutable 문서는
`replace_existing=False`, 상태 전이는 `True`를 명시해야 한다.
rename 뒤에는 지원되는 환경에서 부모 directory도 `fsync`하고, 지원되지 않는 경우 그 사실을
runtime provenance에 기록한다.

Tower VASP 각 모듈에서 temp-file YAML writer를 다시 만들지 않는다. 이 함수는 workflow 상태를
해석하지 않고 bytes를 안전하게 commit하는 storage 책임만 가진다. queue claim 자체는 YAML
overwrite가 아니라 기존대로 원자적 directory 생성이 정본이다.

### 21.10 `storage/vasp_validation_repository.py`

#### `VaspValidationRepository`

bundle 내부의 상대경로와 Arrow schema를 소유한다. 주요 메소드는 다음과 같다.

```text
create_new(campaign_directory)
open_existing(campaign_directory)
write_prepared_frames(...)
read_prepared_frames(...)
write_sevennet_results(...)
read_sevennet_results(...)
write_vasp_result_part(...)
read_vasp_results(...)
write_failure_part(...)
write_energy_force_pairs(...)
write_energy_force_metrics(...)
```

`create_new`는 새 빈 directory만 허용하고 필요한 하위 directory를 한 번 만든다. `open_existing`은
manifest/schema를 검사하며 누락 directory를 조용히 새로 만들지 않는다. 생성과 재개를 구분해야
잘못 지정한 경로에서 빈 campaign을 정상 campaign처럼 이어가는 일을 막을 수 있다.

모든 part 쓰기는 기존 `arcas.storage.parquet_parts.write_part()`를 사용한다. 이 class가 energy나
force 차이를 직접 계산하지는 않는다. 또한 기존 `CalculationRunRepository`의 SevenNet 전용
model artifact 의미를 VASP에 억지로 덮어쓰지 않는다.
원자번호·좌표·force·index는 명시적인 Arrow numeric list type으로 저장하고 pickle이나 JSON
문자열 blob으로 숨기지 않는다. 단위와 원자 순서를 column 이름/schema metadata에 고정한다.

### 21.11 `workflows/tower_vasp/tower_vasp_bundle.py`

#### `create_nurion_bundle(campaign_directory, output_tgz, tower_config) -> Path`

- 입력 table, exact config snapshot, ARCAS 실행 code, manifest를 하나로 묶는다.
- 각 파일 SHA256 목록을 먼저 만든 뒤 tgz를 쓴다.
- 임시 tgz를 다시 열어 checksum과 필수 파일을 검증한 후 `os.replace`한다.
- 원본 trajectory, raw POTCAR, model checkpoint는 넣지 않는다.

#### `extract_nurion_bundle(bundle_path, campaign_parent_directory) -> Path`

- tar member 전체의 경로와 type을 먼저 검사하고 정확히 하나의 bundled `nurion.yaml`만
  `extractfile()`로 읽는다.
- 그 설정의 archive member/비압축 크기 상한을 적용한 뒤 새 빈 campaign directory에만 추출한다.
- 절대경로, `..`, symlink, hardlink는 상한 설정과 무관하게 거부한다.
- 같은 campaign directory가 이미 있으면 새로 덮지 않고 기존 manifest/submission을 검증하는
  resume 경로로 넘긴다.

#### `verify_nurion_bundle(bundle_directory) -> None`

- 누리온 계산 시작 전 상대경로, schema version, checksum, 중복 task ID를 전부 검사한다.
- 절대경로가 없어도 계산을 끝낼 수 있는지 검사한다.

bundle 생성과 검증은 workflow에 둔다. 파일 묶음은 하나의 VASP 계산 기능도, 일반 ARCAS DB도
아니기 때문이다.

### 21.12 `workflows/tower_vasp/tower_vasp_queue.py`

#### `TowerVaspTaskReference`

queue에는 아래 작은 값만 둔다.

```text
task_id, frame_id, vasp_protocol_id, attempt, input_part_reference
```

원자 좌표, force, config 본문은 넣지 않는다.

#### `TowerVaspFileQueue`

주요 메소드는 `register`, `claim`, `heartbeat`, `mark_done`, `mark_failed`,
`recover_expired`, `counts`다. task claim은 directory의 원자적 `mkdir`로 보호하고 worker마다
별도 append log를 쓴다. queue는 계산 결과의 정본이 아니며, 언제든 input/result part를 보고
상태를 audit할 수 있어야 한다.
claim directory 이름은 긴 task ID 원문이 아니라 공통 `arcas.config.text_sha256(task_id)`를 쓰고 내부
metadata에 원문 ID를 기록한다. 파일명 길이 제한과 특수문자 문제를 피하면서 충돌 시 원문 대조가
가능해야 한다.

### 21.13 `workflows/tower_vasp/tower_vasp_worker.py`

#### `run_tower_vasp_worker(campaign_directory, worker_id, tower_config) -> None`

worker는 함수 하나로 다음 순서를 실행한다.

1. task reference claim
2. frame 한 건 읽기
3. task별 새 work directory 생성
4. VASP input 쓰기
5. VASP 실행과 heartbeat
6. E0/F/full force parsing
7. inverse permutation으로 force를 ARCAS 순서로 복원
8. artifact를 임시 directory에 모아 task artifact directory로 원자적 rename
9. `part-<run_path_key>.parquet` result 한 행을 원자적으로 쓰기
10. queue done 또는 failure 기록

같은 입력을 다시 실행하는 retry는 허용하지만, retry 도중 INCAR/KPOINTS를 바꾸지는 않는다.
수치 protocol을 바꾸면 같은 task의 재시도가 아니라 새 protocol/task가 되어야 한다.
각 attempt는 `work/<task_path_key>/attempt-<N>/`를 사용해 이전 실패 파일과 새 입력이 섞이지 않게
한다. `task_path_key`와 `run_path_key`는 해당 전체 ID의 SHA256이며, 사람이 읽는 원래 ID는 모든
metadata/result row에 그대로 저장한다.

result part commit 뒤 `mark_done` 전에 worker가 죽는 crash window가 있다. 다음 claim/controller
recovery는 이미 존재하는 result part의 schema, task/run ID, input hash를 검증한 뒤 queue를 done으로
맞추고 VASP를 다시 돌리지 않는다. run당 part 하나는 1차 수백 건 campaign에서 가장 단순하고
안전하다. finalize 후에는 compact Parquet를 따로 만들며, 대규모에서 실제 small-file 병목이
측정되기 전부터 복잡한 worker buffer writer를 추가하지 않는다.

static SCF에서 CONTCAR가 없으면 legacy처럼 POSCAR 사본을 보존하되
`contcar_is_poscar_copy=True`를 artifact metadata에 기록한다. 이를 relaxation 뒤 최종 구조로
오해해 새 anomaly 판정을 수행하지 않는다.

### 21.14 `workflows/tower_vasp/tower_vasp_pbs.py`

함수만 둔다.

```text
query_nurion_jobs(...)
submit_nurion_job(...)
cancel_nurion_job(...)
write_worker_pbs_script(...)
write_controller_pbs_script(...)
```

`qstat`은 column 위치를 고정하지 않고 header로 해석한다. PBS script에 물리 설정을 넣지 않고,
bundle 경로·worker ID·server runtime만 전달한다. Bash script는 얇게 유지하고 상태 판단은
Python 함수가 한다.

### 21.15 `workflows/tower_vasp/tower_vasp_controller.py`

#### `run_tower_vasp_controller(campaign_directory, tower_config) -> Literal["complete", "resubmitted"]`

- queue counts와 실제 PBS job 상태를 함께 본다.
- campaign controller lease를 원자적으로 잡아 같은 campaign의 두 controller가 동시에 worker를
  제출하지 못하게 한다.
- queue별 user limit과 controller reserve를 지킨다.
- 필요한 worker 수만 제출하고 과잉 worker를 줄인다.
- 만료 lease를 회수한다.
- controller walltime 전에 자신을 재제출한다.
- 모든 task가 terminal 상태이면 성공 상태로 종료해 launcher가 finalize를 시작할 수 있게 한다.

반환값이 `complete`일 때만 launcher가 finalize를 호출한다. `resubmitted`는 새 controller를 PBS에
제출하고 현재 controller가 정상 종료했다는 뜻이다. 이를 둘 다 단순 exit code 0으로만 판단하면
중간 self-resubmit 때 미완성 결과를 finalize하는 버그가 생긴다.

controller는 VASP output을 직접 파싱하지 않는다. worker result part의 존재와 queue 상태만
관리한다.
`qstat` 조회와 `qsub` 사이에 다른 job이 들어가는 race는 완전히 없앨 수 없으므로 PBS의 limit
rejection을 정상적인 운영 상태로 처리한다. bounded polling 후 다시 판단하되, 같은 cycle에서
무한 제출 재시도를 하지 않는다.

### 21.16 `properties/energy_force_metrics.py`

저장이나 plotting을 모르는 순수 수치 함수만 둔다.

```text
calculate_energy_error_summary(sevennet_energies_eV, vasp_e0_energies_eV, atom_counts)
calculate_force_error_summary(
    sevennet_forces_eV_A,
    vasp_forces_eV_A,
    selected_atoms_mask,
    direction_min_force_norm_eV_A,
)
```

첫 함수는 엔진의 raw total energy를 원자 수로 나누고 `eV/atom` 오차의 MAE, RMSE, bias만
계산한다. raw total energy는 재현·감사를 위해 결과 storage에 보존하지만 validation metric과
parity plot에는 사용하지 않는다. 둘째 함수는 `eV/A` 단위의 Cartesian component, 원자별 vector
norm, 방향 cosine을 계산한다. force 방향은 양쪽 force norm이 YAML threshold보다 큰 원자에
대해서만 정의한다.

흡착종별/tag별/원소별 grouping은 workflow가 mask를 만들어 같은 함수를 반복 호출한다. 수식을
그룹마다 복사하지 않는다.
성공 row가 없는 group은 NaN metric을 정상값처럼 쓰지 않고 `n=0`, `metric_status="no_rows"`로
명시한다. force direction threshold를 넘는 원자가 없는 group도 별도 status로 구분한다.

### 21.17 `workflows/tower_vasp/energy_force_report.py`

#### `write_energy_force_parity_plots(pair_records, metric_summaries, output_directory, report_config) -> tuple[Path, ...]`

최종 pair record를 받아 normal primary set의 `eV/atom` energy와 `eV/A` force component parity
plot을 쓴다. anomaly audit energy도 `eV/atom`으로 표시하며 주 plot과 섞지 않고 별도 그림으로
만든다. 이 함수는 VASP/SevenNet 계산,
Parquet 조회, metric 재계산을 하지 않으며 finalize가 전달한 pair와 summary만 시각화한다.
energy point는 adsorbate를, force point는 tag를 구분해 표시하되 전체 metric과 그룹별 metric을
혼동하지 않는다. anomaly 그림은 code membership이 겹칠 수 있음을 sidecar에 명시한다.

figure size, DPI, marker alpha/size, 축 padding/최소 span, tag별 force plot 최대 점 수는
`energy_force.yaml`의 `report` section에 둔다.
축 범위는 데이터를 보고 자동 결정하되 x/y에 같은 범위를 적용하고 y=x 기준선을 그린다.
표본 수, MAE/RMSE/bias와 method/protocol ID를 그림과 sidecar YAML에 함께 기록한다. 실제 parity
plot이 1차 deliverable이므로 “Parquet만 만들고 그림은 나중”으로 빠뜨리지 않는다.

`matplotlib`는 `pyproject.toml`의 `validation` optional dependency로 추가하고 이 함수 내부에서만
지연 import한다. 따라서 Tower VASP를 쓰지 않는 일반 `import arcas.workflows`가 plotting package에
묶이지 않는다. 누리온 preflight는 이 campaign이 report를 요구할 때 `matplotlib` 존재를 명확히
검사하며, 없으면 계산 제출 전에 설치 안내와 함께 중단한다.
누리온 compute node에는 display가 없으므로 `pyplot` import 전에 비대화형 `Agg` backend를
명시한다. 이는 조절할 물리값이 아니라 headless 실행 계약이다.

### 21.18 `workflows/tower_vasp/energy_force_run.py`

사용자가 직접 쓰는 공개 함수는 두 개만 둔다.

#### `prepare_energy_force_validation(output_directory, *, tower_config=None) -> Path`

현재 GPU 서버에서 실행한다.

1. 호출자가 넘긴 immutable `TowerVaspConfig`를 사용한다. 생략하면 기본 YAML들을 한 번 읽는다.
2. 시작 source-tree fingerprint를 기록하고 config snapshot과 exact wheel을 만든 뒤 fingerprint가
   그대로인지 즉시 다시 확인한다.
3. repository로 frame을 표본 추출·복원한다.
4. 원본 PBC에서 selected-frame anomaly를 판정한다.
5. 비교용 구조 복사본을 TTT로 만든 뒤 `make_right_handed_cell_copy`를 한 번 적용하고
   `structure_id=frame_id`를 명시한다.
6. 기존 `CalculationExecutor("rpbe-d3")` 하나에 선택 구조 sequence 전체를 넘겨
   `single_point_with_forces(..., purpose="adsorption", mobility="all",
   case_ids="energy-force-validation")`를 호출한다.
   이때 root config의 `CalculationConfig`, `CalculationMethodRegistry`,
   `ExecutionBatchProfileRegistry`를 모두 명시적으로 전달해 executor가 YAML을 다시 읽지 않게 한다.
7. frame/SevenNet 결과/task reference/config hash를 저장한다.
8. source-tree fingerprint가 시작 때와 같은지 확인한다.
9. 누리온 전달용 tgz를 만든다.

반환값은 만들어진 tgz `Path`다. 무거운 객체를 반환하지 않는다.
prepare 도중 package source가 바뀌었으면 SevenNet을 계산한 코드와 누리온 wheel이 달라질 수
있으므로 bundle을 만들지 않고 오류로 중단한다. dirty worktree 자체는 금지하지 않으며 wheel
SHA256, git commit, git dirty 상태를 provenance에 남긴다.
여기서 fingerprint 대상은 `src/arcas`, `pyproject.toml`, 실제로 읽은 config/lookup/resource 파일처럼
계산과 wheel에 들어가는 입력이다. `docs`, `tests`, campaign output까지 포함해 무관한 파일 수정으로
긴 GPU prepare를 실패시키지는 않는다.

#### `run_energy_force_validation(bundle_path, campaign_parent_directory) -> Path`

누리온에서 실행한다.

1. tgz bundle의 안전한 추출과 checksum 검증
2. wheel을 campaign 전용 Python target에 설치
3. `PYTHONPATH`와 `ARCAS_CONFIG_ROOT`를 고정한 **새 Python process**에서 아래 내부 submission
   함수를 실행

`tower_config`는 호출자 override가 아니라 검증한 bundle 안의 config snapshot에서 읽는다. 그래야
prepare 때 고정한 protocol과 누리온 실행 protocol이 달라지지 않는다.

반환값은 제출 상태와 결과가 쌓일 campaign directory `Path`다. PBS가 비동기이므로 최종 result
bundle을 즉시 반환하지 않는다. 같은 bundle을 다시 호출하면 기존 submission/result를 검사하고
중복 controller를 제출하지 않는다.
qsub 성공 직후 process가 죽어 job ID 기록이 빠진 경우에는 같은 campaign job name을 `qstat`에서
조회하고, controller가 시작 즉시 남기는 job-ID receipt도 확인해 submission을 복구한다. bounded
grace 뒤에도 성공/실패를 증명할 수 없으면 `submission_ambiguous`로 중단하며 상태 파일이 없다는
이유만으로 두 번째 controller를 제출하지 않는다.
PBS job name은 긴 `campaign_id` 전체가 아니라 사람이 읽을 수 있는 짧은 prefix와 안정적 campaign
digest를 조합하고, 전체 campaign ID는 environment/manifest에 따로 둔다. 누리온 job-name 길이
제한 때문에 서로 다른 이름이 같은 잘린 문자열이 되는 일을 막는다.

#### `submit_energy_force_validation_campaign(campaign_directory) -> Path`

campaign wheel이 설치된 새 process에서만 호출하는 내부 함수다.

1. bundled config로 누리온 runtime/POTCAR/PBS preflight
2. 환경변수에서 찾은 Python/VASP/POTCAR/MPI 절대경로와 binary/version/hash를
   `provenance/runtime_snapshot.yaml`에 원자적으로 고정
3. 원자적 launch claim을 잡고 `submission.yaml`을 `submitting` 상태로 먼저 기록
4. queue 초기화와 campaign 고유 job name으로 controller PBS job 제출
5. controller job ID를 `submission.yaml`의 `submitted` 상태로 원자적으로 갱신

wheel을 설치한 기존 process에서 import를 계속 사용하면 `sys.modules`에 남은 구 ARCAS code가
실행될 수 있다. 새 process 경계는 exact wheel 선택 A를 실제 동작으로 보장하기 위한 필수 조건이다.
이 내부 함수는 최상위 `arcas.workflows`에서 공개하지 않는다.

### 21.19 `workflows/tower_vasp/energy_force_finalize.py`

#### `finalize_energy_force_validation(campaign_directory, tower_config) -> Path`

controller가 모든 task의 terminal 상태를 확인한 뒤 한 번 호출한다.

1. 완료 part의 중복·누락 검증과 SevenNet 1:1 join
2. primary normal parity와 anomaly audit 분리
3. energy/force metric 및 failure table 작성
4. `write_energy_force_parity_plots`로 normal/anomaly 그림과 sidecar 작성
5. summary와 최종 result bundle tgz를 원자적으로 생성

finalize를 별도 모듈에 두는 이유는 `energy_force_run ↔ tower_vasp_controller` 양방향 import를
막기 위해서다. controller 자체는 validation 종류를 모르며, 생성된 controller launcher가
controller 종료 상태를 받은 뒤 이 함수를 호출한다. 장애 복구 시 내부 script로 같은 함수를
다시 호출할 수 있지만, 이미 같은 hash의 result bundle이 있으면 덮어쓰지 않는다.

### 21.20 `__init__.py`와 공개 import

`tower_vasp/__init__.py`는 이 directory가 Python package임을 표시하는 작은 파일로 유지한다.
일반 사용자용 두 함수는 기존 workflow 관례대로 최상위 `arcas.workflows.__init__`가 정의
모듈에서 직접 가져와 공개한다.

```python
from arcas.workflows import (
    prepare_energy_force_validation,
    run_energy_force_validation,
)
```

이 두 줄이 사용자가 알아야 할 주 API다. 내부 worker/parser/repository는 일반 사용자가 직접
조합하지 않는다.

## 22. 호출 관계와 의존성

```text
prepare_energy_force_validation
 ├─ TowerVaspConfig.from_yaml_paths
 ├─ AdsorptionTrajectoryRepository
 ├─ select_energy_force_frames
 │   └─ adsorption.assess_adsorption_anomaly        [기존 함수 재사용]
 ├─ CalculationExecutor.single_point_with_forces   [기존 함수 재사용]
 ├─ VaspValidationRepository
 └─ create_nurion_bundle

run_energy_force_validation
 ├─ extract_nurion_bundle
 ├─ verify_nurion_bundle
 ├─ campaign-local wheel 설치
 └─ 새 process에서 submit_energy_force_validation_campaign
     ├─ runtime/POTCAR/PBS preflight
     ├─ TowerVaspFileQueue 초기화
     └─ tower_vasp_pbs 함수로 controller 제출

controller launcher [누리온 PBS 내부]
 ├─ run_tower_vasp_controller
 │   ├─ TowerVaspFileQueue
 │   └─ tower_vasp_pbs 함수로 worker 제출
 └─ 완료 시 finalize_energy_force_validation

run_tower_vasp_worker
 ├─ TowerVaspFileQueue
 ├─ VaspValidationRepository
 ├─ write_vasp_single_point_inputs
 ├─ run_vasp_single_point
 └─ parse_vasp_single_point

finalize_energy_force_validation
 ├─ VaspValidationRepository
 ├─ energy_force_metrics 함수
 ├─ write_energy_force_parity_plots
 └─ create result bundle
```

금지할 역방향 import는 다음과 같다.

```text
calculations ─X→ workflows/storage
properties   ─X→ workflows/storage
storage      ─X→ workflows
```

특히 `vasp_parser.py`가 Parquet를 직접 쓰거나, repository가 anomaly/SevenNet을 실행하거나,
PBS worker가 legacy trajectory를 다시 읽는 구조를 금지한다.

## 23. 두 단계 사이 bundle 계약

권장 bundle은 다음과 같다.

```text
tower_vasp_<campaign_id>.tgz
└── tower_vasp_<campaign_id>/
    ├── manifest.yaml
    ├── checksums.sha256
    ├── package/
    │   └── arcas-<version>-py3-none-any.whl
    ├── launchers/                 # scripts/tower_vasp의 argument parsing만 하는 얇은 script
    ├── configs/
    │   ├── energy_force.yaml
    │   ├── nurion.yaml
    │   ├── oc20_rpbe_d3_static.yaml
    │   ├── calculation_methods.yaml
    │   ├── execution.yaml
    │   ├── execution_batch_profiles.yaml
    │   └── anomalies.yaml
    ├── inputs/
    │   ├── frames/part-prepare.parquet
    │   ├── sevennet_results/part-prepare.parquet
    │   └── tasks/part-prepare.parquet
    └── provenance/
        ├── source_files.yaml
        └── build_environment.yaml
```

wheel은 정확한 ARCAS code snapshot을 표준 형식과 hash로 고정하기 위한 권장안이다. 누리온이
현재 서버의 source checkout을 참조하지 않게 한다. 다만 ASE, NumPy, PyArrow 같은 compiled
dependency를 bundle에 중복 포함하지는 않고, `nurion.yaml`에 명시한 검증된 environment가 이를
제공한다. preflight는 Python/package version을 검사하고 조용한 system-Python fallback을 막는다.

wheel은 누리온의 전역/공용 conda environment를 덮어쓰지 않고 campaign 아래
`runtime/site-packages/`에 `pip install --no-deps --target`으로 설치한다. launcher는 그 경로와
bundle의 `configs/`를 각각 `PYTHONPATH`, `ARCAS_CONFIG_ROOT`로 명시한다. 새 VASP/workflow YAML은
일반 wheel 설치에서도 빠지지 않도록 `pyproject.toml`의 `data-files` 목록과 package-data 시험을
반드시 갱신한다.

plotting은 core 구조 생성 의존성이 아니므로 `pyproject.toml`의 `validation` optional dependency에
`matplotlib`를 둔다. wheel은 `--no-deps`로 설치하므로 누리온 검증 환경에 이 extra가 이미 있는지
preflight에서 확인한다. 일반 ARCAS 설치에 불필요한 plotting stack을 강제하지 않는다.

tgz를 검증 없이 바로 풀지 않는다. member가 절대경로인지, `..`로 bundle 밖을 가리키는지
검사하고 symlink/hardlink는 전부 거부한 뒤 새 빈 directory에만 추출한다.
tar의 uid/gid/mtime도 고정해 tar layer가 새 host metadata를 섞지 않게 한다. wheel build tool
자체의 byte-level
재현성을 가정하지 않고 wheel SHA256을 manifest에 기록한다. 보존된 bundle의 exact wheel이 replay
정본이며, 나중에 같은 source에서 wheel을 다시 빌드해 hash가 같을 것이라고 조용히 가정하지 않는다.

누리온에서 생성되는 directory는 다음과 같다.

```text
campaign/
├── manifest.yaml                  # 전달된 정본; 덮어쓰지 않음
├── provenance/potcar_snapshot.yaml # 누리온 preflight에서 고정한 variant/TITEL/hash
├── provenance/runtime_snapshot.yaml # PBS가 사용할 검증된 실행 경로와 binary identity
├── queue/                         # 작은 JSONL + claim directory
├── work/<task_path_key>/attempt-<N>/ # retry끼리 입력·출력이 섞이지 않는 작업 경로
├── results/
│   ├── vasp_parts/
│   ├── failure_parts/
│   ├── energy_force_pairs/
│   ├── normal_metrics/
│   └── anomaly_audit/
├── artifacts/<task_path_key>/
└── reports/
    ├── energy_per_atom_parity.png
    ├── force_component_parity.png
    ├── anomaly_audit_parity.png
    ├── parity_plot_metadata.yaml
    └── summary.yaml
```

최종 result tgz에는 입력 manifest/hash, 결과 Parquet, summary, 보존 artifact를 포함한다. 성공한
raw work directory와 WAVECAR/CHGCAR는 넣지 않는다.

## 24. Parquet schema의 핵심 필드

### 24.1 `frames`

- `campaign_id`, `frame_id`, `surface_id`, adsorbate 이름
- source path, file size, `mtime_ns`, Parquet schema/row-count/row-group metadata identity
- source row/configuration/frame index와 선택 frame content SHA256
- atomic numbers, initial positions, selected positions, source cell, comparison cell
- source PBC와 comparison PBC, source→comparison cell basis permutation
- tags, atom UID 또는 original atom index
- `source_anomaly_raw`
- selected-frame primary/detected anomaly code와 판정 근거 거리·bond 수
- primary parity 포함 여부와 제외 이유

initial positions도 넣는 이유는 누리온 또는 후속 audit에서 anomaly 판정을 재현하기 위해서다.
원본 수십 GB trajectory 없이 selected frame의 판정 근거를 다시 확인할 수 있어야 한다.

25–105 GB source 파일을 식별하겠다는 이유만으로 prepare 때마다 전 파일 SHA256을 새로 계산하지
않는다. 대신 source metadata와 **실제로 선택한 row/frame의 원자번호·좌표·cell·tag content
SHA256**을 저장한다. 이미 신뢰할 수 있는 외부 full-file checksum manifest가 있으면 그 값을
provenance에 추가하지만, 없다고 174 GB를 별도 전수 read하지 않는다.

### 24.2 `sevennet_results`

- `frame_id`, calculation/run/task/purpose/case ID
- SevenNet total energy와 full raw force
- mobility mask
- method ID, SevenNet protocol ID
- method registry/config/profile SHA256
- model artifact ID/SHA256
- requested/actual batch size

기존 `SinglePointResult` 필드 이름을 최대한 그대로 사용한다. 같은 개념에 새 이름을 만들지 않는다.

### 24.3 `vasp_results`

- `task_id`, `run_id`, `frame_id`, attempt, worker/PBS job ID
- VASP `E0`, `F`, `E0-F`
- POSCAR 순서 full force와 ARCAS 순서로 복원한 full force
- sort/inverse permutation과 cell basis permutation
- converged/normal termination/electronic step 수
- input hash와 POTCAR variant/TITEL/hash
- VASP version, command identity, walltime
- status와 failure stage/reason

### 24.4 `energy_force_pairs`

- SevenNet/VASP result를 `frame_id`로 1:1 join한 값
- `sevennet_energy_eV`, `vasp_e0_eV`, `vasp_free_energy_eV`
- 두 full force vector와 energy/force error
- normal primary parity 포함 여부
- anomaly code, adsorbate, tag/element grouping에 필요한 배열

`energy`라는 단일 모호한 column은 만들지 않는다.

### 24.5 `failures`와 `shortfalls`

- stage: `prepare`, `input`, `run`, `parse`, `convergence`, `storage`, `finalize`
- task/frame/source ID
- attempt, retryable 여부, exception type, 짧은 message
- artifact/work directory reference
- requested/selected normal 수와 anomaly code별 부족 수

실패한 row를 주 통계 분모에서 조용히 지우지 않는다. summary에 요청 수, 실행 수, 성공 수,
미수렴 수, parser 실패 수를 함께 적는다.

## 25. YAML에서 관리할 값

### 25.1 `configs/calculations/vasp/oc20_rpbe_d3_static.yaml`

물리·수치 protocol만 둔다.

```text
schema_version
protocol_id
method_id
incar:
  IBRION, NSW, ISIF, ISPIN, ISYM, LREAL, EDIFFG, SYMPREC,
  ENCUT, LAECHG, LWAVE, NCORE, GGA, IVDW, NELM, EDIFF
kpoints:
  density_multiplier
  vector_norm
  minimum_grid
  z_grid
  centering
potcar:
  family
  setup_profile
  element_variants
input_validation:
  minimum_abs_cell_volume_A3
  poscar_roundtrip_tolerance_A
```

finite 좌표 검사처럼 반드시 지켜야 할 불변조건은 끌 수 있는 YAML option으로 만들지 않고
항상 코드에서 검사한다.

초기 version은 legacy production을 따라 static SCF, RPBE-D3(BJ), `NELM=200`, `EDIFF=1e-4`,
Monkhorst-Pack, OC20 minimal POTCAR만 허용한다. KPAR `auto/fixed`, VASP relaxation,
다른 XC는 구현하지 않는다. 필요할 때 별도 protocol과 회귀 시험으로 추가한다.

### 25.2 `configs/workflows/tower_vasp/energy_force.yaml`

검증 campaign 정책만 둔다.

```text
schema_version
campaign_id
source:
  static_structure_path
  trajectory_paths: {H, O, OH, OOH}
  campaign_tags_path
  source_pbc
sampling:
  base_seed
  datapoints_per_adsorbate: {H: N_H, O: N_O, OH: N_OH, OOH: N_OOH}
reading:
  maximum_cached_row_groups
  maximum_row_group_uncompressed_bytes
comparison:
  sevennet_method_id
  vasp_protocol_id
  pbc
metrics:
  force_direction_min_norm_eV_A
report:
  figure_width_in
  figure_height_in
  dpi
  marker_size_pt2
  marker_alpha
  axis_padding_fraction
  minimum_energy_per_atom_axis_span_eV
  minimum_force_axis_span_eV_A
  maximum_force_plot_points_per_tag
```

row-group 수는 `ceil(sqrt(N))`, group quota는 정확히 N으로 합쳐지게 자동 계산한다. group 안에서는
아직 쓰지 않은 surface를 균등 선택하고, 그 surface의 configuration 하나와 그 configuration의
실제 `n_frames` 범위에서 frame 하나를 각각 균등 선택한다. 이 정책은 끌 수 있는 mode로 만들지
않고 코드와 회귀시험의 현재 계약으로 둔다.
전체/tag/원소/흡착종별 metric도 1차 결과 schema의 고정 계약이므로 on/off boolean을 만들지 않는다.
`screened_out`, 0-frame, anomaly 구조는 결과에서 제외하고 다음 고유 surface로 자동 보충한다.
모든 row-group을 소진해도 흡착종별 정상 목표를 채우지 못하면 shortfall 결과를 쓰지 않고 오류로
중단한다. 실제 SevenNet/VASP SCF 수는 `datapoints_per_adsorbate` 합과 정확히 같다.
`source_pbc`는 legacy AdsorbateSlab lineage의 TTF를 명시하고 `comparison.pbc`는 확정된 TTT를
명시한다. 둘은 서로 다른 의미이므로 하나의 `pbc` 변수로 재사용하지 않는다.
초기 schema는 comparison TTT와 `rpbe-d3`/`oc20-rpbe-d3-static-v1` 조합만 허용한다. 값은
manifest에 명시하기 위해 YAML에 두지만, 다른 문자열을 비슷한 설정으로 fallback하지 않는다.
다른 PBC/method가 실제로 필요하면 새 protocol ID와 회귀 시험으로 지원 범위를 넓힌다.

`datapoints_per_adsorbate` mapping의 key가 사용자가 선택한 흡착종이다. `trajectory_paths`에는
그 key가 모두 존재해야 하며, 현재 기본 설정은 H/O/OH/OOH를
모두 요구하며 4종 전용 campaign ID와 새 immutable bundle을 만든다. 과거 H/O/OH pilot bundle에
OOH row를 뒤늦게 append하지 않는다.

그림 크기, DPI, marker 값은 물리 상수는 아니지만 출력 재현성과 사용자 조절 대상이므로 코드에
숫자로 박지 않는다. 축 padding/최소 span과 tag별 force plot 최대 점 수도 같은 section에서 관리한다.
점을 줄여야 하면 tag별로 `(frame_id, atom_index, Cartesian component)`의 안정적 hash 순서로 잘라 같은
입력에서 항상 같은 점을 그린다. 이는 그림만 줄이며 metric은 성공한 전체 force를 사용한다.
범위를 벗어난 alpha/DPI는 YAML load에서 거부한다. 1차 구현의 출력은 PNG
하나만 지원하며 실제 요구가 생기기 전 PDF/SVG mode를 option으로 만들지 않는다. anomaly audit
그림도 별도 option으로 끄지 않는다. audit 성공 row가 없으면 빈 그림을 만들지 않고 sidecar에
`not_generated: no_rows`를 기록한다.

### 25.3 `configs/workflows/tower_vasp/nurion.yaml`

서버와 대량 실행 값만 둔다.

```text
schema_version, policy_snapshot_date
runtime:
  python_executable
  module_loads
  vasp_binary_environment_variable
  potcar_root_environment_variable
  mpi_launcher
  mpi_arguments
pbs:
  account, controller/worker job prefix, job name maximum length
controller:
  select, ncpus, mpiprocs, ompthreads, placement,
  queue candidates, per-user limits, reserve, walltime, polling, lease, resubmit margin,
  submission recovery grace/polling
worker:
  lease, heartbeat, max attempts, tasks per worker,
  minimum remaining walltime, initial task duration estimate, task timeout,
  process polling interval, terminate 뒤 kill 전 grace
queues:
  enabled, architecture, select, ncpus, mpiprocs, ompthreads,
  walltime, max active/running, placement
artifacts:
  keep successful input/light output
  gzip OUTCAR
  gzip vasprun.xml
  gzip compression level
  OUTCAR/stdout/stderr tail line counts
  keep failed work directory
  remove WAVECAR/CHGCAR after success
bundle_validation:
  maximum_archive_members
  maximum_uncompressed_bytes
```

legacy 값은 초기 YAML 주석과 함께 옮기되 production 직전 실제 `qstat -Qf`와 ACL을 다시 확인해
snapshot 날짜를 갱신한다.

`mpi_launcher`는 실행 파일 경로, `mpi_arguments`는 token list로 읽는다. 임의의 shell command
template 한 문자열을 `shell=True`로 실행하지 않는다. module 이름과 환경변수 이름도 각각
검증하고, 값이 없으면 다른 binary/Python으로 fallback하지 않고 preflight에서 중단한다.
PBS script에 넣는 account/queue/module/path도 허용 문자와 절대경로를 검증한 뒤 shell quoting한다.
VASP subprocess의 `shell=False` 원칙과, PBS가 본질적으로 shell script라는 사실을 혼동하지 않는다.

`python_executable`과 `conda_environment`를 동시에 설정해 서로 다른 환경을 가리키게 하지 않는다.
실행 정본은 명시적 Python executable 하나이며, 환경 이름·`sys.prefix`·실제 package version은
preflight provenance로 측정한다. 필요한 core/`validation` dependency 범위는 wheel metadata에서
읽어 검사하고 누리온 YAML에 같은 version 문자열을 복사하지 않는다.
환경변수는 최초 preflight에서 경로를 찾기 위한 입구일 뿐이다. controller/worker는 qsub가 login
환경을 그대로 전달한다고 가정하지 않고 campaign의 `runtime_snapshot.yaml`을 읽는다. 실행 직전
binary/POTCAR identity가 snapshot과 달라졌으면 다른 설정으로 계속하지 않고 중단한다.

서로 연관된 시간값도 개별 양수 검사로 끝내지 않는다. task lease는 heartbeat 간격보다 충분히
길어야 하고, controller resubmit margin은 controller walltime보다 짧아야 하며, worker가 새 task를
가져오기 위한 최소 잔여시간은 해당 queue walltime보다 짧아야 한다. 이 관계가 깨지면 YAML load
단계에서 오류를 내 계산 중복이나 영구 정지를 막는다.

archive member 수와 총 비압축 크기 상한도 서버 운영값이므로 YAML에 둔다. 안전한 추출 함수는
상한을 검사한 뒤에도 절대경로, `..`, symlink, hardlink를 무조건 거부한다. 후자의 네 조건은
보안 불변조건이므로 끌 수 있는 boolean option을 만들지 않는다.

### 25.4 기존 YAML을 그대로 재사용할 값

- SevenNet device/FlashTP/OOM/batch: `configs/calculations/execution.yaml`
- natoms별 실행 bucket: `assets/lookups/execution_batch_profiles.yaml`
- method/model artifact: `configs/methods/calculation_methods.yaml`
- anomaly code 1–4 threshold: `configs/adsorption/anomalies.yaml`

Tower YAML에 이 값들을 복사하지 않는다. root config가 기존 immutable config를 한 번 읽어
필요한 함수에 전달한다.

`frozen=True`만으로 내부 `dict`와 `list`가 자동으로 immutable해지는 것은 아니다. queue mapping,
POTCAR variant, adsorbate 목록 같은 중첩 값도 `tuple`과 `MappingProxyType`으로 바꾸고 `to_dict()`가
새 복사본을 반환하게 한다. 그렇지 않으면 실행 중 누군가 nested mapping을 바꿔 manifest와 실제
계산이 달라질 수 있다.

### 25.5 YAML에 넣지 않을 값

- 원자 좌표가 3차원이라는 사실
- tag 0/1/2의 의미
- `CalculationTask.SINGLE_POINT_WITH_FORCES`
- SHA256 알고리즘과 Parquet schema version
- OSZICAR/OUTCAR 문법과 정상 종료 marker
- permutation 역변환 식
- `frame_id`, calculation ID, run ID의 조합 규칙
- file/directory 이름과 failure stage의 정식 enum 문자열
- archive를 풀기 전에 읽는 `nurion.yaml` 한 member의 1 MiB bootstrap 상한

이들은 조절할 물리 상수가 아니라 코드와 저장 schema의 정의다.
bootstrap 상한은 그 값을 담을 YAML 자체를 안전하게 읽기 **전**에 필요하므로 같은 YAML로
옮길 수 없다. 일반 archive member 수/비압축 크기 상한은 읽어 낸 `nurion.yaml` 값을 사용한다.

## 26. ID와 재현성

`frame_id`는 사람이 읽을 수 있게 `surface_id`, adsorbate, source, `config_idx`, `frame_index`를
조합한다. heuristic/random처럼 서로 다른 source가 같은 `config_idx`를 가질 수 있으므로 source를
생략하지 않는다.
archive에는 frame별 optimizer step이 없으므로 이름에 `step`을 쓰지 않는다. source row 번호는
Parquet 재작성 시 바뀔 수 있으므로 ID 재료가 아니라 provenance로만 둔다. ID 문자열만 유일한
정보원으로 쓰지 않고 각 필드를 별도 column으로 저장한다.

VASP `task_id`는 기존 `make_calculation_id()`를 재사용한다.

```text
structure_id = frame_id
task         = single_point_with_forces
case_id      = energy-force-validation
method_id    = rpbe-d3
protocol_id  = oc20-rpbe-d3-static-v1
```

retry attempt는 기존 `make_run_id(task_id, attempt)`로 `run_id`를 만든다. 동일 입력·동일 seed로
다시 준비하면 다음이 같아야 한다.

- 선택된 source/config/frame
- initial/selected positions
- frame/task ID
- SevenNet comparison structure
- manifest의 입력/config hash

생성 시각, 임시 경로, host 이름처럼 당연히 달라지는 provenance는 재현성 비교 대상에서 분리한다.

## 27. 실패·재시작·동시성 계약

1. prepare는 기존 output directory를 덮어쓰지 않는다.
2. bundle은 임시 파일 → 재검증 → `os.replace` 순서로 commit한다.
3. queue 등록은 같은 task ID를 두 번 허용하지 않는다.
4. worker claim은 원자적 directory 생성으로 보호한다.
5. controller launcher는 PBS 시작 즉시 job-ID receipt를 원자적으로 남긴다.
6. artifact와 result part가 검증 완료된 뒤에만 task를 done으로 표시한다.
7. result commit 뒤 queue update 전에 죽은 경우 기존 part를 검증해 done 상태만 복구한다.
8. failure part commit 뒤 requeue 전에 죽은 경우 같은 attempt를 다시 실행하지 않고, 검증한 failure를
   기준으로 attempt를 정확히 한 번만 증가시킨다.
9. worker가 죽으면 heartbeat가 끊긴 lease만 회수한다.
10. 같은 task의 retry는 같은 input hash를 가져야 하며 attempt별 work directory를 쓴다.
11. 미수렴과 process failure와 parser failure를 서로 다른 상태로 저장한다.
12. controller가 죽어도 worker는 자신의 task를 끝내고 part를 남길 수 있다.
13. finalize는 모든 terminal task를 확인하고 누락/중복을 오류 또는 failure table로 명시한다.

같은 오류를 무한히 반복하지 않는다. 또한 convergence를 위해 INCAR를 자동 변경하는 fallback은
두지 않는다. 그렇게 하면 서로 다른 protocol 결과가 같은 parity dataset에 조용히 섞인다.

## 28. 시험과 구현 순서의 상세화

### Phase 1 — config와 VASP 단일 계산

1. 새 YAML 3개와 기존 config/registry source 4개를 묶는 immutable config
2. POSCAR 원소 stable sort와 inverse permutation
3. left-handed basis 교환을 prepare에서 한 번만 수행하고 두 engine이 같은 comparison cell 사용
4. POSCAR write/read Cartesian round trip tolerance
5. exact INCAR/KPOINTS snapshot
6. fake POTCAR tree를 이용한 variant/order/hash 시험
7. E0/F/full force parser와 미수렴 판정
8. nested config까지 immutable한지 시험
9. 새 VASP/workflow YAML이 wheel `data-files`에 포함되는지 시험
10. `matplotlib` 미설치 환경에서도 일반 `import arcas.workflows`가 성공하는지 시험

완료 조건: 인공 구조 한 건에서 입력 → fake VASP output → 원래 atom order force 복원이 정확히
일치한다.

### Phase 2 — source trajectory와 현재 서버 prepare

1. H의 작은 row subset으로 schema/복원 시험
2. O, OH에도 같은 repository 적용
3. `atom_index`/`mobile_atom_index`가 섞인 인공 row도 정확히 복원
4. OH campaign tag sidecar 우선순위와 `tag_source`
5. 선택 row-group 외에는 읽지 않는지 spy/mock 시험
6. 같은 seed의 frame selection 완전 일치와 adsorbate 순서 독립성
7. anomaly frame 제외와 다음 고유 surface 자동 보충
8. 고정 검사 상한 없이 목표 충족 또는 전체 row-group 소진으로 끝나는지 확인
9. TTT comparison copy와 YAML source PBC provenance
10. 기존 CalculationExecutor로 SevenNet full force
11. bundle atomic write/checksum과 tar path traversal 거부

OOH도 H/O/OH와 같은 repository로 통합 시험하며 별도 임시 reader를 만들지 않는다.

### Phase 3 — queue와 누리온 fake campaign

1. append-only queue와 atomic claim
2. lease/heartbeat/recovery
3. run별 atomic result part와 worker별 append log
4. PBS rendering/qstat parser
5. fake VASP executable로 worker 2개 동시 실행
6. result commit 뒤 queue update 전 강제 종료 후 중복 VASP 없이 복구
7. retry attempt별 work directory 분리
8. controller 재시작, 중복 제출 방지와 finalize idempotency
9. qsub 성공 직후 submission write 실패를 주입해 receipt 복구와 ambiguous 중단 확인
10. fake pair로 metric sidecar와 parity plot 생성, x/y 동일 축 범위와 normal/anomaly 분리 확인
11. bootstrap process에 다른 ARCAS version이 import돼 있어도 submission child가 bundle wheel을
    사용하는지 확인

완료 조건: 같은 task가 두 번 실행되지 않고, 일부 worker를 강제 종료해도 최종 success/failure
수가 정확하다.

### Phase 4 — 실제 누리온 preflight

1. 현재 queue/ACL/runtime/POTCAR 확인
2. 구조 1건 VASP 실행
3. POSCAR/POTCAR 순서, E0/F/force, artifact 확인
4. 2 worker 소규모 실행
5. 설정/hash가 보고서에 남는지 확인
6. 누리온 validation plotting dependency preflight

이 단계를 통과하기 전에 50점 campaign을 제출하지 않는다.

### Phase 5 — 1차 energy-force campaign

- 흡착종당 normal 50점
- campaign 전체 anomaly code별 최대 5점
- 과거 H/O/OH pilot과 별도로 H/O/OH/OOH를 포함한 새 production campaign 생성
- normal primary parity와 anomaly audit를 분리해 보고

## 29. 사용자 확정 사항 A/A/A

2026-08-11에 사용자가 다음 세 항목을 모두 A로 확정했다.

### 선택 1 — source에서 `screened_out`인 configuration

- **A (확정):** normal parity와 anomaly audit 모두에서 제외하고 제외 수만 기록한다. Legacy가
  이미 source 실패/선별 제외로 판단한 구조를 모델 정확도 표본으로 되살리지 않는다.

### 선택 2 — 누리온에 전달할 ARCAS code 형태

- **A (확정):** exact wheel을 tgz 안에 포함한다. 표준 packaging과 hash 검증이 쉽다.

### 선택 3 — legacy에서 생략한 `EDIFF`

- **A (확정):** 현재 VASP 기본값과 같은 `EDIFF=1e-4`를 YAML에 명시한다. 현재 legacy 유효값과
  같으면서 protocol이 VASP 암묵적 기본값에 의존하지 않는다.

따라서 구현 코드에 B 경로를 미리 만들어 두지 않는다. 향후 정책이 실제로 바뀔 때 schema와
회귀 시험을 함께 추가한다.

## 30. 비판적 설계 검토 결과

### 30.1 기존 계획에서 발견해 수정한 버그 가능성

| 위험 | 그대로 구현했을 때 문제 | 계획 수정 |
|---|---|---|
| PBS 동기 반환 | `run_energy_force_validation()`이 최종 tgz를 즉시 반환할 수 없음 | 제출 후 campaign path를 반환하고 controller가 비동기 finalize |
| prepare/run artifact 불일치 | prepare는 tgz를 반환하는데 run 인자가 directory이면 공개 API가 서로 연결되지 않음 | run은 `bundle_path`와 명시적 `campaign_parent_directory`를 받음 |
| controller/finalize 결합 | `energy_force_run ↔ controller` import cycle 또는 generic controller의 mode 의존 | `energy_force_finalize.py`를 분리하고 launcher가 순서대로 호출 |
| controller 정상 종료 의미 | self-resubmit도 exit 0이라 미완성 campaign을 finalize할 수 있음 | `complete`/`resubmitted` 반환을 구분하고 complete만 finalize |
| qsub 성공/기록 전 crash | job은 존재하지만 submission 파일이 없어 controller를 중복 제출할 수 있음 | qstat + controller receipt로 복구하고 불명확하면 재제출 대신 ambiguous 중단 |
| 가벼운 column 전수 scan | H/O/OH/OOH 약 1.6억 행을 매번 읽음 | stratified row-group-aware sampling으로 선택 group만 읽음 |
| source full SHA256 | 174 GB를 식별용으로 다시 전수 read | source metadata + 선택 frame content hash, 외부 checksum이 있을 때만 추가 |
| source PBC 부재 | Parquet에 PBC column이 없어 “원본 PBC”를 복원할 수 없음 | `source_pbc`를 YAML에 명시하고 comparison TTT와 분리 |
| OH campaign tag 차이 | 11 slab/22 sidecar row의 anomaly/tag별 force grouping이 바뀜 | campaign tag sidecar 우선, `tag_source` 저장 |
| 원자 단순 concatenate | static/mobile index가 suffix라는 우연에 의존 | 실제 `atom_index`와 `mobile_atom_index`로 full array 구성 |
| VASP에서만 cell handedness 보정 | SevenNet과 VASP가 동등하지만 배열 표현이 다른 cell을 볼 수 있음 | prepare에서 보정한 comparison 복사본 하나를 두 engine이 공유 |
| anomaly 탐색으로 I/O 증가 | 제외된 anomaly를 대신할 정상 구조가 필요함 | 같은 group의 다음 고유 surface를 먼저 쓰고 부족할 때만 추가 group을 읽음 |
| anomaly가 계산에 섞임 | 정상 parity 목표 수와 실제 SCF 모집단이 달라짐 | sampling에서 제외하고 종류별 count만 audit에 기록 |
| RNG adsorbate 순서 의존 | OOH 추가 시 기존 H/O/OH 표본이 바뀔 수 있음 | adsorbate별 안정적 seed stream, Python `hash()` 금지 |
| RNG algorithm 암묵값 | NumPy의 미래 기본 generator 변경 시 같은 seed 표본이 달라질 수 있음 | `PCG64`를 명시하고 NumPy version 기록 |
| frame ID에서 source 누락 | heuristic/random의 같은 `config_idx`가 충돌할 수 있음 | `(surface, adsorbate, source, config, frame)` 다섯 필드 사용 |
| retry workdir 재사용 | 이전 OUTCAR/OSZICAR가 새 attempt parser에 섞임 | `attempt-<N>` 별도 directory |
| result/queue crash window | part 저장 후 done 전에 죽으면 같은 VASP를 재실행 | 기존 part의 ID/hash 검증 후 queue 상태만 복구 |
| 긴 ID를 파일명으로 사용 | calculation/run ID가 Lustre filename 제한을 넘을 수 있음 | 공통 `text_sha256`을 filesystem path에 사용하고 원문 ID는 row에 보존 |
| shell command template | quoting 오류와 command injection, 다른 binary 선택 가능 | launcher 경로 + argument token, `shell=False` |
| login 환경의 PBS 전파 가정 | worker에서 VASP/POTCAR 환경변수가 사라지거나 다른 경로를 볼 수 있음 | preflight의 `runtime_snapshot.yaml` 절대경로·identity를 모든 job이 사용 |
| tgz path traversal | 악성/손상 archive가 campaign 밖 파일을 덮을 수 있음 | 절대경로/`..`/link 거부 후 빈 directory에 추출 |
| wheel의 새 YAML 누락 | source tree에서는 되지만 누리온 wheel에서 config를 못 찾음 | `pyproject.toml data-files` 갱신 시험 + 명시적 `ARCAS_CONFIG_ROOT` |
| wheel 설치 뒤 구 code 실행 | 같은 Python process의 `sys.modules`에 누리온 기존 ARCAS가 남을 수 있음 | campaign site-packages를 지정한 새 process에서 내부 submit 함수 실행 |
| plotting import 전파 | report를 module top-level에서 import하면 일반 workflow import도 matplotlib를 강제 | `validation` extra + report 함수 내부 lazy import + preflight |
| parity plot 누락 | 정형 Parquet만 만들면 원래 deliverable인 SevenNet–DFT plot이 없음 | 전용 report 함수와 YAML, finalize 호출, smoke test까지 연결 |
| bundle 함수와 shell 중복 | Python과 `package_for_nurion.sh`의 tar 규칙이 갈라질 수 있음 | shell packager 삭제, `create_nurion_bundle` 한 곳만 사용 |
| YAML atomic writer 중복 | manifest/submission/snapshot마다 temp-write 규칙이 달라질 수 있음 | storage의 `write_atomic_yaml` 한 함수로 통일 |
| shallow frozen config | frozen dataclass 안의 dict/list는 여전히 변경 가능 | tuple/`MappingProxyType`까지 적용 |
| frame step 오명 | archive에 optimizer step이 없는데 step으로 저장 | 전부 `frame_index`로 명명하고 `n_steps`는 별도 provenance |
| OOH 뒤늦은 append | immutable bundle/checksum과 ID가 깨짐 | H/O/OH pilot과 OOH 포함 최종 campaign을 별도 ID로 생성 |

### 30.2 코드 대원칙 점검

| 원칙 | 판정 | 근거 |
|---|---|---|
| 구현 전 상의 | 충족 | 현재는 MD 설계만 수정했고 Python/YAML은 아직 만들지 않음 |
| 실제 ARCAS 코드로 시험 | 충족 예정 | `AtomicStructure`, `CalculationExecutor`, anomaly, ID, Parquet writer를 직접 호출하는 시험 |
| 한국어 설명 | 충족 예정 | 공개/복잡 함수에 `입력값/기능/반환값/오류/주의`와 설계 이유 기록 |
| 물리 상수 하드코딩 금지 | 충족 | INCAR/KPOINTS/POTCAR/tolerance/PBC/quota/time/resource는 YAML |
| 중복 함수 금지 | 충족 | VASP 고유 기능 외에는 기존 writer/executor/anomaly/checksum/ID/Parquet 사용 |
| 불필요한 mode 삭제 | 충족 | static RPBE-D3(BJ), KPAR 미설정, PBS만 구현; VASP relax/Slurm/다른 XC 없음 |
| 용어 혼동 방지 | 보완 완료 | `frame_index`, E0/F 명시, 두 PBC 구분, permutation 방향 명시 |
| 직관적 이름 | 보완 완료 | 아래 30.4에서 최종 이름을 별도 점검 |
| 실행 환경 고정 | 충족 예정 | unit은 repo `.venv`, legacy Parquet/SevenNet prepare는 `multi`, 누리온은 YAML의 검증 환경 |

### 30.3 하드코딩 점검

YAML에 있어야 할 값은 다음과 같이 모두 소유 위치가 있다.

- VASP 물리값: `oc20_rpbe_d3_static.yaml`
- source 경로/PBC/tag sidecar, seed/quota/scan 상한/cache: `energy_force.yaml`
- PBS queue/resource/lease/heartbeat/timeout/artifact: `nurion.yaml`
- archive 추출 상한: `nurion.yaml`
- parity plot 크기/DPI/marker: `energy_force.yaml`
- SevenNet 실행값: 기존 `execution.yaml`
- anomaly tolerance: 기존 `anomalies.yaml`
- method/model artifact: 기존 `calculation_methods.yaml`

다음은 하드코딩 위반이 아니라 schema/알고리즘 정의라 코드에 남긴다.

- 좌표와 force가 3성분이라는 사실
- ARCAS tag 0/1/2 의미와 anomaly code 0–4
- static calculation이 `single_point_with_forces`라는 task 이름
- E0/F/OUTCAR 문법, SHA256, Parquet/tar schema version
- bundled `nurion.yaml`을 최초로 읽기 위한 1 MiB bootstrap 보안 상한
- atom permutation 역변환과 append-only commit 순서
- attempt가 1부터 시작하고 ID 필드를 `__`로 연결하는 기존 ARCAS 규칙

검토 결과 Python에 남겨야 할 새로운 물리 숫자는 없다. `NELM=200`, `EDIFF=1e-4`, `ENCUT=350`,
KPOINT multiplier 40, force 방향 threshold, cell volume tolerance까지 YAML에 둔다. 반대로 finite
좌표 검사처럼 항상 지켜야 하는 안전조건은 끌 수 있는 YAML boolean으로 만들지 않는다.

### 30.4 함수명·변수명 점검

최종적으로 유지할 이름:

- 공개: `prepare_energy_force_validation`, `run_energy_force_validation`
- 내부 제출/완료: `submit_energy_force_validation_campaign`, `finalize_energy_force_validation`
- 보고서: `write_energy_force_parity_plots`
- VASP: `write_vasp_single_point_inputs`, `run_vasp_single_point`,
  `parse_vasp_single_point`, `build_potcar_snapshot`, `make_right_handed_cell_copy`
- source: `candidate_row_group_count`, `read_candidate_row_group_metadata`,
  `read_candidate_rows_from_group`, `reconstruct_frame`,
  `select_energy_force_frames`, `make_energy_force_frame_id`
- filesystem key: 공통 `arcas.config.text_sha256`
- atomic document: `write_atomic_yaml`
- HPC: `run_tower_vasp_controller`, `run_tower_vasp_worker`,
  `query_nurion_jobs`, `submit_nurion_job`

모호해서 수정한 이름:

- `resolve_potcar_snapshot` → `build_potcar_snapshot`: “resolved”라는 중간상태 용어를 제거
- `sort_permutation` → `poscar_to_arcas_atom_index`
- `inverse_permutation` → `arcas_to_poscar_atom_index`
- `frame_step` → `frame_index`
- `command` → `command_tokens`
- `config` → 문맥에 따라 `tower_config`, `validation_config`, `anomaly_config`, `protocol`
- `atom_mask` → `selected_atoms_mask`
- `direction_min_norm` → `direction_min_force_norm_eV_A`

`NurionConfig`는 `tower_vasp_config.py` 안에서 누리온 실행 전체를 뜻하므로 충분히 직관적이다.
`TowerVaspNurionConfig`처럼 위치 정보를 class 이름에 다시 반복하지 않는다. `run_...`은 PBS 완료까지
동기 실행한다는 뜻이 아니라 **누리온 campaign을 검증하고 제출한다**는 점을 docstring과 반환값에
명시한다.

### 30.5 import 방향 점검

계획된 package edge는 다음 단방향뿐이다.

```text
calculations.vasp  → config, structures
properties         → config, structures
storage            → calculations, config, structures
workflows          → adsorption, calculations, properties, storage, structures
scripts            → workflows
```

모듈 내부도 다음처럼 순환이 없다.

```text
energy_force_run      → config, sampling, bundle, queue, pbs, lower packages
energy_force_sampling → storage record, adsorption anomaly
tower_vasp_worker     → queue, calculations.vasp, storage
tower_vasp_controller → queue, pbs
energy_force_report   → config [matplotlib은 함수 내부 lazy import]
energy_force_finalize → bundle, report, properties, storage
```

`tower_vasp_controller`는 `energy_force_run/finalize`를 import하지 않고, generated launcher가
controller 성공 뒤 finalize를 호출한다. `calculations.vasp`는 storage/workflows를 모르며,
repository는 workflows를 모른다. 새 symbol은 정의한 module에서 직접 import하고, 공개 함수 두
개만 기존 `arcas.workflows.__init__`에서 재수출한다. 새 facade 양방향 예외는 필요 없다.
`energy_force_report`도 storage에서 직접 조회하지 않으며 finalize가 pair/metric을 인자로 넘긴다.
따라서 report 때문에 `properties ↔ workflows` 또는 `storage ↔ workflows` 역방향 edge가 생기지
않는다.

### 30.6 구현 후에만 완전히 제거할 수 있는 잔여 위험

설계를 고쳐도 다음은 실제 fixture/preflight로 확인해야 한다.

1. 누리온 VASP version별 OSZICAR/OUTCAR 종료 문구 차이
2. 현재 queue ACL·walltime·module/MPI binary와 POTCAR tree
3. PyArrow version별 predicate pruning 성능과 list column decoding memory
4. SevenNet RPBE-D3와 VASP RPBE-D3(BJ)의 실제 한두 구조 energy/force scale
5. controller qstat 조회와 qsub 사이의 queue-limit race
6. OOH의 추가 `campaign` 열과 ARCAS `trajectory_campaign` provenance 회귀
7. 표본 수가 수만 건으로 커졌을 때 task당 Parquet part의 Lustre metadata 비용
8. 누리온 Lustre에서 directory `fsync`, atomic rename, lease heartbeat의 실제 관측 동작

이 항목들은 현재 계획의 계층 오류는 아니지만 fake test와 누리온 1–2건 preflight를 건너뛰면
production bug가 될 수 있다. 따라서 Phase 4 통과 전 50점 campaign 제출 금지는 유지한다.

### 30.7 최종 판정

- 현재 계획에서 확인되는 package/module 양방향 import는 없다.
- 같은 기능을 의도적으로 두 번 만드는 지점은 제거했다. checksum, atomic YAML, Parquet part,
  structure writer, SevenNet executor, anomaly 판정, calculation/run ID는 각각 한 정본만 사용한다.
- 새 물리값·tolerance·표본/자원/시간값은 소유 YAML이 정해져 있다. 코드에 남는 숫자는 차원,
  schema, tag/code, bootstrap 보안 상한처럼 사용자가 조절할 물리 parameter가 아닌 정의뿐이다.
- 함수·변수명은 `resolved`, `step`, `energy`, `config`, `command`처럼 문맥이 빠진 이름을 제거했고,
  source/comparison PBC와 POSCAR/ARCAS index 방향도 이름으로 구분한다.
- 최초 구현 범위 밖인 adsorption-energy/surface-energy mode, VASP relaxation, Slurm, 다른 XC,
  PDF/SVG report option은 만들지 않는다.

따라서 **설계 단계 기준으로는 구현을 시작해도 된다**. 다만 이는 무버그 보장이 아니다. Phase
1–3의 fake/회귀 시험과 Phase 4의 누리온 실제 1–2건 검증을 통과해야 production-ready로 판정한다.
현재 사용자가 추가로 결정해야 하는 major 설계 항목은 없으며, 4종 최종 campaign 입력도 모두
준비되어 있다.
