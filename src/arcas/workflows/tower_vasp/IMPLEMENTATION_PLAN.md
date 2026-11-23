# ARCAS Tower VASP 구현 현황과 실행 계약

## 2026-09-04 generic single-point worker 입력 계약 보강

흡착에너지 파일럿 50건은 controller·queue·finalize까지 정상 작동했지만, VASP 입력 작성
전에 모두 `source_to_comparison_cell_basis_permutation` 열을 찾지 못해 실패했다. 기존
energy-force prepared row는 비교 목적을 드러내는 `source_to_comparison...`을 쓰고, 새
generic prepared row는 출처 독립 계산 의미의 `source_to_calculation...`을 쓰는데 worker가
전자의 이름을 직접 알고 있었던 것이 원인이다. VASP 실행이나 물리 protocol의 문제는 아니며
실제 VASP process는 시작되지 않았다.

두 prepared schema의 저장 용어는 각각의 문맥을 보존한다. 대신 storage의
`source_to_vasp_cell_basis_permutation_from_prepared_row`가 두 입력 이름을 실제 VASP cell로
가는 하나의 순열로 변환하고, worker는 이 공통 값만 사용한다. 기존 공개 VASP 입력 API와
`VASP_RESULT_SCHEMA` v3의 comparison 이름은 과거 energy-force 결과 호환을 위해 바꾸지
않는다. 입력 필드가 없거나 두 개가 동시에 있으면 추측하지 않고 즉시 거부한다.

재발 방지는 공개 generic bundle 생성부터 압축 해제, queue claim, worker 입력 작성, fake VASP
parse, 결과 저장, queue done까지 이어지는 회귀 시험으로 고정한다. identity 순열만으로 생길 수
있는 허위 통과를 막기 위해 실제 left-handed source에서 나온 `(1, 0, 2)` 순열이 raw result까지
보존되는지도 확인한다. 기존 energy-force worker 시험도 함께 유지한다. 이 수정은
controller·queue·heartbeat·lease 및 INCAR/KPOINTS/POTCAR를 변경하지 않는다.

## 2026-08-16 v5 복구·운영 안전 계약

이 절이 아래 v4 및 v2 기록보다 우선합니다. v4 Production은 VASP 계산 자체는
`done=11,974`, `failed=25`까지 진행했지만 controller가 실행 중 queue directory 네 곳을
서로 다른 시각에 읽어 정상 상태 이동을 중복으로 오인해 종료했습니다. Worker 1건이
`claimed`로 남았고 finalize는 실행되지 않았습니다. 기존 campaign과 약 905 GB의 실패
`vasp.stdout`은 진단이 끝날 때까지 삭제하지 않습니다.

### 현행 수정 사항

- 실행 중 `counts()`는 `terminal > claimed > pending` 우선순위로 순간적인 상태 중복을
  정규화합니다. 서로 전이할 수 없는 `done`/`failed` 중복만 손상으로 거부합니다.
- finalize 직전에는 `validate_terminal_task_ids()`가 pending/claimed 부재, terminal 중복 부재,
  등록 task ID 집합과 SHA256 일치를 엄격히 검사합니다. Generic single-point finalize는 이
  done/failed ID 집합을 normalized 결과와 각각 대조하며, 기존 `validate_terminal()`은 호환용
  개수 view만 반환합니다. 실행 중 근사 집계를 최종 검증에 재사용하지 않습니다.
- `claim()`의 pending file이 다른 worker에게 먼저 이동된 TOCTOU는 정상 경쟁으로 보고 다음
  task를 찾습니다.
- 공개 `resume-campaign`은 기존 `runtime/arcas_source`, `runtime/hpc.yaml`, 최초 runtime
  snapshot을 덮어쓰지 않습니다. 새 코드와 YAML을 `generation-0002`처럼 별도 보존하고 PBS
  script가 정확한 generation 경로를 환경변수로 받습니다.
- 재개 전 같은 campaign의 controller/worker job이 하나라도 활성 상태면 중단합니다.
  만료 claim은 사용자가 `retry` 또는 `fail`을 명시해야 합니다. `fail`은 계산 재시도 없이
  인프라 실패 audit을 먼저 저장한 후 terminal failed로 옮깁니다.
- 예상하지 못한 controller/finalize 예외는 별도 failure receipt를 남기고
  `maximum_automatic_restarts` 횟수까지만 후속 controller를 제출합니다. 한도 소진 후에는
  공개 `resume-campaign`이 필요합니다. 정상 walltime handoff는 이 횟수를 소비하지 않습니다.
- 모든 PBS shell은 `ulimit -c 0`과 `PYTHONDONTWRITEBYTECODE=1`을 사용합니다. Source hash 검증은
  혹시 생긴 `__pycache__`만 제외하고 tracked source의 추가·누락·byte 변경은 계속 거부합니다.
- VASP stdout은 pipe를 끝까지 drain하여 계산을 막지 않되, YAML이 지정한 head와 circular
  tail만 남깁니다. 파일 크기는 `maximum_retained_stdout_bytes` 이하입니다.
- 실패 audit 이후 `vasp.stdout`만 삭제하거나 task work directory 전체를 삭제하는 두 옵션을
  제공합니다. 둘 다 기본값은 `false`이며 현재 v4 복구에서도 삭제하지 않습니다.
- schema 3에 있었으나 코드가 실제로 읽지 않았던 `outcar_tail_lines`, `stdout_tail_lines`,
  `stderr_tail_lines`, `keep_failed_work_directory`는 제거했습니다. 새 누리온 YAML은 schema 4입니다.
- Recovery의 Python/MPI 경로 비교는 문자열이 아니라 `Path.resolve()` 결과를 사용합니다.
  누리온 module symlink와 최초 preflight가 기록한 실제 경로가 같은 파일이면 변경으로 오탐하지
  않습니다.
- Git origin은 `git remote get-url` 대신 Git 1.x도 지원하는
  `git config --get remote.origin.url`로 읽습니다. 따라서 `runtime.git_executable` 같은 새 설정을
  추가하지 않고도 누리온 기본 Git 1.8에서 recovery checkout 검증이 가능합니다.

현재 v4 campaign 회수 명령은 다음과 같습니다.

```bash
arcas-tower-vasp resume-campaign \
  --campaign <existing-v4-campaign> \
  --hpc-config /scratch/r935a05/02_GEN/01_ARCAS_vasp/02_src/configs/tower_vasp_nurion.yaml \
  --expired-claim-action fail
```

이 명령은 고아 1건을 실패 확정하여 예상 최종 상태를 `done=11,974`, `failed=26`,
`total=12,000`으로 만든 뒤 generation 2 controller가 strict validation과 finalize를 수행하게
합니다. 기존 25건 및 고아 1건을 새 protocol로 재계산하지 않습니다.

검증 상태: conda `multi`에서 ARCAS 전체 시험 247개 통과.

## 2026-08-14 v4 현행 실행 계약

이 절이 아래의 v2 hardening 기록보다 우선합니다. Production v2는 source snapshot 안에
Python bytecode가 생기는 문제로 VASP 실행 전에 중단됐고, v3 bundle은 새 runtime 계약을
도입하면서 제출하지 않습니다. 다음 Production은 새 Git commit으로 만드는 v4입니다.

- bundle YAML(`EnergyForceVaspBundleConfig`, schema 3)은 구조 선택과 bundle 출력만 정의합니다.
- 누리온 runtime/PBS 정책은 bundle 밖의 `tower_vasp_nurion.yaml`
  (`HpcConfig`, schema 3)에서 읽습니다. 공개 제출 API가 이 경로를 필수로 받습니다.
- 제출 때 외부 YAML을 검증한 후 byte-exact로
  `campaign/runtime/hpc.yaml`에 한 번 고정합니다. 같은 campaign에 다른 내용의 YAML을
  다시 전달하면 중단합니다.
- bundle 안의 `configs/hpc_template.yaml`은 필요한 schema와 예시를 전달하는 template일
  뿐, 실행 정본이 아닙니다.
- controller walltime은 12시간입니다. worker는 `norm_skl`, `flat`, `normal`에서 24시간,
  `long`에서 72시간이며 long도 공용 task queue를 소비합니다.
- task 하나의 VASP 실행 제한은 6시간(`task_timeout_s: 21600`)입니다. 출력이 `progress_stall_timeout_s`(30 min) 동안 멈추면 교착으로 보고 infrastructure 재시도로 끊습니다. 다만 PBS 종료 전에
  worker가 확실히 정리할 수 있도록 실제 제한은
  `min(6시간, worker deadline - 900초)`입니다.
- worker는 남은 walltime이 2시간 미만이면 새 task를 claim하지 않습니다. 이미 claim한 task는
  claim 직후 heartbeat와 PBS 실행 provenance가 기록됩니다.
- 계산 자체 실패는 `maximum_calculation_attempts: 3`, PBS/worker/파일시스템 같은 인프라
  복구는 `maximum_infrastructure_retries: 5`로 서로 분리합니다. 인프라 종료는 계산 실패
  예산을 소비하지 않습니다.
- walltime kill 뒤 WAVECAR/CHGCAR를 이어받지 않고 해당 고정 입력을 새 attempt directory에서
  처음부터 계산합니다. 재시작 파일이 task 간에 섞이는 위험을 피하기 위한 계약입니다.
- subprocess timeout은 단일 launcher만 죽이지 않고 MPI process group 전체를 TERM→KILL
  순서로 정리합니다.
- lease 만료 audit을 먼저 멱등 저장한 뒤 queue 상태를 이동합니다. controller가 두 동작 사이에
  죽어도 claim이 남아 다음 controller가 기록을 다시 완료할 수 있습니다.
- OC20 RPBE-D3의 INCAR/KPOINTS/POTCAR 물리 설정은 이 hardening에서 변경하지 않았습니다.

현행 공개 호출은 다음과 같습니다.

```python
run_tower_vasp_campaign(
    bundle_path,
    campaign_parent_directory,
    hpc_config_path,
)
```

```bash
arcas-tower-vasp submit-bundle \
  --bundle <bundle.tgz> \
  --campaign-parent <campaign-parent> \
  --hpc-config <tower_vasp_nurion.yaml>
```

검증 상태: conda `multi`에서 ARCAS 전체 시험 238개 통과.
새 commit과 v4 bundle checksum은 최종 review 및 commit 뒤 인계 문서에 기록합니다.

## 2026-08-14 v2 Production hardening 구현 기록

> 구현 상태: 코드와 단위시험 반영 완료. 아래 A절의 “현재”는 수정 전 문제를 기록한
> 기준선이며, 실제 현행 계약은 C절과 바로 아래 완료 내역입니다. 실행 중인 기존 KNL Pilot에는
> 이 변경을 적용하지 않습니다.

### 구현 완료 내역

- bundle schema v2가 campaign별 `worker_queues`, worker 수명, prepared-frame part 크기와
  선택적 `frame_ids_path`를 읽습니다.
- controller와 worker queue 선택을 분리했고 PBS의 queued/running 한도를 서로 다른 이름으로
  기록합니다. `norm_skl`의 관측 한도는 queued 6, running 3입니다.
- task queue는 64개 hash shard의 `pending/claimed/done/failed` 상태로 전환했습니다. 공용 event
  replay는 없고 worker별 JSONL은 감사 기록으로만 사용합니다.
- prepared frame과 성공 result는 task가 가리키는 part 하나만 직접 읽습니다.
- 누리온 preflight가 Git-tracked `src/arcas` snapshot을 campaign에 고정하며 모든 PBS process가
  실행 전에 snapshot hash를 재검증합니다.
- 결과·실패 row에 queue, KNL/SKL architecture, MPI/OpenMP resource와 실제 node 이름을
  기록합니다. OUTCAR memory 두 종류도 의미가 드러나는 별도 필드로 보존합니다.
- 성공 work directory는 artifact/result commit 뒤 제거하고, 최종 결과에서는 task별 Parquet을
  compact하며 artifact를 `tasks_per_archive` 단위 tar.gz로 묶습니다.

### A. 관측된 현재 상태

- KNL Pilot은 commit `23c303a762998e9d68380499160df2b23f659547`에서 실행 중이며,
  200 task 중 아직 일부만 완료됐다. 이 campaign이 끝나기 전 누리온 checkout을 바꾸지 않는다.
- `norm_skl`은 `-A vasp`, 1 node, 40 MPI rank, 1 OpenMP thread로 제출할 수 있다.
  PBS 관측 한도는 queued 6, running 3이다.
- 현재 controller와 worker는 같은 `queue_candidates`를 사용한다. 따라서 SKL만 후보로 둔
  bundle은 controller가 희소한 SKL 실행 slot을 점유하고 `self_reserve`와 충돌할 수 있다.
- 현재 queue는 claim마다 전체 `events.jsonl`을 replay하고, worker는 task마다 prepared-frame
  dataset 및 기존 VASP result 전체를 다시 읽는다. 200-task Pilot과 달리 12,000-task
  Production에서는 이 반복 I/O를 허용할 수 없다.
- PBS script는 누리온 Git checkout의 `src`를 직접 `PYTHONPATH`로 쓴다. 실행 중 checkout이
  바뀌면 같은 campaign 안에서도 서로 다른 코드가 실행될 수 있다.
- result row에는 PBS job ID만 있고 queue, architecture, MPI rank가 없다. KNL/SKL 결과가
  섞이면 실행 위치별 수치·속도 감사를 할 수 없다.

### B. 구현 범위와 이름

새 top-level package나 불필요한 class를 만들지 않는다. 기존 `configuration`, `runtime`,
`energy_force`, `storage` 책임 안에서 다음만 고친다.

1. bundle YAML의 `nurion.worker_queues`
   - 순서가 queue 우선순위다.
   - 각 항목은 `queue_name`, `maximum_active_worker_jobs`를 가진다.
   - 전역 worker 개수는 두지 않고 queue별 값의 합으로만 결정한다.
2. bundle YAML의 `nurion.maximum_tasks_per_worker`
   - worker 하나의 수명 상한일 뿐, controller 병렬도 계산에는 사용하지 않는다.
3. 공통 누리온 YAML의 `controller.queue_priority`
   - 계산하지 않는 controller가 사용할 queue만 정한다.
4. 공통 누리온 YAML의 queue별 PBS 사실
   - `maximum_queued_jobs_per_user`, `maximum_running_jobs_per_user`로 실제 PBS 의미를
     이름에 드러낸다.
5. bundle YAML의 `selection.frame_ids_path`
   - `null`이면 기존 seeded sampling을 쓴다.
   - 파일이 있으면 명시된 frame ID를 정확한 순서로 선택한다. KNL/SKL paired benchmark에만
     필요한 기능이며 두 selection 구현을 만들지 않는다.
6. bundle YAML의 `storage.prepared_frames_per_part`
   - worker가 12,000-row 전체를 매 task마다 읽지 않도록 입력 part 크기를 설정한다.
7. 누리온 YAML의 `worker.queue_state_shard_count`와
   `artifacts.tasks_per_archive`
   - 물리 상수가 아닌 I/O 정책이며 코드에 숫자를 숨기지 않는다.

### C. 단계별 구현

#### C1. Config와 queue 선택

- `EnergyForceVaspBundleConfig`가 worker queue 계획, worker당 task 상한, 선택적 frame ID 파일,
  prepared-frame part 크기를 immutable하게 읽는다.
- bundle 생성 시 공통 `nurion.yaml`에 campaign별 worker 계획만 합성해 byte-exact snapshot으로
  넣는다. 원본 공통 YAML은 수정하지 않는다.
- controller 제출은 `controller.queue_priority`, worker 제출은 `worker.queue_plan`만 사용한다.
- worker 수는 각 queue의 `maximum_active_worker_jobs`까지 채우되 남은 pending task보다 많이
  새로 제출하지 않는다.
- PBS running 한도는 scheduler가 집행한다. ARCAS는 queued 한도와 campaign별 active 한도를
  사용하며, running 한도를 hard cap처럼 가장하지 않는다.

#### C2. 12,000-task queue

- 공용 append-only event replay를 상태 정본으로 쓰지 않는다.
- `pending/claimed/done/failed`를 hash shard로 나누고 atomic directory/file 이동으로 상태를
  전이한다.
- worker별 audit JSONL은 유지하지만 여러 node가 하나의 공용 JSONL에 append하지 않는다.
- claim은 shard를 순환해 한 directory에 12,000개 파일을 매번 정렬하지 않는다.
- lease recovery, retry attempt 증가, result-commit 뒤 worker 사망 window를 unit test로 고정한다.

#### C3. 직접 입력·결과 조회

- prepared frame을 `prepared_frames_per_part` 단위로 쓰고 task의
  `input_part_reference`에 실제 part 경로를 기록한다.
- worker는 그 part 하나에서 frame ID 하나만 읽는다.
- 성공 VASP result part 이름은 `task_id` hash로 고정한다. 재시작 검사는 그 파일 하나만 읽어
  이미 성공한 task를 재계산하지 않는다.
- finalization에서 task별 VASP/failure part를 compact Parquet으로 합친다.

#### C4. 실행 코드와 KNL/SKL provenance

- 누리온 preflight가 검증한 Git checkout의 tracked `src/arcas` 파일만 campaign `runtime/`에
  원자적으로 복사한다.
- controller/worker PBS script는 Git working tree가 아니라 campaign source snapshot을
  `PYTHONPATH`로 사용한다.
- worker script가 queue 이름, architecture, select, MPI rank, mpiprocs, OpenMP thread를
  명시적 환경변수로 넘긴다.
- 성공 result와 failure record에 실행 queue/architecture/resource 및 compute node 이름을
  기록한다.
- OUTCAR의 memory 문구는 MPI rank 0 기준임을 필드명에 드러내며 PBS job 전체 memory로
  오해하지 않는다.

#### C5. 성공 work와 결과 archive

- artifact와 result가 commit된 성공 task의 `work/<task-hash>`는 queue done 전에 제거한다.
  삭제 중 실패하면 성공으로 위장하지 않고 retry audit에 남긴다.
- final result bundle은 task별 Parquet part를 compact하고, raw artifact는 YAML의
  `tasks_per_archive` 단위 deterministic tar.gz shard로 전부 보존한다.
- 실패 work는 기존 정책대로 누리온 campaign에 남긴다.

### D. 자기검토

#### 수용

1. **Controller/worker queue 분리**: `norm_skl` running 3개 중 controller가 한 자리를 쓰는
   구조를 제거하므로 필수다.
2. **queue별 worker 수**: `flat`은 1 node/job, `normal`은 2 nodes/job이므로 전역 150보다
   queue별 job 수가 정확하다.
3. **동일 frame paired 비교**: 원자 수보다 SCF 난이도가 walltime을 크게 바꾸므로
   frame별 `t_SKL/t_KNL`과 electronic step을 함께 비교한다.
4. **task별 실행 provenance**: architecture 필드를 실제 실행 및 결과 경로에 연결해야 한다.
5. **상태/조회 I/O 수정**: 12,000개 제출 전에 하지 않으면 O(N²) replay·scan이 controller보다
   큰 병목이 된다.
6. **campaign source snapshot**: Git commit을 기록하는 것만으로 실행 중 source 변경을 막을
   수 없으므로 필요하다.
7. **raw artifact shard 보존**: audit 자료는 잃지 않으면서 외부 tgz member 수를 줄인다.

#### 수정 수용

1. **`maximum_running_jobs`를 6→3으로만 변경**: PBS 사실 기록은 3으로 고치되 controller가
   자체 running hard cap으로 사용하지 않는다. queued job을 미리 두어 scheduler가 빈 slot을
   바로 채울 수 있어야 한다.
2. **Memory는 OUTCAR만 사용**: OUTCAR 값은 MPI rank 0 기준이고 PBS 값은 worker job 전체
   high-water다. paired benchmark에서는 worker당 task를 1개로 제한해 둘 다 해석 가능하게 하고,
   저장 필드의 의미를 분리한다.
3. **12 frame benchmark**: 실행 가능성 smoke test에는 충분하지만 속도 일반화에는 부족하다.
   Pilot 200개 완료 후 SCF 난이도를 층화한 paired 표본을 별도 확정한다.

#### 거부

1. **코드 수정 없이 `[norm_skl]` bundle 제출**: controller와 worker 큐가 결합된 현재 코드에서는
   희소한 SKL slot과 handoff reserve가 충돌하므로 거부한다.
2. **전역 `maximum_active_worker_jobs` 하나**: queue별 node/job와 PBS 한도가 달라 의미가
   불명확하므로 거부한다.
3. **현재 5개 Pilot 시간으로 Production 기본값 확정**: 표본 2.5%이고 OH/OOH 완료가 없어
   근거가 부족하므로 거부한다.
4. **기존 실행 중 Pilot에 새 코드를 적용**: immutable campaign 원칙에 어긋나므로 거부한다.

### E. 완료 gate

- config/controller/queue/storage/worker/finalization unit test 통과
- 12,000개 가짜 task를 VASP 없이 등록·claim·done하는 stress test 통과
- 동시 worker가 같은 task를 두 번 claim하지 않음
- prepared-frame lookup과 성공 result recovery가 전체 dataset을 읽지 않음
- KNL-only와 SKL-only PBS script가 각각 지정 queue/resource만 사용
- campaign source snapshot 뒤 원래 Git checkout을 바꿔도 generated worker script 경로가 불변
- result bundle의 raw artifact가 shard archive로 모두 보존되고 member 제한을 통과
- conda `multi`에서 ARCAS 전체 test 통과
- 기존 누리온 Pilot이 끝날 때까지 원격 checkout과 campaign은 수정하지 않음

### F. 로컬 검증 결과

- 환경: `/home/users/sihyun/.conda/envs/multi/bin/python`
- Tower VASP 단위시험: 26개 통과
- ARCAS 전체 시험: 229개 통과
- 12,000-task 임시 queue stress test:
  - 등록 76.074초
  - 한 worker가 12,000건을 연속 claim→done 처리 374.837초
  - 최종 상태: pending 0, claimed 0, done 12,000, failed 0
- 이 stress 시간은 VASP 없이 모든 atomic YAML·audit `fsync`를 연속 수행한 값입니다. 실제
  task는 분 단위 VASP 계산 사이에 queue 전이가 한 번 있으므로 계산 처리량 병목은 아닙니다.

> 최종 갱신: 2026-08-13
> 상태: `energy_force` workflow 구현 및 로컬 회귀시험 완료, 실제 누리온 pilot 전
> Legacy 참고 코드: `/home/users/sihyun/03_GEN/15_Tower_vasp_v3/02_Package_v3`

이 문서는 미래의 AI와 사용자가 **현재 구현된 코드**를 바로 이해하도록 만든 실행 문서다.
과거에 검토했으나 폐기된 파일명이나 exact-wheel 방식은 현재 계약이 아니다. Legacy 조사 과정은
[`LEGACY_TOWER_VASP_REVIEW.md`](LEGACY_TOWER_VASP_REVIEW.md)에 따로 보존한다.

## 1. 이번 단계의 목적

Tower VASP는 ARCAS가 선택한 구조에서 SevenNet 결과와 VASP 정적 계산 결과를 비교하는 workflow다.
장기적으로 다음 세 검증을 고려하지만, 지금 구현된 것은 첫 번째뿐이다.

1. `energy_force`: 동일 구조의 energy와 원자별 force 비교 — **현재 구현됨**
2. `adsorption_energy`: `E_adslab - E_slab - E_reference` 비교 — 미구현
3. `surface_energy`: Bulk/Slab energy로 surface energy 비교 — 미구현

`energy_force`의 단위 계약은 다음과 같다.

- energy parity 및 오차: `eV/atom`
- force parity 및 오차: `eV/Å`
- 원본 total energy는 provenance와 재검증을 위해 `eV`로도 보존

## 2. 코드 대원칙 적용

- 실행과 테스트는 오직 conda 환경 `multi`를 사용한다.
- 명령은 환경 활성화 여부와 무관하게
  `/home/users/sihyun/.conda/envs/multi/bin/python`을 명시한다.
- `.venv`, base Python, `/opt/anaconda` Python은 사용하지 않는다.
- 물리·실행 상수는 YAML에서 읽고 함수 안에 중복해서 박지 않는다.
- workspace script는 ARCAS 공개 workflow를 호출만 하며 패키지 로직을 복제하지 않는다.
- 첫 단계에 필요하지 않은 adsorption/surface mode용 빈 class나 파일은 미리 만들지 않는다.
- 현재 서버와 누리온은 GitHub의 같은 ARCAS commit을 사용한다.

## 3. 두 서버의 역할

### 3.1 현재 GPU 서버

1. 기존 `ReferencePool` 12,000개를 읽고 전체 무결성을 검사한다.
2. 사용자가 YAML에서 정한 개수만 결정론적으로 선택한다.
3. 기존 SevenNet energy/force를 그대로 복사한다. 다시 계산하지 않는다.
4. VASP task와 설정 snapshot을 만든다.
5. 누리온 전달용 `.tgz` bundle을 만든다.

### 3.2 누리온

1. GitHub에서 bundle manifest와 같은 ARCAS commit을 checkout한다.
2. conda `multi`에서 `python -m pip install --no-deps --no-build-isolation -e .`로 그 checkout을
   사용한다. 누리온 compute 환경에서 인터넷 다운로드를 시도하지 않는다.
3. bundle hash와 Git identity를 검증한다.
4. controller가 file queue를 만들고 PBS worker를 제출한다.
5. worker가 VASP를 실행하고 결과를 원자적으로 기록한다.
6. controller가 완료를 확인하고 finalize/report 단계를 수행한다.

Bundle에는 ARCAS wheel을 넣지 않는다. 코드 전달의 기준은 **Git commit + remote repository +
ARCAS source fingerprint**다. 따라서 누리온에서 다른 commit을 checkout했거나 작업 트리가 더러우면
제출 전에 명확한 오류가 난다.

## 4. 공개 사용 경로

energy-force bundle을 만드는 기존 진입점과 계산 종류 공통 실행 진입점은 다음과 같다.

```python
from arcas.workflows import (
    create_energy_force_vasp_bundle,
    run_tower_vasp_campaign,
)
```

- `create_energy_force_vasp_bundle(config_path=...)`
  - 현재 서버에서 ReferencePool을 검사하고 누리온 bundle을 만든다.
  - 반환값은 생성된 `.tgz`의 절대 경로다.
- `run_tower_vasp_campaign(bundle_path, campaign_parent, hpc_config_path)`
  - 누리온에서 bundle을 검증·해제하고 최초 controller를 제출한다.
  - 반환값은 누리온 campaign 디렉터리다.

기존 `run_energy_force_validation` 이름은 외부 script 호환 wrapper로 유지하고 실제 제출 구현은
`run_tower_vasp_campaign` 한 벌만 둔다.

같은 기능의 CLI도 제공한다.

```bash
arcas-tower-vasp create-bundle --config /path/to/energy_force_bundle.yaml
arcas-tower-vasp submit-bundle \
  --bundle /path/to/bundle.tgz \
  --campaign-parent /path/to/campaigns \
  --hpc-config /path/to/tower_vasp_nurion.yaml
```

`_submit`, `_controller`, `_worker`, `_finalize`는 PBS가 사용하는 내부 명령이다. 사용자 help에는
노출하지 않으며 일반 사용자가 직접 호출하지 않는다.

## 5. 현재 코드 계층

```text
src/arcas/workflows/tower_vasp/
├── __init__.py
├── configuration.py
├── bundle.py
├── energy_force/
│   ├── __init__.py
│   ├── frame_sampling.py
│   ├── preparation.py
│   ├── traj_pool.py
│   └── validation_results.py
├── entrypoint.py            (2026-08-18 루트 승격 — 전체의 문, 서브패키지 단방향 회복)
└── for_nurion/              (구 runtime/, 2026-08-18 개명 — 다른 HPC는 for_<hpc>로 병렬 확장)
    ├── __init__.py
    ├── submission.py
    ├── controller.py
    ├── worker.py
    ├── task_queue.py
    └── pbs.py
```

계층의 의미는 다음과 같다.

- `configuration.py`: YAML을 frozen config 객체로 한 번 읽는다.
- `bundle.py`: archive 생성·해제·hash·Git identity 검증만 담당한다.
- `energy_force/`: energy/force validation에만 필요한 선택·준비·결과 정리를 담당한다.
- `for_nurion/`: 모드와 무관한 누리온 제출·controller·worker·queue·PBS 실행을 담당한다 (구 `runtime/`).
- `storage/vasp_validation_repository.py`: Parquet schema와 campaign 저장/조회 계약을 담당한다.
- `calculations/vasp/`: INCAR/KPOINTS/POTCAR/POSCAR와 VASP 입출력의 물리 로직을 담당한다.

상위 workflow가 하위 계층을 import하는 단방향을 유지한다.

```text
public workflows
    -> energy_force preparation / runtime submission
        -> bundle / config / storage / calculations.vasp
            -> structures 및 공용 저장 유틸리티
```

`storage`나 `calculations`는 `workflows`를 import하지 않는다. Controller와 worker도
`energy_force/preparation.py`를 역으로 import하지 않는다.

## 6. 모듈별 책임과 주요 함수

### `configuration.py`

- `TowerVaspConfig.from_yaml_paths(...) -> TowerVaspConfig`
  - 계산 시작 시 YAML을 모두 읽고 immutable 설정 묶음을 만든다.
- `load_energy_force_vasp_bundle_config(...) -> EnergyForceVaspBundleConfig`
  - ReferencePool 경로, 흡착종별 선택 수, seed, 출력 경로를 읽는다.

하위 함수가 YAML을 제각각 다시 읽지 않고 이 config를 전달받는다.

### `energy_force/frame_sampling.py`

- 흡착종별 quota와 seed에 따라 frame row를 결정론적으로 선택한다.
- 동일 입력과 seed에서는 같은 frame ID와 순서를 반환한다.
- anomaly frame은 primary parity 대상에서 제외한다.

### `energy_force/traj_pool.py` (구 reference_pool.py, 2026-08-18 개명)

- trajectory에서 대규모 SevenNet reference pool을 만드는 기능을 보존한다.
- 현재 12,000개 pool은 이미 만들어졌으므로 bundle 준비 단계에서 재계산하지 않는다.
- GPU shard 계산과 pool 저장은 bundle 생성과 분리한다.

### `energy_force/preparation.py`

- `create_energy_force_vasp_bundle(...)`이 사용자 진입점이다.
- 전체 ReferencePool을 먼저 검증하고, 그 뒤 선택·campaign 구성·archive 생성을 수행한다.
- 준비 좌표는 source frame과 동일한 Cartesian 좌표를 보존하면서 VASP가 요구하는
  right-handed cell representation을 사용한다.
- SevenNet result는 pool에 저장된 값을 복사한다.
- config snapshots, input hashes, Git provenance를 manifest에 기록한다.

파일 내부의 다음 함수는 reference-pool 생성과 bundle 준비가 공유하는 단일 구현이다.

- `calculate_arcas_source_tree_fingerprint`
- `copy_tower_vasp_config_snapshots`
- `build_energy_force_comparison_structures`
- `build_sevennet_result_rows`
- `build_vasp_task_rows`

### `for_nurion/submission.py`

- `run_tower_vasp_campaign(...)`이 계산 종류 공통 누리온 사용자 진입점이다.
- 기존 `run_energy_force_validation(...)`은 위 함수로 전달하는 compatibility wrapper다.
- archive를 안전하게 해제하고 manifest/hash를 검증한다.
- 현재 import된 ARCAS가 Git checkout의 `src/arcas`인지 확인한다.
- checkout commit/remote/clean state가 bundle provenance와 다르면 제출하지 않는다.

### `runtime/task_queue.py`

- task 상태를 `pending`, `running`, `done`, `failed` 디렉터리 이동으로 표현한다.
- claim과 결과 기록은 같은 파일시스템에서 atomic rename을 사용한다.
- lease가 만료된 task만 회수해 중복 계산 위험을 줄인다.

### `runtime/worker.py`

- queue에서 한 task씩 claim한다.
- ARCAS 저장소에서 prepared structure를 복원한다.
- `calculations.vasp`의 공용 함수로 VASP 입력을 만들고 executable을 실행한다.
- `vasprun.xml`/출력에서 E0와 원자별 force를 읽어 결과를 기록한다.

### `runtime/controller.py`

- 미완료 task를 검사하고 필요한 worker 수를 정한다.
- walltime 종료 전 lease와 queue 상태를 기록한다.
- 모든 task가 끝나면 finalize로 넘어간다.

### `energy_force/validation_results.py`

- SevenNet과 VASP를 `frame_id`로 1:1 매칭한다.
- energy를 `eV/atom`, force를 `eV/Å`로 비교한다.
- MAE, RMSE, parity 결과와 anomaly audit를 생성한다.
- force component MAE/RMSE/bias는 모든 원자의 Cartesian `x/y/z`를 각각 한 표본으로
  보아 `3 × 원자 수`를 분모와 metric `n`으로 사용한다. MLIP 논문의 componentwise force
  오차와 직접 비교하기 위한 기준이다.
- force vector error norm은 원자당 한 표본이므로 `원자 수`를 `n`으로 사용하고, direction
  cosine은 YAML의 최소 force norm을 통과해 방향이 정의된 원자만 센다. 서로 다른 세 표본
  정의를 모두 단순히 원자 수로 기록하지 않는다.

### 6.1 완료 결과의 재현 가능한 부분집합 export

- `export_energy_force_subset(config_path=...)`는 완료된 result bundle을 다시 계산하지 않고
  검증된 energy-force pair에서 흡착종별 구조 수를 seed 기반으로 선택한다.
- 표본 선택은 bundle 준비 때 쓰는 `select_frame_rows_by_adsorbate`를 그대로 재사용한다.
  force를 별도로 뽑지 않고 선택한 구조의 모든 원자와 xyz 성분을 보존한다.
- 출력은 structure당 한 행의 `energy_pairs.csv`, 원자당 한 행의
  `force_atom_pairs.csv`, 재계산한 `metrics.csv`, parity plot과 metadata이다.
- YAML의 `energy_per_atom_axis_limits_eV`와 `force_component_axis_limits_eV_A`는 axis
  variant list이다. 예를 들어 `[null, [-10.0, 10.0]]`은 자동축과 x/y 공통 수동축 그림을
  각각 만든다. 서로 다른 x/y 범위는 y=x 해석을 왜곡하므로 지원하지 않는다.
- 수동축 밖 점은 CSV와 MAE/RMSE에서 제거하지 않는다. 그림에 보이지 않는 pair 개수를
  각주와 `parity_plot_metadata.yaml`에 기록해 확대 그림이 성능을 유리하게 보이게 만드는
  일을 막는다.
- `parity_plot_metadata.yaml`은 metric 435행을 다시 복사하지 않고 `metrics.csv` 상대경로만
  기록한다. subset metadata도 campaign ID와 provenance를 한 번씩만 보존하며 전체 파일
  hash는 별도 `checksums.sha256`에 둔다.
- 원본 result는 checksum 검증 후 읽기 전용으로 사용하며, 새 출력은 임시 형제 디렉터리에서
  전부 완성·검증한 뒤 원자적으로 이름을 바꾼다. 기존 출력은 덮어쓰지 않는다.

## 7. ReferencePool 입력 계약

Bundle 생성은 일부 표본만 검사하지 않고 pool 전체를 읽어 다음을 확인한다.

- manifest와 실제 row 수가 일치
- 요청한 H/O/OH/OOH별 개수가 존재
- `frame_id`, `calculation_id`, `run_id`가 유효하고 중복되지 않음
- 비교 구조 PBC, cell, 좌표와 atom 수가 유효
- SevenNet total energy와 모든 원자 force가 finite
- 구조 fingerprint와 shard hash가 manifest와 일치
- primary parity에 anomaly frame이 섞이지 않음

검증을 모두 통과한 후에만 선택된 frame과 VASP task를 새 campaign에 기록한다.

## 8. Bundle 내부 구조

```text
<campaign_id>/
├── configs/
│   ├── energy_force.yaml
│   ├── hpc_template.yaml
│   ├── oc20_rpbe_d3_static.yaml
│   ├── execution.yaml
│   ├── anomalies.yaml
│   ├── calculation_methods.yaml
│   └── execution_batch_profiles.yaml
├── inputs/
│   ├── prepared_frames/
│   ├── sevennet_results/
│   └── vasp_tasks/
├── provenance/
│   ├── prepare_manifest.yaml
│   ├── input_hashes.yaml
│   └── arcas_source_files.yaml
└── for_nurion/
```

`runtime/` 아래 queue와 PBS 생성물은 누리온에서 생긴다. 과거 prototype의
`inputs/frames`, `inputs/tasks`는 기존 ReferencePool을 읽기 위한 호환 fallback으로만 지원한다.
새 bundle은 반드시 위의 현재 명칭을 쓴다.

## 9. 설정값 관리

물리·실행 상수는 다음 YAML에서 관리한다.

- `configs/workflows/tower_vasp/energy_force.yaml`
  - campaign, parity 포함 규칙, 결과 저장/plot 설정
- `configs/workflows/tower_vasp/nurion.yaml`
  - queue, walltime, worker 수, task lease, scratch, VASP executable
- `configs/calculations/vasp/oc20_rpbe_d3_static.yaml`
  - INCAR, KPOINTS, POTCAR 규칙
- `configs/calculations/execution.yaml`
  - 계산 실행 공통값
- `configs/adsorption/anomalies.yaml`
  - anomaly 판정 규칙
- `configs/calculations/calculation_methods.yaml`
  - `rpbe`, `rpbe-d3` 방법 registry
- `configs/calculations/execution_batch_profiles.yaml`
  - 실행 profile 및 batch 정책

Workspace에서 쓰는 bundle 선택 YAML은 다음만 정한다.

- 입력 ReferencePool 경로
- 흡착종 목록과 흡착종당 datapoint 수
- seed
- campaign ID
- 현재 서버 output/staging 경로
- 누리온 목적 경로에 필요한 논리 설정

## 10. adsorbates.pkl 설치 계약

`assets/databases/adsorbates/adsorbates.pkl`은 작고 필수인 데이터라 Git에서 추적한다.
패키지 wheel에도 `share/arcas/assets/databases/adsorbates/adsorbates.pkl`로 포함한다.
`AdsorbateRepository`는 다음 순서로 기본 파일을 찾는다.

1. source checkout의 `assets/databases/adsorbates/adsorbates.pkl`
2. 설치 prefix의 `share/arcas/assets/databases/adsorbates/adsorbates.pkl`

tuple은 `(Atoms, smiles, binding_indices, reaction_string)` 4개 필드이며 reference energy를
포함하지 않는다. Reference energy는 calculation method의 YAML reference set만 사용한다.

## 11. Legacy에서 보존한 핵심

- SevenNet-OC20과 비교하기 위한 RPBE 계열 VASP 설정 방향
- VASP 입력 준비와 누리온 PBS worker/controller 분리
- 대량 task를 독립 디렉터리/queue 단위로 처리하는 방식
- 흡착 구조 anomaly를 parity 본집합에서 제외하고 별도 audit하는 원칙
- `E0` 및 모든 원자 force를 저장하여 사후 비교하는 방식

## 12. Legacy와 달라진 핵심

- ad-hoc script 대신 ARCAS 공개 workflow 두 개로 진입점을 고정
- 환경을 conda `multi` 하나로 고정
- random 전역 상태 대신 YAML seed 기반 결정론적 선택
- 입력 구조, SevenNet 결과, VASP task를 명시적 Parquet 계층으로 분리
- 전체 input hash와 Git commit/remote/source fingerprint를 기록
- package wheel 복사 대신 두 서버가 같은 Git checkout을 사용
- energy 비교 단위를 명시적으로 `eV/atom`으로 통일
- force는 mobile atom만 숨기지 않고 모든 원자의 raw vector를 저장한 뒤 필요한 mask를 적용
- 준비, queue, worker, finalize 책임을 모듈 단위로 분리하고 중복 변환 함수를 제거

## 13. 현재 검증 상태

2026-08-13 기준 conda `multi`에서 확인한 항목:

- Tower VASP 및 연관 unit test 통과
- ARCAS 전체 test 통과
- package wheel 생성 성공
- wheel에 `adsorbates.pkl`, YAML, CLI entry point 포함 확인
- 기존 12,000-frame ReferencePool의 row 수와 흡착종별 3,000개 확인
- 작은 bundle 생성·archive 검증 smoke test 수행

실제 누리온 VASP는 아직 실행하지 않았다. 로컬 fake VASP 시험은 물리적 VASP 결과 검증을
대체하지 않는다.

## 14. 다음 실행 순서

1. 현재 변경을 Git commit하고 GitHub에 push한다.
2. `/home/users/sihyun/03_GEN/20_arcas_vasp/03_runs`의 얇은 실행 script에서
   `create_energy_force_vasp_bundle`을 호출해 흡착종당 50개 pilot bundle을 만든다.
3. 누리온에서 같은 commit을 checkout하고 conda `multi` editable install을 확인한다.
4. pilot bundle을 옮겨 `run_energy_force_validation` 또는 CLI `submit-bundle`을 실행한다.
5. VASP 1–2건에서 POTCAR, binary, queue, scratch, E0/force parsing을 먼저 확인한다.
6. 200-point pilot을 완료하고 parity/anomaly audit을 검토한다.
7. 문제가 없을 때 흡착종당 3,000개, 총 12,000개 본 계산으로 확장한다.

Production 제출은 자동으로 수행하지 않는다. 누리온 account, queue, POTCAR, VASP executable이
실제 환경과 맞는지 사용자가 확인한 후 제출한다.
