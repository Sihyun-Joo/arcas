# ARCAS 패키지 수정 최종 계획서 — 한강 Slurm 지원 + hull reference CSV

- 작성일: 2026-11-02
- 대상: 한강 `~/03_PACKAGE/01_ARCAS` (origin `github.com/Sihyun-Joo/arcas`, WSL 사본과 같은 저장소)
- 조사 기준 Git commit: `cb22bc8` (= 현재 `main`. 2026-11-02에 `feat/neb-workflow-completion`을 fast-forward 승격·push)
- 상태: **사용자 결정(2026-11-02)을 반영한 최종 계획. §10의 남은 확인 4건에 답하면 Phase 0부터 구현한다.**
- 선행 계획서: 조사 기록은 `/scratch/r939a05/01_WORKSPACE/02_GEN_project/01_NEB/01_Tower_vasp/01_arcas_update_for_slurm/01_docs/01_plan_arcas_slurm_support(261102).md`, hull 조사는 `docs/decisions/HULL_REFERENCE_CSV_UPDATE_PLAN.md`. 이 문서가 두 계획을 합친 **구현 기준**이다.
- 읽기 전용: 누리온 snapshot(`98_Resources/01_from_nurion`, `/appsdata/r939a05/02_GEN/nurion_r935a05_transfer_20261030/`), `~/04_DATABASE/`, `assets/models/sevennet/*.pth`, `assets/databases/**`.

## 0. 요약

작업 묶음은 둘이다. 서로 독립이며, 파일이 겹치지 않는다.

| 묶음 | 내용 | 규모 | 순서 |
|---|---|---|---|
| **A. 한강 Slurm 지원** | Tower VASP(NEB 포함)가 누리온 PBS와 한강 Slurm 양쪽에서 돈다. 공통 엔진 한 벌 + HPC별 디렉터리(`for_nurion/`, `for_hangang/`)를 YAML `site:`로 바꿔 끼운다. CPU·GPU 두 queue에 worker를 동시에 분배한다 | src 9개 파일 약 9,400줄 중 이름 치환 약 500곳, 신규 `slurm.py`·`for_hangang/` 약 500줄, schema 7 YAML, 테스트 약 300줄 | Phase 0 → 1 → 2 → 3 → 4 |
| **B. hull reference CSV** | `HullReferenceRepository`가 parquet과 새 폴더(`reference.csv` + `provenance.json`)를 모두 읽는다 | `storage` 1파일 + workflow 1줄 + 테스트 1파일 | Phase 0 직후, A Phase 1 전에 끝낸다 (반나절, 격리됨) |

묶음 B를 먼저 하는 이유: 바뀌는 파일이 `storage/hull_reference_repository.py`뿐이라 A의 대규모 rename과 섞이지 않고, 한강의 hull 계산이 당장 새 reference를 필요로 하기 때문이다.

## 1. 이미 끝난 사전 조치 (2026-11-02)

| 항목 | 결과 |
|---|---|
| `main` 승격 | `cb22bc8`로 fast-forward, `origin/main` push 완료. NEB 워크플로가 기본 포함. editable 설치라 두 `multi` env에 즉시 반영 |
| ASE 버전 | 두 `multi` env(x86_64 clogin, aarch64 glogin) 모두 3.29.0 → **3.27.0** (`pip check` 정상, sevenn 0.12.0 유지). `calculations/neb/execution.py::SUPPORTED_ASE_VERSIONS=("3.27.0",)`는 손대지 않는다 |
| VASP 환경변수 | `~/.bashrc`에 `VASP_CPU_{STD,GAM,NCL}`, `VASP_GPU_{STD,GAM,NCL}`, `VASP_POTCAR_PBE`(=`$VASP_HOME/potcar/potpaw_PBE_64`) 추가. 백업 `~/.bashrc.bak_261102` |
| 제출 호스트 규칙 | **CPU job(`5thEx_cpu`)은 clogin에서, GPU job(`5thEx`)은 glogin에서 제출한다.** clogin↔glogin BatchMode ssh 양방향 확인 (`sbatch` 양쪽 `/usr/bin/sbatch`) |
| pytest 기준선 | `cb22bc8`: aarch64 `multi` **791 passed, 2 skipped** (98.9 s), x86_64 `multi` **791 passed, 2 skipped** (78.8 s). skip 2개는 opt-in 통합 테스트. 로그: 프로젝트 `06_logs/pytest_baseline_cb22bc8_{aarch64,x86_64}(261102).txt` |

## 2. 확정된 결정

### 2.1 묶음 A (Tower VASP Slurm)

| ID | 결정 | 비고 |
|---|---|---|
| A-1 | 기반 commit `cb22bc8` = `main`. 작업 브랜치 `feat/hangang-slurm`을 `main`에서 분기 | 완료 |
| A-2 | **디렉터리 구조: 공통 엔진 한 벌 + HPC별 디렉터리** (§3.1). 사용자 요청 "HPC에 따라 바꿔 끼움"을 YAML `site:`로 구현한다. 실측상 `for_nurion/` 3,780줄 중 scheduler 전용 줄은 약 110줄(3 %)이라 엔진 복제는 대원칙 [4] 중복 금지 위반 | **§10-1 재확인 대기.** 전체 복제를 고집하면 그대로 따르되 수정이 두 곳에 들어감을 기록 |
| A-3 | controller는 `5thEx_cpu` 1 rank Slurm job. **worker는 CPU·GPU 두 queue에 동시 분배.** 기존 `worker.queue_plan`(queue별 `maximum_active_worker_jobs`)과 `maximum_queued_jobs_per_user`가 이미 queue별 한도를 지원하므로 분배 로직은 그대로 쓰고, queue별 runtime만 schema 7에서 추가 | 한도: CPU 5 = controller 1 + handoff 예비 1 + worker 3, GPU 5 = worker 5 |
| A-4 | 모든 제출은 queue별 `submit_host`로 ssh hop (`5thEx_cpu`→`clogin01`, `5thEx`→`glogin01`). 로컬 `sbatch`는 쓰지 않는다. controller 자신의 handoff 재제출도 `clogin01` hop | 사용자 규칙 |
| A-5 | campaign 저장: `/scratch/r939a05/01_WORKSPACE/02_GEN_project/01_NEB/01_Tower_vasp/01_arcas_update_for_slurm/05_runs/campaigns/<campaign_id>/` (purge는 사용자가 관리) | |
| A-6 | provenance 열 이름 변경 + schema bump (§3.4) | |
| A-7 | VASP·POTCAR는 **환경변수 이름**으로 지정(기존 `vasp_binary_environment_variables` 메커니즘 유지). queue마다 다른 이름(`VASP_GPU_STD` / `VASP_CPU_STD`) | |
| A-8 | Pd·Cd NEB는 IDPP부터 재시작. 외부 band seed 등록은 후속 계획서 | |
| A-9 | VTST capability probe: GPU·CPU 빌드 모두 (std·gam) | |
| A-10 | 한강 수동 계산 중 Hg IS `CONTCAR`를 endpoint 입력으로 사용. Pd·Cd 300 step band 좌표는 분석 자료로 보관 | |
| A-11 | 누리온 campaign 4개는 resume하지 않는다 (python·mpirun·VASP sha256 불일치, claim에 PBS job ID). 새 campaign은 endpoint manifest로 만든다 | |

### 2.2 묶음 B (hull reference CSV) — 제안값, §10-3에서 확인

`HULL_REFERENCE_CSV_UPDATE_PLAN.md` §9의 결정에 대한 **추천안**이다. 조사 기준이 `0b89adf`였지만 `cb22bc8`에서 hull 관련 파일(`storage/hull_reference_repository.py`, `workflows/energy_above_hull_run.py`, `properties/stability.py`, `resources/artifacts.yaml`)은 변경이 없어 그대로 유효하다.

| ID | 질문 | 추천 |
|---|---|---|
| B-D1 | 기본 reference를 새 CSV 폴더로 | **바꾼다.** parquet은 `ARCAS_HULL_REFERENCE`로 계속 쓸 수 있다 |
| B-D2 | `artifacts.yaml`의 parquet 항목 | 남기고 "legacy, 이상 확인 2026-11-02" 주석 |
| B-D3 | `functional`·`compatibility` 검사 | 한 종류·모두 true인지만 읽을 때 확인. 값 판단은 workflow |
| B-D4 | `id`가 `None`인 Rb2 행 | 그대로 읽는다 (hull 영향 0). 원인은 WSL 데이터 쪽에서 |
| B-D5 | 이름 | hull 계획서 §5 그대로 + `REQUIRED_COLUMNS` → `PARQUET_COLUMNS` |
| B-D6 | 어디서 수정 | **한강.** `main`이 한강에서 push됐으므로 WSL은 pull 후 작업. parquet 실데이터 전후 비교(§7-7, D9)만 WSL에서 한다 |
| B-D7 | 링크 위치 `assets/databases/bulk/hull_reference_lemat/` → `~/04_DATABASE/03_Reference/01_hull_lemat` | 그렇게 한다 |
| B-D8 | `exclusions.csv` 부재 | 코드 무관. 데이터 쪽 보완 |
| B-D9 | 1,997,171행 → 5,157,877행 EAH 변화 | WSL에서 표본 비교 후 `WORKFLOWS.md` §5에 기록 |

전제 확인(2026-11-02 재확인): `~/04_DATABASE/03_Reference/01_hull_lemat/`에 `reference.csv`(sha256 `59d16333…`, 405,919,136 B), `provenance.json`, `lemat.zip`이 모두 있다. hull 계획서 §3 실측값과 일치한다.

## 3. 묶음 A 설계

### 3.1 디렉터리 구조 (A-2)

```text
src/arcas/workflows/tower_vasp/
  configuration.py     # HpcConfig(←NurionConfig), schema 7 로더, queue별 runtime 교차검증
  entrypoint.py        # --hpc-config, site별 adapter import
  bundle.py, neb.py, single_point.py, energy_force/   # scheduler를 모름 (이름 치환만)
  engine/              # (이름 §10-2) scheduler를 모르는 공통 엔진. for_nurion/에서 이동
    task_queue.py      # 1,179줄  claim·lease·shard·receipt — 변경: 열 이름(§3.4)만
    controller.py      #   672줄  polling·dispatch·handoff — 변경: query/submit/cancel을 adapter 호출로
    worker.py          #   705줄  task 실행·heartbeat·mpi_cleanup — 변경: job identity·mpi_arguments 토큰을 adapter에서
    submission.py      #   851줄  preflight·runtime snapshot — 변경: queue별 실행파일 pin, required_commands를 adapter에서
    scheduler.py       # 신규 약 80줄  SchedulerAdapter Protocol + JobRecord dataclass (상태 어휘 통일)
  for_nurion/
    __init__.py        # site = "nurion", adapter = PbsScheduler
    pbs.py             #   368줄  PBS adapter (qstat/qsub/qdel, #PBS 지시어, PBS_JOBID). 기존 코드 이동
  for_hangang/
    __init__.py        # site = "hangang", adapter = SlurmScheduler
    slurm.py           # 신규 약 400줄  Slurm adapter (squeue --json/sacct/sbatch via ssh/scancel, #SBATCH, SLURM_JOB_ID)
configs/workflows/tower_vasp/
  nurion.yaml, nurion_neb.yaml      # schema 7로 변환 (site: nurion). 값은 동일
  hangang_slurm_neb.yaml            # 신규 (site: hangang, §4)
```

- 바꿔 끼우는 지점은 하나다: YAML `site:` → `importlib.import_module(f"arcas.workflows.tower_vasp.for_{site}")`의 `adapter`. 엔진은 Protocol만 안다.
- 계층 테스트(`tests/unit/structures/test_layering.py`)에 `engine → for_*` import 금지, `for_* → engine.scheduler`만 허용을 추가한다.
- `LEGACY_TOWER_VASP_REVIEW.md`, `IMPLEMENTATION_PLAN.md`(src 안의 문서)는 §7.5 낡은 문서 표시만 하고 내용은 두지 않는다.

### 3.2 SchedulerAdapter Protocol (`engine/scheduler.py`)

| 메서드 | PBS 구현 | Slurm 구현 |
|---|---|---|
| `query_jobs(user) -> list[JobRecord]` | `qstat -f` 파싱 | `squeue --json` + `sacct --json` (최근 종료 job) |
| `job_dead(job_id) -> bool` | `qstat -xf` F/C + `Exit_status` | `sacct -j <id> -X --json`: COMPLETED/FAILED/CANCELLED/TIMEOUT/NODE_FAIL |
| `submit(script, submit_host) -> job_id` | `qsub` | `ssh -o BatchMode=yes <host> sbatch --parsable <script>` |
| `cancel(job_id)` | `qdel` | `scancel` (submit_host 경유) |
| `current_job_identity() -> JobIdentity` | `PBS_JOBID`, `PBS_NODEFILE` | `SLURM_JOB_ID`, `scontrol show hostnames $SLURM_JOB_NODELIST` |
| `write_controller_script / write_worker_script` | `#PBS -l select=…` | `#SBATCH --nodes/--ntasks-per-node/--cpus-per-task/--gres/--exclusive/--comment` |
| `required_commands()` | `qstat qsub qdel` | `squeue sacct sbatch scancel scontrol ssh` |
| `walltime_seconds(text)` | 공통 (`engine`으로 이동) | 공통 |
| `mpi_cleanup_scope()` | `"pbs_allocation"` | `"slurm_allocation"` — `ProctrackType=proctrack/cgroup`과 `sacct` 종료 기록이 증거 |

`JobRecord`는 `job_id, name, queue, state(QUEUED/RUNNING/HELD/FINISHED/UNKNOWN), exit_status`로 상태 어휘를 통일한다. 지금 `controller.py`·`neb.py`에 흩어진 `{"Q","R","H","W","T"}` 문자 비교 8곳이 `state in ACTIVE_STATES` 한 곳으로 모인다.

### 3.3 이름 (대원칙 [7] — 승인됨, §10-2만 미정)

| 기존 | 새 이름 | 영향(src) |
|---|---|---|
| `for_nurion/` 공통 4파일 | `engine/` (**이름 미정**, 후보 `engine`, `core`, `common`) | import 경로 |
| `NurionConfig`, `config.nurion` | `HpcConfig`, `config.hpc` | 112 + 50 + 14곳 |
| YAML `pbs:` | `scheduler:` (`kind`, `comment`, job name prefix, `job_name_maximum_length`, `core_dump_limit_blocks`, PBS만 `account`) | 로더 |
| queue 키 `select/ncpus/mpiprocs/ompthreads/placement` | `nodes/cpus_per_rank/ranks_per_node/threads_per_rank` + 신규 `gres`, `exclusive`, `submit_host`, `architecture`; `placement`는 `scheduler.pbs_placement` | script writer |
| `--nurion-config`, `ARCAS_TOWER_VASP_NURION_CONFIG`, `configs/nurion_template.yaml` | `--hpc-config`, `ARCAS_TOWER_VASP_HPC_CONFIG`, `configs/hpc_template.yaml` | entrypoint, bundle |
| `create/verify/extract_nurion_bundle`, `select_nurion_*_queue`, `submit_nurion_job`, `query_nurion_jobs` | `*_tower_vasp_bundle`, `select_*_queue`, adapter 메서드 | bundle, controller |
| `runtime.module_loads` | `queues.<q>.runtime.shell_prelude: [str]` (누리온: `module load …` 문자열로 변환) | script writer |
| `neb_runtime.resources` | `neb_runtime.resources_by_queue: {<q>: {NCORE, KPAR}}` (**이름 미정**) | neb.py `rank_layout` 호출 |

### 3.4 저장 형식 변경 (A-6)

| 위치 | 기존 | 변경 | 버전 |
|---|---|---|---|
| result part (`task_queue.py`) | `pbs_job_id, pbs_queue, pbs_select, mpiprocs_per_node, ompthreads` | `scheduler_job_id, queue_name, node_count, ranks_per_node, threads_per_rank` (`mpi_ranks, compute_architecture, compute_node_names` 유지) | part `schema_version` 1 → 2 |
| failure part, claim state, budget ledger, receipt | 같은 열 | 같은 치환 | 각 `schema_version` 1 → 2 |
| mpi_cleanup proof | `scope: pbs_allocation` | `scope: <adapter.mpi_cleanup_scope()>` | — |
| runtime snapshot (`configuration.py`) | 단일 `python_executable(_sha256)`, `mpi_launcher(_sha256)`, VASP sha256 | `queues.<q>.runtime` 아래 queue별 pin | `RUNTIME_SNAPSHOT_SCHEMA_VERSION` 2 → 3 |
| hpc YAML | schema 5 (`nurion.yaml`), 6 (`nurion_neb.yaml`) | **schema 7** 단일 로더. 5·6은 거부(누리온 bundle 4개는 재제출 대상이 아님) | 7 |
| `storage/neb_repository.py` `NEB_SCHEMA_VERSION` | 1 | 변경 없음 (scheduler 열 없음, Phase 1에서 재확인) | 1 |

## 4. `hangang_slurm_neb.yaml` (schema 7) — 구현 기준 초안

값은 2026-11-02 실측(Slurm 26.05.1, `5thEx` GH200×4/노드, `5thEx_cpu` 256코어/노드, 24 h, 파티션당 5 job)과 한강 수동 NEB job script(`/appsdata/r939a05/02_GEN/arcas_neb_hangang/*/job.sh`)에서 가져왔다.

```yaml
schema_version: 7
site: hangang
policy_snapshot_date: 2026-11-02          # 베타 기간. 12/14 정식 서비스 후 재확인
scheduler:
  kind: slurm
  comment: "field=mse;appl=vasp"          # cli_filter 필수
  controller_job_name_prefix: arcas_tv_ctrl
  worker_job_name_prefix: arcas_tv_worker
  job_name_maximum_length: 64
  core_dump_limit_blocks: 0
  submit_directory_roots: [/scratch, /appsdata]
  proctrack_type: proctrack/cgroup        # preflight가 scontrol show config와 대조
runtime:
  potcar_root_environment_variable: VASP_POTCAR_PBE
controller:
  queue_priority: [5thEx_cpu]
  nodes: 1
  ranks_per_node: 1
  cpus_per_rank: 1
  threads_per_rank: 1
  gres: null
  exclusive: false
  self_reserve: 1
  walltime: "24:00:00"
  polling_interval_s: 120
  lease_s: 1800
  resubmit_margin_s: 900
  submission_recovery_grace_s: 300
  submission_recovery_polling_s: 10
  maximum_automatic_restarts: 2
worker:
  queue_plan:                             # 순서 = 우선순위. pilot 속도비로 조정
    - queue_name: 5thEx
      maximum_active_worker_jobs: 5
    - queue_name: 5thEx_cpu
      maximum_active_worker_jobs: 3       # 5 − controller 1 − self_reserve 1
  lease_s: 7200
  heartbeat_s: 3600
  maximum_calculation_attempts: 1
  maximum_infrastructure_retries: 3
  maximum_tasks_per_worker: 300
  minimum_remaining_walltime_s: 7200
  worker_walltime_reserve_s: 900
  task_timeout_s: 82800
  progress_stall_timeout_s: 1800          # schema 8: 출력 정체 30 min → 교착으로 보고 infrastructure 재시도
  process_polling_interval_s: 10
  process_termination_grace_s: 30         # Slurm KillWait 30 s
  queue_state_shard_count: 64
queues:
  5thEx:
    enabled: true
    architecture: aarch64
    submit_host: glogin01                 # GPU job은 glogin에서만 제출
    nodes: 2                              # IMAGES=8 → image당 GPU 1개
    ranks_per_node: 4
    cpus_per_rank: 72
    threads_per_rank: 16
    gres: gpu:4
    exclusive: true                       # 다중 노드 필수
    walltime: "24:00:00"
    maximum_queued_jobs_per_user: 5
    maximum_running_jobs_per_user: 5
    runtime:
      python_executable: /appsdata/r939a05/conda/aarch64/envs/multi/bin/python
      vasp_binary_environment_variables: {standard: VASP_GPU_STD, gamma: VASP_GPU_GAM}
      mpi_launcher: /usr/bin/srun
      mpi_arguments: [-n, "{mpi_ranks}", -c, "{cpus_per_rank}", --cpu-bind=cores, "{vasp_binary}"]
      shell_prelude:
        - source /appsdata/r939a05/apps/vasp-6.5.1/env.sh
        - export OMP_NUM_THREADS=16
  5thEx_cpu:
    enabled: true
    architecture: x86_64
    submit_host: clogin01                 # CPU job은 clogin에서만 제출
    nodes: 1
    ranks_per_node: 256                   # 8 image × 32 rank
    cpus_per_rank: 1
    threads_per_rank: 1
    gres: null
    exclusive: true
    walltime: "24:00:00"
    maximum_queued_jobs_per_user: 5
    maximum_running_jobs_per_user: 5
    runtime:
      python_executable: /appsdata/r939a05/conda/x86_64/envs/multi/bin/python
      vasp_binary_environment_variables: {standard: VASP_CPU_STD, gamma: VASP_CPU_GAM}
      mpi_launcher: /usr/bin/srun
      mpi_arguments: [-n, "{mpi_ranks}", -c, "{cpus_per_rank}", --cpu-bind=cores, "{vasp_binary}"]
      shell_prelude:
        - source /appsdata/r939a05/apps/vasp-6.5.1/env.sh
        - export OMP_NUM_THREADS=1
artifacts:        # nurion_neb.yaml과 동일 (입력·출력·재시작 파일 삭제 금지)
  keep_successful_inputs: true
  keep_successful_light_outputs: true
  gzip_outcar: false
  gzip_vasprun_xml: false
  gzip_compression_level: 6
  maximum_retained_stdout_bytes: 268435456
  retained_stdout_head_bytes: 16777216
  retained_stdout_tail_bytes: 251654144
  delete_failed_stdout_after_audit: false
  delete_failed_work_directory_after_audit: false
  remove_successful_work_directory: false
  tasks_per_archive: 100
  remove_wavecar_after_success: false
  remove_chgcar_after_success: false
bundle_validation:
  maximum_archive_members: 100000
  maximum_uncompressed_bytes: 53687091200
neb_runtime:
  maximum_active_band_jobs: 8             # campaign 전체 상한 = worker 합계
  band_task_granularity: stage
  require_verified_vtst: true
  maximum_calculation_attempts: 1
  maximum_infrastructure_retries: 3
  maximum_same_failure_retries_without_diagnosis: 0
  retain_committed_bands: true
  remove_successful_work_directory: false
  resources_by_queue:
    5thEx:     {NCORE: 1, KPAR: 1}        # image당 1 rank
    5thEx_cpu: {NCORE: 8, KPAR: 1}        # image당 32 rank. pilot에서 NCORE 4/8/16 비교 후 확정
  capability_manifest: <Phase 0 probe 산출물 경로>
```

주의: endpoint 완화도 band와 같은 worker 형태로 돈다(stage별 자원 지정은 범위 밖 §9). CPU 1노드에서 NEB 300 step이 24 h를 넘겨도 band는 `checkpoints/`에서 warm-start 재개되므로(neb.py `_warm_start_checkpoint` 부근) 다음 worker가 이어받는다.

## 5. 바뀌는 파일

### 5.1 묶음 A

| 파일 | 변경 | 규모 |
|---|---|---|
| `src/arcas/workflows/tower_vasp/engine/{task_queue,controller,worker,submission}.py` | `for_nurion/`에서 이동(`git mv`) + 이름 치환 + adapter 호출 | 3,407줄 이동, 약 150줄 수정 |
| `src/arcas/workflows/tower_vasp/engine/scheduler.py` | 신규 Protocol·`JobRecord`·`JobIdentity`·`ACTIVE_STATES` | 약 80줄 |
| `src/arcas/workflows/tower_vasp/for_nurion/{__init__,pbs}.py` | `pbs.py` 유지 + Protocol 구현 형태로 정리, `walltime_seconds` 이동 | 약 60줄 수정 |
| `src/arcas/workflows/tower_vasp/for_hangang/{__init__,slurm}.py` | 신규 Slurm adapter | 약 400줄 |
| `src/arcas/workflows/tower_vasp/configuration.py` | `HpcConfig`, schema 7 로더(5·6 거부), queue별 runtime 교차검증(`rank_layout` queue별), runtime snapshot v3 | 약 200줄 수정 |
| `src/arcas/workflows/tower_vasp/{entrypoint,bundle,neb,single_point}.py`, `energy_force/` | 이름 치환, `neb.py`의 상태 문자 비교·`pbs_allocation`·`_submit_native_worker` hop을 adapter로 | 약 100줄 수정 |
| `configs/workflows/tower_vasp/{nurion,nurion_neb}.yaml` | schema 7 변환 (`site: nurion`, 값 동일) | 전체 |
| `configs/workflows/tower_vasp/hangang_slurm_neb.yaml` | 신규 (§4) | 전체 |
| `tests/unit/workflows/tower_vasp/for_nurion/test_{controller,pbs,submission,task_queue,worker}.py` (2,451줄) | `engine/` 테스트로 이동 + 이름 치환. `test_pbs.py`는 `for_nurion/`에 남김 | 치환 위주 |
| `tests/unit/workflows/tower_vasp/for_hangang/test_slurm.py` | 신규. `squeue --json`·`sacct --json` fixture(한강 실측 캡처), script 지시어, ssh hop 명령 조립, `job_dead` 상태표 | 약 250줄 |
| `tests/unit/workflows/tower_vasp/test_configuration.py` (844줄) | schema 7 fixture, queue별 교차검증, 5·6 거부 | 약 100줄 |
| `tests/unit/structures/test_layering.py` | `engine ↛ for_*`, `for_* → engine.scheduler`만 | 약 20줄 |
| `docs/architecture/TOWER_VASP_NEB.md`, `WORKFLOWS.md`, `CLAUDE.md` §7.5 | 구조·이름·schema 7·한강 운용 절차 | 문서 |

### 5.2 묶음 B

`HULL_REFERENCE_CSV_UPDATE_PLAN.md` §6 그대로: `tests/unit/storage/test_hull_reference_repository.py`(신규), `src/arcas/storage/hull_reference_repository.py`, `src/arcas/workflows/energy_above_hull_run.py`(1줄), `tests/unit/workflows/test_workflow_layering.py`, `resources/artifacts.yaml`, `configs/methods/calculation_methods.yaml` 주석, `docs/architecture/{WORKFLOWS,CALCULATION_METHODS_AND_REFERENCES}.md`, `CLAUDE.md` 상태 스냅샷.

## 6. 구현 순서

### Phase 0 — 조사·기준선 (패키지 코드 수정 없음)

| # | 작업 | 산출물(프로젝트 `01_arcas_update_for_slurm/`) |
|---|---|---|
| 0-1 | pytest 기준선: `cb22bc8`, 두 `multi` env — **완료(791 passed, 2 skipped ×2)** | `06_logs/pytest_baseline_cb22bc8_{aarch64,x86_64}(261102).txt` |
| 0-2 | 계산 노드 → `clogin01` / `glogin01` BatchMode ssh + `sbatch --test-only` probe (CPU·GPU job 각 1개) | `07_tests/00_ssh_hop_probe/` |
| 0-3 | `squeue --json`, `sacct --json`, `scontrol show config` 실측 캡처 → test fixture | `07_tests/01_slurm_fixtures/` |
| 0-4 | VTST capability probe: GPU·CPU `vasp_std`·`vasp_gam` (A-9) → `capability_manifest` | `07_tests/02_vtst_capability/`, `02_assets/hangang_vtst_capability_manifest.yaml` |
| 0-5 | `5thEx_cpu` 1 rank job 대기 시간, CPU 1노드 NEB 1 step 시간(속도비) | `06_logs/` |
| 0-6 | endpoint manifest 사본(누리온 절대경로 → 한강 경로) + Hg IS `CONTCAR` 등록 | `02_assets/endpoint_manifests/` |

### Phase B — hull reference CSV (전제 B-0 충족 후, 반나절)

hull 계획서 §7 순서 그대로(parquet 고정 테스트 먼저 → repository → CSV 테스트 → workflow 1줄·artifacts·문서 → 두 env 전체 테스트 → 한강 실데이터 확인 → commit). parquet 실데이터 비교(§7-7, D9)는 WSL에서 후속.

### Phase 1 — 구조 이동·이름 중립화 (동작 불변, commit 1개)

`git mv for_nurion/{task_queue,controller,worker,submission}.py engine/`, §3.3 치환, 저장 형식은 **아직 바꾸지 않음**. 합격: 기준선과 같은 테스트 수 통과, `git diff -M`에서 이동이 rename으로 잡힘.

### Phase 2 — schema 7 + Scheduler adapter + 저장 형식 (commit 2~3개)

1. `engine/scheduler.py` Protocol, `for_nurion/pbs.py`를 Protocol에 맞춤, 엔진의 직접 호출을 adapter로 교체. 테스트 통과.
2. `configuration.py` schema 7 로더·queue별 runtime·snapshot v3, `nurion*.yaml` 변환. §3.4 저장 형식 변경.
3. `for_hangang/slurm.py` + `test_slurm.py` + `hangang_slurm_neb.yaml` + 계층 테스트 + 문서.

### Phase 3 — 한강 pilot (toy NEB, 작은 계)

Cu(111)+H 같은 작은 NEB 1건을 §4 YAML로 끝까지: create-bundle → submit-bundle(controller `5thEx_cpu`) → GPU·CPU worker 동시 분배 확인 → `scancel`로 worker 강제 중단 후 lease 복구 → controller 24 h handoff(짧은 walltime으로 유도) → 결과 part에 새 열 확인. 속도비로 `queue_plan` 순서·CPU `NCORE` 확정.

### Phase 4 — 운영 campaign

endpoint manifest로 Pt·Au·Pd·Cd·Ag·Cu·Hg·Ir·Ru campaign 생성. Pd·Cd는 IDPP 재시작(A-8). 결과는 A-5 경로.

## 7. 합격 기준

| 항목 | 기준 |
|---|---|
| 테스트 | 두 `multi` env에서 전체 통과. Phase 1은 기준선과 같은 수, Phase 2·B는 신규 포함 |
| 계층 | `test_layering.py` 통과 (`engine ↛ for_*`) |
| 형식 | 수정 대상 Python은 Ruff 0.17.3 check·format --check 통과 (env에 없으므로 임시 tool 디렉터리에 설치) |
| 누리온 호환 | `nurion_neb.yaml`(schema 7 변환본)로 PBS script를 생성해 `cb22bc8`이 만든 script와 지시어가 같다(테스트로 고정) |
| 한강 pilot | worker가 두 queue에 분배됨, 강제 중단 복구, handoff, 새 provenance 열, `mpi_cleanup` proof `slurm_allocation` |
| hull | hull 계획서 §8 그대로 (`len` 5,157,877, 화학계 660,882, 표본 EAH 300개 일치) |

## 8. 위험

| 위험 | 대응 |
|---|---|
| 계산 노드 → 로그인 노드 ssh가 막힘 | Phase 0-2에서 확인. 막히면 controller를 로그인 노드 `screen`으로 두는 대안을 별도 계획서로 (120분 CPU 시간 제한 때문에 polling만 가능) |
| `squeue --json` 스키마가 Slurm 버전마다 다름 | fixture에 버전 기록. adapter는 쓰는 필드만 읽는다 |
| `sacct` 집계 지연으로 `job_dead` 오판 | `squeue`에 없고 `sacct`에도 없으면 UNKNOWN → lease 만료까지 기다린다(기존 PBS 경로와 같은 보수적 규칙) |
| CPU queue에서 NEB가 24 h 안에 안 끝남 | warm-start 재개. pilot 속도비로 CPU queue를 endpoint/단일점 위주로 돌릴지 결정 |
| 파티션 한도 race (`squeue`→`sbatch` 사이) | 기존 PBS와 같은 `RuntimeError` → 다음 polling에서 재판단 |
| 베타 종료(12/14) 후 정책 변경 | `policy_snapshot_date`로 추적. YAML만 바꾼다 |

## 9. 범위 밖 (후속 계획서 후보)

외부 band seed 등록(A-8), 로그인 노드 controller, ASE 버전 guard 확장, `bulk_lemat.db` 중 CSV에 없는 5,699개 bulk 원인, zip 직접 읽기. (stage별 자원 지정은 운영 endpoint probe가 필요성을 확정해 2026-11-03 `single_structure` override로 구현했다 — §11.)

## 10. 남은 확인 (구현 전 사용자 답변 필요)

1. **A-2 구조 절충안** 동의 여부 (공통 엔진 한 벌 + `for_nurion/`·`for_hangang/` adapter, YAML `site:`로 교체).
2. **이름 2개**: 공통 엔진 디렉터리(`engine/` 제안), NEB queue별 자원 키(`neb_runtime.resources_by_queue` 제안).
3. **묶음 B 결정 B-D1~D9**의 추천안 승인.

## 11. 기록

- 2026-11-02: 작성. `main`=`cb22bc8`, ASE 3.27.0, `VASP_*` 환경변수, 제출 호스트 규칙 반영. pytest 기준선 두 env 모두 791 passed, 2 skipped (Phase 0-1 완료).
- 2026-11-03: 구현 (branch `feat/hangang-slurm`).
  - 묶음 B 완료 (`c3acf34`): hull reference CSV 폴더 읽기, 798 passed.
  - Phase 1 완료 (`2aeac5d`, `43eee44`): `engine/` 이동 + 이름 중립화, 동작 불변.
  - Phase 2 완료 (`3c844b7` adapter 계약·PBS 구현, `5b54df9` schema 7·snapshot v3·provenance 열,
    이어지는 commit에 Slurm adapter·`hangang_slurm_neb.yaml`·layering 테스트·문서). 837 passed, 2 skipped (두 env).
  - 설계 변경(계획 대비): ① 계산 노드에서 두 파티션 모두 로컬 `sbatch`가 되므로(§6 Phase 0-2 probe)
    controller의 ssh hop은 불필요하다. `submit_host`는 선택 키로 남겨 두었고 한강 YAML은 `null`이다.
    ② `mpi_cleanup_check(runtime, execution)`를 adapter 계약에 추가해 한강은 `squeue --steps`로 VASP step
    소멸을 확인한 뒤 `slurm_allocation` 증거를 남긴다(누리온 adapter는 증거를 만들지 않는다 — 기존과 동일).
    ③ Slurm adapter의 script helper(공통 export·entrypoint 줄)는 `engine/scheduler.py`로 모아 PBS와 공유한다.
  - Phase 0 산출물: ssh hop probe(`07_tests/00_ssh_hop_probe/`), Slurm JSON fixture(`07_tests/01_slurm_fixtures/`),
    VTST GPU probe 완료(std·gam ordinary/climbing rc=0, VTST 5.1, TOTAL-FORCE=raw force 확인). CPU probe는
    `5thEx_cpu` 대기 중(Priority).
  - 남은 것: CPU VTST probe → manifest schema 2 작성, Phase 3 pilot(toy NEB, scancel 복구, handoff), Phase 4.
- 2026-11-03 16:50 (campaign 감시 기록):
  - v3a `unary_Ag_path01--endpoint_final` 계산 실패(terminal): accepted endpoint의 static 검증에서 mobile 최대 힘
    0.038 eV/Å > 0.03. 같은 좌표(차이 7e-6 Å)·같은 에너지(-270.43056 eV)인데 누리온 완화 마지막 step은 0.0293으로
    기준을 간신히 통과했었다(archived 0.028). 빌드·KPAR·LREAL 차이의 힘 잡음(~0.01)이 원인이며 구조 문제가 아니다.
    Ag 밴드의 ordinary/climbing/force_validation은 `blocked_parent`로 실패 확정. 재시도 경로는 새 campaign뿐
    (`resume-campaign`은 만료 claim만 다룬다).
  - v3a `unary_Pt_path01--endpoint_final`(worker-00001, job 1206033, node1837/1875): VASP가 시작 직후 교착
    (OUTCAR k-point 목록 중간에서 끊김, 7 rank 100% CPU spin·1 rank futex, GPU 0%, 1.5 h 무출력, stderr 비어 있음).
    worker에는 진행 정체 감지가 없고 `task_timeout_s`=82800이라 24 h를 낭비하므로 16:44 `scancel`.
    worker는 SIGTERM을 받아도 claim을 놓지 않으므로 lease(7200 s, 마지막 heartbeat 16:39) 만료 후 controller가
    infrastructure 재시도로 되돌린다(예상 18:40).
  - 사용자 승인(17:00)으로 정체 감지 구현: HPC schema 8 = schema 7 + `worker.progress_stall_timeout_s`(정수,
    polling < 값 < task_timeout). runner가 계산 directory(하위 포함) 최신 mtime을 polling마다 보고 그 시간 동안
    새 출력이 없으면 process group을 끊고 `VaspProgressStalled`(TimeoutError 하위)를 낸다. static worker는
    `vasp_stall`/infrastructure/retryable, native stage는 기존 TimeoutError→infrastructure 경로를 탄다.
    실행 중인 v3a/v3b는 bundle의 옛 코드(schema 7)를 계속 쓴다. 같은 결정에서 Ag는 endpoint 검증 fmax 0.05로
    새 campaign(v3c)을 만들기로 했다.
  - 구현 commit `0c6d41b`(858 passed × 2 env). v3c(Ag만, endpoints.fmax_eV_A 0.05, hpc `hangang_slurm_neb_prod_v4.yaml`
    schema 8) 17:35 clogin에서 제출: controller 1207165(5thEx_cpu, Priority 대기). 5thEx_cpu는 이제 5 job(상한)이라
    v3a/v3b의 추가 CPU worker 제출은 v3c controller가 돌기 전까지 거부된다(옛 코드는 거부를 unknown receipt로
    남겨 그 campaign의 CPU slot 하나를 소모 — 영향은 bounded).
  - 밴드 단계 첫 실행 확인: IDPP는 worker 안에서 inline(Pd 29 step, Au 84 step, 0.1 eV/Å 수렴), VTST ordinary는
    IMAGES=8·KPAR=1·NCORE=1·1 rank/image로 GPU에서 정상 진행(첫 ionic step 125–280 s/image).
  - controller가 worker 종료 뒤 새 worker(1206779, 1206800)를 자동 제출함을 확인(GPU 5 job 상한 유지).
- 2026-11-03 22:30 (사용자 승인 후 수정):
  - **wrap 결함**: VASP가 CONTCAR/OUTCAR 좌표를 [0,1)로 wrap하는데 `_native_frame`은 고정 원자만 기준 좌표로 되돌리고
    mobile 표면 원자는 원문 그대로 두었다. IS/FS에서 다르게 wrap된 표면 원자(Cu 5개, Au 3개, 변위 = 격자벡터)를
    `periodic_policy: explicit` 보간이 셀 건너편으로 끌고 가 image 1–8의 표면층이 흐트러졌다(Cu +37 eV, Au +10 eV;
    `09_plots/preview/`). `periodic_branch_tolerance_A`는 인접 image 차이만 보므로 9등분된 점프를 잡지 못했다.
    매니페스트 자체도 Pt(O_a raw 7.4 vs MIC 1.4 Å)·Ag(O_b 7.5 vs 1.8 Å)는 흡착종이 wrap돼 있어 누리온 v2a 설정에서도
    같은 결과가 났을 것이다. 수정: `_native_frame`이 mobile 원자도 기준 구조(endpoint는 manifest, band는 seed image)
    기준 MIC 변위로 unwrap(`validation.native_unwrap_maximum_displacement_A`, 반셀 미만 강제), 운영 campaign은
    `periodic_policy: per_atom_mic`.
  - **예산 결함**: worker가 직접 끊은 attempt(정체·시간 초과)의 소비를 unknown으로 기록해 재시도가
    "consumption unknown"으로 영구히 막혔다(v3a Pt endpoint_final, v3c Ag ordinary). 수정: TimeoutError 계열로 끝난
    attempt는 observer가 기록한 누적 step을 확정값으로 charge(`consumption_source: observed_native_steps`).
  - 관측: GPU VASP 시작 직후 교착이 오늘 두 번(Pt endpoint node1837/1875, Ag NEB node1779/1783) — 노드 특정이 아니다.
    정체 감지는 정상 작동(30 min 뒤 종료·infrastructure 재시도). 원인은 미상(NVHPC/OpenACC 빌드 의심).
  - Cd ordinary는 300 step 한도까지 미수렴(image 1 힘 0.92 eV/Å, IS보다 1.5 eV 낮은 사실상 장벽 없는 절단).
  - 21:59 사용자가 프로젝트 폴더를 `02_GEN` → `02_GEN_project`로 바꿔 v3a/v3b controller·worker가 절대경로
    FileNotFoundError로 전부 종료(v3c는 이미 끝남). 프로젝트 설정·스크립트 29개 파일의 경로를 치환했고 옛 campaign은
    기록으로 둔다. 재구성 campaign: v3d(Pt Pd Ag Cd Cu, endpoint fmax 0.05, per_atom_mic), v3e(Hg Au).
  - 수정 commit `a22198f`(864 passed × 2 env). 23:00 clogin에서 제출: v3d controller 1208668, v3e controller 1208669,
    CPU NCORE probe 재제출 1208657(모두 5thEx_cpu Priority 대기).
  - 23:40 사용자 지시: 내 job은 GPU 최대 3노드·CPU 최대 3노드(나머지 슬롯은 사용자 용도). v3d/v3e·probe 취소, 7원소를
    campaign 하나(v3f: warm-start endpoint 0.03, per_atom_mic, unwrap)로 묶어 hpc `prod_v5`(GPU worker 1×2노드, CPU worker
    1×1노드, controller 공유 노드, maximum_active_band_jobs 2)로 재제출. Ir/Ru는 IS seed(O–O 이미 절단)를 다시 만들어야 한다.
- 2026-11-04 v3f 관찰(controller 1208889, 08:53 시작)
  - warm-start endpoint는 예상대로 1–7 step에 끝났다(Pd·Au·Cd·Ag IS/FS 8개). Hg FS는 attempt 1이 37 step에서 GPU 교착
    (stall 감지가 30 min 뒤 종료, 예산 38 step 차감, checkpoint 30에서 재개 확인), attempt 2는 25 step부터 원자 변위 0.6 Å인데
    에너지 −88→−638 eV·힘 156 eV/Å로 SCF가 무너진 뒤 다시 교착. v3b의 Hg IS도 100 step 이후 같은 식으로 발산했었다(fmax 45).
    발산한 iteration 30 checkpoint가 commit되어 다음 warm-start 기준이 될 상황이라 receipt 파일을
    `05_runs/campaigns/unary_ooh_neb_hangang_v3f_manual_backup/`로 옮겼다(commit은 보존). → checkpoint commit에 물리 건전성
    검사가 없는 것은 ARCAS 결함으로 남긴다(미수정).
  - GPU 교착은 하루 5회(Pt, Ag NEB, Hg×2, Ag IS; 노드 2쌍, 시작 시·실행 중 모두). 유력 원인: 5thEx prelude가
    `aws-ofi-nccl` 모듈을 올리지 않아 2노드 NCCL이 Slingshot libfabric 대신 소켓으로 떨어진다(매뉴얼 03_vasp_usage의
    미검증 항목). 검증 job `07_tests/06_gpu_nccl_ofi_probe/`(2노드 8 rank, 모듈 유/무, NCCL_DEBUG=INFO)와 hpc `prod_v6`
    (prelude에 `module load aws-ofi-nccl`)를 준비했다.
  - a22198f의 MIC unwrap이 band에서는 IS 하나를 기준으로 모든 이미지를 검사해 정상 출력(image 7–9는 O가 IS 대비 3.2–4.2 Å)도
    `native_unwrap_maximum_displacement_A`(3.0)를 넘겨 Pd·Cd ordinary가 terminal 실패(13:28, 13:40). `_native_result`가
    이미지별 입력 구조에서 출발해 step마다 직전 복원 좌표를 기준으로 삼도록 수정(851 unit passed × 2 env). v3f는 band를
    하나도 완성할 수 없으므로 취소하고, 검증 통과 후 v3g(prod_v6, Hg 제외 권고)로 재제출한다.
  - 14:12 probe 1211847(node1799/1803) 결과: 모듈 없이는 NCCL이 `NET/Plugin: Could not find libnccl-net.so` → `Using network
    Socket`(bond0 관리망)이고, `module load aws-ofi-nccl`이면 `NET/OFI Initializing aws-ofi-nccl 1.20.0`(libfabric 2.3)으로
    붙는다. 두 실행 모두 1 step은 정상 종료(교착은 간헐적이라 1회로 재현 여부는 못 본다). 패키지 `hangang_slurm_neb.yaml`
    5thEx prelude에도 같은 줄을 넣었다. 13:50 v3f 취소, 14:15 v3g(6원소, Hg 제외, fa3a855 + prod_v6) clogin에서 submit-bundle
    → controller 1212046(5thEx_cpu Priority 대기).

## 12. 자체 검토 (2026-11-03, 사용자 요청: 대원칙·범위·버그 위험)

| 항목 | 검토 결과 | 조치 |
|---|---|---|
| 잘못된 전제 | §2.2 B-0 "`reference.csv`가 풀려 있지 않다"는 `ls \| head` 출력이 잘린 것을 잘못 읽은 것 | 삭제. 실데이터 sha256 재확인 |
| ssh hop 가정 (§3.2, §4) | 계산 노드→로그인 노드 ssh는 공개키 인증이 막혀 있다. 반면 계산 노드에서 두 파티션 모두 로컬 `sbatch`가 된다 | controller는 로컬 제출. `submit_host`는 선택 키로만 유지 |
| 대원칙 [4] 중복 | Slurm/PBS adapter가 export·entrypoint 줄을 각자 만들면 두 벌 | `engine/scheduler.py` 공용 helper로 통합 |
| 대원칙 [3] 하드코딩 | 상태 문자 표·housekeeping step 접미사·job name 규칙은 scheduler 어휘(schema)라 모듈 상수. 한강 comment/한도/경로는 전부 YAML | 그대로 |
| 대원칙 [6] 용어 | `queue`(엔진 어휘)와 Slurm `partition`이 섞일 수 있음 | adapter 경계에서만 변환(`partition`→`queue`), 엔진·YAML은 `queue` |
| 다른 부분 수정 | hull 묶음 B를 제외하면 `storage/vasp_validation_repository.py`의 열 이름(계획된 provenance 변경)만 건드렸다. 물리 설정·NEB 평가 로직·property schema 무변경 | — |
| 버그 위험 1 | `sbatch --parsable`이 stderr 경고와 함께 `jobid;cluster`를 낼 수 있음 | 숫자로 시작하는 마지막 줄만 받고 `;` 앞만 사용 (테스트 고정) |
| 버그 위험 2 | 한강 cli_filter가 제출 cwd를 /scratch·/appsdata로 제한 | 제출 cwd를 script 디렉터리(campaign/launchers)로 고정 |
| 버그 위험 3 | `squeue --json`의 `job_state`가 목록이고 `sacct`는 "CANCELLED by uid" 형태 | 첫 token만 기본 상태로 해석 (테스트 고정) |
| 버그 위험 4 | 환경변수(`VASP_GPU_STD` 등)가 ssh 비대화 shell·batch job에 전달되는가 | 계산 노드 probe에서 확인됨(sbatch `--export=ALL`). preflight가 미정의면 즉시 오류 |
| 버그 위험 5 | preflight Python이 queue Python과 다르면 controller import 버전 불일치 | `_require_submission_python`: controller 후보 queue의 Python과 같아야 함 |
| 버그 위험 6 | 복구 generation에서 queue를 새로 켜는 경우 | 원 snapshot에 있던 queue는 불변 검사, 새 queue는 새 generation에 pin |
| 미검증 | Slurm adapter는 fixture 기반 단위 테스트만 통과했다. 실제 `sbatch`·`sacct`·`scontrol show hostnames`·`squeue --steps` 호출과 24 h handoff는 Phase 3 pilot에서 검증한다 | Phase 3 |
- 2026-11-03 Phase 3 pilot (`05_runs/campaigns/pilot_cu111_h_v1`, GPU 전용 YAML, Cu(111)+H 13원자):
  - 경로 검증 성공: create-bundle → submit-bundle preflight(VASP sha256·POTCAR·VTST manifest schema 2·
    Slurm 명령 pin) → controller(5thEx, gpu:1) → worker 2개 자동 제출(2노드×4 GPU) → `srun` VASP 실행 →
    실패 기록·DAG 전파. 발견·수정한 버그: 공유 GPU job의 `--cpus-per-task` 거부(`33d88dc`),
    `{cpus_per_rank}` token 미치환(`5b5e96e`).
  - 남은 문제(ARCAS 밖): endpoint 완화가 GPU VASP 안에서 `CUDA_ERROR_ILLEGAL_ADDRESS`(redis_pw)로 죽는다.
    rank matrix(`07_tests/04_gpu_rank_matrix`): 8 rank·KPAR=1 재현, 4 rank·KPAR=1 정상, 8 rank·KPAR=2/4 정상.
    → 작은 계를 많은 GPU rank에 band 분산할 때의 OpenACC 빌드 문제. 대응: pilot은 `n_images_total: 6`
    (image당 2 rank)로 `5thEx: {NCORE: 1, KPAR: 2}`. 운영 campaign(57원자)은 수동 Pd/Cd(8 rank, KPAR=1)가
    정상이었으므로 그대로 두되 첫 campaign에서 endpoint 단계를 확인한다. stage별 자원 지정(§9)의 필요 근거.
- 2026-11-03 pilot v2 (`pilot_cu111_h_v2`, 6 images, GPU KPAR=2): **Slurm 경로 end-to-end 완료.** controller
  1202395 → worker 2개 → endpoint 2개 완화(5 step) → IDPP → ordinary NEB 14 step(checkpoint commit 5·10·14)
  → finalize `status.yaml complete`. 물리 결과는 `ordinary_invalid: neb_residual_not_converged`(ARCAS raw-force
  잔차 기준 미달, 40 step 한도의 장난감 계)라 CI는 `blocked_parent`로 끝났다 — Slurm과 무관한 평가 결과.
  새 코드(cgroup 기반 사망 검증 `d744d28`)는 이 campaign의 source snapshot에 없으므로 scancel 복구·handoff는
  pilot v3(`hangang_slurm_neb_pilot_gpu_recovery.yaml`: worker lease 600 s, controller walltime 30 min)로 검증한다.
- 2026-11-03 pilot v3 (`pilot_cu111_h_v3_recovery`, 새 코드 `d744d28`, worker lease 600 s, controller walltime 30 min):
  - **controller handoff 성공**: 1202497 → 1202570 (walltime margin에서 `controller-00002.pbs` 제출, `resubmitted`).
  - **scancel 복구 성공**: ordinary band 2 step 진행 중 worker 1202498을 `scancel`(02:33:26). lease 만료 뒤
    controller가 `sacct` CANCELLED + snapshot에 pin된 `proctrack/cgroup`으로 사망 확정
    (`verified_allocation_shutdown_by_cgroup_proctrack`), claim을 infrastructure retry(attempt 2)로 pending에
    되돌리고 worker 1202584를 재제출(02:44). 증거는 claim state의 `job_death_evidence`와 band budget ledger에 남았다.
  - Phase 3 합격 기준(§7 "한강 pilot") 중 두 queue 동시 분배만 남았다 — CPU VTST probe 완료 후 운영 YAML로 확인.
- 2026-11-03 pilot v4 (`pilot_cu111_h_v4_prod`, 운영 YAML `hangang_slurm_neb.yaml` + CPU·GPU 통합 manifest,
  clogin에서 submit-bundle): controller 1202585가 `5thEx_cpu` 계산 노드(cnode0766)에서 GPU worker 2개를 교차 제출했고,
  GPU 사용자 한도 5를 채우자(filler job) 다음 worker 1202597을 `5thEx_cpu`로 보냈다 — **두 queue 동시 분배 확인**.
  CPU VTST probe(1201853/1201855)는 01:21에 완료, std·gam ordinary/climbing rc=0, raw force 확인.
  manifest schema 2: `02_assets/hangang_vtst_capability_manifest(261103).yaml` (5thEx + 5thEx_cpu).
- 2026-11-03 pilot v3 완료(`status: complete`): controller handoff 3회(1202497→1202570→1202606→1202676), scancel 복구 후
  band warm-start로 ordinary 재개(checkpoint commit step 10), finalize까지 도달. 물리 결과는 v2와 같이
  `ordinary_invalid`(장난감 계). pilot v4는 두 queue 분배 확인 후 controller를 취소했다(수정 전 코드의
  ready_count 과다 제출 — `b94fae7`에서 수정). CPU worker 1202597은 대기열에 남겨 x86 실행을 확인한다.
- Phase 3 합격 기준(§7) 충족: 두 queue 분배·강제 중단 복구·handoff·새 provenance 열·`mpi_cleanup` 증거(cgroup 기반).
  Phase 4(운영 campaign)는 사용자가 `feat/hangang-slurm`을 검토·병합한 뒤 endpoint manifest로 시작한다.
- 2026-11-03 pilot v4 후속: CPU controller(5thEx_cpu, mem 2974M/CPU)가 제출한 GPU worker 1202587의 VASP step이
  `oom_kill`로 죽고 step이 매달렸다(job 자체 mem은 1.56 TB로 정상). 원인은 중첩 `sbatch --export=ALL`이 부모
  allocation의 `SLURM_*`(mem/cpu 설정)를 worker job에 복사하고 worker의 `srun`이 그 값으로 step을 만든 것.
  adapter가 제출 환경에서 `SLURM_*`/`SBATCH_*`/`SRUN_*`를 제거한다(`submission_environment`). v4 job은 취소.
  pilot v5(운영 YAML, 새 코드)로 CPU controller → GPU/CPU worker 실행을 다시 확인한다.
- 2026-11-03 pilot v5 완료(`status: complete`, 운영 YAML, 새 코드 `08dd920`): `5thEx_cpu` controller 1202729가 GPU
  worker를 제출했고 OOM·CUDA 오류 없이 endpoint 2개 + ordinary(14 step)를 끝내 finalize했다. `ready_count` 수정으로
  worker 과다 제출은 사라졌다(worker script 2개). 미확인으로 남는 것: ARCAS worker가 `5thEx_cpu`에서 실제 VASP를
  실행하는 장면(worker 하나가 band의 모든 stage를 이어받아 GPU에 머물렀다). VASP 자체의 CPU 256 rank 실행은 VTST
  probe로, CPU queue로의 dispatch는 v4로 확인됐다. 운영 campaign 첫 회에서 CPU worker 실행을 확인한다.
- 2026-11-03 운영 endpoint probe(`07_tests/05_production_endpoint_probe`, Pt IS pin 57원자, k 5×5×1, 운영 protocol):
  GPU 2노드×4 rank·KPAR=1(운영 YAML 그대로)에서 **`CUDA_ERROR_ILLEGAL_ADDRESS` 재현**(34 s). 8 rank·KPAR=2는 정상
  (1 step 159 s, pin 구조라 바로 수렴), 4 rank·KPAR=1도 정상이지만 809 s로 5배 느리다. → 작은 계만의 문제가 아니라 GPU 빌드가 구조 하나를 8 rank에 band 분산하면
  죽는 것이며, band 단계(image당 1 rank, KPAR=1)와 endpoint 단계(구조 하나가 8 rank)의 요구가 다르다. 그래서
  §9에 미뤘던 stage별 자원 지정을 최소 형태로 구현했다: `neb_runtime.resources_by_queue.<q>.single_structure`
  (선택 mapping, 기본값 위에 덮어씀)를 endpoint 완화·force validation task(`SINGLE_STRUCTURE_TASK_KINDS`)에만
  적용한다(`HpcConfig.neb_resources(queue, single_structure=...)`, `_split_single_structure_resources`,
  neb.py 호출부 1곳). 검증은 band·단일 구조 두 mapping 모두 `rank_layout`으로 하고 schema 번호는 유지한다(선택 키
  추가, 기존 YAML 호환). `hangang_slurm_neb.yaml`의 `5thEx`에 `single_structure: {KPAR: 2}`. 테스트 846 passed × 2 env.
  CPU NCORE 비교 probe(32 rank NCORE 8/16/32, 256 rank NCORE 8/16)는 1204873으로 대기 중(파티션 만석).
- 2026-11-03 Phase 4 준비(프로젝트 `01_docs/03_phase4_campaign_design(261103).md`): campaign 둘 — v3a(Pt·Pd·Ag·Cd·Cu,
  DFT-accepted endpoint, relaxation false)·v3b(Hg·Au, warm start, relaxation true). Hg는 한강 수동 CONTCAR(A-10),
  Cu는 누리온 accepted commit CONTCAR, Au는 누리온 마지막 CONTCAR를 `build_endpoint_from_contcar.py`로 seed 순서에
  되돌렸다(고정 원자 pin, 이동 원자 MIC). Ir·Ru는 seed 결함(IS에 O–O 결합 없음)으로 제외. 두 campaign 모두
  create-bundle 검증 통과(task 25·10).
- 2026-11-03 13:30 v3a(controller 1205019)·v3b(1205020) clogin에서 submit-bundle. Slurm 추정(다음날 13:55)과 달리 14:58에
  둘 다 `5thEx_cpu` cnode0791에서 시작. 첫 polling에서 드러난 엔진 결함 2개(두 campaign 모두 bundle 안의 옛 source로 돌므로
  이번 campaign에는 적용되지 않고, 영향은 아래처럼 제한적이다):
  1. `ready_count`가 owner 없는 band의 endpoint 2개를 worker 2개로 셌다 → v3b가 band 2개에 worker 4개 제출(GPU 3 + CPU 1),
     v3a는 GPU 사용자 한도에 막혀 2개. 수정: band당 1개로 센다(`len(bands)`). 옛 코드의 낭비는 band당 최대 worker 1개가
     빈손으로 즉시 종료하는 것이며, 그 worker가 대기열에 머무는 동안 다른 band의 제출이 늦어진다.
  2. 두 controller가 같은 cycle에 제출해 사용자 한도 race로 거부된 sbatch가 `unknown` receipt로 남아 `_native_occupied`가
     영구히 allocation으로 셌다(v3a worker-00003). 수정: 로컬 sbatch/qsub 비정상 종료는 `SubmissionRejected`로 올리고
     receipt를 `rejected`(job 없음)로 남겨 세지 않는다. ssh 경유 실패는 응답 유실일 수 있어 `unknown` 유지. v3a는
     `maximum_active_band_jobs` 8 중 1을 잃은 상태로 돈다(band 5개라 당장 영향 없음, receipt가 더 쌓이면 재검토).
  테스트 849 passed × 2 env.
- 2026-11-04 17:15 v3g 취소·v3h 재제출. v3g GPU worker(1213253) `.err`에 `Unable to locate a modulefile for 'aws-ofi-nccl'`:
  controller(5thEx_cpu, x86_64)의 `sbatch --export=ALL`이 clogin에서 상속한 x86_64 MODULEPATH를 GPU worker에 넘기고, 이 모듈은
  `library.aarch64`에만 있다(06 probe는 glogin에서 제출해 통과했으므로 놓쳤다). 1노드 GPU 확인 job(1213290, 프로젝트
  `07_tests/07_gpu_modulepath_check`)에서 `module use /apps/Modules/modulefiles/library.aarch64` 뒤 load가 상속 환경에서도
  NCCL_NET="AWS Libfabric"·FI_CXI_*를 준다. `hangang_slurm_neb.yaml` 5thEx prelude에 그 줄을 추가(테스트 102 passed × 2 env).
  일반화하면 controller와 worker의 architecture가 다를 때 사용자 환경(MODULEPATH·PATH)이 교차 상속되는 문제인데, launcher가
  python·VASP를 절대경로로 쓰므로 모듈 경로만 YAML에서 바로잡는다. v3g는 Pd endpoint_final 1 step 뒤 취소돼 손실 없음.
- 2026-11-06 VTST OUTCAR parser 수정: Au ordinary의 잔차 누락으로 CI가 차단된 원인을 바로잡음. 실제 힘 요약의 max atom과 moving TOTEN 기반 CI 추론(전체 밴드 최고점 검증 유지)을 반영한 commit: `3d01d3b3985d46045b41d5e084e405225281646f`. CAIMER multi 전체 테스트 875 passed, 2 skipped. 이후 사용자 제공 Au image 01 원본을 재판독해 ionic frame·잔차 이력 각 86개, 마지막 잔차 0.054868 eV/Å와 정상 수렴을 확인했다. 실제 최종 스텝 발췌를 회귀 fixture에 추가한 뒤 전체 테스트 876 passed, 2 skipped를 확인했으며, 전체 8-image 최대 잔차는 나머지 OUTCAR가 없어 아직 대조하지 않았다. 한강에서 8-image 전체로 재판독한 밴드 잔차는 step 86에서 0.092701 eV/Å(image 06)이다(2026-11-06).
- 2026-11-08 v3h 미수렴 진단과 endpoint 변위 경고: Ag·Cd·Pd·Cu ordinary가 300 step에 미수렴한 원인은 코드가 아니라 FS 정의였다. 누리온 kit의 FS(predeclared path_01 O+OH)는 OH가 IS 자리에서 2.4–4.7 Å 떨어진 site에 있어 밴드가 O–O 절단과 표면 이동을 함께 담았고, 절단은 IS–image 1 사이로 빠져 image들이 IS 아래로 미끄러졌다(Pd는 H가 O에서 떨어져 표면 단독 흡착). 수렴한 Au는 1.9 Å. 입력 생성(INCAR·KPOINTS·고정 원자·IDPP·endpoint 에너지)은 일관성을 확인했다. 조치: `endpoint_mobile_displacement`(calculations.neb.validation)로 IS→FS 변위를 재어 `neb_cases.yaml`에 기록하고 `validation.maximum_endpoint_mobile_displacement_A`(기본 2.5 Å) 초과 시 `UserWarning`(거부 아님). EFIRST/ELAST는 국소 FS로 가면 VTST 기본 가정(endpoint가 이웃보다 낮음)이 맞으므로 넣지 않는다. 진단 그림: 프로젝트 `09_plots/02_neb_diagnosis_v3h`, `03_neb_structures_v3h`.

## 13. worker-only 운용 (2026-11)

- 작성: 2026-11-23. 기준 commit `6f1d825`(`feat/hangang-slurm`). WSL에서 구현·검증했고 한강 두 `multi` env 확인은 남아 있다.

### 13.1 근거

한강에서 controller는 CPU 파티션(`5thEx_cpu`, 공유 노드 1 core)에, worker는 GPU 파티션(`5thEx`, 2노드 exclusive)에 제출된다. `5thEx_cpu`는 노드가 40개뿐이라 controller가 오래 대기했다.

| campaign | controller | 결과 |
|---|---|---|
| v4a (11-09) | 34 h 뒤 시작 | 그동안 직접 제출한 GPU worker가 먼저 계산 |
| v4b (11-10) | 시작했으나 `squeue` socket timeout으로 FAILED | stale claim 1개 남음 |
| v4c (11-22) | 15 h 넘게 PD, 한 번도 시작 못 함 | 직접 제출한 worker 1개가 task 10개를 모두 끝내 campaign 완료 |

controller 없이도 campaign은 끝까지 돈다. file queue가 stage DAG(parent/`blocked_parent`), band owner lock, claim을 처리하고 commit은 worker가 한다. controller의 실제 역할은 셋뿐이다.

| controller 역할 | worker-only 대체 수단 |
|---|---|
| worker 제출 (`select_worker_queue` → `_write_next_worker_script` → `_submit_native_worker`) | `submit-worker` (같은 함수를 같은 모듈에서 호출) |
| 죽은 claim 회수 (`recover_expired`, `_recovery_audit`, `_claim_dead`) | `submit-worker --recover`, `resume-campaign --no-controller` (공용 helper `recover_expired_claims`) |
| 자기 재제출 (walltime margin) | 없음 — 필요 없다 |

이전에는 프로젝트 스크립트 `submit_direct_worker.py`가 controller의 private 함수를 import해 첫째 역할만 대신했다. 둘째 역할은 대체 수단이 없어 worker가 GPU 교착·walltime으로 죽으면 그 task가 claimed로 남고, band lock 때문에 같은 band의 다음 stage까지 막혔다. 이 스크립트는 이번 변경 뒤 쓰지 않는다.

### 13.2 결정 (2026-11-23 사용자 승인)

| 항목 | 결정 | 이유 |
|---|---|---|
| 제출 판단 | controller와 같은 `min(ready, maximum_active_band_jobs − occupied) ≥ 1`일 때만 제출. 그다음 `select_worker_queue(controller_queue=None)`가 요청 queue를 골라야 제출 | 수동 제출도 band 상한·사용자 한도를 controller와 같게 지킨다 |
| 범위 | native(NEB) campaign 전용 | static 경로는 제출 receipt가 없어 중복 제출을 막을 근거가 없다 |
| generation | 환경변수가 아니라 `submission.yaml`의 `latest_resume_receipt`에 기록된 `runtime_snapshot`·`hpc_config`를 쓴다(`_current_runtime_paths`) | loader 기본값은 job script가 export하는 환경변수이고 없으면 generation 1이다. 로그인 노드 명령은 resume한 새 코드 대신 옛 source로 worker script를 쓰게 된다. 거부된 resume도 generation 파일을 남기므로 디렉터리 최댓값은 쓰지 않는다 |
| 살아 있는 controller | claim heartbeat가 controller `lease_s` 안이면 `controller_active`로 제출·회수하지 않는다(`_controller_heartbeat`, controller 시작 판정과 같은 helper) | worker 번호 충돌(script 쓰기의 `FileExistsError`가 controller를 실패시킴)과 동시 회수 방지. 아직 시작하지 않은 controller(v4a)는 claim이 없으므로 막지 않는다 |
| 거부 이유 | `reason`: `controller_active`, `campaign_complete`, `no_ready_task`, `band_limit`, `queue_limit`, 제출하면 `None`. CLI exit code는 `reason`이 있으면 1 | 제출하지 않은 이유를 shell과 사람이 구분한다 |
| queue | 요청 queue가 `worker.queue_plan`에 있고 enabled가 아니면 `ValueError`. queue_plan 앞 queue에 자리가 있으면 뒤 queue 요청은 `queue_limit`(controller 우선순위와 같음) | |
| `--dry-run` | script·receipt·job을 만들지 않을 뿐 읽기 전용은 아니다. `ready_count`의 blocked 전파, `_native_occupied`의 끝난 receipt 갱신, `--recover`의 회수는 그대로 일어난다 | controller가 매 polling마다 하는 멱등 정리다 |
| 상태 | `submission.yaml`의 `status`는 `submitted`·`worker_only`·`resumed`. `--no-controller` resume 뒤에도 `worker_only`(그때 `controller_job_id`는 null). 모드가 엇갈린 submit 재호출(worker-only에 controller, controller에 worker-only)은 거부하고 전환은 `resume-campaign`으로 한다 | `status == worker_only` ⇔ controller 없음 |
| 이름 | `prepare_tower_vasp_campaign`, `submit_tower_vasp_worker`, `recover_expired_claims`, `_next_worker_id`, `_current_runtime_paths`, `_controller_heartbeat`, CLI `submit-worker`·`--no-controller`·`--recover`·`--dry-run` | 대원칙 [7] 이름 사전 상의 |

### 13.3 잃는 것과 제약

- 자동 worker 보충이 없다. 죽은 worker의 band는 다음 `submit-worker --recover`까지 막힌다.
- controller 자기 재제출과 실패 감사(`controller_failures`)가 없다.
- controller가 `complete`에서 부르던 `finalize_neb`가 돌지 않는다. 끝나면 `_finalize`를 직접 실행한다. finalize는 HPC 설정에서 shard 수만 쓰므로 generation과 무관하다.
- `unknown` 제출 receipt(응답 유실)는 `_native_occupied`가 계속 band slot으로 센다. 정리 수단은 없다. 한강 YAML은 `submit_host: null`이라 로컬 `sbatch` 실패는 `rejected`로 남아 거의 생기지 않는다.
- worker-only campaign을 controller로 되돌리는 `resume-campaign`은 그 campaign의 worker가 하나라도 실행·대기 중이면 거부된다.
- 이미 만든 bundle은 commit이 다르면 `submit-bundle`이 거부하므로(`_verified_arcas_checkout`) `--no-controller`를 쓰려면 새 commit으로 bundle을 다시 만든다. 이미 돌고 있는 campaign에는 새 checkout의 `submit-worker`를 그대로 쓸 수 있다(campaign 파일만 읽고 worker는 campaign snapshot의 코드로 돈다).

### 13.4 운용 규칙

- 하루 한 번 `submit-worker --recover`를 사람이 실행한다. 자동 루프·cron·재제출 감시는 쓰지 않는다(한강 정책: 자동 재제출 금지). agent가 실행할 때는 sbatch와 같으므로 매번 사용자 확인을 받는다.
- GPU worker는 glogin, CPU worker는 clogin에서 실행한다. clogin에서 GPU worker를 낼 때는 `ssh glogin01 '<aarch64 multi python> -m arcas.workflows.tower_vasp.entrypoint submit-worker --campaign <campaign> --queue 5thEx --recover'` 형태로 그대로 보인다.
- 같은 campaign에 `submit-worker`를 동시에 둘 이상 실행하지 않는다.
- 먼저 `--dry-run`으로 `ready`·`occupied`·`selected_queue`를 본 뒤 제출한다.

```bash
# clogin: bundle 검증·task 등록 (controller 없음)
python -m arcas.workflows.tower_vasp.entrypoint submit-bundle --bundle <tgz> --campaign-parent <dir> --hpc-config <hpc.yaml> --no-controller
# glogin: GPU worker 하나 (회수 포함)
python -m arcas.workflows.tower_vasp.entrypoint submit-worker --campaign <campaign> --queue 5thEx --recover
# 새 코드로 재개 (clogin, worker가 모두 끝난 뒤)
python -m arcas.workflows.tower_vasp.entrypoint resume-campaign --campaign <campaign> --hpc-config <hpc.yaml> --expired-claim-action retry --no-controller
# 끝난 뒤 결과 정리
python -m arcas.workflows.tower_vasp.entrypoint _finalize <campaign>
```

### 13.5 검증

| 항목 | 결과 |
|---|---|
| WSL `multi`(x86_64, ASE 3.26.0) 전체 | 858 passed, 2 skipped, 34 failed. 34건은 기준선 `6f1d825`와 같은 목록(ASE 3.27 guard·SevenNet 모델 파일 부재). 전체 실행 6회 중 4회는 정확히 이 결과였고, 2회는 수정하지 않은 모듈의 시간·동시성 테스트가 1건씩 더 실패했다(`test_task_queue::test_two_workers_cannot_claim_the_same_task`, `test_vasp_parser_runner::test_runner_stall_detection_counts_nested_output_as_progress`). 두 테스트는 단독 반복 30·40회에서 실패 0이고, 기준선 전체 실행 4회에서는 나오지 않았다 — 간헐 실패로 보며 한강 실행에서 다시 본다 |
| 새 테스트 14개 | submit-worker (a) ready 0 (b) band 상한 (c) script·receipt와 `queue_limit` (d) dry-run (e) recover (f) 최신 generation·환경변수 무시 (g) 살아 있는 controller, 입력 검증; worker-only 제출 멱등·모드 엇갈림 거부; `--no-controller` resume; worker-only → controller resume; CLI 3종 |
| 기존 테스트 | 수정 없이 통과(controller 모드·누리온 PBS 경로 포함). `test_submission.py`는 `ruff format`이 기존 한 줄도 함께 정렬했다 |
| ruff 0.17.3 | 수정 파일 6개 check·format --check 통과 |
| 남은 것 | 한강 두 `multi` env 전체 테스트, 실제 `submit-worker` 첫 제출(시험 campaign) |
