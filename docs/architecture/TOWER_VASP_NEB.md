# Tower VASP NEB

Native VASP/VTST로 endpoint relaxation, ordinary NEB, 선택적 CI-NEB를 실행한다. 기존 static Tower protocol과 backend별 재시작 계약은 유지한다. 이 문서의 CPU 검증은 실제 VASP/VTST binary 또는 누리온 MPI 실행 검증을 대체하지 않는다.

## 공개 진입점

```python
from arcas.workflows.tower_vasp.neb import prepare_neb, collect_neb, finalize_neb

campaign = prepare_neb(
    "unary_ooh_vasp_neb.yaml",
    "/new/campaign",
    hpc_config_path="nurion_vasp_neb_runtime.yaml",
)
# 결과가 생긴 뒤 같은 immutable 평가 근거를 재집계한다.
status = collect_neb(campaign)
```

준비는 계산이나 PBS 제출을 실행하지 않는다. 기존 Tower CLI의 `create-bundle --config ... --campaign ... --hpc-config ... --output ...`이 준비와 배포 archive를 연결한다. submit, worker, collect, finalize는 기존 Tower/PBS 진입점에서 calculation_type별로 분기한다. native band는 이미지 하나씩 분리하지 않고 단계당 VASP MPI 실행 하나다.

새로운 주요 이름은 `StageConfig`, `BandConfig`, `BandFrame`, `StageResult`, `BandCheck`, `BandRepository`, `NebCampaign`, `ParentBand`이다. 서로 다른 모듈의 BandConfig는 내부에서 정의 모듈을 직접 import하여 구분한다.

## 책임과 import

- calculations/neb: backend 중립 UID/원자 대응·셀·이동 마스크·PBC와 IDPP. SevenNet 지원 제한은 기존 실행 경로에 남는다.
- calculations/vasp: electronic protocol, 공통 single-structure writer/parser/process, native band writer/parser/수렴·기하 검증.
- adsorption: BondPolicy와 reaction-aware anomaly. 계산 계층은 OOH를 하드코딩하지 않는다.
- properties/reaction_path: 에너지와 좌표 배열에서 경로 길이·정/역 path height·반응에너지 산술.
- storage: immutable commit/trajectory Parquet/단계 예산 ledger. scheduler ownership은 저장 계층에 없다.
- tower_vasp: 원본 고정, DAG, 평가·반응 검증·저장·보고서 연결. 기존 scheduler 무관 file queue(`engine/task_queue`)가 claim/generation fencing을 소유한다.
- reaction_path_report: 저장된 중립 결과와 properties 설정만 받아 PNG/SVG를 출력한다. SevenNet/NEB 실행/PBS를 import하지 않는다.

기존 static exact INCAR set, 계층 금지 edge와 clean Git/origin/checksum guard를 완화하지 않는다.

## HPC site와 scheduler adapter (schema 8, 2026-11-03)

Tower VASP 실행부는 scheduler를 모르는 공통 엔진과 site별 adapter로 나뉜다.

```text
workflows/tower_vasp/engine/      task_queue · controller · worker · submission · scheduler(계약)
workflows/tower_vasp/for_nurion/  pbs.py   PbsScheduler   (KISTI 누리온, PBS)
workflows/tower_vasp/for_hangang/ slurm.py SlurmScheduler (KISTI 한강, Slurm 26.05)
```

- YAML `site: nurion|hangang`이 `for_<site>.SCHEDULER`를 고르고(`engine.scheduler.load_scheduler`),
  `scheduler.kind`(`pbs|slurm`)가 adapter의 `kind`와 같아야 한다. 엔진은 adapter의 `query_jobs`·
  `job_dead`·`submit`·`current_job_id`·`execution_provenance`·`mpi_cleanup_check`·`write_*_script`만 부른다.
- job 상태는 adapter가 `QUEUED/RUNNING/HELD/FINISHED/UNKNOWN`으로 정규화한다. 사용자 queue 한도는
  앞 셋만 세고, campaign의 band/worker 상한은 `FINISHED`가 아닌 것을 전부 센다(끝났다는 증거 없이
  slot을 재사용하지 않는다).
- HPC YAML schema 8 (`configs/workflows/tower_vasp/{nurion,nurion_neb,hangang_slurm_neb}.yaml`):
  `scheduler:`(kind, job name 규칙, `pbs.account` / `slurm.comment`·`submit_directory_roots`),
  `runtime:`(POTCAR 환경변수 + queue runtime 기본값), `queues.<q>`(자원 키 `nodes/cpus_per_node/
  ranks_per_node/cpus_per_rank/threads_per_rank/gres/exclusive/placement`, `submit_host`, 사용자
  한도, `runtime` override: Python·MPI launcher·`mpi_arguments`·VASP 실행파일 환경변수·`shell_prelude`),
  `controller:`(같은 자원 키 + queue_priority/lease), `worker.queue_plan`(queue별 campaign 상한),
  `neb_runtime.resources_by_queue`(enabled queue마다 NCORE/KPAR, 선택 `single_structure` override는
  endpoint 완화·force validation처럼 구조 하나가 allocation 전체 rank를 쓰는 task에만 적용),
  `worker.progress_stall_timeout_s`(schema 8: 계산 directory 아래 파일 mtime이 이 시간 동안 새로워지지
  않으면 runner가 process group을 끊고 `VaspProgressStalled`(TimeoutError 하위)를 내며, worker는 이를
  infrastructure 재시도로 분류한다 — 한강 GPU에서 VASP가 시작 직후 교착해 출력 없이 24 h를 점유한 사례의
  대응). schema 5·6·7은 거부한다.
- 한강은 CPU(`5thEx_cpu`, x86_64)·GPU(`5thEx`, aarch64) 파티션의 Python·VASP 빌드가 달라 queue마다
  runtime을 override한다. controller는 `5thEx_cpu` 1 rank job이며 두 파티션에 worker를 동시에
  분배한다(계산 노드에서는 두 파티션 모두 로컬 `sbatch`가 된다, 2026-11-02 probe). 로그인 노드에서는
  CPU job은 clogin, GPU job은 glogin에서만 제출되므로 `submit-bundle`은 clogin에서 실행한다.
- runtime snapshot schema 3: `queues.<q>`에 queue별 Python/launcher/VASP sha256을 pin하고 worker는
  `runtime_for_queue()`로 자기 queue 항목을 읽는다. VTST capability manifest는 schema 2
  (`binaries_by_queue`)이며 schema 1(`binaries`)은 enabled queue 전부에 같은 증거를 적용한다.
- provenance 열(결과 v4·실패 v5): `scheduler_job_id`, `queue_name`, `node_count`, `ranks_per_node`,
  `threads_per_rank`, `mpi_ranks`, `compute_architecture`, `compute_node_names`. MPI 정리 증거의
  `scope`는 adapter가 정한다(`pbs_allocation` / `slurm_allocation`). 한강은 `proctrack/cgroup`이라
  `squeue --steps`로 VASP step이 사라진 것을 확인한 뒤 증거를 남긴다.
- controller 없이 운용(worker-only, 2026-11-23): controller job이 대기열에서 하루 넘게 시작하지 못하는
  경우를 위해 native(NEB) campaign은 controller 없이도 돌릴 수 있다. file queue가 stage DAG·band lock·claim을,
  worker가 commit을 맡으므로 controller의 몫은 worker 제출, 죽은 claim 회수, 자기 재제출뿐이고 앞의 둘을
  아래 CLI가 대신한다(`python -m arcas.workflows.tower_vasp.entrypoint …`).

  | CLI | 하는 일 |
  |---|---|
  | `submit-bundle … --no-controller` | bundle 검증·preflight·task 등록까지만(`prepare_tower_vasp_campaign`). controller job 없음 |
  | `submit-worker --campaign C --queue Q [--recover] [--dry-run]` | controller와 같은 판단·함수로 worker 1개 제출(`submit_tower_vasp_worker`). `--recover`는 먼저 만료 claim을 `recover_expired_claims`로 회수. 제출하지 않으면 `reason`과 함께 exit 1 |
  | `resume-campaign … --no-controller` | 새 runtime generation 고정과 만료 claim 회수까지만. controller 제출 생략 |

  `submission.yaml`의 `status`는 `submitted`(controller 제출), `worker_only`(controller 없음,
  `controller_job_id: null`), `resumed`(controller와 함께 resume) 중 하나다. `submit-worker`는 환경변수가
  아니라 `latest_resume_receipt`에 기록된 generation의 snapshot·HPC YAML로 worker script를 쓴다. 살아 있는
  controller가 있으면(claim heartbeat가 controller lease 안) 제출하지 않는다. controller가 없으므로 끝난 뒤
  결과 정리는 `_finalize <campaign>`을 직접 실행한다. 운용 규칙과 근거:
  `docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md` §13.

근거와 결정 기록: `docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md`.

## 사용자 YAML

기본 template은 `configs/workflows/tower_vasp/neb.yaml`, 별도 runtime은 `nurion_neb.yaml`(누리온) 또는 `hangang_slurm_neb.yaml`(한강), 전자 protocol은 `configs/calculations/vasp/oc20_rpbe_d3_neb.yaml`이다.

```yaml
calculation_type: neb
calculation:
  surface_relaxation:
    enabled: false
  endpoints:
    relaxation_enabled: true
    fmax_eV_A: 0.03
    max_steps: 500
  neb:
    n_images_total: 10       # IS와 FS 포함. moving images는 8개
    ordinary:
      enabled: true
      fmax_eV_A: 0.03
      max_steps: 500
    climbing:
      enabled: false        # true이면 ordinary 뒤 CI 실행
      fmax_eV_A: 0.03
      max_steps: 500
outputs:
  trajectory_interval_steps: 1
  checkpoint_interval_steps: 10
  plot_formats: [png, svg]
```

위 내용은 변경할 항목의 예이며 완전한 기본 template과 함께 사용한다. stage optimizer와 timestep/max_move, IDPP와 기하 tolerance도 YAML에서 검증하여 읽는다. 반복 수는 상한이며 수렴하면 먼저 끝난다. total ranks는 moving image 수로 나누어져야 하고 image당 ranks와 NCORE/KPAR도 공유 rank_layout으로 검증한다. 별도 runtime 기본은 10 total images에 맞는 64 MPI ranks이며 이미지 수 변경 시 runtime도 함께 검토한다.

2026-10-29 사용자 승인 기본값은 endpoint relaxation, ordinary NEB, CI 모두 최대 500스텝과 fmax 0.03 eV/Å다. IDPP는 물리적 힘과 다른 인공 objective이므로 fmax 0.10과 최대 500스텝을 유지한다. 이 수치는 현재 YAML에서 읽으며, 이미 고정한 campaign이나 과거 결과를 새 설정으로 재해석하지 않는다.

## Endpoint manifest와 표면 완화

candidate는 원본 initial/final 경로와 각 SHA-256, unique atom_uids, adsorbate_indices, surface_indices를 명시한다. 원자 순서는 동일하고 셀/PBC·고정 원자 좌표가 일치해야 한다. 원본 bytes를 별도 보관하고 입력용 정규화 구조와 UID/원자 대응을 함께 저장한다.

```yaml
schema_version: 1
candidates:
  - candidate_id: Pt_ooh_path_01
    material: Pt
    initial: /verified/initial.extxyz
    final: /verified/final.extxyz
    initial_sha256: "<actual SHA-256>"
    final_sha256: "<actual SHA-256>"
    atom_uids: ["Pt_0", "Pt_1", "O_a", "O_b", "H"]
    adsorbate_indices: [2, 3, 4]
    surface_indices: [1]
```

예제의 원자 수·배치는 형식 설명용이며 계산 구조가 아니다. 실제 원본 구조의 모든 원자 UID를 넣어야 한다.

`surface_relaxation.enabled: false`면 adsorbate_indices만 mobile이다. true면 adsorbate_indices와 surface_indices의 합집합이 mobile이고 나머지는 fixed다. true인데 surface_indices가 없으면 오류다. optional fixed_indices를 제공했다면 이 정책의 보집합과 정확히 같아야 한다. 고정셀과 하부층 유지 검증은 두 모드 모두 적용하며, surface mobility는 원자 identity/결과 provenance와 재시작 호환성에 포함된다. 서로 다른 mask의 결과를 재사용하지 않는다.

표면 완화는 NEB 경로의 지정 원자를 이동시킬 수 있다는 뜻이며 장시간 sampling을 통한 모든 재구성 상태 탐색을 보장하지 않는다. 기존 raw surface anomaly 코드는 보존하고 의도적으로 허용한 이동과 반응을 별도 policy로 판정한다.

OOH 예제 BondPolicy는 allowed_breaks: [[O_a,O_b]], required_bonds: [[O_b,H]], fragments: [[O_a],[O_b,H]]이다. FS의 의도된 O–O 절단을 raw anomaly라는 이유만으로 거부하지 않고, 원치 않는 결합·탈착·고정 원자 이동 등은 검사한다.

FS는 결합 절단 직후의 **국소** 상태여야 한다. prepare는 IS→FS mobile 원자의 최소 이미지 변위를 재어 `inputs/neb_cases.yaml`의 `endpoint_displacement`(최대 변위, 원자 UID, 문턱, 초과 여부)에 기록하고, `validation.maximum_endpoint_mobile_displacement_A`(기본 2.5 Å)를 넘으면 `UserWarning`으로 경고한다(거부하지 않음). 한강 v3h(2026-11-08)에서 OH가 IS 자리에서 2.4–4.7 Å 떨어진 site로 간 FS(Ag·Cd·Pd·Cu)는 밴드가 절단과 표면 이동을 함께 담아야 해 300 step 안에 수렴하지 못했고, 1.9 Å인 Au만 86 step에 수렴했다. 이동 단계는 별도 밴드로 나눈다.

## Ordinary, CI와 재시작

새 band의 DAG는 endpoint_initial/endpoint_final → ordinary → climbing → force_validation이다. CI를 끄면 ordinary에서 끝나며 결과는 ordinary path height로 표시한다. ordinary 이미지 최대 에너지를 검증된 saddle-point activation barrier라고 표시하지 않는다.

나중에 CI만 추가하려면 검증된 ordinary commit의 repository/commit_id/manifest_sha256을 parent_band로 고정하고 ordinary.enabled를 false로 둔다. 외부 parent는 준비 시 archive 내부에 고정하며 원래 호스트의 절대경로에 runtime이 의존하지 않게 한다. 부모의 relaxed DFT endpoints, 전자 physics, 원자 대응·셀·PBC·이동 mask와 단계 출처를 검증한다. 지원 범위는 parent당 한 candidate다.

재시작은 committed whole-band 좌표의 warm start다. 중간 raw 디렉터리를 임의로 최신 상태로 쓰거나 optimizer bitwise exact resume이라고 주장하지 않는다. attempt별 관측 ionic 소비량을 단계 ledger에 누적하고 남은 NSW만 준다. 소비량 미확인은 0으로 초기화하지 않고 차단한다. 초기·각 단계 종료·최종 band를 보존하며 기본 trajectory는 매 step, checkpoint는 10 step 간격이다.

오래된 worker는 generation/attempt fencing과 parent manifest 검사를 통과하지 못하면 accepted 결과를 덮어쓸 수 없다. claim heartbeat 만료만으로 PBS/MPI job을 죽었다고 판정하지 않는다. 강제 중단 뒤 재개에는 정확한 PBS terminal 기록과 allocation 전체 ranks 종료 증거가 필요하며, local launcher 종료만으로 증거를 만들지 않는다. site별 cleanup 증거가 없으면 자동회수는 보수적으로 차단된다.

## 결과 근거와 파일

`inputs/neb_sources`는 원본·정규화 endpoint, `inputs/neb_cases.yaml`는 원자·이동 mask/반응 identity, `inputs/vasp_tasks`는 DAG다. config tree, source Git snapshot, 원본 hashes, POTCAR component hashes와 VTST capabilities를 provenance로 묶는다. POTCAR 원문은 배포 archive에 넣지 않는다.

`results/neb`의 immutable commit·예산 ledger와 append-only compressed trajectory는 common native iteration의 좌표/E/F/SCF/셀 근거를 묶는다. 서로 다른 step/attempt의 E/F/구조를 섞지 않는다. 에너지는 TOTEN/free_energy_eV를 primary로, E0를 별도 sensitivity로 보고한다. raw force인지 projected/unknown인지 식별되지 않으면 raw 물리 force 통과라고 판단하지 않는다. 필요한 경우 같은 좌표의 matched static 검사를 사용한다.

`reports/neb/candidate_summary.csv`, `status.yaml`은 ordinary path height와 CI activation barrier, 반응에너지, 결과 출처와 invalid/missing 상태를 분리한다. 무효·누락값을 0으로 채우지 않는다. 경로/수렴 PNG/SVG는 저장된 평가로 생성하며 free-energy diagram의 TS 연결은 기존 quadratic arch 보고서 API를 쓴다. 이미지 경로 자체는 실제 이미지 에너지로 그린다.

최종 CI 통과에는 정상 전자 수렴, 실제 native CI 수렴/잔차, 내부 최고점과 climbing image 대응, endpoint·TS mobile 물리 force, reaction identity, 원자 매핑·고정셀·기하/PBC 무결성, 같은 평가 frame과 일치하는 physics 출처가 필요하다. finite-search chemical potential-energy barrier이며 전위·용매·PCET activation free energy를 계산했다고 해석하지 않는다.

## Native 수렴 근거

- VTST 6.5.1 OUTCAR의 `FORCES: max atom, RMS`([chain.F, FORMAT 4693](https://github.com/henkelmangroup/vtstcode/blob/main/vtstcode6.5.1/chain.F#L379-L390))에서 첫 값을 읽습니다. NEB 투영 뒤 원자별 힘 벡터 크기의 최대값이며, 두 번째 값인 RMS, ML-Forces, tangent 진단값, 투영 전 raw force와 구분합니다.
- 같은 ionic step에 모든 moving image의 잔차가 있을 때만 그중 최댓값을 band 잔차로 기록합니다. 마지막 공통 frame에 하나라도 빠지면 잔차는 `None`입니다. 정상 종료와 `reached required accuracy`가 있어도 잔차가 누락되거나 YAML의 stage `fmax`를 넘으면 `neb_residual_not_converged`로 승격을 거부합니다.
- ARCAS의 band INCAR에는 `EFIRST`·`ELAST`가 없습니다. 이 조건의 [VTST 6.5.1 climber 선택](https://github.com/henkelmangroup/vtstcode/blob/main/vtstcode6.5.1/neb.F#L299-L327)을 따라, climbing 단계의 마지막 공통 frame에서 moving image의 출력 TOTEN이 가장 높은 첫 이미지를 선택합니다. 번호가 출력된 것이 아니므로 `native.evidence`에 `inferred_energy_rule`로 남깁니다. 같은 step에 `NEB: no climbing image found`가 있으면 번호를 추론하지 않습니다.
- CI 검증에서는 별도로 endpoint를 포함한 **전체** 밴드에서 그 내부 이미지가 `energy_tie_eV` 이내의 최고점인지 확인합니다. 따라서 endpoint가 그 허용오차를 넘겨 더 높으면 CI 장벽으로 승격하지 않습니다. endpoint·TS raw force 및 반응·기하 검사는 그대로 적용합니다.

## CPU 검증과 실제 실행 경계

CPU suite는 synthetic OUTCAR/가짜 POTCAR/주입 runner와 임시 queue를 사용하여 parser, stable atom order, raw-force fail-closed, surface mobility, 단계 전환, commit/fencing, budgets, 보고서 및 static/SevenNet 호환을 검사한다. 실제 POTCAR/VASP/VTST/MPI/PBS는 실행하지 않는다.

누리온 실행 전 binary SHA와 VTST/optimizer/force capability 증거, POTCAR component, rank layout와 source snapshot preflight가 필요하다. opt-in integration test는 명시적 site pilot 설정이 없으면 skip한다. 원소 9개의 실제 OOH IS/FS 출처는 별도 등록해야 하며 source가 비어 있으면 준비를 거부한다.

## 첫 릴리스에서 명시적으로 제한하는 모드

임의 supplied seed와 자동 WAVECAR/CHGCAR 재사용은 아직 지원하지 않는다. 허용되는 재시작은 검증한 committed 좌표 warm start이며 전자 restart 파일은 보존한다. 해당 미지원 모드를 요청하면 조용히 무시하지 않고 오류로 거부한다. 기본 reuse 플래그는 false다. 후속 CI는 검증된 parent_band 경로로 지원한다.

외부 CHE 자유에너지 reference가 없는 native campaign은 자동 free-energy diagram을 활성화할 수 없다. 저장한 결과와 명시적 자유에너지 reference를 넘기는 별도 plot_diagram API에서 quadratic TS arch를 지원한다. native energy path와 convergence PNG/SVG는 자동 생성한다.

각 ordinary/CI attempt의 work 디렉터리 아래 trajectory/band_initial.traj, band_history.traj, band_final.traj를 저장한다. initial은 미평가 seed 좌표임을 명시하고, history/final은 같은 native frame의 E/F를 담는다. UID는 ASE trajectory가 보존하는 info에도 기록한다. authoritative 저장·재시작 근거는 Parquet/immutable commit이며 ASE trajectory는 시각화와 내보내기 산출물이다.

## 2026-10-28 독립 코드 감사 보완

기존 CPU 통과와 별개로 운영·실출력 경계를 다시 확인하여 matched-static F/E0 불일치, source snapshot 검증 분기 누락, 마지막 endpoint frame 승격, walltime admission, 파생 출력 실패 전파와 YAML 단일 소유권 문제를 보완했다. 전체 CPU 검증은 627 passed / 1 explicit site-pilot skip이다.

native_output_position_tolerance_A는 OUTCAR 출력 표현의 한계를 검사한다. 그 범위 안의 고정 원자 좌표만 정확한 입력 기준으로 복원하고 원문 native_positions와 OUTCAR hash를 보존한다. 움직이는 표면 원자·흡착종은 고정하지 않지만, 기준 구조에 대한 최소 이미지(MIC) 변위로 unwrap한다(2026-11-03). 기준은 endpoint면 manifest 구조이고, band 단계면 이미지별 입력 구조(native/XX/POSCAR)에서 출발해 ionic step마다 직전 step의 복원 좌표로 옮긴다. band 이미지는 경로를 따라 IS에서 3–4 Å 떨어져 있어 IS 하나를 기준으로 하면 정상 출력도 거부되기 때문이다(한강 Pd/Cd 2026-11-04, `_native_result`). VASP는 CONTCAR/OUTCAR 좌표를 [0,1)로 wrap하므로, 이를 그대로 두면 IS와 FS에서 다르게 wrap된 mobile 표면 원자가 band 보간에서 셀을 가로질러 이동한다(한강 Cu/Au에서 +37 eV 밴드). MIC 변위가 validation.native_unwrap_maximum_displacement_A(반셀보다 작아야 함)를 넘으면 모호하므로 거부한다. fixed_position_tolerance_A는 별도로 유지한다. 또한 worker가 직접 끊은 attempt(정체·시간 초과 TimeoutError)의 예산 소비는 unknown이 아니라 observer가 기록한 step 수로 확정해, 재시도가 "consumption unknown"으로 막히지 않게 한다. 기존 실제 Pt slab에서 출력 좌표 차이 최대 4.738225537259666e-6 Å를 읽기 전용으로 확인했다.

matched_energy_tolerance_eV는 같은 CI geometry의 raw-static F/E0를 각각 비교하는 초기 사용자 설정이며 기본 1e-4 eV가 site 정확도를 보장한다는 뜻은 아니다. native protocol EDIFF와 구분하며 실제 VTST pilot에서 확인해야 한다.

scientific queue.accept는 보고서 저장과 분리한다. 그림 저장 실패는 accepted 숫자 결과를 실패로 바꾸지 않으며 collect_neb가 저장된 평가에서 출력을 다시 만든다. native worker는 claim 전에 최소 남은 walltime을 검사하고 강제 중단은 검증된 인프라 복구 절차를 따른다.

native roundtrip tolerance는 실제 VaspProtocolConfig로 resolve한다. E0는 v1 필수 보고이며 raw-force source는 capability proof가 소유하므로 임의 사용자 override를 거부한다. worker/neb_runtime retry 한도가 충돌하면 설정 단계에서 거부한다. 기존 계층·정의처 직접 import와 static/SevenNet guard를 유지했다.

반입 압축에는 exact clean Git source checkout과 독립 객체를 포함한다. shared clone의 alternates 경로나 wheel만으로 기존 source guard를 대신하지 않는다. 실제 VASP/MPI/PBS와 allocation cleanup site 증거 연결은 별도 pilot 검증이다.
