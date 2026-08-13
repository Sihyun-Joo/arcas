# ARCAS Tower VASP 구현 현황과 실행 계약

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

일반 사용자가 직접 호출할 함수는 두 개다.

```python
from arcas.workflows import (
    create_energy_force_vasp_bundle,
    run_energy_force_validation,
)
```

- `create_energy_force_vasp_bundle(config_path=...)`
  - 현재 서버에서 ReferencePool을 검사하고 누리온 bundle을 만든다.
  - 반환값은 생성된 `.tgz`의 절대 경로다.
- `run_energy_force_validation(bundle_path, campaign_parent)`
  - 누리온에서 bundle을 검증·해제하고 최초 controller를 제출한다.
  - 반환값은 누리온 campaign 디렉터리다.

같은 기능의 CLI도 제공한다.

```bash
arcas-tower-vasp create-bundle --config /path/to/energy_force_bundle.yaml
arcas-tower-vasp submit-bundle \
  --bundle /path/to/bundle.tgz \
  --campaign-parent /path/to/campaigns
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
│   ├── reference_pool.py
│   └── validation_results.py
└── runtime/
    ├── __init__.py
    ├── entrypoint.py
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
- `runtime/`: 모드와 무관한 누리온 제출·controller·worker·queue·PBS 실행을 담당한다.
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

### `energy_force/reference_pool.py`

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

### `runtime/submission.py`

- `run_energy_force_validation(...)`이 누리온 사용자 진입점이다.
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
│   ├── nurion.yaml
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
└── runtime/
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
