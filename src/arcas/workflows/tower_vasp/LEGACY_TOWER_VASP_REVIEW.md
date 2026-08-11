# Legacy Tower VASP 코드 검토 기록

> 검토일: 2026-08-10
>
> 대상: `/home/users/sihyun/03_GEN/15_Tower_vasp_v3/02_Package_v3`
>
> 목적: legacy의 실전 운용 지식은 보존하고, ARCAS의 계층·용어·저장 계약에 맞지 않는 부분은
> 그대로 복사하지 않기 위한 근거 문서

## 1. 현재 이해 수준과 범위

본 코드는 단순한 POSCAR 생성기가 아니다. 다음 전체 실행 경로를 확인했다.

```text
campaign/server YAML
 → tower.py가 입력 ASE DB를 task로 전개
 → append-only FileQueue에 등록
 → controller가 누리온 PBS queue 상태를 보고 worker 제출
 → worker가 task를 원자적으로 claim
 → VaspTask가 구조 선택·입력 생성·VASP 실행·수렴 판정·artifact 수집
 → worker별 result shard 기록
 → HDF5 + summary SQLite로 merge
```

검토한 핵심 파일은 `tower.py`, `core/config.py`, `core/controller.py`, `core/worker.py`,
`core/file_queue.py`, `core/scheduler/pbs.py`, `tasks/vasp_task.py`, `vasp/inputs.py`,
`vasp/parser.py`, `vasp/convergence.py`, `vasp/runner.py`, `vasp/shards.py`,
`vasp/ase_db.py`, `configs/*.yaml`, `docs/oc20_dft_settings.md`, `README.md`, `UPDATES.md`다.

따라서 입력 작성과 parser만 이해한 상태가 아니라, 대량 작업의 중복 방지·실패 회수·PBS
재제출·결과 보존까지 포함한 **ARCAS 편입 설계는 가능한 수준**이다. 다만 누리온의 현재 queue
정책, VASP binary, POTCAR tree는 서버에서 production 직전에 다시 검증해야 한다. 2026-07-14
legacy snapshot을 현재 사실로 간주하면 안 된다.

ARCAS 편입판의 운영 경계는 legacy 내부 class 경계가 아니라 **서버 간 전달 시점**으로 정한다.

1. 현재 서버에서 대용량 trajectory를 읽고 구조·SevenNet 결과·manifest·protocol을 담은 독립
   실행 bundle을 만든다.
2. 그 bundle을 누리온으로 옮긴 뒤 VASP 계산, parsing, 원자 순서 복원, SevenNet join, metric과
   정형 Parquet 결과 생성을 모두 끝낸다.

누리온 단계는 현재 서버의 원본 trajectory 경로나 DB를 다시 참조하지 않는다. 결과를 현재
서버로 되가져오는 것은 후속 분석·보관이며 Tower VASP의 별도 계산 단계로 세지 않는다.

## 2. Legacy에서 반드시 보존할 동작

### 2.1 VASP 입력 protocol

- RPBE는 `GGA=RP`, D3(BJ)는 `IVDW=12`로 설정한다.
- OC20 정렬값은 `ENCUT=350`, `ISPIN=1`, `ISYM=0`, `LREAL=Auto`, `NCORE=4`다.
- static SCF는 `IBRION=-1`, `NSW=0`, `ISIF=0`이다.
- KPOINTS는 표면용 공식
  `k_i=max(1, round(40 / ||cell[i]||_inf))`, `k_z=1`을 쓰고 Monkhorst-Pack으로 기록한다.
- POTCAR는 ASE `setups="minimal"`과 같은 원소별 variant를 POSCAR 원소 블록 순서대로 연결한다.
- cell이 left-handed이면 `a`, `b` basis vector를 교환해 right-handed cell로 쓴다. Cartesian
  위치는 유지되고 같은 주기 격자의 basis 표현만 바뀐다.
- ARCAS 구조의 원자 순서는 바꾸지 않고, POSCAR를 쓸 때만 chemical symbol 기준 stable sort한다.

이 값들은 ARCAS 코드 상수가 아니라 versioned VASP protocol YAML에 둔다. 실제 렌더링된
INCAR/KPOINTS/POTCAR의 hash와 VASP version도 결과에 남겨야 한다.
단, ARCAS는 handedness 교환을 VASP writer에서만 하지 않고 prepare의 comparison 복사본에 한 번
적용해 SevenNet과 VASP가 같은 cell 표현을 보게 한다. source 구조 자체는 보존한다.

### 2.2 대량 실행의 안전장치

- Lustre 위 다중 writer SQLite queue는 실제 B-tree corruption을 일으켰다. 기본 queue는
  append-only JSONL이어야 한다.
- task별 claim directory를 `mkdir`로 원자적으로 생성해 같은 VASP 작업의 중복 시작을 막는다.
- worker마다 독립된 log/result part를 써서 동시 writer를 피한다.
- lease와 heartbeat로 죽은 worker의 작업을 회수한다.
- worker는 고정된 소수 task만 수행하지 않고 남은 walltime과 관측된 task 시간을 보고 다음
  task를 가져온다. Legacy production 값은 `tasks_per_worker=100`이었다.
- controller는 사용자별 queue 한도와 현재 queue 상태를 확인하고 제출하며, walltime 전에
  자기 자신을 재제출한다.
- `qstat` 출력 column은 누리온 버전에 따라 달라질 수 있으므로 header 기반으로 해석한다.
- 정상 종료 code만으로 성공 처리하지 않고 전자 SCF가 EDIFF에 도달했다는 positive evidence를
  확인한다.

이 규칙들은 코드 스타일이 아니라 실제 대량 캠페인 장애에서 나온 동작이므로 회귀 시험과 함께
이식해야 한다.

### 2.3 흡착에너지 task 전개

Legacy는 한 흡착 configuration의 DFT 흡착에너지를 계산할 때 adslab SCF뿐 아니라 clean slab
SCF도 필요로 한다. 같은 `slab_id`의 clean slab task는 campaign 안에서 한 번만 등록한다.

따라서 ARCAS에서 계산량을 두 숫자로 구분해야 한다.

- **데이터포인트 수**: parity plot에 들어갈 물리적 비교 표본 수
- **실제 SCF task 수**: 누리온에서 실행하는 고유 계산 수

`energy_force` 한 데이터포인트는 구조 한 개와 SCF 한 번이다. `adsorption_energy` 한
데이터포인트는 개념적으로 `E_adslab`과 `E_slab`의 SCF 두 번이지만, 여러 데이터포인트가 같은
clean slab을 공유하면 실제 `E_slab` task는 한 번만 실행한다. campaign 준비 단계에서
`requested_data_points`, `naive_scf_count`, `unique_scf_task_count`를 모두 출력해야 한다.

## 3. Artifact 보존의 실제 동작

Legacy `output_retention: compressed`는 성공한 raw work directory를 지우기 전에 다음을 별도
artifact directory로 복사한다.

- `POSCAR`, `INCAR`, `KPOINTS`, `OSZICAR`, `CONTCAR`
- `OUTCAR.tail`, VASP stdout/stderr tail
- `OUTCAR.gz`
- `vasprun.xml.gz`

`POTCAR` 원문은 artifact로 복사하지 않는다. ARCAS도 POTCAR 파일 자체를 campaign bundle이나
결과 archive에 넣지 않고, 사용한 variant/TITEL과 component·concatenated SHA256만 보존한다.
누리온에서 검증된 POTCAR root로 다시 조립해야 하며 bundle에 PAW dataset을 포함하지 않는다.

성공한 계산에서는 `WAVECAR`, `CHGCAR` 등 대용량 restart 파일과 raw work directory를
삭제한다. 실패한 relaxation은 재시작을 위해 work directory와 restart 파일을 남길 수 있다.

따라서 ARCAS도 R2 결정에 따라 `vasprun.xml.gz`를 기본 보존하고, 필요하면 YAML에서 끌 수 있게
한다. 이 부분은 이제 legacy `compressed` 정책과 일치한다.

Static SCF에서 VASP가 CONTCAR를 만들지 않으면 legacy는 POSCAR를 `CONTCAR`라는 이름으로
복사한다. 이 경우 CONTCAR는 계산 후 새 구조가 아니라 **입력 구조의 사본**이다.

## 4. Legacy에서 그대로 가져오면 안 되는 부분

### 4.1 대표 energy가 `F`다

Legacy parser는 OSZICAR에서 `F`와 `E0`를 둘 다 읽지만, `energy` 필드에는 `F`를 넣는다.
이후 흡착에너지 merge도 이 `energy`, 즉 `F`로 계산한다. 반면 ASE Vasp의 일반
`get_potential_energy(force_consistent=False)`는 zero-smearing extrapolated energy에 해당하는
값을 사용한다.

사용자는 ARCAS의 절대 energy 비교 주값을 `E0`로 결정했다. 따라서 ARCAS는 다음처럼 간다.

- 주 비교값: VASP `E0`
- audit 값: VASP `F`, `E0-F`
- parser는 둘 중 하나를 `energy`라는 모호한 이름으로 덮어쓰지 않는다.

이는 legacy와 의도적으로 달라지는 지점이며 결과 보고서에 명시해야 한다.

### 4.2 전체 force vector를 버린다

Legacy OUTCAR parser는 마지막 force block에서 원자별 force norm을 계산한 뒤 주로
`max_force`만 남긴다. SevenNet–DFT force parity에는 각 원자의 `(fx, fy, fz)`가 필요하므로
ARCAS parser는 마지막 전체 force vector를 저장해야 한다.

### 4.3 POSCAR 정렬 permutation을 저장하지 않는다

Legacy는 원소별 stable sort를 하지만 원래 순서와 POSCAR 순서의 permutation을 결과에 남기지
않는다. 따라서 VASP force를 ARCAS atom UID에 안전하게 되돌릴 수 없다. ARCAS는
`poscar_to_arcas_atom_index`와 `arcas_to_poscar_atom_index`를 task manifest에 저장하고 왕복
시험으로 고정한다.

### 4.4 책임이 한 class에 몰려 있다

Legacy `VaspTask` 하나가 ASE DB schema 해석, slab 중복 제거, VASP 실행, artifact 수집,
흡착에너지 산술, HDF5/SQLite merge까지 맡는다. ARCAS에서는 다음처럼 책임을 나눈다.

- `workflows.tower_vasp`: 무엇을 표본 추출하고 어떤 순서로 검증할지
- `workflows.tower_vasp` 내부 기반: queue, controller, worker, PBS orchestration
- `calculations.vasp`: 한 구조의 VASP 입력 생성, 실행, parser
- `storage`: trajectory 입력과 VASP validation 결과 저장
- `properties`: energy/force 오차와 통계

### 4.5 하드코딩과 조용한 fallback

Legacy의 INCAR, POTCAR mapping, KPOINT multiplier와 여러 queue/timeout 기본값은 Python 코드에
들어 있다. 또한 Python/VASP 경로에 환경변수 fallback이 많다. ARCAS는 물리·수치·서버 설정을
YAML로 옮기고, 필요한 binary/POTCAR가 없으면 preflight에서 명확히 중단한다.

### 4.6 결과를 HDF5와 SQLite에 중복 저장한다

ARCAS의 정본은 append-only Parquet part dataset으로 통일한다. queue 상태 저장과 계산 결과
정본을 섞지 않는다.

### 4.7 queue record를 크게 만들면 안 된다

Legacy FileQueue의 안정성은 작은 append record와 task reference를 전제로 한다. ARCAS의 전체
원자 좌표·force 배열을 `pending.jsonl`에 직접 넣으면 이 전제가 깨진다. 구조는
`frames.parquet`에 한 번 저장하고 queue에는 `task_id`, `frame_id`, protocol reference만 둔다.

## 5. Legacy 문서와 실제 production 설정의 차이

`docs/oc20_dft_settings.md`는 OC20 strict 설정에서 `NELM`을 쓰지 않아 VASP 기본 60을 따른다고
설명한다. 그러나 실제 `configs/full_10k.yaml` production campaign은 `NELM=200`을 override했다.
Legacy 기록에 따르면 60 step에서 멈추던 어려운 계가 약 1% 있었고 H가 많았으며, 200은 EDIFF를
바꾸지 않고 반복 상한만 늘린 것이다.

따라서 ARCAS protocol은 `NELM=60`과 `NELM=200`을 우연히 섞으면 안 된다. 1차 production
YAML의 명시값을 사용자가 결정해야 하고, protocol ID/hash에 포함해야 한다.

## 6. 현재 trajectory archive에서 확인한 사실

DB_v5 trajectory root에는 현재 다음 소비자용 파일이 있다.

- `traj_H.parquet`
- `traj_O.parquet`
- `traj_OH.parquet`
- 공통 `static_structure.parquet`

`rowmap_OOH.parquet`, `lost_OOH.parquet`, OOH 변환 스크립트는 있으나 완성된
`traj_OOH.parquet`는 아직 없다. 따라서 H/O/OH용 framework, sampling, VASP input/parser,
fake campaign 시험은 먼저 만들 수 있지만 H/O/OH/OOH 네 종 production manifest 완성은 OOH
파일을 받은 뒤 해야 한다.

또한 이 archive의 한 trajectory row는 `surface_id × configuration`이고,
`anomaly_raw`는 configuration 전체의 원본 판정이다. 임의로 고른 중간 frame 하나의 판정값은
아니다. 선택 frame은 초기 frame과 함께 ARCAS anomaly 판정기에 넣어 별도의
`selected_frame_anomaly`를 만들어야 한다.

현재 archive는 `static_selection='tags_012'`, 즉 slab 원자는 고정되고 흡착종 원자만 움직인
campaign이다. 그래서 source frame에서 surface reconstruction(code 4)이 나오는 것을 억지로
기대하면 안 된다. 향후 surface가 움직이는 trajectory가 입력되면 같은 audit schema로 code 4를
기록한다.

## 7. D1–D7 확정 해석

| 항목 | 확정 내용 | 구현 해석 |
|---|---|---|
| D1 | A | 흡착종별 configuration을 먼저 균등 선택하고 각 configuration에서 frame 하나를 선택한다. 목표 데이터포인트 수는 YAML로 정한다. |
| D2 | B | 1차 목표는 흡착종당 50 data point다. OOH까지 있으면 총 200점이며 나중에 YAML 값만 늘린다. |
| D3 | A | VASP와 SevenNet 비교용 복사본은 모두 TTT로 계산하고 원본 PBC는 provenance로 남긴다. |
| D4 | 계산 후 anomaly 제외 + 종류별 audit | 모든 성공 계산의 raw pair는 저장한다. anomaly가 있는 점은 주 parity 통계에서만 제외하고 anomaly 종류별 audit table로 분리한다. |
| D5 | OOH 대기 | OOH production 입력만 대기한다. 그 전에도 공통 코드·H/O/OH reader·fake 시험은 진행 가능하다. |
| D6 | A | 경량 입력/출력과 압축 OUTCAR를 보존하고 WAVECAR/CHGCAR는 성공 시 삭제한다. R2에 따라 `vasprun.xml.gz`도 기본 보존한다. |
| D7 | A | legacy 누리온 설정을 초기값으로 옮기되 production 전에 queue/ACL을 다시 조회한다. |

## 8. D4 anomaly의 정확한 시점

1차 `energy_force`는 relaxation이 아니라 **같은 좌표에서의 static SCF**다. 그러므로 VASP
계산 때문에 원자가 움직여 새 anomaly가 생기지 않는다. VASP가 CONTCAR를 만들지 않으면 앞서
설명한 것처럼 POSCAR 사본이 최종 구조로 보존된다.

따라서 1차 구현에서는 다음 둘을 구분한다.

- `source_anomaly_raw`: legacy configuration에 저장된 원본 문자열
- `selected_frame_anomaly`: trajectory initial frame과 선택 frame을 ARCAS 규칙으로 비교한 결과

`energy_force` 주 통계 포함 여부는 `selected_frame_anomaly`로 정한다. CONTCAR를 다시 읽은
판정은 입력과 같다는 무결성 확인이다. 향후 VASP relaxation을 추가할 때만
`vasp_final_anomaly`를 CONTCAR에서 새로 판정한다.

## 9. 추가 결정 R1–R4 확정 기록

| 항목 | 사용자 결정 | 확정 동작 |
|---|---|---|
| R1 | A | `NELM=200`을 1차 production protocol에 명시한다. |
| R2 | A | Legacy `compressed`와 같이 `vasprun.xml.gz`를 보존하고 YAML에서 끌 수 있게 한다. |
| R3 | A | 목표 50개보다 유효 구조가 적으면 가능한 구조를 모두 쓰고 shortfall와 원인을 manifest에 기록한다. |
| R4 | A | 흡착종당 정상 parity point 50개를 확보한다. Anomaly는 campaign 전체에서 종류별 5개를 별도 audit로 추가 계산한다. 두 수는 YAML로 변경 가능하다. |

R4의 50은 “VASP를 총 50번만 실행한다”는 뜻이 아니라 **주 parity plot에 들어가는 정상점
50개**라는 뜻이다. 예를 들어 어떤 흡착종에서 처음 고른 50개 중 anomaly가 8개라면 plot을
42점으로 줄이지 않는다. 정상점 50개를 확보하고 anomaly는 별도의 audit 결과로 남긴다. R3는
전체 source를 확인해도 정상점 50개를 만들 수 없는 예외 상황의 fallback이다.

D1–D7과 R1–R4로 물리적 큰 방향은 확정됐다. source filter, wheel bundle, `EDIFF=1e-4` 명시는
2026-08-11에 모두 A로 확정됐으며 상세 계약은 `IMPLEMENTATION_PLAN.md` 29절에 있다.
