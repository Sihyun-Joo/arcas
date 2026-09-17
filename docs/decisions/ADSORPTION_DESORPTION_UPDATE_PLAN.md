# ARCAS 탈착 anomaly 판정 변경 — 최종 구현 계획서

- 작성일: 2026-09-10
- 대상: `/home/users/sihyun/03_GEN/18_ARCAS_package`
- 조사 기준 Git commit: `12e24c9`
- 상태: 2026-09-10 사용자 요청으로 셀프 리뷰 보완·구현·검증 완료. 실제 검증 결과는 §12 참고.
- 기존 데이터와 실행 결과는 수정하지 않는다. 코드·YAML·테스트·문서만 변경한다.

## 0. 셀프 리뷰를 반영한 구현 정책

1. 구설정 일괄 거부안을 철회한다. 구 높이 값은 설정 객체의 보존용 필드로 읽고
   다시 직렬화하되 새 배율로 변환하지 않는다. anomaly section이 없는 v2는 `None`으로
   보존한다. 과거 manifest 조회·구조 복원은 유지하고 구설정으로 새 평가를 요청할 때만
   명확한 오류를 낸다. 구 높이 판정 실행 모드는 추가하지 않는다.
2. 완전한 snapshot 복원은 현재 YAML을 읽지 않는다. v2에 없었던 SOAP 필드를
   구조 복원용으로 보충하는 기존 동작만 해당 필드가 없을 때 유지한다.
3. `from_yaml()`은 읽기, `from_dict()`는 형식 해석, `__post_init__()`는 숫자 검증을
   담당한다. `require_contact_multiplier()`는 구설정의 신규 평가 사용을 막는 단일 경계다.
   `to_dict()`는 사용하지 않은 신·구 필드를 섞지 않고 원래 설정 의미를 보존한다.
4. `AnomalyAssessment`와 property 컬럼은 그대로 둔다. `AdsorptionRunResult`에 실제
   `anomaly_config`를 보존하고 `store_adsorption_results()`가 같은 설정의 결과를 묶어
   Parquet part metadata에 설정·판정 규칙 ID·ASE 버전을 저장한다. 설정이 다른 결과는
   다른 part로 저장한다. `PropertyRepository.write_stage(metadata=...)`는 물리 정의 없이
   metadata 전달만 담당한다. 신규 평가에는 `covalent_contact_v1` 규칙 ID를 사용한다.
5. 추가 검증: 현재 YAML 접근 없이 snapshot 복원, 구·신 manifest 혼합 조회, v2 구조 복원,
   구설정 신규 평가 조기 거부, 결과 설정 metadata 및 서로 다른 설정의 part 혼합 거부.

구설정 읽기 자체를 거부하던 초기 권고안은 철회했다. 확정한 경계는 §6에 정리한다.

## 1. 목적과 변경 범위

ARCAS의 탈착(desorption, anomaly code 2)을 기존 z 높이 판정에서
`24_Final_Dataset/05_results/publish_fix_disorb`에 적용한 공유결합 반지름 기반
접촉 판정으로 변경한다. 사용자는 기존 `configs/adsorption/anomalies.yaml`에서
배율 하나를 바꾸어 탈착 기준을 조절한다. 탈착용 skin 설정이나 인자는 추가하지 않는다.

해리(dissociation, code 1), 삽입(intercalation, code 3), 표면 재구성(code 4)의
검사식은 변경하지 않는다. 특히 해리는 Junho `eval`과 같은 판정식을 유지하며,
ARCAS의 초기 결합 배율 `1.25`와 해리 배율 `1.5`를 그대로 사용한다.

### 적용 원칙

- 대원칙 [0] 패키지 수정 사전 허락: 계획 검토와 구현 승인을 마친 뒤 코드에 반영한다.
- 대원칙 [1] ARCAS 코드 직접 활용 / [4] 중복 금지: 공통 anomaly 함수 한 곳에서 판정하고,
  테스트와 workflow는 그 함수를 호출한다.
- 대원칙 [3] 하드코딩 금지: 탈착 배율의 기본값은 YAML에만 둔다.
- 대원칙 [5] 심플·컴팩트: 새 패키지, 별도 실행 모드, Numba 의존성을 추가하지 않는다.
- 대원칙 [2] 각주 필수: 단위, 경계 조건, PBC 선택 이유를 한국어로 설명한다.
- 대원칙 [7] 이름 사전 상의: 이 문서의 새 필드·함수명은 구현 승인 시 함께 확인한다.
- 대원칙 [8] multi 환경 사용: 검증에는 지정된 `multi` Python을 사용한다.

## 2. 현재 코드와 조사 결과

| 역할 | 현재 위치 |
|---|---|
| code 0–4 공통 판정 | `src/arcas/adsorption/anomalies.py::assess_adsorption_anomaly()` |
| 초기 결합·해리 검사 | 같은 파일의 `_adsorbate_bond_changes()` |
| 판정 기준 YAML | `configs/adsorption/anomalies.yaml` |
| 읽기 전용 설정과 YAML 로딩 | `src/arcas/adsorption/adsorption_config.py::AdsorptionAnomalyConfig` |
| 일반 흡착 결과 평가 | `src/arcas/adsorption/adsorption_results.py::evaluate_relaxed_adsorption_configuration()` |
| 흡착 workflow | `src/arcas/workflows/adsorption_run.py` |
| Tower frame 선별 | `src/arcas/workflows/tower_vasp/energy_force/frame_sampling.py` |
| manifest 설정 복원 | `src/arcas/storage/adsorption_manifest.py` → `AdsorptionConfig.from_dict()` |
| Tower 설정 로딩·snapshot 복원 | `src/arcas/workflows/tower_vasp/configuration.py` |

조사 과정에서 기존 anomaly, config, 계층, workflow, Tower 설정·frame 선별 테스트
61개가 통과했다. 이는 변경 전 기준선이며 새 알고리즘의 검증 결과가 아니다.
검증 환경은 ASE 3.27.0이며, 공개 데이터의 고정 반지름 표 118개 원소와 모두 일치했다.

작은 합성 Cu–O 구조를 현재 ARCAS와 공개 데이터의 실제 참조 함수로 대조한 결과:

| 최종 O 위치의 특징 | 기존 ARCAS | 참조 함수의 `q_min` | 새 탈착 기준 |
|---|---|---:|---|
| Cu 표면 원자 바로 위 1.6 Å | 탈착 | 약 0.808081 | 비탈착 |
| Cu 표면 원자 바로 위 3.0 Å | 탈착 | 약 1.515152 | 탈착 |
| Cu 표면 원자에서 옆으로 5 Å, 위로 1 Å | 정상 | 약 2.575262 | 탈착 |

이 비교는 판정 원리의 차이를 확인한 것으로, 실제 데이터에서 바뀔 비율을 추정한 것이 아니다.
이 작업을 위해 전체 configuration을 다시 스캔하지 않는다.

## 3. 물리적 판정 계약

### 3.1 기존 탈착 판정 — 제거할 조건

```text
surface_top = max(z of final tag=1 atoms)
모든 final tag=2 원자의 z > surface_top + desorption_height_A 이면 탈착
```

기존 기본값 `1.5`의 단위는 Å이며, 경계값과 같은 경우는 탈착이 아니다.

### 3.2 새 탈착 판정 — 적용할 조건

```text
A = 최종 구조에서 tag=2인 모든 흡착종 원자
S = 최종 구조에서 tag=0 또는 1인 모든 slab 원자

q(i,j) = d_MIC(i,j) / (r_cov(i) + r_cov(j))
q_min = min(q(i,j) for i in A, j in S)
m = config.desorption_contact_multiplier

q_min >= m  → 탈착(code 2)
q_min <  m  → slab 접촉 있음, code 2 미검출
```

- `m`은 무차원 배율이며 기본값은 `1.5`이다. 초기 거리나 높이의 배수가 아니다.
- 흡착종 원자 하나라도 slab 원자 하나와 `q < m`인 접촉을 가지면 비탈착이다.
- H/O/OH/OOH에 동일한 규칙을 사용한다. 결합 중심 O만 검사하거나 H를 제외하지 않는다.
- tag 1뿐 아니라 tag 0 원자와의 접촉도 인정한다.
- 각 원자쌍을 반지름 합으로 나눈 뒤 최솟값을 구한다. 단순 최단 거리 쌍을 먼저 골라
  그 쌍만 정규화하면 원소가 다른 표면에서 판정이 달라질 수 있으므로 그렇게 하지 않는다.
- 정확히 `q_min == m`이면 탈착이다. 판정 경계에 별도 epsilon이나 반올림을 적용하지 않는다.
- 배율을 높이면 접촉으로 인정하는 범위가 넓어져 탈착 판정은 줄어든다.

### 3.3 거리·반지름·입력 규칙

- 최종 adslab의 좌표와 cell을 사용한다. code 4용 별도 clean slab reference는 사용하지 않는다.
- ASE `find_mic`로 격자 a,b 방향의 최소 이미지 거리를 계산한다. c 방향은 비주기적이다.
  비직교 cell에서도 격자 방향으로 처리하며 Cartesian x/y 성분을 따로 감는 방식은 사용하지 않는다.
- 거리 계산에는 명시적으로 `[True, True, False]`를 적용한다. 입력 `Atoms.pbc`가 TTT여도
  c 방향 이미지와 접촉했다고 판정하지 않는다. 입력 객체의 PBC·좌표·cell은 변경하지 않는다.
- 이 PBC는 기존 AdsorbateSlab의 구조 계약이다. 사용자 조절용 새 PBC 옵션은 만들지 않는다.
- 반지름은 기존 ARCAS와 같은 `ase.data.covalent_radii`를 사용한다. 코드에 원소별 수치를
  복사하거나 외부 데이터셋 경로를 런타임 의존성으로 추가하지 않는다.
- 빈 원자 집합, 잘못된 원자 번호·반지름, 비유한 좌표·cell, 유효하지 않은 slab cell은 오류로
  처리한다. 임의의 숫자 cutoff를 새로 하드코딩하지 않고 기존 계약과 라이브러리 검사를 이용한다.
- 기존 원자 순서·tag 동일성 검사와 tag 1/tag 2 필수 조건은 유지한다.

### 3.4 skin의 범위

새 탈착은 거리 비율을 직접 계산하므로 skin이 필요 없다. 탈착용 `skin`,
`contact_skin_A`, `desorption_skin_A` 등의 설정·함수 인자를 추가하지 않는다.

기존 `neighborlist_skin_A: 0.3`은 **표면 재구성(code 4)**의 NeighborList에 사용된다.
이를 삭제하거나 값을 바꾸면 code 4까지 달라지므로 이번에는 유지하고, YAML 주석에
code 4 전용임을 명확히 적는다. 탈착 계산에서 이 값을 참조하지 않는다.

## 4. YAML과 설정 객체 설계

### 4.1 변경 후 YAML안

```yaml
anomalies:
  # code 1: 초기 흡착종 내부 결합 식별 및 그 결합의 해리 검사. 기존 값 유지.
  initial_bond_cutoff_multiplier: 1.25
  dissociation_break_multiplier: 1.5

  # code 2: 모든 흡착종–slab 원자쌍의 거리/공유결합 반지름 합이
  # 이 값 이상이면 탈착입니다. 무차원이며, 추가 여유 거리는 사용하지 않습니다.
  desorption_contact_multiplier: 1.5

  # code 3: 기존 삽입 깊이 기준(Å) 유지.
  intercalation_depth_A: 0.8

  # code 4 전용: 기존 표면 재구성 연결성 검사값. 탈착 판정에는 사용하지 않습니다.
  surface_reconstruction_cutoff_multiplier: 1.5
  neighborlist_skin_A: 0.3
```

새 기본 YAML에서 `desorption_height_A`는 제거한다. 기존 `anomalies.yaml`을 그대로
사용하므로 새로운 배포용 YAML 파일은 만들지 않는다.

### 4.2 새 이름과 책임

| 이름 | 책임 |
|---|---|
| `AdsorptionAnomalyConfig.desorption_contact_multiplier` | YAML에서 읽는 무차원 탈착 기준 |
| `AdsorptionAnomalyConfig.from_dict()` | YAML 내용과 manifest의 anomaly dict를 같은 경로로 읽고 검증 |
| `_minimum_adsorbate_slab_distance_ratio()` | `anomalies.py` 내부에서 최소 거리 비율을 계산하는 비공개 함수 |
| `AdsorptionAnomalyConfig.require_contact_multiplier()` | 구설정의 신규 평가 사용을 조기에 거부하는 경계 |
| `AdsorptionAnomalyConfig.to_dict()` | 사용한 신·구 필드의 의미를 보존하는 직렬화 |

`from_dict()`는 새로 제안하는 classmethod다. `from_yaml()`과 상위
`AdsorptionConfig.from_dict()`가 이 메서드에 위임하여 필드 변환·구설정 감지 로직을
중복 작성하지 않는다. 직접 dataclass를 생성하는 경우에도 `__post_init__()`에서
새 배율의 유효성을 검사한다.

### 4.3 로딩과 실행 중 값의 수명

```text
YAML 또는 저장된 설정 snapshot
  → AdsorptionAnomalyConfig.from_dict()
  → 검증된 frozen 설정 객체
  → 흡착 평가 / Tower frame 선별에 전달
  → 공통 assess_adsorption_anomaly()에서 code 2 판정
```

- 새 배율은 필수 항목이다. 누락을 `.get(..., 1.5)` 같은 Python 기본값으로 감추지 않는다.
- 값은 양의 유한한 숫자여야 한다. null, boolean, 숫자로 해석할 수 없는 값, 0, 음수,
  NaN, 무한대를 거부하고 오류에 필드명을 포함한다.
- 실행 시작 시 YAML을 한 번 읽고 같은 객체를 모든 configuration에 전달한다.
- 공개 판정 함수를 `config=None`으로 단독 호출하는 기존 API는 유지한다. 이때도
  `from_yaml()`을 통해 값을 읽으며 별도의 함수 인자 기본 배율은 두지 않는다.
- YAML 변경은 다음 로딩/실행부터 적용된다. 이미 생성한 설정 객체, 진행 중인 실행,
  저장된 label이나 best는 소급 변경하지 않는다.

## 5. 공통 함수의 수정 방법과 보존 계약

`assess_adsorption_anomaly()`의 공개 시그니처를 유지한다. 이미 구한 adsorbate/slab
인덱스와 최종 구조를 비공개 거리 함수에 전달하여 유한한 `q_min`을 얻고 다음 조건만 교체한다.

```python
if q_min >= cfg.desorption_contact_multiplier:
    detected.append(AdsorptionAnomalyCode.DESORBED)
```

거리 함수에는 판정 배율이나 skin을 넘기지 않는다. 거리 측정과 설정값 비교의 책임을 구분한다.
흡착 원자 수 × slab 원자 수의 쌍만 계산하고, 전체 시스템의 N×N 거리 행렬은 만들지 않는다.
Numba 병렬화나 별도 대용량 처리 엔진은 이번 범위에 포함하지 않는다.

기존 `minimum_adsorbate_slab_clearance()`의 반환값은 `min(d - r_i - r_j)`(Å)이다.
새 `min(d / (r_i + r_j))`와 다른 양이므로 그 스칼라 값을 변환해 대신 사용하지 않는다.
ASE 거리 계산을 재사용하고, 배치 충돌 검사나 기존 clearance API는 변경하지 않는다.

### 그대로 유지할 내용

- code 1: 초기 거리 `< 1.25 × 반지름 합`인 결합 중 최종 거리 `> 1.5 × 반지름 합`인
  것이 하나라도 있으면 해리. 초기 실제 결합 길이의 1.5배가 아니다. MIC도 새로 적용하지 않는다.
- code 3의 기존 높이/깊이 조건과 code 4의 연결성 검사·reference 선택.
- 동시 anomaly를 모두 기록하는 `detected_codes`와 `1 → 2 → 3 → 4` 우선순위.
- 기존 높이·깊이·결합 수 진단값과 `AnomalyAssessment` 필드 구조.
- best 후보에서 anomaly를 제외하는 규칙, `require_converged=False` 기본값,
  에너지 비교와 동률 처리 규칙.
- Parquet 컬럼과 기존 schema version. 새 `q_min` 공개 필드/DB 컬럼은 추가하지 않는다.

code 2 검출 여부가 바뀌면 `primary_code`, 정상 후보 집합, best, Tower 선택 frame은
달라질 수 있다. 이는 의도된 영향이며, 다른 코드의 검사식을 바꾼다는 뜻은 아니다.
예를 들어 code 3이 계속 검출되어도 code 2가 새로 검출되면 primary는 2가 된다.

공개 release의 “기존 anomaly 0/2만 재분류하고 나머지는 보존”은 과거 데이터 보정 절차다.
이를 실시간 ARCAS 판정에 이식하지 않는다. 공개 release의 수렴 필수 조건과 endpoint 복구
규칙도 이번 패키지 변경 대상이 아니다.

## 6. 구설정·기존 산출물 호환 정책

| 요청 | 처리 |
|---|---|
| 구 높이 설정이 있는 manifest 조회·구조 복원 | 구값을 보존하여 읽고 기존 placement로 복원 |
| anomaly section이 없는 v2 구조 복원 | anomaly는 None으로 보존, 필요한 구 SOAP 필드만 보충 |
| 완전한 신·구 snapshot 복원 | 현재 YAML에 접근하지 않고 저장값만 사용 |
| 구설정으로 새 평가·frame 선별 요청 | `require_contact_multiplier()`에서 계산/후보 읽기 전에 오류 |
| 구 높이 판정 자체의 재실행 | 당시 코드·설정으로 재현. 새 높이 실행 모드를 추가하지 않음 |
| 새 접촉 기준으로 재평가 | 명시적으로 새 설정을 제공하고 별도 실행/출력으로 취급 |

`desorption_height_A`는 새 기본 YAML에는 없지만 읽기 전용 과거 설정을 보존하기 위해
설정 객체에는 남는다. 이 경우 새 배율은 None이다. 둘을 동시에 지정하거나 둘 다 없는
anomaly section은 거부한다. 높이 값을 배율로 자동 변환하는 경로는 없다.

manifest는 먼저 configuration ID가 해당 part에 있는지 확인한 뒤 그 part의 설정을
읽는다. 무관한 part의 설정 오류가 다른 ID 조회를 막지 않는다. 지원되는 기존 schema
버전의 범위는 변경하지 않으며, 지원되지 않는 과거 Tower 전체 schema까지 이 변경으로
복구한다고 보장하지 않는다.

### 새로운 실행의 추적성

새 manifest/config snapshot에는 새 키와 실제 사용 배율을 보존한다. Tower는 기존
YAML snapshot·checksum 경로를 사용한다. 일반 흡착 workflow는 `AdsorptionRunResult`의
frozen `anomaly_config`를 `store_adsorption_results()`에 전달한다. 해당 저장 함수는
Parquet part에 `arcas_adsorption_anomaly_config_yaml`, `arcas_desorption_rule`,
`arcas_ase_version` metadata를 함께 저장한다. 같은 part에는 동일 설정의 결과만 허용한다.

`PropertyRepository.write_stage(metadata=...)`는 metadata를 전달받아 같은 원자적 쓰기에
포함할 뿐, 판정식이나 배율을 해석하지 않는다. metadata 인자가 없는 기존 호출도 유지한다.
`read_stage()`는 여러 part의 행을 합친 표에서 schema metadata를 제거한다. 첫 part의 설정이
전체에 적용된 것처럼 보이는 것을 막기 위해서다. 실제 설정은 개별 part metadata에서 조회한다.
단독 평가 API나 낮은 계층의 row 저장 API를 직접 사용하는 호출자는 설정 기록 책임을 가진다.
기존 property row의 anomaly 번호만으로는 구·신 판정 방식과 배율을 구분할 수 없으므로,
metadata 없는 과거 결과를 새 기준이라고 간주하지 않는다.

## 7. 파일별 작업 목록

| 파일/영역 | 반영 작업 |
|---|---|
| `configs/adsorption/anomalies.yaml` | 탈착 키 교체, 단위·경계·code 4 skin 용도 설명 |
| `src/arcas/adsorption/adsorption_config.py` | 새 필드, 공통 dict 로더, 값 검증, 승인된 구설정 정책 적용 |
| `src/arcas/adsorption/anomalies.py` | 비공개 거리 함수 추가, code 2 조건 교체, 설명 갱신 |
| `src/arcas/workflows/adsorption_run.py` | 구설정 조기 거부, 실제 설정 보존, 결과 metadata 전달 |
| `src/arcas/storage/property_repository.py` | 일반적인 optional part metadata 저장, 합친 표의 설정 오표시 방지 |
| `src/arcas/storage/adsorption_manifest.py` | 대상 ID가 있는 part의 설정만 복원 |
| `src/arcas/workflows/tower_vasp/energy_force/frame_sampling.py` | 후보 읽기 전 구설정의 새 평가 사용 거부 |
| `tests/unit/adsorption/test_anomalies.py` | 새 물리 기준·경계·불변성·해리 회귀 테스트 |
| `tests/unit/config/test_adsorption_config.py` | 실제 YAML 변경 효과, invalid 값, snapshot round-trip |
| `tests/unit/storage/test_adsorption_manifest.py` | 새 snapshot 구조 복원과 승인된 구 snapshot 정책 검증 |
| `tests/unit/storage/test_property_repository.py` | 개별 part metadata 보존과 합친 표의 설정 오표시 방지 검증 |
| `tests/unit/workflows/test_workflow_layering.py` | 실제 평가 설정 기록, 혼합 설정 저장 거부, 구설정 조기 거부 검증 |
| `tests/unit/workflows/tower_vasp/test_configuration.py` | 사용자 지정 YAML·Tower snapshot 로딩 검증 |
| `tests/unit/workflows/tower_vasp/energy_force/test_frame_sampling.py` | 배율에 따른 frame 선별과 quota 보충 검증 |
| `docs/decisions/ADSORPTION_LEGACY_COMPATIBILITY.md` | 높이 방식은 역사로 남기고 현재 code 2 규칙·호환 정책 갱신 |
| `docs/architecture/ADSORPTION_COMPONENTS.md` | 실제 anomaly 소유 계층과 어긋난 기존 설명 정정 |
| `docs/architecture/WORKFLOWS.md` | 새 공통 기준이 흡착/Tower 선별에 적용됨을 설명 |

흡착 결과 평가와 Tower 설정·준비 코드에는 이미 공통 함수/로더 호출이 있다.
manifest는 대상 확인 후 설정 복원 순서로 정리하고 Tower frame 선별에는 구설정 조기 거부를
추가한다. 어느 workflow에도 판정식을 중복 구현하지 않는다.
기존 YAML이 이미 패키징되어 있으므로 `pyproject.toml`은 기본 수정 대상이 아니다.

`24_Final_Dataset/02_src`, Junho `eval`, `17_DB_reconsturction`, 모델·DB 자산,
과거 campaign·release 데이터, `build/lib` 사본, Nurion 제출·worker 코드는 수정하지 않는다.

## 8. 검증 계획

정규 테스트는 작은 합성 ASE 구조와 ARCAS 함수를 직접 사용한다. 외부 release 경로,
GPU, 수백만 행의 DB가 없어도 실행 가능해야 한다.

| 구분 | 검증할 사례와 기대 결과 |
|---|---|
| YAML 실제 효과 | 같은 `q_min≈1.55` 구조를 YAML 1.5/1.6으로 로딩해 탈착/비탈착이 바뀜 |
| 설정 수명 | YAML 수정 전 생성한 frozen 객체는 유지되고, 새로 읽은 객체에만 변경 반영 |
| 경계 | 기준 바로 아래는 비탈착, 동일·바로 위는 탈착. 부동소수점 표현을 통제한 fixture 사용 |
| 높이 오탐 회귀 | Cu 바로 위 O 1.6 Å 사례가 새 기준에서 code 2가 아님 |
| 높이로 놓친 탈착 | 표면보다 높지 않아도 면내로 멀리 떨어진 구조의 code 2 검출 |
| slab 범위 | tag 0에만 접촉한 경우에도 code 2 미검출 |
| adsorbate 범위 | H/O/OH/OOH; 여러 원자 중 H 하나만 접촉하는 경우도 비탈착 |
| 원소별 정규화 | 최소 거리 쌍과 최소 거리 비율 쌍이 다른 경우에도 올바르게 판정 |
| 면내 PBC | a/b 경계를 넘는 접촉, 비직교·기울어진 cell, 면내 정수 cell 이동 불변성 |
| c 비주기 | 입력이 TTT여도 c 이미지 때문에 비탈착이 되지 않음 |
| 입력 불변성 | 호출 전후 initial/final/reference 좌표·cell·PBC·tag 불변 |
| 잘못된 입력 | 비유한 값, 유효하지 않은 cell/반지름, tag 계약 위반을 오류로 처리 |
| 해리 회귀 | 초기 1.25/최종 1.5 식과 엄격 부등호 유지, 단원자 해리 없음 |
| 동시 anomaly | 끊어진 결합 수, code 3/4 검출, 전체 코드와 primary 우선순위 유지 |
| best와 Tower | 바뀐 code 2가 후보 제외에 반영되되 수렴·동률·quota 규칙은 유지 |
| 저장·호환 | 새 config round-trip과 exact 구조 복원, 승인된 구설정 처리 |
| skin 분리 | code 4용 skin 변경이 code 2 포함 여부에 영향을 주지 않음 |

기존 테스트의 “표면 위 1.6 Å = 탈착” fixture는 새 기준에서 더 이상 탈착이 아니다.
best 제외나 다중 anomaly를 검사하는 테스트에는 실제 접촉이 끊어진 fixture를 사용하고,
기존 1.6 Å 사례 자체는 높이 오탐 수정 회귀 테스트로 남긴다.

공개 데이터의 실제 `contact_metrics()/is_desorbed()`와 소수의 결정적 구조를 직접 대조한다.
이 대조는 현장 read-only 검증으로 수행하고, 외부 소스를 복사한 별도 판정기를 정규 테스트에
만들지 않는다. 비교 대상은 전체 `primary_code`가 아니라 **code 2 포함 여부**다.
ARCAS의 추가 code 4와 다중 검출 계약 때문에 전체 label은 다를 수 있다.

### 구현 후 실행할 관련 테스트

아래 명령은 계획이며, 이 문서 작성 시 실행한 것으로 간주하지 않는다.

```bash
cd /home/users/sihyun/03_GEN/18_ARCAS_package
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/users/sihyun/.conda/envs/multi/bin/python -m pytest -q -p no:cacheprovider \
  tests/unit/adsorption \
  tests/unit/config/test_adsorption_config.py \
  tests/unit/config/test_packaged_data_files.py \
  tests/unit/storage/test_adsorption_manifest.py \
  tests/unit/storage/test_property_repository.py \
  tests/unit/structures/test_layering.py \
  tests/unit/workflows/test_workflow_layering.py \
  tests/unit/workflows/tower_vasp/test_configuration.py \
  tests/unit/workflows/tower_vasp/energy_force/test_frame_sampling.py \
  tests/unit/workflows/tower_vasp/energy_force/test_preparation.py
```

## 9. 구현 순서

1. 사용자 구현 요청에 따라 §0의 보완 정책과 기존 새 이름을 적용한다.
2. 작업 시작 시 Git diff와 실제 `multi` import 경로를 확인하여 사용자 변경을 보존한다.
   `docs/PROJECT_GUIDE.md`와 관련 설계 문서를 확인하고 기준선 변경 여부를 점검한다.
3. YAML/typed config/공통 로더/설정 테스트를 함께 수정한다.
4. 공통 거리 계산과 code 2 조건을 변경하고 물리 경계·입력·불변성 테스트를 추가한다.
5. 흡착 best/Tower 선별에 설정이 전달되는지, 새 snapshot 복원과 구설정 처리가 맞는지 검증한다.
6. 관련 회귀·계층·패키징 테스트와 소수 참조 구조 대조를 수행한다.
7. 현재 동작을 설명하는 문서와 호환성 결정을 갱신하고, 실제 변경 파일·검증 결과·남은 제약을 보고한다.

소스 변경을 완료해도 기존 DB의 재판정, best 재선정, 재이완, campaign 재생성·제출,
배포 환경 재설치, git commit은 자동으로 수행하지 않는다. 필요한 후속 작업은 별도 승인 범위다.

## 10. 완료 조건

- [x] 탈착 배율은 YAML에만 기본값이 있고 실제 로딩한 값으로 판정한다.
- [x] 새 방식은 최종 tag 2 ↔ tag 0/1 전체 원자쌍, a/b MIC, c 비주기, `q_min >= m`를 따른다.
- [x] 탈착용 skin 설정·인자와 추가 거리 여유 항이 없다. 기존 code 4 skin은 유지된다.
- [x] 해리 1.25/1.5와 code 3/4 검사식·우선순위·best 정책이 유지된다.
- [x] 공통 함수 하나를 사용하며 `AnomalyAssessment`와 Parquet 컬럼을 변경하지 않는다.
- [x] 보완·구현 요청에 따라 구설정 정책을 반영하고 오류 메시지·테스트·문서를 일치시켰다.
- [x] 새 snapshot round-trip과 구조 exact rebuild, Tower 설정 전달이 검증된다.
- [x] 관련 테스트와 참조 함수 대조를 통과하고 실제 결과를 기록한다.
- [x] 기존 데이터·실행 결과·외부 참조 코드에 변경이 없다.

## 11. 근거 문서와 소스

- [ARCAS 코드 원칙](../../CLAUDE.md)
- [현재 ARCAS anomaly 구현](../../src/arcas/adsorption/anomalies.py)
- [현재 ARCAS 설정 로더](../../src/arcas/adsorption/adsorption_config.py)
- [현재 anomaly YAML](../../configs/adsorption/anomalies.yaml)
- [ARCAS legacy 호환성 기록](ADSORPTION_LEGACY_COMPATIBILITY.md)
- [공개 release 설명](../../../24_Final_Dataset/05_results/publish_fix_disorb/README.md)
- [새 접촉 기준 참조 구현](../../../24_Final_Dataset/02_src/adsorption_geometry.py)
- [공개 release 판정 설정](../../../24_Final_Dataset/02_src/configs/adsorption_anomaly_publish.yaml)
- [공개 release 고정 반지름 표](../../../24_Final_Dataset/02_src/configs/atomic_radii.yaml)
- [Junho 해리 판정 구현](../../../24_Final_Dataset/06_resource/src/eval/engines/adsorption/adsorption_energy.py)
- [Junho farm 배율 전달](../../../24_Final_Dataset/06_resource/src/eval/engines/adsorption/farm.py)

Junho 함수의 `break_factor` 기본값은 1.5이고 farm은 protocol에 값이 없으면 1.6을
전달한다. 이는 실행 설정의 차이이며, ARCAS의 해리 배율을 1.6으로 바꾸는 근거가 아니다.

## 12. 실제 구현·검증 결과

2026-09-10 아래 전체 단위 테스트를 실행했다.

```bash
cd /home/users/sihyun/03_GEN/18_ARCAS_package
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/users/sihyun/.conda/envs/multi/bin/python -m pytest -q -p no:cacheprovider tests/unit
```

- 전체 단위 테스트: **346 passed**, 31.32초. spglib의 기존 deprecation warning 90건.
- 참조 대조: 공개 데이터의 실제 `contact_metrics()`·`is_desorbed()`를 읽기 전용으로 호출해
  ARCAS 공통 함수와 비교했다. 결정적 합성 구조 64개 × 배율 1.3/1.5/1.6 = **192건 모두 일치**.
  탈착 106건·접촉 86건이며 비교한 `q_min`의 최대 절대 차이는 **0.0**이었다.
- 합성 구조는 H/O/OH/OOH, Cu/O/Zn/Cs slab, 직교·비직교 및 기울어진 cell,
  a/b 격자 이동을 포함했다. code 2 포함 여부를 비교했으며 전체 primary label 일치를 주장하지 않는다.
- ASE 3.27.0의 공유결합 반지름과 release 고정 표: **118개 원소 모두 일치**.
- 최종 검토에서 서로 다른 part를 합칠 때 첫 part의 설정이 전체 설정처럼 보이는 Arrow 동작을
  차단하고 개별 파일의 metadata 보존을 검증했다. 물리 판정은 storage에 추가하지 않았다.
- 이후 metadata 회귀 fixture를 서로 다른 설정을 가진 두 part로 강화하고
  `tests/unit/storage/test_property_repository.py`를 다시 실행했다: **10 passed**, 2.82초.
- Git diff 공백 검사를 통과했다. 새로운 의존성·탈착 실행 모드·property 컬럼은 추가하지 않았다.

검증은 패키지 단위 테스트와 소수 합성 구조 대조에 한정한다. 실제 dataset의 anomaly 변경률이나
best 변화율을 새로 추정하지 않았다. 기존 DB·release 데이터는 재판정하지 않았으며, 실행 제출,
배포 환경 재설치, git commit도 수행하지 않았다.

## 13. 사용자 커밋 요청 후 재검증 — 2026-09-17

사용자의 커밋 요청에 따라 기존 변경을 다시 검토했다. Tower VASP의 frame 선별 변경도
새 탈착 배율 전달과 구 높이 설정의 실행 차단에 해당하므로 같은 변경 묶음에 포함한다.
이 재검증에서는 물리 정책이나 구현을 추가로 변경하지 않았다.

- `multi` 환경에서 `PYTHONPATH=src`를 지정하고 실제 import 경로가 이 저장소의
  `src/arcas/__init__.py`인지 확인했다.
- 전체 단위 테스트: **346 passed**, 57.15초, spglib deprecation warning 90건.
- 통합 테스트: **2 passed**, 1.16초, spglib deprecation warning 2건.
- `git diff --check`를 통과했다.
- 커밋 범위는 관련 소스·YAML·문서·테스트 18개 파일이다. 공개 dataset 변경,
  재이완·campaign 제출, 배포 환경 재설치, 원격 push는 수행하지 않는다.

재검증 명령은 다음과 같다.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/users/sihyun/.conda/envs/multi/bin/python -B -m pytest -q -p no:cacheprovider tests/unit
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/users/sihyun/.conda/envs/multi/bin/python -B -m pytest -q -p no:cacheprovider tests/integration
```

§12의 참조 함수·반지름 대조는 2026-09-10의 검증 기록이며 이번에 다시 실행한 결과가 아니다.
