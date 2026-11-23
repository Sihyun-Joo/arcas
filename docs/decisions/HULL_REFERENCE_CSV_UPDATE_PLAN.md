# ARCAS hull reference CSV 지원 — 구현 계획서

- 작성일: 2026-11-02
- 대상: 한강 `~/03_PACKAGE/01_ARCAS` (WSL `/home/users/sihyun/03_GEN/18_ARCAS_package`와 같은 저장소)
- 조사 기준 Git commit: `0b89adf`
- 상태: **계획. 구현 전 사용자 승인이 필요하다.** §9의 결정과 §5의 새 이름을 확인한 뒤 코드에 반영한다.
- 2026-11-02 갱신: `main`이 `cb22bc8`로 승격됐다. hull 관련 파일(`storage/hull_reference_repository.py`, `workflows/energy_above_hull_run.py`,
  `properties/stability.py`, `resources/artifacts.yaml`)은 `0b89adf`와 차이가 없어 이 조사는 그대로 유효하다. 이 계획은
  `docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md`의 **묶음 B**로 편입됐고, §9 결정의 추천안과 구현 순서는 그 문서 §2.2·§6을 따른다.

- 기존 데이터(`~/04_DATABASE/`, legacy parquet)는 수정하지 않는다. 코드·YAML·테스트·문서만 바꾼다.

## 0. 요약

- **목표:** `HullReferenceRepository`가 기존 parquet 파일과 새 reference 폴더(`reference.csv` + `provenance.json`)를
  모두 읽는다. 두 형식 모두 같은 `HullReferenceEntry` 색인으로 hull을 계산한다.
- **방식:** 클래스는 하나로 둔다. 형식별로 행을 읽는 비공개 함수 두 개만 두고, 색인과 조회 메서드는 공유한다.
  hull 공식(`properties.stability`), workflow의 계산 순서, property schema는 바꾸지 않는다.
- **parquet 보존:** 구현 전에 parquet 읽기를 고정하는 테스트를 먼저 추가한다. 이 테스트는 변경 후에도 수정 없이
  통과해야 한다. 지금은 parquet 파일을 실제로 읽는 테스트가 **하나도 없다**(§2).

## 1. 배경

| 항목 | 기존 | 새 reference |
|---|---|---|
| 파일 | `assets/databases/bulk/hull_reference_lemat.parquet` | `~/04_DATABASE/03_Reference/01_hull_lemat/` (`reference.csv`, `provenance.json`, `lemat.zip`) |
| 행 수 | 1,997,171 (`EAH_lemat_after_oc20enveloped.parquet`) | 5,157,877 |
| 걸러낸 기준 | OC20 envelope | envelope 없음. 최대 force > 0.05 eV/Å와 OQMD Bi를 제외 (`provenance.json`) |
| 열 | `immutable_id, elements, composition, energy_per_atom_eV, e_above_hull_eVA, hull_system` | `id, formula, system, natoms, energy, epa, functional, compatibility` |
| 식별자 | 파일 이름 | `provenance.json`의 `reference_id: lemat_pbe17_filtered_20261026` |
| 한강에 있는가 | 없음 | 있음 |

사용자가 기존 parquet에서 이상을 발견해 새 reference로 바꾸었다(2026-11-02). 새 reference는 원본 CSV 행을 바이트
단위로 바꾸지 않았고 에너지 보정도 하지 않았다(`provenance.json`의 `energy_policy`).

## 2. 현재 코드 조사 (commit `0b89adf`)

| 역할 | 위치와 동작 |
|---|---|
| reference 읽기·색인 | `src/arcas/storage/hull_reference_repository.py` (218줄). `HullReferenceRepository.__init__`이 `pq.read_table(path, columns=REQUIRED_COLUMNS)`로 읽고 `hull_system` → `HullReferenceEntry` 목록으로 색인한다. `energy_per_atom_eV`가 null인 행은 건너뛴다 |
| 기본 경로 | `default_hull_reference_path()`: 환경변수 `ARCAS_HULL_REFERENCE` → 없으면 `assets/databases/bulk/hull_reference_lemat.parquet`. 생성자는 `is_file()`이 아니면 `FileNotFoundError`를 낸다 |
| hull 공식 | `src/arcas/properties/stability.py::calculate_energy_above_hull`. entry에서 `entry_id`, `composition`, `energy_per_atom_eV`만 쓴다(`ReferencePhase` Protocol) |
| workflow | `src/arcas/workflows/energy_above_hull_run.py`. `missing_elemental_references`, `entries_for_elements`, `get(bulk_id).e_above_hull_eVA`(참고값, None 허용), 결과의 `hull_reference_id = hull_reference.path.name`을 쓴다 |
| 저장 | `storage/property_repository.py`의 bulk stability schema. `hull_reference_id`는 string 열이다(`PROPERTY_SCHEMA_VERSION = 2`) |
| 테스트 | `tests/unit/properties/test_stability.py`는 `HullReferenceEntry`를 직접 만든다. `tests/unit/workflows/test_workflow_layering.py:626`은 `path`만 가진 가짜 repository를 쓴다. **parquet 파일을 읽는 테스트는 없다** |
| 경로를 언급하는 문서·설정 | `configs/methods/calculation_methods.yaml:33`, `docs/architecture/WORKFLOWS.md:168,195,202`, `docs/architecture/CALCULATION_METHODS_AND_REFERENCES.md:36`, workflow 모듈 docstring |

결론: CSV를 지원하려면 **읽기 계층(`storage`)만** 바꾸면 된다. hull 공식과 저장 schema는 그대로다.
workflow에서 바뀌는 곳은 결과에 남기는 reference 식별자 1줄이다.

## 3. 새 reference 실측 (2026-11-02, 한강 clogin, `multi` x86_64)

ARCAS 코드는 수정하지 않았다. 검사에는 ARCAS의 `HullReferenceEntry`, `hull_system_name`, `subsystem_names`,
`calculate_energy_above_hull`을 그대로 호출했다(대원칙 [1] ARCAS 코드 직접 활용).

| 항목 | 결과 |
|---|---|
| `reference.csv` | sha256 `59d16333aad1937a04b82345bebafb78efa65fff876737cfddfa68a38e2a7dd5`, 405,919,136 B |
| `provenance.json` | sha256 `d260e1ace0e93a4e727989cfa8d46c86f87d79bd772cf788262da9e1c3c5dc99` |
| 행 수 | 5,157,877 = `provenance.json`의 `counts.retained` |
| 열과 null | 8개 열, null 0개 |
| `id` | 모두 서로 다르다. 접두어 `agm` 4,627,129 / `oqmd` 441,432 / `mp` 89,315 / 문자열 `None` 1 |
| `system` 대 `formula` | `system == hull_system_name(formula의 원소)` 위반 **0** |
| `natoms` 대 `formula` | 원자 수 불일치 **0** |
| `epa` 대 `energy / natoms` | 최대 차이 **0.0** eV/atom |
| `functional` | 1종. 값이 따옴표까지 포함한 문자열 `"pbe"`다(JSON 직렬화 흔적) |
| `compatibility` | 1종, `true` |
| `e_above_hull` 열 | **없음** |
| 화학계 | 660,882개 (1원 89, 2원 3,498, 3원 90,925, 4원 550,054, 5원 15,290, 6원 935, 7원 83, 8원 8) |
| `bulk_lemat.db`와의 대응 | `bulk_id` 269,808개 중 264,109개가 CSV에 있다. 5,699개는 없다(필터로 제외된 것으로 보이나 미확인) |
| 읽기 비용 | CSV 읽기 0.6 s (같은 내용을 parquet으로 바꾸면 1.1 s). 지금 방식의 Python 색인 15.7 s, peak RSS 4.9 GiB |
| ARCAS 함수로 시험 | 무작위 300행(seed 0)을 각자의 화학계 hull 위에 올려 EAH를 계산했다. 단원소 상 누락 0, reference hull 아래 0, EAH 0.0000–2.5768 eV/atom(중앙값 0.1994), hull 위 10개, 12.0 s |

확인한 데이터 문제 두 가지:

1. **`id`가 `None`인 행 1개.** `reference.csv` 776,615번째 줄의 `Rb2`, −0.6161739 eV/atom이다. Rb 단원소 상
   48개 중 최저(−1.0165 eV/atom, `mp-1186899`)보다 높으므로 **hull 결과에는 영향이 없다.** `provenance.json`의
   `sources.other: 1`과 같은 행으로 보인다.
2. **`provenance.json`이 가리키는 `reference/hull/exclusions.csv`가 없다.** sha256만 기록되어 있다. 읽기에는 필요 없지만
   제외 내역을 추적하려면 필요하다.

## 4. 설계

### 4.1 대원칙 적용

- 대원칙 [0] 패키지 수정 사전 허락: 이 계획과 §9 결정을 승인받은 뒤 구현한다.
- 대원칙 [1] ARCAS 코드 직접 활용 / [4] 중복 금지: 색인과 조회는 기존 메서드를 그대로 쓴다. 형식마다 다른 것은
  "파일에서 행을 꺼내 `HullReferenceEntry`로 만드는 부분"뿐이다. 새 테스트도 repository 공개 API만 호출한다.
- 대원칙 [3] 하드코딩 금지: 물리 상수나 tolerance를 새로 넣지 않는다. CSV 열 이름은 파일 schema이므로 기존
  `REQUIRED_COLUMNS`처럼 모듈 상수로 둔다(§9 D5에서 확인).
- 대원칙 [5] 심플·컴팩트: 새 모듈, 새 패키지, zip 읽기, 새 의존성을 추가하지 않는다. CSV는 이미 있는 pyarrow로 읽는다.
- 대원칙 [2] 각주 필수: 형식 판정, 열 대응, `functional` 따옴표 처리, `reference_id`를 남기는 이유를 한국어
  docstring에 적는다.
- 대원칙 [6] 용어 혼동 방지 / [7] 이름 사전 상의: 새 이름은 §5에서 승인받는다. "reference"는 지금처럼
  "hull을 이루는 기준 상 데이터셋"만 뜻하고, 흡착종 reference set과 섞지 않는다.
- 대원칙 [8] multi 환경 사용: 검증은 두 `multi` 환경(x86_64·aarch64)에서 한다.

### 4.2 선택한 방식: repository 하나, 입력 형식 둘

```text
HullReferenceRepository(path)
 ├─ path가 폴더        → reference.csv + provenance.json 을 읽는다   (새 경로)
 ├─ path가 .parquet 파일 → 지금 코드 그대로 읽는다                     (기존 경로)
 └─ 그 밖               → 오류
        ↓ 두 경로 모두 (hull_system, HullReferenceEntry) 를 내놓는다
 공통: hull_system 색인, by_id 색인, get / entries_for_elements / missing_elemental_references
```

- **형식 판정은 경로로 한다.** 새 reference는 CSV와 provenance가 한 묶음이므로 폴더를 입력 단위로 삼는다.
  CSV 파일 하나만 받으면 `reference_id`를 알 수 없다.
- **CSV 열 대응:**

  | CSV 열 | `HullReferenceEntry` / 색인 | 비고 |
  |---|---|---|
  | `id` | `entry_id` | |
  | `formula` | `composition` | `stability.py`는 `epa × Composition(formula).num_atoms`로 총에너지를 다시 만든다. 실측상 `natoms`와 원자 수가 모두 같다 |
  | `system` | 색인 키, `elements = system.split("-")` | 실측상 `hull_system_name`과 모두 일치한다 |
  | `epa` | `energy_per_atom_eV` | `energy / natoms`와 차이 0 |
  | (없음) | `e_above_hull_eVA = None` | workflow는 이미 None을 허용한다 |
  | `energy`, `natoms`, `functional`, `compatibility` | 쓰지 않거나 읽을 때 검사만 한다 | §9 D3 |

- **`reference_id`를 남긴다.** 폴더 입력이면 `provenance.json`의 `reference_id`를 쓰고, parquet이면 지금처럼
  파일 이름을 쓴다. workflow는 `hull_reference.path.name` 대신 이 값을 저장한다. 그래서 parquet으로 계산한 결과는
  **지금과 같은 값**이 저장되고, CSV 결과는 `lemat_pbe17_filtered_20261026`으로 구분된다. 열 타입이 string 그대로이므로
  `PROPERTY_SCHEMA_VERSION`은 올리지 않는다.
- **parquet 경로는 코드 이동만 한다.** 열 목록, null 건너뛰기, `e_above_hull_eVA` 변환을 한 줄도 바꾸지 않는다.
- **무결성 검사:** sha256은 지금처럼 `resources/artifacts.yaml`에 기록만 하고, 읽을 때 계산하지 않는다.
  parquet 경로도 지금 읽을 때 검사하지 않는다.

### 4.3 거부한 대안

| 대안 | 거부 이유 |
|---|---|
| CSV를 parquet으로 바꿔 기존 reader를 재사용 | 186 MiB 파생 사본이 생긴다. 이름이 같으면 옛 reference 결과와 구분되지 않는다(`hull_reference_id = 파일 이름`). 없는 `e_above_hull_eVA` 열을 지어내야 한다. 실측상 읽기 속도 이득도 없다(CSV 0.6 s 대 parquet 1.1 s) |
| 형식마다 repository 클래스를 따로 만들기 | `get`, `entries_for_elements`, `missing_elemental_references`가 중복된다(대원칙 [4] 중복 금지) |
| `lemat.zip`을 직접 읽기 | 읽을 때마다 406 MB를 압축 해제해야 하고, 같은 내용이 이미 폴더에 풀려 있다(대원칙 [5] 심플·컴팩트) |
| 열 대응표를 YAML config로 빼기 | 열 이름은 물리 상수나 tolerance가 아니라 파일 schema다. 기존 `REQUIRED_COLUMNS`도 모듈 상수다 |
| CSV에서 `e_above_hull`을 자체 계산해 채우기 | reference 값을 ARCAS가 새로 만드는 일이다. 이번 범위가 아니다 |

## 5. 새 이름 (대원칙 [7] 이름 사전 상의 — 승인 필요)

| 이름 (제안) | 종류 | 뜻 |
|---|---|---|
| `HullReferenceRepository.reference_id` | 속성 | 결과에 남길 reference 식별자. 폴더는 `provenance.json`의 `reference_id`, parquet은 파일 이름 |
| `CSV_COLUMNS` | 모듈 상수 | 새 형식에서 읽는 CSV 열 이름 |
| `REFERENCE_CSV_NAME` = `"reference.csv"`, `PROVENANCE_NAME` = `"provenance.json"` | 모듈 상수 | 폴더 안의 파일 이름 |
| `_read_parquet_entries(path)`, `_read_csv_entries(directory)` | 비공개 함수 | 형식별로 `(hull_system, HullReferenceEntry)`를 만든다 |
| `assets/databases/bulk/hull_reference_lemat/` | 자산 경로 | 새 reference 폴더를 가리키는 링크 (→ `~/04_DATABASE/03_Reference/01_hull_lemat`) |
| `hull_reference_lemat_pbe17` | `artifacts.yaml` artifact ID | 새 reference 항목 |

기존 `REQUIRED_COLUMNS`는 이제 parquet 전용이라는 뜻이 된다. 이름을 `PARQUET_COLUMNS`로 바꿀지(공개 API가 아니라서
`storage/__init__.py`에 영향 없음), 이름은 두고 주석만 고칠지도 함께 정한다.

## 6. 바뀌는 파일 (예상)

| 파일 | 변경 |
|---|---|
| `tests/unit/storage/test_hull_reference_repository.py` (신규) | ① parquet 고정 테스트: `tmp_path`에 작은 parquet을 만들어 `len`, `hull_systems`, `get`, `entries_for_elements` 정렬, `missing_elemental_references`, null 에너지 건너뛰기, `e_above_hull_eVA` 값을 고정한다. ② CSV 폴더: 같은 내용이면 같은 entry와 같은 EAH가 나오는지, `reference_id`, `functional` 따옴표 처리를 본다. ③ 오류: 폴더에 파일이 없을 때, 형식을 알 수 없을 때 |
| `src/arcas/storage/hull_reference_repository.py` | 형식 분기, CSV reader, `reference_id`, 기본 경로, docstring |
| `src/arcas/workflows/energy_above_hull_run.py` | `hull_reference_id`에 `reference_id`를 쓴다(1줄). docstring의 경로와 행 수 |
| `tests/unit/workflows/test_workflow_layering.py` | 가짜 repository에 `reference_id` 속성을 추가한다(이 테스트는 오류 경로라서 실제로 읽지는 않지만 인터페이스를 맞춘다) |
| `resources/artifacts.yaml` | 새 항목(`reference.csv` sha256·크기·행 수, `provenance.json` sha256, `functional: pbe`). 기존 parquet 항목 처리는 §9 D2 |
| `configs/methods/calculation_methods.yaml` | 주석의 경로 |
| `docs/architecture/WORKFLOWS.md` §5, `docs/architecture/CALCULATION_METHODS_AND_REFERENCES.md` | 경로, 행 수, 로딩 시간 |
| `CLAUDE.md` 상태 스냅샷 | test 수와 이 변경 요약 |

`properties/stability.py`, `storage/property_repository.py`, `PROPERTY_SCHEMA_VERSION`은 바꾸지 않는다.

## 7. 구현 순서

1. **parquet 고정 테스트를 먼저 추가한다.** 지금 코드에서 통과하는지 확인한다.
2. `hull_reference_repository.py`를 바꾼다. parquet 읽는 부분은 함수로 옮기기만 한다.
3. CSV 폴더 테스트와 오류 테스트를 추가한다.
4. workflow 1줄, 가짜 repository, `artifacts.yaml`, 주석, 문서를 갱신한다.
5. 두 `multi` 환경에서 전체 test suite와 계층 테스트(`tests/unit/structures/test_layering.py`)를 돌린다.
6. 실데이터로 확인한다(한강): 링크한 폴더를 `HullReferenceRepository()`로 읽어 §3의 행 수·화학계 수와 비교하고, 같은 300개
   표본의 EAH가 §3의 사전 시험 값과 완전히 같은지 본다.
7. **WSL에서 기존 parquet으로 확인한다.** 한강에는 parquet이 없다. 변경 전후로 같은 parquet을 읽어 `len`,
   `hull_systems`, 표본 EAH 차이가 0인지 본다.
8. commit하고 push한다. 한쪽(한강 또는 WSL)에서만 수정한다(§9 D6).

## 8. 합격 기준

| 항목 | 기준 |
|---|---|
| parquet 고정 테스트 | 변경 전후 모두 **테스트 수정 없이** 통과 |
| 전체 test suite | 두 `multi` 환경에서 모두 통과 (현재 363 + 신규) |
| 계층 테스트 | 통과 (`storage`에 새 import 방향이 생기지 않는다) |
| 실데이터 CSV | `len` 5,157,877, `hull_systems` 660,882 |
| 표본 EAH | 300개가 §3 사전 시험 값과 완전히 같다 |
| 실데이터 parquet (WSL) | 변경 전후 `len`, `hull_systems`, 표본 EAH 차이 0 |
| 결과 `hull_reference_id` | parquet이면 지금과 같은 파일 이름, CSV면 `lemat_pbe17_filtered_20261026` |

## 9. 결정이 필요한 것

| # | 질문 | 제안 |
|---|---|---|
| D1 | `HullReferenceRepository()`의 **기본 reference**를 새 CSV 폴더로 바꿀까? | 바꾼다. 사용자가 기존 parquet에서 이상을 확인했다. parquet은 경로를 직접 주거나 `ARCAS_HULL_REFERENCE`로 계속 쓸 수 있다. **기본 EAH 결과가 달라지는 물리 정책 변경이다**(D9) |
| D2 | `artifacts.yaml`의 기존 `hull_reference_lemat`(parquet) 항목을 남길까? | 남기고 주석에 "legacy, 이상 확인됨(2026-11-02)"이라고 적는다. 옛 결과의 출처를 추적하려면 필요하다 |
| D3 | CSV의 `functional`·`compatibility`를 읽을 때 검사할까? | `functional`이 한 종류이고(따옴표를 떼고 비교) `compatibility`가 모두 true인지만 확인한다. 아니면 오류를 낸다. `"pbe"`와 같은지는 storage가 판단하지 않는다(물리 판단은 workflow의 `HULL_REFERENCE_FUNCTIONAL`이 맡는다) |
| D4 | `id`가 `None`인 Rb2 행을 어떻게 할까? | 코드는 그대로 읽는다. hull에 영향이 없다(§3). 데이터를 만든 WSL 쪽에서 원인을 확인한다 |
| D5 | §5의 이름들과, `REQUIRED_COLUMNS`를 `PARQUET_COLUMNS`로 바꿀지 | §5 표 그대로 제안 |
| D6 | 어디서 수정할까: 한강인가 WSL인가? | WSL에 push하지 않은 변경이 있으면 WSL에서 하는 편이 낫다. 기존 parquet 검증(§7-7)도 WSL에서만 할 수 있다 |
| D7 | 링크 위치를 `assets/databases/bulk/hull_reference_lemat/`(→ `~/04_DATABASE/03_Reference/01_hull_lemat`)로 할까? | 그렇게 한다. 폴더 안의 `lemat.zip`은 읽지 않으므로 그대로 두어도 된다 |
| D8 | `exclusions.csv`가 없는 것을 보완할까? | 코드에는 필요 없다. 출처를 추적하려면 데이터 쪽에서 `01_hull_lemat`에 넣는다 |
| D9 | 기존 1,997,171행(OC20 envelope)에서 5,157,877행(envelope 없음, force·Bi 제외)으로 바뀐다 | 같은 bulk의 EAH가 달라질 수 있다. 기존 parquet이 있는 WSL에서 `bulk_lemat.db` 표본으로 전후 EAH 분포를 비교하고, 그 결과를 `docs/architecture/WORKFLOWS.md` §5에 근거로 남긴다 |

## 10. 범위 밖

- zip 읽기, 읽을 때 sha256 검사, reference 자체 EAH 계산, property schema 변경
- Tower VASP workflow(누리온 PBS 전용)
- `bulk_lemat.db` 중 CSV에 없는 5,699개 bulk의 원인 조사(D9 비교 때 함께 볼 수 있다)
