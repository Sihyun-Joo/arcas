# ARCAS 프로젝트 가이드

> **문서 목적**
>
> 이 문서는 ARCAS 프로젝트를 처음 접하는 사람과 AI가 프로젝트의 목표, 용어, 구조 계보,
> 디렉터리 책임, 데이터 저장 원칙 및 아직 결정되지 않은 사항을 빠르게 이해할 수 있도록 만든
> 기준 문서다. 구현을 시작하기 전에 반드시 이 문서를 읽고, 미결 사항을 임의로 확정하지 않는다.

구조 생성 전에 결정해야 할 상세 선택지는
[`STRUCTURE_DECISIONS.md`](STRUCTURE_DECISIONS.md)에 정리되어 있다.

## 1. 프로젝트 개요

**ARCAS**는 **Atomic Research for Catalysis and Surface**의 약자다.

촉매 및 표면 분야의 atomic simulation을 반복적으로 수행하기 위한 Python 패키지를 만드는 것이
목표다. 과거 `/home/users/sihyun/03_GEN` 아래에서 사용한 여러 세대의 코드를 그대로 합치는
프로젝트가 아니다. 기존 코드를 선별적으로 검토한 뒤 다음과 같이 처리한다.

- 검증된 물리 로직은 보존하고 테스트로 고정한다.
- 중복되거나 계보가 불분명한 구현은 비교 후 하나를 선택하거나 폐기한다.
- 일회성 변환·복구 코드는 재사용 라이브러리와 분리한다.
- 절대경로와 특정 데이터셋에 종속된 코드는 일반화한다.
- 새 구조 및 DB 규칙을 먼저 확정한 뒤 시뮬레이션 기능을 추가한다.

ARCAS가 최종적으로 지원해야 하는 큰 기능 범위는 다음과 같다.

1. 원자구조 읽기, 편집 및 파일 출력
2. bulk에서 surface 구조 생성
3. 구조와 계산 결과의 DB 저장 및 조회
4. MLIP를 이용한 relaxation
5. adsorption energy 계산
6. surface energy(`gamma`) 계산
7. Wulff construction
8. 계산 trajectory 저장과 원자구조 복원
9. 계산 provenance와 재실행 이력 관리
10. 저장된 흡착에너지로부터 HER/OER/ORR 과전압과 free-energy diagram 생성

### 현재 구현 상태

현재 구현된 구조 vertical slice는 다음과 같다.

```text
ASE DB / ASE Atoms
  → Bulk
  → OrientedBulk
  → SlabUnit (조밀 t_idx, mid_gap scan)
  → adsorption Slab
  → gamma Slab
  → Cartesian top 2.5 Å tagging
  → VASP 파일 출력
```

구현 위치:

```text
src/arcas/structures/base.py
src/arcas/structures/bulk.py
src/arcas/structures/structure_identifiers.py
src/arcas/structures/orientation.py
src/arcas/structures/oriented_bulk.py
src/arcas/structures/terminations.py
src/arcas/structures/slab_unit.py
src/arcas/structures/slab.py
src/arcas/structures/canonicalize.py
src/arcas/structures/builders.py
src/arcas/structures/structure_validation.py
src/arcas/structures/transforms.py
src/arcas/structures/tagging.py
src/arcas/structures/symmetry.py
src/arcas/storage/bulk_repository.py
```

계산·흡착·물성·workflow 계층도 구현되어 있으며, 상세한 현재 공개 API와 계층 계약은
[`architecture/WORKFLOWS.md`](architecture/WORKFLOWS.md)를 기준으로 한다. 2026-08-18에는 다음
electrocatalysis vertical slice가 추가되었다.

```text
같은 method/reference set의 H/O/OH/OOH E_ads
  → solv/nonsolv G_ads
  → HER/OER/ORR 과전압과 반응 경로
  → electrocatalysis_result.yaml
  → HER/OER/ORR × solv/nonsolv 3×2 free-energy diagram
```

구현 위치:

```text
configs/properties/electrocatalysis.yaml
src/arcas/properties/property_config.py
src/arcas/properties/electrocatalysis.py
src/arcas/workflows/electrocatalysis_run.py
```

수식은 `properties/electrocatalysis.py`, 실행 순서·저장·그림은
`workflows/electrocatalysis_run.py`가 담당한다. 현재 ARCAS API는 `H`, `O`, `OH`, `OOH` 네 값을
정확히 모두 요구하며 HER/OER/ORR × solv/nonsolv 여섯 결과를 한 번에 만든다.

adsorption 경로는 최신 기준 파일
`17_DB_reconsturction/08_Codes_for_Junho/Codes_for_generated_prim_plane_terminated/prim_plane_slab.py`
의 canonical 생성 규칙을 바탕으로 한다. adsorption과 gamma 모두 z 반복 수를 표면 법선 방향
높이 `c_z`로 계산하고 최종 c는 순수 +z 벡터다. legacy `slab_gamma_v4.db`는 gamma에만 primitive
c vector 길이 `|c|`를 썼으나, 기울어진 c에서 `|c| > c_z`라 목표 두께보다 얇은 slab이 만들어지므로
2026-08-06에 물리적으로 옳은 `c_z`로 통일했다. 따라서 ARCAS gamma slab은 `slab_gamma_v4.db`와
의도적으로 다르며, 과거 audit 기준 표본의 약 12.5%에서 반복 수와 원자 수가 달라진다.

## 2. 가장 중요한 협업 원칙

과거 코드에는 여러 계보가 있고, 같은 기능에 대한 구현이 여러 위치에 존재할 수 있다. 따라서
다음 원칙을 지킨다.

1. 파일이 많다는 이유로 디렉터리 전체를 무분별하게 읽거나 복사하지 않는다.
2. 필요한 기능과 관련된 파일만 선별적으로 확인한다.
3. 서로 다른 계보 중 하나를 선택해야 할 때는 근거를 정리하고 사용자와 먼저 상의한다.
4. 기존 대용량 DB와 trajectory는 명시적 승인 없이 수정, 이동 또는 삭제하지 않는다.
5. 기존 `t_idx`는 과거에 결정론적으로 부여되지 않았으므로 새 규칙의 기준으로 사용하지 않는다.
6. 기존 결과와 다르다는 이유만으로 새 구현이 틀렸다고 판단하지 않는다. 물리 규칙과 provenance를
   먼저 비교한다.
7. 새 규칙을 코드에 숨기지 않고 문서, config 및 regression test로 남긴다.
8. 미결 사항을 AI가 편의상 결정하지 않는다. 이 문서의 `미결 사항`을 확인하고 사용자와 합의한다.

## 3. 구현 순서

다음 순서를 기본으로 한다.

### 0단계: 구조 계약과 스키마 확정

- 용어 정의
- 구조 단계별 불변조건
- ID 규칙
- termination 열거 규칙
- provenance와 역변환 규칙
- DB schema versioning
- regression fixture 선정

### 1단계: 구조 패키지

- `Bulk`
- `OrientedBulk`
- `SlabUnit`
- `Slab`
- 각 단계의 전진 변환
- 부모 구조 회수
- VASP 출력
- validation

### 2단계: 저장 계층

- 구조 저장 및 조회
- calculation/run 저장 및 조회
- trajectory 저장 및 복원
- property 저장
- 기존 DB migration

### 3단계: calculator와 simulation workflow

- SevenNet adapter
- calculation method registry
- dispersion 설정
- relaxation workflow
- adsorption workflow
- gamma workflow

### 4단계: 분석

- adsorption energy
- surface stability
- Wulff construction
- anomaly 판정

구조 코드를 먼저 구현하더라도 provenance와 DB에 필요한 필드는 0단계에서 함께 설계해야 한다.

## 4. 패키지 자산과 실행 결과 루트의 분리

ARCAS 프로젝트 디렉터리에는 코드뿐 아니라 반복 사용하는 기준 DB와 모델도 `assets/`로 함께 둔다.
대규모 simulation 산출물과 임시 작업만 별도의 실행 결과 루트로 분리한다.

### 4.1 코드 저장소

현재 코드 저장소의 위치는 다음과 같다.

```text
/home/users/sihyun/03_GEN/18_ARCAS_package
```

이 디렉터리에는 코드, 설정, 문서, 테스트와 다음 로컬 자산이 함께 존재한다.

- `assets/databases/bulk/bulk_lemat.db`
- `assets/databases/adsorbates/adsorbates.pkl`
- `assets/models/sevennet/omni.pth`
- `assets/lookups/`의 사람이 읽을 수 있는 lookup table

대용량 binary는 일반 Git/GitHub 제한에 맞지 않으므로 기본 `.gitignore` 대상이다. 로컬 패키지
디렉터리에는 실제 파일을 보관하되, 원격 배포가 필요하면 Git LFS 또는 별도 artifact 배포 방식을
사용한다. 파일의 원본 경로와 checksum은 `resources/artifacts.yaml`에 기록한다.

### 4.2 외부 데이터 루트

대량 trajectory, 계산 checkpoint, scratch 파일과 캠페인 산출물은 프로젝트 코드와 분리한다.
앞선 설계에서 이를 `workspace`라고 불렀지만 특별한 ARCAS 객체나 Python package가 아니다.
더 직관적으로 **실행 결과를 저장하는 외부 최상위 경로**라는 뜻의 `ARCAS_DATA_ROOT`라고 부른다.

`ARCAS_DATA_ROOT`에는 다음이 존재할 수 있다.

- 계산 중간 파일과 checkpoint
- stdout/stderr와 실패 기록
- 검증을 마친 structure/property/trajectory 결과
- 특정 campaign에서만 사용하는 매우 큰 외부 입력

공통 Bulk DB, adsorbate DB와 모델은 프로젝트의 `assets/`를 기본으로 사용한다. 외부 경로를 사용할
수도 있으므로 실제 경로는 config 또는 CLI로 덮어쓸 수 있어야 하며 src 코드가 사용자 홈의 특정
절대경로를 하드코딩해서는 안 된다.

아래 내부 계층은 simulation 단계에서 다시 확정할 **제안안**이며 아직 실제로 만들지 않는다.

```text
ARCAS_DATA_ROOT/
├── catalog/                         # dataset/campaign/run 등록 정보
├── datasets/
│   ├── structures/                  # 확정된 구조 데이터셋
│   ├── calculations/                # 계산 명세와 최종 상태
│   ├── trajectories/                # 검증된 trajectory dataset
│   └── properties/                  # adsorption energy, gamma, Wulff 등
│
├── campaigns/
│   └── <campaign_id>/
│       ├── campaign.yaml            # campaign의 목적과 고정 설정
│       ├── manifest.parquet         # 예정된 calculation/run 목록
│       ├── jobs/                    # Slurm job/submission 정보
│       ├── logs/                    # stdout, stderr, 요약 로그
│       ├── checkpoints/             # 재시작에 필요한 체크포인트
│       ├── shards/
│       │   ├── calculations/        # worker가 생성한 중간 결과 shard
│       │   └── trajectories/        # worker가 생성한 trajectory shard
│       └── failures/                # 실패 사유와 복구 정보
│
├── work/                            # 실행 중인 계산의 임시 작업 디렉터리
├── cache/                           # 다시 생성할 수 있는 캐시
└── tmp/                             # 폐기 가능한 임시 파일
```

여기서 `campaign`은 같은 목적과 설정으로 한꺼번에 계획한 계산 묶음이다. 예를 들어 다음 전체가
하나의 campaign이 될 수 있다.

```text
LeMAT 전체 surface에 대해
OH adsorption relaxation을
RPBE-D3 / adsorbate-only protocol로 수행
```

campaign 안에는 수많은 calculation이 있고, 각 calculation에는 실패·재시도에 따른 여러 run이
생길 수 있다.

```text
campaign
  └── calculation 1
  │     ├── run 1: 실패
  │     └── run 2: 성공
  └── calculation 2
        └── run 1: 성공
```

`campaign`이라는 명칭과 상세 디렉터리 구조는 simulation 구현 전에 사용자와 다시 합의한다.

수백만 개의 `surface_id` 또는 `calculation_id`별 영구 디렉터리를 만들지 않는다. 실행 중 꼭 필요한
작업 디렉터리는 사용할 수 있지만, 확정 데이터는 적절한 크기의 Parquet shard 또는 DB dataset으로
통합한다.

## 5. 목표 코드 디렉터리 계층

다음 구조를 ARCAS 코드 저장소의 기준안으로 사용한다.

```text
18_ARCAS_package/
├── .github/
│   └── workflows/                   # 테스트, lint, package build 자동화
│
├── pyproject.toml                   # Python package와 개발 도구 설정
├── README.md                        # 사용자용 프로젝트 소개와 빠른 시작
├── LICENSE
├── CHANGELOG.md
├── CITATION.cff
├── AGENTS.md                        # AI 작업 지침이 필요할 경우 저장소 루트에 둠
├── CLAUDE.md                        # Claude용 지침이 필요할 경우 저장소 루트에 둠
│
├── configs/                         # 사용자가 선택하거나 수정하는 versioned YAML
│   ├── structures/                  # Slab 길이와 surface tagging
│   ├── adsorption/                  # site/placement/sampling
│   ├── methods/                     # method ID → model/dispersion/reference set
│   ├── calculations/                 # relaxation과 mobility
│   ├── campaigns/                   # campaign별 고정 설정
│   └── validation/                  # anomaly 및 품질 판정 기준
│
├── assets/                          # 반복 사용하는 실제 DB/model/lookup
│   ├── databases/
│   │   ├── bulk/
│   │   └── adsorbates/
│   ├── models/
│   │   └── sevennet/
│   └── lookups/
│
├── docs/
│   ├── PROJECT_GUIDE.md             # 현재 문서
│   ├── architecture/                # 구조와 데이터 흐름 상세 설계
│   ├── schemas/                     # DB/Parquet schema 설명
│   └── decisions/                   # 주요 설계 결정과 변경 이유
│
├── examples/                        # 작고 독립적으로 실행 가능한 예제
│
├── scripts/
│   ├── data/                        # asset/dataset 변환용 얇은 entry
│   ├── structures/                  # 구조 생성 entry
│   ├── adsorption/                  # adsorption entry
│   ├── calculations/                 # 계산 실행 entry
│   ├── validation/                  # 검증 entry
│   └── slurm/
│       ├── caimer/                  # caimer 환경의 얇은 제출 wrapper
│       └── neuron/                  # neuron 환경의 얇은 제출 wrapper
│
├── resources/                       # Git에 넣을 수 있는 작고 불변인 자료
│   └── artifacts.yaml               # 외부 artifact 경로/버전/checksum manifest
│
├── src/
│   └── arcas/
│       ├── structures/
│       │   ├── base.py              # 구조 객체의 공통 ASE/VASP 기능
│       │   ├── bulk.py              # Bulk 객체
│       │   ├── oriented_bulk.py     # OrientedBulk 객체
│       │   ├── slab_unit.py         # SlabUnit 객체
│       │   ├── slab.py              # Slab 객체와 purpose
│       │   ├── structure_identifiers.py  # 구조 ID 생성과 검증
│       │   ├── canonicalize.py      # 좌표계 canonicalization (회전, c 원점 선택)
│       │   ├── builders.py          # 단계별 전진 구조 변환
│       │   ├── tagging.py           # bulk/surface/adsorbate 원자 역할
│       │   ├── transforms.py        # 역변환과 왕복 검증
│       │   └── structure_validation.py  # 구조 불변조건 검증
│       │
│                     # Adsorbate 객체와 자산 repository
│       ├── adsorption/              # site, placement, collision, sampling
│       │
│       ├── storage/
│       │   ├── parquet_parts.py     # part-*.parquet 원자적 쓰기/읽기 공통 기능
│       │   ├── structures.py        # 구조 저장/조회
│       │   ├── calculations.py      # calculation/run + trajectory 저장/조회
│       │   ├── properties.py        # 계산/파생 property stage 저장/합성 조회
│       │   ├── adsorption_manifest.py  # AdsorbateSlab 재생성 manifest
│       │   └── migrations/          # legacy DB → ARCAS 변환
│       │
│       ├── calculations/
│       │   ├── registry.py          # method preset 해석
│       │   ├── sevennet.py          # SevenNet adapter
│       │   └── dispersion.py        # D3 등 dispersion adapter
│       │
│       ├── workflows/               # "무엇을 어떤 순서로" (물리 공식은 모름)
│       │   ├── relaxation.py        # 범용 relaxation orchestration
│       │   ├── adsorption.py        # 흡착 end-to-end workflow
│       │   ├── surface_energy.py    # bulk → 전 Miller×termination → gamma
│       │   ├── energy_above_hull.py # bulk 안정성 (pbe method 전용)
│       │   ├── wulff.py             # gamma property만 소비 (executor 인자 없음)
│       │   └── electrocatalysis_run.py # E_ads → 결과 YAML + 3×2 diagram
│       │
│       ├── properties/                # γ/E_ads/Wulff/EAH/electrocatalysis 순수 물리 로직
│       ├── config/                  # YAML load, validation, typed config
│       ├── provenance.py            # 계보와 버전 정보의 공통 모델
│       ├── cli.py                   # 사용자 명령행 진입점
│       └── exceptions.py            # 패키지 공통 예외
│
├── tests/
│   ├── unit/                        # 작은 함수/객체 단위 테스트
│   ├── integration/                 # 여러 모듈 및 저장 backend 통합 테스트
│   ├── regression/                  # 검증된 기존 구조/결과 재현 테스트
│   └── fixtures/                    # 작고 명시적인 테스트 데이터
│
└── benchmarks/                      # 대규모 DB I/O와 구조 생성 성능 측정
```

### 5.1 디렉터리 틀은 미리 만들고 파일은 기능과 함께 추가한다

위 책임 경계가 흔들리지 않도록 주요 디렉터리 틀은 미리 생성했다. 아직 구현하지 않은 기능의 Python
파일이나 빈 placeholder 파일까지 만들지는 않는다. 각 기능을 시작할 때 해당 디렉터리에 실제 코드,
테스트와 설정을 함께 추가한다.

### 5.2 `utils`와 `etc`를 만들지 않는다

`utils`와 `etc`는 서로 무관한 코드와 데이터가 쌓이기 쉽다. 함수와 파일은 실제 책임에 따라
`structures`, `storage`, `calculators`, `workflows`, `analysis` 등에 배치한다.

### 5.3 `scripts`는 얇게 유지한다

재사용할 수 있는 Python 로직은 `src/arcas`에 둔다. `scripts`에는 다음만 둔다.

- Slurm 환경별 제출 wrapper
- 운영상 필요한 얇은 entry script
- Python package API를 호출하는 최소 orchestration

핵심 물리 로직을 `scripts`에 구현하지 않는다.

### 5.4 root `configs`와 package `config`의 차이

- `configs/`: 사람이 읽고 선택하는 YAML preset
- `src/arcas/config/`: YAML을 읽고 검증하여 typed object로 만드는 Python 코드

## 6. 구조 계보와 핵심 용어

ARCAS의 기본 구조 계보는 다음과 같다.

```text
Bulk
  └── OrientedBulk                  bulk_id + Miller index
        └── SlabUnit                 termination/shift 결정, surface_id 부여
              ├── Slab(purpose=adsorption)
              └── Slab(purpose=gamma)
```

2026-10-17부터 현행 문서·API·새 스키마의 명칭은 `OrientedBulk` / `oriented_bulk`와
`SlabUnit` / `slab_unit`으로 통일한다. 컬렉션은 `slab_units`다. 초기 `prim_plane`은
OrientedBulk를 뜻했고, `prim_plane_terminated`와 구 ARCAS `PrimitivePlane`은 SlabUnit을
뜻했다. 구 이름을 발견하면 파일·스키마 계보를 먼저 확인하고 두 개념을 구분한다.

원본 DB·Parquet·구조·scene 및 과거 실행 기록은 변경하지 않는다. legacy 입력은 명시적인
읽기 경계에서 현행 이름으로 정규화하고 새 출력에는 현행 이름만 사용한다. 프로젝트 폴더명과
원본 파일 경로는 이번 전환에 포함하지 않는다. 물리 좌표·cell·PBC·surface_id·termination 번호는
명칭 변경으로 바꾸지 않는다.

과거 DB 이름은 provenance를 확인할 수 있도록 아래와 같이 원문을 남긴다.

| ARCAS 용어 | 기존 DB_v4/v5에서 대응하는 이름 | 설명 |
|---|---|---|
| `Bulk` | `bulk` | 가장 기준이 되는 벌크 구조 |
| `OrientedBulk` | `prim_plane` | Miller 면 배향과 깍둑썰기 및 좌표계 canonicalization 완료 |
| `SlabUnit` | `prim_plane_terminated` | shift 적용, z PBC 해제, vacuum은 아직 없음 |
| adsorption `Slab` | `slab_adsorption` | x/y/z tiling과 vacuum 적용 |
| gamma `Slab` | `slab_gamma` | z tiling과 vacuum 적용; xy tiling 불필요 |

### 6.1 `Bulk`

기준 벌크 원자구조다.

- `bulk_id`로 식별한다.
- 메모리 시험에서는 `bulk_id=None`을 허용하지만 DB 저장과 `surface_id` 생성에는 필수다.
- primitive cell과 conventional cell을 모두 입력으로 받을 수 있어야 한다.
- 특정 `bulk_lemat.db` 형식에만 종속되어서는 안 된다.
- 입력 cell 종류와 구조 출처를 metadata에 기록한다.
- Miller index가 어떤 reciprocal basis를 기준으로 하는지 추적할 수 있어야 한다.
- 입력 Bulk는 primitive/conventional 여부와 관계없이 원본 그대로 보존한다.
- primitive/conventional 변환은 사용자가 명시적으로 호출할 때만 수행한다.
- 모든 space-group 분석은 `configs/structures/bulk.yaml`의 `symprec_A`와
  `angle_tolerance_deg`를 사용한다. 기본값은 각각 0.1 Å와 0.1°이며 설정에서 변경할 수 있다.
- 같은 두 값이 Bulk 표준화와 orientation 과정의 space-group 판정에 전달된다.
  termination 높이 병합과 surface 높이 기준은 물리적 의미가 다르므로 별도 설정을 유지한다.

초기 기준 bulk DB는 다음 파일이다.

```text
/home/users/sihyun/03_GEN/00_DB/03_lemat/bulk_lemat.db
```

이 파일은 초기 참고 데이터일 뿐이며 패키지 API는 다른 bulk source에도 동작해야 한다.

### 6.2 `OrientedBulk`

하나의 Miller index에 맞게 배향되고, 필요한 깍둑썰기와 canonicalization을 마친 주기적 bulk다.

- 하나의 `OrientedBulk`는 하나의 Miller index를 담당한다.
- Miller index는 ID 문자열에서 파싱해 복원하지 않는다.
- `miller: [h, k, l]`을 별도 structure-level metadata로 저장한다.
- 원자별 ASE `tags`는 Miller metadata를 저장하는 용도로 사용하지 않는다.
- a축은 +x 방향, b축은 xy 평면, 표면 법선은 +z 방향이 되도록 canonicalize한다.
- PBC는 `[True, True, True]` (TTT)이며 termination 선택 전의 구조다.

개념적인 ID는 다음과 같다.

```text
oriented_bulk_id = {bulk_id}_{hkl}
```

문자열 ID는 사람이 읽기 위한 표현이며, DB에는 `bulk_id`와 `miller`를 별도 필드로 저장한다.

### 6.3 `SlabUnit`

하나의 termination이 선택된 slab 생성 단위다. 한 원자층에 한정되지 않으며 여러 원자층을
포함할 수 있다. `OrientedBulk`와 달리 PBC는 `[True, True, False]` (TTF)다. 계산 목적별
두께 반복, 면내 tiling 및 추가 vacuum을 적용하기 전의 구조를 뜻한다.

- `OrientedBulk`에서 `scan` 규칙에 따라 절단 위치를 선택한다 (현재 기본 `mid_gap`).
- 절단 위치의 부모 fractional c를 `shift`로 기록한다. `mid_gap`에서는 원자 위치가 아닌
  층 사이 빈 공간의 중점이며 `mod(frac_c - shift, 1)`로 새 cell에 배치한다.
- shift 변환 후 z 방향 PBC를 끊는다.
- 아직 vacuum을 추가하지 않는다.
- 이 단계부터 하나의 surface와 1:1로 대응한다.
- 이 단계에서 `surface_id`가 부여된다.

개념적인 surface ID는 다음과 같다.

```text
surface_id = {bulk_id}_{hkl}_{token}{t_idx}
```

예:

```text
mp-103_h1k1l0_c2
```

`token`은 `configs/structures/termination.yaml`의 `surface_id_token`이며 현재 기본값은 **`c`**다.

⚠️ **`t`를 다시 쓰면 안 된다.** legacy의 `t1`/`t2`는 *"그 면에서 고른 2개 중 몇 번째"*라는 뜻으로
학습 데이터·라벨·문서에 이미 박혀 있다. 새 termination에 `t`를 붙이면 **같은 문자열이 두 뜻**을
갖는다(대원칙 [6] 용어 혼동 방지). `m`은 Miller와 헷갈려 피했다.

기존 ID 형태는 참고할 수 있지만 그대로 유지해야 하는 것은 아니다. 특히 기존 `t_idx`는 새 의미와
호환되지 않는다.

### 6.4 `Slab`

`SlabUnit`을 반복하고 vacuum을 추가한 실제 surface 계산 구조다.

#### Adsorption용 slab

- x/y 방향: 흡착종의 periodic interaction을 줄이도록 tiling
- z 방향: 목표 slab 두께가 되도록 tiling
- z 방향 vacuum 추가
- 내부/bulk 원자와 surface 원자 tag 부여

#### Gamma용 slab

- x/y 방향 tiling을 하지 않음
- z 방향으로 목표 slab 두께까지 tiling
- z 방향 vacuum 추가
- 내부/bulk 원자와 surface 원자 tag 부여
- 반복 수는 `ceil(min_thickness_A / c_z)`로 계산한다. adsorption slab과 **같은** 기준이다.
  legacy `slab_gamma_v4.db`는 `|c|`를 썼지만 실제 slab 두께는 법선 높이 `c_z`이므로
  2026-08-06에 `c_z`로 통일했다.
- 최종 c는 `(0, 0, z_spread + vacuum_A)`

초기 legacy 규칙에는 다음 값이 사용된 이력이 있다.

```text
adsorption: min |a| = 8 Å, min |b| = 8 Å
slab thickness: min 10 Å
vacuum: 15 Å
```

이 값들은 `configs/structures/slab.yaml`의 기본값으로 관리하며 src 코드에 숫자를 중복해서
하드코딩하지 않는다.

### 6.5 원자 tag와 role

현재 사용 중인 기본 의미는 다음과 같다.

```text
tag = 0: 내부 또는 bulk-like slab atom
tag = 1: surface atom
tag = 2: adsorbate atom
```

surface atom을 정하는 기존 규칙은 adslab 패키지 계보에 있다. 새 구현 시 해당 코드를 선별적으로
검토해야 하며, 이 문서만 보고 임의로 재구현하지 않는다.

기존 참고 위치:

```text
/home/users/sihyun/03_GEN/06_AdslabPackage/
```

## 7. Termination과 `t_idx`

### 7.1 원자 순위와 조밀 `t_idx`

- `t_idx`는 1부터 시작한다.
- 모든 OrientedBulk 원자에 top-down 후보 순위를 먼저 매긴다.
- 자를 위치는 `configs/structures/termination.yaml`의 `scan` 규칙이 정한다 (기본 `mid_gap`).
- 현재 `mid_gap`은 법선 높이 간격이 `scan_tolerance_A.mid_gap=0.01 Å`보다 큰 틈의
  중점을 선택한다. 주기 경계를 넘는 틈도 검사한다.
- `layer_top`은 legacy 재현용이며 `scan_tolerance_A.layer_top=0.2 Å`를 사용한다.
- 구조가 같은 절단을 묶은 뒤, 남은 것에 **자른 위치 오름차순으로 1..n 조밀한 `t_idx`**를 붙인다.
- 절단 뒤 최상층 원자군의 원자 rank는 `candidate_group_ranks`에 남는다.
  `height_tolerance_A=0.2 Å`는 이 원자군/audit 분류에 쓰이며 `mid_gap` 절단 간격과 구분한다.
- 절단 위치의 부모 fractional c를 `[0,1)` 범위의 `shift`로 기록한다.

> **왜 희소에서 조밀로 바꿨나 (2026-08-08)**
>
> 예전 `t_idx`는 "대표 원자의 candidate rank"라 `[3,4]`가 합쳐지면 `t3` 다음이 `t5`인 희소
> 번호였다. 그 번호는 **원자층 위에서 자른다**는 전제에서만 뜻이 있다. 채택한 `mid_gap` scan은
> 절단면이 원자 위가 아니라 **층 사이 빈 공간**이라 가리킬 대표 원자가 없다. 그래서 저장된
> termination을 세는 조밀 번호로 바꿨고, `termination_ordinal`은 같은 값이 되었다.

원자 후보의 결정론적 정렬은 다음과 같다.

```text
1. surface-normal Cartesian height: 내림차순
2. wrapped fractional a: 오름차순
3. wrapped fractional b: 오름차순
4. atomic number: 오름차순
```

scan 규칙과 별개로, 서로 다른 shift가 translational symmetry 때문에 같은 SlabUnit을
만들 수 있으므로 생성 결과 exact-equivalence 검사를 수행한다. 생략된 후보와 이유는 audit
metadata에 남긴다.

### 7.2 fractional c의 0/1 경계

```text
shift metadata: [0, 1)
SlabUnit 좌표: wrap=False
PBC: [True, True, False]
천장: z = c_z
top_gap = c_z - max(z)
0 ≤ top_gap ≤ max_top_gap_fraction × c_z (수치 tolerance 포함)
```

현재 `mid_gap` 절단에서는 최상단 원자가 정확히 `frac_c=1`에 있을 필요가 없다.
`assert_canonical_slab_unit`과 `configs/structures/structure_validation.yaml`이 검증을 소유하며
`max_top_gap_fraction` 기본값은 기존과 같은 **0.5**다. 과거 atom-at-top 계보의
`frac_c=1` 및 bottom `frac_c=0` 설명을 현행 전체 구조의 필수 조건으로 적용하지 않는다.

### 7.3 수치 tolerance의 역할

절단 규칙별 `scan_tolerance_A`와 최상층 원자군/audit용 `height_tolerance_A`를 구분한다.
그 밖에 다음 검증에는 훨씬 작은 수치 tolerance가 따로 필요하다.

- 좌표계 회전 전후의 구조 비교
- 전진/역변환 round-trip 검증
- 부동소수점 직렬화 후 구조 비교
- cell과 Cartesian position validation

이 수치 tolerance는 candidate를 병합하는 규칙과 혼동하지 않는다.

## 8. 구조 객체의 공통 책임

`Bulk`, `OrientedBulk`, `SlabUnit`, `Slab`은 각각 명시적인 객체를 가져야 한다.
구현 방식이 ASE `Atoms` 상속인지 composition인지는 아직 최종 확정하지 않았지만, 각 객체는 최소한
다음 기능을 제공해야 한다.

- 내부 원자구조 접근
- 자신의 구조 ID와 타입 접근
- 부모 ID와 root `bulk_id` 접근
- metadata 접근
- `validate()`
- 안전한 복사
- ASE `Atoms`로 변환
- VASP 파일로 저장
- provenance 조회
- 부모 구조 회수

모든 구조 객체는 로컬 데스크톱에서 VESTA로 확인할 수 있도록 `.vasp` 출력 기능을 제공해야 한다.

## 9. 역변환의 의미

ARCAS에서 기본 역변환은 relaxed 구조만 보고 부모를 기하학적으로 추측하는 것이 아니다.

```text
Slab → SlabUnit → OrientedBulk → Bulk
```

이 방향은 생성 당시 기록한 provenance를 따라 원본 부모 구조를 정확히 회수하는 것을 의미한다.

필요한 정보의 예:

- `structure_id`
- `parent_structure_id`
- `root_bulk_id`
- 변환 종류와 version
- Miller index
- shift와 source candidate atom
- repeat 정보
- vacuum
- coordinate transformation
- 부모와 자식의 atom mapping

relaxation 또는 reconstruction 이후의 slab 좌표로 원래 bulk를 추론하는 기능은 기본 목표가 아니다.

## 10. 저장 데이터의 논리적 구분

구조와 계산 결과를 한 레코드에 계속 덧붙이지 않는다. 다음 논리 객체를 분리한다.

### `Structure`

- 원자 번호, 좌표, cell, PBC
- atom role/tag
- 구조 타입
- 부모 구조와 변환 provenance

### `Calculation`

- 무엇을 계산할 것인지 정의한 명세
- input structure
- workflow/task
- method와 protocol
- adsorbate/site/mobility 설정

### `Run`

- 한 calculation을 실제로 실행한 한 번의 시도
- 성공, 실패, 중단, 재시작 상태
- scheduler/job/environment 정보
- checkpoint와 raw output

### `Trajectory`

- run별 frame
- frame energy, force, cell
- 움직이는 원자와 고정 원자 정보
- initial/final structure 연결

### `Property`

- adsorption energy
- gamma
- Wulff 결과
- anomaly
- 입력 calculation/run ID와 계산식 provenance

## 11. `calculation_id`, `run_id`, `campaign_id`

사용자는 opaque UUID나 hash만 보고는 계산 내용을 알 수 없는 ID를 원하지 않는다. 따라서 ID는
정해진 규칙에 따라 사람이 읽을 수 있는 형태로 만든다. 정확한 약어 목록은 아직 확정 전이지만
현재 방향은 다음과 같다.

### 11.1 `calculation_id`

```text
{structure_id}__{task}__{case}__{method}__{protocol}
```

예:

```text
mp-103_h1k1l0_t2__adsrelax__OH-s05__oc20-d3__adsfree-v1
mp-103_h1k1l0_t2__gamma__clean__oc20__static-v1
mp-103__bulkrelax__clean__pbe__allfree-v1
```

각 필드의 의미:

| 필드 | 예 | 설명 |
|---|---|---|
| `structure_id` | `mp-103_h1k1l0_t2` | 계산 입력 구조 |
| `task` | `adsrelax` | 수행하는 작업 |
| `case` | `OH-s05` | adsorbate/site 또는 계산 대상 |
| `method` | `oc20-d3` | 사용자가 선택한 functional/method preset |
| `protocol` | `adsfree-v1` | mobility, optimizer, convergence 설정 묶음 |

ID 문자열에서만 정보를 복원하지 않는다. DB에는 각 필드를 별도 컬럼으로 저장한다.

### 11.2 protocol version

`protocol`은 긴 계산 설정을 짧은 읽기 쉬운 ID로 나타낸다.

예:

```yaml
# configs/workflows/adsfree-v1.yaml
mobility: adsorbate_only
optimizer: FIRE
fmax_eV_A: 0.05
max_steps: 500
```

결과가 생성된 `v1` 설정은 나중에 조용히 수정하지 않는다. 설정이 달라지면 `v2`를 만든다.

### 11.3 `run_id`

동일 calculation의 실행 시도 번호를 붙인다.

```text
{calculation_id}__r01
{calculation_id}__r02
```

예:

```text
mp-103_h1k1l0_t2__adsrelax__OH-s05__oc20-d3__adsfree-v1__r01
```

`r01` 실패 후 같은 calculation을 재실행하면 `r02`가 된다. worker가 독립적으로 번호를 만들지
않고, campaign manifest를 생성할 때 중앙 registry가 실행 전에 번호를 할당해야 충돌을 방지할 수
있다.

### 11.4 `campaign_id`

대규모 계산 묶음을 식별한다. 사람이 알아볼 수 있는 이름과 내부 ID를 분리할 수 있다.

예:

```text
campaign_name: lemat-rpbed3-adsorption-v1
```

정확한 `campaign_id` 형식은 아직 최종 확정되지 않았다.

## 12. Calculation method와 adsorbate reference

사용자는 `method_id` 하나를 선택하고, `CalculationMethodRegistry`가 이에 묶인 모델, modal, D3 조건과
adsorbate reference set을 조회한다. 현재 method는 `oc20`, `oc20-d3`, `mpa` 세 개를 등록한다. `mpa`는 hull reference가 PBE(+U)
DFT이므로 PBE를 학습한 `mpa` modal을 쓰며, 흡착에 쓰지 않으므로 adsorbate reference set이 없다. 실제
calculator와 세 기본 실행기는 `arcas.calculations` 및 `arcas.calculations`에 구현되어 있다.

```text
oc20     → SevenNet omni, OC20 modal, D3 없음      (RPBE, 흡착/gamma)
oc20-d3  → SevenNet omni, OC20 modal, D3(BJ)        (RPBE, 흡착 production)
mpa      → SevenNet omni, mpa  modal, D3 없음       (PBE, bulk energy-above-hull 전용)
```

실제 registry는 `configs/methods/calculation_methods.yaml`에 있다. Python에서는 실행 시작 시 한 번
읽고 같은 객체를 공유한다.

```python
from arcas.calculations import CalculationMethodRegistry

methods = CalculationMethodRegistry.from_yaml()
method = methods.get("oc20-d3")
```

`CalculationMethod`는 별도 하위 설정 클래스를 늘리지 않고 필요한 값을 평평한 필드로 보존하는
읽기 전용 객체다. 실제 calculator를 만들거나 energy를 계산하지 않는다.

DB의 Calculation/Run provenance에는 사용자가 선택한 ID뿐 아니라 실제 method 설정, method YAML의
checksum, 모델 artifact 정보, reference set ID와 lookup checksum을 함께 기록해야 한다. Registry가
나중에 바뀌어도 과거 계산 조건을 잃지 않기 위해서다.

### CalculationMethod와 adsorbate reference set의 결합 — 확정

Adsorbate reference set은 adsorption 구조 생성이나 workflow의 독립 입력으로 두지 않는다.
`CalculationMethod`가 호환되는 `adsorbate_reference_set_id`를 가진다.

```text
get(rpbe)     → OC20 + D3 없음 + oc20_no_d3_atom_refs_v1
get(rpbe-d3)  → OC20 + D3(BJ)  + rpbe_d3bj_rhe_refs_v1
```

구조 계층에는 method와 reference set을 기록하지 않는다. 같은 `AdsorbateSlab`을 여러 method로 계산할
수 있기 때문이다. 이 정보는 실제 계산을 등록하는 Calculation/Run 계층에서만 기록한다.

D3 사용 여부에 따라 기준 에너지가 달라지고, 잘못된 set을 사용하면 그 차이가 그대로 `E_ads`
오차가 된다.

| adsorbate | D3 reference (eV) | no-D3 reference (eV) | no-D3 사용 시 E_ads 오차 |
|---|---:|---:|---:|
| H | -3.50103 | -3.477 | +0.02403 eV |
| O | -7.21679 | -7.204 | +0.01279 eV |
| OH | -10.71782 | -10.681 | +0.03682 eV |
| OOH | -17.93461 | -17.885 | +0.04961 eV |

실제 값은 `assets/lookups/adsorbate_reference_energies.yaml`의 versioned reference set에만 저장한다.
SMILES나 reaction string이 아니라 실제 `Adsorbate.atoms`의 원소 조성을 읽어 합산한다. 이 방식은
`oc20-d3`에도 그대로 적용되며 H/O/OH/OOH 값이 위 표와 일치한다.

현재 D3 set에는 H/O만 확정되어 있으므로 C/N을 포함한 adsorbate에는 값을 추정하지 않고 오류를
발생시킨다. 계산/campaign YAML에서 숫자 `E_ref` 하나를 직접 덮어쓰는 입력도 제공하지 않는다.
새 값이 필요하면 출처를 명시한 새 versioned reference set을 추가한다. 자세한 사용법은
`docs/architecture/CALCULATION_METHODS_AND_REFERENCES.md`에 있다.

## 13. Relaxation과 mobility

현재 프로젝트에서 사용한 조건은 다음과 같았다.

```text
adsorption energy: relaxation O, adsorbate atoms만 이동, SevenNet OC20 + D3
gamma:             relaxation X, SevenNet OC20
Wulff:             relaxation X, SevenNet OC20
```

이 조건은 영구 고정값이 아니다. config와 calculation metadata로 변경 가능해야 한다.

`surface_reconstruction: on/off`만 저장하면 실제 이동 원자가 모호할 수 있으므로 내부적으로는 mobility
policy와 실제 move mask를 함께 기록한다.

가능한 mobility 개념:

```text
none
adsorbate_only
surface_only
surface_and_adsorbate
all
custom
```

사용자 UI에서 surface reconstruction on/off를 제공할 수 있지만 DB에는 실제 선택된 원자 mask를
권위 정보로 남긴다.

## 14. Adsorption energy

기본 계산식은 다음과 같다.

```text
E_ads = E_adslab - E_slab - E_adsorbate
```

global minimum을 찾기 위해 하나의 surface와 adsorbate에 대해 여러 site configuration을 계산할 수
있다. 각 site는 별도의 calculation으로 식별되어야 하며, 최종 best adsorption energy는 여러
calculation 결과로부터 유도된 property다.

비교되는 세 에너지는 호환 가능한 method/protocol provenance를 가져야 한다.
`E_adsorbate`는 사용자가 별도로 고른 lookup이 아니라 `CalculationMethod`에 연결된
`adsorbate_reference_set_id`에서 계산한다. Repository가 요구하는 원소 reference를 제공하지 않으면
다른 값으로 대체하지 않고 오류로 중단한다.

## 15. Trajectory 설계 원칙

기존 campaign에서는 slab 전체가 고정되고 adsorbate만 움직였기 때문에 다음 분리가 효율적이었다.

```text
static_structure.parquet
traj_<adsorbate>.parquet
```

하지만 향후 surface atom도 움직일 수 있다. 따라서 새 schema는 모든 workflow에서 static atom 집합이
같다고 가정하면 안 된다.

최소 관계는 다음과 같다.

```text
structure_id
  └── calculation_id
        └── run_id
              ├── initial_structure_id
              ├── mobility mask
              ├── trajectory frames
              └── final_structure_id
```

trajectory의 최종 저장은 단일 초대형 파일보다 partitioned Parquet dataset을 기본으로 고려한다.
단일 파일이 필요한 소비자를 위한 export 기능은 별도로 제공할 수 있다.

실패한 configuration도 삭제하지 않고 `status`, `failure_reason`, `n_frames=0` 등의 명시적인 상태로
보존한다.

## 16. 기존 DB_v5와 새 책임의 대응

참고할 기존 기준선:

```text
/home/users/sihyun/03_GEN/17_DB_reconsturction/07_DB_v5/
```

| 기존 위치 | 새 ARCAS 책임 |
|---|---|
| `01_structure` | `arcas.structures` + `arcas.storage.structure_repository` |
| `02_property` | `arcas.storage.property_repository` + `arcas.properties` |
| `03_trajectory` | `arcas.storage.trajectories` |
| `04_etc/gamma_all.parquet` | surface-energy property dataset |
| `04_etc/bulk_wulff.parquet` | Wulff analysis result |
| `04_etc/surface_id_map.parquet` | provenance/migration mapping |
| 각 폴더의 변환·복구 코드 | `storage/migrations` 또는 폐기 |
| log, lock, scratch, row-map | 외부 data root의 campaign/work/tmp 영역 |

현재 DB_v5의 중요한 참고 파일:

```text
07_DB_v5/01_structure/structure_metadata.parquet
07_DB_v5/01_structure/prim_plane_v4.db
07_DB_v5/01_structure/prim_plane_terminated_v4.db
07_DB_v5/01_structure/slab_adsorption_v5.db
07_DB_v5/01_structure/slab_adsorption_v6.db
07_DB_v5/01_structure/slab_gamma_v4.db

07_DB_v5/02_property/property_stability.parquet
07_DB_v5/02_property/property_adsorption.parquet

07_DB_v5/03_trajectory/static_structure.parquet
07_DB_v5/03_trajectory/traj_H.parquet
07_DB_v5/03_trajectory/traj_OH.parquet

07_DB_v5/04_etc/gamma_all.parquet
07_DB_v5/04_etc/bulk_wulff.parquet
07_DB_v5/04_etc/surface_id_map.parquet
```

기존 DB는 구조 `.db`와 metadata/property/trajectory Parquet이 함께 사용된다. 새 storage API는 특정
backend를 사용자 코드에 노출하지 않도록 설계한다.

## 17. Resource와 대용량 artifact

다음 파일은 성격이 서로 다르므로 모두 `assets`라는 한 폴더에 섞지 않는다.

| 자료 | 권장 취급 |
|---|---|
| 작은 기본 YAML/JSON | 코드 저장소의 `resources` 또는 `configs` |
| `bulk_lemat.db` | 외부 data root의 reference database |
| MLIP `.pth` | 외부 data root의 model artifact/cache |
| 큰 calibration DB | 외부 data root의 reference/calibration dataset |
| 계산 결과 Parquet | 외부 data root의 datasets |
| log/checkpoint/scratch | 외부 data root의 campaign/work/tmp |

Git에는 큰 모델 자체 대신 manifest를 둘 수 있다.

```yaml
name: sevennet-oc20
version: ...
sha256: ...
path_or_uri: ...
compatible_sevennet: ...
```

pickle은 Python/library version에 민감하고 신뢰하지 않는 입력에서 보안 문제가 있으므로, 작은
adsorbate 정의는 가능하면 YAML/JSON/extxyz 같은 명시적이고 이식 가능한 형식을 우선 검토한다.

## 18. 테스트 전략

구조 로직은 평균적인 샘플 몇 개만 확인해서는 안 된다. 최소한 다음 테스트 층을 둔다.

### Unit test

- ID 생성과 검증
- Miller metadata
- 좌표계 canonicalization
- repeat/vacuum 계산
- atom tag/mobility mask

### Regression test

- 대표 bulk → oriented bulk
- 대표 oriented bulk → 모든 termination
- slab unit → adsorption/gamma slab
- VASP write/read
- parent structure recovery
- legacy fixture와 좌표/셀 비교

### Integration test

- 구조 생성 → DB 저장 → 조회
- calculation 생성 → run 등록 → result 저장
- trajectory 저장 → full structure 복원
- method registry 조회 → adsorbate reference 호환성 검증 → calculator 생성

### Validation gate

- ID와 metadata 1:1
- 부모/자식 계보 누락 없음
- atom mapping 보존
- PBC와 cell 불변조건
- 전진/회수 round-trip
- duplicate structure 정책
- schema version 호환성

## 19. 현재 확정 사항과 미결 사항

### 확정된 사항

- 코드 저장소와 대용량 외부 data root를 분리한다.
- `src/arcas` package layout을 사용한다.
- `utils`, `etc` 같은 포괄 디렉터리를 만들지 않는다.
- `Bulk → OrientedBulk → SlabUnit → Slab` 계보를 사용한다.
- `SlabUnit`부터 `surface_id`가 존재한다.
- primitive/conventional bulk 입력을 모두 지원한다.
- Miller index는 ID 문자열 파싱에 의존하지 않고 별도 metadata로 저장한다.
- Miller index는 최대공약수(GCD)로 나누어 가장 간단한 정수비로 정규화한다.
- `t_idx`는 1부터 시작한다.
- 모든 원자에 top-down candidate rank를 매기고, 현재 기본 `mid_gap`은 0.01 Å보다 넓은
  층간 틈의 중점에서 절단한다. 0.2 Å 원자군/audit tolerance 및 legacy `layer_top` 규칙과 구분한다.
- `t_idx`는 저장된 termination의 조밀한 순번 1..n이다 (자른 위치 오름차순, 2026-08-08 확정).
- `surface_id`의 termination 접두어는 `surface_id_token`이며 기본값은 `c`다 (legacy `t`와 구분).
- tie-breaker는 height 내림차순, wrapped frac a/b 오름차순, atomic number 오름차순이다.
- shift는 부모 OrientedBulk의 절단 위치 fractional c다. 현재 `mid_gap`에서는 층간 중점이다.
- shift metadata는 `[0,1)`이며 SlabUnit은 `wrap=False`를 사용한다. 최상단 원자는
  천장 `z=c_z` 이하에 있고 `top_gap/c_z ≤ max_top_gap_fraction`이어야 한다
  (현재 설정 0.5; `mid_gap` 허용). 정확한 천장 접촉은 필수 조건이 아니다.
- space-group 판정의 길이/각도 tolerance 기본값은 각각 0.1 Å/0.1°이며 config에서 변경한다.
- SlabUnit과 Slab은 purpose별로 1:1 대응한다. 즉 하나의 SlabUnit에는 adsorption
  Slab 하나와 gamma Slab 하나가 대응하며 `(surface_id, purpose)`가 unique하다.
- adsorption과 gamma의 z repeat는 모두 법선 높이 `c_z` 기준이며 최종 c는 순수 +z 벡터다.
  legacy gamma의 `|c|` 기준은 2026-08-06에 폐기했다.
- electrocatalysis 보정값의 출처 표기는 임의 문헌명이 아닌 `user_provided`다.
- `G_ads = E_ads + G_corr`를 적용하고, OER은 표준 4전자 associative 경로를 사용한다. ORR은
  별도 부호 공식을 복제하지 않고 같은 OER 경로를 정확히 역변환한다.
- 현재 ARCAS electrocatalysis API는 H/O/OH/OOH 네 흡착에너지를 모두 요구하고,
  HER/OER/ORR × solv/nonsolv 여섯 결과와 한 장의 3×2 그림을 만든다.
- free-energy diagram은 상태를 수평 실선으로, 일반 연결을 점선으로 표시한다. OER/ORR
  평형전위의 PDS만 빨간 반응 방향 화살표로 강조하고 limiting potential은 `$U_{\mathrm{L}}$`로
  표기한다.
- electrocatalysis 결과 파일은 기존 파일을 덮어쓰지 않는다.
- surface tagging은 최종 Slab의 최상단 Cartesian z에서 2.5 Å 이내인 원자를 선택한다.
- adsorption/gamma Slab 모두 top만 tag=1로 표시하고 원자 수 clamp를 적용하지 않는다.
- tag는 구조의 원자 역할이고 mobility/selective dynamics는 simulation run의 설정이다.
- Slab 길이와 vacuum의 기본값은 `configs/structures/slab.yaml`에서 읽는다.
- 반복 사용하는 DB, 모델과 lookup은 프로젝트의 `assets/`에 두고 checksum은
  `resources/artifacts.yaml`에 기록한다.
- 역변환의 기본 의미는 provenance를 이용한 원본 부모 구조 회수다.
- 모든 구조 객체는 VASP 출력 기능을 가져야 한다.
- 내부 원자 순서는 lineage를 위해 보존하고, VASP 출력 복사본만 원소별로 안정 정렬한다.
- 원자 identity 필드는 `atom_uid`, 현재 배열 위치는 `atom_index`로 구분한다.
- simulation 방법과 relaxation 조건은 config로 변경 가능해야 한다.
- `CalculationMethodRegistry`가 `oc20`, `oc20-d3`를 실제 SevenNet modal/dispersion 및 호환
  adsorbate reference set에 연결한다.
- calculation/run ID는 사람이 작업 내용을 알 수 있는 규칙 기반 문자열을 사용한다.
- simulation을 구현하기 전에 산출물 계층을 먼저 설계한다.

### 구현 전 확인이 필요한 사항

1. symmetry-distinct Miller 자동 열거 API
2. input Bulk site와 conventional working Bulk site 사이의 엄밀한 atom mapping
3. structure DB의 최종 backend와 schema
4. trajectory Parquet partition 기준과 목표 shard 크기
5. `campaign` 명칭과 외부 data root의 상세 산출물 계층
6. `campaign_id` 형식
7. calculation ID에서 사용할 task/case/method/protocol 약어 표
8. 전체 LeMAT 생산 전 확대할 OrientedBulk regression fixture 범위
9. Slab 길이 기본값 변경 시 config version을 올리는 정확한 규칙

## 20. 새 AI가 작업을 시작할 때의 체크리스트

1. 이 문서를 처음부터 끝까지 읽는다.
2. 사용자의 최신 요청이 설계 논의인지 구현 승인인지 구분한다.
3. `미결 사항`과 충돌하는 구현을 임의로 시작하지 않는다.
4. 관련 legacy 파일만 선별적으로 읽는다.
5. 선택 가능한 코드 계보가 둘 이상이면 차이와 근거를 먼저 보고한다.
6. 대용량 DB를 수정하거나 재생성하기 전에 범위와 출력 위치를 확인한다.
7. 핵심 물리 규칙을 script에 직접 넣지 않고 package API에 둔다.
8. 새 ID를 만들 때 문자열 파싱을 데이터의 권위로 사용하지 않는다.
9. calculation과 run, raw result와 derived property를 구분한다.
10. 구현 후 unit/regression/integration test를 위험도에 맞게 수행한다.

---

이 문서는 설계 합의가 진행될 때마다 함께 갱신한다. 기존 기록과 최신 사용자 결정이 충돌하면 최신
사용자 결정을 우선하며, 변경 이유를 `docs/decisions/`에 남긴다.

흡착 구조의 legacy 호환성, anomaly 4종, PBC, 배치 높이와 SOAP 중복 제거에 관한 최신
감사 결과는 [`decisions/ADSORPTION_LEGACY_COMPATIBILITY.md`](decisions/ADSORPTION_LEGACY_COMPATIBILITY.md)에 정리되어 있다.


## 2026-10-27: native VASP NEB 확장

Tower의 static 계약과 SevenNet NEB의 전자상태 제한은 유지한다. 같은 원자 집합의 IS/FS를
native VASP band로 넘기는 경로는 [TOWER_VASP_NEB.md](architecture/TOWER_VASP_NEB.md)를 기준으로 한다.
ordinary 경로 최대 높이와 CI로 검증한 활성화장벽은 서로 다른 결과이며 실패/미계산을 0으로 채우지 않는다.

공통 기하는 `calculations.neb.validation.prepare_band`, IDPP는
`calculations.neb.execution.relax_idpp`가 소유한다. 두 함수는 물리 calculator를 요구하지 않는다.
SevenNet 기존 `prepare_neb_inputs`에는 charge/spin/potential 지원 제한이 남아 있다.
반응 정체성은 `adsorption.anomalies.check_reaction`, 장벽 산술은 기존
`properties.reaction_path.analyze_reaction_path`, 출력은 중립
`workflows.reaction_path_report` 한 곳이 담당한다. native 결과를 ASE optimizer exact checkpoint로
가장하지 않고 좌표 warm restart와 누적 단계 예산을 명시한다.
