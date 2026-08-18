# ARCAS 설정

이 디렉터리는 사용자가 선택하거나 수정하는 YAML 설정을 저장합니다.
Python 소스 코드에는 캠페인별 숫자 상수를 직접 적지 않고, 이 디렉터리의 YAML을 읽어
typed config 객체로 변환합니다.

```text
configs/
├── structures/     구조 생성
├── adsorption/     흡착 site·배치·이상 판정
├── methods/        계산 방법 registry
├── calculations/   계산 실행 (장비·batch·수렴)
├── properties/     γ·Wulff·bulk 안정성·electrocatalysis 물성 설정
└── campaigns/      campaign 별 고정 설정
```

구조 설정 — `structures/`

- `bulk.yaml`: Bulk validation, ID 경계와 공통 space-group 길이/각도 tolerance
- `orientation.yaml`: Miller 정규화와 `inplane` 최소단위 reduction
- `slab.yaml`: adsorption/gamma Slab의 최소 길이와 vacuum
- `surface_tagging.yaml`: 공통 tagging 알고리즘과 adsorption/gamma별 독립적인
  `enabled`, `tag_top`, `tag_bottom` 규칙
- `termination.yaml`: scan 규칙(`mid_gap`), 높이 후보 병합, `surface_id_token`
- `equivalence.yaml`: 구조 동등성 판정 tolerance와 면내 정수 변환 탐색 범위
- `structure_validation.yaml`: PrimitivePlane 천장 계약 등 불변조건
- `identity.yaml`: 구조 ID 생성 규칙

흡착 구조 생성 설정 — `adsorption/`

- `sites.yaml`: random Delaunay oversampling, cell 경계 및 pymatgen 좌표 대조 tolerance
- `placement.yaml`: covalent-radius 사이 간격, heuristic tilt, fsolve 수치 옵션,
  흡착 후 최소 잔여 vacuum
- `sampling.yaml`: random site 수, site당 augmentation 수, SOAP dedup 설정
- `anomalies.yaml`: anomaly code 1–4의 판정 문턱값
- `adsorption_validation.yaml`: 배치 후 거리·periodic-image 및 저장 전 exact rebuild 검사

계산 방법 — `methods/`

- `calculation_methods.yaml`: 사용자가 고르는 `rpbe`, `rpbe-d3`, `pbe`와 각 방법에 묶인
  모델, modal, D3 조건, adsorbate reference set.
  ⚠️ `pbe`의 `modal: mpa`는 hull reference가 PBE(+U) DFT이기 때문이며 바꾸면 EAH가 틀린다.

계산 실행 설정 — `calculations/`

- `calculations/execution.yaml`: 장비/FlashTP, OOM retry, 세 task protocol, BFGS 수렴값과
  trajectory 저장 간격

물성 판정 문턱값 — `properties/`

- `properties/gamma_wulff.yaml`: γ 변환 상수, Wulff 동률·on-wulff 허용오차(각 1e-4),
  R-trigonal 변환, bulk 안정성 문턱값(`stable` 1e-6 / `metastable` 0.1 eV/atom)
- `properties/electrocatalysis.yaml` (`schema_version: 3`): 흡착에너지에서 HER/OER/ORR
  열역학적 과전압과 free-energy diagram을 만들 때 사용하는 설정

`electrocatalysis.yaml`의 책임은 다음과 같습니다.

- 보정값 출처: 현재 `correction_source: user_provided`
- `G_ads = E_ads + G_corr`에 쓰는 H/O/OH/OOH 보정값
  - solv: `{H: 0.24, O: 0.07, OH: -0.15, OOH: 0.19}` eV
  - nonsolv: `{H: 0.24, O: 0.07, OH: 0.35, OOH: 0.44}` eV
- 평형전위: HER 0 V, OER/ORR 1.23 V
- 네 OER 단계 자유에너지 합을 확인하는 수치 허용오차
- 3×2 그림의 크기, 해상도, 글꼴, 범례, plateau 폭과 설명문 여백
- 반응별 설명문 위치: HER/OER은 왼쪽 위, ORR은 왼쪽 아래
- OER/ORR 평형전위 경로의 PDS 반응 방향 화살표 색상·굵기·화살촉 크기

이 YAML은 흡착에너지 자체나 calculation method를 고르지 않습니다. 현재 ARCAS
`run_electrocatalysis()`는 같은 method와 같은 adsorbate reference set에서 얻은 `H`, `O`, `OH`,
`OOH` 네 흡착에너지를 모두 입력받습니다.

Python에서는 실행 시작 시 `AdsorptionConfig.from_yaml()`을 한 번 호출한 뒤
`config.sites`, `config.placement`, `config.sampling`, `config.validation`을 각 계층에서 공유하는
방식을 권장합니다. 이렇게 하면 site마다 YAML을 다시 읽지 않고, 한 실행 안에서 모든 구조가 같은
읽기 전용 설정을 사용합니다.

계산 단계에서도 같은 원칙으로 `CalculationMethodRegistry.from_yaml()`을 실행 시작 시 한 번만
호출합니다. 이후 `registry.get("rpbe-d3")`처럼 짧은 method ID로 읽기 전용
`CalculationMethod`를 조회합니다. 사용자는 reference set을 별도로 고르지 않습니다.

실제 계산에서는 `CalculationConfig.from_yaml()`도 시작 시 한 번만 호출하여 세 실행기에 공유합니다.

electrocatalysis를 반복 실행할 때도 `ElectrocatalysisConfig.from_yaml()`을 시작 시 한 번만 호출하여
같은 immutable 설정을 모든 surface에 전달합니다. `run_electrocatalysis(config=None)`은 독립적인
소규모 호출을 위한 편의 경로이며, 대량 실행에서는 YAML을 surface마다 다시 읽지 않습니다.

기본적으로 ARCAS는 저장소 루트의 `configs/`를 읽습니다. 다른 설정 디렉터리를 사용하려면
환경변수 `ARCAS_CONFIG_ROOT`에 그 경로를 지정할 수 있습니다.
