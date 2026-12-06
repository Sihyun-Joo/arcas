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
├── plots/          그림 스타일 (arcas.plots)
└── campaigns/      campaign 별 고정 설정
```

그림 스타일 — `plots/`

- `sheet.yaml`: 모든 그림이 공유하는 sheet 스타일. 글꼴(Arial)과 역할별 글씨 크기, 89/180 mm 너비,
  닫힌 축의 선 두께, 색약 친화 팔레트, ○ marker, 저장 형식(png 600 dpi, pdf, svg). 값은 MANUAL Plot
  원칙과 plot-sheet skill `style.yaml`에 맞췄다. 일회성 변경은 복사한 YAML을 `SheetConfig.from_yaml()`에 넘긴다.
- `electrocatalysis.yaml`: free-energy diagram(행 높이, plateau 폭, U = 0 / U_eq 선 색, PDS 화살표,
  η 표기와 위치)과 volcano(점·한계선 색, 이름 표시) 스타일.
- `reaction_path.yaml`: NEB 경로·수렴·반응 에너지 도식 스타일(경로·최고점 색, TS 포물선 표본 수 등).
- `render.yaml`: 원자구조 렌더링. 기본 mode(light | webgl), 역할별 시점(slab·slab_unit 16°/b-edge/yaw 5°,
  top 90°, bulk 35.26°/45°), 표시 반지름 0.8 Å, 결합 0.1 Å, VESTA 색, cell 색, webgl Python 경로.
  cell 굵기는 light `cell_line_width`(pt), webgl `cell_radius_A`(Å 원기둥, null이면 1 px 선)로 따로 정한다.
  결합 표시(`show_bonds`, 두 mode 공통), webgl의 cell 밖 결합 원자(`show_outside_atoms`), 경계 원자 복제
  (`show_boundary_atoms`, 판정 `boundary_atom_tolerance` 1e-3 분율, 표면 역할은 a·b, bulk 역할은 a·b·c).
- `electronic_structure.yaml`: DOS(에너지 창, 총 DOS 색, spin-down 음수 표시), band structure, 위아래로 쌓은
  pDOS(`dos_stack`: 패널 높이, 패널 사이 간격, 패널별 y 범위, 제목·범례 위치) 스타일.
- `charge.yaml`: Bader 색 지도, Δρ(z) 그래프, Δρ 등치면 값·색(노랑 증가 / 청록 감소).
- `wulff.yaml`: Wulff 입자 그림. 시점(결정 방향 [uvw] 또는 elevation·azimuth, 위쪽 방향, roll), 원근
  (orthographic | perspective, 카메라 거리), Blinn–Phong 조명, 바닥 그림자(켜기, 진하기, 번짐, 바닥 간격),
  면 색(Miller family별 또는 γ 색 지도), 모서리, 범례, 면 이름 표시.

구조 설정 — `structures/`

- `bulk.yaml`: Bulk validation, ID 경계와 공통 space-group 길이/각도 tolerance
- `orientation.yaml`: Miller 정규화와 `inplane` 최소단위 reduction
- `slab.yaml`: adsorption/gamma Slab의 최소 길이와 vacuum
- `surface_tagging.yaml`: 공통 tagging 알고리즘과 adsorption/gamma별 독립적인
  `enabled`, `tag_top`, `tag_bottom` 규칙
- `termination.yaml`: scan 규칙(`mid_gap`), 규칙별 tolerance, 최상층 원자군 audit와 `surface_id_token`
- `equivalence.yaml`: 구조 동등성 판정 tolerance와 면내 정수 변환 탐색 범위
- `structure_validation.yaml`: SlabUnit의 PBC·정준 좌표계와 천장 여유 상한 (`max_top_gap_fraction`) 등 불변조건
- `identity.yaml`: 구조 ID 생성 규칙
- `flake.yaml`: flake 자르기. 주기 slice를 찾는 순수 병진 허용오차, 모양 경계 여유, 결합 판정 배율,
  화학식 단위 거리 상한, 상자 여유, slice별 중심 맞춤
- `particle.yaml`: 입자 자르기. 대칭 동등면 허용오차, 원자면 틈 판정, 면 위치를 원자면 틈에 맞출지
- `assembly.yaml`: add_on 조립. 기본 원자 간 간격, 계면 원자 판정 폭, 면내 image 간격, vacuum,
  slab_on_slab 변형·면적·추가 회전 한도, 기판 회전 대칭 허용오차

흡착 구조 생성 설정 — `adsorption/`

- `sites.yaml`: random Delaunay oversampling, cell 경계 및 pymatgen 좌표 대조 tolerance
- `placement.yaml`: covalent-radius 사이 간격, heuristic tilt, fsolve 수치 옵션,
  흡착 후 최소 잔여 vacuum
- `sampling.yaml`: random site 수, site당 augmentation 수, SOAP dedup 설정
- `anomalies.yaml`: anomaly code 1–4의 판정 문턱값
- `adsorption_validation.yaml`: 배치 후 거리·periodic-image 및 저장 전 exact rebuild 검사

계산 방법 — `methods/`

- `calculation_methods.yaml`: 사용자가 고르는 `oc20`, `oc20-d3`, `mpa`와 각 방법에 묶인
  모델, modal, D3 조건, adsorbate reference set.
  ⚠️ `mpa`의 `modal: mpa`는 hull reference가 PBE(+U) DFT이기 때문이며 바꾸면 EAH가 틀린다.

계산 실행 설정 — `calculations/`

- `calculations/execution.yaml`: 장비/FlashTP, OOM retry, 세 task protocol, BFGS 수렴값과
  trajectory 저장 간격

물성 판정 문턱값 — `properties/`

- `properties/gamma_wulff.yaml`: γ 변환 상수, Wulff 동률·on-wulff 허용오차(각 1e-4),
  R-trigonal 변환, bulk 안정성 문턱값(`stable` 1e-6 / `metastable` 0.1 eV/atom)
- `properties/electrocatalysis.yaml` (`schema_version: 4`): 흡착에너지에서 HER/OER/ORR
  열역학적 과전압과 volcano 한계선을 계산할 때 쓰는 물리 설정. 그림 스타일은 `plots/electrocatalysis.yaml`
  (2026-11-21). 배포된 schema 3 snapshot도 읽고, 그 `diagram` 절은 쓰지 않는다.
- `properties/electronic_structure.yaml`: band gap 판정 허용오차와 band center 적분 구간

`electrocatalysis.yaml`의 책임은 다음과 같습니다.

- 보정값 출처: 현재 `correction_source: user_provided`
- `G_ads = E_ads + G_corr`에 쓰는 H/O/OH/OOH 보정값
  - solv: `{H: 0.24, O: 0.07, OH: -0.15, OOH: 0.19}` eV
  - nonsolv: `{H: 0.24, O: 0.07, OH: 0.35, OOH: 0.44}` eV
- 평형전위: HER 0 V, OER/ORR 1.23 V
- 네 OER 단계 자유에너지 합을 확인하는 수치 허용오차
- volcano 한계선용 scaling relation ΔG_OOH − ΔG_OH = 3.2 eV와 그 출처

이 YAML은 흡착에너지 자체나 calculation method를 고르지 않습니다. 현재 ARCAS
`run_electrocatalysis()`는 같은 method와 같은 adsorbate reference set에서 얻은 `H`, `O`, `OH`,
`OOH` 네 흡착에너지를 모두 입력받습니다.

Python에서는 실행 시작 시 `AdsorptionConfig.from_yaml()`을 한 번 호출한 뒤
`config.sites`, `config.placement`, `config.sampling`, `config.validation`을 각 계층에서 공유하는
방식을 권장합니다. 이렇게 하면 site마다 YAML을 다시 읽지 않고, 한 실행 안에서 모든 구조가 같은
읽기 전용 설정을 사용합니다.

계산 단계에서도 같은 원칙으로 `CalculationMethodRegistry.from_yaml()`을 실행 시작 시 한 번만
호출합니다. 이후 `registry.get("oc20-d3")`처럼 짧은 method ID로 읽기 전용
`CalculationMethod`를 조회합니다. 사용자는 reference set을 별도로 고르지 않습니다.

실제 계산에서는 `CalculationConfig.from_yaml()`도 시작 시 한 번만 호출하여 세 실행기에 공유합니다.

electrocatalysis를 반복 실행할 때도 `ElectrocatalysisConfig.from_yaml()`을 시작 시 한 번만 호출하여
같은 immutable 설정을 모든 surface에 전달합니다. `run_electrocatalysis(config=None)`은 독립적인
소규모 호출을 위한 편의 경로이며, 대량 실행에서는 YAML을 surface마다 다시 읽지 않습니다.

기본적으로 ARCAS는 저장소 루트의 `configs/`를 읽습니다. 다른 설정 디렉터리를 사용하려면
환경변수 `ARCAS_CONFIG_ROOT`에 그 경로를 지정할 수 있습니다.

NEB 설정

- `calculations/neb.yaml`: 총 image 수, endpoint force 기준, mapping/PBC 검증 허용오차,
  IDPP/ordinary/CI MDMin 단계, 재평가 허용오차, trajectory/checkpoint 주기를 정의합니다.
- `trajectory_interval_steps: 1`이 기본입니다. 간격을 늘려도 초기·단계 종료·최종 band는 보존합니다.
- `properties/reaction_path.yaml` (`schema_version: 2`): path maximum 동률 판정과 그림 저장 여부·형식
  (png/pdf/svg). 그림 스타일은 `plots/reaction_path.yaml`이다. 배포된 schema 1 snapshot과 과거
  NEB manifest의 스타일 key는 읽고 버린다.

사용 예제와 출력·재시작 계약: [NEB](../docs/architecture/NEB.md).


Native VASP band 확장 — `calculations/vasp/`, `workflows/tower_vasp/`

- native NEB 전자구조 protocol, campaign 단계 정책, 누리온 runtime을 별도 YAML로 구분한다.
- campaign에서 total image 수, ordinary/CI 사용 여부, 각 stage fmax·반복 예산을 고른다.
  VASP의 IMAGES는 양 endpoint를 제외한 수이며 총 이미지 수와 혼용하지 않는다.
- 공통 IDPP/기하와 그림은 `calculations/neb.yaml`, `properties/reaction_path.yaml`의
  유효 설정값을 명시 전달해 재사용한다. `adsorption/anomalies.yaml`의 판정은 별도 소유다.
- 반응 policy YAML은 `allowed_breaks`, `allowed_forms`, `required_bonds`, `forbidden_bonds`,
  `fragments`의 문자열 UID 배열을 사용한다. 정책에 물리 문턱을 숨기지 않는다.
- 자세한 예제와 native task/재시작 계약은
  [TOWER_VASP_NEB.md](../docs/architecture/TOWER_VASP_NEB.md)를 본다.


2026-10-29 승인 기본 수치

| 단계 | YAML 소유 파일 | fmax (eV/Å) | 최대 스텝 |
|---|---|---:|---:|
| SevenNet endpoint relaxation | `calculations/execution.yaml` | 0.03 | 500 |
| SevenNet endpoint 확인 | `calculations/neb.yaml` | 0.03 | 해당 없음 |
| SevenNet ordinary NEB / CI | `calculations/neb.yaml` | 0.03 | 각각 500 |
| Native VASP endpoint relaxation / ordinary NEB / CI | `workflows/tower_vasp/neb.yaml` | 0.03 | 각각 500 |
| IDPP | 각 backend의 interpolation 설정 | 0.10 (인공 objective 잔차) | 500 |

SevenNet NEB protocol은 `fixed-cell-idpp-mdmin-cineb-v3`, BFGS relaxation protocol은
`fixed-cell-bfgs-v2`다. 이전 protocol과 결과의 수치는 보존한다. 변경된 수치 설정은 기존
checkpoint의 exact continue와 섞지 않으며, 필요하면 새 warm start 계보를 만든다.
