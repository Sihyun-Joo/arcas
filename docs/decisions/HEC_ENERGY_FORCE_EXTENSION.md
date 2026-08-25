# HEC bulk energy-force 확장 결정 기록 (2026-08-18)

> 상세 계획·근거 실측은 workspace 계획서가 정본이다:
> `/home/users/sihyun/04_HEC/11_arcas_vasp_HEC/01_docs/ARCAS_TOWER_VASP_HEC_PLAN.md`
> 이 문서는 ARCAS 저장소 안에서 그 결정들의 요약과 코드 반영 지점을 기록한다.

## 목적

HEC216 bulk 15,000개 구조의 SevenNet-0 ↔ VASP(PBE, MPtrj 정렬) energy/force parity 검증을
기존 Tower VASP(흡착 v4 production으로 실전 검증된 경로)로 수행한다. legacy
`10_tower_vasp_HEC` runner는 폐기한다.

## 결정 요약과 반영 지점

| 결정 | 내용 | 반영 |
|---|---|---|
| method 재편 | `rpbe`→`oc20`, `rpbe-d3`→`oc20-d3`, `pbe`→`mpa`, 신설 `zero`(SevenNet-0, MPtrj 학습, modal 없음) | `configs/methods/calculation_methods.yaml`, registry modal-null 갈래 |
| protocol_type | 검증 계약을 선언 데이터로 분리 ("family"는 `potcar_family`·Miller family와 충돌해 폐기) | `vasp_config.py` `_PROTOCOL_TYPE_CONTRACTS` |
| mptrj protocol | `mptrj-pbe-ispin1-static` + ISPIN=2 대조용 `mptrj-pbe-ispin2-static` (버전 접미사 없음 — 내용이 바뀌면 서술적 새 이름) | `configs/calculations/vasp/mptrj_pbe_*.yaml` |
| kpoints | (2026-08-18) 밀도 공식을 축 정책으로 승격 — 18.18 Å HEC cell → 2×2×2. **2026-08-26 철회**: protocol schema 3의 `generation_method`로 계보별 규칙 분리, MPtrj는 MPRelaxSet 규칙(Γ) — 아래 절 | `vasp_inputs._length_density_grid`, `_reciprocal_density_kpoints` |
| POTCAR | `mp_like` profile — MPRelaxSet mapping, 목록 밖 원소 bare fallback 금지 | protocol YAML `element_variants`, `require_potcar_variant_listing` |
| KPAR/NCORE | `(ranks/KPAR) % NCORE == 0`을 enabled 큐 전수에 load 시점 검증 | `TowerVaspConfig.__post_init__` |
| source.type | `adsorption_trajectory`(기존) / `structure_db`(ASE DB 전수, sampling 절 금지) | `EnergyForceValidationConfig` |
| BULK 스키마 | 입구 전용 `BULK_PREPARED_FRAME_SCHEMA` (흡착 컬럼 부재, 좌표 1벌, `source_label` 그룹) — manifest `structure_source`가 open 시 1회 선택 | `vasp_validation_repository.py` |
| pool 입구 | `db_pool.py` (traj_pool과 대칭) — **재계산 energy를 DB 저장 스칼라와 전수 대조** 후에만 저장 | `energy_force/db_pool.py` |
| 하류 분기 4곳 | validator 그룹 키·표본 선택 `group_column`·staged 상속·finalize join 매핑(중립 컬럼 `structure_ref`/`group_label`에 계보별 값, summary `structure_ref_holds`/`group_label_holds` 명시) | `preparation.py`, `validation_results.py` |
| 파일명 어휘 | trajectory→`traj`: `traj_pool.py`(구 reference_pool.py), `adsorption_traj_repository.py`. 개념어(ReferencePool 등)·클래스명 유지 | 2026-08-18 개명 |
| bundle 어휘 | `selection.datapoints_per_group` (schema 4) — 흡착 어휘가 bulk YAML에 새지 않게 | `EnergyForceVaspBundleConfig` |
| protocol 선택 | campaign snapshot 관례 `configs/vasp_protocol.yaml`(sibling 우선), energy_force `comparison.vasp_protocol_config` 선언. 옛 이름 스냅샷(v4 결과)은 either-or로 계속 검증 가능 | `resolved_vasp_protocol_path` |

## 물리 결정 (요약)

- VASP 기준 = **MPtrj(MPRelaxSet) 정렬** — SevenNet-0 checkpoint의 validset 경로
  (`chgnet_val_dataset_uncorrected`)로 직접 확인. **MP2020 보정 없이 raw E0 비교.**
- 의도적 편차: ISPIN=1(짝수 NELECT 전제, paired ispin2 10개로 실측), EDIFF 1e-5 총합
  (MP 대비 엄격). ~~2×2×2 k점~~ — 2026-08-26 철회, k-point는 MPRelaxSet 규칙 그대로(Γ).
- LDAU 없음(chalcogenide — pymatgen 실측), POTCAR mapping은 MPRelaxSet과 전수 일치.

## 불변 경계

- 흡착 계보의 동작은 characterization test가 무수정 통과로 보존을 증명한다.
- `runtime/`(queue·controller·worker·PBS)는 이 확장에서 diff 0이다.
  (2026-08-24 재편에서 `for_nurion/`으로 개명 — 아래 절, 로직 diff는 여전히 0.)
- 2026-08-18 이전 pool/campaign 산출물의 저장 ID·스키마는 그대로이며, 재사용은
  해당 시점 commit으로 한다.

## 실증 (2026-08-18 smoke, 실제 HEC DB 8구조)

- 재계산 SevenNet-0 energy vs 원서버 저장 스칼라: **|ΔE| 최대 3.05e-4 eV**
  (216원자 total, 허용오차 5e-3의 1/16) — checkpoint·구조 매핑·zero adapter 실증.
- pool→bundle 생성·tgz 재검증 왕복 통과 (`hec-smoke8-bundle-v1`).

## 2026-08-24 구조 재편 (사용자 승인, `1a6ef96`..`7401f79`)

HEC 확장 완료 후 AI 피드백 4건을 수용/거부 분류해 반영했다.

| 결정 | 내용 | 근거 |
|---|---|---|
| `runtime/`→`for_nurion/` | PBS 제출·controller·worker·queue는 "누리온이라는 HPC를 위한 코드"다. 향후 다른 HPC는 `for_{}` 디렉터리로 나란히 추가한다. `entrypoint.py`는 두 계보 공용이므로 `tower_vasp` 루트로 승격 | 이름이 책임을 말하게 (대원칙 [7] 이름 사전 상의) |
| `pool_lifecycle.py` 분리 | pool 설정·checksum·GPU shard 제출은 traj/db 공용 수명주기다. `db_pool`이 `traj_pool`(흡착 계보 파일)을 import하던 어색한 의존을 끊었다 | 계보 중립 코드는 중립 모듈에 (대원칙 [4] 중복 금지) |
| packaging guard 테스트 | `tests/unit/config/test_packaged_data_files.py`가 공식 config·lookup 디렉터리의 모든 YAML이 pyproject data-files에 있는지 검사한다. 도입 즉시 mptrj 2건 외 **기존 누락** `configs/structures/equivalence.yaml`을 적발했다 | wheel 환경과 git checkout의 침묵 괴리 차단 |
| pair 스키마 중립화 | 공유 pair 테이블 `surface_id`→`structure_ref`, `adsorbate`→`group_label` (schema_name v2). finalize summary가 `structure_ref_holds`/`group_label_holds`로 계보별 원본 필드를 명시 (summary schema 2). subset config는 `structures_per_group` (schema 3) | bulk 값이 흡착 이름의 컬럼에 들어가는 용어 혼동 제거 (대원칙 [6]) |
| **거부**: protocol_type 계약의 YAML화 | `_PROTOCOL_TYPE_CONTRACTS`는 tunable 상수가 아니라 protocol의 **신원 정의**이며 YAML을 교차 검증하는 쪽이다. YAML로 빼면 검증자와 피검증물이 같은 층이 된다 | 대원칙 [3]의 대상 아님 |

재편 후 상태: 286 tests. 2026-08-24 이전 campaign 산출물(pair 컬럼 구명 포함)의
재사용은 해당 시점 commit으로 한다 — 불변 경계 절과 동일 규칙.

## 2026-08-26 k-point 규칙 정정과 vasp_gam 자동 선택 (`9d725d9`..)

### 결정 변경 — "의도적 2×2×2" → "MPRelaxSet 규칙 그대로"

| | 이전 (2026-08-18) | 변경 (2026-08-26) |
|---|---|---|
| 근거 | MP보다 조밀한 k점이 더 정확하다 | 비교 대상은 MPtrj로 학습된 SevenNet-0이므로 **학습 PES와 같은 k-point**여야 한다 |
| 규칙 | 길이 밀도 `round(40/‖a‖∞)` (OC20 상수 이월) | pymatgen `Kpoints.automatic_density_by_vol(structure, 64)` — MPRelaxSet.yaml `reciprocal_density: 64` 원값 |
| HEC216 결과 | 2×2×2 Monkhorst-Pack, KPAR 2 | **1×1×1 Gamma, KPAR 1** |
| 비용 | task당 262 SRU초(KNL 32랭크×2노드 실측) | k-point 1/4 + vasp_gam ≈ 1/2 + 코어 회수 → 추정 25~40 SRU초 (pilot 실측 예정) |

단순히 밀도 상수를 25.13(=2π·64^{1/3})으로 바꾸는 안은 **거부**했다: MP 규칙은 round가 아니라
floor이고(15 Å 정육면체에서 round 2 / floor 1), 홀수 grid·hexagonal·face-centered면 Gamma
centering으로 바뀌는 등 규칙의 일부라서 pymatgen 함수를 그대로 호출해야 한다. 채택한 규칙의 결과는
단위시험이 리터럴로 고정한다(12 Å→2×2×2 MP, 15 Å→Γ, 18.18 Å→Γ, hexagonal→(5,5,3) Γ).

### 계층 — 두 사실을 두 계층에

| 사실 | 소유 | 구현 |
|---|---|---|
| "이 protocol의 k-point 규칙" | protocol YAML schema 3 `kpoints.generation_method` (`length_density` \| `pymatgen_reciprocal_density`); protocol_type 계약이 허용 방법을 선언 | `vasp_config.LengthDensityKpoints` / `ReciprocalDensityKpoints` |
| "이 입력은 Γ 한 점이다" | `calculations/vasp` — 입력을 만든 계층이 입력의 속성을 기록 (`VaspInputRecord.kpoint_grid/kpoint_centering/is_gamma_only`) | `vasp_inputs.write_vasp_single_point_inputs` |
| "Γ-only면 vasp_gam" | `for_nurion/worker` — 실행 계층만 실행파일 이름을 안다 | `worker._vasp_binary_variant` |
| 실행파일 신원 | Nurion YAML schema 5 `runtime.vasp_binary_environment_variables {standard, gamma}` → preflight가 둘 다 해석·sha256 → snapshot schema 2 `vasp_binaries`; 동일 파일 거부, recovery에서 교체 거부 | `submission._resolved_vasp_binaries` |
| provenance | 결과 v3·실패 v4에 `kpoint_grid`/`kpoint_centering`/`vasp_binary_variant` | `vasp_validation_repository.py` |

가드: Γ-only 입력에 `KPAR > 1`이면 입력 작성 단계에서 거부 (랭크 낭비를 조용히 넘기지 않음).
protocol 이름에 `-gamma` 접미사는 붙이지 않는다 — 같은 protocol이 셀 크기에 따라 Γ도 2×2×2도 낸다.

### 옛 스키마·campaign

protocol schema 2, Nurion schema 3·4, snapshot schema 1은 자동 변환 없이 거부한다. 2026-08-26 이전
campaign(pilot·probe 4개)과 pool snapshot은 그 시점 commit으로만 읽는다. Γ 계산은 새 campaign_id·
새 bundle로 시작한다. queue·claim·heartbeat·lease 코드는 diff 0이다.
