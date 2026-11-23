# CLAUDE.md

이 파일은 `18_ARCAS_package`에서 작업할 때 Claude Code가 따라야 할 지침이다.
상위 `/home/users/sihyun/CLAUDE.md`(워크스페이스 전역)보다 이 파일이 우선한다.

---

## 0. 코드 대원칙 — 예외 없음

```
[0] ARCAS 패키지 코드 수정은 반드시 저와 상의를 마친 후 진행. 제 허락이 있어야만 가능.
[1] test 등에서 ARCAS 코드를 직접 활용하는것을 기본으로. 
    같은 로직을 다른 .py에서 짜다가 코드 로직이 본 의도와 달라지거나 섞이게 되면 최악입니다.
[2] 처음 보는 사람이 알아볼 수 있을 정도로 기능 구현 설명 등 각주 필수.
[3] 물리적 상수 하드코딩 금지. tolerance 같은 값도.
    config 에 yaml 형식으로 따로 빼두고 수정 가능하게끔 할 것.
[4] 같은 기능 함수 중복 작성 금지.
    디렉토리 구조와 코드 hierarchy 에 맞게끔 함수, 클래스 작성.
[5] 기존 adslab 혹은 사용했던 코드를 존중하나(로직 최대한 따라감),
    불필요한 모드들은 과감히 지우기. 필요하다고 판단되면 그때 추가.
    최대한 심플하고 컴팩트해야 함.
[6] 우리가 정의한 용어에 혼동됨 방지.
[7] 변수명, 함수명, 객체명을 지을 땐, 최대한 직관적이어야 하며, 비슷한 계층은 비슷한 이름 형태를 갖는게 좋음.
    새로 만들어야 할 때는 저랑 이름 상의를 먼저 마치고 들어갑니다.
[8] conda env = "multi" 활용. python 버전 다름 이슈 방지. 
    필요한 패키지 있으면 여기에 깔아도 됨.
```

**[2] 각주는 한국어로, "무엇을 하는가"가 아니라 "왜 이렇게 하는가"를 쓴다.**
docstring 형식은 기존 모듈을 그대로 따른다 — `입력값` / `기능` / `반환값` / `오류` / `주의` 절.

---

## 1. 협업 규칙

- **응답은 한국어.**
- **혼자 결정하지 않는다.** 여러 계보에서 가져올 수 있는 선택지가 있거나 새 결정이
  필요하면 진행하지 말고 끊고 상의한다. 특히 물리 정책·스키마·계층 구조 변경.
- **측정하고 말한다.** "아마", "대체로" 대신 실제 데이터로 세어서 숫자로 보고한다.
  legacy DB가 옆에 있으므로 대조 가능한 주장은 반드시 대조한다.
- 기존 파일을 크게 바꾸기 전에 사본을 확보하거나 git 상태를 확인한다.

### 건드리면 안 되는 것

| 대상 | 이유 |
|---|---|
| `/home/users/sihyun/03_GEN/17_DB_reconsturction/**` | legacy 아카이브. 읽기 전용 |
| `assets/models/sevennet/*.pth` (~296 MB) | 대용량 자산. 이동·삭제 금지 |
| `assets/databases/**` | bulk/adsorbate ASE DB |

---

## 2. 환경과 명령

```bash
cd /home/users/sihyun/03_GEN/18_ARCAS_package

/home/users/sihyun/.conda/envs/multi/bin/python -m pytest tests -q
/home/users/sihyun/.conda/envs/multi/bin/python -m pytest tests/unit/properties -q
```

**모든 ARCAS 테스트·패키징·legacy Parquet·GPU 작업은 conda `multi` 환경을 쓴다.**
`.venv`, base Python, `/opt/anaconda` Python과 혼용하지 않는다. 명령은 환경 활성화 여부에
의존하지 않도록 위의 절대 Python 경로를 사용하는 것을 기본으로 한다.

형식 검사·포매터는 test extra의 Ruff 0.17.3을 쓴다. 검사 범위는 pyproject.toml의
E4/E7/E9/F/I이며, 이번 NEB 수정 대상 Python 파일은 check와 format --check를 모두 통과해야 한다.
공유 multi 환경에 없으면 임시 tool 디렉토리로 설치하여 검사하고 패키지·모델은 변경하지 않는다.
전체 기존 패키지에 남은 형식 부채를 이번 수정 결과와 혼동하지 않는다. `pyproject.toml`의 선택 의존성:
`test`, `soap`(dscribe), `gpu`(torch/sevenn).

`scripts/validation_with_legacy/*.py`는 수백만 행을 훑거나 GPU를 쓴다.
**요청 없이 실행하지 않는다.**

---

## 3. 계층 — 테스트가 강제한다

```
config        ← 모두가 import 하는 leaf. 아무것도 import 하지 않는다
structures    → config
properties    → config, structures
calculations  → config, structures
adsorption    → config, properties, structures
storage       → adsorption, calculations, config, properties, structures
plots         → adsorption, config, properties, structures
workflows     → adsorption, calculations, plots, properties, storage, structures
```

`tests/unit/structures/test_layering.py`가 규칙 8개를 자동 검사한다.

```
1. 패키지 사이 양방향 의존 금지
2. structure_config 는 leaf 모듈
3. 모듈 양방향은 ALLOWED_FACADE_PAIRS 에 등록된 facade 3쌍만
4. 모듈이 패키지 이름을 가리지 않기
5. 재수출 우회 import 금지 (심볼은 정의한 모듈에서 직접 import)
6. plots 는 위 4개 패키지만 import, plots 를 import 하는 패키지는 workflows 뿐
7. plot_config 는 plots 의 leaf 모듈 (plots 의 모든 *Config 가 여기)
8. matplotlib 등 그림 라이브러리는 plots 안에서만 import
```

`plots` 설계와 단계는 `docs/decisions/PLOTS_MODULE_PLAN.md`를 따른다.

허용된 facade 3쌍 — 구조 객체의 메서드가 변환 모듈을 지연 import 하는 경우다.

```
builders      ↔ slab_unit          SlabUnit.build_slab()
bulk          ↔ orientation        Bulk.orient()
oriented_bulk ↔ terminations       OrientedBulk.build_terminations()
```

### 양방향 무지(two-directional ignorance)

- `workflows`는 **물리 공식을 모른다.** 무엇을 어떤 순서로 계산할지만 정한다.
  γ 공식은 `properties.gamma`에만, E_ads는 `properties.adsorption_energy`에만,
  hull 거리 정의는 `properties.wulff`에만, HER/OER/ORR 자유에너지와 과전압 정의는
  `properties.electrocatalysis`에만 있다.
- `properties`는 **GPU·batch·OOM을 모른다.** `run_wulff` 시그니처에 `executor`가
  없는 것이 주석이 아니라 강제 수단이다.
- `storage`는 물리 정의를 직접 쓰지 않고 `properties`에 위임한다.
- `properties`는 **그림 스타일을 모른다.** 그림은 `plots`가 결과 객체를 받아 그리기만 하고,
  스타일 값은 `configs/plots/`에 둔다.

---

## 4. 디렉터리 역할

```
src/arcas/
├── config/        패키지 동봉 파일을 찾고(loader) 식별한다(checksums). leaf
├── structures/    Bulk → OrientedBulk → SlabUnit → Slab   깨끗한 표면 사슬만
├── adsorption/    Adsorbate, AdsorbateSlab, site 탐색·배치·sampling·dedup·이상 판정
├── properties/    γ, E_ads, Wulff, hull 거리, EAH, electrocatalysis ← 물리 공식은 전부 여기
├── calculations/  method registry, SevenNet, 세 실행기, batch profile, trajectory
├── storage/       ASE DB 읽기, Parquet part dataset, property stage, 기준 데이터 repository
└── workflows/     end-to-end 오케스트레이션만
```

패키지는 **7개**다. 늘리기 전에 기존 것에 들어갈 자리가 정말 없는지 먼저 확인한다.

| 디렉터리 | 내용 |
|---|---|
| `configs/` | 모든 상수·tolerance의 YAML. 대원칙 [3] 하드코딩 금지의 실체 |
| `assets/` | 모델 가중치, ASE DB, lookup 표 |
| `docs/` | 설계 결정과 구조 문서 |
| `scripts/validation_with_legacy/` | legacy DB 대조 (일회성) |
| `tests/` | unit + integration |

---

## 5. 이름 규칙 — 서브패키지 경로가 문맥을 소유한다

파일명의 유일성은 접두사가 아니라 **전체 모듈 경로**로 확보한다. 책임이 명확한 서브패키지
안에서는 부모 이름을 파일명에 반복하지 않는다. 예를 들어
`workflows/tower_vasp/configuration.py`가 정식 이름이며
`workflows/tower_vasp/tower_vasp_config.py`처럼 `tower_vasp`를 다시 붙이지 않는다.

단, 모든 접두사를 기계적으로 지우는 규칙은 아니다. `storage/`처럼 여러 도메인의 저장소가 한
계층에 함께 있으면 `bulk_repository.py`, `property_repository.py`처럼 **같은 디렉터리 안의 책임을
구분하는 이름**을 유지한다. `config.py`는 top-level `arcas.config` 패키지와 혼동되므로 Tower
VASP 전체 typed 설정 모듈은 `configuration.py`로 부른다.

| 접미사 | 뜻 | 예 |
|---|---|---|
| `*_config.py` | typed config dataclass | `structure_config.py`, `property_config.py` |
| `*_repository.py` | 저장소 접근 | `bulk_repository.py`, `property_repository.py` |
| `*_run.py` | workflow 진입점 | `wulff_run.py`, `adsorption_run.py` |
| `*_identifiers.py` | ID 생성 규칙 | `structure_identifiers.py` |
| `*_results.py` | 결과 dataclass | `calculation_results.py` |

파일명이 다른 서브패키지와 같아도 전체 import 경로가 책임을 명확히 드러내면 허용한다. 대신
모듈이 패키지 이름을 가리는 구조와 정의처가 아닌 재수출 모듈에서 우회 import하는 구조는
계속 금지한다.

**클래스 이름에는 파일 경로를 기계적으로 반복하지 않는다** (`SlabBuildConfig`은 그대로).
개념의 주인인 모듈도 불필요한 접두사 없이 둔다 (`structures/bulk.py`, `properties/wulff.py`).

---

## 6. 도메인 규약 — 혼동 방지 (대원칙 [6] 용어 혼동 방지)

### 단위

**저장하는 γ의 단위는 예외 없이 J/m²다.** 그래서 컬럼·필드 이름에 단위를 붙이지 않고
`gamma`라고만 쓴다. eV/Å²는 `properties/gamma.py` 안의 중간 계산에만 나타났다 사라진다.
변환 상수 `eV_A2_to_J_m2 = 16.02176634`는 SI 2019 정의값이다.
**`ase.units`로 대체하지 말 것** — CODATA 2014 값이라 8번째 자리부터 다르다.

### 구조 계보와 ID

```
Bulk → OrientedBulk(= bulk + miller) → SlabUnit(= + termination) → Slab
surface_id = bulk_id + miller + t_idx     t_idx 는 1 부터 시작 (legacy term_idx 는 0 부터)
```

현행 명칭은 `OrientedBulk` / `oriented_bulk`와 `SlabUnit` / `slab_unit`이다.
초기 legacy `prim_plane`은 **OrientedBulk**, `prim_plane_terminated` 및 구 ARCAS
`PrimitivePlane`은 **SlabUnit**을 뜻한다. 두 대상을 같은 약칭으로 부르지 않는다.
OrientedBulk는 termination 선택 전 PBC `TTT`, SlabUnit은 termination 선택 후 PBC `TTF`이며
목적별 반복과 추가 vacuum 적용 전 단위다. `primitive cell` 같은 결정학 용어는 별개다.
과거 스냅샷·인용 코드·원본 데이터 경로는 당시 이름을 보존한다. 현재 정의는
`docs/PROJECT_GUIDE.md` §6을 따른다 (2026-10-17 용어 전환).

### property stage — 한 번에 채울 수 없다

```
L0 구조만 있으면          surface_id, bulk_id, miller, area_A2
L1 bulk single-point      E_bulk_per_atom_eV
L2 slab single-point      E_slab_eV
L3 L1+L2 산술             gamma
L4 (bulk,miller) 집계     gamma_min_in_miller, is_best_termination
L5 bulk 전체 Wulff        wulff_ok, gamma_hull, ...
```

stage 마다 독립된 **append-only Parquet part dataset**에 쓰고 조회할 때 join 한다.
안 채운 stage는 join miss로 자동 null이 된다. `PROPERTY_SCHEMA_VERSION`을 바꾸면
기존 part를 못 읽으므로 스키마 변경 시 반드시 올린다.

### γ 와 Wulff 정책

- 대표 termination 선택 규칙은 `properties.wulff.representative_order_key` **한 곳에만** 있다.
  L4와 L5가 반드시 같은 답을 내야 하기 때문이다.
- **음수 γ를 지우지 않는다.** 값은 남기고 그 bulk의 Wulff 구성만 거부한다
  (`wulff_ok=False`, `fail_reason="negative_gamma"`). 최소 γ 문턱값은 없다.
- **저장은 원값, 판정에만 허용오차.** `gah_termination`/`gah_miller`/`gamma_above_hull`은
  반올림 없이 저장하고, `is_surface_on_wulff`·`is_best_termination` 같은 boolean을 만들 때만
  `on_wulff_tolerance_J_m2`·`tie_tolerance_J_m2`(각 1e-4)를 쓴다.
- Wulff 실패는 예외가 아니라 **row**로 남긴다. 그래야 "아직 계산 안 함"과
  "계산했지만 성립 안 함"이 구분된다.

### 계산 실행기 세 가지

```
single_point_without_forces   force 불필요 (γ 생산 경로)
single_point_with_forces
relaxation                    ASE BFGS
```

modal 주의: SevenNet omni의 `mpa` = PBE, `oc20` = RPBE.
hull reference가 PBE DFT이므로 energy-above-hull에는 `mpa`를 써야 눈금이 맞는다.

### Electrocatalysis

- 현재 ARCAS 공개 API는 같은 method·adsorbate reference set의 `O`, `OH`, `OOH`
  흡착에너지를 반드시 요구하고 `H`는 선택이다. H가 없으면 HER 경로·과전압만 빠지고
  OER/ORR은 그대로다(`result.reactions`가 단일 출처).
- 보정값, 평형전위, 수치 허용오차와 그림 스타일은
  `configs/properties/electrocatalysis.yaml` (`schema_version: 3`)이 소유한다.
- `properties/electrocatalysis.py`가 HER/OER/ORR 수식과 OER→ORR 역경로를 소유하고,
  `workflows/electrocatalysis_run.py`는 결과 저장과 반응 수 × 2 그림만 담당한다. workflow에서 부호
  공식을 다시 쓰지 않는다.
- 한 실행은 `electrocatalysis_result.yaml`과 `free_energy_diagram.png`를 만들며 기존 파일을
  덮어쓰지 않는다. 상세 계약은 `docs/architecture/WORKFLOWS.md` §6이 단일 기준이다.

---

## 7. 문서 지도

| 문서 | 언제 읽나 |
|---|---|
| `docs/PROJECT_GUIDE.md` | 전체 목표·용어·미결 사항. **구현 전 필독** |
| `docs/decisions/TERMINATION_LINEAGE.md` | **`shift`·`tolerance`를 입에 담기 전 필독.** 네 계보에서 같은 단어가 네 가지를 가리킨다 |
| `docs/STRUCTURE_DECISIONS.md` | 구조 생성 결정과 그 근거 |
| `docs/architecture/STRUCTURE_PIPELINE.md` | Bulk→Slab 파이프라인 |
| `docs/architecture/WORKFLOWS.md` | workflow 계층, property stage, γ/Wulff, electrocatalysis 정책 |
| `docs/architecture/ADSORPTION_COMPONENTS.md` | 흡착 구성요소 |
| `docs/architecture/CALCULATION_EXECUTION.md` | 실행기와 batch |
| `docs/architecture/CALCULATION_METHODS_AND_REFERENCES.md` | method ID ↔ modal ↔ reference set |
| `docs/decisions/ADSORPTION_LEGACY_COMPATIBILITY.md` | 흡착 legacy 호환 결정 |

**결정을 내렸으면 해당 문서에 근거와 함께 기록한다.** 코드만 바꾸고 끝내지 않는다.

### ⚠️ 낡은 문서 — 그대로 믿지 말 것

| 문서 | 상태 |
|---|---|
| `docs/AI_HANDOFF_AND_DESIGN_REVIEW.md` | §1–17은 2026-08-06 중심의 역사적 스냅샷이다. §18의 electrocatalysis 내용은 2026-08-18 현재 계약이다. 어느 경우든 코드·YAML·통과하는 테스트와 충돌하면 이 셋이 우선한다 |
| `docs/PROJECT_GUIDE.md` §5 목표 디렉터리 계층 | **목표안과 현황이 섞여 있다.** `LICENSE`·`CHANGELOG.md`·`CITATION.cff`·`AGENTS.md`·`.github/`·`configs/validation/`은 아직 없다. 여기 나온다고 있는 줄 알면 안 된다 |

---

## 7.5 상태 스냅샷

### 2026-08-13 전체 감사 당시

```text
src/arcas/   89 파일 · 23,186 줄 · 패키지 7개
configs/     20 YAML          tests/  53 파일 · 226 tests
docs/        10 파일 · 4,646 줄     추적 파일 150개
```

### 2026-08-18 electrocatalysis 추가 후

```text
src/arcas/   94 Python 파일 · 27,697 줄 · 패키지 7개
configs/     21 YAML          tests/  56 test 파일 · 264 tests
```

추가된 공개 기능은 `H/O/OH/OOH E_ads → HER/OER/ORR × solv/nonsolv 과전압 → 결과 YAML +
3×2 free-energy diagram`이다. 전체 test suite는 `multi` 환경에서 264개가 통과했다.

### 2026-08-18 HEC bulk energy-force 확장 후

```text
tests/  284 tests 통과 (multi)
```

Tower VASP가 bulk 구조 DB 계보를 얻었다: method 재편(`oc20`/`oc20-d3`/`mpa`/`zero`),
`protocol_type` 검증 계약, `mptrj-pbe-ispin1-static` protocol, `source.type=structure_db`
갈래, BULK 스키마와 `db_pool.py`(재계산-저장 energy 전수 대조 내장), 파일명 traj 어휘
(`traj_pool.py`·`adsorption_traj_repository.py`). 흡착 경로는 characterization test
무수정 통과로 보존이 증명됐고 `runtime/`은 diff 0이다. 결정·근거·실측은
`docs/decisions/HEC_ENERGY_FORCE_EXTENSION.md`와 HEC workspace 계획서를 본다.

### 2026-08-24 구조 재편 후

```text
tests/  286 tests 통과 (multi)
```

`runtime/`→`for_nurion/` 개명(+`entrypoint.py` 루트 승격), pool 공용 수명주기
`energy_force/pool_lifecycle.py` 분리, pyproject data-files guard 테스트, 공유 pair
테이블 중립 컬럼 `structure_ref`/`group_label`(스키마 v2, subset config schema 3).
근거는 `docs/decisions/HEC_ENERGY_FORCE_EXTENSION.md`의 2026-08-24 재편 절.

### 2026-08-26 k-point 규칙 정정 + vasp_gam 자동 선택 후

```text
tests/  296 tests 통과 (multi)
```

MPtrj protocol의 k-point를 MPRelaxSet 규칙(pymatgen `automatic_density_by_vol`, `reciprocal_density: 64`)
그대로 쓴다 → HEC216은 Γ. protocol schema 3(`kpoints.generation_method`), `VaspInputRecord.is_gamma_only`,
Nurion schema 5(`vasp_binary_environment_variables {standard, gamma}`), snapshot schema 2, 결과 v3·실패 v4.
worker가 Γ-only 입력만 vasp_gam으로 보낸다. 근거·거부한 대안은
`docs/decisions/HEC_ENERGY_FORCE_EXTENSION.md`의 2026-08-26 절.

### 2026-11-02 hull reference CSV 폴더 지원 후 (한강)

```text
tests/  798 tests 통과 + 2 skipped (두 multi 환경: x86_64 clogin, aarch64 glogin)
```

`HullReferenceRepository`가 reference 폴더(`reference.csv` + `provenance.json`, 515만 행,
`reference_id` `lemat_pbe17_filtered_20261026`)를 기본으로 읽고 legacy parquet도 경로를 주면 읽는다.
결과 `hull_reference_id`는 폴더면 `provenance.json`의 `reference_id`, parquet이면 파일 이름(기존과 동일).
hull 공식·property schema·`PROPERTY_SCHEMA_VERSION`은 바꾸지 않았다. 근거는
`docs/decisions/HULL_REFERENCE_CSV_UPDATE_PLAN.md`, 구현 기록은 `docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md` §11.
한강의 `multi` 환경은 ASE 3.27.0이다(2026-11-02 다운그레이드).

### 2026-11-03 Tower VASP 한강 Slurm 지원 후 (한강)

```text
tests/  837 tests 통과 + 2 skipped (두 multi 환경: x86_64 clogin, aarch64 glogin)
```

`for_nurion/`의 공통 로직을 `tower_vasp/engine/`(task_queue·controller·worker·submission·scheduler 계약)로
옮기고, `for_nurion/pbs.py`(PbsScheduler)와 `for_hangang/slurm.py`(SlurmScheduler)를 YAML `site:`로
바꿔 끼운다. HPC YAML schema 8(`scheduler:`, queue별 `runtime` override, `resources_by_queue`, `worker.progress_stall_timeout_s`),
runtime snapshot schema 3(queue별 pin), VTST manifest schema 2, provenance 열 중립화(결과 v4·실패 v5,
`scheduler_job_id` 등). `NurionConfig`→`HpcConfig`, `--nurion-config`→`--hpc-config`,
`configs/nurion_template.yaml`→`hpc_template.yaml`. 근거·결정: `docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md`,
구조: `docs/architecture/TOWER_VASP_NEB.md`의 "HPC site와 scheduler adapter" 절.

### 2026-11-23 Tower VASP worker-only 운용 추가 후 (WSL에서 구현, 한강 두 env 확인 전)

```text
tests/  858 passed + 2 skipped + 34 failed (WSL multi, x86_64, ASE 3.26.0)
        34 failed는 기준선 6f1d825와 같은 목록(ASE 3.27 guard·SevenNet 모델 파일 부재)
        전체 6회 중 2회는 수정하지 않은 시간·동시성 테스트 1건씩 간헐 실패(§13.5)
        새 테스트 14개: test_controller 8 · test_submission 3 · test_entrypoint 3
```

controller job 없이 native campaign을 운용하는 CLI 세 가지(`submit-bundle --no-controller`,
`submit-worker`, `resume-campaign --no-controller`)와 공개 함수 `prepare_tower_vasp_campaign`,
`submit_tower_vasp_worker`, `recover_expired_claims`(controller 루프·resume·submit-worker 공용 회수 helper).
worker·scheduler adapter·물리·queue 계약은 바꾸지 않았다. 근거·운용 규칙:
`docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md` §13.

### 대원칙 준수 현황 — 감사 결과

| 대원칙 | 상태 | 근거 |
|---|---|---|
| **[3] 하드코딩 금지** | ✅ **위반 0건** | 소스에 물리 상수·tolerance 리터럴 없음. 모듈 상수는 스키마 버전·정규식·버퍼 크기뿐 |
| **[2] 각주 필수** | ✅ 모듈 89/89 · 클래스 110/111 · 공개함수 572/597 | 빠진 25개는 대부분 `Protocol` 스텁 |
| **[4] 중복 금지** | ✅ **위반 0건** | 이름 겹침 19건 전수 확인 — 전부 프로토콜 메서드이거나 위임(delegation) |
| **[6] 용어 혼동 방지** | ✅ | 5개 정의어 외 혼동 이름 없음. `FacetEnergy`만 정의 필요(아래 TODO) |
| **[5] 심플·컴팩트** | ⚠️ 아래 정리 목록 참조 | 미연결 파일 1개, 미참조 심볼 19개, 빈 디렉터리 12개 |

`configs/properties/gamma_wulff.yaml`은 상수마다 근거·실측치·대안 금지 이유까지 적혀 있다.
**새 config를 쓸 때 이 파일을 본보기로 삼는다.**

---

## 8. 작업 체크리스트

새 코드를 넣기 전에:

- [ ] **사용자와 상의를 마쳤는가** — 대원칙 [0] 패키지 수정 사전 허락
- [ ] 같은 로직을 딴 데 다시 짜지 않고 ARCAS 것을 불렀는가 — 대원칙 [1] ARCAS 코드 직접 활용
- [ ] 같은 일을 하는 함수가 이미 있는가 (`grep`으로 확인) — 대원칙 [4] 중복 금지
- [ ] 상수·tolerance를 코드에 박지 않고 `configs/*.yaml`에 뺐는가 — 대원칙 [3] 하드코딩 금지
- [ ] 한국어 docstring에 **왜**를 적었는가 — 대원칙 [2] 각주 필수
- [ ] **새 이름을 지었다면 먼저 상의했는가** — 대원칙 [7] 이름 사전 상의
- [ ] 서브패키지 경로와 파일명을 함께 읽었을 때 책임이 명확하고, 부모 이름을 불필요하게 반복하지 않는가
- [ ] 계층 방향을 지켰는가 (`pytest tests/unit/structures/test_layering.py`)
- [ ] 새 동작을 고정하는 테스트를 추가했는가
- [ ] legacy와 대조 가능한 변경이면 실제로 대조했는가

### 대원칙을 인용할 때는 **번호와 이름을 함께** 쓴다 (2026-08-11)

대원칙이 재정의되면서 번호가 밀렸다 (`[1] 하드코딩 금지` → `[3]`, `[2] 중복 금지` → `[4]`,
`[4] 용어 혼동 방지` → `[6]`, 신설 `[0] [1] [7]`). 그때 패키지와 워크스페이스에 흩어져 있던
**인용 33곳이 한꺼번에 어긋났다.** 번호만으로는 어긋난 것이 눈에 안 보인다.

```text
✅ (대원칙 [3] 하드코딩 금지)      번호가 또 밀려도 이름이 남아 불일치가 드러난다
❌ (대원칙 [3])
```

⚠️ 번호를 일괄 치환할 때는 **자리표시자를 거쳐 한 번에** 옮긴다. 순차 치환하면
`[1]→[3]` 뒤에 `[3]→[5]` 가 다시 걸려 이중 이동한다. 그리고 `대원칙 [3]·[4]` 처럼 번호가
둘 이상 붙은 자리는 정규식이 앞엣것만 잡으니 따로 확인한다.

---

## `unstable_gamma_hull_neighbors` 추가 (2026-08-10)

`bulk_wulff` stage 에 열 하나를 더했다. **legacy v5 는 30열, 이제 31열이다** (사용자 승인).

### 왜

Wulff 에 **나타나지 않는** 면은 그 면을 빼도 다면체가 변하지 않으므로, 이웃만으로 만든 hull
이 전체 hull 과 같다. **계산으로 확인된 항등식**이다(legacy off-wulff 332,447건 최대 차이 0.0,
우리 export 18,693,990행에서도 0.0). 그래서 예전에는 저장하지 않고 `flatten_by_miller` 가
그때그때 만들어 썼다.

그런데 그러면 **stage 를 직접 읽는 소비자는 그 열이 비어 보여** 항등식을 스스로 알아야 한다.
채워 두면 stable/unstable 을 나누지 않고 한 열만 읽으면 된다.

### 고친 곳 넷

```text
properties/wulff.py  성공 경로(~630)   else: 로 unstable_gamma_hull 을 복사
properties/wulff.py  실패 경로(~415)   빈 list 로 채움 (null 이 아니라 [])
properties/wulff.py  flatten_by_miller  저장된 열을 읽되, 없으면 항등식으로 되돌림
storage/property_repository.py          _bulk_wulff_schema 에 열 추가
+ 주석 2곳(:190 :278) 갱신 — "저장하지 않아도 된다" → "복사로 채운다"
```

⚠️ **`neighbor_hulls` 는 stable 인덱스에만 채워져 있다** (`np.flatnonzero(stable)` 루프).
unstable 까지 진짜로 구하려면 면마다 `WulffShape` 를 다시 지어야 해서 비싸다 — 그 루프가
`--step wulff` 47.5분의 대부분이다. **복사로 채우는 것이 옳고 비용이 0 이다.**

### 검증

```text
186 tests 통과 (회귀 없음 — 2026-08-10 당시 개수. 현재는 226)
새 열 == unstable_gamma_hull  ✅   실패 경로 → []  ✅   flatten_by_miller 가 읽음 ✅
기존 산출물 재생성 불필요 — 값이 안 바뀌므로. 열만 채우면 된다 (2분 패치)
```

### `write_stage` 는 스키마 변경에 관대하다

```python
prepared = [{**{name: None for name in schema.names}, ..., **dict(row)}]
unexpected = set(prepared[0]) - set(schema.names)   # 모르는 열만 오류
```

없는 열은 `None` 으로 채우고 **모르는 열만** 거부한다. 그래서 스키마에 열을 더해도 그 열을
안 주는 기존 writer 가 안 깨진다 — 대신 `null` 이 되므로 위 ①② 를 같이 해야 `[]` 가 된다.

---

## 정리 대기 — 감사에서 나온 것 (2026-08-13, **미승인**)

> 대원칙 [0]에 따라 **사용자 허락 전에는 손대지 않는다.** 아래는 실측 결과이며,
> 하나씩 승인받아 처리한다. 처리하면 이 절에서 지운다.

### [ ] 1. `build/` 로컬 사본 삭제 — 위험 0, 즉시 가능

```text
build/lib/arcas/**   88 파일 · 1.1 MB   ← src 의 구버전 사본
  build/lib/arcas/storage/dbv5_adsorption_trajectory_repository.py   ← src 에 없는 옛 이름
  src/arcas/storage/adsorption_traj_repository.py                    ← 현재 이름 (2026-08-18 traj 축약 개명)
```

`.gitignore`에 있어 **저장소는 깨끗하다**(추적 중인 쓰레기 0건). 문제는 로컬 검색이다 —
`grep`·IDE 검색·코드리뷰 도구가 구버전을 소스로 착각한다. `__pycache__` 27개도 함께.

```bash
rm -rf build/ && find . -name __pycache__ -type d -exec rm -rf {} +
```

재발 방지: 빌드는 `uv build --out-dir dist` 로만 한다 (`dist/`도 gitignore 됨).

### [x] 2. Tower VASP ReferencePool 배선과 책임 분리 — 2026-08-13 처리

기존 미배선 파일은 `workflows/tower_vasp/energy_force/reference_pool.py`로 편입했다
(2026-08-18에 `traj_pool.py`로 개명 — 파일명 어휘 traj 통일, HEC 계획서 결정 12).
ReferencePool 생성·GPU shard 계산만 소유하며, bundle 생성과 누리온 제출은 각각
`energy_force/preparation.py`, `runtime/submission.py`가 담당한다. 일반 사용자는
`arcas.workflows`의 공개 함수만 호출한다.

### [ ] 3. 미참조 공개 심볼 19개 — 삭제 검토

모듈 최상위 + `__all__` 미공개 + 소스·테스트·스크립트 어디서도 미참조인 것만 추렸다.
(`CalculationBackend`는 `Protocol`이라 정상이므로 제외했다.)

```text
structures/equivalence.py:221,253,384   gauss_reduce_2d, inplane_isomorphisms, profiles_may_match
structures/millers.py:16                reduce_integer_vector
structures/structure_identifiers.py:113 stable_atom_order
structures/termination_strategies.py:59 unique_heights
structures/terminations.py:58           rank_termination_atoms
structures/orientation.py:30            ReductionResult
properties/stability.py:36              ReferencePhase
calculations/batch_profiles.py:18       default_execution_profile_path
calculations/sevennet.py:18             default_artifact_manifest_path
workflows/tower_vasp/for_nurion/pbs.py         cancel_pbs_job
workflows/tower_vasp/engine/worker.py          TowerVaspWorkerError
```

`equivalence.py`(959줄)의 3개는 legacy 로직을 옮기며 딸려온 헬퍼일 가능성이 높다.

### [ ] 4. 빈 디렉터리 12개 삭제

```text
docs/schemas  tests/regression  tests/fixtures  examples  benchmarks
scripts/structures  scripts/adsorption  scripts/simulations
scripts/slurm/caimer  scripts/slurm/neuron
resources/schemas  resources/templates
```

`PROJECT_GUIDE.md` §5의 목표 트리를 보고 미리 판 골격이다. 대원칙 [5]와 어긋난다.
지우려면 §5를 "현황 + 앞으로 추가할 것"으로 먼저 갈라야 근거가 선다.

### [ ] 5. docs 정리 — 4,646줄 → 약 3,400줄

| 문서 | 줄 | 조치 |
|---|---:|---|
| `decisions/TERMINATION_LINEAGE.md` | 775 | **유지.** 손대지 말 것 — `shift` 혼동을 막는 유일한 문서 |
| `architecture/*` 5개 | 1,173 | 유지 |
| `decisions/ADSORPTION_LEGACY_COMPATIBILITY.md` | 134 | 유지 |
| `PROJECT_GUIDE.md` | 1,062 | §5를 현황/목표로 분리 |
| `STRUCTURE_DECISIONS.md` | 741 | 확정분 압축 후 `decisions/`로 이동. 미결은 `:32 :58 :456` 3곳뿐 |
| `AI_HANDOFF_AND_DESIGN_REVIEW.md` | 761 | §2·§3·§5만 `decisions/DESIGN_PRINCIPLES.md`로, 원문은 `docs/archive/2026-08-06_AI_HANDOFF.md` |

### [x] 6. Tower VASP 대형 실행 파일 분해 — 2026-08-13 처리

```text
workflows/tower_vasp/energy_force/         선택·준비·ReferencePool·결과 정리
workflows/tower_vasp/engine/               제출·controller·worker·queue·scheduler 계약 (2026-11-03, 구 for_nurion/)
workflows/tower_vasp/for_nurion/           PBS adapter (누리온)      for_hangang/  Slurm adapter (한강)
```

Tower VASP는 현재 책임 기준으로 분리했다. `structures/equivalence.py` 검토는 이 작업 범위에
포함하지 않았으므로 별도 승인 전 수정하지 않는다.

#### Tower VASP v4 runtime 계약 — 2026-08-14

- bundle config와 누리온 runtime config를 분리한다. 제출 공개 API는 외부
  `tower_vasp_nurion.yaml` 경로를 필수로 받고 campaign `runtime/hpc.yaml`에 원문 그대로
  고정한다.
- 계산 실패 횟수와 인프라 복구 횟수를 합치지 않는다. walltime/worker kill은 계산 실패 예산을
  소비하지 않는다.
- claim 직후 heartbeat와 실행 provenance를 기록하고, lease 복구 audit을 queue 이동보다 먼저
  멱등 저장한다.
- VASP timeout은 MPI process group 전체를 정리한다. walltime 뒤 불완전한 WAVECAR/CHGCAR를
  재사용하지 않고 새 attempt에서 처음부터 계산한다.
- OC20 INCAR/KPOINTS/POTCAR 물리 설정은 runtime hardening과 별개이며 임의로 바꾸지 않는다.

### [ ] 7. `FacetEnergy` 용어 정의 (대원칙 [6])

`properties`의 `FacetEnergy`는 정의어 5개(Bulk/OrientedBulk/SlabUnit/Slab/AdsorbateSlab)에
없다. Wulff 다면체의 면을 뜻하는 별개 개념이면 그대로 두되, **"Facet = miller 방향"**임을
`docs/architecture/WORKFLOWS.md`나 `PROJECT_GUIDE.md` §6 용어에 한 줄 적는다.

---

## TODO — 아직 안 한 것

승인된 항목만 적는다. 근거 없이 떠오른 개선안은 여기 넣지 않는다.

### [ ] 면내 Gauss 축약을 켜고 끌 수 있게 (2026-08-12 등록)

지금 `structures/orientation.py::_reduce_inplane` 은 **언제나** Gauss 축약본을 쓴다. Junho
`eval` 계보(= legacy `adslab_v1`)는 축약본을 계산은 하되 **원자 수가 안 줄면 버리고**
oriented bulk 를 그대로 돌려준다.

```python
# eval/surface/bulk_to_primplane.py::_reduce_to_primitive_plane_inplane
if len(reduced) == 0 or len(reduced) >= len(base):
    return oriented_bulk        # ← 원자 수가 안 줄면 축약본 폐기
```

그래서 같은 면인데 면내 basis 가 다르다. **실측 (면 75~120, 2026-08-12)**

```text
축약 탈출 지점        eval 56 이 위 조건 · 19 성공
Gauss 축약 완료       ARCAS 75/75  ·  eval 52/75
면내 넓이 차이        0/75            ← 같은 격자다
primplane 원자 수     75/75 동일
adsorption 슬랩 원자수 75/75 동일      (a↔b 뒤바뀜 11건은 타일 곱이 같다)
a⊥b 인 면            eval 34/75 · ARCAS 34/75   ← 둘 다 직교화하지 않는다
타일링 후 최소 이미지거리  eval 최소 8.045 · ARCAS 최소 8.045   8Å 미만 0면
```

**물리적으로 어느 쪽도 틀리지 않다.** 다만 basis 가 다르면 구조를 맞댈 때 면내 거울을
허용해야 하고(실측 8/75), c-origin 서명이 `frac_a`·`frac_b` 를 쓰므로 shift 값도 갈린다
(실측 25/75). ⚠️ γ·E_ads 실값 영향은 **아직 미측정**이다.

할 일: `OrientationConfig` 에 축약 여부 스위치를 넣어 legacy 계보와 같은 셀도 만들 수 있게
한다. 기본값은 지금대로 축약 ON.

⚠️ 스위치를 끄면 저장된 35.4M 구조와 다른 셀이 나온다. 재빌드 산출물을 이어 쓰는 경로에는
기본값을 절대 바꾸지 말 것.
