# ARCAS 인수인계: 설계 방향, legacy 계보와 현재 검토 상태

> 원문 기준일: 2026-08-06
>
> 최신 기능 추가: 2026-08-18 electrocatalysis 계약은 §18에 반영
> 대상: ARCAS 코드를 처음 이어받는 개발 AI와 코드 리뷰 AI  
> 코드 기준: Git commit `2c2c6f4` (`ARCAS 초기 상태`)와 그 이후 현재 working tree  
> 목적: 기능 설명서가 아니라 **왜 이런 설계를 선택했는지, 어느 legacy를 어디까지
> 존중했는지, 무엇은 의도적으로 바꿨는지**를 전달하는 인수인계 문서다.

이 문서를 읽었다고 기존 세부 문서를 건너뛰어서는 안 된다. 다만 기존 문서 중에는 논의
중간의 결론이 남은 곳이 있으므로, 서로 충돌할 때는 아래의 `판단 우선순위`를 따른다.

## 1. 가장 먼저 이해할 것

ARCAS는 과거 코드를 예쁘게 다시 포장하는 프로젝트가 아니다. 기존 LeMAT DB와 production
계산을 만든 물리 로직을 가능한 한 보존하되, 다음 문제는 반복하지 않는 것이 목표다.

- 같은 이름이 세대마다 다른 구조를 뜻하는 문제
- 설정값과 계산 방법이 코드 여러 곳에 흩어지는 문제
- random seed, 배치 위치, 회전각과 계산 설정이 저장되지 않아 재현할 수 없는 문제
- 함수의 오래된 default와 실제 production 설정이 다른 문제
- 실패와 fallback을 정상 결과처럼 조용히 사용하는 문제
- 구조 생성, 계산 실행, 결과 분석이 한 객체에 한꺼번에 들어가는 문제
- 기존 DB 파일의 우연한 원자 순서나 이름을 물리적 정의로 오해하는 문제

핵심 철학은 다음 한 문장으로 요약할 수 있다.

> legacy 결과를 존중하되 맹목적으로 복사하지 않고, 실제 DB를 만든 계보와 실행 설정을
> 확인한 뒤 재현할 것은 테스트로 고정하고, 바꿀 것은 차이와 이유를 명시한다.

## 2. 판단 우선순위

새 AI는 정보가 충돌할 때 다음 순서로 판단한다.

1. 사용자의 가장 최근 명시적 결정
2. 현재 코드, 현재 YAML과 통과하는 테스트가 함께 나타내는 계약
3. 이 인수인계 문서의 최신 검토 결과
4. `docs/decisions/`의 계보·결정 문서
5. `docs/architecture/`의 기능별 설명
6. `PROJECT_GUIDE.md`, `STRUCTURE_DECISIONS.md`의 초기 설계 기록
7. legacy 함수의 default

legacy 함수의 default가 가장 아래인 이유는 실제 production wrapper나 campaign YAML이 다른
값을 명시한 사례가 반복해서 발견됐기 때문이다. 대표적으로 desorption은 함수에 6.0 Å가
남아 있었지만 실제 LeMAT production은 1.5 Å를 전달했다.

결정이 불분명하면 임의로 새 물리 규칙을 추가하지 않는다. 서로 다른 선택이 결과 구조나
에너지를 바꾸는 **major 결정만** 사용자에게 선택지와 추천안을 제시한다. 사소한 코드 배치는
전체 hierarchy와 중복 금지 원칙에 맞춰 개발 AI가 판단한다.

## 3. 사용자가 원하는 설계 방식

### 3.1 legacy를 존중하는 방식

- “과거 코드에 있다”가 아니라 **어느 파일, 어느 세대, 실제 어느 campaign이 사용했는지**를
  확인한다.
- 기존 DB와 다르면 바로 새 코드를 고치지 않는다. 구조, tag, site, mobility, PBC, calculator,
  reference energy, anomaly 순서로 원인을 분해한다.
- 기존 결과와 일치시키기로 한 부분은 작은 DB 표본이 아니라 가능한 범위의 회귀 검증으로
  고정한다.
- 기존의 실수까지 호환해야 하면 신규 생성 규칙과 archive replay 규칙을 분리한다.
- reference DB의 이름을 ARCAS 용어로 바꿨다고 해서 물리 구조까지 현재 ARCAS 정의라고
  간주하지 않는다.

### 3.2 코드는 작고 책임이 분명해야 한다

- 한 함수가 site 탐색, 흡착종 배치, relaxation과 best 선택을 모두 하지 않는다.
- 한 객체의 생성자에서 수백 개 구조를 만들지 않는다.
- 같은 기능을 다른 디렉터리에 다시 구현하지 않는다.
- 실제로 쓰지 않는 mode와 class를 미래 가능성만으로 미리 만들지 않는다.
- 현재 필요한 method는 `oc20`, `oc20-d3`, `mpa` 셋뿐이다 (`mpa`는 energy-above-hull 전용).
- 현재 필요한 relaxation optimizer는 고정-cell ASE `BFGS` 하나뿐이다.
- OrientedBulk 최소단위 reduction은 legacy `inplane` 한 가지뿐이다. `primitive_mode` 선택지는
  만들지 않는다.

### 3.3 설정과 재현성

- 물리 상수와 tolerance는 `configs/**/*.yaml`에 둔다. src에 별도의 기본값을 중복하지 않는다.
- 실행 시작 시 immutable config를 한 번 읽고 전체 파이프라인에 같은 객체를 전달한다.
  각 함수가 `config=None`일 때 YAML을 읽는 것은 작은 독립 호출을 위한 편의 경로이지,
  대량 campaign의 권장 사용법이 아니다.
- 모든 random은 호출자가 전달한 `numpy.random.Generator`에서만 나온다. 전역
  `np.random`을 사용하지 않는다.
- seed만 저장하는 것으로 끝내지 않는다. site, anchor, 회전, 법선 이동량 등 구조 재생성에
  필요한 값을 provenance로 저장한다.
- hash는 무결성 확인에만 쓴다. 사람이 알아보기 어려운 hash를 주요 ID로 사용하지 않는다.
- 알 수 없는 값은 추측하거나 비슷한 profile로 fallback하지 않고 명확히 오류를 낸다.

### 3.4 용어와 설명

- Python class는 `Bulk`, `OrientedBulk`, `PrimitivePlane`, `Slab`, `AdsorbateSlab`처럼
  `UpperCamelCase`, module·함수·변수는 `snake_case`를 사용한다.
- 사용자가 Python에 아직 익숙하지 않으므로 public 함수와 class에는 입력, 출력, 기능,
  옵션과 오류를 쉬운 한국어 docstring으로 설명한다.
- 문자열에서 Miller나 구조 계층을 역으로 파싱하지 않는다. metadata column이 권위다.
- `atom_index`는 현재 배열 위치이고 `atom_uid`는 lineage identity다. 둘을 섞지 않는다.
- tag는 원자의 구조적 역할이고 mobility mask는 특정 simulation에서 움직일 원자를 정하는
  실행 설정이다.

## 4. 현재 패키지의 큰 그림

현재 Python import root는 `arcas`이며, 물리 영역별 책임은 다음과 같다.

```text
src/arcas/                                                       패키지는 7개다
├── config/          패키지 동봉 파일 탐색(loader)과 식별(checksums).  leaf
├── structures/      Bulk → OrientedBulk → PrimitivePlane → Slab
├── adsorption/      Adsorbate, site, placement, collision, sampling, SOAP, 이상 판정
├── properties/      γ, E_ads, Wulff, hull 거리, EAH, electrocatalysis ← 물리 공식은 전부 여기
├── calculations/    method registry, SevenNet/D3, 세 실행기, batch profile
├── storage/         ASE DB, Parquet part, property stage, 기준 데이터 repository
└── workflows/       end-to-end 오케스트레이션만
```

계층 방향은 `tests/unit/structures/test_layering.py`가 기계적으로 강제한다. 패키지를 늘리기
전에 기존 것에 들어갈 자리가 정말 없는지 먼저 확인한다.

`src/arcas`를 없애고 `src/structures`를 직접 import하는 변경은 단순한 폴더 정리가 아니다.
배포 package namespace와 모든 import가 바뀌므로 명시적 결정 없이 수행하지 않는다.

반복 자산과 실행 결과는 분리한다.

- `assets/`: bulk DB, adsorbates pickle, model checkpoint, lookup처럼 반복 사용하는 기준 자산
- `resources/artifacts.yaml`: 자산 경로, 크기와 checksum
- `/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE`: 대량 검증·simulation 산출물
- `respect_DB`: legacy 참고 DB
- `test_DB`: `respect_DB`에서 계층별로 뽑은 50개 통합 시험 자료

## 5. ARCAS 구조 용어

### Bulk

사용자가 준 primitive 또는 conventional 3D periodic structure다. 생성자는 입력 cell을
조용히 표준화하지 않는다. 메모리 시험에서는 `bulk_id=None`을 허용하지만 DB 저장과
`surface_id` 생성에서는 `bulk_id`가 필수다.

DB I/O는 `Bulk` 생성자가 아니라 `AseBulkRepository`와 `AseStructureRepository`가 담당한다.
`cell_type`, `cell_type_source`, `standardization`은 저장 후 다시 읽어도 보존되어야 한다.

### OrientedBulk

conventional standard working Bulk를 기준으로 Miller 면을 만들고, legacy `inplane` 최소단위
reduction과 canonical frame 정렬까지 끝낸 3D periodic structure다.

중요한 frame 계약은 다음과 같다.

```text
a = (+|a|, 0, 0)
b = (b_x, +b_y, 0)
a × b = +z
c = (c_x, c_y, c_z), c_z > 0
PBC = TTT
```

`c_x`, `c_y`를 제거하는 단계가 아니다. `c_z > 0`만 요구한다.

### PrimitivePlane

ARCAS에서 termination이 이미 선택되어 z PBC가 끊겼지만 vacuum과 tiling은 아직 없는 구조다.

```text
PBC = TTF
0 ≤ frac_c ≤ 1  (wrap=False)
선택된 top endpoint = frac_c 1
bottom endpoint = frac_c 0 허용
```

legacy의 `prim_plane`은 아직 자르지 않은 3D periodic structure였으므로 ARCAS의
`PrimitivePlane`이 아니다. `respect_DB/oriented_bulk_lemat.db`가 legacy `prim_plane`을
OrientedBulk라는 새 이름으로 대응시킨 이유가 이것이다. 그 DB는 현재 ARCAS의 c-origin
canonicalization까지 끝난 출력도 아니다.

### Slab

PrimitivePlane에 목적별 repeat와 vacuum을 적용한 clean surface다.

- `purpose=adsorption`: x/y/z repeat, z repeat는 `c_z`
- `purpose=gamma`: x/y repeat 없음, z repeat는 adsorption과 같은 `c_z` (2026-08-06 변경)
- 최종 `cell[2] = (0, 0, z_spread + vacuum_A)`
- clean Slab PBC는 adsorption/gamma 모두 `TTT`
- 같은 PrimitivePlane에서 만든 adsorption/gamma Slab은 같은 `surface_id`를 유지

### AdsorbateSlab

부모 adsorption Slab 뒤에 Adsorbate 원자를 붙인 configuration 하나다. 부모 tag 0/1은
보존하고 흡착종 원자에는 tag 2를 붙인다. 최신 결정은 legacy 실제 계산 입력과 같은 `TTF`다.
부모 clean Slab은 `TTT`이므로 `E_slab`과 `E_adslab`의 z PBC가 다른 legacy 계약까지 현재는
의도적으로 보존한다.

## 6. 구조 생성 계보와 일치 범위

### 6.1 주요 계보

| 계보 | 위치 | 역할 |
|---|---|---|
| adslab_v1 | `/home/users/sihyun/03_GEN/06_AdslabPackage/adslab_v1` | 초기 Bulk/Miller/surface/adsorption 로직의 전신 |
| DB reconstruction | `/home/users/sihyun/03_GEN/17_DB_reconsturction` | double-shift 사건 복원, canonical frame, DB v2–v6 |
| 최신 PrimitivePlane→Slab | `17_DB_reconsturction/08_Codes_for_Junho/Codes_for_generated_prim_plane_terminated/prim_plane_slab.py` | adsorption slab의 최신 구조 생성 기준 |
| reference DB | `/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/respect_DB` | ARCAS 개발 중 존중할 legacy 구조·property 표본의 전체 모음 |

termination의 네 세대와 double-shift 사건은 `docs/decisions/TERMINATION_LINEAGE.md`와
`ARCAS_TEST/00_docs/shift_incident.md`를 반드시 함께 읽는다.

### 6.2 Bulk와 Miller: legacy를 계승한 부분

- 입력 Bulk를 conventional standard working cell로 바꾸어 Miller를 정의하는 방식은
  `adslab_v1` 계보를 따른다.
- Miller는 conventional standard cell basis로 통일한다.
- `(2,2,0) → (1,1,0)`처럼 GCD reduction한다.
- 대표 부호는 첫 non-zero 성분이 양수가 되도록 정규화한다.
- R-trigonal의 conventional/primitive Miller 변환은 Miller 열거와 Wulff가 같은 함수를 쓴다.
- space-group 판정 tolerance는 길이 0.1 Å, 각도 0.1°이며 YAML에서 변경 가능하다.

ARCAS에서 달라진 부분은 원본 Bulk를 보존하고 표준화를 명시적 메소드로 분리한 점,
working-cell 변환과 원자 lineage를 metadata로 기록한 점이다.

### 6.3 OrientedBulk reduction: 반드시 보존할 legacy invariant

최소단위 생성은 legacy의 `primitive_mode=inplane`만 남겼다. 다른 mode는 ARCAS에 흔적도
남기지 않는 것이 사용자 결정이다.

가장 위험한 invariant는 다음이다.

> reduced `new_a × new_b`는 원래 surface normal과 같은 방향이어야 한다. reduced cell의
> determinant를 무조건 양수로 만들면 안 된다.

원래 c가 surface normal과 반대일 때 올바른 reduced cell determinant가 음수일 수 있다.
상식적으로 determinant를 양수로 정리하면 surface normal이 뒤집힌다. 현재
`structures/orientation.py::_reduce_inplane`에는 이 경고와 부호 보존 로직이 있다.

그 다음 canonical frame에서 `c_z < 0`이면 **c basis vector만 반전**해 `c_z > 0`으로 만든다.
metadata 이름 `c_basis_reversed`는 surface top/bottom flip이 아니다. 이 로직을 `flip` 문자열
검색으로 지우면 canonical frame이 깨진다.

ARCAS만의 추가 규칙은 periodic c-origin canonicalization이다. legacy DB에는 적용된 적이 없다.
동일한 periodic structure를 c 방향으로 평행이동해도 termination rank가 재현되게 하려는
결정이다. 따라서 `respect_DB/oriented_bulk_lemat.db`와 byte-level 동일성을 목표로 하지 않는다.

### 6.4 Termination: 일부 계승, 핵심 ID 의미는 ARCAS 신규

legacy와 공통인 부분:

- 높이가 매우 가까운 절단 후보를 하나로 합친다.
- tolerance 기본값은 0.2 Å다.
- shift를 적용해 주기 구조를 자르고 최상단 endpoint를 명시한다.

단, 같은 `0.2 Å` 표기라도 계산식은 같지 않다. `adslab_v1`과 Junho scan 계보는
`0.2 / |c|`를 fractional tolerance로 만든 뒤 fractional c 차이를 비교했다. ARCAS는 원자의
Cartesian surface-normal height 차이를 Å 단위로 직접 비교하며, 위에서부터 대표 원자를 정한 뒤
그 대표 높이와 0.2 Å 이내인 뒤쪽 후보를 greedy하게 합친다. c가 기울어진 구조에서는 두 방식의
실효 tolerance가 다르므로 이 부분을 “legacy exact”라고 표현하지 않는다.

ARCAS에서 새로 정의한 부분:

- 모든 원자를 surface-normal Cartesian height 내림차순으로 먼저 정렬한다.
- tie-breaker는 wrapped fractional a, wrapped fractional b, atomic number 순이다.
- 자를 위치는 `termination.yaml`의 `scan` 규칙이 정한다. 기본은 **`mid_gap`** — 원자층 위가
  아니라 **층과 층 사이 중점**이다. 층 위에서 자르면 그 지점이 정의상 경계라, 부동소수
  잡음으로 같은 층이 위아래로 갈리는 반쪽 층이 생긴다(실측 50/50 불안정 → 0/50).
- `t_idx`는 구조 중복 제거 뒤 **자른 위치 오름차순 1..n 조밀 순번**이다. 자를 위치가 원자
  위가 아니므로 "대표 원자의 rank"라는 희소 번호는 성립하지 않는다 (2026-08-08 변경).
- `termination_ordinal`은 같은 값을 보관한다 (호환용).
- `surface_id` 접두어는 `surface_id_token`이며 기본 **`c`**다. legacy `t1`/`t2`와 뜻이 다르므로
  같은 문자를 재사용하지 않는다.
- `shift`는 부모 OrientedBulk에서 최상단이 될 층의 fractional c이며 `[0,1)`다.
- 구조적으로 중복인 termination은 다시 저장하지 않고 candidate audit에 이유를 남긴다.

legacy `term_idx`나 과거 임의 `t_idx`와 ARCAS `t_idx`를 같은 번호 체계로 간주하면 안 된다.
그러나 `respect_DB`의 기존 `surface_id`, `_tN`, `t_idx`, `term_idx`를 migration 과정에서
재번호화하는 것도 금지되어 있다. **기존 ID는 그대로 두고, 신규 ARCAS 정의와 legacy column의
의미 차이를 metadata/schema로 구분해야 한다.**

### 6.5 PrimitivePlane→Slab: 검증된 일치와 의도적 차이

1000개 표본 회귀 결과:

- adsorption Slab은 기존 DB와 1000/1000 material equivalent, repeat 1000/1000 일치
- gamma에 legacy `|c|` repeat를 적용하면 1000/1000 기존 규칙 재현 (이 값은 규칙 변경 전 기록)
- `c_z`와 `|c|`가 달라 gamma repeat가 바뀌는 표본이 118/1000 있었음
- 세 DB의 `surface_id`는 1000/1000 일치

결과 위치:

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/
dbv5_primitive_plane_to_slabs_1000_seed20260805_20260805/
```

현재 실제 코드는 adsorption/gamma 모두 `c_z`다(2026-08-06 변경). 아래 서술은 변경 전 기록이며,
일부 초기 문서는 두 purpose 모두 `c_z`라고
쓰여 있으므로 그대로 믿지 않는다.

## 7. Surface tagging 계보

현재 유일한 규칙은 Cartesian top-height 2.5 Å다.

```text
tag=1: z >= global z_max - 2.5 Å
tag=0: 그 외 clean slab 원자
tag=2: AdsorbateSlab의 흡착종 원자
```

adsorption과 gamma는 `configs/structures/surface_tagging.yaml`에서 각각 top/bottom을 독립적으로
설정한다. 현재 둘 다 top만 tag하고 bottom은 tag하지 않는다.

이 규칙은 archive `slab_lemat_ads_top8x2.db` 500개 무작위 표본에서 tag가 500/500 정확히
일치했다. 결과는 다음에 있다.

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/
surface_tagging_top25A_500_seed20260805_20260805/
```

Voronoi surface tagging은 사용자 결정으로 ARCAS에서 전량 폐기됐다. 코드, config와 문서에서
검색해도 나오지 않아야 한다. 과거 adslab 계보를 참고하더라도 다시 가져오지 않는다.

gamma legacy DB에는 tag가 저장되지 않았지만 ARCAS gamma Slab은 top tag를 붙인다. 이는
`legacy_gamma_tag_not_stored` 차이로 기록하고, gamma energy 자체에는 tag가 영향을 주지 않게 한다.

구조의 `is_flipped`, f0/f1 surface flip 기능도 폐기됐다. 현재 `c_basis_reversed`는 위에서 설명한
canonical c 부호 보정이고, adsorption provenance의 `normal_was_flipped`는 비정상 입력의
`a×b` 법선을 vacuum 쪽으로 보정했는지 기록하는 값이다. 둘 다 구조 termination의 surface flip
기능과 다르다.

## 8. Adsorbate와 reference energy

### 8.1 Adsorbate asset

`assets/databases/adsorbates/adsorbates.pkl`에는 86종이 있고 현재 record schema는 다음 4-tuple이다.

```text
(ASE Atoms, smiles, binding_indices, reaction_string)
```

과거 다섯 번째 `E_ref`는 제거됐다. no-D3 OC20 숫자가 D3 계산에 조용히 섞이는 문제를 막기
위해서다. `reaction_string`은 사람이 기준 반응을 읽기 위한 문서이므로 보존했다.

reference energy의 유일한 숫자 출처는
`assets/lookups/adsorbate_reference_energies.yaml`이다. calculation/campaign에서 숫자 하나를
직접 덮어쓰는 기능은 만들지 않는다.

### 8.2 CalculationMethod와 reference set

사용자는 `oc20` 또는 `oc20-d3` method ID만 선택한다. `CalculationMethodRegistry`가 모델,
modal, D3 설정과 호환 reference set을 함께 정한다.

- `oc20` → `oc20_no_d3_atom_refs_v1`
- `oc20-d3` → 내부 versioned set `rpbe_d3bj_rhe_refs_v1`

흡착종 reference는 SMILES 문자열 lookup이 아니라 실제 원소 조성을 합산한다. 예를 들어 OOH는
`2 × E_ref(O) + E_ref(H)`다. RPBE-D3 set은 현재 H/O만 제공하므로 C/N을 추정하지 않고 오류를
낸다.

reference set은 구조 속성이 아니다. 동일 AdsorbateSlab을 다른 method로 계산할 수 있으므로
method와 reference provenance는 Calculation/Run에 저장한다.

## 9. Adsorption site와 placement 계보

### 9.1 원본 계보

주요 원본은 다음 두 곳이다.

```text
/home/users/sihyun/03_GEN/06_AdslabPackage/adslab_v1/adsorbate_slab_config.py
/home/users/sihyun/03_GEN/14_tower_relax_v4/tower_relax_v4/
  tower_relax/tower_relax/relaxation/adsorbate_slab_config.py
```

ARCAS는 legacy의 `AdsorbateSlabConfig`처럼 생성자에서 site 탐색과 수백 배치를 한꺼번에 하지
않는다. 기능을 다음처럼 분리했다.

```text
sites.py          좌표만 탐색
placement.py      site 하나에 배치 하나
collision.py      법선 이동량 계산
sampling.py       여러 site/augmentation 순회와 seed 관리
deduplication.py  완성 구조의 SOAP 중복 제거
results.py        anomaly 결합과 best 선택
```

### 9.2 Heuristic site: legacy와 일치

- Slab tag 1을 pymatgen `surface_properties="surface"`로 명시한다.
- pymatgen이 surface atom을 다시 판정하게 두지 않는다.
- `AdsorbateSiteFinder.find_adsorption_sites(distance=0)`을 사용한다.
- `ontop`, `bridge`, `hollow`를 각각 기록하고 세 합집합이 `found["all"]`과 일치하는지 검사한다.
- legacy의 shuffle은 제거하고 `(site_type, x, y, z)` 순으로 결정론적 정렬한다.
- heuristic은 발견한 site를 전부 사용한다. 개수 제한은 상위 sampling 책임이다.

50개 DB 표본에서 heuristic 좌표가 50/50, 최대 오차 0 Å로 일치했다.

### 9.3 Random Delaunay site: 분포는 계승, 난수 계약은 변경

- surface 원자의 3×3 in-plane tile을 만들고 중앙 cell 원자 index와 좌표를 보존한다.
- tag 1의 xy로 Delaunay triangulation한다.
- 꼭짓점 하나 이상이 중앙 cell 원자인 삼각형만 남긴다.
- 삼각형마다 `ceil(2 × n_sites / n_triangles)`개를 `sqrt(U)` barycentric 공식으로 뽑는다.
- 중앙 cell 밖 점을 버리고 RNG로 섞은 뒤 필요한 수만 취한다.

50개 표본에서 Delaunay domain이 50/50 정확히 일치했다. random 좌표열 자체는 legacy 전역
`np.random` 대신 주입된 Generator를 쓰므로 byte-level 동일성을 요구하지 않는다.

현재 배치는 heuristic과 random_delaunay 모두 production legacy의
`random_site_heuristic_placement`처럼 선택한 binding atom을 site에 놓고, surface normal에서
20° cone 안으로 기울인다. 초기 ARCAS 문서 중 random을 COM anchor와 완전 3D rotation이라고 쓴
부분은 현재 코드보다 오래된 설명이다.

### 9.4 Collision 높이: 핵심 수학은 계승, edge case는 변경

legacy와 같은 핵심:

1. site가 cell 중앙에 오도록 slab과 adsorbate를 함께 평행이동
2. surface plane 투영상 충돌 가능한 slab–adsorbate 원자쌍 선택
3. 목표 거리 `r_slab + r_adsorbate + interstitial_gap_A`가 되는 normal 이동량을 `fsolve`
4. 모든 원자쌍 해의 최댓값 사용

ARCAS에서 바꾼 부분:

- collision용 복사본은 z PBC를 끄고 wrap한다. legacy TTT 입력의 z wrap이 흡착종을 반대편
  image로 감아 불필요하게 높이는 문제를 수정했다.
- `fsolve` 미수렴을 무시하지 않고 오류로 낸다.
- 후보쌍이 없을 때 legacy의 `scaled_normal=0` fallback 대신 오류를 낸다.
- 모든 해가 음수이면 최종 이동량 하한을 0으로 둔다.
- 최종 구조에서 covalent-radius clearance와 periodic-image overlap을 다시 검사한다.

단원자 50개 quick scan의 기존 분류는 legacy-equivalent 41개, z-PBC correction 3개,
negative-root 관련 2개, global top gate 거부 4개였다. 상세 자료:

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/
legacy_adsorption_scan_50_seed20260806_v2/
```

### 9.5 global top gate는 쓰지 않는다 (2026-08-06 삭제 완료)

한때 `AdsorbateSlab.validate()`가 *"모든 adsorbate 원자의 Cartesian z > 부모 Slab 전체 원자의
global z_max"* 를 요구했다. legacy `place_adsorbate_on_site`에는 그런 검사가 없고, ARCAS 초기
설계 프롬프트에서 추가된 방어 규칙이었다. stepped/high-index surface에서 낮은 terrace의 정상적인
tag 1 site를 거부해, quick scan 50건 중 legacy와 좌표가 **같은** 4건을 잘못 반려했다.

**삭제했다. 다시 넣지 말 것.** 겹침 판정은 아래가 담당한다.

- surface normal의 vacuum 방향 보정
- non-negative `scaled_normal_A`
- binding anchor가 선택한 local site에서 vacuum 반대 방향으로 이동하지 않았는지 확인
- covalent radius 기반 최종 slab–adsorbate clearance 검사와 periodic-image 검사
- relaxation 후 intercalation anomaly 판정 (code 3)

분자 전체가 global 최고점 위에 있어야 한다는, local adsorption과 무관한 조건으로 대체해서는
안 된다.

### 9.6 PBC: legacy 실제 계산 계약을 따름

- clean adsorption Slab DB: 전수 확인 결과 TTT
- legacy가 흡착종을 붙인 실제 configuration: `place_adsorbate_on_site`에서 TTF
- 현재 ARCAS AdsorbateSlab: TTF
- 현재 ARCAS clean Slab: TTT

따라서 legacy처럼 `E_slab(TTT)`과 `E_adslab(TTF)`를 빼는 혼합 PBC가 유지된다. 물리적으로
가장 아름다운 계약이라서가 아니라 기존 결과 재현을 우선한 명시적 결정이다. paired audit에서
TTT/TTF protocol 차이는 32개 구조에 대해 약 0.0467–0.0513 eV, 평균 약 0.0490 eV였다.

이 PBC 결정 전에 수행된 `reference_smoke_v1` adsorption 결과 일부는 ARCAS AdsorbateSlab이
TTT이던 시점의 계산이다. 현재 TTF protocol 검증 결과로 잘못 인용하지 않는다.

## 10. SOAP와 anomaly 계보

### 10.1 SOAP configuration dedup

legacy에서 보존한 정책:

- tag 2 원자 중 tag 1 표면과 직접 Cartesian 거리가 가장 가까운 원자를 SOAP 중심으로 사용
- DScribe SOAP periodic descriptor
- cutoff 4.0 Å, radial basis 6, angular degree 3
- cosine distance 0.001 이하를 greedy duplicate로 제거
- heuristic 부족분을 random 목표 수에 더함
- random pool 3배, 최대 4회

모든 값은 `configs/adsorption/sampling.yaml`에 있다. 고유 후보가 부족해 count fallback을 쓰면
`soap_fallback_without_dedup=true`로 기록한다. fallback을 dedup 성공처럼 숨기지 않는다.

### 10.2 Anomaly code 0–4

code 1–3은 adslab/LeMAT production 계보, code 4는 fairchem
`DetectTrajAnomaly.has_surface_changed()` 계보다.

| code | 의미 | 현재 ARCAS / `property_adsorption` 규칙 |
|---:|---|---|
| 0 | normal | 아래 이상 없음 |
| 1 | dissociated | 초기 bond `< 1.25 × covalent radii 합`, 최종 `> 1.5 × 합` |
| 2 | desorbed | 모든 tag 2 z가 최종 최고 tag 1 z보다 1.5 Å 초과 위 |
| 3 | intercalated | 최저 tag 2 z가 최저 tag 1 z보다 0.8 Å 초과 아래 |
| 4 | surface reconstructed | clean slab reference와 최종 tag 0/1 연결성 변화; normal/1.5배 cutoff 비교 |

여러 anomaly가 동시에 생기면 모두 기록하고, legacy 번호 우선순서에서 가장 작은 것을
`primary_code`로 쓴다. best configuration 선택에서는 code 1–4를 모두 제외한다. max-step
미수렴은 anomaly가 아니며 기본 best 선택에서 제외하지 않는다. 엄격한 campaign만
`require_converged=True`를 사용한다.

code 4의 최선 reference는 같은 method로 별도 relaxation한 clean Slab 최종 구조다. 없을 때만
초기 AdsorbateSlab의 tag 0/1 부분을 fallback으로 사용하고 그 출처를 기록한다.

`property_adsorption.parquet`의 seed 20260806, 1000 slab 표본에서 code 2 비율은 전체 config 기준
H 7.06%, O 5.37%, OH 16.01%, OOH 5.87%였다. `-1` failure/padding을 제외한 평가 완료 config만
보면 O 5.38%, OH 16.27%, OOH 8.02%다. 이 수치는 대략적인 legacy 데이터 진단값이지 새로운
anomaly threshold를 정하는 근거로 사용하지 않는다.

## 11. 계산 실행 계보와 현재 계약

세 기본 task 이름은 다음과 같다.

```text
single_point_without_forces
single_point_with_forces
relaxation
```

### Energy-only

legacy 대량 gamma 계산의 최적화를 계승했다.

- SevenNet `force_output` module 제거
- `torch.no_grad()` 사용
- FlashTP 유지
- 정상 경로에서 `gc.collect()`를 호출하지 않음
- OOM 재시도 직전에만 gc와 CUDA cache 정리

### With-forces와 relaxation

- force task는 모든 원자의 raw force를 저장한다.
- mobility mask는 raw force를 0으로 만드는 용도가 아니다.
- relaxation 수렴은 움직일 수 있는 원자만의 force로 판정한다.
- fixed-cell ASE BFGS, 기본 `fmax=0.03 eV/Å`, `max_steps=100`, `maxstep=0.2 Å`, `alpha=70`
- trajectory는 step 0, YAML interval step과 마지막 step을 저장한다.
- 100 step에서 끝나도 결과를 버리지 않고 `unconverged`로 저장한다.

tag 기반 mobility 의미:

- `adsorbate_only`: tag 2만 이동
- `surface_only`: tag 1만 이동
- `surface_and_adsorbate`: tag 1과 2 이동
- `all`, `none`, `custom` 지원

### RPBE-D3 calculator

- batch energy/force는 SevenNet 결과와 torch-dftd3 결과를 명시적으로 합산한다.
- ASE relaxation은 legacy처럼 `ase.calculators.mixing.SumCalculator([SevenNet, D3])`를 쓴다.
- torch-dftd batch도 SevenNet과 같은 chunk size로 잘라야 상위 OOM retry가 실제 D3 memory를
  줄일 수 있다.

RTX 6000 Ada 48 GB profile은 `assets/lookups/execution_batch_profiles.yaml`에 있다. RPBE
energy-only 일부는 production 검증값이지만 RPBE-D3 energy/force profile에는
`initial_unvalidated`가 남아 있다. profile을 비슷한 method에서 자동 fallback하지 않는다.
특히 TTF D3와 큰 원자수 bucket은 실제 GPU OOM 회귀를 다시 해야 한다.

### Calculation/Run과 저장

Calculation은 의도한 작업이고 Run은 실패·재시도를 포함한 실제 시도다.

```text
calculation_id =
{structure_id}__{full_task_name}__{case_id}__{method_id}__{protocol_id}

run_id = {calculation_id}__r01
```

문자열만 정보원이 되지 않도록 각 field를 Parquet column으로도 저장한다. 영구 저장에는 중앙
registry가 부여한 `run_number`가 필수다. calculation과 trajectory는 개별 run 디렉터리가 아니라
partitioned Parquet part로 저장한다.

## 12. Gamma와 Wulff

gamma 식은 대칭 slab 두 표면을 전제로 한다.

```text
gamma = (E_slab - N_slab × E_bulk_per_atom) / (2 × area)
```

Bulk와 Slab energy는 같은 CalculationMethod로 계산해야 한다. Wulff는 각 Miller에서 positive
finite gamma 최솟값을 대표로 고르고, tie tolerance 안의 termination provenance를 함께 남긴다.
R-trigonal은 conventional→primitive 변환을 명시적으로 처리한다.

실제 RPBE smoke 결과:

- Bulk 50개 원자당 energy 최대 오차 `9.54e-7 eV`
- gamma Slab 50개 energy 최대 오차 `6.10e-5 eV`
- gamma 최대 오차 `1.89e-5 J/m²`
- ARCAS termination 64개, legacy 83개
- stable/unstable Miller 판정 전부 일치
- `gamma_min_in_miller`, `gamma_hull`, `gamma_hull_neighbors` 최대 오차는 모두 약 `1e-5 J/m²`

termination 수 차이는 ARCAS의 canonical c-origin, `mid_gap` scan과 중복 제거가
legacy 열거와 다르기 때문이다. stable facet 결과가 맞는다는 사실과 termination 전체가 같은
것은 구분해야 한다.

결과 위치:

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/test_DB/
simulation_results/reference_smoke_v1/analysis/
```

## 13. Storage와 reference DB를 다루는 원칙

- 구조 저장 순서는 부모부터다: Bulk → OrientedBulk → PrimitivePlane → Slab.
- 저장된 `StructureConfig` snapshot으로 YAML 변경 후에도 생성 당시 객체를 복원한다.
- `get_parent()`는 바로 위 부모, `get_root_bulk()`는 생성 당시 원본 Bulk를 회수한다.
- AdsorbateSlab 대량 좌표를 모두 중복 저장하지 않고 placement provenance와 exact parent
  fingerprint를 manifest에 저장해 재생성한다.
- calculation raw result와 derived property를 같은 table 의미로 섞지 않는다.
- 신규 part나 기존 ID를 조용히 덮어쓰지 않는다.
- 임시 파일에 먼저 쓰고 다시 읽어 검증한 뒤 `os.replace`로 원자적으로 교체한다.

`respect_DB`에 대한 금지 사항:

- `surface_id`, `_tN`, `t_idx`, `term_idx`를 바꾸지 않는다.
- metadata 이름을 ARCAS 용어로 바꾸더라도 원자, cell, PBC, tag, energy를 바꾸지 않는다.
- canonicalization을 metadata rename에 섞지 않는다.
- 대용량 전체 migration이 급한 코드 구현보다 우선하지 않는다. 보류된 rename은 README에 기록한다.
- `oriented_bulk_lemat.db`를 현재 ARCAS OrientedBulk의 exact output이라고 가정하지 않는다.

## 14. 현재 문서에서 주의할 오래된 설명

새 AI는 다음 충돌을 알고 있어야 한다.

> 해결됨(2026-08-06): 문서 간 gamma z repeat 서술 불일치를 정리했고, 이어서 사용자가 gamma
> 기준 자체를 legacy `|c|`에서 물리적으로 옳은 `c_z`로 변경했다. 현재 코드와 모든 문서는
> adsorption/gamma 모두 `c_z`로 일치한다. ARCAS gamma slab은 `slab_gamma_v4.db`와 의도적으로
> 다르며 byte 호환을 목표로 하지 않는다.

1. `legacy_adsorption_scan_50.../summary.json`과 REPORT는 실행 당시 ARCAS final PBC가 TTT였다고
   기록한다. 이후 결정으로 현재 코드는 TTF다. 역사적 결과 파일을 덮어쓰지 말고 새 회귀를 만든다.
2. `builder_version` metadata가 OrientedBulk와 termination에 남아 있다. 사용자는 Slab metadata에
   builder/rule version을 넣지 않기로 했다. 새 계층에 버전 필드를 무분별하게 확장하지 말고,
   기존 필드를 정리할 필요가 있으면 먼저 범위를 확인한다.
3. `t_idx`를 **희소**(대표 원자의 candidate rank)라고 쓴 옛 서술이 있으면 폐기본이다. 2026-08-08에
   **조밀 순번 1..n**으로 바뀌었고 `surface_id` 접두어도 `t` → `c`가 됐다.

기존 문서의 잘못된 부분을 조용히 현재 사실처럼 인용하지 않는다. 수정할 때는 역사적 검증 결과와
현재 계약을 구분한다.

## 15. 새 개발 AI가 바로 이어서 해야 할 우선 검토

### 우선순위 1: adsorption end-to-end 재검증

현재 TTF AdsorbateSlab, anomaly code 0–4와 SOAP dedup을 모두 포함하여 다음을 다시 비교한다.

1. 부모 slab 좌표/cell/tag exact 여부
2. heuristic 및 random Delaunay site domain
3. placement 좌표와 clearance
4. mobility `adsorbate_only`
5. SevenNet + D3 calculator와 reference energy
6. relaxation 후 anomaly
7. anomaly 제외 후 best configuration
8. SOAP dedup 전후 후보 수와 선택 provenance

기존 32개 smoke adsorption energy는 전체 legacy best와 단순 비교한 것이며, 같은 configuration의
정답 비교가 아니다. 동일 좌표·동일 PBC·동일 method의 paired comparison을 먼저 만든다.

### 우선순위 2: production orchestration

재사용 가능한 단위 기능은 상당 부분 있지만, production 전체를 연결하는 workflow/campaign 계층은
아직 완성본이 아니다. 특히 다음이 필요하다.

- placement → relaxation → anomaly → best → E_ads의 명시적 workflow
- clean slab reference calculation 재사용과 code 4 연결
- 중앙 calculation/run 번호 할당과 재시도 정책
- failure shard, checkpoint와 최종 property aggregation
- 대량 calculation의 atomic claim/commit 정책
- config snapshot과 artifact checksum이 끝까지 이어지는지 검증

tower_relax의 동시성·claim/commit 구조를 참고할 수 있지만, 과거 package 전체를 복사하지 않는다.

### 우선순위 3: GPU profile 실증

- RPBE-D3 TTF energy/force의 torch-dftd memory
- 큰 natoms bucket의 OOM retry
- SumCalculator relaxation의 worker 수와 peak VRAM
- FlashTP device pinning
- energy-only force-head 제거가 실제로 적용됐는지

검증 후 `validation_status`와 provenance를 업데이트하며, 검증되지 않은 값을 production 확정값처럼
바꾸지 않는다.

## 16. 변경 작업 전후 체크리스트

### 작업 전

- 이 변경은 legacy 일치 항목인가, 의도적 ARCAS 개선인가?
- 실제 DB를 만든 production 설정을 확인했는가?
- 결과를 바꾸는 물리 상수나 tolerance가 src에 들어가지는 않는가?
- 이미 같은 기능을 가진 module이 있는가?
- 기존 `surface_id`나 `t_idx`를 재해석하거나 재번호화하지 않는가?
- Voronoi, surface flip, 불필요한 primitive mode를 되살리지 않는가?
- `c_basis_reversed`를 surface flip으로 오해하지 않았는가?

### 작업 후

- public API에 쉬운 한국어 input/output/기능 설명이 있는가?
- 같은 immutable config를 전달할 수 있는가?
- random 결과를 provenance만으로 exact rebuild할 수 있는가?
- 실패나 fallback이 별도 status/metadata로 보이는가?
- unit test뿐 아니라 해당 legacy reference DB 회귀를 수행했는가?
- 역사적 결과 파일을 덮어쓰지 않고 새 결과 디렉터리를 만들었는가?
- 어떤 점이 legacy와 같고 다른지 문서를 함께 갱신했는가?

## 17. 반드시 먼저 읽을 파일

설계와 계보:

```text
docs/decisions/TERMINATION_LINEAGE.md
docs/decisions/ADSORPTION_LEGACY_COMPATIBILITY.md
docs/architecture/STRUCTURE_PIPELINE.md
docs/architecture/ADSORPTION_COMPONENTS.md
docs/architecture/CALCULATION_METHODS_AND_REFERENCES.md
docs/architecture/CALCULATION_EXECUTION.md
docs/architecture/WORKFLOWS.md
```

현재 실제 계약:

```text
configs/structures/*.yaml
configs/adsorption/*.yaml
configs/methods/calculation_methods.yaml
configs/calculations/execution.yaml
configs/properties/gamma_wulff.yaml
configs/properties/electrocatalysis.yaml
assets/lookups/adsorbate_reference_energies.yaml
assets/lookups/execution_batch_profiles.yaml
resources/artifacts.yaml
```

legacy 원본:

```text
/home/users/sihyun/03_GEN/06_AdslabPackage/adslab_v1/
/home/users/sihyun/03_GEN/14_tower_relax_v4/tower_relax_v4/
/home/users/sihyun/03_GEN/17_DB_reconsturction/08_Codes_for_Junho/
  Codes_for_generated_prim_plane_terminated/prim_plane_slab.py
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/respect_DB/README
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/ARCAS_TEST/00_docs/shift_incident.md
```

검증 결과:

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/
  dbv5_primitive_plane_to_slabs_1000_seed20260805_20260805/
  surface_tagging_top25A_500_seed20260805_20260805/
  legacy_adsorption_scan_50_seed20260806_v2/
  test_DB/simulation_results/reference_smoke_v1/analysis/
```

## 18. 2026-08-18 추가: electrocatalysis 완료 계약

이 기능은 legacy slab 생성이나 adsorption relaxation을 바꾸지 않는다. 이미 계산·선택된
흡착에너지 네 값을 소비하는 downstream property/workflow다.

```text
H/O/OH/OOH E_ads
 → correction별 G_ads = E_ads + G_corr
 → HER/OER/ORR × solv/nonsolv 과전압과 반응 경로
 → electrocatalysis_result.yaml + free_energy_diagram.png
```

### 계층과 단일 책임

- `configs/properties/electrocatalysis.yaml`: `schema_version: 3`; `user_provided` 보정값,
  평형전위, 수치 허용오차와 그림 스타일
- `properties/property_config.py`: immutable `ElectrocatalysisConfig`
- `properties/electrocatalysis.py`: HER/OER/ORR 수식, `ReactionFreeEnergyPath`,
  `ElectrocatalysisResult`
- `workflows/electrocatalysis_run.py`: 공개 `run_electrocatalysis()`, YAML 저장과 3×2 그림

workflow에는 전기화학 수식을 복제하지 않는다. OER은 표준 4전자 associative 경로를 한 번
정의하고 ORR은 상태 에너지와 전위 기울기를 정확히 역변환한다. HER의 `|G_H|`는 CHE 기반
열역학적 descriptor이지 kinetic overpotential이 아니다.

### 현재 공개 계약

- 입력은 같은 method와 같은 adsorbate reference set에서 얻은 `O`, `OH`, `OOH` 흡착에너지(eV)를
  반드시 가진 mapping이다. `H`는 선택이며 없으면 HER만 빠진다(2026-10-16).
- 출력은 (HER/)OER/ORR × solv/nonsolv의 과전압(V)과 자유에너지 경로다. H가 있으면 여섯, 없으면 넷.
- `result.overpotentials()`로 존재하는 과전압을, `result.path("oer", "solv")`처럼 한 경로를 조회한다.
- 한 경로는 0 V 상태·단계 자유에너지, 전위 기울기, PDS, limiting potential과 지정 전위의
  상태 자유에너지를 제공한다.
- 출력 디렉터리에 결과 YAML이나 PNG가 이미 있으면 덮어쓰지 않고 중단한다.

### 그림 계약

한 장의 그림에서 행은 HER/OER/ORR, 열은 solv/nonsolv다. 상태 에너지는 수평 실선, 일반 연결은
점선, `U = 0 V`는 검은색, 평형전위는 주황색이다. OER/ORR 평형전위의 PDS 연결만 빨간 반응
방향 화살표로 표시하며 transition-state barrier를 의미하지 않는다. HER/OER 설명문은 왼쪽 위,
ORR은 왼쪽 아래에 두고 limiting potential은 과학적 아래첨자 `$U_{\mathrm{L}}$`로 표시한다.

2026-08-18 현재 전체 test suite는 `multi` 환경에서 264개가 통과했다. 전기화학 수치, OER↔ORR
역경로, 이상적 촉매의 0 V 과전압, 전위 의존성, 결과 저장, PDS 화살표 방향과 overwrite 방지가
unit test로 고정되어 있다. 공식·API·그림의 단일 상세 기준은
`docs/architecture/WORKFLOWS.md` §6이다.

## 19. 마지막 당부

ARCAS에서 “clean”은 코드 줄 수가 적다는 뜻만이 아니다. 하나의 이름이 하나의 의미를 갖고,
결과를 만든 규칙을 다시 설명하고 재생성할 수 있으며, legacy와 다른 곳을 숨기지 않는 상태가
clean한 설계다.

새 기능을 빠르게 가져오는 것은 괜찮다. 다만 legacy 파일을 통째로 복사해 mode와 fallback까지
되살리는 방식은 이 프로젝트의 방향과 맞지 않는다. 작은 책임 단위로 다시 작성하고, 실제로
필요한 경로만 남기며, 물리 결과가 달라지는 지점은 반드시 사용자에게 먼저 드러낸다.
