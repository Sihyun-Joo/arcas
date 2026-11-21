# ARCAS 구조 생성 결정 목록

> 이 문서는 `Bulk → OrientedBulk → SlabUnit → Slab` 구현 전에 사용자와 합의한
> 사항과 남은 선택을 구체화한다. `확정`으로 표시되지 않은 규칙은 AI가 임의로 구현하지 않는다.

## 1. 이미 확정된 사항

- primitive cell과 conventional cell 입력을 모두 지원한다.
- Miller index는 ID 문자열에서 파싱하지 않고 별도 metadata로 저장한다.
- 구조 계보는 `Bulk → OrientedBulk → SlabUnit → Slab`이다.
- `SlabUnit`부터 `surface_id`를 가진다.
- termination candidate의 **원자 순위**는 OrientedBulk의 모든 원자를 대상으로 계산한다.
- 현재 절단 규칙은 `mid_gap`이며 0.01 Å보다 넓은 층간 틈의 중점에서 자른다.
  `layer_top`의 0.2 Å legacy 높이 병합 및 최상층 원자군/audit용 0.2 Å와 구분한다.
- `t_idx`는 저장된 termination의 **조밀한 순번 1..n**이다 (자른 위치 오름차순, T2).
  2026-08-08 이전의 희소 "원자 후보 순위"는 폐기했다.
- `surface_id`의 termination 접두어는 `surface_id_token`(기본 `c`)이며 legacy `t`와 구분한다.
- candidate는 표면 법선 방향 Cartesian 높이를 기준으로 위에서 아래로 검사한다.
- `t_idx`는 1부터 시작한다.
- `shift`는 부모 OrientedBulk의 절단 위치 fractional c다 (현재 `mid_gap`에서는 층간 중점).
- OrientedBulk는 termination 선택 전의 PBC `TTT` 구조다.
- SlabUnit은 termination 선택 후의 PBC `TTF` slab 생성 단위이며 추가 vacuum을 넣지 않는다.
  계산 목적별 반복·면내 tiling 전 단위이며 여러 원자층을 포함할 수 있다.
- 현행 이름은 `OrientedBulk` / `oriented_bulk`, `SlabUnit` / `slab_unit`이다.
  초기 legacy `prim_plane`은 OrientedBulk, `prim_plane_terminated` 및 구 ARCAS
  `PrimitivePlane`은 SlabUnit이다 (2026-10-17 사용자 승인). 원본 데이터와 과거 기록은 보존한다.
- adsorption Slab은 x/y/z tiling과 vacuum을 적용한다.
- gamma Slab은 x/y tiling 없이 z tiling과 vacuum을 적용한다.
- adsorption/gamma Slab 모두 최소 두께 반복 수를 surface-normal Cartesian height인 `c_z`로
  계산한다. legacy gamma의 `|c|` 기준은 2026-08-06에 폐기했다.
- 최종 Slab의 c는 두 purpose 모두 `(0, 0, z_spread + vacuum_A)`인 순수 +z 벡터다.
- 부모 구조로의 기본 역방향 기능은 provenance를 이용한 원본 조회다.

## 2. Bulk에서 정해야 할 것

### B1. 입력 bulk를 자동으로 표준화할 것인가 — 확정

선택지:

1. 입력을 즉시 conventional standard cell로 바꾼다.
2. 입력을 즉시 primitive standard cell로 바꾼다.
3. 입력 구조를 그대로 보존하고, 표준화는 명시적 메소드로만 수행한다.

**확정: 3번. 입력 Bulk는 그대로 보존한다.**

이유:

- primitive와 conventional을 모두 지원한다는 요구와 가장 잘 맞는다.
- 사용자가 전달한 구조가 생성자 안에서 조용히 바뀌지 않는다.
- Miller index가 어느 cell basis를 기준으로 하는지 명확히 기록할 수 있다.

예상 API:

```python
bulk = Bulk(atoms, bulk_id="mp-103", cell_type="primitive")
conventional = bulk.to_conventional()
primitive = bulk.to_primitive()
```

primitive/conventional 변환은 사용자가 명시적으로 호출하는 메소드로만 수행한다.

### B2. `bulk_id`가 없는 입력을 허용할 것인가 — 확정

선택지:

1. `bulk_id`를 항상 필수로 요구한다.
2. ID 없이 임시 객체를 허용하되 DB 저장 전에는 반드시 부여한다.

**확정: 2번.** 메모리에서 시험하는 `Bulk`는 `bulk_id=None`을 허용한다. 다음 경계에서는
반드시 ID를 요구하고 없으면 오류로 중단한다.

- Bulk를 영구 DB에 저장할 때
- `surface_id`를 만들 때
- 영구 atom UID를 만들 때

즉 ID가 없는 임시 Bulk로 구조 알고리즘을 시험할 수는 있지만, 출처를 특정할 수 없는 surface를
영구 저장할 수는 없다.

### B3. Bulk 생성 시 기본 validation

추천 기본 조건:

- 원자가 하나 이상 존재
- cell rank가 3
- cell volume이 양수
- PBC가 `[True, True, True]`
- NaN/inf 좌표가 없음
- 같은 위치에 완전히 중복된 원자가 없음

**확정: 잘못된 PBC는 자동 수정하지 않고 오류로 중단한다.** 자동 수정은 사용자의 입력 실수를
숨길 수 있기 때문이다.

### B4. primitive/conventional 정보의 표현 — 확정

추천 필드:

```text
cell_type: primitive | conventional | unknown
standardization: input | spglib_primitive | spglib_conventional
symprec_A: space-group 판정의 Cartesian 길이 tolerance
angle_tolerance_deg: space-group 판정의 격자각 tolerance
```

**확정: 사용자 또는 입력 DB가 cell type을 알고 있으면 명시한다.** 모르면 `unknown`을 허용한다.
symmetry 도구가 추정한 값은 사용자 제공값처럼 취급하지 않고 `cell_type_source=detected`로 구분한다.

### B5. 입력 형식과 DB 로딩 책임 — 확정 및 구현

추천 책임 분리:

```text
Bulk(atoms, ...)                # 구조 객체 생성
read_structure(path)            # VASP/extxyz 등 파일 읽기
structure_repository.get(id)    # DB 읽기
```

**확정 및 구현: `Bulk` 생성자는 ASE `Atoms`와 구조 metadata만 받는 순수 객체로 두고, DB 경로와
row ID 처리는 `AseBulkRepository`가 담당한다.**

DB를 생성자에 직접 받는 방식은 `Bulk(db_path=..., row_id=...)` 한 줄로 쓸 수 있다는 장점이 있다.
그러나 생성자가 파일 I/O까지 하면 다음 문제가 생긴다.

- `Bulk(atoms=...)`와 `Bulk(db=..., row=...)`라는 서로 다른 생성 경로가 한 클래스에 섞인다.
- 객체 생성이 느린 I/O, 파일 잠금, row 부재 등의 이유로 실패할 수 있다.
- ASE DB 이외의 Parquet, API, 메모리 fixture를 지원할수록 생성자 조건문이 커진다.
- domain object 테스트가 실제 DB 파일에 의존하기 쉽다.
- `bulk_id`, ASE row id, 외부 DB key 중 무엇이 객체 identity인지 흐려진다.

권장 사용법은 다음과 같다.

```python
bulk = Bulk(atoms, bulk_id="lemat-123")
bulk = bulk_repository.get("lemat-123")
bulk = read_bulk_from_ase_db(path, row_id=123)
```

뒤의 두 함수가 DB를 읽은 다음 첫 번째 순수 생성자를 호출한다. 필요하면 편의 classmethod
`Bulk.from_db(...)`를 얇게 제공할 수 있지만, 핵심 DB 로직은 repository에 둔다.

### B6. symmetry tolerance — 확정

```yaml
symprec_A: 0.1
angle_tolerance_deg: 0.1
```

spglib/pymatgen space-group 분석의 길이 tolerance는 0.1 Å, 각도 tolerance는 0.1°를
기본값으로 사용한다. 두 값 모두 `configs/structures/bulk.yaml`에서 변경할 수 있으며,
Bulk primitive/conventional 표준화와 orientation 과정의 space-group 판정이 같은 값을
사용한다. Pymatgen의 기본 각도 tolerance에 암묵적으로 의존하지 않는다.

이 두 값은 termination 높이 병합과 surface 높이 기준과 서로 다른 설정이다.

## 3. OrientedBulk에서 정해야 할 것

### O1. Miller index 기준 cell

같은 물리적 면도 primitive와 conventional reciprocal basis에서는 다른 Miller index 표현을 가질 수
있다. 따라서 다음을 저장해야 한다.

```text
miller: (h, k, l)
miller_basis_structure_id: Miller index를 정의한 Bulk ID
miller_basis_cell_type: primitive | conventional
```

기존 `adslab_v1` 계보는 입력 Bulk를 `SpacegroupAnalyzer`의 conventional standard structure로
먼저 바꾼 다음 Miller index를 생성했다. 따라서 기존 DB의 Miller index는 사실상 **conventional
standard cell basis**다. trigonal 구조는 내부 symmetry 비교를 위해 primitive basis로 변환했지만,
최종 반환 Miller index는 다시 conventional 표현을 사용했다.

새 ARCAS에서는 Bulk 원본을 보존하되, OrientedBulk 생성 시 conventional standard cell을 별도의
작업 구조로 만들어 기존 Miller 의미를 유지할 수 있다.

추천:

```text
Bulk 객체: 사용자가 넣은 원본 그대로 보존
Miller 기준: conventional standard working cell
metadata: 원본 → conventional 변환행렬과 기준 cell ID 저장
```

**확정: 기존 계보와 같은 conventional standard cell basis를 새 canonical Miller 기준으로
사용한다.** 입력 Bulk 원본은 그대로 보존하고 변환 provenance를 기록한다.

### O2. Miller index 정규화 — GCD reduction 확정

예:

```text
(2, 2, 0) → (1, 1, 0)
```

기존 `adslab_v1`은 모든 Miller vector를 최대공약수로 나눴다. DB_v5의 Miller index 49종을
확인한 결과 최대공약수로 더 줄일 수 있는 vector는 0개였다.

기존 DB의 대표 부호는 다음 패턴을 가진다.

```text
첫 번째 non-zero 성분이 항상 양수
(0, 0, 1)
(0, 1, -2)
(1, -2, 1)
```

49종 중 `(h,k,l)`과 `(-h,-k,-l)`이 동시에 들어 있는 경우는 0개였다. 기존 코드는 symmetry
operation으로 같은 family를 제거했고, 양수부터 시작하는 열거 순서 때문에 위 대표 부호가 사실상
선택되었다. 새 코드에서는 열거 순서의 우연에 맡기지 않고 **첫 번째 non-zero 성분을 양수로 만든다**는
규칙을 명시하는 편이 재현성이 높다.

**확정: 모든 Miller index에 최대공약수(GCD) reduction을 적용한다.**

```text
(2, 2, 0) → (1, 1, 0)
(3, 0, -3) → (1, 0, -1)
```

확정된 추가 규칙:

- 대표 부호는 첫 non-zero 성분을 양수로 고정한다.

GCD reduction은 같은 방향을 가리키는 정수배 Miller를 하나로 쓰는 규칙이다. 예를 들어 `(2,2,0)`과
`(1,1,0)`은 동일한 면 방향이므로 더 짧은 `(1,1,0)`만 canonical 값으로 저장한다. 이것은 면의
위·아래 방향을 합치는 규칙이 아니다.

### O3. Miller index를 자동 열거할 것인가

두 사용 방식을 모두 지원할 수 있다.

```python
bulk.orient((1, 1, 0))                 # 사용자가 한 면 지정
bulk.enumerate_orientations(max_hkl=2) # 대칭적으로 distinct한 면 자동 생성
```

여기서 "직접 지정"은 사용자가 `(1,1,0)` 하나를 주면 그 면 하나만 만드는 기능이다. "자동 열거"는
예를 들어 `max_hkl=2`를 주면 가능한 Miller들을 만든 뒤 결정 대칭으로 같은 family를 제거하여 여러
면을 한꺼번에 반환하는 기능이다. 후자는 전체 surface DB 구축에 필요하지만 symmetry와 대표 부호
정책까지 함께 검증해야 한다.

**첫 구현은 직접 지정 API `bulk.orient(miller)`로 확정하여 구현했다.** 자동 열거는 직접 지정
builder를 호출하는 별도 함수 `enumerate_distinct_millers(...)`로 다음 단계에 추가한다.

### O4. OrientedBulk 생성 알고리즘 계보

사용자가 확정한 목표 단계는 다음과 같다.

```text
adslab_v1 방식으로 Miller-oriented bulk 생성
→ adslab_v1의 기존 primitive_plane에 해당하는 최소단위 깍둑썰기
→ canonicalization
→ 새 ARCAS의 OrientedBulk 완성
```

최소단위 깍둑썰기는 legacy 기본 계보인 **`inplane`** 규칙으로 고정한다. 실제 LeMAT DB 3개 행과
`(001)/(110)/(111)` CPU 표본에서
새 구현과 legacy `inplane`의 atom 수, cell length와 volume이 일치했다. 전체 DB 생성 전에는 더 큰
회귀 표본으로 확대 검증한다.

### O5. 좌표계 canonicalization — 확정

v4 및 최신 `prim_plane_slab.py`의 기존 계약:

```text
a = (+|a|, 0, 0)
b = (b_x, +b_y, 0)
a × b = +z
c_z > 0
```

이 기존 계약에서는 c의 x/y 성분을 허용한다. 즉 c는 기울어져 있어도 법선 방향 성분이 양수면
통과한다.

사용자가 요구한 의미는 c의 x/y 성분 제거가 아니라 **`c_z > 0` 보장**이다. 따라서 기존 v4
계약을 그대로 사용한다.

```text
a = (|a|, 0, 0)
b = (b_x, b_y>0, 0)
a × b = +z
c = (c_x, c_y, c_z>0)
```

c는 oblique일 수 있다. canonical rotation 후 `c_z < 0`이면 c basis vector에 -1을 곱해
`c_z > 0`으로 만든다.

주기적인 OrientedBulk에는 물리적인
"맨 위"가 없다. fractional c가 `(0.1, 0.4, 0.8)`인 구조를 c 방향으로 0.3만큼 평행이동하고 wrap하면
`(0.4, 0.7, 0.1)`이 된다. 물리적으로 같은 bulk인데 숫자상 최상단 원자와 `t_idx`가 달라질 수 있다.

- 부모 원점 계승: 구현이 단순하고 같은 저장 객체에서는 재현되지만, 평행이동된 동등 입력에는
  invariant하지 않다.
- canonical c-origin: 모든 cyclic translation 중 하나를 정해 같은 물리 구조가 같은 원자 후보
  순서를 갖게 한다. 대신 원자·원점 canonicalization 규칙이 더 필요하다.

**확정 및 구현: canonical c-origin을 사용한다.** 각 atomic fractional c를 원점 후보로 삼고,
각 후보의 species와 상대 fractional coordinate signature 중 사전식 최소값을 선택한다. 입력 원자
배열 순서는 바꾸지 않는다.

### O6. 변환 provenance — 확정 및 구현

추천 저장 정보:

```text
bulk_id
oriented_bulk_id
miller
miller_basis_structure_id
bulk_to_oriented_transform
rotation_matrix
builder_version
```

transformation은 orientation 정수 lattice transform, reduction transform과 Cartesian rotation으로
나눠 저장한다.

- `lattice_transform`: 원본 cell을 몇 번 반복하고 어떤 정수 basis로 다시 잘랐는지 표현한다.
- `cartesian_rotation`: 만들어진 cell 전체를 ARCAS의 +z frame으로 돌린 순수 공간 회전이다.

둘을 하나의 float 행렬로 합치면 "결정 격자 basis가 바뀐 것"과 "같은 구조를 강체 회전한 것"을
구분하기 어렵다. 별도 저장은 부모 회수, atom mapping 검증과 수치 오차 진단에 유리하며 사용자가
평소 직접 다룰 필요는 없다.

## 4. Termination 생성에서 정해야 할 것

### T1. 원자 후보의 전체 정렬 순서 — 확정

OrientedBulk 원자는 다음 key로 위에서 아래까지 결정론적으로 정렬한다.

```text
1. surface-normal Cartesian height: 내림차순
2. wrapped fractional a: 오름차순
3. wrapped fractional b: 오름차순
4. atomic number: 오름차순
```

**확정: 위 tie-breaker를 사용한다.** 여기서 생긴 1-based 원자 순위를 termination 후보의
`candidate_rank`로 사용한다.

### T2. 같은 높이 후보와 조밀 `t_idx` — 확정 (2026-08-08 변경)

현재 `scan: mid_gap`은 법선 높이 간격이 `scan_tolerance_A.mid_gap=0.01 Å`보다 큰
틈의 중점을 절단 위치로 택한다 (주기 경계의 틈 포함). 절단 후 구조가 같은 후보를 묶은 뒤,
**남은 것에 자른 위치 오름차순으로 1..n 조밀한 `t_idx`**를 붙인다.
최상층 원자군/audit는 `height_tolerance_A=0.2 Å`로 묶으며 절단 간격 판정과 별개다.

```text
자를 위치(오름차순):    p1  p2  p3  p4 ...
구조 중복 제거 후:      p1  p2  ──  p4 ...      (p3 은 p1 과 같은 구조)
저장되는 t_idx:         c1  c2      c3          ← 번호를 비우지 않는다
```

#### 왜 희소 번호를 버렸나

2026-08-08 이전에는 `t_idx`가 *"후보군에서 가장 먼저 등장한 원자의 `candidate_rank`"*였다.
`[3,4]`가 합쳐지면 `t3` 다음이 `t5`인 희소 번호이고, `t4`가 비는 것이 정상이었다.

그 번호는 **절단면이 원자층 위에 놓인다**는 전제에서만 뜻이 있다. 채택한 `mid_gap` scan
(D1)은 절단면을 **층과 층 사이 중점**에 두므로 가리킬 대표 원자 자체가 없다.

```text
원자층 cut   ─●─●─●─   자르는 곳에 원자가 있다  →  "그 원자의 순위" 가 성립
mid_gap cut  ─●─●─●─
              ╌╌╌╌╌    자르는 곳이 빈 공간이다  →  가리킬 원자가 없다
```

병합으로 사라진 원자 rank는 그대로 보존하므로 계보를 잃지 않는다.

```text
t_idx: 3                       # 저장 termination의 조밀 순번 (= termination_ordinal)
termination_ordinal: 3         # 같은 값. 호환을 위해 남긴다
candidate_group_ranks: [3, 4]  # 하나로 합친 원자 후보 순위
source_atom_uids: [...]        # 합쳐진 원자의 영구 lineage
```

`t_idx` 자체가 전 세계적으로 같은 물리 surface를 뜻하지는 않는다. equivalent한 OrientedBulk를
다른 supercell 또는 다른 원점으로 표현하면 순서가 바뀔 수 있기 때문이다. ARCAS에서의 의미는
**동일한 canonical OrientedBulk와 동일한 scan 규칙 안에서 unique한 순번**이다.

현재 중복 절단에는 `skip_reason=duplicate_structure:c<대표번호>`를 기록한다.
과거 후보 처리의 `merged_height` 등 상태 문자열과 혼동하지 않는다.

legacy의 실제 구현은 fractional c를 정렬하고 `boundary_epsilon=0.2 Å`를 fractional 값으로 바꾼 뒤,
직전 **대표 높이**와의 차이가 tolerance 이내면 greedy merge했다. 이 설명은 보존된 과거 계보다.
현재 `layer_top` 재현 규칙의 tolerance는 `scan_tolerance_A.layer_top=0.2 Å`이며,
기본 `mid_gap` 규칙의 `scan_tolerance_A.mid_gap=0.01 Å`와 의미를 구분한다.

### T3. 생성 결과의 exact 중복 제거 — 필요

T2는 같은 높이의 중복을 해결하지만, 서로 다른 높이의 shift가 translational symmetry 때문에 같은
SlabUnit을 만들 가능성까지 없애지는 못한다. 따라서 생성 후 species, cell, periodic coordinates,
atom mapping을 이용한 exact-equivalence 검사는 별도로 수행한다. 중복이면 두 번째 구조를 저장하지
않되 원래 `candidate_rank`는 후보 audit table에 남긴다.

### T4. fractional c의 0과 1 — 계보 조사 결과

초기 `adslab_v1`:

- fractional c를 `[0,1)`로 wrap
- 소수점 6자리로 반올림한 unique z를 termination 후보로 사용
- shift를 뺀 뒤 다시 `[0,1)`로 wrap하여 candidate가 0 경계에 놓임

후기 v2/v4 canonical 재구축:

- 공개 `shift`는 immutable 부모에서 top이 되는 원자의 fractional c
- `shift`는 `[0,1)`로 정규화
- 생성된 terminated primitive는 `wrap=False` 사용
- 실제 top parent 원자를 명시적으로 `frac_c=1`에 배치
- 반대쪽 경계 원자는 `frac_c=0`에 존재할 수 있음
- metadata에 `top_convention=frac_c_isclose_1_wrap_false` 기록

**현행 확정 계약:** shift는 `[0,1)`에 저장하고 SlabUnit은 `wrap=False`를 사용한다.
후기 legacy 계보의 atom-at-top 표현은 위에 기록한 원형이며, 2026-08-08부터 사용하는
`mid_gap` 절단에는 최상단의 `frac_c=1`을 일률적으로 요구하지 않는다.

높이 후보 병합은 wrapped fractional c의 단순 거리 비교가 아니라 T2의 surface-normal
Cartesian height 규칙으로만 수행한다. 현재 검증은 `assert_canonical_slab_unit`과
`configs/structures/structure_validation.yaml`을 따른다.

### T5. shift를 적용하는 출력 계약 — 확정

출력 불변조건:

```text
천장 Cartesian z = c_z
top_gap = c_z - max(atom_z)
0 ≤ top_gap ≤ max_top_gap_fraction × c_z (수치 tolerance 포함)
x/y PBC = True
z PBC = False
추가 vacuum = 0
```

부모 OrientedBulk 좌표에서 `shift`를 적용한 뒤 전체 구조를 `[0,1)`로 무조건 wrap하지 않는다.
현재 `mid_gap` 절단에서는 최상단 원자가 천장보다 아래에 있을 수 있다.
`max_top_gap_fraction` 기본값은 **0.5**이며 이번 명칭 전환으로 수치·좌표·절단 정책은 바꾸지 않는다.
정확한 `z=c_z` 접촉은 과거 atom-at-top 표현의 계약이며 현행 validator의 필수 조건이 아니다.

### T7. source candidate provenance

추천 필드:

```text
t_idx
shift
source_atom_index
source_atom_uid
candidate_rank
```

원자 index는 현재 배열 위치일 뿐 장기 identity가 아니다. 필드명은 Python/DB 관례에 맞춰 소문자
snake_case인 **`atom_uid`**로 구현했다. `atom_ID` 또는 `atom_id`는 한 구조 내부의 index인지 전역
identity인지 모호할 수 있다.

권장 lineage 필드는 다음과 같다.

```text
atom_index          # 현재 Atoms 배열 위치; 정렬/반복 시 바뀔 수 있음
atom_uid            # 현재 구조 안에서 영구적으로 참조할 원자 identity
parent_atom_uid     # 바로 이전 구조의 대응 원자
working_bulk_site_uid # conventional standard working Bulk site
```

입력 Bulk site와 symmetry 표준화 후 working Bulk site의 엄밀한 다대다 mapping은 아직 별도 구현이
필요하므로, 근거 없이 `root_bulk_site_uid`라고 부르지 않는다.

## 5. Surface atom tagging에서 정해야 할 것

### S1. 기존 DB와 맞춘 tagging 규칙

`slab_lemat_ads_top8x2.db`와 이를 계승한 DB_v5/v6의 실제 규칙은 최상단에서
Cartesian z 높이 2.5 Å 이내인 원자를 top surface로 표시하는 방식이다.

기존 생성 스크립트의 `n_surface` 2~80 clamp는 37개 정상 구조를 all-zero tag로 만들었다.
새 ARCAS는 물리적 높이 규칙만 재현하고 이 clamp는 사용하지 않는다.

### S2. 기본 tagging 전략 — Cartesian top 2.5 Å

```text
1. tiling과 vacuum이 완료된 최종 Slab을 사용한다.
2. 원자의 Cartesian z 중 z_max를 찾는다.
3. z >= z_max - 2.5 Å인 top 원자에 tag=1을 부여한다.
4. 나머지 slab 원자에 tag=0을 부여한다.
5. 원자 수 clamp나 retry를 적용하지 않는다.
```

adsorption과 gamma의 `enabled`, `tag_top`, `tag_bottom`은 YAML에서 서로 독립적으로
설정한다. 기본값은 두 purpose 모두 top만 tag=1이다.

### S3. top만 tag할지 bottom도 tag할지 — top으로 확정

기존 adsorption campaign은 top surface만 `tag=1`로 표시했다. 흡착종이 top에만 배치되기 때문이다.

adsorption slab과 gamma slab 모두 **top만 `tag=1`**로 표시한다. gamma에도 tagging 자체는
적용하지만 bottom은 `tag=0`이다. 향후 bottom surface 의미가 필요하면 숫자 tag의 뜻을 바꾸지 않고
atom-level `surface_side=top|bottom|none`을 별도 필드로 추가한다.

### S4. tag와 mobility를 분리할 것인가

`tag=1`은 원자의 물리적 역할이고, `move_mask`는 해당 계산에서 움직일 수 있는지를 나타낸다.
둘은 같지 않다.

예:

```text
tag=1 surface atom + fixed calculation       → move=False
tag=1 surface atom + reconstruction allowed → move=True
```

**tag와 mobility를 분리**한다. tag는 Slab/AdsorbateSlab 생성 시 저장하고, mobility policy와 실제
selective-dynamics mask는 simulation run을 만들 때 저장한다.

### S5. adsorbate tag

기존 규칙:

```text
tag=0: 내부 slab atom
tag=1: surface atom
tag=2: adsorbate atom
```

숫자 tag 체계는 ASE 호환을 위해 그대로 유지한다. AdsorbateSlab 생성 시 기존 Slab tag 0/1은
보존하고 adsorbate 원자에 tag 2를 붙인다.

## 6. 원자 순서, VASP 출력과 UID — 확정 및 구현

구조 생성 과정에서는 물리 변환과 부모 atom mapping을 보존하기 위해 원소별 재정렬을 하지 않는다.
VASP 출력에서만 기본 `sort=True`를 사용하여 같은 원소를 연속 block으로 모은다.

```text
ARCAS 내부 Atoms: 생성/부모 mapping 순서 유지
POSCAR 출력 복사본: 원소 기호 알파벳순, 같은 원소 내부는 기존 순서 유지
```

이 방법은 원본 `Atoms`를 변경하지 않고 POSCAR의 원소 block과 POTCAR 연결을 명확히 한다. VASP가
요구하는 핵심 조건은 POSCAR의 species 순서와 이어 붙인 POTCAR 순서가 정확히 같은 것이다.

주의점은 POSCAR atom index와 내부 atom index가 달라진다는 것이다. VASP force/trajectory를 다시
ARCAS 구조에 붙일 때 순서를 모르면 다른 원자에 force를 연결할 수 있다. 따라서 exporter가 계산한
다음을 run metadata에 저장한다.

```text
vasp_atom_order: 내부 index를 POSCAR 순서로 나열
vasp_inverse_atom_order: POSCAR 결과를 내부 순서로 되돌리는 mapping
```

현재 공통 구조 객체는 `vasp_atom_order()`를 제공하며 `write_vasp(sort=True)`가 출력용 복사본만
안정적으로 정렬한다. `sort=False`는 debugging/legacy 재현용 명시 옵션으로 남긴다.

원자 identity 필드명은 `atom_uid`를 사용한다. `atom_index`는 현재 배열 위치, `atom_uid`는 정렬과
출력 순서가 달라져도 provenance에서 같은 원자를 찾기 위한 identity다.

## 7. Slab 두께와 최종 c 벡터 — 확정

ARCAS는 두 purpose에 **같은** 두께 기준을 사용한다.

```text
adsorption: nz = ceil(min_thickness_A / c_z)
gamma:      nz = ceil(min_thickness_A / c_z)
final c   = (0, 0, z_spread + vacuum_A)        # 두 purpose 공통
```

여기서 `c_z`는 OrientedBulk/SlabUnit의 c 벡터를 surface normal에 투영한 Cartesian 높이다.
slab의 실제 두께가 바로 이 값이므로 물리적으로 옳은 기준이다.

`|c|`에서 `c_z`로 바꾼 이유 (2026-08-06 결정)
-------------------------------------------

DB_v5 계보는 하나의 규칙만 사용하지 않았다.

- `slab_adsorption_v5/v6`: `c_z` 기준. v6는 최종 c도 순수 +z로 재구축했다.
- `slab_gamma_v4`: primitive c vector 길이 `|c|` 기준.

실측으로 두 계보를 각각 확인했다. `slab_gamma_v4.db` 표본 300/300이 `ceil(10/|c|)`,
`slab_adsorption_v6.db` 표본 250/250이 `ceil(10/c_z)`와 일치한다.

그러나 c가 기울어진 cell에서는 `|c| > c_z`이므로, `|c|`로 반복 수를 정하면 목표
`min_thickness_A`보다 **얇은** slab이 만들어진다. 사용자가 물리적으로 옳은 `c_z`를 두 purpose에
모두 적용하기로 결정했다.

### 결과: legacy와 의도적으로 달라진다

기존 CPU audit 문서에는 3,000개 표본 중 376개(12.5%)에서 `|c|`와 `c_z`가 다른 반복 수와 원자
수를 만들었다고 기록되어 있다. 그만큼의 구조에서 gamma 값이 legacy와 달라지므로, ARCAS gamma는
`slab_gamma_v4.db`와 byte 호환을 목표로 하지 않는다.

`|c|` 기준으로 계산한 `reference-smoke-v1`의 gamma 50개 표본 최대 절대오차 1.89e-05 J/m²는
**규칙 변경 전** 결과다. `c_z`로 바꾼 뒤에는 legacy와 직접 비교할 수 없으므로 새 기준선을
만들어야 한다.

## 8. 권장 합의 순서

한 번에 모든 세부사항을 결정하기보다 다음 순서가 안전하다.

1. B1: Bulk 자동 표준화 여부
2. O1/O2: Miller basis와 부호 규칙
3. O4: OrientedBulk 생성 계보 선택
4. O5: c 방향 원점 canonicalization
5. T1~T6: termination 정렬, 중복, 0/1, top/bottom
6. S1~S5: surface tag 정의와 mobility 분리
7. 대표 regression fixture 선정
8. 구현 시작

## 9. 두 구조가 같은지 판정하기 — 확정 및 구현 (2026-08-06)

### 배경: 같은 로직이 네 곳에 흩어져 있었다

| 위치 | 방법 | 문제 |
|---|---|---|
| `scripts/validation_with_legacy/compare_dbv5_slabs.py` | 정준화 + Hungarian | **물리 로직이 `scripts/`에 있었다** |
| `structures/terminations.py` | 반올림 키 | 경계값에 취약 |
| `structures/transforms.py` `round_trip_error` | `max(abs(Δ))` | 원자 순서가 바뀌면 무조건 실패 |
| (legacy) `17_DB_reconsturction/04_DB_v4/.../fingerprints.py` | 정준화 + Hungarian | 동결 |

가장 성숙한 구현이 패키지 밖에 있었다. `src/arcas/structures/equivalence.py`로 끌어올려
`surfaces_equivalent()` 하나로 합쳤다.

### 결정 1: fingerprint 열은 만들지 않는다

legacy의 `slab_gamma_fingerprint` / `slab_adsorption_fingerprint`는 265만 개 표면을 물리적
동치류로 묶은 토큰이다. 재현하지 않기로 했다. 근거는 두 가지다.

- **절약이 작다.** 265만 행 전수 측정 결과 고유 gamma fingerprint 88.12%, 고유 adsorption
  fingerprint 93.26%. 각각 1.13배, 1.07배 절약에 그친다.
- **legacy 토큰은 재현 불가능하다.** 토큰이 기하가 아니라 *대표로 뽑힌 구조의 이름*을 해싱하므로,
  어떤 구조 집합을 함께 클러스터링했는지에 따라 값이 달라진다. bulk 10개만 돌리면 전수를 돌렸을
  때와 다른 값이 나온다.

대신 **A와 B 두 구조를 받아 동등한지 판정하는 pairwise 함수**를 두기로 했다. 클러스터링이
아니므로 O(N²) 비용 문제가 없고, 검증·legacy 대조라는 실제 용도에 정확히 맞는다.

### 결정 2: 판정 결과는 사다리 세 칸으로 돌려준다

"같은가?"는 질문이 하나가 아니다. 진공만 15 Å과 20 Å으로 다른 두 slab은 **같은 표면이지만 다른
계산 cell**이다.

```text
identical             원자 순서까지 그대로다              ← 재현 계산 검증
    ↑
cell_equivalent       계산 cell(진공·PBC 포함)도 같다     ← 계산 결과를 재사용해도 되는가
    ↑
material_equivalent   물질부가 같다, 진공 표현은 무시     ← 같은 표면인가
```

위 칸이 참이면 아래 칸도 반드시 참이도록 구조적으로 보장한다. 어느 칸을 볼지는 호출부가
명시적으로 고른다 — 일부러 `__bool__`을 정의하지 않았다.

### 결정 3: 위아래 뒤집기는 기본 금지

무시하는 연산은 넷이다: 원자 순서 재배열, 면내 평행이동, 법선 평행이동, 법선축 C2 회전. 넷 다
**proper rotation**이라 어떤 표면에서도 물리적으로 같은 것을 준다.

위아래 뒤집기(z → −z)는 **improper**이므로 카이랄 표면에서 거울상을 만든다. γ는 대칭 slab의 양면
평균이고 거울상의 에너지가 같으므로 무방하지만, 흡착은 "어느 면이 천장인가"가 곧 결과다. 따라서
**기본값은 금지**이고 γ 비교에서만 `allow_normal_reversal=True`로 켠다.

### 결정 4: 면내 basis 재선택은 지원하지 않는다

같은 격자를 `(a, b)`로도 `(a, a+b)`로도 표현할 수 있다. 이 경우를 `reason='cell'`로 **명시적으로
보고**하고 다르다고 판정한다. 2D Minkowski 축약을 넣으면 해결되지만, 실제로 걸리는 사례가 나오기
전에는 쓰이지 않는 코드가 늘어날 뿐이다.

### 결정 5: `terminations.py`는 건드리지 않는다

termination 중복 판정을 이 함수로 바꾸면 **`t_idx` 배정이 달라질 수 있다.** `t_idx`는
`surface_id = {bulk_id}_{hkl}_t{t_idx}`에 들어가므로, 판정이 조금이라도 달라지면 저장된 모든 ID가
어긋난다. 개선하더라도 영향 범위를 먼저 측정한 뒤 별건으로 처리한다.

### 용어 — 비슷한 도구 셋을 구분한다

| 도구 | 묻는 질문 | 방법 |
|---|---|---|
| `storage.atoms_fingerprint` | **바이트가 같은가** | SHA-256 |
| `structures.surfaces_equivalent` | **물리적으로 같은 표면인가** | 정준화 + 원자 대응 |
| `adsorption.deduplication` | **흡착 배치가 비슷한가** | SOAP 유사도 |

### 검증

리팩터 전후 판정이 같은지 legacy DB 실제 구조로 대조했다.

```text
구조쌍 300개 × 5가지 변형 = 1,500회 판정
  불리언 판정 불일치       0 / 1,500  (사다리 세 칸 전부)
  mapping_error 최대 차이  3.16e-15 Å  (기계 정밀도)
  cell/두께/진공 최대 차이 0.00e+00
```

새로 추가한 `difference_reason` column이 불일치 원인을 한 열로 분류한다. DB_v5 표본 300개에서

```text
adsorption :  완전 일치 300
gamma      :  periodic_cell 185  (legacy의 기울어진 vacuum c)
              완전 일치      76
              atom_count     39  (|c| → c_z 규칙 변경)
```

gamma repeat가 바뀐 39건의 `difference_reason`이 **전부 `atom_count`** 로 나와, 그 차이가 규칙
변경 때문임이 한 열로 확인된다.

## 10. 이름 충돌 제거와 중복 구현 통합 — 확정 및 구현 (2026-08-07)

### 이름 규칙: 파일명 = 그 파일의 대표 공개 이름 (snake_case)

선례는 `structure_validation.py` / `adsorption_validation.py`다. 같은 규칙을 패키지 전체로 넓혀
모듈 18개를 개명했다. **클래스 이름은 하나도 바꾸지 않았다.**

| 패키지 | 규칙 | 결과 |
|---|---|---|
| `structures/` | 개념명 + `structure_*` | `structure_config.py`, `structure_identifiers.py`, `structure_validation.py` |
| `storage/` | `*_repository.py` | bulk, structure, calculation, property, hull_reference (5개) |
| `workflows/` | `*_run.py` | adsorption, energy_above_hull, relaxation, surface_energy, wulff (5개) |
| `adsorption/` `properties/` `calculations/` | `<패키지>_config.py` | `adsorption_config.py`, `property_config.py`, `calculation_config.py` |

`structures/bulk.py`와 `properties/wulff.py`는 개념의 **원 소유자**이므로 유지했다.

특히 위험했던 둘을 없앴다.

```python
from arcas.storage import structures   # ← 이제 존재하지 않는다
from arcas import structures           #    같은 이름으로 다른 것을 가리켰다
```

부수 효과로 `settings.py` 파일에 `*Config` 클래스만 들어 있던 용어 불일치도 해소됐다.

### 중복 구현 세 건을 통합

| 대상 | 있던 문제 | 처리 |
|---|---|---|
| part dataset 쓰기 | `adsorption_manifest.py`가 `parquet_parts.py`를 무시하고 재구현. **정규식이 문자 단위로 동일**했고, 사본 쪽은 row 수만 검사해 schema round-trip 검증이 없었다 | `write_part` / `validate_part_name` / `part_paths`로 통합 |
| 파일 SHA-256 | **7곳**에서 각자 구현. `calculations/registry.py`는 296 MB 모델을 `read_bytes()`로 통째 적재했다 | `config/checksums.py::file_sha256`로 통합(1 MiB씩 조각 읽기) |
| Config 우회 import | 6곳이 재수출을 타고 정의처가 아닌 모듈에서 가져왔다 | 전부 `structure_config`에서 직접 |

`calculation_repository.py`의 직접 `os.replace`는 **calculation + trajectory 2파일 트랜잭션**이라
1파일용 `write_part`로 대체할 수 없다. 의도적으로 남겼다.

### 계층 테스트가 5개 규칙을 강제한다

문서로 적는 대신 `tests/unit/structures/test_layering.py`가 기계적으로 막는다.

1. 패키지 사이 양방향 의존 금지
2. `structure_config`는 leaf (모든 `*Config`가 거기 모임)
3. 모듈 양방향은 허용 목록의 facade 쌍만
4. **패키지 이름을 가리는 모듈 금지**. 2026-08-14부터 파일명 문맥은 접두사가 아니라
   서브패키지 전체 경로가 소유하므로 패키지 간 동일 파일명 자체는 금지하지 않음
5. **재수출 우회 import 금지 — 정의한 모듈에서 직접 가져올 것** (신규)

규칙 5가 없어서 우회 import 6건이 통과했었다. 정의 *위치*만 검사하고 *import 경로*는 보지
않았기 때문이다. 재수출 우회 검사를 넣은 뒤 facade 허용 목록의 유령 항목도 사라져, 남은
3쌍이 실제 facade와 정확히 일치한다. 과거 규칙 4가 함께 금지하던 패키지 간 동일 파일명은
서브패키지 경로 중심 명명으로 전환하면서 더 이상 오류로 보지 않는다.
