# ARCAS 구조 생성 결정 목록

> 이 문서는 `Bulk → OrientedBulk → PrimitivePlane → Slab` 구현 전에 사용자와 합의한
> 사항과 남은 선택을 구체화한다. `확정`으로 표시되지 않은 규칙은 AI가 임의로 구현하지 않는다.

## 1. 이미 확정된 사항

- primitive cell과 conventional cell 입력을 모두 지원한다.
- Miller index는 ID 문자열에서 파싱하지 않고 별도 metadata로 저장한다.
- 구조 계보는 `Bulk → OrientedBulk → PrimitivePlane → Slab`이다.
- `PrimitivePlane`부터 `surface_id`를 가진다.
- termination candidate의 **원자 순위**는 OrientedBulk의 모든 원자를 대상으로 계산한다.
- 같은 높이로 판단되는 원자들은 legacy와 같이 하나의 termination 후보군으로 합친다.
- `t_idx`는 저장된 termination의 연속 번호가 아니라 위에서부터 센 **원자 후보 순위**다.
- 같은 높이의 원자가 합쳐지면 대응하는 번호는 비운다. 예: 원자 순위 3, 4가 합쳐지면
  대표 termination은 `t3`, 다음 후보는 `t5`다.
- candidate는 표면 법선 방향 Cartesian 높이를 기준으로 위에서 아래로 검사한다.
- `t_idx`는 1부터 시작한다.
- `shift`는 부모 OrientedBulk에서 선택된 candidate 원자의 fractional c다.
- PrimitivePlane은 x/y PBC만 켜고, vacuum은 가지지 않는다.
- adsorption Slab은 x/y/z tiling과 vacuum을 적용한다.
- gamma Slab은 x/y tiling 없이 z tiling과 vacuum을 적용한다.
- adsorption/gamma 모두 최소 두께 반복 수는 `|c|`가 아니라 surface-normal Cartesian
  height인 `c_z`로 계산한다.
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

### T2. 같은 높이 후보와 희소 `t_idx` — 방향 확정

legacy 계보처럼 서로 같은 높이로 판단된 원자들은 하나의 termination 후보군으로 처리한다. 다만
`t_idx`는 unique termination의 연속 번호가 아니라 **그 후보군에서 가장 먼저 등장한 원자의
`candidate_rank`**를 그대로 사용한다.

예:

```text
top-down 원자 순위:       1  2  3  4  5  6 ...
같은 높이 후보군:         1  2 [3, 4] 5  6 ...
저장되는 t_idx:          t1 t2   t3   t5 t6 ...
```

따라서 `t4`가 비는 것은 오류가 아니다. 이 정의는 다음 조건에서 결정론적이다.

- 부모 OrientedBulk의 cell, 원점, atom set이 canonical해야 한다.
- T1 정렬이 고정되어야 한다.
- 높이 병합 tolerance와 알고리즘 version이 고정되어야 한다.
- 후보군 대표는 T1에서 가장 먼저 나온 원자로 고정한다.

다만 `t_idx` 자체가 전 세계적으로 같은 물리 surface를 뜻하지는 않는다. equivalent한 OrientedBulk를
다른 supercell 또는 다른 원점으로 표현하면 원자 순위가 바뀔 수 있기 때문이다. ARCAS에서의 의미는
**동일한 canonical OrientedBulk와 동일한 builder version 안에서 unique한 후보 순위**다.

희소 번호는 허용한다. 배열 반복과 UI에서 연속 번호가 필요할 때를 위해 다음을 함께 저장한다.

```text
t_idx: 3                       # 희소한 원자 후보 순위
termination_ordinal: 3         # 실제 저장 termination의 연속 순서
candidate_group_ranks: [3, 4] # 하나로 합친 원자 후보 순위
source_atom_uids: [...]        # 합쳐진 원자의 영구 lineage
```

빈 번호의 의미를 추측에 맡기지 않도록 모든 후보 또는 생략 항목에는
`skip_reason=merged_height|duplicate_structure|generation_error|...`를 기록한다.

legacy의 실제 구현은 fractional c를 정렬하고 `boundary_epsilon=0.2 Å`를 fractional 값으로 바꾼 뒤,
직전 **대표 높이**와의 차이가 tolerance 이내면 greedy merge했다. ARCAS에서는 비교 물리량을
surface-normal Cartesian height로 명확히 바꾼다. 현재 계승안은
`termination_height_tolerance_A=0.2`이고, top-down 첫 원자의 높이를 후보군 대표로 삼는 방식이다.

### T3. 생성 결과의 exact 중복 제거 — 필요

T2는 같은 높이의 중복을 해결하지만, 서로 다른 높이의 shift가 translational symmetry 때문에 같은
PrimitivePlane을 만들 가능성까지 없애지는 못한다. 따라서 생성 후 species, cell, periodic coordinates,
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

**확정: 새 규칙은 후기 계보와 같다.**

```text
shift metadata: [0, 1)
PrimitivePlane 좌표: 0 ≤ frac_c ≤ 1, wrap=False
top candidate: frac_c = 1
bottom boundary: frac_c = 0 허용
```

shift는 `[0,1)`에 저장하며, 생성된 PrimitivePlane의 top은 `frac_c=1`, bottom boundary는
`frac_c=0` 표현을 허용한다. 높이 후보 병합은 wrapped fractional c의 단순 거리 비교가 아니라
T2의 surface-normal Cartesian height 규칙으로만 수행한다.

### T5. shift를 적용하는 출력 계약 — 확정

출력 불변조건:

```text
선택된 candidate가 PrimitivePlane의 최상단에 위치
최상단 Cartesian z = c_z
x/y PBC = True
z PBC = False
vacuum = 0
```

부모 OrientedBulk 좌표에서 `shift`를 적용한 뒤 전체 구조를 `[0,1)`로 무조건 wrap하지 않는다.
`wrap=False` 상태에서 선택된 top 후보군을 `frac_c=1`에 명시적으로 두고, primitive reduction으로
존재하는 bottom boundary의 `frac_c=0`은 허용한다. 최종 Cartesian top은 `z=c_z`여야 한다.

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

ARCAS의 adsorption/gamma slab은 모두 다음 규칙을 사용한다.

```text
nz = ceil(min_thickness_A / c_z)
final c = (0, 0, z_spread + vacuum_A)
```

여기서 `c_z`는 OrientedBulk/PrimitivePlane의 c 벡터를 surface normal에 투영한 Cartesian 높이다.
기울어진 c에서 `|c|`는 실제 표면 법선 두께보다 크므로, `|c|`로 반복 수를 정하면 목표 10 Å보다
얇은 slab이 만들어질 수 있다.

DB_v5 계보는 하나의 규칙만 사용하지 않았다.

- `slab_adsorption_v5/v6`: `c_z` 기준. v6는 최종 c도 순수 +z로 재구축했다.
- `slab_gamma_v4`: 생산 호환을 위해 legacy `|c|` 기준을 유지했다.

기존 CPU audit 문서에는 3,000개 표본 중 376개(12.5%)에서 `|c|`와 `c_z`가 다른 반복 수와 원자
수를 만들었다고 기록되어 있다. 따라서 gamma 에너지가 항상 같다고 볼 수 없다. 다만 이번 검토에서는
GPU 계산이나 새 energy 비교 실험을 하지 않았으므로 gamma 값 차이의 수치 분포는 확인하지 않았다.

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
