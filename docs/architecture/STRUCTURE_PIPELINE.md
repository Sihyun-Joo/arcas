# ARCAS 구조 생성 파이프라인

이 문서는 Python에 익숙하지 않은 사용자도 현재 구조 API의 입력, 출력과 옵션을 빠르게 확인할 수
있도록 작성한 실행 설명서다.

## 1. 전체 흐름

```text
ASE DB 또는 ASE Atoms
        ↓
Bulk
        ↓ conventional standard working Bulk
OrientedBulk(miller)
        ↓ top-down 원자 후보 순위 + 0.2 Å 병합
TerminationGenerationResult
        ↓ 저장 대상으로 선택된 unique termination
PrimitivePlane
        ↓ repeat + vacuum + surface tagging
Slab(purpose=adsorption | gamma)
        ↓ 출력용 원소 정렬
POSCAR / .vasp
```

## 2. Bulk 만들기

### 메모리 ASE Atoms에서 만들기

```python
from arcas.structures import Bulk

bulk = Bulk(
    atoms,
    bulk_id="mp-103",          # 메모리 시험에서는 None 가능
    cell_type="primitive",     # primitive | conventional | unknown
)
```

생성자는 입력 구조를 conventional/primitive로 조용히 바꾸지 않는다. 잘못된 PBC, 0 volume,
NaN/inf와 periodic duplicate atom은 오류로 중단한다.

### ASE DB에서 읽기

```python
from arcas.storage import AseBulkRepository

repository = AseBulkRepository(
    "bulk.db",
    default_cell_type="conventional",
)
bulk = repository.get(row_id=1)
# 또는 repository.get(bulk_id="mp-103")
```

`Bulk` 생성자에 DB path와 row ID를 넣지 않는다. repository가 DB를 읽고 순수 `Bulk`를 만든다.

새 DB에 저장할 때는 다음처럼 사용한다. `bulk_id=None`이면 저장 전에 오류가 나며 같은 ID를
조용히 덮어쓰지 않는다.

```python
repository = AseBulkRepository("new_bulk.db", create=True)
row_id = repository.add(bulk)
```

## 3. OrientedBulk 만들기

```python
oriented_bulk = bulk.orient(
    (1, 1, 0),
    canonicalize_c_origin=True,
    max_normal_search=1,
)
```

입력은 Miller index이고 출력은 새 `OrientedBulk`다. 입력 Bulk는 바뀌지 않는다.

내부 단계:

1. 입력을 conventional standard working Bulk로 명시적으로 변환
2. Miller를 GCD reduction하고 첫 non-zero 성분을 양수로 변경
3. 정수 lattice transform으로 Miller-oriented supercell 생성
4. legacy 기본 계보와 같은 `inplane` 최소단위 reduction
5. a를 +x, b를 xy, surface normal을 +z로 회전
6. `c_z > 0` 보장; c의 xy 성분은 제거하지 않음
7. periodic c-origin signature를 이용해 c 방향 원점 canonicalization

OrientedBulk의 최소단위 생성은 legacy 기본 계보의 `inplane` 규칙으로 고정되어 있다.

## 4. PrimitivePlane 만들기

```python
result = oriented_bulk.build_terminations()
primitive_planes = result.primitive_planes
candidate_audit = result.candidates
```

`primitive_planes`에는 실제 저장할 unique termination만 있다. `candidate_audit`에는 모든 원자의
처리 결과가 있다.

기본 정렬:

```text
1. surface-normal Cartesian height 내림차순
2. wrapped fractional a 오름차순
3. wrapped fractional b 오름차순
4. atomic number 오름차순
```

0.2 Å 안에 있는 후보는 top-down 대표 원자에 병합한다. 원자 순위 3, 4가 병합되면 대표는 `t3`,
다음 후보는 `t5`다.

```python
for audit in result.candidates:
    print(audit.candidate_rank, audit.status, audit.skip_reason)
```

대표가 아닌 후보는 `merged_height`, 다른 shift가 같은 구조를 만들면
`duplicate_structure:t<대표번호>`가 기록된다.

`surface_id`를 만들 때는 `bulk_id`가 필수다.

## 5. Slab 만들기

```python
adsorption_slab = primitive_plane.build_slab("adsorption")
gamma_slab = primitive_plane.build_slab("gamma")
```

반복 규칙:

```text
adsorption: nz = ceil(min_thickness_A / c_z)
gamma:      nz = ceil(min_thickness_A / c_z)   # 2026-08-06: legacy |c| 에서 변경
final c = (0, 0, z_spread + vacuum_A)
```

- adsorption: a/b/c 반복
- gamma: c만 반복
- 두 purpose 모두 기본적으로 top surface만 `tag=1`
- `tag=0`은 내부 slab 원자
- `tag=1`은 최종 Slab의 최상단 Cartesian z에서 2.5 Å 이내인 원자
- 예외적으로 tag=1 원자가 없는 경우도 억지로 최상단 원자를 추가하지 않음

모든 Pymatgen space-group 판정은 `configs/structures/bulk.yaml`의 공통 설정을 사용한다.

```yaml
symprec_A: 0.1
angle_tolerance_deg: 0.1
```

두 값은 각각 Cartesian 길이(Å)와 격자각(degree)의 허용 오차다. Bulk 표준화와
orientation 과정의 space-group 판정에 동일하게 전달된다.

수학적 왕복 시험처럼 tagging이 의도적으로 필요 없을 때만 다음 옵션을 쓴다.

```python
slab = primitive_plane.build_slab("gamma", tag_surface=False)
```

## 6. VASP 저장

```python
path = slab.write_vasp("surface.vasp")       # 기본 sort=True
mapping = slab.vasp_atom_order()
```

내부 원자 순서는 바뀌지 않는다. 출력용 복사본만 원소 기호 알파벳순으로 묶이며 같은 원소 안의
순서는 유지한다. POSCAR species 순서와 POTCAR 결합 순서는 반드시 같아야 한다.

향후 VASP run 저장 계층은 `vasp_atom_order`와 inverse mapping을 기록하여 force/trajectory를 내부
`atom_uid`에 되돌려 연결한다.

## 7. 주요 provenance

구조 단계에 따라 다음을 저장한다.

```text
bulk_id
oriented_bulk_id
surface_id
miller
lattice_transform
reduction_transform
cartesian_rotation
canonical_c_basis_transform
c_origin_shift
t_idx
termination_ordinal
candidate_group_ranks
shift
atom_uid
parent_atom_uid
working_bulk_site_uid
repeat
vacuum_A
surface_tagging_applied
spacegroup_symprec_A
spacegroup_angle_tolerance_deg
builder_version
```

`atom_index`는 현재 배열 위치이고 `atom_uid`는 구조 안에서 원자를 계속 추적하기 위한 identity다.

## 8. 두 구조 비교하기

`surfaces_equivalent(a, b)`는 원자 순서·면내 평행이동·진공 속 위치처럼 물리에 영향을 주지 않는
표현 차이를 무시하고, 실제 표면 구성이 같은지 판정한다. 결정 근거는 `STRUCTURE_DECISIONS.md` §9.

```python
from arcas.structures import surfaces_equivalent

result = surfaces_equivalent(slab_a, slab_b)

result.material_equivalent   # 같은 표면인가 (진공 표현 무시)
result.cell_equivalent       # 계산 cell(진공·PBC)까지 같은가
result.identical             # 원자 순서까지 그대로인가
result.reason                # 세 칸이 모두 참이면 None, 아니면 처음 막힌 지점
```

위 칸이 참이면 아래 칸도 반드시 참이다. **어느 칸을 볼지는 호출부가 명시적으로 고른다.**

```python
# γ 비교 — 위아래 뒤집기를 허용한다 (양면 평균이므로)
surfaces_equivalent(a, b, allow_normal_reversal=True)

# AdsorbateSlab 비교 — 흡착종 C 와 표면 C 를 tag 로 구분한다
surfaces_equivalent(a, b, match_tags=True)
```

불일치 원인은 `reason` 하나로 분류된다.

| `reason` | 뜻 |
|---|---|
| `atom_count` / `composition` | 원자 수 또는 원소 구성이 다르다 |
| `cell` | 면내 격자가 다르다 (basis 재선택도 여기로 온다 — §9 결정 4) |
| `thickness` | 물질부 두께가 다르다 |
| `positions` | 원자를 서로 대응시킬 수 없다 |
| `periodic_cell` | 같은 표면이지만 계산 cell(진공/PBC)이 다르다 |
| `atom_order` | cell 까지 같으나 원자 순서가 다르다 |

`result.permutation`은 `b`의 i번째 원자가 `a`의 몇 번째에 대응하는지 알려주므로, 두 구조 사이에서
원자별 물성(force, tag, magmom)을 옮길 때 쓸 수 있다.

치수만 필요하면 `surface_extents(structure)`가 물질부 두께·cell 높이·진공 두께를 준다. 기울어진
cell에서도 `|c|`가 아니라 **법선 높이 `c_z`** 를 잰다.
