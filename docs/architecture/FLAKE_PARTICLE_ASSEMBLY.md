# Flake, 입자, 조립(add_on)

`Bulk → OrientedBulk → SlabUnit` 파이프라인에 세 갈래를 더한다. 설계 결정과 검토 기록은
[decisions/FLAKE_ASSEMBLY_PLAN.md](../decisions/FLAKE_ASSEMBLY_PLAN.md)에 있다.

```text
Bulk → OrientedBulk(miller) → SlabUnit(t_idx = termination)
                                 ├─ build_slab()            (기존)
                                 ├─ slice_slab_unit(n)      주기 slice n개 두께의 SlabUnit (단층 기판 등)
                                 └─ build_flake(shape, …)   유한 flake
Bulk ─ build_particle(shape, …)                            구, 다면체, Wulff 입자
Slab/SlabUnit + Flake | Particle | Slab → add_on_*(…, Placement) → Heterostructure
```

| 모듈 | 책임 |
| --- | --- |
| `formula_units` | 순수 병진, 화학식 단위 묶기·펼치기, trim, 배위수, 결합 덩어리, 진공 상자 |
| `inplane_frames` | 방향 지정 해석, 2차원 격자 축소, 최소 image, 회전, 회전 대칭 판정 |
| `slicing` | 주기 slice, 최단 면내 병진, `slice_slab_unit`, `conventional_cell_in_frame` |
| `flake_shapes`, `particle_shapes` | 2차원·3차원 모양 |
| `flake_builder`, `particle_builder` | 자르기 |
| `heterostructure` | `Placement`, `AssemblyKind`, `Heterostructure` |
| `assembly` | add_on 3종, `rotate_overlayer`, `size_substrate` |
| `coincidence` | 정합 supercell 탐색(HNF): 가장 작은 cell(`find_coincidence_cell`), 면적–변형 Pareto 후보 전부(`list_coincidence_cells`), 극분해, 행렬 주제곱근 |
| `substitution`, `shape_assessment` | 무작위 치환, 모양 지표 |

## 1. 두께 단위: 주기 slice와 층

| 단위 | 정의 | 언제 |
| --- | --- | --- |
| 주기 slice | SlabUnit 안의 순수 병진(centering 포함) 중 면 밖 성분이 가장 작은 것 t. slice k = 높이 (k·t_z, (k+1)·t_z] | 기본. 격자 병진이라 slice 수를 바꿔도 termination과 화학량론이 같다 |
| 층(layer) | 결합으로 이어진 원자 덩어리. 절단면이 결합을 끊으면 오류 | 2H처럼 slice 하나에 vdW 층이 둘인 물질 |

ARCAS OrientedBulk의 c는 면 법선에 가까운 격자 벡터라 여러 원자층을 담는다(fcc(111) 3층, 3R-MoS₂ 3층,
o-HfO₂(111) trilayer 3개). 주기 slice는 이것을 한 층 단위로 나눈다. Pt(100)처럼 centering이 있으면 conventional
c의 절반이 한 slice다.

```python
from arcas.structures import Bulk, Hexagon, build_flake, slice_slab_unit

oriented = Bulk(atoms, bulk_id=None).orient((1, 1, 1))
unit = oriented.build_terminations().slab_units[0]
flake = build_flake(unit, Hexagon(radius_A=14.3), thickness=2, oriented_bulk=oriented)
# 단층 기판: 층을 자르지 않는(vdW 틈에서 자른) termination을 고른다. 층을 자른 termination은 오류가 난다
substrate_units = Bulk(mos2_atoms, bulk_id=None).orient((0, 0, 1)).build_terminations().slab_units
monolayer_unit = slice_slab_unit(substrate_units[2], 1)  # 3R-MoS₂ 예: t_idx 3 = S–Mo–S
```

## 2. Flake

| 인자 | 기본 | 뜻 |
| --- | --- | --- |
| `shape` | — | `Circle(radius_A)`, `Hexagon(radius_A)`, `Triangle(radius_A)`, `Square(side_A)`, `Rectangle(length_x_A, length_y_A)`, `Polygon(points)`(볼록) |
| `thickness`, `thickness_unit` | 1, `"slice"` | 두께와 단위(`"slice"`, `"layer"`) |
| `stoichiometry` | `"units"` | `units`: 화학식 단위(단위 중심 원자 + 구성 원자, Hungarian 배정)로 잘라 조성이 정확하다. `trim`: 원자 단위로 자른 뒤 남는 원소를 지운다. 순서는 (1) 지우면 결합 없는 원자가 생기는 수가 적은 것 → (2) 배위수 낮은 것 → (3) 중심에서 먼 것(대칭이 깨질 수 있음, 지운 수 기록). `none`: 조성 무시 |
| `unit_symbol` | 자동 | 단위 중심 원소(단위당 1개인 원소 중 원자번호가 가장 큰 것) |
| `flip` | `False` | x축 둘레 180° 회전(고유 회전). 윗면이 계면이 된다(극성 물질의 P 방향 전환) |
| `orientation`, `angle_offset_deg` | `"shortest"`, 0 | 모양 기준 방향(꼭짓점·변). `"shortest"`: 최단 면내 격자 병진(flake는 면내 centering 포함), `"a"`, `"b"`, `[uvw]`(oriented_bulk 필요), `(x, y)` |
| `center_atom`, `center_offset_frac` | 자동, (0, 0) | 모양 중심(가장 아래 slice의 기준 원소 원자 + SlabUnit 분율 이동) |
| `slice_alignment` | 설정 `translate` | `translate`: slice k = slice 0을 k·t 옮긴 모양. slice끼리 합동이라 slice마다 조성·개수가 같고 옆면이 항상 격자면이다. 대신 모양 중심이 slice마다 밀려 축이 기운다(`metadata['slice_centers_xy']`, `axis_xy`는 계면 slice 중심). `common_axis`: 모든 slice를 같은 축으로 자른다. 면 법선이 대칭축(fcc(111) 등)이면 flake 전체가 축 대칭을 갖지만, 주기 slice 병진의 면내 성분이 큰 구조(o-HfO₂(111): 4.1 Å)는 위 slice가 작아진다(hex 14.3 Å, 2 slice: Zr 61/48 vs `translate` 61/61, 경고). metadata `units_per_slice`로 확인 |

- 단위당 1개인 원소가 없으면(Fe₃O₄ 등) `units`는 오류다. `trim`을 쓴다.
- `units`는 조성을 지키지만 구성 원자가 단위 중심에서 같은 방향으로 놓여, 원자 배치는 단위 중심 격자의 대칭까지만
  갖는다. 6차 검토 실측(CeO₂·MgO (111)/(100), hex·triangle·circle)에서 `atomic_rotational_order`는 1, 최소 배위수는
  1이었다. 윤곽 대칭 `outline_rotational_order`와 실제 원자 대칭 `atomic_rotational_order`가 metadata에 따로 있다.
- 결합 품질: metadata `min_coordination`, `isolated_atoms`(결합 없는 원자 수, 0이 아니면 경고).
- `units_per_slice`는 trim 전에 slice마다 고른 단위(원자 단위 모드면 원자) 수다. slice 합동 여부를 본다.
- `thickness_unit="layer"`의 "층"은 결합 덩어리(vdW 층)다. termination의 원자층과 다른 뜻이다. 축 기준 원자는 계면
  층에서 고른다(`center_atom`을 줄 때도 계면 층 원자여야 한다).
- `orientation=(x, y)`는 뒤집기 전 SlabUnit 좌표다. 결정 방향 지정(`"a"`, `[uvw]` 등)은 뒤집어도 같은 결정 방향이다.
- `slice_slab_unit`은 층상 물질(SlabUnit을 쌓았을 때 결합 덩어리가 나뉘는 물질)에서 절단면이 층을 자르면 오류를 낸다.
- 결과 `Flake`: 진공 상자, 배열 `slice_index`(계면 0), `unit_index`, `is_unit_center`, (`layer_index`),
  (`parent_atom_uid`: 부모 SlabUnit 원자 UID), 부모가 가진 원자 배열(자기 모멘트·전하 등, 표면 `tags`와 `momenta` 제외).
  metadata에 `frame_cell`, `axis_xy`, `axis_index`, `conventional_cell`도 남는다. 조립하면 이 배열들이 그대로 따라간다(기판 원자에는 정수 −1, 문자열 ""
  표시값). `axis_xy` = 모양 중심축, `axis_index` = 축에 가장 가까운 계면
  기준 원자, `frame_cell`·`conventional_cell` = 방향 지정용 cell.

## 3. 입자

```python
from arcas.structures import Polyhedron, Sphere, build_particle, wulff_polyhedron

build_particle(bulk, Sphere(8.0))
build_particle(bulk, Polyhedron({(1, 1, 1): 7.0, (1, 0, 0): 7.5}))        # family를 결정 점군으로 펼침
build_particle(bulk, wulff_polyhedron({(1, 1, 1): 1.0, (1, 0, 0): 1.15}, inradius_A=7.0))
```

- Miller는 작업 conventional cell 기준이다. 면 family를 펼치는 대칭은 `Polyhedron(expand_symmetry=…)`이 정한다
  (`millers.equivalent_millers(…, symmetry=…)`).

  | 값 | 대칭 | 쓰임 |
  | --- | --- | --- |
  | `"point_group"` (`Polyhedron` 기본) | 결정 점군(원자 배치 포함). 실제로 같은 면만 | 면마다 거리를 직접 정할 때. 극성 점군(Pca2₁ 등)은 (hkl)과 (−h−k−l)을 둘 다 줘야 닫힌다 |
  | `"lattice"` (`wulff_polyhedron` 기본) | 격자(holohedry). ARCAS `properties.wulff`(pymatgen `WulffShape`)와 같은 family 정의 | ARCAS Wulff의 대표 γ를 그대로 넘길 때. 같은 모양이 나온다 |
  | `"none"` | 준 면만 | — |

  점군이 격자보다 낮으면(예: pyrite Pa-3의 {210}: 점군 12면, 격자 24면) 점군으로 펼칠 때 격자로만 같은 면이 잘리지
  않으므로 경고한다.
- 면 거리는 기본적으로 가장 가까운 원자면 틈 가운데로 옮긴다(`snap_planes`). 자르기 중심의 자리 대칭이 점군보다
  낮으면 같은 family 면이 다른 거리로 옮겨질 수 있다: `metadata['family_distance_spread_A']`.
- γ를 계산한 termination과 잘린 면의 termination이 같다는 보장은 없다.
- metadata: `facet_atom_counts`(면별 가장 바깥 원자면 원자 수), `min_coordination`, `isolated_atoms`. 화합물 입자를
  `units`로 자르면 같은 family 면끼리 원자 수가 다르고 배위수 1 원자가 생길 수 있다(6차 검토: CeO₂ 팔면체 {111} 면별
  O 3–15개, MgO 입방체 13 vs 26, 이때 경고한다). 이때는 `trim`이나, 고대칭 자리(예: MgO hollow `center_offset_frac=(.25, .25, .25)`)를
  중심으로 한 `none`이 면을 고르게 만든다. 값을 보고 고른다.
- `Particle.frame_cell`(정렬 `"a"`, `"b"`, `"shortest"`)은 접촉면(xy)에 놓인 **원시 격자**(centering 포함)의 축소
  기저다(접촉면 Miller 지수에서 나열 범위를 정하므로 고지수 면도 된다). 기본 정렬 `"shortest"`/`"shortest"`가
  정합 방향을 맞춘다(Pt (111)/(100)/(110), bcc(110) 동등 접촉면 전부, hcp (001), NaCl (100)에서 확인).
  - 주의: `"shortest"`는 원자열 **방향**만 맞춘다. 2차원 격자 대칭이 3차원 적층 대칭보다 높으면(fcc(111): 6회 vs
    3회) 접촉면 선택에 따라 평행 방위나 쌍정(60°) 방위가 된다(Pt 팔면체 {111} 8면 중 4면씩). 회전각 scan에는 둘 다
    들어가므로 E(θ) 연구에는 영향이 없다. 방위 관계를 정하려면 양쪽에 `[uvw]`를 준다(예: `(1, -1, 0)`/`(1, -1, 0)` +
    `substrate_oriented_bulk`).

## 4. 조립: `Placement`

```python
from arcas.structures import Placement, add_on_flake_to_slab, rotate_overlayer

placement = Placement(anchor_overlayer="axis", offset_frac=(2/3, 1/3), gap_A=2.5)
result = add_on_flake_to_slab(flake, monolayer_unit, placement, slab_config=thin_slab_config)
scan = [rotate_overlayer(result, to_deg=theta) for theta in range(0, 120, 2)]
```

| 필드 | 기본 | 뜻 |
| --- | --- | --- |
| `anchor_overlayer` | `"center"` | 계면 원자(아랫면 끝에서 `interface_tolerance_A` 안) 중 xy 중심에 가장 가까운 원자. `"axis"`(Flake 모양 중심축), 원자 index |
| `anchor_substrate` | `"center"` | 기판 윗면 원자 중 cell 중심에 가장 가까운 원자, 또는 원자 index |
| `offset_frac`, `offset_xy_A` | 0 | 기판 단위 cell 분율 / 직교좌표 이동 |
| `align_overlayer`, `align_substrate` | `"shortest"`, `"shortest"` | 서로 평행하게 맞출 면내 방향(`"shortest"`, `"a"`, `"b"`, `[uvw]`, `(x, y)`). 형식은 Placement를 만들 때 검사한다. `"shortest"`는 격자 방향과 무관한 규칙(`inplane_frames.pick_shortest`: 최단 벡터 중 반시계로 다음 최단 벡터까지 각이 가장 작은 것)이라, 최단 벡터 둘이 회전으로 연결되지 않는 rhombic 격자(bcc(110))에서도 거울상 쪽을 고르지 않는다. `"a"`는 구조 cell의 a라 cell 선택에 따라 달라진다 |
| `rotation_deg` | 0 | 정렬 뒤 기준축 둘레 반시계 회전 |
| `height_A` / `gap_A` | 설정 `default_gap_A` 간격 | 계면 평균면 사이 거리 / 가장 가까운 원자 간 거리(해석적으로 정확히) |

- 기판을 **SlabUnit**으로 주면 회전 반지름 × 2 + `image_gap_A`가 모든 회전각에서 들어가는 가장 작은 adsorption
  Slab을 만든다(`size_substrate`). Slab으로 주면 현재 각도에서 image 간격을 정확히 검사한다(긴 띠 모양이 작은 cell에
  놓여도 먼 image까지 본다).
- 기판 쪽 `[uvw]` 정렬은 `substrate_oriented_bulk=`(slab_on_slab은 `overlayer_oriented_bulk=`도)로 부모 OrientedBulk를 준다.
- `Heterostructure`: 원자 순서 = 기판 → 올린 구조. `component`(0/1), `source_index`, 기판 `tags`와 원자 배열(`atom_uid` 등)
  유지. `substrate_atoms()`, `overlayer_atoms()`는 같은 cell의 단독 구조다. metadata에 구성 요소 계보
  (`substrate_lineage`, `overlayer_lineage`), 배치, 측정값(실제 높이, 최소 거리, image 간격), 설정이 있다.
- `rotate_overlayer(h, by_deg=… | to_deg=…)`: 저장된 구성 요소·`Placement`·설정·인자로 다시 조립한다. 치환은 구성
  요소에 반영되어 유지된다. 회전한 뒤 wrap하지 않으므로 원자 순서가 같다.
- `add_on_particle_to_slab(..., contact_facet=(h, k, l))`: 그 면의 바깥 법선이 −z가 되게 돌린다. 기본은 가장 바깥
  원자면에 원자가 가장 많은 면. `"a"`, `"b"` 정렬은 접촉면 원시 격자의 축소 기저다(3절).
- `add_on_slab_to_slab(..., strain_on="overlayer" | "substrate" | "both")`: 고정 회전각에서 HNF로 기판 부분격자를
  빠짐없이 나열해 가장 작은 정합 supercell을 찾는다. `both`는 변형의 정확한 주제곱근으로 나눈다. 맞춤 변형의 회전
  성분은 `effective_rotation_deg`에 더해진다. `principal_strains`는 격자 불일치(위 → 아래 변형 F의 주변형)이고, 각
  구성 요소에 실제로 건 변형은 `overlayer_applied_strains`, `substrate_applied_strains`다. supercell 일부를 치환한
  slab_on_slab은 다시 조립할 수 없다(오류).
- `Placement.to_dict()`/`Placement.from_dict()`로 metadata의 배치를 되살린다(정수 `[uvw]`는 정수로 남는다).
- 거리 계산(간격, 최소 거리, image 간격)은 축소 기저 cell로 접은 원자와 주기 image에 KD-tree를 쓴다. 약 1000 + 1600원자
  120각 scan이 약 2 s다.
- 한계
  - 구성 요소는 기판 + 올린 구조 하나다. 올린 구조 윗면에는 표면 tag가 없다.
  - 기판은 adsorption 규칙의 대각 반복(nx × ny)만 쓴다. 직사각 기판에서 비대각 supercell이 더 작을 수 있다.
  - slab_on_slab에 면 밖(Poisson) 변형은 없다. 이완된 Slab은 반복 단위를 뽑을 수 없어 slab_on_slab에 쓸 수 없다.
  - 입자에는 정합 변형을 걸지 않는다. 모양은 볼록 다각형·다면체만 된다.
  - 자기 모멘트: ARCAS `Bulk.to_conventional()`·SlabUnit 단계에서 `initial_magmoms`가 사라진다(기존 동작). 순수 병진
    판정도 원소만 본다(반강자성 정렬은 실제보다 병진이 많다).

## 5. 치환과 모양 지표

```python
from arcas.structures import assess_flake_shapes, substitute_random

doped = substitute_random(flake, replace="Zr", by="Hf", fraction=0.5, seed=0, group_by="slice_index")
rows = assess_flake_shapes([hex_flake, circle_flake, rect_flake], substrate_unit, placement=placement,
                           labels=["hex", "circle", "rect"])
```

- `Slab`, `Flake`, `Particle`, `Heterostructure` 모두 `with_symbols`가 있어 치환할 수 있다. 원소가 바뀐 Slab은
  `surface_id`를 붙이지 않고 `metadata['parent_surface_id']`에 원래 ID를 남긴다(저장소에서 깨끗한 표면과 섞이지
  않게). 조립 결과를 치환하면 원자가 바뀐 구성 요소의 기존 치환 기록 뒤에 그 기록만 덧붙인다.
- `substitute_random`: 그룹마다 floor(비율 × 대상 수), 남는 개수는 번호가 작은 그룹(계면)부터. 총 개수는 0.5에서
  올림. `metadata['substitutions']`에 seed와 그룹별 개수를 쌓는다.
- `assess_flake_shapes`는 판정하지 않는다. 배치 회전축 둘레 기판 전체의 회전 대칭 n, scan 주기 360°/n, 윤곽 대칭 m과
  호환성(m이 n의 배수), 실제 원자 대칭, 가장자리 비율, 최소 배위수, 필요한 기판까지 포함한 원자 수, 중복 후보를
  표로 준다. 모양 효과는 같은 크기 다른 모양의 E(θ)를 비교하는 수렴 검사로 판단한다.
