# Flake·입자·조립(add_on) 설계 결정 기록

작성: 2026-12-04. 사용법은 [architecture/FLAKE_PARTICLE_ASSEMBLY.md](../architecture/FLAKE_PARTICLE_ASSEMBLY.md).

## 1. 배경

Epitaxy 연구(산화물 flake / 기판 회전각 에너지)에서 프로젝트 코드로 flake·주기 cell을 만들던 기능을 ARCAS로 일반화한다.
사용자 요청: bulk cell 입력 → flake(termination, 두께, 모양), Wulff 입자, 일반 입자, add_on 세 종류(위치·축 정렬
선택, 기본은 가운데 원자끼리 같은 축), flake 회전, 모양 선택 보조.

## 2. 사용자와 합의한 결정 (2026-12-04)

| 항목 | 결정 |
| --- | --- |
| 진행 | ARCAS를 먼저 구현(실제 계 계산은 별도 세션) |
| 범위 | 전체(flake, 입자, Wulff, add_on 3종, 회전, 모양 지표, 치환). push 금지 |
| 이름 | `Flake`, `Heterostructure`, `build_flake`, `build_particle`, `Placement`, `place_on_slab`, `add_on_*`, `rotate_overlayer`, `assess_flake_shapes`, `substitute_random`, `component` 배열 |
| 작업 위치 | worktree `feat/flake-assembly` |
| 모양 판단 | 패키지는 기하 지표만. 적합성은 E(θ) 수렴 검사로 프로젝트에서 판단 |
| 조성 | 화학식 단위 묶음(units) 기본, trim은 대체 수단 |
| 구현자 추가 이름 (2026-12-05) | 5절의 이름 전부 승인(추천안) |
| `slice_alignment` 기본값 (2026-12-05) | `translate`. slice끼리 합동(slice마다 조성·개수 같음), 옆면이 항상 격자면. `common_axis`는 면 법선이 대칭축인 결정에서 flake 전체의 축 대칭이 필요할 때 지정 |
| `Slab.with_symbols` (2026-12-05) | 추가. 기판을 조립 전에 치환할 수 있고, `Heterostructure.with_symbols`가 구성 요소 종류와 상관없이 같은 방식으로 반영 |

## 3. 설계 결정과 근거

1. **두께 = 주기 slice.** SlabUnit의 c는 여러 원자층을 담는다(o-ZrO₂(111) trilayer 3개, fcc(111) 3층, 3R-MoS₂ 3층).
   SlabUnit 반복으로는 두께를 한 층 단위로 바꿀 수 없다. 순수 병진(centering 포함) 중 면 밖 성분이 가장 작은 t를
   단위로 쓰면 termination과 화학량론이 보존된다. centering을 빼면 Pt(100)이 2층 단위가 되는 문제를 시험으로 막는다.
2. **2H vdW 물질은 층 단위.** 2H는 두 층이 screw로 연결되어 slice 하나가 2층이다. 결합 덩어리를 층으로 보고,
   절단면이 결합을 끊으면 오류를 낸다(ARCAS mid_gap은 층 안도 자른다).
3. **units 묶음.** 기하로만 자르면 조성이 깨지고, trim으로 맞추면 지운 원자 수에 따라 모양 대칭이 깨질 수 있다.
   단위당 1개 원소를 기준으로 Hungarian 배정한 묶음 단위로 자르면 조성은 항상 정확하고, 단위 중심의 윤곽 대칭은
   지켜진다. 다만 원자 수준 대칭은 지키지 않는다(6차 실측: 화합물 flake `atomic_rotational_order` 1, 최소 배위수 1,
   화합물 입자는 같은 family 면끼리 원자 수가 다름). 그래서 결합 품질(`min_coordination`, `isolated_atoms`)과 면별
   원자 수를 metadata에 남겨 모드를 비교해 고르게 한다. Fe₃O₄처럼 단위를 만들 수 없는 조성은 오류.
4. **모양 기준 방향 = 최단 면내 격자 병진.** 찌그러진 구조(o-phase)에서 최근접 원자 쌍 방향은 격자 방향과 다르다.
5. **tag와 component 분리.** ARCAS tag 1은 표면 원자이고 흡착 site가 쓴다.
6. **간격은 해석적으로.** 면내 거리 d_xy < gap인 쌍마다 √(gap² − d_xy²)를 요구해 최소 거리를 정확히 맞춘다.
   울퉁불퉁한 계면(o-ZrO₂ O면 1.1 Å)에서 평균면 높이만으로는 실제 접촉 거리가 구조마다 다르다.
7. **모든 회전각의 image 간격.** 기판 supercell 최단 벡터 ≥ 2R + image_gap(R = 기준 원자에서 가장 먼 원자의 xy 거리).
8. **slab_on_slab은 고정 회전각 탐색.** pymatgen ZSL은 회전각을 지정해 탐색하지 않으므로 HNF 부분격자 나열 +
   반올림 정합 + 극분해 변형으로 직접 구현했다.
9. **config는 StructureConfig 묶음에 넣지 않음.** 넣으면 과거 provenance snapshot(`from_dict`)이 새 section을 요구한다.
10. **Wulff termination.** γ를 계산한 termination과 잘린 면이 같다는 보장은 없다. 면 위치를 원자면 틈 가운데로
    맞추고 요청·실제 거리를 기록한다.

## 4. 검토 기록

(agent 검토 결과를 회차별로 아래에 추가)

### 4.1 1차 검토(정확성·API·견고성 agent 3명, 2026-12-04) → 반영

| 지적(심각도) | 반영 |
| --- | --- |
| Gauss 축소 무한 루프(blocker): 육각 격자 μ = ±0.5 부동소수 진동 | 반복 상한이 있는 `equivalence.gauss_reduce_2d`를 재사용(`inplane_frames.reduced_basis`) |
| HNF가 부분격자를 빠뜨림(√3×√3, c(2×2)) | `0 ≤ b < a`로 수정(`coincidence.hnf_matrices`), 지수 2·3·4의 개수 3·4·7 시험 |
| `strain_on="both"` 제곱근이 부정확 | 닫힌 식 주제곱근 `(F + √detF·I)/√(trF + 2√detF)` |
| 입자 기본 접촉면이 사실상 임의 | 면 법선 방향 가장 바깥 원자에서 `facet_tolerance_A` 안의 원자 수로 판정 |
| slice별 중심 맞춤이 C₃와 합동을 깸 | `slice_alignment`: `common_axis`(기본, 축 대칭) / `translate`(합동) 선택 |
| `rotate_overlayer`가 설정·인자·치환을 잃음 | `Heterostructure`가 `config`·`options`를 보관, `with_symbols`가 치환을 구성 요소에 반영. `by_deg`/`to_deg` |
| "anchor" 세 가지 뜻 | 단위 중심(`unit_symbol`, `is_unit_center`), flake 중심(`center_atom`), 배치 기준점(`anchor_*`)으로 구분 |
| 원자·구조 계보 단절 | `parent_atom_uid` 배열, 기판 배열 보존(`extend`), `substrate_lineage`/`overlayer_lineage`, Flake `oriented_bulk_id` |
| 대칭 경로·Miller 법선 중복 | `make_spacegroup_analyzer` 경유, `millers.miller_normal`/`equivalent_millers` 공유(properties.wulff도 사용) |
| 하드코딩 상수 | 물리 의미가 있는 값은 config(`facet_tolerance_A`, `reach_margin_A`, `edge_neighbor_factor`), 수치 0 판정은 이름 붙인 상수 |
| 최소 image 3×3이 기울어진 cell에서 틀림 | 축소 기저 + 분율 wrap(`minimum_image_xy`), image 간격은 축소 기저 ±2칸 |
| trim이 느림, offset_xy가 기판을 키움, 비화학량론 그룹 원자 누락, 극성 다면체 오류 문구 | 이웃 목록 한 번+차감, 여유 제거, 그룹 조성 검사, 원인 문구 |
| 모양 지표가 조립과 다른 축·반지름을 씀 | `placement`를 받아 같은 기준점·축 사용 |

### 4.2 2차 검토 → 반영

| 지적(심각도) | 반영 |
| --- | --- |
| slab_on_slab에서 단위 cell이 z로 wrap되어 층 순서가 뒤섞임(blocker, 1차 수정이 만든 회귀) | 단위 cell은 PBC TTF·원래 c 유지, supercell은 `wrap=False` 후 면내로만 접음. 층 순서 보존 시험 추가 |
| 조립하면 올린 구조 원자 배열(`parent_atom_uid`, `slice_index` 등)이 사라짐(major) | `_combine`이 양쪽 배열을 모두 보존. 한쪽에만 있는 배열은 표시값(정수 −1, 문자열 "")으로 채움 |
| trim 속도 회귀(major): 비주기 방향 원자가 cell 밖 | 임시 cell 안으로 평행이동(CeO₂ 구 15 Å trim 57.9 s → 0.07 s). 속도·이웃 동일성 시험 추가 |
| image 간격 계산 2배 느림 | 가까울 수 없는 image 이동은 건너뜀(Wulff 20 Å 입자 4.5 s → 2.1 s/각도) |
| `common_axis`가 o-ZrO₂ 두 번째 slice를 21% 줄임 | `units_per_slice` 기록, 개수가 다르면 경고. 기본값은 사용자 결정 사항 |
| anchor/pivot 이름 혼용, `"shortest"` 두 종류, 남은 상수, 계보 공백 | `overlayer_anchor`·`anchor_overlayer_index`, `"shortest"` 하나로(flake는 centering 포함), `FlakeConfig.symmetry_tolerance_A`, 이름 붙인 상수, `assembly_options`·구성 요소 치환 기록·입자 `parent_atom_uid` |

### 4.3 3–5차 검토 → 반영, 최종 합의

| 회차 | 지적 | 반영 |
| --- | --- | --- |
| 3차 | `slice_slab_unit`이 층을 자른 termination(3R-MoS₂ t0/t1)으로도 "단층"을 만듦(major) | 층상 물질에서 층을 자르면 오류 |
| 3차 | 한쪽 구성 요소에만 있는 ASE 물리 배열이 NaN으로 채워짐 | `initial_magmoms`·`initial_charges`·`momenta`는 0, `masses`는 원소 질량 |
| 4차 | 층이 표면에 수직·비스듬한 면(MoS₂ (100), 2H (110) 등)까지 거부(major) | SlabUnit을 1·2·3번 쌓아 결합 덩어리가 늘 때만(층이 표면과 나란할 때만) 검사. 기대 층 수 = 3번 − 2번 |
| 5차 | — | 정확성·API·견고성 검토 모두 승인 |

남긴 nit(차단 사유 아님): 부동소수 비교 상수의 일원화, `SlabUnit.build_flake`의 `**options` 전달 형식, 층 수가 slice 수로 나누어떨어지지 않을 때 검사를 조용히 생략함, `gauss_reduce_2d` 반복 상한 도달 시 오류를 내지 않음(기존 함수).

### 4.4 6차 검토(2026-12-05, 추천값 반영 후 정확성·코드 원칙·설계 대안 agent 3명) → 반영

세 명 모두 수정 요청. 재현된 결함과 반영:

| 지적 | 근거 | 반영 |
| --- | --- | --- |
| trim 동률 규칙이 평행이동한 좌표로 중심 거리를 잼(major) | 대칭 toy에서 먼 원자 대신 x+y가 큰 원자 삭제 | 원래 좌표로 계산, toy 시험 |
| trim이 결합 없는 원자를 남김(major) | o-ZrO₂(111) hex 2 slice에서 O 7개 | 1순위 "지우면 고립되는 이웃 수"(이웃 갱신으로 O(차수)), `isolated_atoms`·`min_coordination` 기록·경고 |
| layer 모드 기본 축 원자가 계면 층이 아님(major) | 2H-MoS₂: 축이 Mo 아닌 hollow 위, `axis_index` layer 1 | 계면 층(뒤집으면 맨 위 층)에서 고름, 명시 `center_atom`도 검사 |
| 치환 Slab이 원래 `surface_id`를 유지(major) | 저장소에서 깨끗한 표면과 섞임 | `surface_id=None` + `parent_surface_id`(flake·입자·`slice_slab_unit`과 같은 규칙) |
| Miller family 대칭 정의가 두 가지(major) | pyrite {210}: 점군 12면, ARCAS Wulff(격자) 24면 → Wulff 입자가 조용히 다른 모양 | `expand_symmetry`: `point_group`/`lattice`/`none`, `wulff_polyhedron` 기본 `lattice`, 격자 family 일부만 잘리면 경고 |
| 입자 정렬 frame이 conventional 축 투영(major) | Pt 팔면체 (111) on Pt(111) 기본 정렬 30° 어긋남 | `Particle.frame_cell` = 접촉면 원시 격자(centering 포함) 축소 기저 |
| 입자 `units`의 면 비대칭(major, 결정 필요) | CeO₂ 팔면체 면별 O 3–15 | 면별 원자 수·결합 품질 기록, 문서에 대안(trim, 고대칭 중심 none). 기본값은 사용자 결정 대기 |
| 구성 요소 치환 기록 덮어씀, NaN·inf 미검사, 잘못된 타입이 AttributeError | 재현 스크립트 | 구성 요소별 기록, 모양·Placement·builder 입력 유한성·타입 검사 |
| `pure_translations`가 기본 YAML BulkConfig를 읽음 | 구조 설정 무시 | `config` 인자, 호출 쪽이 구조의 bulk 설정에서 허용오차만 바꿈 |
| 중복(최단 벡터 고르기, 가장 아래 slice 추출, 회전 행렬, 반지름) | — | `pick_shortest`, `lowest_slice`, `rotation_matrix_2d`, `overlayer_radius` 재사용 |
| 거리 계산 O(N·M·9)(성능) | flake 1014 + 기판 1587원자 120각 97.7 s | KD-tree + 반지름을 덮는 image. 1.93 s, 독립 ASE 검사 통과 |
| 기타 | 원자 배열(자기 모멘트 등) 손실, `Placement.from_dict` 없음, Flake 좌표계 미기록, 변형 기록 뜻 모호, 공개 함수 docstring 누락, center/centre 혼용, `snap_planes` 문자열 | 모두 반영 |

추천값 반영(`translate` 기본값, `Slab.with_symbols`, `composition_of`/`replace_symbols`의 `base` 이동)에는 결함이 없었다.

### 4.5 7차 검토 → 반영

코드 원칙(B)·설계(C)는 승인. 정확성(A)이 1건 major를 냄.

| 지적 | 근거 | 반영 |
| --- | --- | --- |
| rhombic 접촉면 격자에서 기본 정렬이 거울상 쪽을 고름(major) | Fe {110} 입자 on Fe(110): 동등 접촉면 3개가 0°에서 어긋나고 70.53°에서 정합 | `pick_shortest`를 격자 방향과 무관한 규칙으로(최단 벡터 중 반시계로 다음 최단 벡터까지 각이 가장 작은 것), `Placement` 기본 정렬을 `"shortest"`/`"shortest"`로. 동등 접촉면 5개 모두 0°에서 정합 |
| `_image_clearance`가 ±2칸만 봄 | 긴 띠(Pt(100) 145×3 Å)가 47 Å Slab에서 4.9 Å인데 통과 | 가장 짧은 이동으로 상한을 얻고 2R + 상한을 덮는 칸 수까지 짧은 순으로 봄(정확값) |
| 고지수 접촉면에서 잘못된 원인의 오류 | Bi (11,7,3) | 접촉면 Miller 지수(z = h·b*)에서 나열 범위를 정함. 110/110 통과, 상한 초과 시 "지수가 너무 큼" 오류 |
| 방향 지정·`center_atom` 형식이 조립 때 늦게 오류 | `'c'`, `(0, 0)`, `True` | 만들 때 검사 |
| (C) 시험 보강, units 면 비대칭 경고 | — | 접촉면 기저 전수 비교, 기울어진 cell 거리 전수 비교, R-3c 격자 family, trim 내부 원자 미삭제 시험. 같은 family 면끼리 원자 수가 다르면 경고 |

### 4.6 8차 검토 → 세 명 모두 승인, 마무리 반영

정확성(A)·코드 원칙(B)·설계(C) 모두 승인(blocker·major 없음). 승인 뒤 남은 minor·nit을 반영했다.

- 기본 정렬 변경 뒤 남은 옛 docstring 3곳 수정(`add_on_flake_to_slab`, `add_on_particle_to_slab`, `Particle.frame_cell`).
- 방향 지정 형식 검사를 `inplane_frames.check_direction_spec` 한 곳으로(Placement·`resolve_inplane_direction` 공용).
  Placement는 list로 받아도 tuple로 저장해 hash된다.
- `_plane_miller`가 `millers.reduce_integer_vector`를 쓰고, 지수 > 100도 오류 문구에 넣음.
- 문서: `"shortest"`는 원자열 방향만 맞추므로 fcc(111)처럼 2차원 격자 대칭이 높은 면에서는 접촉면에 따라 평행/쌍정
  방위가 갈린다. 방위 관계를 정하려면 `[uvw]`를 준다. 이를 확인하는 시험 추가.

## 5. 사용자 결정 대기

- 입자 `stoichiometry` 기본값(`units` 유지 / `trim`으로 변경). flake는 기준 개수 재현 때문에 `units` 유지 권장.
- (선택) 모듈 정리: `formula_units`의 결합·이웃 도우미를 새 모듈로 분리, `pure_translations`를 `symmetry.py`로,
  `conventional_cell_in_frame`을 `orientation.py`로 이동(기존 모듈 수정), `ShapeAssessment.circumradius_A` 이름 변경.
- 6차에 기존 모듈 `properties/wulff.py`(`_cartesian_normal`을 `millers.miller_normal`에 위임) 수정 승인 확인.
- 같은 물질 위 입자(homoepitaxy) 기본 방위를 평행 방위로 고정할지, 지금처럼 문서화만 할지.
- commit 여부(push 금지 유지).
- commit 후 MANUAL ARCAS 사용법 문서에 새 기능 절 추가 여부.
