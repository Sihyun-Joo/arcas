# Termination 계보와 용어 사전

> 작성 2026-08-06. **이 문서는 결정 문서가 아니라 참조 문서다.** termination 관련
> 논의를 시작하기 전에 이 문서를 읽어 용어를 맞춘다.
>
> `shift`, `tolerance`, `boundary_epsilon` 같은 단어가 계보마다 **다른 것을 가리킨다.**
> 어느 계보의 말인지 밝히지 않고 이 단어들을 쓰면 대화가 반드시 어긋난다.

---

## 0. 왜 이 문서가 필요한가

같은 프로젝트 안에 termination을 열거하는 코드가 **네 계보** 있고, 서로 다른 규칙을
쓴다. 그리고 **`shift`라는 한 단어가 최소 네 가지 다른 값**을 가리킨다.

```
계보 A  adslab_v1                 2026-05 이전   기존 label 을 실제로 만든 생산자
계보 B  DB_v2 ~ v5 재구축          2026-07~08     A 의 산출물을 사후 복원
계보 C  08_Codes_from_Junho       2026-08-05     열거 규칙의 단일 소유자 선언
계보 D  ARCAS                     2026-08        신규 구현
```

계보 B가 존재하는 이유가 **`shift` 사건**이다. 절단이 두 번 적용되어 **면의 31.2%가
최저 γ termination을 놓쳤고**, 이미 2.63M 슬랩의 계산이 끝난 뒤에 발견되었다.
그 사건이 지금의 `shift` 정의와 `top_convention`을 낳았다 — **§4 전체가 이 이야기다.**

거기서 나온 원칙 하나는 ARCAS도 그대로 상속해야 한다.

> **기록된 입력값을 믿지 말고, 완성된 구조에서 읽어낸 출력값을 정의로 삼는다.**

---

## 1. 한 장 요약

| | A. adslab_v1 | B. DB_v2~v5 | C. Junho scan | D. ARCAS |
|---|---|---|---|---|
| **후보 단위** | 반올림된 frac_c 값 | (해당 없음 — 복원만) | 반올림된 frac_c 값 | **원자 높이 사이의 간격** |
| **후보 정렬** | frac_c 오름차순 (아래→위) | — | frac_c 오름차순 | **Cartesian 높이 내림차순 (위→아래)** |
| **병합 비교 대상** | 클러스터의 **첫** 원소 | — | label: 첫 원소<br>periodic: 첫 원소 | 그룹의 **첫**(=최상단) 원소 |
| **병합 tolerance 단위** | fractional (`0.2/\|c\|`) | — | fractional (`0.2/\|c\|`) | **Cartesian Å (0.2 그대로)** |
| **원 경계(0↔1) 넘어 병합** | 안 함 | — | label: 안 함<br>**periodic: 함** | 안 함 |
| **`shift`가 가리키는 층** | **바닥**이 될 층 | 신정의는 **꼭대기**가 될 층 | **바닥**이 될 층 | **꼭대기**가 될 층 |
| **shift 적용 시 fold** | 3열 전부 | z만 (+ `shift==0` guard) | 3열 전부 | 3열 전부 (`wrap=True`) |
| **결과 구조의 꼭대기** | 특별 처리 없음 | `frac_c=1` 명시 배치 | 특별 처리 없음 | **`frac_c=1` 명시 배치** |
| **자르는 위치** | 원자층 **위** | — | 원자층 **위** | **층과 층 사이 중점** (`mid_gap`) |
| **번호** | 열거 순번 `term_idx` | 승계 | 없음 (shift 리스트만) | **조밀 순번 `t_idx` 1..n** |
| **surface_id 접두어** | `t{n}` | `t{n}` | — | **`c{n}`** (legacy `t` 와 구분) |

---

## 2. 용어 사전

### 2.1 `shift` — 최소 네 가지 의미

이 단어가 가장 위험하다.

#### (1) `shift_legacy` — 절단면 기준 (계보 A)

> **"이 높이에서 자른다. 그 층이 셀의 바닥이 된다."**

`adslab_v1`이 만든 원래 의미다. 후보 목록은 원자들의 frac_c 값이고,
`shift = s`로 자르면 `frac_c -= s` 후 fold 하므로 **높이 `s`의 층이 `frac_c = 0`,
즉 바닥에 놓인다.**

```
자르기 전   frac_c:  0.1   0.3   0.5   0.7
shift = 0.5 적용    →  0.6   0.8   0.0   0.2
                                    ↑ 바닥
```

- 출처: `adslab_v1/slab.py:892-925` (`_enumerate_terminations`),
  `:930-948` (`_build_terminated_primitive_plane`)
- 저장 위치: `04_etc/gamma_all.parquet` 의 `shift_legacy`,
  `07_DB_v5/01_structure/slab_adsorption_v5.db` kvp 의 `shift_legacy`

#### (2) `shift` (신정의, v4) — 최상단이 될 원자 기준 (계보 B, D)

> **"자른 뒤 꼭대기에 올 원자의, 부모 셀에서의 frac_c."**

같은 산술을 쓰지만 **이름 붙이는 층이 다르다.** 자르고 나서 `frac_c = 1`에
명시적으로 올려놓는 층을 가리킨다.

- 출처: `02_DB_v2_from_slab_ads/src/lemat_reconstruction/reconstruction.py:492`
  (`canonical_shift`), kvp 의 `shift_convention = "base_parent_layer_that_maps_to_ads_top"`
- 저장 위치: `structure_metadata.parquet` 의 `shift`,
  `prim_plane_terminated_v4.db` kvp 의 `shift`, `04_etc/gamma_all.parquet` 의 `shift`

**(1)과 (2)는 같은 구조를 가리켜도 값이 다르다.** 실제 예:

```
slab_adsorption_v6.db  agm002237480_h0k0l1_t1
   shift_legacy = 0.3016209900379181     ← 바닥이 된 층
   shift        = 0.0                     ← 꼭대기가 된 층
```

#### (3) `shift_1` / `shift_2` — 2단계 절단의 각 단계 (계보 B 내부)

기존 캠페인은 절단을 **두 번** 수행했다. 이것이 아카이브의 double-shift 이력이다.

```
primplane_lemat.db            (BASE, shift 없음 — 자르기 전)
      │ shift_1  ← primplane_lemat_gamma_top8x2.db 의 kvp "shift"
      ▼
primplane_lemat_gamma_top8x2  (COMPACT — 원래 의도했던 gamma 계보)
      │ shift_2  ← slab_lemat_ads_top8x2.db 의 kvp "shift"
      ▼
actual_primitive              (slab_ads 가 실제로 그 위에서 만들어진 것)
```

`shift_2`는 버그로 한 번 더 적용된 것이고, 그 위에서 고비용 계산이 이미 끝났기
때문에 되돌릴 수 없다. `02_DB_v2_from_slab_ads`는 이 상태를 정본으로 인정하고
`prim_terminated`와 `slab_gamma`를 거기에 맞춰 다시 만든 작업이다.

**결과: 면의 31.2%가 최저 γ termination을 놓쳤다.** 사건의 전모·피해·수습은
**§4에 전부 정리되어 있다.**

- 저장 위치: `prim_plane_terminated_v2.db` 의 `data.historical_lineage`

> ⚠️ **두 shift를 하나로 합치지 말 것.** 수학적으로는
> `(x − s₁ − s₂) mod 1`이 순차 적용과 같지만, 중간에 fractional ↔ Cartesian 변환을
> 거치므로 bit 수준에서 달라진다. 경계에 앉은 원자가 바닥/꼭대기로 갈리는 것이
> 이 미세 차이에 좌우된다.

#### (4) ARCAS `PrimitivePlane.shift` (계보 D)

정의는 **(2)와 같다** — 꼭대기가 될 원자의 부모(OrientedBulk) frac_c.
다만 **부모가 다르다**: legacy는 `primplane_lemat.db`(= 아직 canonicalize 전),
ARCAS는 canonicalize 완료된 `OrientedBulk`다.

- 출처: `src/arcas/structures/terminations.py:294`
  (`shift=representative.fractional_c`)

---

### 2.2 아카이브 replay 규칙 (계보 B 전용)

기존 아카이브를 **bit 단위로 재현**할 때만 쓰는 규칙이다. 신규 생성에는 쓰지 않는다.

```python
def replay(prim_plane, shift):
    at = prim_plane.copy()
    if float(shift) != 0.0:                        # (1) shift==0 이면 손대지 않는다
        f = at.get_scaled_positions(wrap=False)
        f[:, 2] = (f[:, 2] - float(shift)) % 1.0   # (2) c 열에서만, z 열만 fold
        at.set_scaled_positions(f)
    at.set_pbc(True)
    return at
```

실측 재현률 (`primplane_lemat.db` → `primplane_lemat_gamma_top8x2.db`, 6,000 record):

| 변형 | 재현률 |
|---|---|
| 위 규칙 그대로 | **100.00%** (오차 정확히 0) |
| `shift==0` guard 제거 | 97.08% |
| 3열 전부 fold | 79.42% |
| 경계값 snapping 추가 | 87.67% |

`shift == 0`인 record가 19.3%이고, 이들은 fold조차 적용되지 않은 상태로 저장되어
있다. 친절하게 fold하면 원자 하나가 격자벡터 c만큼 튄다.

---

### 2.3 `boundary_epsilon` — 한 이름, 두 용도 (계보 A)

`adslab_v1/slab.py`의 `SlabConfig.boundary_epsilon = 0.2` (Å)는 **서로 다른 두 곳**에
쓰인다. 이름만 보고 같은 개념이라고 생각하면 안 된다.

| 용도 | 위치 | 하는 일 |
|---|---|---|
| **① termination 병합** | `slab.py:139` | `tol_frac = 0.2 / \|c\|` → 이 안에 든 절단 후보를 하나로 합침 |
| **② slab 경계 원자 복제** | `slab.py:995-1000` | `frac_c≈0`인 원자를 꼭대기에도, `frac_c≈1`인 원자를 바닥에도 복제 |

②는 slab을 만들 때 양쪽 표면에 같은 층이 나타나도록 하는 것이고, 열거와 무관하다.

---

### 2.4 tolerance — 무엇을 재는 tolerance인가

| 이름 | 계보 | 단위 | 재는 대상 |
|---|---|---|---|
| `boundary_epsilon` ① | A | Å → fractional (`/\|c\|`) | 절단 후보 사이 거리 |
| `BOUNDARY_EPSILON_A` | C | Å → fractional (`/\|c\|`) | 위와 동일 |
| `height_tolerance_A` | D | **Å 그대로** | 원자의 **표면법선 높이** 차 |
| `top_endpoint_tolerance_A` | D | Å | "대표와 같은 높이"로 볼 범위 (`frac_c=1` 배치용) |
| `ranking_decimals` | D | 자릿수 | 후보 정렬 키 반올림 |
| `equivalence_decimals` | D | 자릿수 | 구조 중복 판정 반올림 |
| `layer_frac_c` | B | fractional | 복원 시 "한 층인가" 판정 |
| `frac_c` / `cart_top_a` | B | fractional / Å | 복원 검증 gate |

#### ⚠️ A·C와 D는 tolerance의 실효 크기가 다르다

A와 C는 `0.2 Å`를 `|c|`로 나눠 fractional로 바꾼 뒤 **fractional c 차이**와 비교한다.
D는 **Cartesian 법선 높이 차이**를 Å 단위로 직접 비교한다.

`Δheight = Δfrac_c × c_z` 이므로, A·C의 실효 법선 tolerance는

```
0.2 × (c_z / |c|)   ≤   0.2 Å
```

c가 기울어져 있으면 **A·C가 D보다 덜 병합한다.** c 기울기 중앙값 18°에서
`0.2 × cos18° ≈ 0.19 Å`, 최대 44°에서 `0.2 × cos44° ≈ 0.14 Å`다.

같은 `0.2`라는 숫자를 써도 결과가 다르다.

---

### 2.5 `t_idx` vs `term_idx` — 번호 체계

| | 계보 A/B | 계보 D (ARCAS) |
|---|---|---|
| 이름 | `term_idx` | `t_idx` |
| 의미 | 열거 결과의 **순번** | 저장 termination의 **순번** (자른 위치 오름차순) |
| 연속성 | 연속 (1, 2, 3, ...) | **연속** (1, 2, 3, ...) |
| 시작 | 0 | **1** |
| `surface_id` 표기 | `_t{n}` | **`_c{n}`** |
| 별도 순번 | — | `termination_ordinal`이 같은 값을 보관 (호환용) |

**두 번호는 값이 겹쳐도 같은 것을 뜻하지 않는다.** legacy `t1`/`t2`는 *"그 면에서 고른 2개 중
몇 번째"*이고, ARCAS `c1`/`c2`는 *"그 면의 모든 termination 중 몇 번째"*다. 접두어를 갈라 둔
이유가 이것이다 — 같은 문자열이 두 뜻을 갖지 않게 (대원칙 [6] 용어 혼동 방지).

어떤 후보가 왜 사라졌는지는 `TerminationCandidateAudit`에
`skip_reason`(`merged_height` / `duplicate_structure:t{n}`)으로 남는다.

---

### 2.6 fold / wrap / canonicalize — 서로 다른 세 가지

| 용어 | 뜻 |
|---|---|
| **fold (wrap)** | 좌표를 `[0,1)`로 되돌림. `x - floor(x)` |
| **canonicalize (frame)** | 셀을 회전. `a→+x`, `b∈xy`, `a×b→+z`, `c_z>0`. **좌표계만 바꾸고 구조는 안 바꿈** |
| **canonicalize (c-origin)** | c 방향 원점을 결정론적으로 선택. **ARCAS에만 있는 개념** |

프로젝트 전 세대에서 "canonicalize"는 **프레임 회전 하나**만 의미했다.
최초 등장은 `01_test_DB_reconstruction/.../reconstruction.py:208`
(`canonical_surface_frame_rotation`, 2026-07-29)이고, 이후
`04_DB_v4/src/lemat_db_v4/geometry.py:39,76`이 정본이 되었다.

**c-origin canonicalization은 기존 DB에 적용된 적이 없다.** ARCAS의
`canonicalize_periodic_c_origin`을 기존 DB에 적용해 얻은 `best_shift`:

```
archive primplane_lemat (원본)     shift==0 : 17/60  (28.3%)
v4 prim_plane (OrientedBulk)       shift==0 :  7/22  (31.8%)
v4 prim_plane_terminated           shift==0 : 12/60  (20.0%)
```

이미 canonical이었다면 ~100%가 나와야 한다.

---

## 3. 계보 A — `adslab_v1` (기존 label 생산자)

**위치:** `03_GEN/06_AdslabPackage/adslab_v1/slab.py`

### 열거 (`_enumerate_terminations`, :892-925)

```python
frac_z -= np.floor(frac_z)              # [0,1) 로 fold
rounded = np.round(frac_z, decimals=6)  # 6 자리 반올림
unique_z, counts = np.unique(rounded, return_counts=True)
raw = sorted([(z, count/total) ...])    # frac_c 오름차순

# greedy merge: 아래에서 위로 sweep
for z, frac in raw:
    if merged and (z - merged[-1][0]) <= tol_frac:
        merged[-1][1] += frac           # 클러스터의 첫 원소와 비교
    else:
        merged.append([z, frac])
```

`tol_frac = boundary_epsilon / c_length` (`:138-139`), `c_length = |c|`.

### 절단 적용 (`_build_terminated_primitive_plane`, :930-948)

```python
frac_coords[:, 2] -= shift
frac_coords -= np.floor(frac_coords)    # ← 3 열 전부 fold
```

### 이 계보의 성질

- 절단 후보 = **반올림된 frac_c 값**. 같은 높이의 여러 원자는 하나의 후보다.
- `shift`는 **바닥**이 될 층을 가리킨다.
- 원(circle) 경계를 넘어 병합하지 않는다. `z=0` 근처와 `z=1` 근처는 절대 안 합쳐진다.
- 각 층을 **클러스터의 첫 원소**와 비교한다(직전 원소가 아니라).

### 알려진 결함 — `0.0`과 `1.0`을 별개 층으로 셈

fold 후 `1 − 1e-7`에 있던 좌표가 6자리 반올림에서 **`1.0`으로 올라간다.**
`1.0`은 주기적으로 `0.0`과 같은 평면인데, 이 코드는 **두 번째 fold를 하지 않아**
그것을 별도의 층으로 남긴다.

```python
frac_z -= np.floor(frac_z)              # [0,1)
rounded = np.round(frac_z, decimals=6)  # 1-1e-7 → 1.0  ← 여기서 0.0 과 갈림
                                        # (여기에 % 1.0 이 없다)
```

그 결과 (계보 C 실측):

- stored primplane 의 **22.9%** 가 `shift = 1.0` 을 나열
- **7.6%** 는 `0.0` 과 `1.0` 을 **둘 다** 나열 — 한 절단을 두 번 열거

계보 C는 `_layers`에 `% 1.0`을 추가해 이것을 고쳤다(§5). 계보 D는 후보 단위가
원자이므로 애초에 발생하지 않는다(§6).

---

## 4. 계보 B — DB_v2 ~ v5 재구축 (`shift` 사건과 그 수습)

**위치:** `17_DB_reconsturction/02_DB_v2_from_slab_ads/src/lemat_reconstruction/`
**원 문서:** `18_ARCAS_WORKSPACE/ARCAS_TEST/00_docs/shift_incident.md` (2026-08-05)

새로 열거하지 않는다. **계보 A가 만든 것을 사후 복원**하는 작업이다.
이 계보 전체가 하나의 사건에 대한 대응이므로, 사건부터 정리한다.

### 4.1 사건 — 자르기가 두 번 일어났다

의도했던 설계는 `top8×2`였다.

```
bulk 하나마다
   └─ γ 가 낮은 순으로 miller 8개
        └─ 각 miller 에서 γ 가 낮은 순으로 termination 2개   ← 이 2개를 자른다
```

설계상 각 면의 **첫 번째(t1)는 반드시 그 면의 최저 γ 절단**이어야 한다.

실제로는 이렇게 되었다.

```
primplane_lemat.db          ──shift_1──▶   primplane_lemat_gamma_top8x2.db
   (base, 안 자른 원본)                        (compact, 이미 한 번 잘린 것)
                                                        │
                                                     shift_2      ← 또 잘림
                                                        ▼
                                            prim_plane_terminated
```

`primplane_lemat_gamma_top8x2.db`는 **이름과 달리 이미 잘린 구조**를 담고 있고, 각
행의 `shift` 필드에 자기가 얼마나 잘렸는지(`shift_1`)가 적혀 있다. 그런데 다음
단계가 이것을 **안 잘린 것으로 보고 `shift_2`를 또 적용**했다.

결과적으로 최종 절단면이 `shift_1`도 `shift_2`도 아닌 **엉뚱한 높이**가 되었고,
애써 고른 "γ 최저 절단"이 아니게 되었다.

> 이 2단계 계보는 추측이 아니다. 복원 코드가 `base + shift_1 → compact`,
> `+ shift_2 → terminated`를 실제로 재생해 불변 DB와 일치함을 검증하고, 어긋나면
> 즉시 중단한다 (`reconstruction.py:828-845`).

### 4.2 피해 — 방향은 무손상, 껍질이 손상

**miller 축은 멀쩡하다.** 실수가 miller를 고른 **다음** 단계에서 일어났기 때문이다.

| | 의도본 | 실제본 |
|---|---:|---:|
| (bulk, miller) 쌍 | 1,442,422 | 1,442,284 |
| 포함관계 | — | **실제본 ⊂ 의도본 완전 포함** |
| Wulff 등장률 | 67.1% | **67.1% (동일)** |

**termination 축이 손상 지점이다.**

| 지표 | 의도본 | 실제본 | 차이 |
|---|---:|---:|---:|
| **면 단위: 최저 termination 보유** | **100%** | **68.8%** | **−31.2%p** ★ |
| └ 잃은 면 448,759개의 초과분 | — | 중앙 0.050 / p90 0.306 J/m² | |
| **등장면인데 가진 껍질이 전부 min+0.1 초과** | 0% | **12.0%** | ← 질적 위험 1순위 |
| slab 단위: 최저 termination | 54.9% | 45.6% | −9.3%p |
| 엄격 stable slab | 36.9% | 30.1% | −6.8%p |

가장 아픈 숫자는 첫 줄이다 — 고른 면의 **31.2%에서 두 껍질 모두 최저를 놓쳤다.**

질적으로 가장 위험한 것은 **12.0%** — "방향은 맞는데 껍질이 틀린" 샘플이다.
생성모델이 그 방향의 표면 원자 배열을 잘못 배울 수 있는 지점이다.

다만 분포가 무작위가 된 것은 아니다. 중앙값 슬랩은 여전히 최저 근처(0.006)이고,
안정 밴드 인구가 76% → 67%로 이동한 정도다.

전수 정량화: `06_Wulff/01_docs/v4_trainset_wulff_analysis.md` §4

### 4.3 수습 — 폐기하지 않고 손상을 라벨로 만들었다

2.63M 슬랩에 대한 계산이 이미 끝난 뒤였다. 그래서 버리는 대신 **각 샘플이 얼마나
어긋났는지를 숫자로 붙였다.**

```
dγ_term  = γ(이 슬랩) − γ_min(이 면)     그 면 안에서 얼마나 손해봤나
dγ_total = γ(이 슬랩) − ĝ(이 방향)       그 방향 최선 대비 얼마나 손해봤나
```

```
06_Wulff/03_Wulff_from_RPBE/out/v4_trainset_dgamma.parquet        실제본 2.61M
06_Wulff/03_Wulff_from_RPBE/out/top8x2_intended_dgamma.parquet    의도본 (대조군)
```

활용 방법 세 가지가 원 문서에 정리되어 있다.

1. **연속값 보상으로 흡수** — reward를 `dγ_total`로 주면 번진 꼬리가 자동 감점된다
2. **꼬리 절단** — `dγ_term > 0.3` 제거 (전체의 약 8%)
3. **선별 보충 계산** — "등장면인데 초과 > 0.1"인 면만 재계산 (약 17만 슬랩)

### 4.4 근본 해법 — 기록을 믿지 말고 구조를 측정한다

**이 사건의 진짜 교훈이고, ARCAS가 상속해야 할 원칙이다.**

문제의 뿌리는 `shift`라는 숫자가 **어느 좌표계 기준인지, 이미 적용됐는지 안 됐는지를
필드 이름만 보고 알 수 없었다**는 점이다. 값 자체가 애매하니 다음 사람이 또 틀린다.

그래서 `shift`를 **기록된 입력값**이 아니라 **완성된 구조에서 읽어낸 출력값**으로
재정의했다.

```
[옛 정의]  "내가 이만큼 잘랐다"
              ← 무엇에 대해? 이미 잘린 것에? 안 잘린 것에?

[새 정의]  "완성된 슬랩의 맨 위 원자층이,
            안 자른 원본에서 몇 번째 높이에 있던 층인가"
              ← 애매할 수 없다
```

`04_DB_v4/BUILD_CONTRACT.json`에 계약으로 박혀 있다.

> `shift_definition`: *fractional-c coordinate in immutable prim_plane of the
> parent layer that becomes the top surface in source slab_ads*

세 가지가 동시에 고정된다 — **기준 좌표계**(불변 원본), **기준 면**(맨 위),
**측정 방식**(구조를 봐서 역산). 이제 어느 단계에서 읽어도 같은 값이 나오고,
실수로 다시 적용하면 검증에서 걸린다.

### 4.5 도입한 규약

```
coord_frame       = "a_plus_x_b_xy_cross_plus_z_cz_positive"
top_convention    = "frac_c_isclose_1_wrap_false"
shift_convention  = "base_parent_layer_that_maps_to_ads_top"
```

`top_convention`이 핵심이다. **꼭대기 원자를 `frac_c = 1`에 명시적으로 배치**하고
`wrap=False`로 저장한다. 바닥 경계의 `frac_c = 0`은 허용한다.

이 규약이 §2.1(2)의 신정의 `shift`를 낳았다.

### 4.6 미확인 — 정직하게

**실수를 저지른 원본 캠페인 스크립트는 찾지 못했다.** 손상은 불변 원본
`slab_lemat_ads_top8x2.db`에 이미 들어 있고, `02_DB_v2_from_slab_ads/`와
`04_DB_v4/src/`는 그것을 복원·정정하는 코드라 버그가 없다.

확정된 것은 **"shift가 2단계로 적용됐다"는 계보 사실**(복원 코드가 전수 검증)과
**그 결과 피해**(전수 정량화)까지다. "어느 파일 어느 줄에서 두 번 먹였는가"는
미확인으로 남는다.

---

## 5. 계보 C — Junho `termination_scan.py` (2026-08-05)

**위치:** `17_DB_reconsturction/08_Codes_from_Junho/termination_scan.py`

스스로를 *"the single owner of termination enumeration"*으로 선언한 파일이다.
열거기와 same-plane gamma scan이 **모두 이곳을 거쳐** 규칙이 갈라지지 않게 한다.

### 기본 관점

> *"A cut lands ON an atomic layer, not in a gap."*
> 절단은 원자층 **위**에 놓인다. 빈 공간 한가운데가 아니다. 따라서
> `boundary_epsilon` 병합은 **거의 같은 절단의 중복 제거**이지 gap 찾기가 아니다.

### 층 목록 만들기 (`_layers`, :117-128) — 계보 A의 결함을 고침

```python
z = np.round(z - np.floor(z), 6) % 1.0    # ← 두 번째 fold 가 추가되었다
```

계보 A에는 없던 `% 1.0`이 붙어, 반올림으로 `1.0`이 된 좌표를 `0.0`으로 되돌린다.
§3의 22.9% / 7.6% 문제가 여기서 사라진다.

> **주의:** 이 수정은 열거를 **기존 label과 다르게 만든다.** 기존 label은 그 중복을
> 가진 채로 생산되었으므로, 계보 C의 열거 결과는 기존 label의 재현이 아니다.
> 계보 C 자신도 그것을 목표로 하지 않는다고 명시한다(아래 "미결" 참조).

### 두 preset

| | `_merge_label` (:131) | `_merge_periodic` (:142) |
|---|---|---|
| 진입점 | `z = 0` | **가장 넓은 gap 다음** |
| 원 경계 | 안 넘음 | **넘음** |
| 원점 의존 | 있음 | **없음** |

`_merge_periodic`의 진입점은 층 집합의 성질(가장 넓은 gap)이므로 셀 원점이 어디
있든 같은 결과가 나온다.

두 preset 모두 **클러스터의 첫 원소**와 비교한다(직전 원소가 아니라). 계보 C는
이것을 translation invariance가 깨지는 두 원인 중 하나로 지목했다.

### 측정 결과 (docstring 기록)

| 항목 | 결과 |
|---|---|
| gamma_min 영향 | 거의 없음 — 200 (bulk,miller) × 21,299 slab 에서 t1/t2 불일치 **20% → 19%** |
| | 800 surface 에서 label vs periodic gamma_min 차이 p50 = 0.0000 |
| **cut SET 영향** | **t1/t2 일치율 52% → 79~81%** |
| 근본 한계 | t1/t2 가 순수 z-평행이동 관계가 **아닌** 경우 **18.5%** — 어떤 merge 로도 못 고침 |
| `shift=0` | 양쪽 preset 모두 강제 포함 → 평가 대상 표면은 잃지 않음 |
| single linkage | **기각** — 0.45 떨어진 절단이 chaining 으로 합쳐짐 |

### 기존 저장물에 대한 측정

| 발견 | 비율 |
|---|---|
| stored primplane 이 `shift = 1.0` 을 나열 | **22.9%** |
| `0.0` 과 `1.0` 을 **둘 다** 나열 (한 절단을 두 번 열거) | **7.6%** |
| 면내 좌표가 `[0,1)` 밖 | **61.5%** |
| producer(3열 fold) 와 evaluator(z만 fold) 의 bookkeeping 불일치 | **5.5%** |
| label 자신의 표면이 **어떤 canonical 열거로도 도달 불가능한** 절단 위에 있음 | **9%** |

마지막 항목 때문에 계보 C는 이렇게 판단했다.

> *"Matching the producer bit-for-bit is not the criterion here:
> ... self-consistency is what the scan owes."*
>
> **bit 재현은 애초에 불가능하니 자기 일관성을 목표로 한다.**

### 미결

```
Open question (2026-08-05) — delete this note and the losing preset once it is settled.
```

현재 기본값은 `preset="label"`이다.

---

## 6. 계보 D — ARCAS 현행

**위치:** `src/arcas/structures/terminations.py`

### 계보 A/C와 근본적으로 다른 점: **간격의 중점**에서 자른다

계보 A/C는 "반올림된 frac_c 값" = 원자층 **위**를 자를 위치로 삼는다. ARCAS는 원자 높이를
모은 뒤 **층과 층 사이 간격의 중점**에서 자른다(`termination.yaml`의 `scan: mid_gap`).

층 위에서 자르면 그 지점이 정의상 경계이므로, 같은 물리 층 원자들의 `frac_c`가 부동소수
잡음(1e-16 ~ 1e-32)만큼 어긋나 있을 때 `mod`가 일부를 바닥으로, 일부를 천장으로 보낸다.
**반쪽 층이 만들어진다.** 실측으로 층 높이 cut은 `shift`에 `1e-13`만 더해도 50/50 전부
구조가 바뀌고, 중점 cut은 0/50이다 (`ARCAS_TEST/03_logs/2026-08-07_termination_scan_diagnosis.md`).

이 선택의 결과:

- `t_idx`가 **조밀 순번 1..n**이 된다. 자를 위치가 원자 위가 아니라 가리킬 대표 원자가 없다.
- 계보 C가 지적한 **"`0.0`과 `1.0`을 둘 다 나열"(7.6%) 문제가 구조적으로 없다.**
- 어느 원자들이 그 termination의 표면 층인지는 `candidate_group_ranks`·`atom_uid`로 남는다.

⚠️ 아래 §순위·병합은 **자를 위치를 정하기 위한 층 묶기**이지, `t_idx`를 부여하는 규칙이
아니다. 번호는 구조 중복 제거가 끝난 뒤 자른 위치 오름차순으로 다시 매긴다.

### 순위 (`rank_termination_atoms`, :105-135)

```python
key = (
    -round(height, ranking_decimals),      # Cartesian 높이 내림차순 (위 → 아래)
    round(frac_a, ranking_decimals),       # tie-break
    round(frac_b, ranking_decimals),
    atomic_number,
)
```

계보 A/C가 **아래→위**로 sweep 하는 것과 방향이 반대다.

### 병합 (`build_terminations`, :151-160)

```python
for candidate in ranked:
    if groups and groups[-1][0].normal_height_A - candidate.normal_height_A <= tol:
        groups[-1].append(candidate)       # 그룹의 첫(=최상단) 원소와 비교
    else:
        groups.append([candidate])
```

- tolerance는 **Cartesian Å 그대로** (§2.4의 차이 참조)
- **원 경계를 넘어 병합하지 않는다** → 계보 C의 `label` preset과 같은 성질

### 절단 적용 (`_build_primitive_plane`, :233-249)

```python
fractional = atoms.get_scaled_positions(wrap=True)     # 3 열 fold
fractional[:, 2] = np.mod(fractional[:, 2] - representative.fractional_c, 1.0)

same_top = np.isclose(original_heights, representative.normal_height_A,
                      atol=top_endpoint_tolerance_A)
fractional[same_top, 2] = 1.0                          # 꼭대기 명시 배치
atoms.set_pbc([True, True, False])
```

**0.2 Å 그룹 전체를 평평하게 만들지 않는다.** 대표와 수치적으로 같은 실제 높이
(`1e-8 Å`)에 있는 원자만 `frac_c = 1`로 올린다.

### 구조 중복 제거 — `equivalence.deduplicate_surfaces`

반올림 키(지문)를 쓰지 않고 **구조를 직접 맞대 본다.** `surfaces_equivalent`와 같은
`_compare`를 부르되, 정준화와 면내 정수 변환 탐색을 묶음당 한 번만 해서 재사용한다.

지문 방식을 버린 이유는 `np.mod(·, 1)`의 경계다. 0 근처 값이 `0.999999`로 감기느냐
`0.000000`으로 감기느냐가 1e-16 차이로 갈려, **같은 구조가 다른 지문**을 갖는다. 반올림
자릿수를 늘려도 반 칸 offset을 줘도 안 고쳐진다. 실측 거짓 분리 3.0~6.4%에 속도까지 3~5배
느렸다(`STRUCTURE_DECISIONS.md` §9 결정 1).

정밀 비교 앞에는 `profiles_may_match`가 원자 **높이 분포**로 먼저 거른다. 비교자가 허용하는
연산(정준 회전·면내 정수 변환·면내 평행이동)이 전부 법선 높이를 안 바꾸므로, 높이가 다르면
정밀 비교를 할 필요조차 없다. 면당 정밀 비교 22.7회 → 6.3회.

**중복 판정은 보수적이다** — 위아래 뒤집기도 면내 거울도 허용하지 않는다. 잘못 병합하면
반대 면을 영원히 잃지만, 잘못 갈라 두면 나중에 합칠 수 있다. 뒤집힌 쌍의 병합은 γ를 다루는
쪽에서만 한다(γ는 두 면의 평균이므로).

---

## 7. 우리 DB에 저장된 `shift`가 무슨 뜻인가

| 파일 | 행 수 | 컬럼/키 | 의미 | 신뢰 |
|---|---:|---|---|---|
| `00_DB_archives/primplane_lemat.db` | 4,679,811 | data 내 termination 목록 | 후보 절단 높이들 (base 기준) | ✅ |
| `00_DB_archives/primplane_lemat_gamma_top8x2.db` | 2,625,820 | kvp `shift` | **`shift_1`** — base→compact 적용분 | ✅ 계보용 |
| `00_DB_archives/slab_lemat_ads_top8x2.db` | 2,625,561 | kvp `shift` | **`shift_2`** — compact→terminated 적용분 | ✅ 계보용 |
| `04_DB_v4` / `07_DB_v5` `prim_plane_terminated_v4.db` | 2,625,561 | kvp `shift` | **신정의** — 맨 위 층의 base frac_c | ✅ |
| `07_DB_v5/01_structure/structure_metadata.parquet` | 2,625,561 | `shift` (double) | 신정의 | ✅ |
| `07_DB_v5/01_structure/slab_adsorption_v5.db` | 2,625,561 | `shift_legacy` | **구정의** — 바닥이 된 층 | ✅ |
| | | `shift` | 신정의 (metadata 에서 주입) | ✅ |
| `07_DB_v5/04_etc/gamma_all.parquet` | 70,251,976 | `shift_legacy` (**float32**) | 구정의 | ⚠️ ④ |
| | | `shift` (double) | 신정의. **2,346,135 행만** 채워짐, 나머지 NULL | ⚠️ |
| `07_DB_v5/04_etc/surface_id_map.parquet` | 2,625,561 | `shift_legacy`, `shift` (둘 다 double) | 조인 키 | ✅ |
| `07_DB_v5/04_etc/bulk_wulff.parquet` | 269,808 | `stable_shift`, `stable_shift_legacy` (리스트) | miller 별 동률 후보 | ✅ |
| `02_DB_v2/.../prim_plane_terminated_v2.db` | — | kvp `shift` | 신정의 | ✅ |
| | | `data.historical_lineage` | `shift_1`, `shift_2` 원본 보존 | ✅ |
| **`labeled_v4/labeled_v4_configs.parquet`** | 2,625,524 | `shift` | **신뢰 불가** — 버그 인지 전 생성 | ❌ ② |
| ARCAS `PrimitivePlane.shift` | — | — | 신정의. 단 **부모가 canonicalize 된 OrientedBulk** | ✅ |

---

## 7.5 이 데이터를 쓸 때 지킬 규칙

`shift_incident.md` §7에서 옮긴 것이다. 다섯 개 모두 실측 근거가 있다.

### ① `prim_plane_terminated`에 shift를 다시 먹이지 않는다

이름에 `terminated`가 붙어 있으면 **이미 잘린 것**이다. 여기서 슬랩을 만들 때는
**타일링 + 진공만** 한다. 코드 곳곳에 방어 주석이 있다.

```
"Build slab_ads without applying any additional termination shift."
"Build gamma geometry directly from prim_v2 with no new shift."
"Replay the historical shift branch exactly; never combine two shifts."
```

### ② `labeled_v4_configs.parquet`의 `shift`를 조인 키로 쓰지 않는다

이 파일(2,625,524행)은 **버그를 알기 전에 만들어져 `shift` 값을 신뢰할 수 없다.**
대신 이 경로를 쓴다 — 전수 100% 매핑이 검증되었다.

```
labeled_v4(bulk_id, miller, term_idx)
   → selected_top8x2.parquet  →  term_rank
   → surface_id = {bulk_id}_h{h}k{k}l{l}_t{term_rank}
```

> ⚠️ 이 파일의 `term_idx`는 **0~19 범위**로, v4의 `t{1|2}`와 **다른 것**이다.
> `t`는 그 면에서 선택된 2개 안에서의 순위(`term_rank`)다.

### ③ `shift`와 `shift_legacy`를 섞지 않는다

같은 행에서도 두 값이 다르다. §2.1 참조.

### ④ float32 조인 함정 — 실측 60% 유실

`gamma_all.parquet`의 `shift_legacy`는 **float32**로 저장돼 있다. float64로 반올림한
키와 그냥 조인하면 **60%가 조용히 새어나간다** (에러 없이 행이 사라진다).

```python
key = df.shift_legacy.astype('float64').round(6)   # 반드시 이렇게
```

**정체성 key로는 float `shift`보다 정수 `(primplane_db_id, term_idx)` 쌍이 안전하다.**

### ⑤ 절단면이 원자층 위에 있다는 사실 자체가 경계 모호성을 만든다

`shift`는 원자층의 높이 **그 자체**다. 그러면 **그 층의 원자를 슬랩 바닥에 둘지
꼭대기로 감을지**가 애매해진다. 6자리 반올림 하나로 갈릴 수 있다.

둘 다 실재하는 정당한 termination(상보 짝)이지만, **어느 쪽인지는 구조를 봐야
알 수 있다.** §4.4의 새 정의가 이것을 구조에서 읽는 이유다.

> 이 모호성은 계보 A~D 전부에 존재한다. 계보 A는 "바닥"으로, 계보 B·D는 "꼭대기"로
> 이름 붙였을 뿐 모호성 자체가 사라진 것은 아니다.

---

## 8. 계보별 용어 빠른 대조

같은 문장을 네 계보의 말로 옮기면 이렇게 된다.

> **"이 면을 자를 수 있는 위치의 목록"**

| 계보 | 뭐라고 부르나 | 원소의 정체 |
|---|---|---|
| A | `terminations` (`list[(shift, natoms_frac)]`) | 반올림된 frac_c |
| B | (열거 안 함) | — |
| C | `termination_shifts()` 반환값 | 반올림된 frac_c |
| D | `rank_termination_atoms()` → `groups` | **원자** |

> **"같은 절단으로 볼 범위"**

| 계보 | 이름 | 단위 | 실효 법선 tolerance |
|---|---|---|---|
| A | `boundary_epsilon` | Å → frac (`/\|c\|`) | `0.2 × c_z/\|c\|` |
| C | `BOUNDARY_EPSILON_A` | Å → frac (`/\|c\|`) | `0.2 × c_z/\|c\|` |
| D | `height_tolerance_A` | **Å** | **`0.2`** |

---

## 9. 아직 정하지 않은 것

| # | 미결 | 상태 |
|---|---|---|
| 1 | 병합 preset: `label` vs `periodic` | ✅ **해소.** 둘 다 층 **위**에서 자르는 방식이라 선택 자체가 무의미해졌다. ARCAS는 `mid_gap`을 채택했다 (D1) |
| 2 | tolerance 단위: fractional(`/\|c\|`) vs Cartesian Å | ARCAS만 Å. **의도한 차이인지 미확인** |
| 3 | 후보 단위: 원자 vs 반올림 frac_c | ✅ **해소.** ARCAS는 원자 높이 사이의 **간격**을 후보로 쓴다 |
| 4 | ARCAS가 계보 C의 `termination_scan.py`를 직접 쓸 것인가 | ✅ **안 쓴다.** `structures/termination_strategies.py`의 scan registry로 ARCAS 안에 구현했다 |
| 5 | 원본 캠페인의 double-shift 지점 | **미확인.** §4.6 — 계보 사실과 피해는 전수 검증됐으나 어느 스크립트가 두 번 먹였는지는 못 찾음 |
| 6 | 손상 라벨(`dγ_term`/`dγ_total`)을 ARCAS가 쓸 것인가 | 미논의. §4.3 — legacy 데이터 소비 시에만 해당 |

---

## 부록 A — 파일 위치

```
계보 A   03_GEN/06_AdslabPackage/adslab_v1/slab.py:892-948
계보 B   03_GEN/17_DB_reconsturction/02_DB_v2_from_slab_ads/
             src/lemat_reconstruction/reconstruction.py
계보 C   03_GEN/17_DB_reconsturction/08_Codes_from_Junho/termination_scan.py
계보 D   03_GEN/18_ARCAS_package/src/arcas/structures/terminations.py
         03_GEN/18_ARCAS_package/configs/structures/termination.yaml

회전 정본  03_GEN/17_DB_reconsturction/04_DB_v4/src/lemat_db_v4/geometry.py:39,76
DB 설명    03_GEN/17_DB_reconsturction/07_DB_v5/01_structure/README.md
           03_GEN/17_DB_reconsturction/07_DB_v5/04_etc/README.md
사건 원문  03_GEN/18_ARCAS_WORKSPACE/ARCAS_TEST/00_docs/shift_incident.md
```

## 부록 B — §4 사건의 근거 코드 위치

| 내용 | 위치 |
|---|---|
| 2단계 계보 추출 | `reconstruction.py:134-158` |
| 계보 재생·검증 (어긋나면 중단) | `reconstruction.py:828-845` |
| "두 shift 를 절대 합치지 마라" | `reconstruction.py:161-162` |
| 신정의 `shift` 산출 | `reconstruction.py:529-600` |
| 경계 원자 규칙 (`c_flipped`, 반대편 배치) | `reconstruction.py:290-302` |
| shift 재적용 금지 방어 | `builders.py:80`, `gamma.py:124`, `reconstruction.py:414, 938` |
| 계약 문서 | `04_DB_v4/BUILD_CONTRACT.json` |
| 피해 정량화 | `06_Wulff/01_docs/v4_trainset_wulff_analysis.md` §4 |
| 하류 우회 조인 | `05_Codes_Refactory/adslab_project/PIPELINE.md:69-85` |
| float32 함정 기록 | `07_DB_v5/04_etc/README.md` |

### 무결성 재확인

```bash
cd 02_DB_v2_from_slab_ads
python pilot_check.py --ids 1,2,3     # 계보 재생 + 왕복 검증 (ASE db 미사용 안전 모드)
```

통과 기록: 합성 양/음 c 왕복, 경계 중복 검출, 불변 ads 선두 1,000행 1,000/1,000,
무작위 1,000행(seed 20260729) 1,000/1,000, 무작위 10,000행 10,000/10,000.
