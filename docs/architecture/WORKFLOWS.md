# Workflow 계층과 property 저장

이 문서는 `src/arcas/workflows`와 `src/arcas/storage/property_repository.py`의 책임 경계, 계산 순서와
NaN 처리 규칙을 정리한다.

## 1. 계층과 두 방향의 무지

```text
scripts/       얇은 CLI. argparse + workflow 호출.            ← 물리 없음
   ↓
workflows/     "무엇을 어떤 순서로"                            ← 물리 공식 모름
   ↓                     ↓
calculations/         properties/
"어떻게 계산"         "결과 → 물성"                            ← 실행 방식 모름
   ↓                     ↓
   └────→ storage/ ←────┘
```

두 가지 무지가 계층을 지킨다.

- workflow는 γ 공식이나 anomaly 판정식을 직접 쓰지 않는다. `properties`/`adsorption`을 호출만
  한다.
- `properties`는 GPU, batch 크기, OOM 재시도를 모른다. 숫자 in, 숫자 out인 순수 함수다.

### 기계적으로 강제하는 장치

`run_wulff`의 시그니처에는 `executor`가 **없다**. Wulff는 계산이 아니라 γ 결과에 대한 후속
분석이므로, 계산 계층에 의존하면 계층이 뒤집힌다. 인자가 없으면 계산하고 싶어도 물리적으로
할 수 없다. 이 계약은 `tests/unit/workflows/test_workflow_layering.py`가
`inspect.signature`로 고정한다.

γ가 없는 termination을 만나면 직접 계산하러 가지 않고 **무엇이 부족한지 보고**한다.

```python
missing = property_repository.missing_gamma(expected_surface_ids)
# on_missing_gamma="error"  → 중단하고 surface_energy 를 먼저 돌리라고 알려준다
# on_missing_gamma="skip"   → 있는 것만으로 구성한다
# on_missing_gamma="report" → Wulff 를 만들지 않고 부족 목록만 돌려준다
```

## 2. 용도 → 실행기 대응

기본 실행기는 세 개뿐이다(`docs/architecture/CALCULATION_EXECUTION.md`).

| workflow | 사용하는 실행기 | 이유 |
|---|---|---|
| `surface_energy` | `relax=False` → `single_point_without_forces`<br>`relax=True` → `relaxation` | relaxation 없으면 force 불필요 |
| `wulff` | **없음** | γ property만 소비 |
| `adsorption` | `single_point_without_forces` 또는 clean-slab `relaxation` 1회 + 배치마다 `relaxation` | mobility에 따라 다름 |
| `energy_above_hull` | `single_point_without_forces` 또는 `relaxation` | **`mpa` method 전용** |
| `relaxation` | `relaxation` | 범용 |
| `electrocatalysis` | 없음 | 저장된 H/O/OH/OOH 흡착에너지만 소비 |

## 3. `surface_energy` — bulk 하나에서 `gamma_all` 만들기

```text
Bulk
 → 대칭적으로 서로 다른 Miller 열거      enumerate_symmetrically_distinct_millers
 → Miller마다 OrientedBulk                Bulk.orient
 → OrientedBulk마다 모든 termination      build_terminations
 → termination마다 gamma Slab             PrimitivePlane.build_slab(GAMMA)   # c_z 기준
 → Bulk 1회 + Slab 전부 single-point      CalculationExecutor
 → γ 계산                                 properties.calculate_surface_energy
 → surface_energy stage 저장              PropertyRepository
 → 같은 Miller 안에서 순위                → surface_ranking stage 저장
```

```python
result = run_surface_energy(
    bulk,
    executor=executor,
    property_repository=repository,
    part_name="b0001",
)
repository.export_gamma_all("gamma_all.parquet")
```

한 Miller의 실패가 나머지 Miller를 막지 않는다. 실패는 `result.failures`에 남는다.

> ⚠️ `write_ranking=True`(기본값)는 그 Bulk의 **모든** termination을 한 번에 계산할 때만
> 옳다. Miller를 나눠서 부분 실행할 때는 `write_ranking=False`로 두고, 전체가 모인 뒤
> `build_surface_ranking_rows`로 다시 계산한다. 그러지 않으면 나중에 termination이 추가될 때
> `is_best_termination`이 달라진다.

## 4. `adsorption` — legacy 체인을 그대로 옮긴 end-to-end

legacy `evaluate_adsorption_on_slab`(`04_ASE_relax/adslab/adsorption_energy.py`)의 순서를
그대로 따른다.

```text
Slab + Adsorbate + (n_heuristic, n_random)
 → heuristic / random Delaunay site 탐색
 → binding-atom placement + 20도 cone 회전
 → SOAP dedup 으로 configuration 선별
 → clean Slab 기준값 1회 계산, 전체에서 재사용
 → configuration마다 relaxation
 → anomaly code 0-4 판정
 → anomaly 제외 후 최저 E_ads 선택
 → adsorption stage 저장 (long)
```

### legacy와 같은 점

- `E_slab`은 **relaxation 없는 single-point**다. 기존 DB의 `E_ads`가 그 값으로 만들어졌다.
- `E_slab`과 `E_adsorbate`는 slab/adsorbate마다 **한 번만** 구해 모든 configuration이
  재사용한다. `CleanSlabReference`가 이 재사용 단위다.
- best는 anomaly code 1-4를 제외한 것 중 `E_ads` 최솟값이며, 후보가 없으면 anomaly 구조를
  대신 고르지 않고 `None`이다.
- clean Slab `[T,T,T]` / AdsorbateSlab `[T,T,F]`인 혼합 PBC를 유지한다. paired audit에서 이
  혼합 계약의 `E_ads` 편향은 32개 구조 평균 약 **0.049 eV**였고, 기존 결과 재현을 위해
  의도적으로 보존한다. 저장 시 `pbc_convention` 컬럼에 사실대로 기록한다.

### mobility 두 갈래 (2026-08-06 추가)

```text
adsorbate_only         tag=2 만 이동. legacy 기본값.
                       clean slab: single-point,  배치: 원본 Slab 위
surface_and_adsorbate  tag=1,2 이동.
                       clean slab: surface_only relaxation 먼저,
                       배치: relaxed slab 위
```

`surface_and_adsorbate`에서 clean slab을 먼저 완화하는 이유는 두 가지다. 첫째,
`E_ads = E_adslab − E_slab − E_ref`의 두 항이 같은 자유도로 완화되어야 표면 완화 에너지가
`E_ads`에 섞이지 않는다. 둘째, 완화되지 않은 표면에 흡착종을 올리면 첫 step에서 표면이 크게
움직여 배치 geometry가 무의미해진다.

mobility가 다른 `CleanSlabReference`를 넘기면 오류를 낸다. `E_slab`이 조용히 틀리는 것을 막는
장치다.

### ARCAS가 더한 것

- 탈착(code 2)은 `adsorption/anomalies.py`의 공통 접촉 기준을 사용한다.
  YAML `desorption_contact_multiplier`(기본 1.5), tag 2 ↔ tag 0/1 전체 쌍,
  a/b MIC·c 비주기이며 skin은 사용하지 않는다. Tower energy-force frame 선별도 같은
  함수를 사용한다. 해리·삽입·재구성과 best의 수렴 정책은 변경하지 않았다.
- `AdsorptionRunResult.anomaly_config`는 실제 사용한 frozen 설정이다.
  `store_adsorption_results()`는 이를 규칙 ID·ASE 버전과 함께 property part metadata에
  기록한다. 설정이 없는 결과나 다른 설정끼리의 혼합 저장은 오류이며, 직접 row API를
  사용하는 호출자는 설정 provenance를 별도로 보관해야 한다.
  `read_stage()`로 합친 표에는 특정 part의 설정을 표시하지 않는다. 실제 설정은 개별
  Parquet part metadata에서 조회한다.
- clean slab을 relaxation한 경우 그 최종 구조를 anomaly code 4(surface reconstruction)의
  reference로도 사용한다. legacy에는 code 4 자체가 없었다.

```python
clean = prepare_clean_slab_reference(slab, executor=executor)   # slab 당 1회
for label, adsorbate in adsorbates.items():
    result = run_adsorption(
        slab, adsorbate,
        executor=executor, n_heuristic=5, n_random=5,
        base_seed=2026, adsorbate_label=label, clean_slab=clean,
    )
```

## 5. `energy_above_hull` — bulk 안정성

```text
Bulk
 → PBE 눈금으로 total energy 계산       calculations (pbe method = SevenNet mpa modal)
 → 그 화학계의 모든 부분계 기준 상 조회  storage.hull_reference
 → convex hull 구성과 EAH 계산           properties.stability
 → bulk_stability stage 저장             storage.property_repository
```

### 왜 `mpa` method 여야 하는가

hull reference(`assets/databases/bulk/hull_reference_lemat/`의 `reference.csv`, LeMat-Bulk 515만 상.
`reference_id` `lemat_pbe17_filtered_20261026`. legacy parquet 199만 상도 경로를 주면 읽힌다)는
**PBE(+U) DFT** 에너지다. hull과 평가할 구조가 같은 이론 수준이어야 하므로 SevenNet도 PBE를
학습한 `mpa` modal을 써야 한다. RPBE를 학습한 `oc20` modal(= `oc20`/`oc20-d3`)을 쓰면 눈금이
어긋나 EAH가 통째로 틀린다.

`run_energy_above_hull`은 executor의 functional이 `mpa`가 아니면 **즉시 오류**를 낸다. 계산은
되지만 결과가 조용히 틀리는 것이 가장 위험하기 때문이다.

### 검증된 정확도 (2026-08-06)

| 항목 | 결과 |
|---|---|
| `E_mpa/atom − E_LeMAT-DFT/atom` (250 bulk) | 평균 **+0.0012**, 표준편차 **0.0106** eV/atom |
| 참조표만으로 hull 재구성 → 저장된 EAH 재현 | **20/20 오차 0.00e+00** |
| workflow end-to-end EAH vs LeMAT DFT (12 bulk, GPU) | 평균 +0.0040, 중앙값 \|Δ\| **0.0062**, 최대 0.0335 eV/atom |

즉 SevenNet `mpa`는 LeMat DFT를 약 10 meV/atom 수준으로 재현하며, 이 산포가 EAH 불확실성의
하한이다. `configs/properties/gamma_wulff.yaml`의 `stability` 문턱값은 이보다 충분히 커야 한다.

### hull 구성 방법

A-B-C 삼원계의 hull은 부분계 **전부**를 필요로 한다.

```text
{A}, {B}, {C}, {A,B}, {A,C}, {B,C}, {A,B,C}
```

`HullReferenceRepository`가 515만 행을 `hull_system` → 행 목록으로 한 번만 색인하므로, 조회는
부분계 이름을 만들어 dictionary를 찾는 것으로 끝난다. **실행 시작 시 한 번만 만들어 재사용한다.**

단원소 기준 상이 없는 원소가 있으면 hull이 정의되지 않으므로 그 bulk는 실패로 기록한다
(`missing_elemental_references`). 새 참조표는 89개 원소의 단원소 상을 갖고 있다(legacy parquet은 55개).

결과의 `hull_reference_id`는 폴더면 `provenance.json`의 `reference_id`, parquet이면 파일 이름이다.
두 표는 행 수와 필터가 달라 같은 bulk의 EAH가 다를 수 있으므로 이 열로 구분한다. 실데이터 확인(2026-11-02,
한강): 5,157,877행·660,882 화학계, `id` 정렬 후 seed 0 표본 300개를 각자의 hull 위에 올리면 단원소 누락 0,
hull 아래 0, hull 위 7, EAH 0.0000–3.1102(중앙값 0.2342) eV/atom.

```python
hull = HullReferenceRepository()        # 실행당 1회 (한강 glogin 약 37초, 515만 행, peak RSS 5.1 GiB)
results, failures = run_energy_above_hull(
    bulks, executor=CalculationExecutor("mpa"), hull_reference=hull,
    property_repository=repository, part_name="b0001",
)
```

## 6. `electrocatalysis` — 저장된 흡착에너지에서 과전압과 diagram 만들기

```text
O/OH/OOH (+ 선택 H) E_ads
 → configs/properties/electrocatalysis.yaml 보정
 → G_ads = E_ads + G_corr
 → (HER/)OER/ORR 과전압                       properties.electrocatalysis
 → 결과 YAML + 반응 수 × 2 free-energy diagram  workflows.electrocatalysis_run
```

### 물리 정의의 단일 소유자

물리식은 `properties/electrocatalysis.py` 한 곳에만 있다. workflow와 plotting 코드는 저장된
`ReactionFreeEnergyPath`를 소비하며 OER/ORR 부호나 전위 의존성을 다시 계산하지 않는다.

각 흡착종 `X`에는 correction 조건별로 다음 식을 적용한다.

```text
G_ads,X = E_ads,X + G_corr,X
```

- HER은 CHE 기반 열역학적 descriptor `η_HER = |G_H|`를 사용한다. kinetic barrier나 실험
  전류밀도를 포함하지 않는다.
- OER은 표준 4전자 associative 경로 `* → OH* → O* → OOH* → O₂ + *`를 사용한다.
  네 단계 자유에너지의 합은 `4 × U_eq`여야 하고, `U_L`은 가장 큰 단계 자유에너지로 정한다.
  과전압은 `η_OER = U_L - U_eq`다.
- ORR은 같은 intermediate를 역순으로 진행한다. 별도 부호 공식을 복제하지 않고 OER의 상태
  에너지와 전위 기울기를 함께 역변환한다. 과전압은 `η_ORR = U_eq - U_L`이다.

기본 평형전위는 HER 0 V, OER/ORR 1.23 V이며 보정값·수치 허용오차와 함께
`configs/properties/electrocatalysis.yaml`에서 읽는다. 현재 ARCAS 공개 API는 `O`, `OH`, `OOH`
세 흡착에너지를 **반드시** 요구하고 `H`는 **선택**이다. H가 있으면 solv/nonsolv의 HER/OER/ORR
여섯 경로를, 없으면 OER/ORR 네 경로만 계산한다. H가 없을 때 `result.reactions`는
`("oer", "orr")`, 두 HER 과전압 필드는 `None`이며 `overpotentials()`와 결과 YAML에는 HER 키
자체가 없다. OER/ORR 결과는 H 유무와 무관하게 같다. 값들은 반드시 같은 calculation method와
같은 adsorbate reference set에서 나와야 한다.

### 공개 API와 결과 조회

```python
result = run_electrocatalysis(
    {"H": E_H, "O": E_O, "OH": E_OH, "OOH": E_OOH},
    output_directory="results/catalyst-001",
    method_id="oc20-d3",
    adsorbate_reference_set_id="rpbe_d3bj_rhe_refs_v1",
)

overpotentials = result.overpotentials()
oer_solv = result.path("oer", "solv")

print(oer_solv.overpotential_V)
print(oer_solv.limiting_potential_V)
print(oer_solv.potential_determining_step)
print(oer_solv.step_free_energies_at_zero_V_eV)
print(oer_solv.free_energies_at_potential(1.23))
```

`ElectrocatalysisResult`는 존재하는 반응의 과전압과 `ReactionFreeEnergyPath`(H가 있으면 여섯,
없으면 넷)를 가진 immutable 결과 객체다. `reactions`가 어떤 반응이 있는지를 한 곳에서 알려 준다. `path(reaction, correction)`으로 한 경로를 고르면 상태 이름, 0 V 상태·단계 자유에너지,
전위 기울기, PDS, `U_L`, 과전압을 조회할 수 있다. `free_energies_at_potential(U)`는 기록된 전위
기울기를 이용해 지정 전위의 상태 자유에너지를 반환한다.

### 저장과 그림 계약

한 실행은 다음 두 파일만 만든다.

```text
electrocatalysis_result.yaml  입력 E_ads, correction, provenance, 과전압, 단계별 자유에너지
free_energy_diagram.png       (HER/)OER/ORR × solv/nonsolv panel (H가 있으면 3×2, 없으면 2×2)
```

이미 둘 중 하나라도 존재하면 덮어쓰지 않고 `FileExistsError`를 낸다. 별도 plot metadata를 만들지
않으며 재현에 필요한 숫자는 `electrocatalysis_result.yaml` 한 곳에만 기록한다.

그림의 각 상태는 수평 실선, 일반 상태 연결은 점선이다. `U = 0 V`는 검은색, 평형전위는 주황색
경로로 표시한다. `η`, PDS와 과학적 아래첨자 표기 `$U_{\mathrm{L}}$`는 HER/OER의 왼쪽 위,
아래로 진행하는 ORR의 왼쪽 아래에 둔다. OER/ORR 평형전위 경로의 PDS 연결만 빨간색 반응 방향
화살표로 바꾼다. 이 화살표와 점선은 transition-state barrier가 아니라 상태 사이의 연결 및 PDS
강조다. 그림 크기·글꼴·범례·설명문 위치·PDS 화살표 스타일은 모두
`electrocatalysis.yaml`에서 변경할 수 있다. 그림 크기는 행 수와 무관하게 `figure_size_inches`를
그대로 쓴다. 코드가 행 수에 따른 크기 규칙을 만들지 않으므로, 2×2에 맞는 크기가 필요하면 호출자가
다른 설정을 `config=`로 넘긴다.

## 7. property 저장 — stage 분리 + 조회 시 합성

`property_stability`의 컬럼은 한 번에 채울 수 없다. 다음 **의존 사슬**이 있다.

```text
L0  구조만 있으면 채워짐        surface_id, bulk_id, miller, area_A2
L1  bulk single-point 1회       E_bulk_per_atom_eV
L2  slab single-point (면마다)  E_slab_eV
L3  L1+L2 산술                  gamma
L4  같은 (bulk, miller) 집계    gamma_min_in_miller, is_best_termination
L5  같은 bulk 전체 Wulff        wulff_ok, gamma_hull, is_miller_on_wulff, ...
```

L4와 L5가 **집계**라는 것이 핵심이다. surface 하나만 계산해서는 절대 채울 수 없다.

### L4와 L5의 대표 termination은 같은 규칙으로 고른다

한 Miller에서 "대표 termination"을 고르는 일이 L4와 L5 두 곳에 나온다. 두 곳이 다르게 고르면
DB가 같은 질문에 두 가지로 답하므로, 규칙은
`arcas.properties.wulff.representative_order_key` **한 곳에만** 둔다.

```text
대표 = (γ, t_idx, surface_id) 가 가장 작은 termination      음수 γ 도 그대로 대표가 된다
```

| | 음수 γ 처리 |
|---|---|
| L4 `gamma_min_in_miller` / `is_best_termination` | 음수를 **그대로** 담는다 |
| L5 Wulff | γ<0이 하나라도 있으면 `wulff_ok=False`, `fail_reason="negative_gamma"` |

`is_best_termination`은 γ 차이가 `tie_tolerance_J_m2`(1e-4) 안이면 **동률을 모두 True**로 둔다.
그 안에서는 물리적으로 구분되지 않는 값이므로, 하나만 골라 True로 두면 어느 것이 뽑히는지가
부동소수점 순서에 좌우된다.

### hull 거리는 두 항으로 나눠 저장한다

```text
gah_termination  = gamma - gamma_min_in_miller                      ≥ 0
gah_miller       = max(0, gamma_min_in_miller - gamma_hull_neighbors)  ≥ 0
gamma_above_hull = gah_termination + gah_miller                     ≥ 0
```

| 항 | 뜻 | 0이 되는 때 |
|---|---|---|
| `gah_termination` | 같은 Miller 안에서 최선 termination보다 얼마나 손해인가 | best termination일 때 |
| `gah_miller` | 이 Miller가 Wulff에 나타나려면 γ가 얼마나 더 내려가야 하나 | 이미 나타나고 있을 때 |

`gamma_hull_neighbors`는 **이 Miller를 빼고** 나머지 면들만으로 Wulff를 다시 지었을 때 그
다면체가 이 방향으로 뻗은 거리다.

Wulff에 **나타나지 않는** 면은 빼도 다면체가 변하지 않으므로 이웃 hull이 전체 hull과 같다.
계산으로 확인된 항등식이다(legacy off-wulff 332,447건과 재빌드 18,693,990행 모두 최대 차이 0.0).
그래서 `unstable_gamma_hull_neighbors`는 볼록껍질을 다시 풀지 않고 **복사로 채운다** —
`neighbor_hulls` 루프는 stable 인덱스만 도는데, 그 루프가 Wulff 단계 비용의 대부분이다.

> 2026-08-10 이전에는 이 열을 아예 저장하지 않고 `flatten_by_miller`가 조회할 때마다
> 항등식으로 되돌렸다. 그러면 stage를 직접 읽는 소비자에게는 열이 비어 보여 항등식을 스스로
> 알아야 했으므로, 저장하는 쪽으로 바꿨다. `bulk_wulff`는 legacy 30열 → **31열**이 된다.

`gamma_above_hull = 0`은 **"이 Miller가 Wulff에 있고, 그 안에서 최선 termination"** 이라는 뜻으로,
`is_surface_on_wulff`와 같은 판정이다.

세 값은 **허용오차 없이 원값 그대로** 저장한다. 허용오차는 `is_surface_on_wulff`를 판정할 때만
쓴다(`on_wulff_tolerance_J_m2`, 1e-4). 그래야 나중에 기준을 바꿔도 원본을 다시 계산하지 않고
판정만 다시 하면 된다.

> 이 분해는 legacy를 바꾸는 것이 아니라 **쪼개는 것**이다. legacy `property_stability`
> 2,612,714행으로 검산한 결과 `gah_termination + gah_miller`가 legacy `gamma_above_hull`과
> **99.9994 %** 일치했다(최대차 1.6e-3).

### `wulff_ok=False`일 때 무엇을 남기는가

| 컬럼 | 출처 | 값 |
|---|---|---|
| `gamma_min_in_miller`, `is_best_termination`, `gah_termination` | L4 | **채운다** |
| `fail_reason`, `is_negative_gamma_in_bulk` | L5 | **채운다** |
| `gamma_hull_in_miller`, `is_miller_on_wulff`, `wulff_area_ratio_in_miller`, `gah_miller`, `gamma_above_hull`, `is_surface_on_wulff` | L5 | `null` |

`is_miller_on_wulff`를 `False`로 채우면 안 된다. `False`는 *"Wulff를 만들었고 이 면은 거기 없었다"*
는 뜻이라 *"Wulff 자체가 없다"* 와 다르다. 섞으면 집계가 조용히 틀린다.

**최소 γ 문턱값은 없다.** 예전에는 γ를 삭제한 뒤 남은 값에 하한 0.01을 걸었는데, 그러면
γ=−0.1은 삭제되어 통과하고 γ=+0.005는 실패하는 역전이 생긴다. 실측(LeMat 269,808 bulk)에서
음수 γ를 가진 bulk의 **79.35 %가 저차원(0/1/2D)** 결합망이었고(대조군 7.11 %, odds ratio
50.2), γ가 가장 낮은 면이 곧 Wulff shape를 지배하는 면이다. 따라서 그 면을 지우고 만든 shape는
근사가 아니라 다른 문제의 답이다. 값은 남기고 Wulff 구성만 거부한다.

Wulff를 만들 수 없는 Bulk도 `bulk_wulff`에 `wulff_ok=False` row로 남긴다. 실패를 저장하지
않으면 "아직 계산하지 않은 Bulk"와 "계산했지만 Wulff가 성립하지 않는 Bulk"를 구분할 수 없다.

```text
no_finite_gamma      유한한 γ 가 하나도 없다
negative_gamma       γ < 0 인 면이 있다 (저차원 결정일 가능성)
zero_gamma           γ == 0 인 면이 있다 (WulffShape 가 NaN 정점을 만든다)
prim_hkl_collision   R-trigonal 변환에서 Miller 가 겹쳤다
post_guard_failed    면적합·부피 사후검사 실패
wulff_error:<Type>   pymatgen 예외
```

### 왜 wide 한 장이 아니라 stage 분리인가

260만 행 wide 테이블을 여러 shard가 부분 갱신하면 lost update가 난다. stage마다 독립된
append-only dataset에 쓰면 병렬 쓰기가 안전하고, 이미 계산한 것을 재계산하지 않는다.

```text
<property_root>/
├── surface_energy/    part-*.parquet   L1~L3   key = surface_id     (legacy gamma_all)
├── surface_ranking/   part-*.parquet   L4      key = surface_id
├── bulk_stability/    part-*.parquet   독립    key = bulk_id        (legacy eah_eV_atom)
├── bulk_wulff/        part-*.parquet   L5      key = bulk_id        (legacy bulk_wulff)
└── adsorption/        part-*.parquet   독립    key = configuration_id  ← long
```

`bulk_stability`와 `adsorption`은 surface 사슬과 **독립**이다. 앞 단계를 기다리지 않고 따로
채울 수 있다.

### NaN 처리 — 별도 로직이 없다

`build_stability_table()`이 `surface_energy`를 기준으로 left join하므로, 아직 계산하지 않은
stage의 컬럼은 join miss가 되어 자동으로 `null`이 된다. 채우기 로직이 필요 없다는 것이 이
구조의 이점이다.

```python
table = repository.build_stability_table()   # 없는 stage 컬럼은 전부 null
repository.missing_stages()                  # {"surface_ranking": 12034, "bulk_stability": 340}
# → 여기 나오는 stage만 다시 실행하면 채워진다
```

### adsorption만 long인 이유

legacy `property_adsorption.parquet`은 흡착종 4종 × 7필드 = **28컬럼**이라 흡착종이 하나 늘
때마다 컬럼이 7개 늘어난다. 저장은 "한 행 = 한 configuration"인 long으로 하고, legacy 형태가
필요할 때만 변환한다. 나머지 세 stage는 컬럼이 고정이라 좁은 wide가 자연스럽다.

```python
repository.build_adsorption_table(["H", "O", "OH", "OOH"])
# → E_ads_best_H, E_ads_H(list), converged_H(list), anomaly_H(list),
#   n_valid_H, is_best_H(list), source_H(list), ... 흡착종마다 7컬럼
```

### legacy 형식 내보내기

```python
repository.export_gamma_all(path)      # legacy gamma_all.parquet
repository.export_bulk_wulff(path)     # legacy bulk_wulff.parquet
repository.export_stability(path)      # legacy property_stability.parquet
repository.export_adsorption(path)     # legacy property_adsorption.parquet (wide)
```

legacy에 있으나 ARCAS 계산으로 만들 수 없는 `eah_eV_atom`(Materials Project energy above
hull)은 외부 입력이므로 여기서 만들지 않는다.

## 8. Tower VASP의 범용 single-point 경계

Tower VASP는 두 종류의 입구를 지원한다.

- 기존 energy-force validation: SevenNet reference pool과 VASP를 바로 비교한다.
- 범용 single-point: 호출자가 고른 `AtomicStructure` iterable을 VASP static task로 실행하고
  task당 raw 결과만 반환한다.

범용 공개 API는 다음 세 단계다.

```python
from arcas.workflows import (
    create_tower_vasp_single_point_bundle,
    run_tower_vasp_campaign,
    collect_tower_vasp_single_point_results,
)
```

`create_tower_vasp_single_point_bundle()`은 구조를 한 번만 순회하며, source PBC와 계산용 TTT
PBC를 별도 저장한다. 선택적 context는 `논리 상대경로 → 원본 파일` mapping으로 받아 계산
schema와 분리하고 SHA256으로 고정한다. `frame_id`는 기존 queue wire 호환을 위해 남지만 새 campaign에서는
`frame_id == structure_id`다. `run_tower_vasp_campaign()`은 scheduler 무관 queue·heartbeat·lease
로직(`tower_vasp/engine/`, PBS·Slurm adapter는 `for_<site>/`)을 계산 목적과 무관하게 재사용한다. lease recovery는 scan 뒤 worker가 terminal로 옮긴 claim을
정상 전이로 보고 건너뛴다(2026-10-14, SCALAR v3 campaign의 controller 중단 수정). `collect_tower_vasp_single_point_results()`는 성공과
최종 실패를 한 행씩 반환하며 입력 구조 ID·force 길이·nullable 결과 계약도 재검사한다. Finalize는
terminal 성공·실패의 개수뿐 아니라 정확한 task ID 집합을 결과와 대조하고, raw
campaign/frame/success status가 task 신원과 다르면 포장을 중단한다. 다만 adsorption energy,
surface energy, metric은 계산하지 않는다.

범용 campaign은 `TowerVaspCampaignConfig`와 VASP/method/HPC(schema 8) 설정만 읽는다. 기존
energy-force 전용 validation·SevenNet execution·anomaly·batch-profile 설정은
`EnergyForceWorkflowConfig`에 묶이며 generic campaign에는 존재하지 않는다. 저장 directory도
계산 종류별로 나뉘므로 generic 결과에 `energy_force_pairs`가 생기거나 기존 energy-force 결과에
`single_point_results`가 새 필수 directory로 추가되지 않는다. manifest schema 1의 기존
energy-force campaign은 원본 파일을 바꾸지 않고 compatibility loader로 계속 연다.
`vasp_single_point` campaign에는 `EnergyForceWorkflowConfig`를 붙일 수 없고, 반대로
`energy_force_validation`은 해당 child config 없이는 생성되지 않는다.

surface/adsorbate/best configuration 같은 관계는 범용 schema에 넣지 않는다. 그런 의미는 호출한
workspace가 `context/` 파일에 기록하고 raw `structure_id`와 join한다. 따라서 새 validation
질문이 생길 때마다 `tower_vasp/<property>/` 모듈을 추가하지 않는다.

## 9. 검증 범위

`tests/unit/workflows/test_workflow_layering.py`가 GPU 없이 다음을 고정한다.

- `run_wulff` 시그니처에 `executor`/`backend`/`method`가 없을 것
- γ가 없을 때 계산하지 않고 부족 목록을 보고할 것
- bulk 하나 → 전 Miller×termination → γ → Wulff → stability join이 이어질 것
- Miller마다 best termination이 정확히 하나일 것
- clean slab 에너지를 모든 configuration이 재사용할 것
- `E_ads = E_adslab - E_slab - E_ref`가 그대로 성립할 것
- best가 anomaly code 1-4를 제외할 것

electrocatalysis unit test는 다음 계약을 별도로 고정한다.

- 기본 solv/nonsolv 보정값과 여섯 과전압
- 이상적인 HER/OER/ORR의 과전압이 0이 되는지
- ORR 상태·단계·전위 기울기가 OER의 정확한 역경로인지
- OER 네 단계의 합이 `4 × U_eq`인지
- 동일 입력에서 결정론적인 3×2 그림과 결과 YAML을 만드는지
- `H`를 생략하면 HER만 빠지고(2×2 그림, HER 키 없는 YAML) OER/ORR 경로는 바뀌지 않는지
- OER/ORR 평형전위 PDS 화살표의 방향과 `$U_{\mathrm{L}}$` 표기
- 기존 결과 파일을 덮어쓰지 않는지

실제 LeMAT bulk 1개(`Ga2Rh10Zr4`)로 19 Miller × termination = 248면이 실패 0으로 통과하는
것을 확인했다. 실제 SevenNet 수치는 GPU 실증 단계에서 별도로 검증한다.

## Generic NEB workflow (2026-10-24)

`workflows.neb_run.run_neb()`는 endpoint 확인, 수치 엔진 호출, properties 분석, repository 저장과
PNG/SVG 출력을 연결합니다. 물리 장벽 산술은 `properties.reaction_path`, optimizer는
`calculations.neb.execution`이 소유합니다. `plot_reaction_energy_diagram()`은 사용자가 전달한
공통 기준 IS/TS/FS 높이를 포물선 모양으로 연결하는 표시 함수이며 CHE 보정을 계산하지 않습니다.
사용 예제·상태 의미·resume 계약은 [NEB](NEB.md)를 참고하십시오.


## Native band와 공통 반응 경로 출력 (2026-10-27)

native VASP의 endpoint/ordinary/CI/검증 task 순서는 Tower가 소유하고,
`calculations`는 반응별 anomaly나 장벽 공식을 import하지 않는다.
동일 원자 UID와 고정 cell/mask는 backend 중립 `prepare_band`/`validate_band`를 재사용한다.
세부 task·부모 commit·재시작 계약은 [TOWER_VASP_NEB.md](TOWER_VASP_NEB.md)를 따른다.

그림은 `reaction_path_report.export_report(summary, history, output_directory=..., config=...)`가
`ReactionPathSummary` 또는 같은 mapping과 scalar 수렴 기록만 받아 CSV/PNG/SVG로 출력한다.
`history`는 `stage_id`, `step`, `residual`을 담으며 IDPP 목적함수는 여기에 섞지 않는다.
`plot_path`, `plot_convergence`, `plot_diagram`을 별도로 호출할 수도 있다. 공통 설정은 기존
`ReactionPathConfig`이며 새 report는 executor, 모델, scheduler나 NEB 실행 workflow를 import하지 않는다.

기존 `neb_run.plot_reaction_energy_diagram`과 `regenerate_neb_outputs`는 호환 wrapper/adapter로 남는다.
실제 이미지의 에너지 profile은 관측 점을 표시한다. supplied 상태·TS 높이의 도식만
`plot_diagram`에서 두 포물선 가지로 연결한다. 곡률과 가로축은 반응 속도 또는 새로운 TS 검증을 뜻하지 않는다.
