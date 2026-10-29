# Adsorption 기능 배치 설계

이 문서는 기존 `adslab_v1`에서 보존할 기능을 ARCAS의 어느 계층에 배치했는지 정리한다.
현재 첫 vertical slice는 Adsorbate 조회, site 탐색, 단일 placement, 여러 configuration sampling,
추가 geometry validation과 Parquet manifest 재생성까지 구현되어 있다.

## 1. 기본 원칙

- 하나의 `AdsorbateSlab`은 하나의 Slab에 하나의 배치 configuration을 적용한 구조다.
- 설정 객체의 생성자는 데이터를 저장하고 검증만 한다. 생성자 안에서 수백 개 구조를 만들지 않는다.
- 대량 생성 기능은 삭제하지 않는다. 명시적인 generator/service API로 옮긴다.
- 무작위 선택에는 항상 seed 또는 `numpy.random.Generator`를 주입하고 provenance에 기록한다.
- 구조 생성, simulation 실행, 결과 분석과 저장을 서로 분리한다.
- Adsorbate reference set은 adsorption 구조 생성 옵션이 아니다. 이후 Calculation 계층이
  `CalculationMethodRegistry`에서 method를 조회하면 그 method에 맞는 set이 함께 정해진다.
- `AdsorbateSlab`과 placement provenance에는 method나 reference set을 기록하지 않는다. 같은 구조를
  서로 다른 계산 방법으로 평가할 수 있어야 하기 때문이다.

개념적인 사용 흐름은 다음과 같다.

현재 한 개 site를 배치하는 가장 작은 호출 단위는 다음과 같다.

```python
import numpy as np

from arcas.storage import AdsorbateRepository
from arcas.adsorption import AdsorptionConfig, find_random_sites, place_adsorbate

config = AdsorptionConfig.from_yaml()  # 실행 시작 시 한 번만 읽는다.
adsorbate = AdsorbateRepository().get_by_smiles("*O")
rng = np.random.default_rng(2026)
site = find_random_sites(slab, 1, rng, config=config.sites)[0]
adsorbate_slab = place_adsorbate(
    slab,
    adsorbate,
    site,
    rng,
    base_seed=2026,
    config=config.placement,
)
```

`sample_adsorbate_slabs()`는 위 단일 배치를 여러 site와 augmentation에 대해 iterator로 호출한다.
성공 구조와 실패 record를 한 건씩 반환하므로 수백 구조를 객체 하나에 쌓지 않는다.

## 2. 모듈별 책임

```text
src/arcas/
├── structures/
│   ├── tagging.py                  # Slab tag=0/1, surface side 판정
│   └── structure_validation.py     # normal, vacuum, PBC, periodic-image 검사
│
├── calculations/
│   └── registry.py                 # method ID → 계산·reference 설정 조회
│
├── adsorption/                     # Adsorbate 와 흡착 configuration 이 한 패키지에 있다
│   ├── adsorbate.py                # Adsorbate 구조, SMILES, binding atom
│   ├── adsorbate_slab.py           # configuration 한 개를 나타내는 구조 객체
│   ├── sites.py                    # ontop/bridge/hollow 및 Delaunay random site
│   ├── placement.py                # binding atom 배치, 20° cone 회전, 높이 이동
│   ├── collision.py                # covalent radius 기반 overlap 회피
│   ├── adsorption_config.py        # immutable site/placement YAML 설정
│   ├── sampling.py                 # 여러 후보, child seed, 개별 성공/실패
│   ├── deduplication.py            # 완성 configuration 의 SOAP 중복 제거
│   ├── anomalies.py                # code 0-4 판정
│   ├── adsorption_results.py       # 결과 dataclass
│   └── adsorption_validation.py    # clearance, periodic image, exact rebuild
│
├── storage/
│   ├── adsorbate_repository.py     # assets 의 adsorbate DB 조회 및 변환
│   ├── adsorbate_reference_repository.py  # method 호환성 검사 + 원소 조성별 E_ref 합산
│   └── adsorption_manifest.py      # 재생성용 placement provenance part
│
├── workflows/
│   └── adsorption_run.py           # placement → simulation → result orchestration
│
└── properties/
    └── adsorption_energy.py        # anomaly, E_ads, valid minimum 선택
```

파일은 각 기능 구현을 시작할 때 생성한다.

## 3. 기존 기능의 이동 위치

| 기존 기능 | ARCAS 위치 | 처리 방침 |
|---|---|---|
| Adsorbate 구조, SMILES, binding index | `adsorption/adsorbate.py` | 명시적 필수값과 검증 추가 |
| pickle/ID/SMILES 조회 | `storage/adsorbate_repository.py` | legacy pickle reader와 새 schema 분리 |
| Pymatgen ontop/bridge/hollow | `adsorption/sites.py` | site source/type metadata 기록 |
| Delaunay random site | `adsorption/sites.py` | xy PBC와 seed를 명시적으로 처리 |
| binding atom 또는 COM 배치 | `adsorption/placement.py` | mode를 enum/config로 표현 |
| adsorbate 회전 | `adsorption/placement.py` | sampled rotation과 RNG seed 기록 |
| covalent radius collision 회피 | `adsorption/collision.py` | solver 실패와 fallback을 숨기지 않음 |
| site/angle/z-offset provenance | `AdsorbateSlab` metadata | configuration마다 완전하게 저장 |
| SOAP configuration dedup | `adsorption/sampling.py` | 후속 기능; 선택 dependency, threshold 기록 |
| dissociation/desorption/intercalation/reconstruction | `adsorption/anomalies.py` | 공통 판정 함수. 탈착은 skin 없는 공유결합 반지름 기반 접촉 검사 |
| 최저 유효 adsorption energy | `adsorption/adsorption_results.py` | anomaly 제외·최저 에너지 선택. 에너지 산술식은 properties에 유지 |
| surface normal/vacuum/PBC 검증 | `structures/structure_validation.py` | 모든 Slab에 공통 적용 |
| adsorbate periodic image 검사 | `adsorption/adsorption_validation.py` | adsorption configuration에만 적용 |

## 4. tag와 mobility

Slab 생성 시 surface tagging을 완료하고, AdsorbateSlab 생성 시 기존 tag 0/1을 보존하면서
adsorbate 원자에 tag 2를 부여한다. adsorbate를 붙인 뒤 surface tag를 다시 계산하지 않는다.

mobility/selective dynamics는 구조 생성이 아니라 simulation config가 결정한다. 실제로 적용한 mask는
각 run의 provenance에 저장한다.

## 5. 대량 생성

대량 configuration 생성은 실제로 필요하다. 삭제 대상은 그 기능이 아니라 다음 legacy 결합이다.

```text
AdsorbateSlabConfig(...) 생성
→ site 탐색
→ 모든 회전/배치 생성
→ atoms_list 전체를 메모리에 보관
```

새 API는 다음을 지원해야 한다.

- 한 개 site에 한 개 configuration 생성
- 여러 site를 iterator로 순차 생성
- 필요한 경우 명시적으로 list/batch 생성
- 전체 후보 수 제한
- seed와 각 후보의 provenance 기록
- 한 후보 실패가 전체 batch를 숨기지 않도록 개별 상태 반환

따라서 대량 작업 능력은 유지하면서 메모리 사용과 숨은 부작용을 줄인다.

현재 sampling은 다음을 보장한다.

- heuristic mode는 legacy처럼 발견된 site를 모두 사용한다.
- random mode에만 YAML의 `num_random_sites`를 적용한다.
- site 탐색 stream과 각 `(site_index, augmentation_index)`에 독립적인 child seed를 쓴다.
- 앞 configuration이 실패해도 뒤 configuration의 seed와 좌표는 바뀌지 않는다.
- 예상 가능한 collision/geometry 실패는 site와 seed를 포함한 실패 record로 반환한다.

## 6. 현재 확정된 site와 placement 규칙

### Heuristic site

- Slab의 기존 `tag=1`을 pymatgen에 `surface`로 명시한다. pymatgen이 surface를 다시 판정하지 않는다.
- `AdsorbateSiteFinder.find_adsorption_sites(distance=0)`을 사용한다. 실제 높이는 collision 단계가 정한다.
- `ontop`, `bridge`, `hollow` 좌표 합이 pymatgen의 `all`과 일치하는지 검사한다.
- 난수를 사용하지 않고 `(site_type, x, y, z)`로 정렬한다.

### Random Delaunay site와 배치

- legacy와 같이 surface 원자를 면내 3x3로 타일링하고 중앙 cell을 포함하는 삼각형만 사용한다.
- 각 삼각형에서 같은 수를 표집하는 legacy 분포를 유지하며, 난수는 전달받은
  `numpy.random.Generator`만 사용한다.
- 흡착종은 binding atom을 site에 맞추고, 법선 기준 `heuristic_tilt_cone_deg`(기본 20°) cone
  안에서만 기울인다. z 회전은 `[0, 360)` 균일, cone 표집은 legacy와 같이
  `cos(theta) ~ U(cos(cone), 1)`이다. heuristic mode와 완전히 같은 회전 규칙이다.
- 따라서 provenance에 `placement_anchor="binding_atom"`과 선택된 `binding_idx`를 기록한다.
- legacy `adslab_v1`에는 center of mass anchor와 완전 3차원 random rotation을 쓰는
  `mode="random"`이 있지만, production campaign(`04_ASE_relax/adslab/adsorption_energy.py`)은
  `heuristic`과 `random_site_heuristic_placement`만 사용했다. 즉 COM anchor는 실제 DB 생성에
  쓰인 적이 없으므로 ARCAS도 구현하지 않는다. 기존 ARCAS 시험 manifest를 재생성할 때만
  `placement_anchor="center_of_mass"`를 읽어들인다.

### Collision과 제외한 legacy 확장

- covalent radius 합과 `interstitial_gap_A`를 목표 거리로 사용한다.
- 우선 legacy와 같은 `scipy.optimize.fsolve`를 사용하고, 수렴 실패를 오류로 드러낸다.
- 충돌 후보 원자쌍이 하나도 없으면 legacy의 위험한 `scaled_normal=0` fallback을 사용하지 않고 오류를 낸다.
- upstream에 없고 기존 campaign에서 활성 사용이 확인되지 않은 `z_random`과 `allow_overlap`은 구현하지 않는다.

## 7. PBC와 vacuum 규칙

세 단계의 PBC 역할을 구분한다.

1. Site 탐색과 collision 계산에서는 z 방향 wrap을 막기 위해 임시로 `[True, True, False]`를 사용한다.
2. 완성된 `AdsorbateSlab`은 legacy 계산 입력과 동일하게 `[True, True, False]`를 사용한다.
3. 부모 clean `Slab`은 `[True, True, True]`를 그대로 유지한다. 따라서 legacy와 같이
   `E_slab`과 `E_adslab`의 z 경계조건은 서로 다르며, 이 차이는 의도적으로 보존한다.

흡착종을 붙인 뒤 `cell[2][2] - (z_max_all - z_min_all)`로 남은 z 간격을 계산한다. 이 값이
`min_vacuum_after_adsorption_A`보다 작으면 구조 생성을 중단한다. TTF calculator에서는 z 이미지가
없지만, 이 gate는 SOAP의 periodic descriptor와 향후 TTT/VASP 출력에서도 z 이미지가 cutoff 안으로
들어오지 않게 하고 흡착종이 cell 밖으로 밀린 구조를 조기에 찾기 위해 유지한다.

## 8. Placement provenance와 재생성

`PlacementProvenance`에는 site 좌표/type, 실제 anchor, 회전각, 회전 target vector, surface normal,
collision 이동량과 seed를 기록한다. `rebuild_from_provenance()`는 RNG와 solver를
다시 쓰지 않고 기록된 숫자를 그대로 적용한다. 단위 테스트는 원래 구조와 재생성 구조의 좌표가
오차 0으로 같은 것을 계약으로 고정한다.

계산 방법과 adsorbate reference set은 구조 재생성에 필요하지 않으므로 이 provenance에 넣지 않는다.
그 값들은 실제 energy 계산을 등록하는 Calculation/Run provenance에서 저장한다.

## 9. Parquet manifest 저장 계약

대량 AdsorbateSlab의 좌표를 ASE DB에 모두 중복 저장하지 않는다.
`AdsorptionManifestRepository`는 campaign별 디렉터리에 `part-*.parquet` 파일을 추가한다.

성공 configuration을 재생성하는 데 필요한 정보는 다음과 같다.

- 부모 Slab storage ID와 exact geometry fingerprint
- adsorbate asset ID/SHA-256, adsorbate ID와 exact geometry fingerprint
- site 좌표/type/index 및 augmentation index
- 전체 base seed, random-site seed와 configuration child seed
- 회전, anchor, surface normal과 collision 이동량 provenance
- 생성 당시 immutable `AdsorptionConfig` YAML snapshot

저장 직전 `rebuild_from_provenance()` 결과가 원본 구조와 배열 수준에서 정확히 같은지 검사한다.
조회 시에도 전달받은 부모와 asset checksum을 먼저 대조하고, 재생성된 AdsorbateSlab fingerprint가
저장값과 같아야 구조를 반환한다. Hash는 사람이 읽는 ID 대신 쓰지 않고 무결성 검사용으로만 쓴다.

Legacy와 비교할 때는 사용자가 선택한 원칙에 따라 stochastic 좌표의 byte-level 동일성을 요구하지
않는다. site coverage, tag, 원자간 거리, 분포와 생성 개수 등 물리적 동등성을 회귀 기준으로 삼는다.


## 의도한 반응 결합 변화의 별도 판정 (2026-10-27)

`assess_adsorption_anomaly`의 code 0–4와 기존 기본값은 바꾸지 않는다.
`BondPolicy`/`check_reaction`은 raw anomaly를 보존하면서 의도한 반응의 적합성을 별도로 판정한다.
`BondPolicy.from_mapping`은 YAML의 `allowed_breaks`, `allowed_forms`, `required_bonds`,
`forbidden_bonds`(고유 string UID pair 배열)와 `fragments`(FS UID 그룹 배열)를 검사한다.
선언된 fragment는 주어진 경우 모든 tag=2 원자를 정확히 분할해야 한다.

`check_reaction(initial, final, policy=..., state="is"|"fs"|"ts", config=...)`는 같은 순서의
고유 문자열 `atom_uid` 배열을 요구한다. IS는 초기 결합 정체성을 유지해야 하며, FS는 선언한
절단/형성이 완료되어야 한다. TS에는 FS의 완전 절단을 강제하지 않는다. 필수 결합 손실,
선언하지 않은 결합 변화, fragment 탈리, 잠입, 표면 이상은 실패 사유로 남긴다.

`ReactionCheck`는 `valid`, `violations`, 원래 `raw` anomaly, UID별 초기/최종/절단/형성 결합과
fragment별 접촉 근거를 함께 반환한다. FS는 선언한 fragment별 부착을 검사하므로 한 원자만
붙어 있고 다른 fragment가 탈리된 경우 기존 전역 최소 접촉의 한계를 보완한다. TS/IS는 아직
연결된 결합 그래프의 fragment 단위로 검사한다. raw DISSOCIATED를 전역 무시하는 구현은 없다.
거리 문턱과 반지름 정책은 기존 `AdsorptionAnomalyConfig`가 소유하며 화학종별 규칙은 프로젝트 YAML에 둔다.


표면 relaxation을 명시적으로 허용한 실행은 `check_reaction`에 같은 `mobility_mask`와
기하 설정의 `position_tolerance_A`를 넘긴다. mobile substrate가 있는 경우 재구성 raw code 4는
보존하되 그 코드만으로 반응을 거부하지 않는다. mask 밖 원자의 좌표 변화는
`fixed_coordinates_changed`로 실패한다. 이 옵션을 생략하면 기존 엄격한 표면 판정이 유지된다.
