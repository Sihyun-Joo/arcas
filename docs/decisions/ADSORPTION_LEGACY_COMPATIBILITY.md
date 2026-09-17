# Adsorption legacy 호환성 점검

이 문서는 `adslab_v1`, 실제 LeMAT production campaign, fairchem 규칙과 ARCAS의
차이를 짧게 추적합니다. 함수에 남은 오래된 기본값과 실제 DB를 만든 실행 설정을
구분하는 것이 핵심입니다.

## 1. Desorption 6.0 Å → 1.5 Å 계보

legacy 판정식은 다음과 같습니다.

```text
모든 tag=2 원자의 z > 최종 구조에서 가장 높은 tag=1 원자의 z + threshold
```

따라서 1.5 Å의 정확한 의미는 “흡착종의 모든 원자가 최상단 surface 원자보다
1.5 Å를 초과해 위에 있으면 desorbed”입니다. 표면과의 bond, coordination, COM 또는
minimum-image 거리는 확인하지 않습니다. 단원자 H/O에서는 그 원자 하나만 이 식을
통과하면 code 2가 됩니다.

확인 가능한 연속 snapshot은 다음과 같습니다.

- 2026-03-12 21:00 `Archives/snapshots/adslab_revised/adsorption_energy.py`:
  public default 6.0 Å
- 2026-03-12 21:31 `Archives/snapshots/deploy/neuron_ase_relax_compact_20260312_214603/`:
  public evaluator default 1.5 Å
- 이후 tower campaign YAML/manifest: 실제 worker 전달값 1.5 Å

`tower_relax_v4/campaign.py`에서 class 시작은 27행이지만 값 자체는 현재 36행에
있습니다. core helper에 6.0이 남아 있어도 worker가 campaign의 1.5를 명시적으로
전달하므로 production 판정은 1.5입니다.

6.0에서 1.5로 낮춘 물리적 이유를 설명한 주석, commit message 또는 운영 문서는
찾지 못했습니다. 확인 가능한 사실은 compact 배포 전환 때 값이 함께 바뀌었고 이후
campaign template이 1.5의 판정 의미만 설명한다는 점입니다. 따라서 이유를 추정해서
ARCAS 문서에 사실처럼 기록하지 않습니다.

## 2. Anomaly 네 종류의 출처와 ARCAS 규칙

`adslab_v1` 자체에는 code 1–3만 있습니다. code 4는 fairchem
`DetectTrajAnomaly.has_surface_changed()`에서 가져온 확장입니다.

| code | 이름 | `property_adsorption` / ARCAS 기본 규칙 | 계보 차이 |
|---:|---|---|---|
| 1 | dissociated | 초기 adsorbate 원자쌍의 직접 거리가 `1.25 × covalent-radius 합`보다 작아 bond였고, 최종 거리가 `1.5 × 합`보다 크면 해리 | `adslab_v1` 함수 default는 2.0이며 일부 LeMAT D3 campaign manifest와 문서에는 1.6이 남아 있음. 최종 property label과 replacement 경로는 1.5 |
| 2 | desorbed | 최종 tag 2 ↔ tag 0/1 전체 원자쌍의 최소 `거리/(공유결합 반지름 합)`이 설정 배율(기본 1.5) 이상 | 2026-09-10 접촉 방식으로 변경. a/b MIC, c 비주기. skin 없음 |
| 3 | intercalated | 최하단 tag=2가 최하단 tag=1보다 0.8 Å 초과 아래 | legacy height 규칙 그대로. fairchem의 “tag=0과 이웃” 규칙은 사용하지 않음 |
| 4 | surface reconstructed | 최종 adslab의 tag 0/1 연결성과 clean slab reference 연결성을 ASE natural cutoff로 비교. normal cutoff와 1.5배 cushion을 양방향 비교 | legacy DB에는 없음. fairchem 규칙을 ARCAS가 추가 |

최종 `property_adsorption`의 원본 HDF5에서 `1.5 × 합 < 최종 거리 <= 1.6 × 합`인
경계 사례 43건(OH 2건, OOH 41건)은 모두 dissociated로 저장되어 있었습니다. 재이완
Step C와 OOH 재구축 코드도 1.5를 명시하므로 ARCAS 기본값은 최종 DB label을 따라
1.5로 고정합니다. 1.6은 과거 campaign 설정의 계보로만 남기며 현재 기본값으로
해석하지 않습니다.

ARCAS는 동시에 여러 anomaly가 생기면 전부 `detected_codes`에 기록하고, legacy 우선순서
1 → 2 → 3 → 4에서 처음인 값을 `primary_code`로 사용합니다. best configuration에서는
code 1–4를 모두 제외합니다. max-step 미수렴은 사용자의 현재 정책과 legacy 결과 선택에
맞춰 기본적으로 제외하지 않으며, 엄격한 실행만 `require_converged=True`로 제외합니다.

code 4에는 같은 계산 방법으로 별도 relaxation한 clean slab 최종 구조를 reference로
넘기는 것이 가장 좋습니다. 없으면 fairchem과 같이 초기 adslab의 tag 0/1 부분을
fallback으로 사용하고, 어느 reference를 썼는지 결과에 기록합니다.

수치값은 `configs/adsorption/anomalies.yaml`에서 수정할 수 있고 실행 시작 때 읽은
immutable `AdsorptionConfig.anomalies`를 전체 campaign에 전달합니다.

### 2026-09-10 탈착 기준 변경

§1의 높이 기준은 과거 계보이며 현재 code 2에는 적용하지 않습니다. 새
`desorption_contact_multiplier`는 무차원입니다. 어느 흡착 원자든 slab 원자와
설정 배율보다 작은 거리 비율로 접촉하면 비탈착이며, 경계값과 같으면 탈착입니다.
H/O/OH/OOH에 같은 규칙을 쓰고 기존 code 4용 `neighborlist_skin_A`는 여기에 적용하지 않습니다.
해리 1.25/1.5, 삽입, 표면 재구성 검사식과 best 선택의 수렴 정책은 유지합니다.

구 높이 설정은 과거 manifest의 조회·구조 복원을 위해 보존하지만 새로운 평가에는 사용할 수
없습니다. 완전한 snapshot은 현재 YAML 없이 복원하고, anomaly 기록이 없는 v2는 None으로
남깁니다. 구 기준 자체의 재실행은 당시 코드·설정에서 수행하며 새 코드에는 높이 모드를
추가하지 않습니다. 새 평가에는 명시적으로 새 설정을 제공해야 합니다.

일반 흡착 결과를 `store_adsorption_results()`로 저장하면 실제 anomaly 설정,
`covalent_contact_v1` 규칙 ID, ASE 버전이 Parquet part metadata에 같이 기록됩니다.
동일 part에 다른 anomaly 설정의 결과를 섞지 않으며 기존 property 컬럼은 유지합니다.
여러 part를 합친 `read_stage()`의 표에는 첫 part의 설정을 전체 설정처럼 붙이지 않습니다.
설정 추적은 개별 Parquet part metadata를 기준으로 합니다.
상세 구현·검증 계약은 [탈착 변경 계획서](ADSORPTION_DESORPTION_UPDATE_PLAN.md)를 참고합니다.

## 3. PBC 전수 확인

clean adsorption Slab과 흡착종이 붙은 계산 configuration은 서로 다른 구조입니다.

### Clean `slab_adsorption` DB

- `slab_lemat_ads_top8x2.db`, `slab_ads_v4.db`, `slab_adsorption_v5.db`,
  `slab_adsorption_v6.db`: 각각 2,625,561행을 집계했고 전부 `pbc=7`, 즉 TTT
- `labeled_v4/{H,O,OH,OOH}_{0..3}.db`: 합계 10,312,113행을 집계했고 전부 TTT
- 확인된 TTF 예외: 0행

### 흡착종을 붙인 legacy 계산 configuration

`adslab_v1/adsorbate_slab_config.py`는 합친 직후 명시적으로 TTF로 바꾸며 이후
relaxation 전에 되돌리지 않습니다. 즉 DB row가 보존하는 clean slab은 TTT이지만,
legacy의 실제 `E_adslab` 계산 입력은 TTF였습니다. 이 때문에 legacy는 TTT clean
`E_slab`과 TTF `E_adslab`을 빼는 경계조건 불일치가 있었습니다.

clean `slab_adsorption` DB는 TTT이지만 실제 흡착 계산 configuration은 예외 없이 TTF로
만들어졌다는 두 사실을 구분합니다. 최신 결정에 따라 ARCAS도 부모 clean Slab은 TTT로
유지하고, 완성된 AdsorbateSlab은 legacy와 동일하게 TTF로 만듭니다. collision geometry
계산에서도 z wrap을 막기 위해 TTF 복사본을 사용합니다.

## 4. Site와 배치 높이 비교

CPU-only 50-row 재검증 결과는 다음 경로에 있습니다.

```text
/home/users/sihyun/03_GEN/18_ARCAS_WORKSPACE/
legacy_adsorption_scan_50_seed20260806_v2/
```

- heuristic site: 50/50 좌표 완전일치
- random Delaunay 영역: 50/50 일치
- 단원자 배치 좌표: 45/50 일치
- tag: 50/50 일치

높이 계산의 기본 골격은 같습니다. binding atom을 site에 놓고, 면내 투영상 충돌할 수
있는 slab–adsorbate 원자쌍을 고른 뒤, covalent-radius 합과 interstitial gap을 만족하는
surface-normal 이동량을 `fsolve`로 풀고 가장 큰 해를 씁니다.

완전히 같지 않은 5개는 ARCAS가 의도적으로 고친 두 legacy edge case입니다.

1. legacy는 입력 clean slab이 TTT인 상태에서 중앙 정렬 후 `wrap()`하여 z까지 감습니다.
   ARCAS는 collision 계산에서 z PBC를 끄므로 반대편 slab image 때문에 흡착종을 필요
   이상 높이는 일을 막습니다. 표본 3개가 이 차이였습니다.
2. 모든 접촉 해가 음수이면 legacy는 흡착종을 아래로 이동할 수 있습니다. ARCAS는
   이동량 하한을 0으로 두고, 흡착종 전체가 slab 최상단보다 위인지 별도 검사합니다.
   표본 2개가 이 차이였습니다.

추가로 legacy와 좌표가 같아도 낮은 tagged site가 slab의 전역 최상단 아래인 4개를
당시 ARCAS global top gate가 거부했습니다. **이 gate는 2026-08-06에 삭제했습니다.**
legacy `place_adsorbate_on_site`에는 흡착종 높이를 slab 최상단과 비교하는 검사가
전혀 없고, corrugated surface에서 정상적으로 배치된 구조까지 거부했기 때문입니다.
겹침 판정은 covalent radius 기반 clearance와 periodic-image 검사가 담당합니다.
따라서 위 4개도 현재 코드에서는 legacy와 같은 구조를 반환합니다.

## 5. SOAP dedup 계층

SOAP은 `adsorption/deduplication.py`에만 있습니다. site 탐색과 placement는 기존 함수를
재사용하고 이 계층은 완성된 `AdsorbateSlab` 중 어느 것을 남길지만 결정합니다.

legacy와 같은 핵심 규칙은 다음과 같습니다.

1. tag=2 중 tag=1 표면과 직접 Cartesian 거리가 가장 가까운 원자를 SOAP 중심으로 선택
2. DScribe SOAP: periodic, cutoff 4.0 Å, radial basis 6, angular degree 3
3. cosine distance가 0.001 이하면 greedy duplicate로 제거
4. heuristic 부족분을 random 목표 개수에 더함
5. random 후보를 3배씩 최대 4회 생성

모든 난수는 `base_seed`에서 파생한 `numpy.random.Generator`만 사용합니다. 고유 후보가
부족해 legacy count fallback을 쓴 구조는
`soap_fallback_without_dedup=true`로 manifest에 기록하여 중복 제거가 적용된 것처럼
보이지 않게 합니다. 관련 수치와 정책은 `configs/adsorption/sampling.yaml`에 있습니다.
