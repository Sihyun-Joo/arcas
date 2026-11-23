# 계산 방법과 Adsorbate 기준 에너지

> **2026-08-18 method ID 재편**: `rpbe`→`oc20`, `rpbe-d3`→`oc20-d3`, `pbe`→`mpa`.
> 명명 축을 학습 데이터/모달 이름으로 통일했다 (HEC 계획서 §2 결정 3). method ID가
> modal 값과 같은 문자열인 것은 의도적 동명이며 항상 별도 필드에 저장된다.
> `functional` 필드(`rpbe`/`pbe`)와 reference set ID는 물리·데이터 값이므로 그대로다.
> 이 날짜 이전에 생산된 pool·campaign의 저장 `method_id`는 옛 ID이며, 그 산출물을
> 다시 다루려면 재편 이전 commit을 사용한다.

이 문서는 사용자가 `method_id`를 골랐을 때 ARCAS가 어떤 설정과 흡착종 기준
에너지를 사용하는지 설명한다. 실제 SevenNet/D3 calculator 생성과 세 기본 계산 실행은
`arcas.calculations.CalculationExecutor`가 담당하며, 이 문서는 method와 reference 결합에 집중한다.

## 1. 용어

### CalculationMethod

하나의 계산 방법을 나타내는 읽기 전용 객체다. 사용자가 고르는 `method_id`, 모델 artifact,
modal, D3 조건, 함께 써야 하는 adsorbate reference set ID를 담는다.

`CalculationMethod`가 calculator 객체를 만들거나 계산을 실행하지는 않는다. 서로 함께 써야 할
설정이 흩어지지 않게 한 묶음으로 전달하는 역할만 한다.

### CalculationMethodRegistry

`configs/methods/calculation_methods.yaml`을 한 번 읽고 모든 방법을 검사한 뒤, 짧은 ID로
`CalculationMethod`를 조회하게 해주는 객체다. 현재 등록된 ID는 다음 셋이다.

| `method_id` | modal | functional | dispersion | 쓰는 곳 |
|---|---|---|---|---|
| `oc20` | `oc20` | RPBE | 없음 | γ, Wulff |
| `oc20-d3` | `oc20` | RPBE | D3(BJ) | 흡착 production |
| `mpa` | **`mpa`** | PBE | 없음 | bulk energy-above-hull **전용** |

⚠️ **`mpa`가 `mpa` modal인 것은 선택이 아니라 필수다.** hull reference
(`assets/databases/bulk/hull_reference_lemat/`의 `reference.csv`. legacy parquet도 읽힌다)가 LeMat-Bulk의 **PBE(+U) DFT** 에너지이므로,
평가할 구조도 PBE를 학습한 `mpa` modal로 계산해야 눈금이 맞는다. RPBE를 학습한 `oc20`을 쓰면
EAH가 통째로 틀리는데 **값은 그럴듯하게 나온다.** 그래서 `run_energy_above_hull`은 executor의
functional이 `mpa`가 아니면 즉시 오류를 낸다.

`mpa`는 흡착에 쓰지 않으므로 `adsorbate_reference_set_id`가 `null`이다.

### Adsorbate reference set

`E_ads = E_adslab - E_slab - E_adsorbate`에서 `E_adsorbate`를 구할 때 사용하는 원소별 기준값
묶음이다. 값은 `assets/lookups/adsorbate_reference_energies.yaml`에 versioned ID로 저장한다.

사용자가 reference set을 따로 선택하지 않는다. 선택한 `CalculationMethod`가 호환되는 set ID를
이미 갖고 있으며, repository는 functional과 D3 세부 조건까지 일치하는지 다시 검사한다.

## 2. 사용 흐름

```python
from arcas.storage import (
    AdsorbateReferenceEnergyRepository,
    AdsorbateRepository,
)
from arcas.calculations import CalculationMethodRegistry

# 실행 시작 시 각각 한 번만 읽고 계속 공유한다.
methods = CalculationMethodRegistry.from_yaml()
references = AdsorbateReferenceEnergyRepository()
adsorbates = AdsorbateRepository()

method = methods.get("oc20-d3")
adsorbate = adsorbates.get_by_smiles("*OOH")
reference = references.get_for_method(method, adsorbate)

print(reference.total_energy_eV)  # -17.93461
```

`*OOH`라는 SMILES나 reaction string을 해석해서 숫자를 찾는 것이 아니다. 실제
`Adsorbate.atoms`의 조성 `O2H`를 읽고 다음처럼 합한다.

```text
2 × E_ref(O) + 1 × E_ref(H)
= 2 × (-7.21679) + (-3.50103)
= -17.93461 eV
```

따라서 구조의 원소 조성과 기준 에너지 계산이 서로 어긋나지 않는다.

## 3. 오류를 숨기지 않는 규칙

- 없는 method ID를 요청하면 오류를 낸다. 비슷한 이름이나 기본 method로 바꾸지 않는다.
- method와 reference set의 functional, dispersion, D3 damping, D3 XC, three-body 조건 중 하나라도
  다르면 오류를 낸다.
- 선택된 set에 흡착종 원소가 없으면 오류를 낸다. 현재 `oc20-d3` set에는 H/O만 있으므로 C/N을
  포함한 흡착종을 추정값으로 계산하지 않는다.
- calculation/campaign YAML에서 숫자 `E_ref` 하나를 직접 덮어쓰는 입력은 제공하지 않는다.
  새 값이 필요하면 출처가 기록된 새 versioned reference set을 추가한다.
- reference 결과에는 실제 원소 조성, 사용한 원소별 값, 각 기여분과 lookup YAML의 SHA-256을
  포함한다. 이후 Calculation/Run 저장 계층이 이를 provenance로 보존한다.

## 4. 구조 계층과 계산 계층의 경계

`AdsorbateSlab`은 원자 좌표, cell, PBC와 tag를 나타내는 구조 객체다. 동일한 구조를 `oc20`와
`oc20-d3`로 각각 계산할 수 있으므로 구조 객체에 method나 reference set을 고정하지 않는다.

```text
AdsorbateSlab 구조
       │
       ├── Calculation(method=oc20)
       │      └── oc20_no_d3_atom_refs_v1
       │
       └── Calculation(method=oc20-d3)
              └── rpbe_d3bj_rhe_refs_v1
```

따라서 placement provenance와 adsorption 구조 manifest에는 reference set ID가 없다. 실제 계산을
만드는 단계에서 method와 reference 결과를 Calculation/Run provenance에 함께 기록한다.

## 5. 현재 reference 값과 주의점

| adsorbate | RPBE-D3(BJ) reference (eV) | no-D3 reference (eV) | no-D3를 잘못 사용한 경우의 차이 |
|---|---:|---:|---:|
| H | -3.50103 | -3.477 | +0.02403 eV |
| O | -7.21679 | -7.204 | +0.01279 eV |
| OH | -10.71782 | -10.681 | +0.03682 eV |
| OOH | -17.93461 | -17.885 | +0.04961 eV |

이 표는 차이를 설명하는 문서이며 프로그램이 읽는 데이터가 아니다. 프로그램의 유일한 숫자 출처는
`assets/lookups/adsorbate_reference_energies.yaml`이다.

## 6. 기체 분자 기준 set (2026-10-30 추가)

`assets/lookups/adsorbate_reference_energies.yaml`에는 위 두 set 외에 기체 분자 기준 set 두 개가
있다. Thermocatalyst 프로젝트(`04_Thermocatalyst_project/01_Pretest/02_src/s00_prepare_references.py`)가
C를 포함한 흡착종(*CO₂, formate 등)을 계산하려고 만들었다.

| set ID | functional | 계산기 | 원소 |
|---|---|---|---|
| `mpa_pbe_gas_molecule_refs_v1` | PBE | SevenNet omni, modal `mpa`, D3 없음 | H, O, C |
| `oc20_rpbe_sevennet_gas_molecule_refs_v1` | RPBE | SevenNet omni, modal `oc20`, D3 없음 | H, O, C |

- 정의: H = ½ H₂, O = H₂O − H₂, C = CH₄ − 2 H₂. 같은 modal로 완화한 분자 에너지를 set의
  `provenance.molecule_energies_eV`에 함께 남기고, `tests/unit/resources`가 정의식과 대조한다.
- 분자 구조는 `assets/databases/gas_molecules/gas_molecules.db`(ASE g2 6종)다. `*.db` 규칙에 따라 Git에는
  없고, `resources/artifacts.yaml`의 `gas_molecules_g2`에 크기와 SHA-256을 기록한다.
- **ARCAS 기본 method에는 연결하지 않았다.** `configs/methods/calculation_methods.yaml`의 `mpa`는 여전히
  `adsorbate_reference_set_id: null`이다. 이 set을 쓰는 프로젝트는 자체 config root(`ARCAS_CONFIG_ROOT`)의
  method YAML에서 set ID를 지정한다(Thermocatalyst의 `02_src/arcas_config_root/`가 그 예).
- 원소 기준이 다르므로 위 §5의 OC20 원자 기준 값과 섞어 비교하지 않는다.
