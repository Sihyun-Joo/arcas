# ARCAS 설정

이 디렉터리는 사용자가 선택하거나 수정하는 YAML 설정을 저장합니다.
Python 소스 코드에는 캠페인별 숫자 상수를 직접 적지 않고, 이 디렉터리의 YAML을 읽어
typed config 객체로 변환합니다.

현재 실제로 사용하는 구조 설정은 `structures/`의 YAML 파일로 관리합니다.

- `structures/bulk.yaml`: Bulk validation, ID 경계와 공통 space-group 길이/각도 tolerance
- `structures/slab.yaml`: adsorption/gamma Slab의 최소 길이와 vacuum
- `structures/surface_tagging.yaml`: 공통 tagging 알고리즘과 adsorption/gamma별 독립적인
  `enabled`, `tag_top`, `tag_bottom` 규칙
- `structures/termination.yaml`: 높이 후보 병합과 exact 구조 중복 판정 정책

흡착 구조 생성 설정은 `adsorption/`에서 별도로 관리합니다.

- `adsorption/sites.yaml`: random Delaunay oversampling, cell 경계 및 pymatgen 좌표 대조 tolerance
- `adsorption/placement.yaml`: covalent-radius 사이 간격, heuristic tilt, fsolve 수치 옵션,
  흡착 후 최소 잔여 vacuum
- `adsorption/sampling.yaml`: random site 수와 site당 augmentation 수
- `adsorption/adsorption_validation.yaml`: 배치 후 거리·periodic-image 및 저장 전 exact rebuild 검사

계산 방법은 `methods/`에서 관리합니다.

- `methods/calculation_methods.yaml`: 사용자가 고르는 `rpbe`, `rpbe-d3`와 각 방법에 묶인
  모델, D3 조건, adsorbate reference set

계산 실행 설정은 `simulations/`에서 관리합니다.

- `simulations/execution.yaml`: 장비/FlashTP, OOM retry, 세 task protocol, BFGS 수렴값과
  trajectory 저장 간격

Python에서는 실행 시작 시 `AdsorptionConfig.from_yaml()`을 한 번 호출한 뒤
`config.sites`, `config.placement`, `config.sampling`, `config.validation`을 각 계층에서 공유하는
방식을 권장합니다. 이렇게 하면 site마다 YAML을 다시 읽지 않고, 한 실행 안에서 모든 구조가 같은
읽기 전용 설정을 사용합니다.

계산 단계에서도 같은 원칙으로 `CalculationMethodRegistry.from_yaml()`을 실행 시작 시 한 번만
호출합니다. 이후 `registry.get("rpbe-d3")`처럼 짧은 method ID로 읽기 전용
`CalculationMethod`를 조회합니다. 사용자는 reference set을 별도로 고르지 않습니다.

실제 계산에서는 `CalculationConfig.from_yaml()`도 시작 시 한 번만 호출하여 세 실행기에 공유합니다.

기본적으로 ARCAS는 저장소 루트의 `configs/`를 읽습니다. 다른 설정 디렉터리를 사용하려면
환경변수 `ARCAS_CONFIG_ROOT`에 그 경로를 지정할 수 있습니다.
