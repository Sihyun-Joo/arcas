# ARCAS

ARCAS는 촉매 및 표면 atomic simulation을 위한 Python 패키지입니다.

현재 구현 범위는 `Bulk → OrientedBulk → SlabUnit → Slab → AdsorbateSlab`의 구조 vertical slice와
ASE bulk/adsorbate asset 읽기, 조밀 `t_idx` termination, surface tagging, 흡착 site 탐색·배치·sampling,
세 기본 계산 실행기, Calculation/Run Parquet 저장·복원 및 VASP 출력입니다. 전체 설계와 아직 결정되지 않은 사항은
[`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md)를 참고하십시오.

```python
from arcas.storage import AseBulkRepository

repository = AseBulkRepository(
    "assets/databases/bulk/bulk_lemat.db",
    default_cell_type="conventional",
)
bulk = repository.get(bulk_id="agm005972791")
oriented_bulk = bulk.orient((0, 0, 1))
termination_result = oriented_bulk.build_terminations()

# 저장된 termination만 포함합니다. 병합/중복 생략 이유는 result.candidates에 있습니다.
slab_unit = termination_result.slab_units[0]
slab = slab_unit.build_slab("adsorption")
slab.write_vasp("slab_adsorption.vasp")
```

기본 길이, termination 병합과 Cartesian top 2.5 Å tagging 정책은
[`configs/structures/`](configs/structures/)의 YAML에 있습니다.
Site 탐색과 배치의 tolerance, 충돌 간격, solver 및 잔여 vacuum 규칙은
[`configs/adsorption/`](configs/adsorption/)에 있습니다.
계산 방법 `rpbe`/`rpbe-d3`와 이에 맞는 adsorbate reference energy 연결은
[`configs/methods/calculation_methods.yaml`](configs/methods/calculation_methods.yaml)에서 관리합니다.
반복해서 사용하는 Bulk DB, adsorbate DB, 모델과 lookup은 [`assets/`](assets/)에 보관합니다.
계산 실행 API와 force/mobility/trajectory 계약은
[`docs/architecture/CALCULATION_EXECUTION.md`](docs/architecture/CALCULATION_EXECUTION.md)에 설명합니다.

범용 원자 보존 IS/FS의 fixed-cell NEB, checkpoint 재개, band trajectory와 PNG/SVG 출력은
[`docs/architecture/NEB.md`](docs/architecture/NEB.md)를 참고하십시오. 계산에는 NEB 전용 YAML,
분석·그림에는 `configs/properties/reaction_path.yaml`을 사용합니다.

## 라이선스

ARCAS는 [MIT License](LICENSE)로 배포합니다. 다른 프로젝트에서 가져온 자료와 그 라이선스는
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 있습니다.
