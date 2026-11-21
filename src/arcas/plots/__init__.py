"""계산된 결과를 받아 그림으로 그리는 시각화 패키지.

계층에서의 위치
--------------
``plots``는 ``config``, ``structures``, ``adsorption``, ``properties``만 import하고, 결과 객체와
구조 객체를 받아 **그리기만** 한다. 파일 읽기(``calculations``), 저장소(``storage``), 실행 순서와
저장 위치 결정(``workflows``)은 모른다. 반대로 ``workflows`` 외의 패키지는 ``plots``를 import하지
않는다. 물리식(과전압, Fermi level 정렬, 적분 등)은 ``properties``에만 있다.
이 규칙은 ``tests/unit/structures/test_layering.py``가 검사한다.

- :mod:`arcas.plots.plot_config` — 모든 그림 스타일 설정(leaf, matplotlib 불필요)
- :mod:`arcas.plots.sheet` — 논문 규격 sheet 생성과 저장(matplotlib 필요)

matplotlib은 선택 의존성(``plots`` extra)이므로 이 파일은 아무 모듈도 미리 import하지 않는다.
설계와 단계는 ``docs/decisions/PLOTS_MODULE_PLAN.md``를 따른다.
"""
