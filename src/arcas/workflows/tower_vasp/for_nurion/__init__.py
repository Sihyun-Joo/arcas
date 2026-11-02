"""누리온(KISTI Nurion) site 패키지 — PBS scheduler adapter.

공통 엔진(``engine/``: 제출·controller·worker·queue)은 scheduler를 모르며, 이 패키지는
PBS 조회·제출·script rendering만 소유한다. 다른 HPC는 ``for_<site>/`` 형제 패키지로 추가한다
(한강: ``for_hangang/``, Slurm). 2026-11-02 이전에는 공통 엔진도 이 디렉터리에 있었다.
"""
