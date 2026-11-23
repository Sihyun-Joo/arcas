"""scheduler를 모르는 Tower VASP 공통 엔진: task queue, controller, worker, submission.

HPC별 scheduler adapter는 형제 패키지 ``for_<site>/``(예: ``for_nurion``, ``for_hangang``)가
소유하며, 엔진은 adapter Protocol(``engine.scheduler``)만 안다. 2026-11-02에 ``for_nurion/``의
공통 로직을 이 패키지로 옮겼다(``docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md`` §3.1).
"""
