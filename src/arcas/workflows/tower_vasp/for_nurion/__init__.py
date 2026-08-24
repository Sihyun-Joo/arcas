"""누리온 전용 실행부 — 제출·controller·worker·queue·PBS.

검증 모드(energy_force 등)와 무관한 "어디서 어떻게 실행하는가"만 담당한다. 다른
HPC를 추가하면 for_<hpc> 형제 디렉터리로 병렬 확장한다 (2026-08-18, 구 runtime/).
"""
