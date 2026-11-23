"""한강(KISTI HANGANG, 5th supercomputer beta) site 패키지 — Slurm scheduler adapter.

공통 엔진(``engine/``)은 scheduler를 모르며, 이 패키지는 Slurm 조회·제출·script rendering만
소유한다. 한강 고유 규칙(``--comment="field=…;appl=…"`` 필수, 제출 cwd가 /scratch·/appsdata
아래여야 함, 다중 노드는 ``--exclusive``, CPU(x86_64)·GPU(aarch64) 파티션의 실행 환경이 다름)은
YAML ``scheduler.slurm``과 queue별 ``runtime``으로 표현하고 코드에는 두지 않는다.
엔진은 ``engine.scheduler.load_scheduler("hangang")``으로 아래 ``SCHEDULER``를 얻는다.
근거: ``docs/decisions/HANGANG_SLURM_SUPPORT_PLAN.md``.
"""

from arcas.workflows.tower_vasp.for_hangang.slurm import SlurmScheduler

#: YAML ``site: hangang``이 가리키는 adapter 인스턴스 (상태 없음).
SCHEDULER = SlurmScheduler()
SITE = "hangang"

__all__ = ["SCHEDULER", "SITE"]
