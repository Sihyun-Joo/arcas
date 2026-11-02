"""scheduler adapter 계층 방향을 고정한다: 엔진은 site 패키지를 모르고, site는 엔진 계약만 쓴다.

``tests/unit/structures/test_layering.py``가 서브패키지 간 순환을 막는 것과 별개로, tower_vasp 안의
``engine/`` ↔ ``for_<site>/`` 관계는 여기서 import 문장을 직접 읽어 검사한다.
"""

from __future__ import annotations

import ast
from pathlib import Path

import arcas.workflows.tower_vasp as tower_vasp

ROOT = Path(tower_vasp.__file__).resolve().parent
ENGINE_PREFIX = "arcas.workflows.tower_vasp.engine"
SITE_PREFIXES = ("arcas.workflows.tower_vasp.for_",)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_engine_never_imports_a_site_package() -> None:
    """공통 엔진이 for_nurion/for_hangang을 import하면 site를 바꿔 끼울 수 없다."""

    offenders = {
        path.name: sorted(
            name for name in _imports(path) if name.startswith(SITE_PREFIXES)
        )
        for path in (ROOT / "engine").glob("*.py")
    }
    assert {name: value for name, value in offenders.items() if value} == {}


def test_site_packages_only_use_the_scheduler_contract_from_the_engine() -> None:
    """site adapter는 engine.scheduler(계약·공용 helper)만 쓰고 controller/worker 내부는 모른다."""

    for site_directory in ROOT.glob("for_*"):
        for path in site_directory.glob("*.py"):
            engine_imports = {
                name for name in _imports(path) if name.startswith(ENGINE_PREFIX)
            }
            assert engine_imports <= {f"{ENGINE_PREFIX}.scheduler"}, (
                path,
                engine_imports,
            )


def test_every_site_package_exports_a_scheduler_with_matching_kind() -> None:
    from arcas.workflows.tower_vasp.engine.scheduler import (
        SchedulerAdapter,
        load_scheduler,
    )

    sites = sorted(path.name.removeprefix("for_") for path in ROOT.glob("for_*"))
    assert sites == ["hangang", "nurion"]
    kinds = {site: load_scheduler(site).kind for site in sites}
    assert kinds == {"hangang": "slurm", "nurion": "pbs"}
    assert all(isinstance(load_scheduler(site), SchedulerAdapter) for site in sites)
