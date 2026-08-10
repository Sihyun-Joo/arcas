"""``arcas`` 내부 import 계층을 자동으로 검사한다.

계층이 흐려지는 것은 리뷰로 막기 어렵다. 여기서 import 그래프를 직접 만들어 다음 세 규칙을
기계적으로 고정한다.

1. 패키지(subpackage) 사이에 양방향 의존이 없을 것
2. ``structures.structure_config``는 같은 패키지의 어떤 모듈도 import하지 않는 **leaf**일 것
   (= 모든 ``*Config`` dataclass가 거기 모여 있을 것)
3. 모듈 사이 양방향은 **허용 목록에 적힌 facade 쌍**만 존재할 것
4. 서로 다른 패키지에 **같은 파일명이 존재하지 않을 것**, 그리고 **패키지 이름과 같은
   모듈명이 없을 것** (2026-08-07 확정)
5. 어떤 이름이든 **정의한 모듈에서 직접 import할 것** (재수출 우회 금지)
"""

from __future__ import annotations

import ast
import collections
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3] / "src" / "arcas"

#: 의도적으로 허용하는 양방향 쌍과 그 이유.
#:
#: 구조 객체가 편의 메서드를 제공하고 실제 로직은 변환 모듈에 두는 facade 패턴이다.
#: ``X.method()``가 ``module.function()``을 지연 import하고, 그 module은 ``X``를 top-level로
#: import한다. top-level만 보면 순환이 아니므로 실행에 문제가 없고, 사용자 API를 짧게
#: 유지하면서 물리 로직을 한 곳에 모을 수 있다.
ALLOWED_FACADE_PAIRS = {
    # PrimitivePlane.build_slab()  →  builders.build_slab()
    ("arcas.structures.builders", "arcas.structures.primitive_plane"),
    # Bulk.orient()                →  orientation.build_oriented_bulk()
    ("arcas.structures.bulk", "arcas.structures.orientation"),
    # OrientedBulk.build_terminations() → terminations.build_terminations()
    ("arcas.structures.oriented_bulk", "arcas.structures.terminations"),
}


def _import_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """``(top-level import, 지연 import)`` 두 그래프를 만든다.

    ``TYPE_CHECKING`` 블록은 런타임 의존이 아니므로 제외한다.
    """

    top: dict[str, set[str]] = collections.defaultdict(set)
    lazy: dict[str, set[str]] = collections.defaultdict(set)

    for path in sorted(ROOT.rglob("*.py")):
        name = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")]
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def collect(node: ast.AST, target: dict[str, set[str]]) -> None:
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.ImportFrom)
                    and child.module
                    and child.module.startswith("arcas")
                ):
                    target[name].add(child.module)
                elif isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name.startswith("arcas"):
                            target[name].add(alias.name)

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                collect(node, top)
            elif isinstance(node, ast.If) and getattr(node.test, "id", "") == "TYPE_CHECKING":
                continue
            else:
                collect(node, lazy)
    return dict(top), dict(lazy)


def _subpackage(module: str) -> str:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else "arcas"


def test_subpackages_have_no_bidirectional_dependency() -> None:
    """adsorption ↔ storage 처럼 패키지끼리 서로를 의존하면 안 된다."""

    top, lazy = _import_graph()
    package_edges: dict[str, set[str]] = collections.defaultdict(set)
    for source, targets in list(top.items()) + list(lazy.items()):
        for target in targets:
            if _subpackage(source) != _subpackage(target):
                package_edges[_subpackage(source)].add(_subpackage(target))

    cycles = sorted(
        {
            tuple(sorted((a, b)))
            for a in package_edges
            for b in package_edges[a]
            if a in package_edges.get(b, set())
        }
    )
    assert cycles == [], f"패키지 간 양방향 의존: {cycles}"


def test_structure_config_is_a_leaf_module() -> None:
    """모든 ``*Config``가 ``structure_config.py``에 모여 있어 leaf여야 한다.

    config 클래스를 사용하는 모듈에 두면 ``structure_config ↔ 그 모듈``이 서로를 지연
    import하게 되어 계층이 흐려진다. 새 config를 다른 파일에 만들면 이 테스트가 깨진다.
    """

    top, lazy = _import_graph()
    name = "arcas.structures.structure_config"
    internal = {
        target
        for target in top.get(name, set()) | lazy.get(name, set())
        if target.startswith("arcas.structures")
    }
    assert internal == set(), (
        f"structure_config.py 가 같은 패키지를 import 합니다: {sorted(internal)}. "
        "*Config dataclass 는 모두 structure_config.py 안에 두십시오."
    )


def test_all_structure_config_classes_live_in_structure_config() -> None:
    """``structures`` 안의 ``*Config`` 정의가 ``structure_config.py`` 밖에 있으면 안 된다."""

    offenders: list[str] = []
    for path in sorted((ROOT / "structures").glob("*.py")):
        if path.name == "structure_config.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith("Config"):
                offenders.append(f"{path.name}::{node.name}")
    assert offenders == [], (
        f"structure_config.py 밖에서 정의된 config 클래스: {offenders}"
    )


def test_only_allowed_facade_pairs_are_bidirectional() -> None:
    """모듈 간 양방향은 허용 목록의 facade 쌍만 존재해야 한다."""

    top, lazy = _import_graph()
    combined = {
        key: top.get(key, set()) | lazy.get(key, set())
        for key in set(top) | set(lazy)
    }
    pairs = {
        tuple(sorted((a, b)))
        for a in combined
        for b in combined[a]
        if a < b and a in combined.get(b, set())
    }
    unexpected = sorted(pairs - ALLOWED_FACADE_PAIRS)
    assert unexpected == [], (
        f"허용하지 않은 양방향 import: {unexpected}. "
        "facade 라면 ALLOWED_FACADE_PAIRS 에 이유와 함께 등록하십시오."
    )


def test_no_true_import_cycle_at_module_level() -> None:
    """top-level import 만으로 이루어진 진짜 순환은 하나도 없어야 한다."""

    top, _ = _import_graph()
    cycles = sorted(
        {
            tuple(sorted((a, b)))
            for a in top
            for b in top[a]
            if a in top.get(b, set())
        }
    )
    assert cycles == [], f"top-level import 순환: {cycles}"


@pytest.mark.parametrize(
    "module",
    [
        "arcas.structures.structure_config",
        "arcas.structures.canonicalize",
        "arcas.structures.structure_validation",
        "arcas.structures.builders",
        "arcas.structures.transforms",
        "arcas.structures.orientation",
        "arcas.structures.terminations",
    ],
)
def test_each_module_imports_standalone(module: str) -> None:
    """어느 모듈을 먼저 import 해도 순환 오류가 나지 않아야 한다."""

    __import__(module)


def test_module_file_names_are_unique_across_packages() -> None:
    """서로 다른 패키지에 같은 파일명이 있으면 안 된다.

    ``arcas.properties.wulff``(물리 공식)와 ``arcas.workflows.wulff``(실행 순서)처럼 같은 단어가
    다른 계층을 가리키면 읽는 사람이 어느 쪽인지 매번 경로를 확인해야 한다. 2026-08-07에
    ``settings``·``results``·``identifiers``·``bulk``·``wulff`` 중복을 모두 없앴다.

    규칙: **파일명 = 그 파일의 대표 공개 이름(snake_case)**. 선례는
    ``structure_validation.py`` / ``adsorption_validation.py``.
    """

    seen: dict[str, list[str]] = collections.defaultdict(list)
    for path in sorted(ROOT.rglob("*.py")):
        if path.name == "__init__.py" or "__pycache__" in str(path):
            continue
        seen[path.stem].append(str(path.relative_to(ROOT)))

    duplicates = {stem: paths for stem, paths in seen.items() if len(paths) > 1}
    assert duplicates == {}, f"패키지 간 파일명 중복: {duplicates}"


def test_no_module_shadows_a_package_name() -> None:
    """모듈 이름이 패키지 이름과 같으면 안 된다.

    ``from arcas.storage import structures``와 ``from arcas import structures``가 같은 이름으로
    전혀 다른 것을 가리키던 문제를 막는다(``storage/structures.py`` →
    ``storage/structure_repository.py``, ``workflows/adsorption.py`` →
    ``workflows/adsorption_run.py``).
    """

    packages = {
        path.name
        for path in ROOT.iterdir()
        if path.is_dir() and path.name != "__pycache__"
    }
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted(ROOT.rglob("*.py"))
        if path.name != "__init__.py"
        and "__pycache__" not in str(path)
        and path.stem in packages
    ]
    assert offenders == [], f"패키지 이름을 가리는 모듈: {offenders}"


def test_names_are_imported_from_the_module_that_defines_them() -> None:
    """재수출을 타고 우회 import하면 안 된다.

    ``builders.py``가 ``structure_config``에서 ``SlabBuildConfig``를 import하면
    ``builders.SlabBuildConfig``로도 접근할 수 있다. 동작은 하지만 두 가지가 나빠진다.

    1. **유령 양방향 간선**이 생겨 ``ALLOWED_FACADE_PAIRS``가 실제보다 부풀려진다.
    2. ``structure_config.py``가 모든 ``*Config``의 단일 출처라는 규칙이 조용히 무너진다.

    실제로 2026-08-07 이전에 6곳이 이렇게 우회하고 있었고, 정의 위치만 검사하던 기존 테스트는
    이를 잡지 못했다. 패키지 ``__init__``의 재수출은 공개 API 조립이므로 검사에서 제외한다.
    """

    defined: dict[str, set[str]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        module = ".".join(path.relative_to(ROOT.parent).with_suffix("").parts)
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        defined[module] = names

    offenders: list[str] = []
    search = [ROOT, ROOT.parents[1] / "scripts", ROOT.parents[1] / "tests"]
    for base in search:
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in str(path) or path.name == "__init__.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module not in defined:
                    continue
                if node.module.count(".") < 2:  # 패키지 __init__ 재수출은 공개 API
                    continue
                for alias in node.names:
                    if alias.name in defined[node.module]:
                        continue
                    home = sorted(m for m, n in defined.items() if alias.name in n)
                    offenders.append(
                        f"{path.name}:{node.lineno} {alias.name} "
                        f"←{node.module} (정의: {home[0] if home else '?'})"
                    )
    assert offenders == [], (
        "재수출을 타고 우회 import 하고 있습니다. 정의한 모듈에서 직접 가져오십시오:\n  "
        + "\n  ".join(offenders)
    )
