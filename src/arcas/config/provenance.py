"""실행한 ARCAS 패키지와 소스의 신원을 기록하는 공통 출처 함수.

왜 ``config`` 패키지에 있는가
--------------------------
NEB workflow와 ``plots``의 그림 저장은 모두 "어떤 코드로 만들었는가"를 남겨야 한다(코드
대원칙 [8]). 원래 이 기능은 ``workflows.neb_run``의 private 함수였지만, ``plots``는
``workflows``를 import할 수 없다. 모든 패키지가 import할 수 있는 leaf인 ``config``에 한 번만
두어 계층 방향을 깨지 않고 같은 기록 방식을 공유한다.

:mod:`arcas.config.checksums`는 "읽은 파일이 무엇인가"를, 이 모듈은 "실행한 코드가
무엇인가"를 식별한다.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def describe_environment(packages: Sequence[str] = ()) -> dict[str, Any]:
    """실행 패키지와 실제 소스의 신원을 JSON 호환 mapping으로 반환한다.

    입력값
    ------
    packages
        ``arcas`` 외에 버전을 함께 기록할 배포 이름들(예: ``("ase", "numpy")``).
        ``arcas``는 항상 기록하므로 넣지 않아도 된다.

    기능
    ----
    library를 import하거나 모델을 열지 않고 설치 metadata에서 버전을 읽고, 실제로 import된
    ARCAS Python 소스 전체의 SHA-256을 계산한다. Git checkout이면 commit과 clean 여부를
    증거로 남긴다. dirty 개발본도 거부하지 않는다. clean checkout만 허용하는 Tower 배포
    정책은 이 함수의 책임이 아니다.

    반환값
    ------
    ``versions``, ``python``, ``platform``, ``arcas_source_sha256``, ``git`` key를 가진 dict.
    wheel 설치처럼 Git 근거가 없는 환경은 값을 지어내지 않고 ``git`` 항목에 ``None``과
    사유를 남긴다. 설치되지 않은 패키지의 버전은 ``None``이다.

    오류
    ----
    소스·metadata 읽기 오류는 그대로 전파한다. Git 부재나 명령 실패는 오류로 올리지 않고
    ``git["unavailable_reason"]``에 남긴다.

    주의
    ----
    Git dirty 여부는 산출물을 쓰는 것만으로도 바뀔 수 있어, 물리 동일성 판정 기준으로 쓰지
    않는다. 동일성은 소스 SHA와 유효 설정으로 판단한다.
    """
    versions: dict[str, str | None] = {}
    # dict 순서를 유지하면서 arcas를 맨 앞에 두고 중복 이름은 한 번만 기록한다.
    for name in dict.fromkeys(("arcas", *packages)):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    # provenance.py -> config -> arcas(package) -> src -> 저장소 루트
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    project = root / "pyproject.toml"
    if versions["arcas"] is None and project.is_file():
        # editable 설치 metadata가 없는 checkout에서도 pyproject의 선언 버전을 남긴다.
        with project.open("rb") as handle:
            metadata = tomllib.load(handle).get("project", {})
        if metadata.get("name") == "arcas":
            versions["arcas"] = metadata.get("version")
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode("utf-8"))
        digest.update(path.read_bytes())
    git: dict[str, Any] = {
        "commit": None,
        "worktree_clean": None,
        "repository": None,
        "unavailable_reason": "ARCAS source has no Git checkout metadata",
    }
    if (root / ".git").exists() and project.is_file():
        git["repository"] = str(root)
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout.strip()
            if len(commit) not in (40, 64) or any(
                c not in "0123456789abcdef" for c in commit
            ):
                raise ValueError("Git returned an invalid commit identity")
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout
            git.update(
                commit=commit,
                worktree_clean=not bool(status.strip()),
                unavailable_reason=None,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            git["unavailable_reason"] = type(exc).__name__ + ": " + str(exc)
    return {
        "versions": versions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "arcas_source_sha256": digest.hexdigest(),
        "git": git,
    }
