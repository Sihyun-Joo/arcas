"""패키지가 함께 배포하는 asset 파일의 신원을 확인하는 공통 checksum.

왜 ``config`` 패키지에 있는가
--------------------------
ARCAS는 여러 계층에서 asset 파일(모델 가중치, adsorbate pickle DB, 기준 에너지 YAML, batch
profile YAML)을 읽고, **어떤 파일을 읽었는지**를 provenance에 남긴다. 그 신원 확인 방법은 계층과
무관하게 하나여야 한다.

``config``는 다른 모든 패키지가 import할 수 있는 leaf이므로, 계층 방향을 깨지 않고 공유할 수 있는
유일한 자리다. :mod:`arcas.config.loader`가 "패키지 파일을 찾아 읽는" 일을 맡고, 이 모듈은 "그
파일이 무엇인지 식별하는" 일을 맡는다.

:func:`arcas.storage.atoms_fingerprint`와 혼동하지 않는다
------------------------------------------------------
이 모듈은 **디스크 위 파일**의 checksum이고, ``atoms_fingerprint``는 **메모리 위 ASE 원자
배열**의 checksum이다.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

#: 파일을 한 번에 읽지 않고 나눠 읽을 때의 조각 크기. 모델 가중치처럼 큰 asset을
#: 통째로 메모리에 올리지 않기 위한 값이다(``omni.pth``는 약 296 MB).
_CHUNK_BYTES = 1024 * 1024


def file_sha256(path: str | Path, *, chunk_bytes: int = _CHUNK_BYTES) -> str:
    """파일 내용의 SHA-256 hex digest를 반환한다.

    입력값
    ------
    path
        읽을 파일 경로.
    chunk_bytes
        한 번에 읽을 바이트 수. 기본값이면 1 MiB씩 나눠 읽는다.

    기능
    ----
    파일을 조각내어 읽으므로 크기와 무관하게 메모리 사용량이 일정하다. 2026-08-07 이전에는
    네 모듈이 각자 구현했고, 그중 일부는 ``read_bytes()``로 파일 전체를 메모리에 올렸다.

    반환값
    ------
    64자 hex 문자열.

    오류
    ----
    파일이 없으면 ``FileNotFoundError``.
    """

    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    """문자열의 UTF-8 바이트에 대한 SHA-256 hex digest를 반환한다.

    입력값
    ------
    value
        사람이 읽는 calculation/task ID처럼 파일명이 되기에는 길 수 있는 문자열.

    기능
    ----
    같은 ID가 queue claim, 작업 디렉터리와 결과 part에서 항상 같은 짧은 filesystem
    key를 갖게 한다. Python의 ``hash()``는 process마다 달라질 수 있으므로 영속 경로에
    사용하지 않는다.

    반환값
    ------
    64자 소문자 hex 문자열.

    오류
    ----
    문자열이 아니면 ``TypeError``가 발생한다.
    """

    if not isinstance(value, str):
        raise TypeError("value must be a string")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
