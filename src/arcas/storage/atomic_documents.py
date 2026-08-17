"""작은 YAML manifest/state 문서를 원자적으로 기록하는 공통 기능."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml


class _InlineSequenceSafeDumper(yaml.SafeDumper):
    """list만 ``[...]``로 쓰고 SafeDumper의 타입 제한은 그대로 유지한다."""


def _represent_inline_sequence(dumper, values):
    """중첩 list에도 flow style을 적용하는 YAML 표현 node를 만든다."""

    node = dumper.represent_list(values)
    node.flow_style = True
    return node


_InlineSequenceSafeDumper.add_representer(list, _represent_inline_sequence)


def copy_atomic_file(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    replace_existing: bool,
) -> Path:
    """작은 설정 파일의 원문 bytes를 같은 filesystem에서 원자적으로 복사한다.

    입력값
    ------
    source_path, destination_path
        읽을 원본과 최종 snapshot 경로입니다. 최종 경로의 부모 directory는 미리 있어야 합니다.
    replace_existing
        immutable snapshot은 False, 의도적으로 갱신하는 파일만 True를 사용합니다.

    기능
    ----
    YAML을 다시 직렬화하지 않고 주석·순서까지 같은 원문 bytes를 임시 파일에 쓰고 fsync한 뒤
    os.replace로 commit합니다. 누리온 외부 설정을 campaign 시작 시 그대로 고정하기 위해
    필요하며, 물리·runtime 설정을 두 가지 표현으로 만들지 않습니다.
    """

    source = Path(source_path).expanduser().resolve()
    target = Path(destination_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if not target.parent.is_dir():
        raise FileNotFoundError(target.parent)
    if target.exists() and not replace_existing:
        raise FileExistsError(target)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".arcas-",
        suffix=".copy.tmp",
        dir=target.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with source.open("rb") as input_handle, handle:
            while chunk := input_handle.read(1024 * 1024):
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.read_bytes() != source.read_bytes():
            raise RuntimeError("atomic file copy changed source bytes")
        if target.exists() and not replace_existing:
            raise FileExistsError(target)
        os.replace(temporary, target)
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def _plain_yaml_value(value: Any) -> Any:
    """MappingProxyType/tuple/Path를 safe_dump 가능한 독립 값으로 바꾼다."""

    if isinstance(value, Mapping):
        return {str(key): _plain_yaml_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_yaml_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_atomic_yaml(
    document_path: str | Path,
    document: Mapping[str, Any],
    *,
    replace_existing: bool,
    inline_sequences: bool = False,
) -> Path:
    """작은 YAML 문서를 임시 파일 검증 뒤 ``os.replace``로 commit한다.

    입력값
    ------
    document_path
        최종 YAML 경로. 부모 directory는 미리 존재해야 합니다.
    document
        manifest, config snapshot, submission 또는 runtime snapshot mapping.
    replace_existing
        immutable 문서는 ``False``, 상태 전이 문서는 ``True``를 명시합니다.
    inline_sequences
        사람이 읽는 작은 report에서 list를 ``[a, b]``로 표시합니다. 기본값은 기존 block
        표현을 유지하므로 다른 manifest의 파일 표현은 바뀌지 않습니다.

    기능
    ----
    같은 directory의 임시 파일에 safe_dump하고 file ``fsync`` 뒤 다시 읽어 값이 같은지
    확인합니다. 그 다음 ``os.replace``하고 지원되는 환경에서는 부모 directory도
    ``fsync``합니다.

    반환값
    ------
    commit된 최종 :class:`pathlib.Path`.

    오류
    ----
    부모 directory가 없거나, immutable target이 이미 있거나, YAML round-trip이 달라지면
    원본을 건드리지 않고 오류를 냅니다.
    """

    if not isinstance(document, Mapping):
        raise TypeError("document must be a mapping")
    target = Path(document_path).expanduser().resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError(f"atomic YAML parent directory does not exist: {target.parent}")
    if target.exists() and not replace_existing:
        raise FileExistsError(target)
    plain = _plain_yaml_value(document)

    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".arcas-",
        suffix=".yaml.tmp",
        dir=target.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            yaml.dump(
                plain,
                handle,
                Dumper=(
                    _InlineSequenceSafeDumper
                    if inline_sequences
                    else yaml.SafeDumper
                ),
                sort_keys=False,
                allow_unicode=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
        with temporary.open("r", encoding="utf-8") as check_handle:
            checked = yaml.safe_load(check_handle)
        if checked != plain:
            raise RuntimeError("atomic YAML content changed during round trip")
        if target.exists() and not replace_existing:
            raise FileExistsError(target)
        os.replace(temporary, target)
        try:
            directory_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # 일부 Lustre mount는 directory fsync를 지원하지 않습니다. 파일 자체의 fsync와
            # 같은-filesystem rename은 이미 끝났고, 환경 지원 여부는 runtime snapshot이
            # 별도로 기록합니다.
            pass
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target
