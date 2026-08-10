"""partitioned Parquet ``part-*.parquet`` dataset을 안전하게 쓰고 읽는 공통 기능.

ARCAS가 만드는 대량 산출물(calculation, trajectory, adsorption manifest, property)은
모두 "디렉터리 하나 + ``part-<이름>.parquet`` 여러 개" 형태다. 어느 계층에서든 같은
규칙으로 쓰도록 여기에 한 번만 구현한다.

핵심 규칙
--------
- **append-only**: 이미 있는 part를 덮어쓰지 않는다. 같은 이름이면 오류를 낸다.
- **원자적 commit**: 임시 파일에 쓰고 다시 읽어 schema/row 수를 검증한 뒤 ``os.replace``로
  이름을 바꾼다. 중간에 죽어도 반쯤 쓰인 part가 남지 않는다.
- **part 이름 제한**: 파일 시스템에서 안전한 문자만 허용한다.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

#: part 이름에 허용하는 문자. 경로 구분자와 숨김 파일 접두사를 막는다.
PART_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_part_name(part_name: str) -> str:
    """part 이름이 파일 시스템에서 안전한지 검사하고 그대로 돌려준다.

    입력값
    ------
    part_name
        ``part-<이름>.parquet``의 ``<이름>`` 부분.

    반환값
    ------
    검사를 통과한 같은 문자열.

    오류
    ----
    경로 구분자, 공백, 앞자리 점 등이 들어 있으면 ``ValueError``가 발생한다.
    """

    if not PART_NAME_PATTERN.fullmatch(part_name):
        raise ValueError("part_name contains unsupported filename characters")
    return part_name


def part_paths(directory: Path) -> tuple[Path, ...]:
    """디렉터리 안의 ``part-*.parquet``을 이름순으로 모두 반환한다.

    입력값
    ------
    directory
        part를 모아 둔 디렉터리.

    반환값
    ------
    정렬된 :class:`pathlib.Path` 튜플. 디렉터리가 없으면 빈 튜플이다.
    """

    if not directory.is_dir():
        return ()
    return tuple(sorted(directory.glob("part-*.parquet")))


def write_temp_table(table: pa.Table, directory: Path) -> Path:
    """목표 directory 안에 임시 Parquet를 쓰고 다시 읽어 schema/row 수를 검증한다.

    입력값
    ------
    table
        기록할 pyarrow ``Table``.
    directory
        임시 파일을 만들 디렉터리. 최종 part와 같은 파일 시스템이어야 ``os.replace``가
        원자적으로 동작한다.

    반환값
    ------
    검증까지 끝난 임시 파일 경로. 호출자가 ``os.replace``로 최종 이름을 붙인다.
    """

    handle = tempfile.NamedTemporaryFile(
        prefix=".arcas-",
        suffix=".parquet.tmp",
        dir=directory,
        delete=False,
    )
    path = Path(handle.name)
    handle.close()
    try:
        pq.write_table(table, path, compression="snappy")
        checked = pq.read_table(path)
        if checked.schema.remove_metadata() != table.schema.remove_metadata():
            raise RuntimeError("temporary Parquet schema changed during round trip")
        if checked.num_rows != table.num_rows:
            raise RuntimeError("temporary Parquet row count changed during round trip")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def write_part(table: pa.Table, directory: Path, part_name: str) -> Path:
    """새 ``part-<part_name>.parquet`` 하나를 원자적으로 기록한다.

    입력값
    ------
    table
        기록할 pyarrow ``Table``.
    directory
        part를 모아 둔 디렉터리. 미리 존재해야 한다.
    part_name
        part 이름. 같은 이름이 이미 있으면 덮어쓰지 않고 오류를 낸다.

    반환값
    ------
    최종 part 파일 경로.

    오류
    ----
    이름이 이미 있으면 ``FileExistsError``, 이름이 안전하지 않으면 ``ValueError``.
    """

    validate_part_name(part_name)
    target = directory / f"part-{part_name}.parquet"
    if target.exists():
        raise FileExistsError(f"part already exists: {target}")
    temporary = write_temp_table(table, directory)
    try:
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def read_dataset(directory: Path, schema: pa.Schema | None = None) -> pa.Table:
    """디렉터리의 모든 part를 하나의 Table로 읽는다.

    입력값
    ------
    directory
        part를 모아 둔 디렉터리.
    schema
        part가 하나도 없을 때 반환할 빈 Table의 schema. ``None``이면 빈 Table을 만들 수
        없으므로 part가 없을 때 오류를 낸다.

    반환값
    ------
    모든 part를 이어붙인 pyarrow ``Table``.
    """

    paths = part_paths(directory)
    if not paths:
        if schema is None:
            raise FileNotFoundError(f"no part-*.parquet under {directory}")
        return schema.empty_table()
    return pa.concat_tables([pq.read_table(path) for path in paths])
