"""adsorbates.pkl의 embedded reference energy를 안전하게 제거한다.

기본 대상 파일의 각 값은 다음처럼 변환됩니다.

    (Atoms, smiles, binding_indices, reaction_string, E_ref)
    -> (Atoms, smiles, binding_indices, reaction_string)

숫자 reference energy는 ``CalculationMethod``에 연결된 별도 YAML lookup에서만
읽어야 합니다. 이 스크립트는 변환 결과를 메모리와 임시 파일에서 모두 검증한
뒤에만 원본 경로를 원자적으로 교체합니다.
"""

from __future__ import annotations

import argparse
import os
import pickle
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


EXPECTED_RECORDS = 86
DEFAULT_TARGET = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "databases"
    / "adsorbates"
    / "adsorbates.pkl"
)


def _arguments() -> argparse.Namespace:
    """명령행 옵션을 읽습니다.

    입력:
        ``--path``: 변환할 pickle 경로. 생략하면 ARCAS 기본 자산을 사용합니다.
    출력:
        argparse가 만든 옵션 객체입니다.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_TARGET,
        help=f"변환할 pickle 경로 (기본값: {DEFAULT_TARGET})",
    )
    return parser.parse_args()


def _load_pickle(path: Path) -> Any:
    """신뢰할 수 있는 로컬 pickle 파일 하나를 메모리로 읽습니다."""

    with path.open("rb") as handle:
        return pickle.load(handle)


def _validate_source(source: Any) -> Mapping[Any, tuple[Any, ...]]:
    """원본이 변환 가능한 dict인지, 항목 수와 tuple 길이를 확인합니다."""

    if not isinstance(source, dict):
        raise TypeError(f"expected dict, got {type(source).__name__}")
    if len(source) != EXPECTED_RECORDS:
        raise ValueError(
            f"expected exactly {EXPECTED_RECORDS} records, got {len(source)}"
        )

    non_tuples = [key for key, value in source.items() if not isinstance(value, tuple)]
    if non_tuples:
        raise TypeError(f"non-tuple records found at keys: {non_tuples[:10]}")

    lengths = {len(value) for value in source.values()}
    if lengths not in ({4}, {5}):
        raise ValueError(
            "all records must have the same tuple length, either 4 or 5; "
            f"found lengths={sorted(lengths)}"
        )
    return source


def _assert_equal_fields(
    key: Any,
    source_value: tuple[Any, ...],
    candidate_value: tuple[Any, ...],
) -> None:
    """한 항목의 구조·문자열·binding index가 정확히 보존됐는지 확인합니다."""

    source_atoms, source_smiles, source_binding, source_reaction = source_value[:4]
    atoms, smiles, binding, reaction = candidate_value

    if not np.array_equal(source_atoms.numbers, atoms.numbers):
        raise ValueError(f"atomic numbers changed at key {key!r}")
    if not np.array_equal(source_atoms.positions, atoms.positions):
        raise ValueError(f"atomic positions changed at key {key!r}")
    if not np.array_equal(np.asarray(source_binding), np.asarray(binding)):
        raise ValueError(f"binding_indices changed at key {key!r}")
    if not isinstance(smiles, str) or smiles != source_smiles:
        raise ValueError(f"smiles changed or is not a string at key {key!r}")
    if not isinstance(reaction, str) or reaction != source_reaction:
        raise ValueError(
            f"reaction_string changed or is not a string at key {key!r}"
        )


def _validate_candidate(
    source: Mapping[Any, tuple[Any, ...]],
    candidate: Any,
    *,
    phase: str,
) -> None:
    """새 4-tuple dict를 원본과 대조하고 통과 항목을 stdout에 출력합니다."""

    if not isinstance(candidate, dict):
        raise TypeError(f"{phase}: expected dict, got {type(candidate).__name__}")
    if len(candidate) != EXPECTED_RECORDS:
        raise ValueError(
            f"{phase}: expected exactly {EXPECTED_RECORDS} records, "
            f"got {len(candidate)}"
        )
    print(f"[{phase}] item count: {EXPECTED_RECORDS} (passed)", flush=True)

    if set(candidate) != set(source):
        raise ValueError(f"{phase}: key set differs from source")
    print(f"[{phase}] key set identical (passed)", flush=True)

    invalid_lengths = [
        key
        for key, value in candidate.items()
        if not isinstance(value, tuple) or len(value) != 4
    ]
    if invalid_lengths:
        raise ValueError(
            f"{phase}: records are not all 4-tuples; keys={invalid_lengths[:10]}"
        )
    print(f"[{phase}] all tuple lengths are 4 (passed)", flush=True)

    for key, source_value in source.items():
        _assert_equal_fields(key, source_value, candidate[key])
    print(
        f"[{phase}] Atoms numbers/positions, binding_indices, smiles, "
        "and reaction_string identical (passed)",
        flush=True,
    )


def _write_pickle(path: Path, data: dict[Any, tuple[Any, ...]]) -> None:
    """검증된 dict를 임시 파일에 pickle 형식으로 기록하고 디스크에 flush합니다."""

    with path.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())


def strip_reference_energies(path: Path = DEFAULT_TARGET) -> bool:
    """reference energy를 제거하고 필요할 때만 대상 파일을 교체합니다.

    입력:
        path: 변환할 ``adsorbates.pkl`` 경로입니다.
    출력:
        실제로 변환했으면 ``True``, 이미 4-tuple이라 건드리지 않았으면
        ``False``입니다.

    원본은 모든 검증이 끝날 때까지 수정하지 않습니다. 임시 파일 검증까지
    성공했을 때만 ``os.replace``로 같은 경로를 원자적으로 교체합니다.
    """

    path = path.expanduser().resolve()
    source = _validate_source(_load_pickle(path))

    if all(len(value) == 4 for value in source.values()):
        print("already stripped", flush=True)
        return False

    stripped = {key: value[:4] for key, value in source.items()}
    _validate_candidate(source, stripped, phase="in-memory")

    source_mode = stat.S_IMODE(path.stat().st_mode)
    temporary_path: Path | None = None
    replaced = False
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)

        _write_pickle(temporary_path, stripped)
        os.chmod(temporary_path, source_mode)

        reloaded = _load_pickle(temporary_path)
        _validate_candidate(source, reloaded, phase="temp-reload")

        os.replace(temporary_path, path)
        replaced = True
        print(f"replaced atomically: {path}", flush=True)
        return True
    finally:
        if not replaced and temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    """명령행에서 지정한 파일을 변환합니다."""

    options = _arguments()
    strip_reference_energies(options.path)


if __name__ == "__main__":
    main()
