"""재현에 필요한 ASE 원자 배열을 exact checksum으로 식별하는 공통 기능."""

from __future__ import annotations

import hashlib

import numpy as np
from ase import Atoms


def _update_array(digest: "hashlib._Hash", name: str, values: np.ndarray) -> None:
    """배열 이름, dtype, shape와 값을 순서대로 SHA-256 입력에 추가한다."""

    array = np.asarray(values)
    digest.update(name.encode("utf-8"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.dtype.kind in {"O", "U", "S"}:
        # object array의 tobytes()는 메모리 주소를 포함할 수 있으므로 문자열 값과
        # 길이를 직접 넣어 process가 달라도 같은 checksum이 되게 합니다.
        for value in array.reshape(-1):
            encoded = str(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="little", signed=False))
            digest.update(encoded)
    else:
        digest.update(np.ascontiguousarray(array).tobytes())


def atoms_fingerprint(atoms: Atoms) -> str:
    """구조 재생성에 영향을 주는 ASE cell/PBC/원자 배열의 SHA-256을 반환한다.

    이 checksum은 사람이 읽는 structure ID를 대체하지 않습니다. Manifest를 읽을 때
    사용자가 전달한 부모 Slab과 Adsorbate가 생성 당시 객체와 정확히 같은지 확인하는
    내부 무결성 정보입니다.
    """

    if not isinstance(atoms, Atoms):
        raise TypeError("atoms must be ase.Atoms")
    digest = hashlib.sha256()
    _update_array(digest, "cell", np.asarray(atoms.cell.array))
    _update_array(digest, "pbc", np.asarray(atoms.pbc, dtype=bool))
    for name in sorted(atoms.arrays):
        _update_array(digest, name, atoms.arrays[name])
    return digest.hexdigest()
