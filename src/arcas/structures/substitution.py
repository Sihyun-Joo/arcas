"""무작위 원소 치환(도핑, 고용체). 그룹(층)별 비율을 정확히 맞출 수 있다."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase import Atoms

from arcas.structures.base import AtomicStructure


def substitute_random(
    structure: AtomicStructure | Atoms,
    *,
    replace: str,
    by: str,
    fraction: float | None = None,
    count: int | None = None,
    seed: int,
    group_by: str | None = None,
    mask: np.ndarray | None = None,
) -> Any:
    """``replace`` 원소 일부를 무작위로 ``by`` 원소로 바꾼다.

    입력값
    ------
    structure
        ``Slab``, ``Flake``, ``Particle``, ``Heterostructure``(``with_symbols``가 있는 ARCAS 구조) 또는 ASE ``Atoms``.
        Heterostructure는 바뀐 원소가 구성 요소에도 반영되어 회전각을 바꿔 다시 조립해도 유지된다.
    replace, by
        바꿀 원소와 새 원소 기호.
    fraction, count
        둘 중 하나. 대상 원자 중 바꿀 비율(0–1) 또는 개수.
    seed
        난수 seed(재현성). 같은 seed와 같은 구조면 같은 배치가 나온다.
    group_by
        원자 배열 이름(예: ``"slice_index"``, ``"layer_index"``, ``"component"``). 주면 그룹마다
        floor(그룹 대상 수 × 비율)개를 바꾸고, 남는 개수는 그룹 번호가 작은 것(계면 쪽)부터 하나씩 더한다.
        ``None``이면 전체에서 한 번에 고른다.
    mask
        대상을 더 좁히는 bool 배열(예: Heterostructure에서 ``component == 1``).

    반환값
    ------
    입력과 같은 종류의 새 구조. ARCAS 구조면 ``metadata['substitutions']``에 기록이 추가된다.
    ``Atoms``면 ``atoms.info['substitutions']``에 기록한다.

    오류
    ----
    대상 원자가 없거나, 비율·개수가 범위를 벗어나거나, ``group_by`` 배열이 없으면 ``ValueError``.
    """

    if (fraction is None) == (count is None):
        raise ValueError("give exactly one of fraction or count")
    if fraction is not None and not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    atoms = structure.copy() if isinstance(structure, Atoms) else structure.to_atoms()
    symbols = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    candidates = symbols == replace
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(atoms),):
            raise ValueError("mask must have one entry per atom")
        candidates &= mask
    pool = np.flatnonzero(candidates)
    if len(pool) == 0:
        raise ValueError(f"no {replace!r} atom to substitute")
    # 반올림은 0.5에서 올림(파이썬 round의 은행가 반올림을 쓰지 않는다)
    total = int(np.floor(float(fraction) * len(pool) + 0.5)) if fraction is not None else int(count)
    if not 0 <= total <= len(pool):
        raise ValueError(f"count must be between 0 and {len(pool)}")

    if group_by is None:
        groups = np.zeros(len(atoms), dtype=int)
    elif group_by in atoms.arrays:
        groups = np.asarray(atoms.arrays[group_by], dtype=int)
    else:
        raise ValueError(f"atoms have no {group_by!r} array")
    group_ids = sorted(set(groups[pool].tolist()))
    share = total / len(pool)
    quota = {g: int(np.floor(share * np.sum(groups[pool] == g) + 1e-9)) for g in group_ids}
    for g in group_ids:  # 남는 개수: 번호가 작은 그룹부터
        if sum(quota.values()) >= total:
            break
        if quota[g] < np.sum(groups[pool] == g):
            quota[g] += 1
    rng = np.random.default_rng(int(seed))
    chosen = []
    for g in group_ids:
        members = pool[groups[pool] == g]
        chosen.extend(rng.choice(members, quota[g], replace=False).tolist())
    symbols[np.array(chosen, dtype=int)] = by
    atoms.set_chemical_symbols(list(symbols))

    record = {
        "replace": replace,
        "by": by,
        "seed": int(seed),
        "count": int(total),
        "candidates": int(len(pool)),
        "group_by": group_by,
        "per_group": {int(g): int(quota[g]) for g in group_ids},
    }
    if isinstance(structure, Atoms):
        atoms.info["substitutions"] = [*structure.info.get("substitutions", []), record]
        return atoms
    if not hasattr(structure, "with_symbols"):
        raise TypeError(
            f"{type(structure).__name__} does not support substitution; pass structure.to_atoms() instead"
        )
    history = list(structure.metadata.get("substitutions", []))
    return structure.with_symbols(atoms.get_chemical_symbols(), metadata_update={"substitutions": [*history, record]})
