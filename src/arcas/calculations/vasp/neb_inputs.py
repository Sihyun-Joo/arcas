"""Native band writer. 공통 VASP 입력·POTCAR·순서 검증을 재사용한다."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.io import read

from arcas.calculations.vasp.neb_config import BandConfig, rank_layout
from arcas.calculations.vasp.neb_results import BandInput
from arcas.calculations.vasp.vasp_config import VaspProtocolConfig
from arcas.calculations.vasp.vasp_inputs import write_inputs
from arcas.calculations.vasp.vasp_results import VaspInputRecord
from arcas.config.checksums import file_sha256
from arcas.structures.base import AtomicStructure


def _structure(atoms: Atoms | AtomicStructure) -> AtomicStructure:
    """원본을 수정하지 않으면서 기존 writer가 받는 공통 구조로 감싼다."""
    return (
        atoms if isinstance(atoms, AtomicStructure) else AtomicStructure(atoms.copy())
    )


def _native(protocol: VaspProtocolConfig) -> None:
    """static exact-set을 우회해 band를 만드는 실수를 차단한다."""
    if protocol.protocol_type != "oc20-rpbe-d3-neb":
        raise ValueError("native band requires oc20-rpbe-d3-neb protocol")


def write_band(
    images: Sequence[Atoms | AtomicStructure],
    directory: str | Path,
    protocol: VaspProtocolConfig,
    config: BandConfig,
    stage: str,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    resources: Mapping[str, int],
    total_ranks: int,
    consumed_steps: int = 0,
    atom_ids: Sequence[str] | None = None,
) -> BandInput:
    """한 gang task의 root 입력과 모든 이미지 POSCAR를 쓴다.

    입력값/기능
    -----------
    stage는 ordinary/climbing이며 모든 이미지는 같은 ARCAS 순서·cell·UID여야 합니다.
    POSCAR sort mapping은 첫 이미지에서 한 번 정하고 모든 이미지에 동일하게 적용합니다.
    반환값
    ------
    공통 mapping과 이미지 hash, 실제 attempt NSW를 가진 BandInput.
    오류/주의
    ---------
    기존 directory, 바뀐 mapping, 잘못된 MPI 분할은 실행 전에 거부합니다.
    """
    _native(protocol)
    if stage not in {"ordinary", "climbing"}:
        raise ValueError("stage must be ordinary or climbing")
    if len(images) != config.n_images_total:
        raise ValueError("image count differs from n_images_total")
    structures = [_structure(image) for image in images]
    reference = structures[0].to_atoms(copy=False)
    ids = tuple(
        str(v)
        for v in (
            atom_ids if atom_ids is not None else reference.arrays.get("atom_uid", ())
        )
    )
    if (
        len(ids) != len(reference)
        or len(set(ids)) != len(ids)
        or any(not v for v in ids)
    ):
        raise ValueError("band requires unique atom_ids/atom_uid")
    for structure in structures:
        atoms = structure.to_atoms(copy=False)
        if not np.array_equal(atoms.numbers, reference.numbers):
            raise ValueError("band atom order/elements differ")
        if not np.array_equal(atoms.pbc, reference.pbc):
            raise ValueError("band PBC differs")
        if not np.allclose(
            atoms.cell.array, reference.cell.array, rtol=0, atol=config.cell_tolerance_A
        ):
            raise ValueError("band cell differs")
        if (
            "atom_uid" in atoms.arrays
            and tuple(str(v) for v in atoms.arrays["atom_uid"]) != ids
        ):
            raise ValueError("band atom_uid mapping differs")
    settings = getattr(config, stage)
    tags = {
        **protocol.incar,
        **settings.incar(
            n_images_total=len(images),
            spring=config.spring,
            climbing=stage == "climbing",
            consumed_steps=consumed_steps,
        ),
        **rank_layout(total_ranks, len(images), resources),
    }
    output = Path(directory).expanduser().resolve()
    record = write_inputs(
        structures[0],
        output,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=potcar_snapshot,
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
        incar=tags,
    )
    order = list(record.poscar_to_arcas_atom_index)
    hashes = []
    for index, structure in enumerate(structures):
        sub = output / f"{index:02d}"
        sub.mkdir()
        if index == 0:
            (output / "POSCAR").replace(sub / "POSCAR")
        else:
            # 기존 AtomicStructure writer의 species 정렬 계약을 그대로 사용합니다.
            temporary = structure.write_vasp(
                sub / "POSCAR.vasp", direct=True, sort=True
            )
            temporary.replace(sub / "POSCAR")
        actual = read(sub / "POSCAR", format="vasp")
        expected = structure.to_atoms(copy=False)[order]
        if not np.array_equal(actual.numbers, expected.numbers) or not np.allclose(
            actual.positions,
            expected.positions,
            rtol=0,
            atol=protocol.poscar_roundtrip_tolerance_A,
        ):
            raise ValueError("image POSCAR mapping/roundtrip mismatch")
        hashes.append(file_sha256(sub / "POSCAR"))
    return BandInput(
        record,
        tuple(hashes),
        ids,
        consumed_steps,
        settings.max_steps - consumed_steps,
        tags,
    )


def write_endpoint(
    atoms: Atoms | AtomicStructure,
    directory: str | Path,
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    fmax: float,
    max_steps: int,
    potim: float,
    resources: Mapping[str, int],
    force_validation: bool = False,
    total_ranks: int = 1,
) -> VaspInputRecord:
    """DFT endpoint relaxation 또는 같은 geometry의 raw-force static 입력을 쓴다.

    주의
    ----
    force validation은 native 전자 설정을 유지하며 기존 느슨한 static protocol로 대체하지 않습니다.
    """
    from arcas.calculations.vasp.neb_config import _integer, _positive

    _native(protocol)
    _positive(fmax, "endpoint fmax")
    _positive(potim, "endpoint POTIM")
    _integer(max_steps, "endpoint max_steps", 1)
    tags = {
        **protocol.incar,
        **rank_layout(total_ranks, None, resources),
        "ISIF": 2,
        "IBRION": -1 if force_validation else 2,
        "NSW": 0 if force_validation else max_steps,
    }
    if not force_validation:
        tags.update(EDIFFG=-fmax, POTIM=potim)
    return write_inputs(
        _structure(atoms),
        directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=potcar_snapshot,
        source_to_comparison_cell_basis_permutation=(0, 1, 2),
        incar=tags,
    )
