"""동일 원자 집합·고정 cell·명시적 대응을 검증하는 NEB 순수 입력 계층."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import find_mic

from arcas.calculations.neb.configuration import BandConfig, NEBConfig


def _mic_displacement(positions, reference_positions, *, cell, pbc) -> np.ndarray:
    """동일 원자의 주기적 동치를 경로 변경 없이 비교하도록 MIC 계산을 한 곳에 둔다.

    입력값
    ------
    positions, reference_positions: 같은 (N, 3) Cartesian 좌표 배열. 빈 원자 집합도 허용한다.
    cell, pbc: 비교할 (3, 3) cell과 길이 3의 boolean 주기축 배열.

    기능
    ----
    ASE find_mic에 같은 원자 사이 변위를 전달하여 비직교 cell의 주기적 별칭을 비교한다.
    입력 좌표를 wrap하거나 수정하지 않으며, 비주기 방향의 변위는 접지 않는다.

    반환값
    ------
    positions - reference_positions의 minimum-image 변위 배열. 단위와 shape는 입력과 같다.

    오류
    ----
    좌표 shape/finite, cell shape/finite/정확한 singular 여부, PBC 자료형·길이가 잘못되면
    ValueError를 낸다. 수치 배열로 변환할 수 없는 입력의 NumPy 오류도 그대로 전달한다.

    주의
    ----
    이 함수는 물리 허용오차나 동등성 판정을 만들지 않는다. 호출자가 먼저 원자 대응과
    cell/PBC의 일치를 검증하고 YAML 허용오차를 적용해야 한다. mobile 경로의 winding이나
    인접 image tangent 분기를 최단경로로 바꾸는 용도로 사용하지 않는다."""
    actual = np.asarray(positions, dtype=float)
    reference = np.asarray(reference_positions, dtype=float)
    lattice = np.asarray(cell, dtype=float)
    periodic = np.asarray(pbc)
    if (
        actual.ndim != 2
        or actual.shape[-1] != 3
        or actual.shape != reference.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("MIC coordinates must be finite matching (N,3) arrays")
    if (
        lattice.shape != (3, 3)
        or not np.isfinite(lattice).all()
        or np.linalg.det(lattice) == 0
    ):
        raise ValueError("MIC cell must be finite nonsingular (3,3)")
    if periodic.dtype != bool or periodic.shape != (3,):
        raise ValueError("MIC PBC must be boolean (3,)")
    delta = actual - reference
    if len(delta) == 0:
        return delta.copy()
    mic, _ = find_mic(delta, lattice, pbc=periodic)
    return np.asarray(mic, dtype=float)


def _canonicalize_fixed_coordinates(atoms, reference, *, mobility_mask, tolerance):
    """동등성이 확인된 고정 원자만 복원하여 wrap 표현 차이를 실제 이동과 구분한다.

    입력값
    ------
    atoms, reference: 원자 대응·cell/PBC가 사전 검증된 후보와 기준 ASE Atoms.
    mobility_mask: 원자별 이동 여부. False인 원자만 정규화한다.
    tolerance: 호출자가 YAML에서 읽은 위치 허용오차. MIC 변위의 각 성분에 적용한다.

    기능
    ----
    고정 원자의 raw 변위와 MIC 잔차를 구분하여 검사하고, 허용된 원자만 기준 좌표로 맞춘다.
    정규화 근거를 함께 반환하여 외부 원문 좌표와 보정 좌표의 계보를 잃지 않게 한다.

    반환값
    ------
    고정 원자 index, raw/MIC 변위, 정수 격자 보정, Cartesian 보정과 normalized 여부의 dict.
    고정 원자가 없어도 같은 필드에 빈 배열을 반환한다.

    오류
    ----
    MIC 잔차의 성분이 tolerance를 넘으면 ValueError를 낸다. 잘못된 좌표·cell·PBC의
    MIC 검사 오류와 역행렬 계산 오류는 호출자에게 전달한다.

    주의
    ----
    atoms의 고정 좌표를 직접 수정하므로 원본 보존이 필요하면 호출자가 복사본을 전달한다.
    mobile 좌표와 reference는 수정하지 않는다. 이 함수는 원자 mapping, mask shape,
    cell 간 동등성이나 tolerance 자체의 유효성을 대신 검증하지 않는다."""
    fixed = ~np.asarray(mobility_mask, dtype=bool)
    original = atoms.positions[fixed].copy()
    reference_positions = reference.positions[fixed]
    raw = original - reference_positions
    residual = _mic_displacement(
        original, reference_positions, cell=reference.cell.array, pbc=reference.pbc
    )
    if residual.size and np.max(np.abs(residual)) > tolerance:
        raise ValueError(
            "fixed atoms differ beyond periodic-equivalent position tolerance"
        )
    correction = np.rint((residual - raw) @ np.linalg.inv(reference.cell.array)).astype(
        int
    )
    atoms.positions[fixed] = reference_positions
    return {
        "atom_indices": np.flatnonzero(fixed).tolist(),
        "raw_displacements_A": raw.tolist(),
        "mic_displacements_A": residual.tolist(),
        "lattice_corrections": correction.tolist(),
        "cartesian_corrections_A": (-raw).tolist(),
        "normalized": bool(np.any(raw)),
    }


def _check_atoms(atoms: Atoms, config: BandConfig | NEBConfig) -> None:
    """backend 공통 기하 무결성과 지원하는 고정 원자 constraint를 검사한다."""
    if not isinstance(atoms, Atoms) or len(atoms) == 0:
        raise ValueError("NEB images must be nonempty ase.Atoms")
    if (
        not np.isfinite(atoms.positions).all()
        or not np.isfinite(atoms.cell.array).all()
    ):
        raise ValueError("NEB coordinates/cell must be finite")
    if np.linalg.matrix_rank(atoms.cell.array, tol=config.cell_tolerance_A) != 3:
        raise ValueError("NEB v1 requires a rank-three fixed cell")
    if "atom_uid" in atoms.arrays:
        uids = atoms.arrays["atom_uid"]
        if uids.ndim != 1 or len(set(uids.tolist())) != len(atoms):
            raise ValueError(
                "canonical atom_uid values must be unique scalar identities"
            )
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("NEB v1 only supports FixAtoms constraints")
    # 정확한 겹침만 거부한다. 화학종별 결합길이 문턱을 generic core에 넣지 않는다.
    if len(atoms) > 1:
        distance = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distance, np.inf)
        if np.min(distance) <= config.duplicate_tolerance_A:
            raise ValueError("duplicate or periodic-coincident atoms in NEB image")


def _check_sevennet_state(atoms: Atoms) -> None:
    """SevenNet에 없는 전자상태 conditioning만 기존 진입점에서 거부한다."""
    for key in ("initial_charges", "initial_magmoms"):
        if key in atoms.arrays and np.any(atoms.arrays[key] != 0):
            raise ValueError(
                f"SevenNet NEB does not condition on {key}; electronic state unsupported"
            )
    for key in (
        "electrode_potential",
        "electrode_potential_V",
        "applied_potential",
        "total_charge",
        "spin_multiplicity",
        "electronic_state",
    ):
        if atoms.info.get(key) is not None:
            raise ValueError(f"electronic-state control {key!r} is unsupported")


def _fixed_indices(atoms: Atoms) -> set[int]:
    return {int(i) for c in atoms.constraints for i in c.get_indices()}


def _matching_identity(atoms: Atoms, reference: Atoms) -> None:
    if not np.array_equal(atoms.numbers, reference.numbers):
        raise ValueError("atom count/order/elements differ")
    if not np.array_equal(atoms.get_tags(), reference.get_tags()):
        raise ValueError("canonical per-atom tags identity differs")
    for key in ("atom_uid", "tags"):
        if key == "atom_uid" and (key in atoms.arrays) != (key in reference.arrays):
            raise ValueError("canonical per-atom atom_uid presence differs")
        if key in atoms.arrays and key in reference.arrays:
            if not np.array_equal(atoms.arrays[key], reference.arrays[key]):
                raise ValueError(f"canonical per-atom {key} identity differs")


def _apply_constraints(atoms: Atoms, mask: np.ndarray) -> None:
    fixed = set(np.flatnonzero(~mask).tolist())
    if atoms.constraints and _fixed_indices(atoms) != fixed:
        raise ValueError(
            "input FixAtoms constraints conflict with declared mobility mask"
        )
    atoms.set_constraint(FixAtoms(mask=~mask))


def endpoint_mobile_displacement(
    initial: Atoms, final: Atoms, *, mobility_mask
) -> dict[str, Any]:
    """입력값: 같은 원자 순서의 IS/FS와 boolean mobility_mask.

    기능: mobile 원자별 IS→FS 변위(최소 이미지)를 재고 가장 많이 움직인 원자를 돌려준다.
    왜: FS에서 흡착종이 결합 절단 자리를 떠나 멀리 이동해 있으면 NEB 밴드가 절단과 표면 이동을
        함께 담아야 하므로 수렴 가능성이 크게 떨어진다. 준비 단계에서 그 신호를 숫자로 남긴다.
    반환값: {"maximum_A": 최대 변위, "atom_index": 그 원자 index, "per_atom_A": mobile 원자별 변위}.
    오류: 원자 수가 다르거나 mask가 boolean (natoms,)가 아니면 ValueError.
    주의: 거부 판단은 하지 않는다. 문턱값 비교와 경고는 호출자(workflow)가 설정으로 정한다.
    """
    n = len(initial)
    if len(final) != n:
        raise ValueError("IS and FS must contain the same number of atoms")
    mask = np.asarray(mobility_mask)
    if mask.dtype != bool or mask.shape != (n,):
        raise ValueError("mobility_mask must be boolean (natoms,)")
    delta = _mic_displacement(
        final.positions, initial.positions, cell=initial.cell.array, pbc=initial.pbc
    )
    norms = np.linalg.norm(delta, axis=1)
    norms[~mask] = 0.0
    index = int(np.argmax(norms))
    return {
        "maximum_A": float(norms[index]),
        "atom_index": index,
        "per_atom_A": {int(i): float(norms[i]) for i in np.flatnonzero(mask)},
    }


def prepare_band(
    initial: Atoms,
    final: Atoms,
    *,
    config: BandConfig,
    mobility_mask,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images: Sequence[Atoms] | None = None,
) -> tuple[list[Atoms], dict[str, Any]]:
    """입력값: 원본 endpoints, IS 순서 mask/mapping 및 선택 seed.

    기능: 호출자 구조를 바꾸지 않고 canonical band를 만든다.
    반환값: 독립 Atoms 이미지 목록과 정규화 provenance.
    오류: 불명확한 대응, 움직이는 고정 원자, MIC 분기 충돌을 fail-closed한다.
    """
    _check_atoms(initial, config)
    _check_atoms(final, config)
    n = len(initial)
    if len(final) != n:
        raise ValueError("IS and FS must contain the same number of atoms")
    raw_mask = np.asarray(mobility_mask)
    if raw_mask.dtype != bool or raw_mask.shape != (n,) or not raw_mask.any():
        raise ValueError("mobility_mask must be boolean (natoms,) with a mobile atom")
    mask = raw_mask.copy()
    mapping = np.arange(n) if atom_mapping is None else np.asarray(atom_mapping)
    if mapping.shape != (n,) or mapping.dtype.kind not in "iu":
        raise ValueError("atom_mapping must be an integer permutation")
    if not np.array_equal(np.sort(mapping), np.arange(n)):
        raise ValueError("atom_mapping must be a bijection")
    first, last = initial.copy(), final[mapping]
    _matching_identity(last, first)
    if not np.array_equal(first.pbc, last.pbc):
        raise ValueError("endpoint PBC values differ")
    if not np.allclose(
        first.cell.array, last.cell.array, rtol=0, atol=config.cell_tolerance_A
    ):
        raise ValueError("endpoint cells differ")
    cell_changed = not np.array_equal(last.cell.array, first.cell.array)
    last.set_cell(first.cell, scale_atoms=False)
    shifts = (
        np.zeros((n, 3), dtype=int)
        if final_image_shifts is None
        else np.asarray(final_image_shifts)
    )
    if shifts.shape != (n, 3) or shifts.dtype.kind not in "iu":
        raise ValueError("final_image_shifts must be integer (natoms,3)")
    if np.any(shifts[:, ~first.pbc]):
        raise ValueError("nonperiodic axes cannot have image shifts")
    if config.periodic_policy == "per_atom_mic" and np.any(shifts):
        raise ValueError("explicit shifts cannot be combined with per_atom_mic")
    last.positions += shifts @ first.cell.array
    for atoms in (first, last):
        _apply_constraints(atoms, mask)
    # 고정층의 wrap은 이동 경로가 아니다. mobile 원자의 explicit winding은 건드리지 않는다.
    fixed_normalization = _canonicalize_fixed_coordinates(
        last, first, mobility_mask=mask, tolerance=config.position_tolerance_A
    )
    if config.periodic_policy == "per_atom_mic":
        delta, _ = find_mic(last.positions - first.positions, first.cell, first.pbc)
        last.positions[:] = first.positions + delta
    if initial_images is None:
        images = [first.copy() for _ in range(config.n_images_total)]
        for k, image in enumerate(images):
            image.positions[:] = first.positions + k / (len(images) - 1) * (
                last.positions - first.positions
            )
        images[0], images[-1] = first.copy(), last.copy()
    else:
        if len(initial_images) != config.n_images_total:
            raise ValueError(
                "seed must contain exactly n_images_total including endpoints"
            )
        images = [a.copy() for a in initial_images]
        for image in images:
            _check_atoms(image, config)
            _matching_identity(image, first)
            _apply_constraints(image, mask)
        for image, endpoint in ((images[0], first), (images[-1], last)):
            if not np.allclose(
                image.positions,
                endpoint.positions,
                rtol=0,
                atol=config.position_tolerance_A,
            ):
                raise ValueError("seed endpoints do not match prepared endpoints")
        images[0], images[-1] = first.copy(), last.copy()
    metadata = {
        "atom_mapping": mapping.tolist(),
        "inverse_atom_mapping": np.argsort(mapping).tolist(),
        "final_image_shifts": shifts.tolist(),
        "periodic_policy": config.periodic_policy,
        "cell_normalized": cell_changed,
        "fixed_coordinates_normalized": fixed_normalization["normalized"],
        "fixed_coordinate_normalization": fixed_normalization,
        "seed_supplied": initial_images is not None,
        "electronic_state_conditioning": "backend_owned",
        "mapping_policy": "index_identity"
        if atom_mapping is None
        else "explicit_permutation",
    }
    validate_band(
        images, reference=first, final_reference=last, mobility_mask=mask, config=config
    )
    return images, metadata


def prepare_neb_inputs(
    initial: Atoms,
    final: Atoms,
    *,
    config: NEBConfig,
    mobility_mask,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images: Sequence[Atoms] | None = None,
) -> tuple[list[Atoms], dict[str, Any]]:
    """기존 SevenNet 입력 API의 전자상태 제한과 반환 형식을 유지한다.

    기능: 공통 geometry와 backend 지원 범위를 분리하되 기존 사용자는 같은 검사를 받는다.
    """
    for atoms in (initial, final, *(initial_images or ())):
        _check_atoms(atoms, config)
        _check_sevennet_state(atoms)
    images, metadata = prepare_band(
        initial,
        final,
        config=BandConfig.from_neb(config),
        mobility_mask=mobility_mask,
        atom_mapping=atom_mapping,
        final_image_shifts=final_image_shifts,
        initial_images=initial_images,
    )
    metadata["electronic_state_conditioning"] = "not_supported"
    return images, metadata


def validate_band(
    images,
    *,
    reference: Atoms,
    final_reference: Atoms,
    mobility_mask,
    config: BandConfig | NEBConfig,
) -> None:
    """각 평가 전 불변조건과 인접 image의 MIC 분기를 확인한다.

    명시적 unwrapped 경로를 ASE tangent가 더 짧은 다른 분기로 해석하면 중단한다.
    optimizer 중 분기 변경도 검사하므로 초기 seed만 촘촘하게 만드는 것으로 끝내지 않는다.
    """
    if len(images) != config.n_images_total:
        raise ValueError("band image count changed")
    mask = np.asarray(mobility_mask, dtype=bool)
    for image in images:
        _check_atoms(image, config)
        _matching_identity(image, reference)
        if not np.array_equal(image.pbc, reference.pbc):
            raise ValueError("band PBC changed")
        if not np.allclose(
            image.cell.array, reference.cell.array, rtol=0, atol=config.cell_tolerance_A
        ):
            raise ValueError("band cell changed")
        if _fixed_indices(image) != set(np.flatnonzero(~mask).tolist()):
            raise ValueError("band constraints changed")
        if not np.allclose(
            image.positions[~mask],
            reference.positions[~mask],
            rtol=0,
            atol=config.position_tolerance_A,
        ):
            raise ValueError("fixed coordinates changed within band")
    for image, endpoint in ((images[0], reference), (images[-1], final_reference)):
        if not np.allclose(
            image.positions,
            endpoint.positions,
            rtol=0,
            atol=config.position_tolerance_A,
        ):
            raise ValueError("NEB endpoint coordinates changed")
    for left, right in zip(images[:-1], images[1:]):
        delta = right.positions - left.positions
        if np.linalg.norm(delta[mask]) <= config.position_tolerance_A:
            raise ValueError("degenerate adjacent images; supply a nondegenerate seed")
        mic, _ = find_mic(delta, reference.cell, reference.pbc)
        if not np.allclose(mic, delta, rtol=0, atol=config.periodic_branch_tolerance_A):
            raise ValueError(
                "periodic tangent branch ambiguous; provide a denser unwrapped seed"
            )


def physics_signature(
    images, *, config: NEBConfig, mobility_mask, provenance=None, input_metadata=None
) -> str:
    """NEB 전체 계약 checksum. storage를 역방향 import하지 않는다.

    출력 간격과 runtime batch는 물리 경로가 아니므로 제외한다. 원래 seed를 hash하며
    checkpoint의 이동한 좌표를 새 입력으로 취급하지 않는다.
    """
    cfg = config.to_dict()
    cfg.pop("trajectory_interval_steps")
    cfg.pop("checkpoint_interval_steps")
    cfg.pop("source_path")
    cfg.pop("source_sha256")
    identities = []
    for image in images:
        identities.append(
            {
                "arrays": {
                    name: {
                        "dtype": str(arr.dtype),
                        "shape": arr.shape,
                        "values": arr.tolist(),
                    }
                    for name, arr in sorted(image.arrays.items())
                },
                "cell": image.cell.array.tolist(),
                "pbc": image.pbc.tolist(),
                "fixed_indices": sorted(_fixed_indices(image)),
            }
        )
    provenance = {} if provenance is None else dict(provenance)
    value = {
        "images": identities,
        "config": cfg,
        "mobility_mask": np.asarray(mobility_mask, bool).tolist(),
        "physics": provenance.get("physics", provenance),
        "input_metadata": dict(input_metadata or {}),
    }
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _endpoint_fmax(raw_forces, mobility_mask):
    """endpoint의 raw mobile-force 정의를 수치 엔진과 workflow가 공유하게 한다.

    입력값
    ------
    raw_forces: (구조 수, 원자 수, 3) 형태의 유한 raw physical force, 단위 eV/Å.
    mobility_mask: 길이 원자 수의 boolean 배열. 적어도 한 원자가 True여야 한다.

    기능
    ----
    이동 원자 각각의 force 벡터 norm을 계산하고 구조별 최댓값만 반환한다. 고정 원자의
    raw force를 지우지 않으면서 endpoint 수렴 잔차에서 제외하기 위한 공통 계산이다.

    반환값
    ------
    구조별 최대 이동 원자 힘을 담은 길이 구조 수의 배열. 입력 force는 수정하지 않는다.

    오류
    ----
    force shape/finite, mask 자료형·길이 또는 이동 원자 존재 조건이 잘못되면 ValueError를 낸다.
    수치 배열로 변환할 수 없는 입력의 NumPy 오류도 그대로 전달한다.

    주의
    ----
    허용오차와 합격 여부는 호출자가 설정에서 읽어 판단한다. 이 함수는 전달된 힘이 실제
    raw physical force인지 입증하지 않으므로 spring/projected NEB force를 넣어 대체하면 안 된다."""
    forces = np.asarray(raw_forces, dtype=float)
    mask = np.asarray(mobility_mask)
    if (
        forces.ndim != 3
        or forces.shape[-1] != 3
        or mask.dtype != bool
        or mask.shape != (forces.shape[1],)
        or not mask.any()
        or not np.isfinite(forces).all()
    ):
        raise ValueError("invalid raw endpoint forces or mobility mask")
    return np.linalg.norm(forces[:, mask], axis=-1).max(axis=1)


def _validate_retry_candidate(atoms, reference, *, mobility_mask, config):
    """새 geometry 후보도 원래 원자·고정층 계약을 지켜 재시도가 다른 계로 바뀌지 않게 한다.

    입력값
    ------
    atoms, reference: 원래 원자 순서로 준비한 후보와 기준 ASE Atoms.
    mobility_mask: 이동 원자가 적어도 하나인 길이 원자 수의 boolean 배열.
    config: 기존 BandConfig 또는 NEBConfig의 cell·위치·겹침 허용오차.

    기능
    ----
    후보의 유한 기하·원자 identity·cell/PBC·고정 조건과 mask를 검증한다. 같은 고정 원자의
    주기적 별칭은 기존 정규화 함수에 위임하고 실제 고정층 이동은 거부한다.

    반환값
    ------
    고정 좌표 정규화 함수가 만든 raw/MIC 변위와 격자 보정 등의 근거 dict.

    오류
    ----
    원자/UID/tags, cell/PBC, constraint/mask 또는 고정 원자 위치가 계약과 다르면
    ValueError를 낸다. 고정 좌표 오류에는 retry candidate 문맥을 덧붙인다.

    주의
    ----
    후보의 constraint와 고정 좌표를 직접 수정하므로 원본은 호출자가 복사해 보존한다.
    mobile 좌표를 새로 설계하거나 원자를 자동 재매핑하지 않는다. 전자상태 conditioning,
    반응별 화학 identity, relaxation과 NEB 수렴 판정은 이 함수의 역할이 아니다."""
    _check_atoms(atoms, config)
    _matching_identity(atoms, reference)
    if not np.array_equal(atoms.pbc, reference.pbc):
        raise ValueError("retry candidate PBC changed")
    if not np.allclose(
        atoms.cell.array, reference.cell.array, rtol=0, atol=config.cell_tolerance_A
    ):
        raise ValueError("retry candidate cell changed")
    mask = np.asarray(mobility_mask)
    if mask.dtype != bool or mask.shape != (len(atoms),) or not mask.any():
        raise ValueError(
            "retry mobility_mask must be boolean (natoms,) with a mobile atom"
        )
    _apply_constraints(atoms, mask)
    try:
        return _canonicalize_fixed_coordinates(
            atoms, reference, mobility_mask=mask, tolerance=config.position_tolerance_A
        )
    except ValueError as error:
        raise ValueError("retry candidate moved fixed atoms: " + str(error)) from error
