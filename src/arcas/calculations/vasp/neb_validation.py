"""Native band 수렴·raw-force 검증. 공통 geometry와 반응 정책은 재사용한다."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.geometry import find_mic

from arcas.calculations.neb.configuration import BandConfig as GeometryConfig
from arcas.calculations.neb.validation import _mic_displacement, validate_band
from arcas.calculations.vasp.neb_config import BandConfig
from arcas.calculations.vasp.neb_results import BandCheck, StageResult
from arcas.calculations.vasp.vasp_results import IonicFrame


def check_band(
    result: StageResult,
    images: Sequence[Atoms],
    config: BandConfig,
    stage: str,
    *,
    mobile_indices: Sequence[int],
    geometry: GeometryConfig,
    covalent_radii: Mapping[int, float],
    poscar_to_arcas: Sequence[int],
    matched_forces: Mapping[int, IonicFrame] | None = None,
) -> BandCheck:
    """원본 mapping에서 최종 band를 복원하고 stage 승격 가능성을 판정한다.

    입력값/기능
    -----------
    geometry는 중립 설정이며 반지름은 기존 adsorption YAML에서 workflow가 전달합니다.
    matched_forces는 같은 최종 geometry를 별도 native static으로 평가한 결과입니다.
    반환값
    ------
    valid/needs_force_validation과 실패 이유. 반응 정체성은 별도 adsorption 판정과 합칩니다.
    오류/주의
    ---------
    projected NEB force를 raw physical force로 간주하지 않습니다. ordinary peak raw force는 진단입니다.
    """
    if stage not in {"ordinary", "climbing"}:
        raise ValueError("stage must be ordinary or climbing")
    if len(images) != config.n_images_total or len(result.frame.images) != len(images):
        raise ValueError("band size mismatch")
    natoms = len(images[0])
    order = np.asarray(tuple(poscar_to_arcas))
    if order.dtype.kind not in "iu" or sorted(order.tolist()) != list(range(natoms)):
        raise ValueError("invalid common POSCAR mapping")
    mobile = np.asarray(tuple(mobile_indices))
    if (
        mobile.dtype.kind not in "iu"
        or len(mobile) == 0
        or len(set(mobile.tolist())) != len(mobile)
        or np.any(mobile < 0)
        or np.any(mobile >= natoms)
    ):
        raise ValueError("invalid mobile indices")
    mask = np.zeros(natoms, dtype=bool)
    mask[mobile] = True
    reasons = []
    final = []
    restored = []
    for original, frame in zip(images, result.frame.images):
        if len(frame.positions) != natoms or len(frame.forces) != natoms:
            raise ValueError("native frame atom count mismatch")
        atoms = original.copy()
        positions = np.empty((natoms, 3))
        forces = np.empty((natoms, 3))
        positions[order] = frame.positions
        forces[order] = frame.forces
        atoms.set_positions(positions, apply_constraint=False)
        cell_matches = False
        if frame.cell is None:
            reasons.append("native_cell_evidence_missing")
        else:
            cell = np.asarray(frame.cell, dtype=float)
            if cell.shape != (3, 3) or not np.isfinite(cell).all():
                raise ValueError("invalid native cell evidence")
            cell_matches = np.allclose(
                cell, original.cell.array, rtol=0, atol=config.cell_tolerance_A
            )
            if not cell_matches:
                reasons.append("native_cell_changed")
            atoms.set_cell(cell, scale_atoms=False)
        if cell_matches:
            # cell 검증 후에만 MIC를 적용해 잘못된 cell이 좌표 오차를 숨기지 못하게 한다.
            native_positions = (
                frame.native_positions
                if frame.native_positions is not None
                else frame.positions
            )
            native_positions = np.asarray(native_positions, dtype=float)
            if native_positions.shape != positions.shape:
                raise ValueError("native position evidence shape mismatch")
            raw_ordered = np.empty_like(positions)
            raw_ordered[order] = native_positions
            delta = _mic_displacement(
                raw_ordered[~mask],
                images[0].positions[~mask],
                cell=original.cell.array,
                pbc=original.pbc,
            )
            if not np.allclose(
                delta, 0, rtol=0, atol=config.native_output_position_tolerance_A
            ):
                reasons.append("fixed_native_coordinates_changed")
            else:
                # 물리적으로 같은 고정 원자만 pinned 좌표로 복원하며 원문은 수정하지 않는다.
                atoms.positions[~mask] = images[0].positions[~mask]
        final.append(atoms)
        restored.append(forces)
    try:
        validate_band(
            final,
            reference=images[0],
            final_reference=images[-1],
            mobility_mask=mask,
            config=geometry,
        )
    except ValueError as exc:
        reasons.append(f"geometry:{exc}")
    for atoms in final:
        radii = np.array(
            [covalent_radii[int(number)] for number in atoms.numbers], dtype=float
        )
        if not np.isfinite(radii).all() or np.any(radii <= 0):
            raise ValueError("finite positive YAML covalent radii are required")
        threshold = config.collision_fraction * (radii[:, None] + radii[None, :])
        distance = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distance, np.inf)
        if np.any(distance < threshold):
            reasons.append("atom_collision")
            break
    for left, right in zip(final[:-1], final[1:]):
        displacement, _ = find_mic(
            (right.positions - left.positions)[mask], left.cell, pbc=left.pbc
        )
        if np.linalg.norm(displacement, axis=1).max() > config.max_displacement_A:
            reasons.append("path_discontinuity")
            break
    if not all(frame.electronic_converged for frame in result.frame.images):
        reasons.append("unconverged_scf")
    moving = result.frame.images[1:-1]
    if any(frame.step != result.frame.step for frame in moving):
        reasons.append("mixed_ionic_iterations")
    if not result.numerical_converged or not result.normal_termination:
        reasons.append("native_stage_not_converged")
    settings = getattr(config, stage)
    if result.residual_eV_A is None or result.residual_eV_A > settings.fmax:
        reasons.append("neb_residual_not_converged")
    energies = np.array([frame.free_energy_eV for frame in result.frame.images])
    if not np.isfinite(energies).all():
        raise ValueError("non-finite band energies")
    peak = tuple(
        np.flatnonzero(
            np.abs(energies - energies.max()) <= config.energy_tie_eV
        ).tolist()
    )
    # VTST가 endpoint 에너지 없이 고른 내부 이미지도 전체 밴드의 최고점이어야 한다.
    if stage == "climbing" and (
        result.climber_index is None
        or result.climber_index not in peak
        or not 0 < result.climber_index < len(images) - 1
    ):
        reasons.append("internal_maximum_is_not_native_climber")
    matched = {} if matched_forces is None else matched_forces
    needs_force = False

    def raw(index: int) -> float | None:
        nonlocal needs_force
        frame = result.frame.images[index]
        forces = restored[index]
        if frame.force_source not in {"raw", "matched_static"}:
            proof = matched.get(index)
            if proof is None:
                needs_force = True
                return None
            proof_positions = np.empty((natoms, 3))
            proof_positions[order] = proof.positions
            proof_cell = (
                None if proof.cell is None else np.asarray(proof.cell, dtype=float)
            )
            if (
                not proof.electronic_converged
                or proof.force_source not in {"raw", "matched_static"}
                or proof_cell is None
                or proof_cell.shape != (3, 3)
                or not np.isfinite(proof_cell).all()
                or not np.allclose(
                    proof_cell,
                    final[index].cell.array,
                    rtol=0,
                    atol=config.cell_tolerance_A,
                )
                or not np.allclose(
                    _mic_displacement(
                        proof_positions,
                        final[index].positions,
                        cell=final[index].cell.array,
                        pbc=final[index].pbc,
                    ),
                    0,
                    rtol=0,
                    atol=config.native_output_position_tolerance_A,
                )
            ):
                reasons.append("matched_force_geometry_or_scf_mismatch")
                return None
            energy_pairs = (
                (proof.free_energy_eV, frame.free_energy_eV),
                (proof.e0_energy_eV, frame.e0_energy_eV),
            )
            if any(
                not np.isfinite(pair).all()
                or abs(pair[0] - pair[1]) > config.matched_energy_tolerance_eV
                for pair in energy_pairs
            ):
                reasons.append("matched_force_energy_mismatch")
                return None
            forces = np.empty((natoms, 3))
            forces[order] = proof.forces
        value = float(np.linalg.norm(forces[mask], axis=1).max())
        if not np.isfinite(value):
            reasons.append("nonfinite_raw_force")
            return None
        return value

    endpoints = (raw(0), raw(len(images) - 1))
    if any(value is not None and value > config.endpoint_fmax for value in endpoints):
        reasons.append("endpoint_raw_force_exceeds_fmax")
    peak_force = (
        raw(result.climber_index)
        if stage == "climbing"
        and result.climber_index is not None
        and 0 < result.climber_index < len(images) - 1
        else None
    )
    if stage == "climbing" and peak_force is not None and peak_force > settings.fmax:
        reasons.append("ts_raw_force_exceeds_fmax")
    if needs_force:
        reasons.append("awaiting_force_validation")
    reasons = list(dict.fromkeys(reasons))
    return BandCheck(
        not reasons, needs_force, tuple(reasons), peak, peak_force, endpoints
    )
