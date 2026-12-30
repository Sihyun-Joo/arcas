"""A force-batch callback-enabled, callback-driven numerical engine for ASE NEB/MDMin without file
storage.
"""

from __future__ import annotations

from copy import deepcopy
from time import perf_counter
from typing import Callable, Sequence

import ase
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep.neb import IDPP, NEB
from ase.optimize.mdmin import MDMin

from arcas.calculations.neb.configuration import IDPPConfig, NEBConfig, _positive
from arcas.calculations.neb.results import NEBCheckpoint, NEBResult, NEBSnapshot
from arcas.calculations.neb.validation import (
    _endpoint_fmax,
    physics_signature,
    prepare_neb_inputs,
    validate_band,
)

# ASE NEB projection/MDMin velocity layout were inspected and regression-tested here.
# Software support scope is code-owned; changing it requires those compatibility tests.
SUPPORTED_ASE_VERSIONS = ("3.27.0",)


def idpp_band(images: Sequence[Atoms], *, config: IDPPConfig) -> NEB:
    """Return the prepared band and explicit IDPP values.

    Function: Shares the target distance between two endpoints, so native/SevenNet does not use
    a different interpolation method. Return value: An ASE band connected only to the IDPP
    calculator; physical calculators are not called. Note: The caller must provide an
    independent copy of the image, and the endpoint positions are fixed by the optimizer.
    """
    if not isinstance(config, IDPPConfig) or len(images) < 3:
        raise ValueError("IDPP requires IDPPConfig and at least three images")
    first = images[0].get_all_distances(mic=config.mic)
    last = images[-1].get_all_distances(mic=config.mic)
    for i, image in enumerate(images):
        target = first + i / (len(images) - 1) * (last - first)
        image.calc = IDPP(target, mic=config.mic)
    return NEB(
        images,
        k=config.spring_eV_A2,
        climb=False,
        method=config.method,
        parallel=False,
        dynamic_relaxation=False,
        remove_rotation_and_translation=False,
        precon=None,
    )


def relax_idpp(
    images: Sequence[Atoms],
    *,
    config: IDPPConfig,
    validator: Callable | None = None,
    callback: Callable | None = None,
):
    """Return the neutral image, numerical settings, and optionally a validation/record callback.

    Function: Copies input and performs only IDPP. Prepares bands without physical evaluation
    before large DFT calculations. Returns: (list of independent images,
    steps/converged/residual termination reason). Note: callback(images, record) logs the IDPP
    objective function at initialization, each step, and termination.
    """
    prepared = [image.copy() for image in images]
    band = idpp_band(prepared, config=config)
    optimizer = MDMin(
        band,
        restart=None,
        logfile=None,
        trajectory=None,
        dt=config.dt,
        maxstep=config.maxstep_A,
    )
    step = 0
    while True:
        if validator is not None:
            validator(prepared)
        force = band.get_forces()
        if not np.isfinite(force).all():
            raise ValueError("IDPP forces must be finite")
        residual = float(np.linalg.norm(force, axis=-1).max())
        converged = residual <= config.fmax_eV_A
        finished = converged or step >= config.max_steps
        record = {
            "steps": step,
            "converged": converged,
            "residual": residual,
            "target_fmax": config.fmax_eV_A,
            "stage_complete": finished,
            "event": "final" if finished else ("initial" if step == 0 else "step"),
            "termination_reason": (
                "force_converged" if converged else "step_limit" if finished else None
            ),
        }
        if callback is not None:
            callback([image.copy() for image in prepared], dict(record))
        if converged or step >= config.max_steps:
            for image in prepared:
                image.calc = None
            return prepared, record
        optimizer.step()
        optimizer.nsteps += 1
        step += 1


def _image_key(atoms: Atoms):
    """Evaluate the trial coordinates by comparing against actual calculator input rather than step."""
    arrays = tuple(
        (name, arr.dtype.str, arr.shape, arr.tobytes())
        for name, arr in sorted(atoms.arrays.items())
    )
    fixed = tuple(sorted(int(i) for c in atoms.constraints for i in c.get_indices()))
    return arrays, atoms.cell.array.tobytes(), atoms.pbc.tobytes(), fixed


def _evaluate(evaluator, images):
    """Publish the calculation cache only after verifying the shape and finiteness of all callbacks."""
    values = evaluator([a.copy() for a in images])
    if not isinstance(values, tuple) or len(values) != 3:
        raise ValueError("evaluate_images must return (energies, raw_forces, metadata)")
    energies, forces, metadata = values
    energies, forces = np.asarray(energies, float), np.asarray(forces, float)
    expected = (len(images), len(images[0]), 3)
    if energies.shape != (len(images),) or forces.shape != expected:
        raise ValueError("batch energy/force shape mismatch")
    if not np.isfinite(energies).all() or not np.isfinite(forces).all():
        raise ValueError("batch energy/forces contain nonfinite values")
    if not isinstance(metadata, dict):
        raise ValueError("batch metadata must be a dictionary")
    return energies.copy(), forces.copy(), deepcopy(metadata)


class _BatchNEB(NEB):
    """The model shares callbacks while maintaining independent single-point caches per image."""

    def __init__(self, images, *, config, mobility_mask, evaluator, validator, climb):
        super().__init__(
            images,
            k=config.spring_eV_A2,
            climb=climb,
            method=config.method,
            parallel=False,
            dynamic_relaxation=False,
            remove_rotation_and_translation=False,
            allow_shared_calculator=False,
            precon=None,
        )
        self.evaluator = evaluator
        self.validator = validator
        self.mask = mobility_mask
        self.cache_keys = [None] * len(images)
        self.raw_energies = np.empty(len(images))
        self.raw_forces = np.empty((len(images), len(images[0]), 3))
        self.evaluation_calls = 0
        self.evaluated_images = 0
        self.evaluation_seconds = 0.0
        self.last_batch_metadata = {}

    def ensure_evaluated(self):
        self.validator()
        keys = [_image_key(a) for a in self.images]
        changed = [i for i, key in enumerate(keys) if key != self.cache_keys[i]]
        if not changed:
            return
        started = perf_counter()
        energies, forces, metadata = _evaluate(
            self.evaluator, [self.images[i] for i in changed]
        )
        # Some successful image new values are mixed with previous band values and are not
        # disclosed.
        calculators = [
            SinglePointCalculator(self.images[i], energy=float(e), forces=f.copy())
            for i, e, f in zip(changed, energies, forces)
        ]
        for j, i in enumerate(changed):
            self.images[i].calc = calculators[j]
            self.raw_energies[i] = energies[j]
            self.raw_forces[i] = forces[j]
            self.cache_keys[i] = keys[i]
        self.evaluation_calls += 1
        self.evaluated_images += len(changed)
        self.evaluation_seconds += perf_counter() - started
        self.last_batch_metadata = metadata

    def get_forces(self):
        self.ensure_evaluated()
        forces = super().get_forces()
        forces.reshape((-1, self.natoms, 3))[:, ~self.mask] = 0
        if not np.isfinite(forces).all():
            raise ValueError("projected NEB forces are nonfinite")
        return forces

    def get_potential_energy(self, force_consistent=False):
        """Return a ASE emax that is not dependent on the get_forces call order."""
        self.ensure_evaluated()
        return float(np.max(self.raw_energies))


def execute_neb(
    initial: Atoms,
    final: Atoms,
    *,
    config: NEBConfig,
    mobility_mask,
    evaluate_images: Callable,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images: Sequence[Atoms] | None = None,
    resume_state: NEBCheckpoint | None = None,
    snapshot_callback: Callable | None = None,
    provenance: dict | None = None,
    resume_evaluation_energy_tolerance_eV: float | None = None,
    resume_evaluation_force_tolerance_eV_A: float | None = None,
) -> NEBResult:
    """Resume evaluation by using the stored band reevaluation tolerance from resume_evaluation_*; if
    None, use the config value.

    Function: performs endpoint verification → IDPP → runs ordinary/CI MDMin. Returns: numerical
    status, final finite band, last complete checkpoint. Error: raises ValueError if any
    resume_evaluation_* value is not a positive finite number. Note: does not handle file I/O,
    barrier formula, CHE correction, or transition state judgment per reaction. Configuration
    validity is embedded in physics_signature; to modify only the reevaluation tolerance while
    preserving an ongoing checkpoint, the configuration must be replaced with a new command-line
    argument. GPU float32 accumulation order can introduce energy differences as large as 1e-4
    eV even within the same band.
    """
    for name, value in (
        (
            "resume_evaluation_energy_tolerance_eV",
            resume_evaluation_energy_tolerance_eV,
        ),
        (
            "resume_evaluation_force_tolerance_eV_A",
            resume_evaluation_force_tolerance_eV_A,
        ),
    ):
        if value is not None:
            _positive(value, name)
    provenance = deepcopy(provenance or {})
    mask = np.asarray(mobility_mask)
    metadata = {}
    stages_done = []
    last_snapshot = None
    last_checkpoint = None
    global_step = 0
    endpoint_status = "not_evaluated"
    failure_stage = "compatibility_check"
    images = []
    runtime = {
        "logical_batch_calls": 0,
        "logical_evaluated_images": 0,
        "evaluation_wall_seconds": 0.0,
        "oom_retry_count": None,
        "model_load_count": None,
    }
    try:
        if ase.__version__ not in SUPPORTED_ASE_VERSIONS:
            raise RuntimeError(
                f"unsupported ASE version {ase.__version__}; validated={SUPPORTED_ASE_VERSIONS}"
            )
        failure_stage = "input_validation"
        images, metadata = prepare_neb_inputs(
            initial,
            final,
            config=config,
            mobility_mask=mask,
            atom_mapping=atom_mapping,
            final_image_shifts=final_image_shifts,
            initial_images=initial_images,
        )
        signature = physics_signature(
            images,
            config=config,
            mobility_mask=mask,
            provenance=provenance,
            input_metadata=metadata,
        )
        metadata["physics_signature"] = signature
        first, last = images[0].copy(), images[-1].copy()
        seed_supplied = initial_images is not None
        start_stage = 0
        if resume_state is not None:
            if not isinstance(resume_state, NEBCheckpoint):
                raise ValueError("resume_state must be a NEBCheckpoint")
            cp = resume_state
            if cp.energies_eV is None or cp.raw_forces_eV_A is None:
                raise ValueError(
                    "exact continuation requires checkpoint physical energies and raw forces"
                )
            if cp.physics_signature != signature or cp.ase_version != ase.__version__:
                raise ValueError("checkpoint physics signature or ASE version mismatch")
            if cp.stage_index >= len(config.stages):
                raise ValueError("checkpoint stage index exceeds protocol")
            stage = config.stages[cp.stage_index]
            if cp.stage_id != stage.stage_id or cp.stage_step > stage.max_steps:
                raise ValueError("checkpoint stage or remaining budget mismatch")
            if cp.dt != stage.dt or cp.metadata.get("maxstep_A") != stage.maxstep_A:
                raise ValueError("checkpoint optimizer parameters mismatch")
            if cp.metadata.get("stage_budget") != stage.max_steps:
                raise ValueError("checkpoint stage budget mismatch")
            if cp.metadata.get("fmax_eV_A") != stage.fmax_eV_A:
                raise ValueError("checkpoint convergence profile mismatch")
            for actual, expected in (
                (cp.cell_A, first.cell.array),
                (cp.pbc, first.pbc),
                (cp.numbers, first.numbers),
                (cp.mobility_mask, mask),
            ):
                if not np.array_equal(actual, expected):
                    raise ValueError("checkpoint structure/mobility metadata mismatch")
            if cp.band_positions_A.shape != (len(images), len(first), 3):
                raise ValueError("checkpoint band dimensions mismatch")
            for image, positions in zip(images, cp.band_positions_A):
                image.positions[:] = positions
            validate_band(
                images,
                reference=first,
                final_reference=last,
                mobility_mask=mask,
                config=config,
            )
            stages_done = deepcopy(cp.metadata.get("stage_results", []))
            accounted_steps = sum(row["steps"] for row in stages_done)
            if not cp.stage_complete:
                accounted_steps += cp.stage_step
            elif not stages_done or stages_done[-1]["stage_id"] != cp.stage_id:
                raise ValueError("completed checkpoint needs completed stage history")
            if accounted_steps != cp.global_step:
                raise ValueError("checkpoint global counter and stage history mismatch")
            global_step = cp.global_step
            previous_unconverged = (
                bool(stages_done) and not stages_done[-1]["converged"]
            )
            skip_complete = cp.stage_complete and (
                config.continue_on_step_limit or not previous_unconverged
            )
            start_stage = cp.stage_index + int(skip_complete)
            last_checkpoint = cp
            metadata["resumed_from_global_step"] = global_step
        failure_stage = "endpoint_evaluation"
        endpoint_e, endpoint_f, endpoint_meta = _evaluate(
            evaluate_images, [first, last]
        )
        runtime["logical_batch_calls"] += 1
        runtime["logical_evaluated_images"] += 2
        endpoint_fmax = _endpoint_fmax(endpoint_f, mask)
        metadata.update(
            endpoint_energies_eV=endpoint_e.tolist(),
            endpoint_fmax_eV_A=endpoint_fmax.tolist(),
            endpoint_batch_metadata=endpoint_meta,
        )
        if np.any(endpoint_fmax > config.endpoint_fmax_eV_A):
            return NEBResult(
                execution_status="completed",
                numerical_status="unconverged",
                endpoint_status="unconverged",
                termination_reason="endpoint_not_converged",
                failure_stage="endpoint_check",
                provenance=provenance,
                input_metadata=metadata,
            )
        endpoint_status = "checked_converged"
        if resume_state is not None:
            failure_stage = "resume_evaluation"
            restored_e, restored_f, restored_meta = _evaluate(evaluate_images, images)
            runtime["logical_batch_calls"] += 1
            runtime["logical_evaluated_images"] += len(images)
            energy_error = float(np.max(np.abs(restored_e - resume_state.energies_eV)))
            force_error = float(
                np.max(np.abs(restored_f - resume_state.raw_forces_eV_A))
            )
            # If a run argument is provided, use its value; otherwise, use the config value.
            # Record both to indicate which was used as the reference.
            energy_tolerance = (
                config.evaluation_energy_tolerance_eV
                if resume_evaluation_energy_tolerance_eV is None
                else resume_evaluation_energy_tolerance_eV
            )
            force_tolerance = (
                config.evaluation_force_tolerance_eV_A
                if resume_evaluation_force_tolerance_eV_A is None
                else resume_evaluation_force_tolerance_eV_A
            )
            metadata["resume_evaluation"] = {
                "max_energy_difference_eV": energy_error,
                "max_force_difference_eV_A": force_error,
                "energy_tolerance_eV": energy_tolerance,
                "force_tolerance_eV_A": force_tolerance,
                "config_energy_tolerance_eV": config.evaluation_energy_tolerance_eV,
                "config_force_tolerance_eV_A": config.evaluation_force_tolerance_eV_A,
                "batch": restored_meta,
            }
            if energy_error > energy_tolerance or force_error > force_tolerance:
                raise ValueError(
                    "restored band re-evaluation differs from checkpoint physical E/F; exact continuation rejected"
                )

        def validator():
            validate_band(
                images,
                reference=first,
                final_reference=last,
                mobility_mask=mask,
                config=config,
            )

        stage_specs = []
        if (
            resume_state is None
            and config.idpp_enabled
            and (not seed_supplied or config.idpp_on_seed)
        ):
            stage_specs.append((-1, config.idpp))
        stage_specs += list(enumerate(config.stages))[start_stage:]
        # If the last stage has already been completed, the checkpoint does not assign a new
        # optimizer budget.
        if not stage_specs and resume_state is not None:
            stage_specs = [
                (resume_state.stage_index, config.stages[resume_state.stage_index])
            ]
        for stage_index, stage in stage_specs:
            failure_stage = stage.stage_id
            is_idpp = stage.stage_type == "idpp"
            if is_idpp:
                band = idpp_band(images, config=IDPPConfig.from_neb(config))
            else:
                band = _BatchNEB(
                    images,
                    config=config,
                    mobility_mask=mask,
                    evaluator=evaluate_images,
                    validator=validator,
                    climb=stage.stage_type == "climbing",
                )
            optimizer = MDMin(
                band,
                restart=None,
                logfile=None,
                trajectory=None,
                dt=stage.dt,
                maxstep=stage.maxstep_A,
            )
            step = 0
            restore = (
                resume_state is not None and stage_index == resume_state.stage_index
            )
            if restore:
                optimizer.v = (
                    None
                    if resume_state.velocity is None
                    else resume_state.velocity.copy()
                )
                optimizer.dt = resume_state.dt
                optimizer.nsteps = resume_state.stage_step
                step = resume_state.stage_step
            while True:
                validator()
                projected = band.get_forces().reshape((len(images) - 2, len(first), 3))
                projected[:, ~mask] = 0
                if not np.isfinite(projected).all():
                    raise ValueError("optimizer forces contain nonfinite values")
                residual = float(np.linalg.norm(projected[:, mask], axis=-1).max())
                converged = residual <= stage.fmax_eV_A
                finished = converged or step >= stage.max_steps
                record = {
                    "stage_id": stage.stage_id,
                    "stage_type": stage.stage_type,
                    "steps": step,
                    "converged": converged,
                    "residual": residual,
                    "target_fmax": stage.fmax_eV_A,
                    "termination_reason": "force_converged"
                    if converged
                    else "step_limit",
                }
                if finished:
                    stages_done = [
                        x for x in stages_done if x["stage_id"] != stage.stage_id
                    ]
                    stages_done.append(record)
                initial_step = step == (resume_state.stage_step if restore else 0)
                trajectory_due = (
                    initial_step
                    or finished
                    or step % config.trajectory_interval_steps == 0
                )
                checkpoint_due = not is_idpp and (
                    initial_step
                    or finished
                    or step % config.checkpoint_interval_steps == 0
                )
                cp = None
                if checkpoint_due:
                    cp = NEBCheckpoint(
                        band_positions_A=np.array([a.positions for a in images]),
                        cell_A=first.cell.array,
                        pbc=first.pbc,
                        numbers=first.numbers,
                        mobility_mask=mask,
                        stage_index=stage_index,
                        stage_id=stage.stage_id,
                        stage_step=step,
                        global_step=global_step,
                        velocity=optimizer.v,
                        dt=optimizer.dt,
                        physics_signature=signature,
                        ase_version=ase.__version__,
                        stage_complete=finished,
                        energies_eV=band.raw_energies,
                        raw_forces_eV_A=band.raw_forces,
                        metadata={
                            "maxstep_A": stage.maxstep_A,
                            "fmax_eV_A": stage.fmax_eV_A,
                            "stage_budget": stage.max_steps,
                            "stage_results": deepcopy(stages_done),
                        },
                    )
                full_projected = np.full((len(images), len(first), 3), np.nan)
                full_projected[1:-1] = projected
                common = dict(
                    stage_id=stage.stage_id,
                    stage_type=stage.stage_type,
                    stage_step=step,
                    global_step=global_step,
                    positions_A=np.array([a.positions for a in images]),
                    cell_A=first.cell.array,
                    pbc=first.pbc,
                    numbers=first.numbers,
                    mobility_mask=mask,
                    checkpoint=cp,
                    event="stage_final"
                    if finished
                    else ("initial" if initial_step else "step"),
                    metadata={
                        "stage_index": stage_index,
                        "save_trajectory": trajectory_due,
                        "target_fmax": stage.fmax_eV_A,
                        "stage_converged": converged,
                        "optimizer": "MDMin",
                        "atom_uid": first.arrays["atom_uid"].tolist()
                        if "atom_uid" in first.arrays
                        else None,
                        "tags": first.get_tags().tolist(),
                    },
                )
                if is_idpp:
                    common.update(
                        idpp_objectives=np.array(
                            [a.get_potential_energy() for a in images]
                        ),
                        idpp_gradients=np.array(
                            [-a.get_forces(apply_constraint=False) for a in images]
                        ),
                    )
                    common["metadata"]["idpp_residual"] = residual
                else:
                    common.update(
                        energies_eV=band.raw_energies,
                        raw_forces_eV_A=band.raw_forces,
                        neb_forces_eV_A=full_projected,
                        residual_eV_A=residual,
                        climbing_image_index=int(band.imax) if band.climb else None,
                    )
                    common["metadata"]["batch"] = band.last_batch_metadata
                snapshot = NEBSnapshot(**common)
                # The numerical state of this coordinate is complete before the callback
                # succeeds. This distinguishes it from a save failure.
                last_snapshot = snapshot
                if cp is not None:
                    last_checkpoint = cp
                if (trajectory_due or checkpoint_due) and snapshot_callback is not None:
                    old_stage = failure_stage
                    failure_stage = "snapshot_callback"
                    snapshot_callback(snapshot)
                    failure_stage = old_stage
                if finished:
                    break
                optimizer.step()
                optimizer.nsteps += 1
                step += 1
                global_step += 1
            if not is_idpp:
                runtime["logical_batch_calls"] += band.evaluation_calls
                runtime["logical_evaluated_images"] += band.evaluated_images
                runtime["evaluation_wall_seconds"] += band.evaluation_seconds
            if not converged and (is_idpp or not config.continue_on_step_limit):
                break
        # Determine convergence by checking the completion of the final stage and the actual
        # residual.
        final_stage_done = (
            bool(stages_done)
            and stages_done[-1]["stage_id"] == config.stages[-1].stage_id
        )
        numerical = (
            "converged"
            if final_stage_done and stages_done[-1]["converged"]
            else "unconverged"
        )
        provenance["neb_runtime"] = runtime
        final_atoms = _final_atoms(last_snapshot, images)
        return NEBResult(
            final_images=final_atoms,
            final_snapshot=last_snapshot,
            execution_status="completed",
            numerical_status=numerical,
            endpoint_status=endpoint_status,
            termination_reason="force_converged"
            if numerical == "converged"
            else "step_limit",
            stage_results=tuple(stages_done),
            total_steps=global_step,
            provenance=provenance,
            input_metadata=metadata,
            checkpoint=last_checkpoint,
        )
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        if failure_stage == "compatibility_check":
            status = "not_evaluated"
        elif failure_stage == "input_validation":
            status = "invalid_input"
        elif failure_stage in {"snapshot_callback"}:
            status = "not_evaluated" if last_snapshot is None else "unconverged"
        else:
            status = "invalid_evaluation"
        provenance["neb_runtime"] = runtime
        global_step = (
            last_snapshot.global_step if last_snapshot is not None else global_step
        )
        return NEBResult(
            final_images=_final_atoms(last_snapshot, images),
            final_snapshot=last_snapshot,
            execution_status="interrupted" if interrupted else "failed",
            numerical_status=status,
            endpoint_status=endpoint_status,
            termination_reason=f"{type(exc).__name__}: {exc}",
            failure_stage=failure_stage,
            stage_results=tuple(stages_done),
            total_steps=global_step,
            provenance=provenance,
            input_metadata=metadata,
            checkpoint=last_checkpoint,
        )


def _final_atoms(snapshot, templates):
    """Return only the final complete snapshot and do not include coordinate sets that fail during
    evaluation.
    """
    if snapshot is None:
        return ()
    result = []
    for i, template in enumerate(templates):
        atoms = template.copy()
        atoms.positions[:] = snapshot.positions_A[i]
        atoms.calc = None
        if snapshot.energies_eV is not None:
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=float(snapshot.energies_eV[i]),
                forces=snapshot.raw_forces_eV_A[i].copy(),
            )
        result.append(atoms)
    return tuple(result)
