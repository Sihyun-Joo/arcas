"""Performs basic calculations and NEB simulations, returning energy, raw forces, mobility, and
trajectory.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from arcas.calculations.batch_profiles import (
    ExecutionBatchProfile,
    ExecutionBatchProfileRegistry,
)
from arcas.calculations.calculation_config import CalculationConfig
from arcas.calculations.calculation_identifiers import (
    CalculationPurpose,
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.calculation_results import (
    RelaxationResult,
    RunStatus,
    SinglePointResult,
    TrajectoryFrame,
)
from arcas.calculations.registry import (
    CalculationMethod,
    CalculationMethodRegistry,
)
from arcas.calculations.sevennet import SevenNetBackend
from arcas.structures.base import AtomicStructure


class CalculationBackend(Protocol):
    """A small interchangeable contract between the executor and the actual MLIP adapter.

    Unit tests use a lightweight fake backend, while production uses
    :class:`arcas.calculations.SevenNetBackend`.
    """

    model_artifact_id: str
    model_artifact_sha256: str

    def energies(self, atoms_list, *, batch_size: int) -> list[float]: ...

    def energies_and_forces(
        self, atoms_list, *, batch_size: int
    ) -> list[tuple[float, np.ndarray]]: ...

    def ase_calculator(self): ...

    def recover_after_oom(self) -> None: ...

    def close(self) -> None: ...


_MOBILITY_POLICIES = {
    "none",
    "adsorbate_only",
    "surface_only",
    "surface_and_adsorbate",
    "all",
    "custom",
}


def resolve_mobility_mask(
    structure: AtomicStructure,
    policy: str,
    *,
    custom_mask: Sequence[bool] | np.ndarray | None = None,
) -> np.ndarray:
    """Create a real bool mask using a tag and simulation mobility policy.

    Parameters
    ----------
    structure
        A structure object to be calculated for ARCAS.
    policy
        Either ``none``, ``adsorbate_only``, ``surface_only``, ``surface_and_adsorbate``,
        ``all``, or ``custom``.
    custom_mask
        Boolean values per atom required only when ``custom`` is specified. ``True`` indicates
        movable atoms.

    Returns
    -------
    A new boolean array of the same length as the number of atoms. The structure's tag is not
    modified.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structure must be an ARCAS AtomicStructure")
    if policy not in _MOBILITY_POLICIES:
        raise ValueError(
            f"unknown mobility policy {policy!r}; "
            f"available={tuple(sorted(_MOBILITY_POLICIES))}"
        )
    natoms = len(structure)
    if policy == "custom":
        if custom_mask is None:
            raise ValueError("mobility policy='custom' requires custom_mask")
        mask = np.asarray(custom_mask, dtype=bool)
        if mask.shape != (natoms,):
            raise ValueError(
                f"custom mobility mask must have shape {(natoms,)}, got {mask.shape}"
            )
        return np.array(mask, copy=True)
    if custom_mask is not None:
        raise ValueError("custom_mask can only be used with mobility policy='custom'")
    if policy == "all":
        return np.ones(natoms, dtype=bool)
    if policy == "none":
        return np.zeros(natoms, dtype=bool)

    tags = np.asarray(structure.to_atoms(copy=False).get_tags(), dtype=int)
    if policy == "adsorbate_only":
        return tags == 2
    if policy == "surface_only":
        return tags == 1
    return np.isin(tags, (1, 2))


def _normalize_structures(
    structures: Sequence[AtomicStructure],
) -> tuple[AtomicStructure, ...]:
    """Check whether a non-empty ARCAS structure sequence is represented as an immutable tuple."""

    if isinstance(structures, AtomicStructure):
        raise TypeError(
            "structures must be a sequence; wrap one structure in [structure]"
        )
    normalized = tuple(structures)
    if not normalized:
        raise ValueError("at least one structure is required")
    wrong = [
        type(item).__name__
        for item in normalized
        if not isinstance(item, AtomicStructure)
    ]
    if wrong:
        raise TypeError(f"all inputs must be ARCAS AtomicStructure objects: {wrong}")
    return normalized


def _expand_text(value: str | Sequence[str], count: int, name: str) -> tuple[str, ...]:
    """Return a tuple of equal length containing either a single string or a list of strings per
    structure.
    """

    if isinstance(value, str):
        values = (value,) * count
    else:
        values = tuple(value)
    if len(values) != count:
        raise ValueError(f"{name} length must equal structure count")
    if any(not isinstance(item, str) or not item for item in values):
        raise ValueError(f"{name} values must be non-empty strings")
    return values


def _expand_run_numbers(
    value: int | Sequence[int] | None,
    count: int,
) -> tuple[int | None, ...]:
    """Return a run number from the central registry aligned with the structure count. None is used for
    memory testing.
    """

    if value is None:
        return (None,) * count
    if isinstance(value, int) and not isinstance(value, bool):
        values = (value,) * count
    else:
        values = tuple(value)  # type: ignore[arg-type]
    if len(values) != count:
        raise ValueError("run_numbers length must equal structure count")
    if any(
        not isinstance(item, int) or isinstance(item, bool) or item < 1
        for item in values
    ):
        raise ValueError("run numbers must be positive integers")
    return values


def _expand_purposes(
    value: CalculationPurpose | str | Sequence[CalculationPurpose | str],
    count: int,
) -> tuple[CalculationPurpose, ...]:
    """Return a tuple of enum values representing one or multiple purposes."""

    if isinstance(value, (CalculationPurpose, str)):
        raw_values = (value,) * count
    else:
        raw_values = tuple(value)
    if len(raw_values) != count:
        raise ValueError("purpose length must equal structure count")
    return tuple(CalculationPurpose(item) for item in raw_values)


def _identity(
    structure: AtomicStructure,
    *,
    task: CalculationTask,
    case_id: str,
    method_id: str,
    protocol_id: str,
    run_number: int | None,
) -> tuple[str | None, str | None]:
    """Create a calculation/run ID only if a persistent structure ID exists."""

    if structure.structure_id is None:
        return None, None
    calculation_id = make_calculation_id(
        structure.structure_id,
        task,
        case_id,
        method_id,
        protocol_id,
    )
    run_id = None if run_number is None else make_run_id(calculation_id, run_number)
    return calculation_id, run_id


def _is_oom(error: RuntimeError) -> bool:
    """Determine whether the error message is a typical OOM message used by PyTorch/CUDA."""

    message = str(error).lower()
    return "out of memory" in message or "cuda error: memory allocation" in message


class CalculationExecutor:
    """A public API for executing basic calculations and NEB using a CalculationMethod.

    YAML is read only once at instantiation. You can pass custom `CalculationConfig`, method
    registry, batch profile registry, and backend, enabling reuse of the same immutable objects
    and models across the entire campaign.
    """

    def __init__(
        self,
        method_id: str,
        *,
        config: CalculationConfig | None = None,
        method_registry: CalculationMethodRegistry | None = None,
        profile_registry: ExecutionBatchProfileRegistry | None = None,
        backend: CalculationBackend | None = None,
    ) -> None:
        """Validate the method and settings, and delay loading the actual model until the first
        calculation.
        """

        self.config = config or CalculationConfig.from_yaml()
        self.method_registry = method_registry or CalculationMethodRegistry.from_yaml()
        self.method: CalculationMethod = self.method_registry.get(method_id)
        self.profile_registry = profile_registry or ExecutionBatchProfileRegistry()
        self.backend: CalculationBackend = backend or SevenNetBackend(
            self.method,
            device=self.config.execution.device,
            flash_tp_enabled=self.config.execution.flash_tp_enabled,
        )
        if self.backend.model_artifact_id != self.method.model_artifact_id:
            raise ValueError("backend model artifact does not match CalculationMethod")

    def close(self) -> None:
        """Release the model and calculator explicitly."""

        self.backend.close()

    def __enter__(self) -> "CalculationExecutor":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def execution_profile(
        self,
        task: CalculationTask | str,
        *,
        mps_enabled: bool | None = None,
    ) -> ExecutionBatchProfile:
        """Return the lookup profile that exactly matches the current GPU/method/task.

        This method raises an error because GPU profiling is not applied during CPU execution.
        The relaxation scheduler must explicitly specify ``mps_enabled``.
        """

        if CalculationTask(task) is CalculationTask.NUDGED_ELASTIC_BAND:
            raise NotImplementedError(
                "NEB concurrency is not profiled; images reuse the force batch profile"
            )
        if self.config.execution.device == "cpu":
            raise ValueError("GPU execution profiles do not apply to CPU execution")
        profile = self.profile_registry.resolve(
            gpu_profile_id=self.config.execution.gpu_profile_id,
            model_artifact_id=self.method.model_artifact_id,
            modal=self.method.modal,
            flash_tp_enabled=self.config.execution.flash_tp_enabled,
            method_id=self.method.method_id,
            task=task,
            mps_enabled=mps_enabled,
        )
        runtime_gpu_name = getattr(self.backend, "gpu_name", None)
        if runtime_gpu_name is None:
            raise RuntimeError(
                "GPU profile selection requires the backend to report its GPU name"
            )
        if runtime_gpu_name != profile.gpu_name:
            raise RuntimeError(
                "runtime GPU does not match the exact execution profile: "
                f"runtime={runtime_gpu_name!r}, profile={profile.gpu_name!r}"
            )
        return profile

    def recommended_parallelism(
        self,
        task: CalculationTask | str,
        natoms: int,
        *,
        mps_enabled: bool | None = None,
    ) -> tuple[str, int, str]:
        """Notify the upper scheduler with (unit, value, profile_id)."""

        profile = self.execution_profile(task, mps_enabled=mps_enabled)
        return profile.execution_unit, profile.value_for(natoms), profile.profile_id

    def _profile_for_single_point(
        self,
        task: CalculationTask,
    ) -> ExecutionBatchProfile | None:
        if self.config.execution.device == "cpu":
            return None
        profile = self.execution_profile(task)
        expected_unit = (
            "batch_size"
            if task is CalculationTask.SINGLE_POINT_WITHOUT_FORCES
            else "active_batch_size"
        )
        if profile.execution_unit != expected_unit:
            raise ValueError(
                f"profile {profile.profile_id!r} has unit {profile.execution_unit!r}; "
                f"expected {expected_unit!r}"
            )
        return profile

    def _groups(
        self,
        structures: tuple[AtomicStructure, ...],
        profile: ExecutionBatchProfile | None,
    ) -> list[tuple[list[int], int]]:
        """Return the original index and requested batch value per atomic count bucket."""

        if profile is None:
            return [
                (list(range(len(structures))), self.config.execution.cpu_batch_size)
            ]
        grouped: list[list[int]] = [[] for _ in profile.buckets]
        for index, structure in enumerate(structures):
            grouped[profile.bucket_index_for(len(structure))].append(index)
        return [
            (indices, profile.buckets[bucket_index].value)
            for bucket_index, indices in enumerate(grouped)
            if indices
        ]

    def _run_with_oom_retry(self, function, atoms_list, requested_batch_size: int):
        """Tune the batch size to a divisor within the same profile and retry."""

        batch_size = requested_batch_size
        settings = self.config.execution
        while True:
            should_retry = False
            try:
                return function(atoms_list, batch_size=batch_size), batch_size
            except RuntimeError as exc:
                if not settings.oom_retry_enabled or not _is_oom(exc):
                    raise
                next_size = max(
                    settings.oom_min_batch_size,
                    batch_size // settings.oom_batch_reduction_factor,
                )
                if next_size == batch_size:
                    raise RuntimeError(
                        f"unrecoverable OOM at batch_size={batch_size}"
                    ) from exc
                batch_size = next_size
                should_retry = True
            # After exiting the except block, cleanup must be performed to prevent the ``exc``
            # traceback from continuously referencing GPU tensors. This cleanup call is absent
            # in the normal execution path.
            if should_retry:
                self.backend.recover_after_oom()

    def single_point_without_forces(
        self,
        structures: Sequence[AtomicStructure],
        *,
        purpose: CalculationPurpose | str | Sequence[CalculationPurpose | str],
        case_ids: str | Sequence[str] = "clean",
        run_numbers: int | Sequence[int] | None = None,
    ) -> list[SinglePointResult]:
        """Perform energy-only batch calculations without force head.

        The return order matches the input structure order. ``run_numbers=None`` is for memory
        testing only and may generate calculation IDs but not run IDs.
        """

        inputs = _normalize_structures(structures)
        cases = _expand_text(case_ids, len(inputs), "case_ids")
        attempts = _expand_run_numbers(run_numbers, len(inputs))
        task = CalculationTask.SINGLE_POINT_WITHOUT_FORCES
        purposes = _expand_purposes(purpose, len(inputs))
        protocol_id = self.config.single_point.without_forces_protocol_id
        profile = self._profile_for_single_point(task)
        results: list[SinglePointResult | None] = [None] * len(inputs)

        for indices, requested_batch_size in self._groups(inputs, profile):
            atoms_list = [inputs[index].to_atoms() for index in indices]
            energies, actual_batch_size = self._run_with_oom_retry(
                self.backend.energies,
                atoms_list,
                requested_batch_size,
            )
            if len(energies) != len(indices):
                raise RuntimeError("backend energy result count does not match input")
            for local_index, input_index in enumerate(indices):
                structure = inputs[input_index]
                calculation_id, run_id = _identity(
                    structure,
                    task=task,
                    case_id=cases[input_index],
                    method_id=self.method.method_id,
                    protocol_id=protocol_id,
                    run_number=attempts[input_index],
                )
                results[input_index] = SinglePointResult(
                    calculation_id=calculation_id,
                    run_id=run_id,
                    structure_id=structure.structure_id,
                    task=task,
                    purpose=purposes[input_index],
                    case_id=cases[input_index],
                    method_id=self.method.method_id,
                    protocol_id=protocol_id,
                    status=RunStatus.SUCCESS,
                    natoms=len(structure),
                    energy_eV=float(energies[local_index]),
                    forces_eV_A=None,
                    mobility_mask=None,
                    profile_id=None if profile is None else profile.profile_id,
                    profile_validation_status=(
                        None if profile is None else profile.validation_status
                    ),
                    requested_batch_size=requested_batch_size,
                    actual_batch_size=actual_batch_size,
                    method_registry_sha256=self.method_registry.source_sha256,
                    batch_profile_sha256=(
                        None if profile is None else self.profile_registry.source_sha256
                    ),
                    model_artifact_id=self.backend.model_artifact_id,
                    model_artifact_sha256=self.backend.model_artifact_sha256,
                )
        if any(result is None for result in results):
            raise AssertionError("single-point energy grouping lost an input structure")
        return [result for result in results if result is not None]

    def single_point_with_forces(
        self,
        structures: Sequence[AtomicStructure],
        *,
        purpose: CalculationPurpose | str | Sequence[CalculationPurpose | str],
        mobility: str = "all",
        custom_masks: Sequence[Sequence[bool] | np.ndarray] | None = None,
        case_ids: str | Sequence[str] = "clean",
        run_numbers: int | Sequence[int] | None = None,
    ) -> list[SinglePointResult]:
        """Compute the energy and raw forces of all atoms using a rolling batch.

        The mobility mask does not set forces to zero; it preserves all raw forces for later
        convergence checks or selective dynamics.
        """

        inputs = _normalize_structures(structures)
        cases = _expand_text(case_ids, len(inputs), "case_ids")
        attempts = _expand_run_numbers(run_numbers, len(inputs))
        task = CalculationTask.SINGLE_POINT_WITH_FORCES
        purposes = _expand_purposes(purpose, len(inputs))
        protocol_id = self.config.single_point.with_forces_protocol_id
        profile = self._profile_for_single_point(task)

        if custom_masks is None:
            masks_input: tuple[Any, ...] = (None,) * len(inputs)
        else:
            masks_input = tuple(custom_masks)
            if len(masks_input) != len(inputs):
                raise ValueError("custom_masks length must equal structure count")
        masks = tuple(
            resolve_mobility_mask(structure, mobility, custom_mask=mask)
            for structure, mask in zip(inputs, masks_input, strict=True)
        )
        results: list[SinglePointResult | None] = [None] * len(inputs)

        for indices, requested_batch_size in self._groups(inputs, profile):
            atoms_list = [inputs[index].to_atoms() for index in indices]
            values, actual_batch_size = self._run_with_oom_retry(
                self.backend.energies_and_forces,
                atoms_list,
                requested_batch_size,
            )
            if len(values) != len(indices):
                raise RuntimeError("backend force result count does not match input")
            for local_index, input_index in enumerate(indices):
                structure = inputs[input_index]
                energy, forces = values[local_index]
                calculation_id, run_id = _identity(
                    structure,
                    task=task,
                    case_id=cases[input_index],
                    method_id=self.method.method_id,
                    protocol_id=protocol_id,
                    run_number=attempts[input_index],
                )
                results[input_index] = SinglePointResult(
                    calculation_id=calculation_id,
                    run_id=run_id,
                    structure_id=structure.structure_id,
                    task=task,
                    purpose=purposes[input_index],
                    case_id=cases[input_index],
                    method_id=self.method.method_id,
                    protocol_id=protocol_id,
                    status=RunStatus.SUCCESS,
                    natoms=len(structure),
                    energy_eV=float(energy),
                    forces_eV_A=forces,
                    mobility_mask=masks[input_index],
                    profile_id=None if profile is None else profile.profile_id,
                    profile_validation_status=(
                        None if profile is None else profile.validation_status
                    ),
                    requested_batch_size=requested_batch_size,
                    actual_batch_size=actual_batch_size,
                    method_registry_sha256=self.method_registry.source_sha256,
                    batch_profile_sha256=(
                        None if profile is None else self.profile_registry.source_sha256
                    ),
                    model_artifact_id=self.backend.model_artifact_id,
                    model_artifact_sha256=self.backend.model_artifact_sha256,
                )
        if any(result is None for result in results):
            raise AssertionError("single-point force grouping lost an input structure")
        return [result for result in results if result is not None]

    def neb_provenance(self) -> dict[str, Any]:
        """Separate physical identity from runtime to align workflow and engine reinitialization
        signatures.
        """
        versions = {}
        for distribution in ("ase", "sevenn", "torch", "torch-dftd", "numpy"):
            try:
                versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                versions[distribution] = None
        return {
            "physics": {
                "method": self.method.to_dict(),
                "method_registry_sha256": self.method_registry.source_sha256,
                "model_artifact_sha256": self.backend.model_artifact_sha256,
                # A changed numerical backend does not constitute accurate restart with the same
                # optimizer.
                "numerics": {
                    "backend": type(self.backend).__module__
                    + "."
                    + type(self.backend).__qualname__,
                    "device": self.config.execution.device,
                    "flash_tp_enabled": self.config.execution.flash_tp_enabled,
                    "library_versions": versions,
                },
            },
            "runtime": self.config.to_dict(),
        }

    def neb(
        self,
        initial: AtomicStructure,
        final: AtomicStructure,
        *,
        neb_config,
        mobility: str,
        case_id: str,
        custom_mask=None,
        atom_mapping=None,
        final_image_shifts=None,
        initial_images=None,
        run_number=None,
        resume_state=None,
        snapshot_callback=None,
        resume_evaluation_energy_tolerance_eV=None,
        resume_evaluation_force_tolerance_eV_A=None,
    ):
        """Inject existing batch E/F path to execute atom-conserving NEB in memory.

        Parameters
        ----------
        initial, final: ARCAS structures with the same atom set and cell/PBC. neb_config:
        independent NEBConfig; copies the original but does not automatically relax the
        endpoints. snapshot_callback: instead of importing a storage layer, passes the full band
        to external code. resume_evaluation_*: tolerance for resuming evaluation. None uses the
        neb_config value (see execute_neb).

        Returns
        -------
        NEBResult: Convergence/failed status and last finite band. Interpretation and storage
        are the upper layer's responsibility.

        Notes
        -----
        Does not open models per image and reuses existing force batch and OOM recovery.
        """
        from arcas.calculations.neb.configuration import NEBConfig
        from arcas.calculations.neb.execution import execute_neb

        if not isinstance(initial, AtomicStructure) or not isinstance(
            final, AtomicStructure
        ):
            raise TypeError("NEB endpoints must be AtomicStructure objects")
        if not isinstance(neb_config, NEBConfig):
            raise TypeError("neb_config must be NEBConfig")
        if run_number is not None:
            _expand_run_numbers(run_number, 1)
        mask = resolve_mobility_mask(initial, mobility, custom_mask=custom_mask)
        make_calculation_id(
            initial.structure_id or "unregistered",
            CalculationTask.NUDGED_ELASTIC_BAND,
            case_id,
            self.method.method_id,
            neb_config.protocol_id,
        )
        calculation_id, run_id = _identity(
            initial,
            task=CalculationTask.NUDGED_ELASTIC_BAND,
            case_id=case_id,
            method_id=self.method.method_id,
            protocol_id=neb_config.protocol_id,
            run_number=run_number,
        )
        provenance = self.neb_provenance()
        provenance["identity"] = {
            "calculation_id": calculation_id,
            "run_id": run_id,
            "case_id": case_id,
            "structure_id": initial.structure_id,
        }

        def evaluate_images(images):
            # Leave temporary image ID empty to avoid creating a persistent single-point run at
            # each step.
            results = self.single_point_with_forces(
                [AtomicStructure(atoms) for atoms in images],
                purpose=CalculationPurpose.REACTION_PATH,
                mobility="all",
                case_ids=case_id,
            )
            metadata = {
                "batches": [
                    {
                        "requested_batch_size": item.requested_batch_size,
                        "actual_batch_size": item.actual_batch_size,
                        "profile_id": item.profile_id,
                        "profile_validation_status": item.profile_validation_status,
                        "batch_profile_sha256": item.batch_profile_sha256,
                    }
                    for item in results
                ]
            }
            return (
                np.array([item.energy_eV for item in results]),
                np.stack([item.forces_eV_A for item in results]),
                metadata,
            )

        return execute_neb(
            initial.to_atoms(),
            final.to_atoms(),
            config=neb_config,
            mobility_mask=mask,
            evaluate_images=evaluate_images,
            atom_mapping=atom_mapping,
            final_image_shifts=final_image_shifts,
            initial_images=initial_images,
            resume_state=resume_state,
            snapshot_callback=snapshot_callback,
            provenance=provenance,
            resume_evaluation_energy_tolerance_eV=resume_evaluation_energy_tolerance_eV,
            resume_evaluation_force_tolerance_eV_A=resume_evaluation_force_tolerance_eV_A,
        )

    def relaxation(
        self,
        structure: AtomicStructure,
        *,
        purpose: CalculationPurpose | str,
        mobility: str | None = None,
        custom_mask: Sequence[bool] | np.ndarray | None = None,
        case_id: str = "clean",
        run_number: int | None = None,
    ) -> RelaxationResult:
        """Fix the cell and relax atomic positions using ASE BFGS.

        The trajectory stores step 0, steps corresponding to YAML intervals, and the final step.
        The forces for each frame are the raw forces of all atoms before constraint application,
        and convergence ``fmax`` is computed using only atoms where the mobility mask is True.
        """

        if not isinstance(structure, AtomicStructure):
            raise TypeError("structure must be an ARCAS AtomicStructure")
        settings = self.config.relaxation
        selected_purpose = CalculationPurpose(purpose)
        selected_mobility = mobility or settings.default_mobility
        mask = resolve_mobility_mask(
            structure,
            selected_mobility,
            custom_mask=custom_mask,
        )
        if not np.any(mask):
            raise ValueError("relaxation requires at least one mobile atom")
        if run_number is not None and (
            not isinstance(run_number, int)
            or isinstance(run_number, bool)
            or run_number < 1
        ):
            raise ValueError("run_number must be a positive integer or None")

        atoms = structure.to_atoms()
        initial_cell = np.array(atoms.cell.array, copy=True)
        atoms.set_constraint(FixAtoms(mask=~mask))
        atoms.calc = self.backend.ase_calculator()
        frames: list[TrajectoryFrame] = []

        def capture(step: int) -> tuple[float, np.ndarray, float]:
            """Read the energy and raw forces from the current coordinates and add the frame if necessary."""

            raw_forces = np.asarray(
                atoms.get_forces(apply_constraint=False),
                dtype=float,
            )
            energy = float(atoms.get_potential_energy())
            if raw_forces.shape != (len(atoms), 3) or not np.isfinite(raw_forces).all():
                raise ValueError("relaxation calculator returned invalid raw forces")
            mobile_norms = np.linalg.norm(raw_forces[mask], axis=1)
            fmax = float(mobile_norms.max())
            if not np.isfinite(energy) or not np.isfinite(fmax):
                raise ValueError("relaxation calculator returned non-finite values")
            if not frames or frames[-1].step != step:
                frames.append(
                    TrajectoryFrame(
                        step=step,
                        energy_eV=energy,
                        positions_A=atoms.positions,
                        cell_A=atoms.cell.array,
                        forces_eV_A=raw_forces,
                    )
                )
            return energy, np.array(raw_forces, copy=True), fmax

        capture(0)
        optimizer = BFGS(
            atoms,
            logfile=None,
            maxstep=settings.maxstep_A,
            alpha=settings.alpha_eV_A2,
        )

        def observe() -> None:
            step = int(optimizer.nsteps)
            if step % settings.trajectory_interval == 0:
                capture(step)

        optimizer.attach(observe, interval=1)
        optimizer.run(fmax=settings.fmax_eV_A, steps=settings.max_steps)
        n_steps = int(optimizer.nsteps)
        final_energy, final_forces, final_fmax = capture(n_steps)
        converged = final_fmax <= settings.fmax_eV_A

        if not np.array_equal(atoms.cell.array, initial_cell):
            raise RuntimeError("fixed-cell relaxation changed the simulation cell")
        calculation_id, run_id = _identity(
            structure,
            task=CalculationTask.RELAXATION,
            case_id=case_id,
            method_id=self.method.method_id,
            protocol_id=settings.protocol_id,
            run_number=run_number,
        )
        return RelaxationResult(
            calculation_id=calculation_id,
            run_id=run_id,
            structure_id=structure.structure_id,
            purpose=selected_purpose,
            case_id=case_id,
            method_id=self.method.method_id,
            protocol_id=settings.protocol_id,
            status=RunStatus.SUCCESS if converged else RunStatus.UNCONVERGED,
            converged=converged,
            n_steps=n_steps,
            final_energy_eV=final_energy,
            final_fmax_eV_A=final_fmax,
            final_atoms=atoms,
            final_forces_eV_A=final_forces,
            mobility_mask=mask,
            trajectory=tuple(frames),
            method_registry_sha256=self.method_registry.source_sha256,
            model_artifact_id=self.backend.model_artifact_id,
            model_artifact_sha256=self.backend.model_artifact_sha256,
        )
