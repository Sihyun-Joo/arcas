"""Connects NEB calculation, analysis, storage, and plotting. Physical formulas and optimizer are
owned by the lower layer.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from ase import Atoms

from arcas.calculations.calculation_identifiers import (
    CalculationTask,
    make_calculation_id,
)
from arcas.calculations.execution import CalculationExecutor, resolve_mobility_mask
from arcas.calculations.neb.configuration import NEBConfig
from arcas.calculations.neb.results import NEBResult
from arcas.calculations.neb.validation import physics_signature, prepare_neb_inputs
from arcas.config.provenance import describe_environment
from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary, analyze_reaction_path
from arcas.storage.calculation_repository import CalculationRunRepository
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.neb_repository import NEBRunRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.reaction_path_report import check_plot, export_report, plot_diagram


@dataclass(frozen=True, slots=True)
class NEBRunResult:
    """Numerical results, analysis, and output location are returned together, with output failure
    separated from convergence.
    """

    numerical_result: NEBResult
    summary: ReactionPathSummary | None
    run_id: str
    run_directory: Path
    output_paths: Mapping[str, Path]
    output_errors: tuple[str, ...] = ()
    attempts: tuple[Mapping[str, Any], ...] = ()
    retry_state_path: Path | None = None

    @property
    def converged(self) -> bool:
        """Converge the NEB numerical convergence independently of figure generation."""
        return self.numerical_result.converged


def _plain(value):
    """Convert numpy types to safe JSON/YAML values without performing physical arithmetic."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(_plain(value), sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _input_identity(atoms: Atoms) -> str:
    # Preserves only the constraints previously excluded from the existing fingerprint.
    return _digest(
        {
            "atoms": atoms_fingerprint(atoms),
            "constraints": [c.todict() for c in atoms.constraints],
        }
    )


def _normalize(value) -> AtomicStructure:
    if isinstance(value, AtomicStructure):
        return AtomicStructure(
            value.to_atoms(), structure_id=value.structure_id, metadata=value.metadata
        )
    if isinstance(value, Atoms):
        return AtomicStructure(value)
    raise TypeError("NEB input must be ase.Atoms or AtomicStructure")


def _source_run(path) -> Path:
    source = Path(path).expanduser().resolve()
    start = source if source.is_dir() else source.parent
    for candidate in (start, *start.parents):
        if (candidate / "input_manifest.yaml").is_file():
            return candidate
    raise ValueError("resume_from must belong to a committed NEB run")


#: Deployment name that records version in NEB execution logs. A calculator (SevenNet·D3) and
#: numerical library.
_NEB_ENVIRONMENT_PACKAGES = ("ase", "sevenn", "torch", "torch-dftd", "numpy")


def _environment() -> dict[str, Any]:
    """Record the NEB execution package and source identity in a common origin function.

    The recording method shares the ``plots`` name and is defined in one place via
    :func:`arcas.config.provenance.describe_environment`. This name is retained as it
    corresponds to the monkeypatching point of existing tests, thus using a minimal wrapper.
    """
    return describe_environment(_NEB_ENVIRONMENT_PACKAGES)


def _plot_preflight(config: ReactionPathConfig) -> None:
    """Return a compatible wrapper wherein testing is performed in a single common report."""
    check_plot(config)


def _summarize(numerical: NEBResult, config: ReactionPathConfig):
    snapshot = numerical.final_snapshot
    if snapshot is None or snapshot.energies_eV is None:
        return None
    return analyze_reaction_path(
        snapshot.energies_eV,
        snapshot.positions_A,
        cell_A=snapshot.cell_A,
        pbc=snapshot.pbc,
        mobility_mask=snapshot.mobility_mask,
        config=config,
    )


def _result_record(numerical, summary, *, run_id, calculation_id, parent_run, metadata):
    record = _plain(numerical.metadata_dict())
    observed = None if summary is None else summary.to_dict()
    nominal = (
        observed
        if numerical.execution_status == "completed"
        and numerical.converged
        and numerical.endpoint_status == "checked_converged"
        else None
    )
    record.update(
        run_id=run_id,
        calculation_id=calculation_id,
        parent_run=parent_run,
        observed=observed,
        nominal=nominal,
        validated=None,
        reaction_identity_status="not_checked",
        saddle_validation_status="not_checked",
        reaction_metadata=_plain(metadata or {}),
    )
    return record


def _render_and_export(repository, run_dir, result_document, config):
    """Read stored values and generate a CSV file and two plots. Do not receive a model object."""
    paths = {}
    errors = (
        ["analysis: " + result_document["result"]["analysis_error"]]
        if result_document["result"].get("analysis_error")
        else []
    )
    try:
        paths.update(repository.export_trajectories(run_dir))
    except Exception as exc:
        errors.append("trajectory export: " + type(exc).__name__ + ": " + str(exc))
    summary = result_document.get("summary")
    result = result_document["result"]
    try:
        history = []
        if config.plot_enabled:
            # Instead of reporting large coordinate histories, only pass backend-agnostic scalar
            # values as reports.
            for snapshot in repository.iter_snapshots(run_dir):
                if snapshot.stage_type != "idpp" and snapshot.residual_eV_A is not None:
                    history.append(
                        {
                            "stage_id": snapshot.stage_id,
                            "step": snapshot.stage_step,
                            "residual": snapshot.residual_eV_A,
                        }
                    )
        thresholds = {}
        if history:
            manifest = repository.read_input_manifest(run_dir)
            thresholds = {
                stage["stage_id"]: stage["fmax_eV_A"]
                for stage in manifest["neb_config"]["stages"]
            }
        paths.update(
            export_report(
                summary,
                history,
                output_directory=run_dir,
                config=config,
                status=result["numerical_status"],
                thresholds=thresholds,
            )
        )
    except Exception as exc:
        errors.append("report: " + type(exc).__name__ + ": " + str(exc))
    repository.write_output_status(
        run_dir,
        {
            "status": "failed" if errors else "completed",
            "paths": {key: str(value) for key, value in paths.items()},
            "errors": errors,
            "plot_requested": config.plot_enabled,
            "unavailable_reason": (
                None if summary is not None else "No finite physical band"
            ),
        },
    )
    return paths, tuple(errors)


def regenerate_neb_outputs(run_directory, *, analysis_config=None):
    """Recreate traj/CSV/PNG/SVG files from committed results without opening the model.

    Parameters
    ----------
    run_directory: Path to existing NEB run directory. analysis_config: If omitted, the original
    analysis/plot configuration settings are restored.
    Returns
    -------
    Tuple of generated path mapping and output error; the original numerical summary is not
    modified.
    """
    from arcas.config.loader import load_yaml_mapping

    directory = _source_run(run_directory)
    repository = NEBRunRepository(directory.parent.parent)
    manifest = repository.read_input_manifest(directory)
    config = analysis_config or ReactionPathConfig.from_dict(
        manifest["analysis_config"]
    )
    _plot_preflight(config)
    document = load_yaml_mapping(directory / "result.yaml")
    with repository.calculation_lock(manifest["calculation_id"]):
        return _render_and_export(repository, directory, document, config)


def _run_neb_once(
    initial,
    final,
    *,
    executor: CalculationExecutor,
    neb_config: NEBConfig,
    analysis_config: ReactionPathConfig,
    output_dir,
    case_id: str,
    mobility: str,
    custom_mask=None,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images=None,
    endpoint_policy="require_converged",
    resume_from=None,
    restart_mode="continue",
    reaction_metadata=None,
    resume_evaluation_energy_tolerance_eV=None,
    resume_evaluation_force_tolerance_eV_A=None,
    _on_prepared=None,
) -> NEBRunResult:
    """Save and return the NEB execution for atomic conservation IS/FS, along with the state and plot.

    Behavior
    --------
    The numerical engine receives only atoms and E/F evaluations. This function only manages the
    original/processed inputs, checkpoint history, observed/nominal distinctions, and derived
    outputs. The default policy is force verification, with endpoint softening explicitly
    specified only in the relax policy.

    Notes
    -----
    continue reuses the original prepared endpoints/seed with identical physical signatures;
    warm_start uses only the checkpoint coordinates with a new seed to initialize the optimizer,
    and unresolved or failed bands are preserved as diagnostics without setting barriers to
    zero.

    Parameters
    ----------
    Atomic input and existing executor, numerical/analytical config, case, storage, movement,
    mapping, seed, and restart settings. resume_evaluation_* specifies the tolerance for
    continuing and re-evaluating bands during restart; if None, it uses the neb_config value.
    _on_prepared is an internal callback that notifies the run location after actual input
    storage is complete.

    Returns
    -------
    Numerical summary, actual run, and output location of NEBRunResult with associated error
    outputs.

    Raises
    ------
    Initial type, policy, or reentry contract violations raise exceptions. Preparation or
    computation errors are stored as failures when possible and returned. I/O or integrity
    errors that cannot store failure records may be propagated.
    """
    if not isinstance(executor, CalculationExecutor):
        raise TypeError("executor must be CalculationExecutor")
    if not isinstance(neb_config, NEBConfig) or not isinstance(
        analysis_config, ReactionPathConfig
    ):
        raise TypeError("NEB and analysis configurations must be typed configs")
    if endpoint_policy not in {"require_converged", "relax"}:
        raise ValueError("unsupported endpoint_policy")
    if restart_mode not in {"continue", "warm_start"}:
        raise ValueError("restart_mode must be continue or warm_start")
    if resume_from is None and restart_mode != "continue":
        raise ValueError("warm_start requires resume_from")
    _plot_preflight(analysis_config)
    started_at = datetime.now(timezone.utc).isoformat()
    environment = _environment()
    original_i, original_f = _normalize(initial), _normalize(final)
    original_context = {
        "initial": {
            "structure_id": original_i.structure_id,
            "metadata": _plain(original_i.metadata),
        },
        "final": {
            "structure_id": original_f.structure_id,
            "metadata": _plain(original_f.metadata),
        },
    }
    mask = resolve_mobility_mask(original_i, mobility, custom_mask=custom_mask)
    provenance = executor.neb_provenance()
    repository = NEBRunRepository(output_dir)
    original_id = repository.allocate_input_id(
        original_i.to_atoms(), original_i.structure_id
    )
    original_i = AtomicStructure(
        original_i.to_atoms(), structure_id=original_id, metadata=original_i.metadata
    )
    original_digests = [
        _input_identity(original_i.to_atoms()),
        _input_identity(original_f.to_atoms()),
    ]
    request = {
        "original_digests": original_digests,
        "original_context": original_context,
        "mobility_mask": mask.tolist(),
        "atom_mapping": _plain(atom_mapping),
        "final_image_shifts": _plain(final_image_shifts),
        "seed_digests": (
            None
            if initial_images is None
            else [_input_identity(a) for a in initial_images]
        ),
        "endpoint_policy": endpoint_policy,
    }
    prepared_i, prepared_f = original_i, original_f
    seed = initial_images
    effective_mapping, effective_shifts = atom_mapping, final_image_shifts
    source_manifest = None
    parent_run = None
    checkpoint = None
    preparation_error = None
    preparation_phase = "input_validation"
    preparation_endpoint_status = "not_evaluated"
    endpoint_runs = []
    request_id = make_calculation_id(
        original_id,
        CalculationTask.NUDGED_ELASTIC_BAND,
        case_id,
        executor.method.method_id,
        neb_config.protocol_id,
    )
    # Does not simultaneously execute the same request during input preparation.
    with ExitStack() as locks:
        locks.enter_context(repository.calculation_lock(request_id))
        if resume_from is not None:
            source_path = _source_run(resume_from)
            source_repo = NEBRunRepository(source_path.parent.parent)
            source_manifest = source_repo.read_input_manifest(source_path)
            saved = source_repo.read_inputs(source_path)
            parent_run = str(source_path)
            checkpoint = source_repo.read_checkpoint(resume_from)
            if restart_mode == "continue":
                if (
                    environment["arcas_source_sha256"]
                    != source_manifest["environment"]["arcas_source_sha256"]
                ):
                    raise ValueError(
                        "continue requires unchanged ARCAS source; use a new warm_start run after code changes"
                    )
                if request != source_manifest["request"]:
                    raise ValueError(
                        "continue requires unchanged original input/mapping/mobility/seed policy"
                    )
                prepared_i = AtomicStructure(
                    saved["prepared_initial"],
                    structure_id=source_manifest["prepared_initial_id"],
                    metadata=source_manifest["prepared_context"]["initial"],
                )
                prepared_f = AtomicStructure(
                    saved["prepared_final"],
                    metadata=source_manifest["prepared_context"]["final"],
                )
                seed = saved["initial_images"]
                effective_mapping = source_manifest["effective_mapping"]
                effective_shifts = source_manifest["effective_shifts"]
                endpoint_runs = source_manifest.get("endpoint_runs", [])
            else:
                if initial_images is not None:
                    raise ValueError(
                        "warm_start already supplies a seed; omit initial_images"
                    )
                source_images, _ = prepare_neb_inputs(
                    saved["prepared_initial"],
                    saved["prepared_final"],
                    config=neb_config,
                    mobility_mask=mask,
                    atom_mapping=source_manifest["effective_mapping"],
                    final_image_shifts=source_manifest["effective_shifts"],
                    initial_images=saved["initial_images"],
                )
                if len(source_images) != len(checkpoint.band_positions_A):
                    raise ValueError(
                        "warm_start image count mismatch; provide an explicit resampled seed"
                    )
                for image, positions in zip(
                    source_images, checkpoint.band_positions_A, strict=True
                ):
                    image.positions[:] = positions
                seed = source_images
                checkpoint = None
                if endpoint_policy == "relax":
                    raise ValueError(
                        "warm_start requires checked endpoints; relax them separately first"
                    )
        elif endpoint_policy == "relax":
            try:
                canonical, _ = prepare_neb_inputs(
                    original_i.to_atoms(),
                    original_f.to_atoms(),
                    config=neb_config,
                    mobility_mask=mask,
                    atom_mapping=atom_mapping,
                    final_image_shifts=final_image_shifts,
                    initial_images=initial_images,
                )
                if executor.config.relaxation.fmax_eV_A > neb_config.endpoint_fmax_eV_A:
                    raise ValueError(
                        "relaxation fmax is looser than NEB endpoint criterion"
                    )
                preparation_phase = "endpoint_relaxation"
                relaxed = []
                for label, atoms in (("is", canonical[0]), ("fs", canonical[-1])):
                    result = _relax_endpoint(
                        repository, executor, atoms, mask, case_id, label
                    )
                    endpoint_runs.append(result.run_id)
                    if not result.converged:
                        preparation_endpoint_status = "unconverged"
                        raise ValueError(
                            "explicit "
                            + label
                            + " endpoint relaxation did not converge"
                        )
                    relaxed.append(result.final_atoms)
                prepared_id = repository.allocate_input_id(relaxed[0])
                prepared_i = AtomicStructure(
                    relaxed[0],
                    structure_id=prepared_id,
                    metadata={
                        "original": original_context["initial"],
                        "endpoint_run": endpoint_runs[0],
                    },
                )
                prepared_f = AtomicStructure(
                    relaxed[1],
                    metadata={
                        "original": original_context["final"],
                        "endpoint_run": endpoint_runs[1],
                    },
                )
                preparation_phase = "input_validation"
                effective_mapping = effective_shifts = None
                # If a explicit seed is provided, re-checks whether it matches the new endpoint.
                # Does not make silent modifications.
                seed = initial_images
            except Exception as exc:
                preparation_error = exc

        calculation_id = make_calculation_id(
            prepared_i.structure_id or original_id,
            CalculationTask.NUDGED_ELASTIC_BAND,
            case_id,
            executor.method.method_id,
            neb_config.protocol_id,
        )
        if calculation_id != request_id:
            locks.enter_context(repository.calculation_lock(calculation_id))
        try:
            if preparation_error is not None:
                raise preparation_error
            pristine_images, input_metadata = prepare_neb_inputs(
                prepared_i.to_atoms(),
                prepared_f.to_atoms(),
                config=neb_config,
                mobility_mask=mask,
                atom_mapping=effective_mapping,
                final_image_shifts=effective_shifts,
                initial_images=seed,
            )
            signature = physics_signature(
                pristine_images,
                config=neb_config,
                mobility_mask=mask,
                provenance=provenance,
                input_metadata=input_metadata,
            )
        except Exception as exc:
            preparation_error = exc
            input_metadata = {}
            signature = _digest(
                {
                    "invalid_request": request,
                    "config": neb_config.to_dict(),
                    "physics": provenance["physics"],
                }
            )
        if checkpoint is not None:
            if (
                signature != checkpoint.physics_signature
                or signature != source_manifest["physics_signature"]
            ):
                raise ValueError(
                    "continue physics/config signature differs from checkpoint"
                )
            if calculation_id != source_manifest["calculation_id"]:
                raise ValueError("continue must preserve calculation identity")
        number, run_dir = repository.allocate_run(
            calculation_id, physics_signature=signature
        )
        # The API does not accept files. It preserves the input file as provided without
        # attempting to infer the original path.
        paths = {
            "input_mode": "memory",
            "source_inputs": {"initial": None, "final": None},
            "source_reason": "run_neb receives in-memory Atoms or AtomicStructure",
            "saved_inputs": {
                "structures": str(run_dir / "inputs" / "structures.json"),
                "manifest": str(run_dir / "inputs" / "manifest.yaml"),
            },
            "outputs": {
                "run_directory": str(run_dir),
                "result": str(run_dir / "result.yaml"),
                "output_status": str(run_dir / "output_status.yaml"),
            },
        }
        manifest = {
            "schema_version": 1,
            "run_id": run_dir.name,
            "calculation_id": calculation_id,
            "physics_signature": signature,
            "request": request,
            "prepared_initial_id": prepared_i.structure_id or original_id,
            "prepared_context": {
                "initial": _plain(prepared_i.metadata),
                "final": _plain(prepared_f.metadata),
            },
            "effective_mapping": _plain(effective_mapping),
            "effective_shifts": _plain(effective_shifts),
            "neb_config": _plain(neb_config.to_dict()),
            "analysis_config": analysis_config.to_dict(),
            "provenance": _plain(provenance),
            "environment": environment,
            "started_at_utc": started_at,
            "input_metadata": input_metadata,
            "endpoint_runs": endpoint_runs,
            "paths": paths,
            "parent_run": parent_run,
            "restart_mode": restart_mode if parent_run else None,
        }
        repository.write_input_manifest(run_dir, manifest)
        repository.write_inputs(
            run_dir,
            original_initial=original_i.to_atoms(),
            original_final=original_f.to_atoms(),
            prepared_initial=prepared_i.to_atoms(),
            prepared_final=prepared_f.to_atoms(),
            initial_images=seed,
        )
        if _on_prepared is not None:
            _on_prepared(run_dir)
        if preparation_error is not None:
            numerical = NEBResult(
                execution_status="failed",
                numerical_status=(
                    "invalid_input"
                    if preparation_phase == "input_validation"
                    and isinstance(preparation_error, (ValueError, TypeError))
                    else "not_evaluated"
                ),
                endpoint_status=preparation_endpoint_status,
                termination_reason=type(preparation_error).__name__
                + ": "
                + str(preparation_error),
                failure_stage=preparation_phase,
                provenance=provenance,
            )
        else:
            try:
                numerical = executor.neb(
                    prepared_i,
                    prepared_f,
                    neb_config=neb_config,
                    mobility=mobility,
                    custom_mask=custom_mask,
                    case_id=case_id,
                    atom_mapping=effective_mapping,
                    final_image_shifts=effective_shifts,
                    initial_images=seed,
                    run_number=number,
                    resume_state=checkpoint,
                    snapshot_callback=lambda snapshot: repository.write_snapshot(
                        run_dir, snapshot
                    ),
                    resume_evaluation_energy_tolerance_eV=resume_evaluation_energy_tolerance_eV,
                    resume_evaluation_force_tolerance_eV_A=resume_evaluation_force_tolerance_eV_A,
                )
            except Exception as exc:
                numerical = NEBResult(
                    execution_status="failed",
                    numerical_status="not_evaluated",
                    termination_reason=type(exc).__name__ + ": " + str(exc),
                    failure_stage="execution_or_storage",
                    provenance=provenance,
                )
        analysis_error = None
        try:
            summary = _summarize(numerical, analysis_config)
        except Exception as exc:
            summary = None
            analysis_error = type(exc).__name__ + ": " + str(exc)
        record = _result_record(
            numerical,
            summary,
            run_id=run_dir.name,
            calculation_id=calculation_id,
            parent_run=parent_run,
            metadata=reaction_metadata,
        )
        record["environment"] = environment
        record["paths"] = paths
        record["started_at_utc"] = started_at
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if analysis_error is not None:
            record["analysis_error"] = analysis_error
        if checkpoint is not None:
            record["parent_steps"] = checkpoint.global_step
            record["current_run_steps"] = max(
                0, numerical.total_steps - checkpoint.global_step
            )
        repository.write_result(
            run_dir, record, None if summary is None else summary.to_dict()
        )
        document = {
            "result": record,
            "summary": None if summary is None else summary.to_dict(),
        }
        outputs, output_errors = _render_and_export(
            repository, run_dir, document, analysis_config
        )
        outputs["result"] = run_dir / "result.yaml"
        return NEBRunResult(
            numerical, summary, run_dir.name, run_dir, outputs, output_errors
        )


def plot_reaction_energy_diagram(
    state_energies_eV,
    transition_state_energies_eV,
    *,
    state_labels,
    output_prefix,
    config: ReactionPathConfig,
    title="Reaction energy diagram",
    energy_label="Relative energy (eV)",
) -> dict[str, Path]:
    """Defer to the existing call path and delegate the implementation of the common neutral diagram."""
    return plot_diagram(
        state_energies_eV,
        transition_state_energies_eV,
        state_labels=state_labels,
        output_prefix=output_prefix,
        config=config,
        title=title,
        energy_label=energy_label,
    )


def _relax_endpoint(repository, executor, atoms, mask, case_id, label):
    """Reuse relaxation and storage from existing endpoints across workflows. Input: repository,
    executor, endpoint atoms, move mask, case_id, and is/fs label. Function: Performs relaxation
    using the same calculation ID, lock, and executor.relaxation, then records the result in the
    existing repository. Returns: RelaxationResult. Errors: Propagates calculation, storage, and
    lock errors. Note: Retry budget and geometry changes are managed by the caller.
    """
    structure = AtomicStructure(atoms, structure_id=repository.allocate_input_id(atoms))
    endpoint_calc = make_calculation_id(
        structure.structure_id,
        CalculationTask.RELAXATION,
        case_id + "-" + label,
        executor.method.method_id,
        executor.config.relaxation.protocol_id,
    )
    with repository.calculation_lock(endpoint_calc):
        number, _ = repository.allocate_run(
            endpoint_calc,
            physics_signature=_digest(
                {
                    "input": _input_identity(atoms),
                    "physics": executor.neb_provenance()["physics"],
                    "config": executor.config.to_dict()["relaxation"],
                }
            ),
        )
        result = executor.relaxation(
            structure,
            purpose="reaction_path",
            mobility="custom",
            custom_mask=mask,
            case_id=case_id + "-" + label,
            run_number=number,
        )
        endpoint_repository = CalculationRunRepository(
            repository.root / "endpoint_runs", create=True
        )
        endpoint_repository.write_batch(
            result.run_id, [result], method=executor.method, config=executor.config
        )
    return result


def _retry_record(result):
    """Restore the selection result as a reference without reevaluation. Input: actual band or
    endpoint-only failure NEBRunResult. Function: connects run location, numerical metadata,
    summary, and outputs to the actual result file SHA. Return: a JSON/YAML-storable dictionary.
    Error: propagates I/O error if unable to read the existing result file. Note: synthetic
    endpoints have result_sha256=None and are not actual bands.
    """
    from arcas.config.checksums import file_sha256

    path = result.run_directory / "result.yaml"
    return _plain(
        {
            "run_id": result.run_id,
            "run_directory": result.run_directory,
            "numerical": result.numerical_result.metadata_dict(),
            "summary": None if result.summary is None else result.summary.to_dict(),
            "output_paths": result.output_paths,
            "output_errors": result.output_errors,
            "result_sha256": file_sha256(path) if path.is_file() else None,
        }
    )


def _retry_restore(record, repository):
    """Restore selected results only from actual stored results verified within the same run.

    Parameters
    ----------
    record: References to results committed to a journal and numerical metadata. repository: The
    NEBRunRepository owning the given retry and band.

    Behavior
    --------
    Actual bands cross-verify boundaries, hashing, run identity, and metadata in the storage
    hierarchy; endpoints that fail are verified separately using a synthetic journal identity.

    Returns
    -------
    NEBRunResult containing snapshot, summary, and output paths. Does not perform model
    evaluation.

    Raises
    ------
    Other runs, repositories, damaged references, and invalid synthetic results are rejected
    with a ValueError.

    Notes
    -----
    Even if the SHA matches, the journal's independent numerical values take precedence over the
    actual results.
    """
    from arcas.calculations.neb.execution import _final_atoms

    directory = Path(record["run_directory"]).expanduser().resolve()
    document = None
    if record.get("result_sha256") is not None:
        document = repository._retry_result(record)
        data = {key: document["result"][key] for key in NEBResult().metadata_dict()}
        summary = document["summary"]
    else:
        identity = record["run_id"]
        if not isinstance(identity, str) or not identity.startswith("retry:"):
            raise ValueError("synthetic retry result requires a retry case identity")
        if directory != repository._retry_directory(identity.removeprefix("retry:")):
            raise ValueError("synthetic retry result belongs to another journal")
        if (
            record["summary"] is not None
            or Path(record["output_paths"].get("retry_state", "")).resolve()
            != directory / "latest.yaml"
        ):
            raise ValueError(
                "synthetic retry result has inconsistent output references"
            )
        data = dict(record["numerical"])
        summary = None
    data["stage_results"] = tuple(data["stage_results"])
    last = None
    images = ()
    checkpoint = None
    if document is not None:
        for snapshot in repository.iter_snapshots(directory):
            last = snapshot
        if last is not None:
            prepared = repository.read_inputs(directory)["prepared_initial"]
            images = _final_atoms(last, [prepared.copy() for _ in last.positions_A])
        if any((directory / "checkpoints").iterdir()):
            checkpoint = repository.read_checkpoint(directory)
    numerical = NEBResult(
        **data, final_snapshot=last, final_images=images, checkpoint=checkpoint
    )
    if summary is not None:
        summary = ReactionPathSummary(
            **{
                key: tuple(value) if isinstance(value, list) else value
                for key, value in summary.items()
            }
        )
    return NEBRunResult(
        numerical,
        summary,
        record["run_id"],
        directory,
        {key: Path(value) for key, value in record["output_paths"].items()},
        tuple(record["output_errors"]),
    )


def _builder_identity(builder):
    """Record generator identity including hidden mutable state is not guaranteed. Input: either a
    function or callable build_is/build_fs, or None. Function: reads module-qualified name,
    bytecode SHA. Returns: a dictionary of generator identity or None. Error: propagates
    introspection errors to caller. Note: does not automatically freeze closure, object state,
    or default arguments. Use deterministic generators and record seed and generation settings
    in reaction_metadata.
    """
    import inspect
    import marshal

    if builder is None:
        return None
    target = builder if inspect.isfunction(builder) else builder.__call__
    code = getattr(target, "__code__", None)
    return {
        "module": getattr(target, "__module__", None),
        "name": getattr(target, "__qualname__", type(builder).__qualname__),
        "code_sha256": None
        if code is None
        else hashlib.sha256(marshal.dumps(code)).hexdigest(),
    }


def _run_neb_retries(initial, final, *, settings, build_is, build_fs, options):
    """Tune the FS iteration with preserved IS and IS·FS redesign using a saveable state machine.

    Parameters
    ----------
    initial/final refers to the original starting and ending configurations, settings specifies
    the number of times additional structures are excluded at the beginning, build_is/build_fs
    are the crystal structure generators, and options contain numerical, analysis, storage,
    movement, endpoint, and restart settings for run_neb.

    Behavior
    --------
    If final convergence is not achieved, adjust FS; if FS budget is exhausted or IS does not
    converge, proceed to the outer loop. Terminate upon first success without searching for the
    lowest barrier. raw_* refers to candidates before normalization, initial/final refer to
    candidates after normalization, prepared_* refers to structures passing endpoint checks,
    previous_* refers to preserved input passed to the next generator. pending_endpoint is an
    ambiguous budget consumption in a relaxation without checkpoint, pending_band is the actual
    run to be resumed. Before external calculations, commit pending and finalize the completion
    rationale and cursor to prevent overwriting previous attempts or budgets upon interruption.

    Returns
    -------
    Connects attempts and retry_state_path to the NEBRunResult of the first success or last
    failure. If band initialization fails, run_directory points to the retry journal instead of
    the actual band.

    Raises
    ------
    Initial setup, generators, input, and restart contract violations, as well as unclear
    endpoint remaining budget, raise exceptions. During iteration, errors are logged as failures
    whenever possible and geometry search is terminated.

    Notes
    -----
    Does not hide technical errors with retry convergence; reinitializes the same band with only
    remaining step budget, and restores completed or exhausted journal without a model. A
    failure to save failure records raises an exception.
    """
    from arcas.calculations.neb.validation import (
        _endpoint_fmax,
        _validate_retry_candidate,
    )

    executor, neb = options["executor"], options["neb_config"]
    if not isinstance(executor, CalculationExecutor) or not isinstance(neb, NEBConfig):
        raise TypeError("executor and neb_config must be typed ARCAS objects")
    if not isinstance(options["analysis_config"], ReactionPathConfig):
        raise TypeError("analysis_config must be ReactionPathConfig")
    if options["endpoint_policy"] not in {"require_converged", "relax"}:
        raise ValueError("unsupported endpoint_policy")
    if options["restart_mode"] != "continue":
        raise ValueError(
            "geometry retry resume uses continue; warm_start is a separate single run"
        )
    if settings["is_fs_retries"] and not callable(build_is):
        raise ValueError("is_fs_retries requires callable build_is")
    if (settings["is_fs_retries"] or settings["fs_retries"]) and not callable(build_fs):
        raise ValueError("geometry retries require callable build_fs")
    if (
        options["endpoint_policy"] == "relax"
        and executor.config.relaxation.fmax_eV_A > neb.endpoint_fmax_eV_A
    ):
        raise ValueError("relaxation fmax is looser than NEB endpoint criterion")
    _plot_preflight(options["analysis_config"])
    original_i, original_f = _normalize(initial), _normalize(final)
    mask = resolve_mobility_mask(
        original_i, options["mobility"], custom_mask=options["custom_mask"]
    )
    canonical, input_normalization = prepare_neb_inputs(
        original_i.to_atoms(),
        original_f.to_atoms(),
        config=neb,
        mobility_mask=mask,
        atom_mapping=options["atom_mapping"],
        final_image_shifts=options["final_image_shifts"],
        initial_images=options["initial_images"],
    )
    baseline = canonical[0]
    case = options["case_id"]
    make_calculation_id(
        "unregistered",
        CalculationTask.NUDGED_ELASTIC_BAND,
        case,
        executor.method.method_id,
        neb.protocol_id,
    )
    repository = NEBRunRepository(options["output_dir"])
    directory = repository._retry_directory(case)
    latest = directory / "latest.yaml"
    environment = _environment()
    request = _plain(
        {
            "initial": _input_identity(original_i.to_atoms()),
            "final": _input_identity(original_f.to_atoms()),
            "settings": dict(settings),
            "neb": neb.to_dict(),
            "analysis": options["analysis_config"].to_dict(),
            "executor": executor.neb_provenance(),
            "environment": {
                key: value for key, value in environment.items() if key != "git"
            },
            "mobility_mask": mask,
            "atom_mapping": options["atom_mapping"],
            "final_image_shifts": options["final_image_shifts"],
            "seed": None
            if options["initial_images"] is None
            else [_input_identity(a) for a in options["initial_images"]],
            "endpoint_policy": options["endpoint_policy"],
            "reaction_metadata": options["reaction_metadata"],
            "builders": [_builder_identity(build_is), _builder_identity(build_fs)],
        }
    )
    resume = options["resume_from"]
    with repository.calculation_lock("retry:" + case):
        state = repository.read_retry_state(case)
        if state is None:
            if resume is not None:
                raise ValueError("retry resume has no committed journal")
            state = {
                "request": request,
                "status": "running",
                "is_fs_attempt": 0,
                "fs_attempt": 0,
                "initial": repository.write_retry_structure(case, canonical[0]),
                "final": repository.write_retry_structure(case, canonical[-1]),
                "prepared_initial": None,
                "prepared_final": None,
                "initial_metadata": _plain(original_i.metadata),
                "final_metadata": _plain(original_f.metadata),
                "original_initial": repository.write_retry_structure(
                    case, original_i.to_atoms()
                ),
                "original_final": repository.write_retry_structure(
                    case, original_f.to_atoms()
                ),
                "raw_initial": repository.write_retry_structure(
                    case, original_i.to_atoms()
                ),
                "raw_final": repository.write_retry_structure(
                    case, original_f.to_atoms()
                ),
                "input_normalization": _plain(input_normalization),
                "initial_normalization": None,
                "final_normalization": None,
                "previous_initial": repository.write_retry_structure(
                    case, canonical[0]
                ),
                "previous_final": repository.write_retry_structure(case, canonical[-1]),
                "seen_initial": [_input_identity(canonical[0])],
                "seen_pairs": [],
                "attempts": [],
                "pending_endpoint": None,
                "pending_band": None,
                "last_result": None,
            }
            state["environment"] = environment
            state["paths"] = {
                "input_mode": "memory",
                "source_inputs": {"initial": None, "final": None},
                "source_reason": "run_neb receives in-memory Atoms or AtomicStructure",
                "saved_inputs": {
                    key: str(directory / state[key]["path"])
                    for key in ("original_initial", "original_final")
                },
                "outputs": {
                    "retry_directory": str(directory),
                    "retry_state": str(latest),
                },
            }
            repository.write_retry_state(case, state)
        else:
            if resume is None:
                raise ValueError(
                    "retry journal already exists; supply resume_from=retry_state_path"
                )
            if Path(resume).expanduser().resolve() not in {directory, latest}:
                raise ValueError(
                    "retry resume must use its journal directory or latest.yaml"
                )
            if state["request"] != request:
                raise ValueError(
                    "retry request/config/source differs from committed journal"
                )

        def save():
            """Commit the current retry state as an immutable generation. Input: the state and case of the
            closure. Function: records the current cursor and reference in the shared
            repository. Return: none. Error: propagates storage or integrity errors. Note: does
            not reevaluate coordinates or physical validity.
            """
            repository.write_retry_state(case, state)

        def finish(result, status):
            """Commit the selection result and termination status. Input: result and termination status.
            Function: Store the latest result reference and link common attempts. Return:
            NEBRunResult with added retry information. Error: Propagate reference or status
            storage errors. Note: Does not evaluate additional geometries.
            """
            state["status"] = status
            state["last_result"] = _retry_record(result)
            save()
            return replace(
                result, attempts=tuple(state["attempts"]), retry_state_path=latest
            )

        def failure(stage, reason, *, numerical="unconverged", endpoint="unconverged"):
            """Represent independently the endpoint with no band and technical failure. Input: failure stage,
            reason, and numerical/endpoint state. Function: constructs a synthetic result with a
            journal source. Return: NEBRunResult with summary=None. Error: propagates value
            construction error. Note: run_directory refers to retry journal, not band.
            """
            return NEBRunResult(
                NEBResult(
                    execution_status="completed"
                    if numerical == "unconverged"
                    else "failed",
                    numerical_status=numerical,
                    endpoint_status=endpoint,
                    failure_stage=stage,
                    termination_reason=reason,
                    provenance={
                        **state["request"]["executor"],
                        "environment": state["environment"],
                        "paths": state["paths"],
                        "neb_config": neb.to_dict(),
                        "retry_config": dict(settings),
                    },
                ),
                None,
                "retry:" + case,
                directory,
                {"retry_state": latest},
            )

        def record(result, status, **extra):
            """Append the current state and original/ready structure basis. Input: result, iteration status,
            additional failure rationale. Function: updates attempts and last_result. Return:
            none. Error: propagates reference serialization/read errors. Note: commit is
            finalized by finish/advance.
            """
            state["attempts"].append(
                {
                    "is_fs_attempt": state["is_fs_attempt"],
                    "fs_attempt": state["fs_attempt"],
                    "status": status,
                    "run_directory": str(result.run_directory),
                    "termination_reason": result.numerical_result.termination_reason,
                    "initial": state["prepared_initial"] or state["initial"],
                    "final": state["prepared_final"] or state["final"],
                    "initial_metadata": state.get("initial_metadata"),
                    "final_metadata": state.get("final_metadata"),
                    "raw_initial": state.get("raw_initial"),
                    "raw_final": state.get("raw_final"),
                    "initial_normalization": state.get("initial_normalization"),
                    "final_normalization": state.get("final_normalization"),
                    **extra,
                }
            )
            state["last_result"] = _retry_record(result)

        def advance(*, outer=False):
            """Preserve consumed failures and advance to the next FS or IS·FS iteration. If outer=True, skip
            the remaining FS of the current IS. Function: preserve the previous input,
            initialize pending candidates, then commit the cursor. Return: nothing. Error:
            propagate state save error. Note: within inner loops, preserve passed IS and do not
            reset the budget.
            """
            state["previous_initial"] = (
                state["prepared_initial"]
                or state["initial"]
                or state["previous_initial"]
            )
            state["previous_final"] = (
                state["prepared_final"] or state["final"] or state["previous_final"]
            )
            state["prepared_final"] = state["final"] = None
            state["final_metadata"] = None
            state["raw_final"] = state["final_normalization"] = None
            state["pending_endpoint"] = state["pending_band"] = None
            if outer or state["fs_attempt"] >= settings["fs_retries"]:
                state["is_fs_attempt"] += 1
                state["fs_attempt"] = 0
                state["initial"] = state["prepared_initial"] = None
                state["initial_metadata"] = None
                state["raw_initial"] = state["initial_normalization"] = None
            else:
                state["fs_attempt"] += 1
            save()

        def prepare(atoms, label, attempt_case):
            # Leave the state just before endpoint calculation, so that a checkpoint-free BFGS
            # termination is not hidden behind a new budget.
            """Prepare the structure and convergence justification based on endpoint policy. Input: normalized
            atoms, is/fs label, case identity. Function: first commit pending changes, then call
            the existing relaxation or raw atom force inspection. Output: prepared atoms,
            validity boolean, actual force/step/run justification. Error: propagate computation
            and storage errors. Note: automatic reexecution is not performed if the consumption
            budget of interrupted BFGS is unclear.
            """
            state["pending_endpoint"] = label
            save()
            if options["endpoint_policy"] == "relax":
                result = _relax_endpoint(
                    repository, executor, atoms, mask, attempt_case, label
                )
                prepared = result.final_atoms
                valid = (
                    result.converged
                    and result.final_fmax_eV_A <= neb.endpoint_fmax_eV_A
                )
                proof = {
                    "endpoint_run_id": result.run_id,
                    "steps": result.n_steps,
                    "fmax_eV_A": result.final_fmax_eV_A,
                }
            else:
                value = executor.single_point_with_forces(
                    [AtomicStructure(atoms)],
                    purpose="reaction_path",
                    mobility="custom",
                    custom_masks=[mask],
                    case_ids=attempt_case + "-" + label,
                )[0]
                fmax = float(_endpoint_fmax(value.forces_eV_A[None, ...], mask)[0])
                valid, prepared = fmax <= neb.endpoint_fmax_eV_A, atoms
                proof = {"fmax_eV_A": fmax, "energy_eV": value.energy_eV}
            state["pending_endpoint"] = None
            return prepared, valid, proof

        if state["status"] in {"succeeded", "exhausted"}:
            result = _retry_restore(state["last_result"], repository)
            return replace(
                result, attempts=tuple(state["attempts"]), retry_state_path=latest
            )
        if state["pending_endpoint"] is not None:
            raise ValueError(
                "interrupted endpoint has no exact checkpoint; its remaining budget is unknown"
            )

        phase = "candidate_generation"
        try:
            while state["is_fs_attempt"] <= settings["is_fs_retries"]:
                outer, inner = state["is_fs_attempt"], state["fs_attempt"]
                attempt_case = f"{case}-is{outer:02d}-fs{inner:02d}"
                if state["initial"] is None:
                    phase = "build_is"
                    old = repository.read_retry_structure(
                        case, state["previous_initial"]
                    )
                    generated = _normalize(
                        build_is(is_fs_attempt=outer, previous_initial=old.copy())
                    )
                    candidate = generated.to_atoms()
                    raw_candidate = candidate.copy()
                    normalization = _validate_retry_candidate(
                        candidate, baseline, mobility_mask=mask, config=neb
                    )
                    state["raw_initial"] = repository.write_retry_structure(
                        case, raw_candidate
                    )
                    state["initial_normalization"] = _plain(normalization)
                    identity = _input_identity(candidate)
                    if identity in state["seen_initial"]:
                        result = failure(
                            "build_is",
                            "duplicate initial geometry",
                            numerical="invalid_input",
                        )
                        record(result, "duplicate_initial")
                        advance(outer=True)
                        continue
                    state["seen_initial"].append(identity)
                    state["initial"] = repository.write_retry_structure(case, candidate)
                    state["initial_metadata"] = _plain(generated.metadata)
                    save()
                if state["prepared_initial"] is None:
                    phase = "endpoint_is"
                    atoms = repository.read_retry_structure(case, state["initial"])
                    prepared, valid, proof = prepare(
                        atoms, "is", f"{case}-is{outer:02d}"
                    )
                    if not valid:
                        result = failure("endpoint_is", "IS endpoint did not converge")
                        record(
                            result, "endpoint_unconverged", endpoint_label="is", **proof
                        )
                        advance(outer=True)
                        continue
                    state["prepared_initial"] = repository.write_retry_structure(
                        case, prepared
                    )
                    state["initial_proof"] = proof
                    save()
                prepared_i = repository.read_retry_structure(
                    case, state["prepared_initial"]
                )
                if state["final"] is None:
                    phase = "build_fs"
                    previous = repository.read_retry_structure(
                        case, state["previous_final"]
                    )
                    generated = _normalize(
                        build_fs(
                            prepared_i.copy(),
                            is_fs_attempt=outer,
                            fs_attempt=inner,
                            previous_final=previous.copy(),
                        )
                    )
                    candidate = generated.to_atoms()
                    raw_candidate = candidate.copy()
                    normalization = _validate_retry_candidate(
                        candidate, baseline, mobility_mask=mask, config=neb
                    )
                    state["final"] = repository.write_retry_structure(case, candidate)
                    state["raw_final"] = repository.write_retry_structure(
                        case, raw_candidate
                    )
                    state["final_normalization"] = _plain(normalization)
                    state["final_metadata"] = _plain(generated.metadata)
                    save()
                if state["prepared_final"] is None:
                    candidate_f = repository.read_retry_structure(case, state["final"])
                    pair = _digest(
                        [_input_identity(prepared_i), _input_identity(candidate_f)]
                    )
                    if pair in state["seen_pairs"]:
                        result = failure(
                            "build_fs",
                            "duplicate IS/FS geometry",
                            numerical="invalid_input",
                        )
                        record(result, "duplicate_final")
                        advance()
                        continue
                    state["seen_pairs"].append(pair)
                    phase = "endpoint_fs"
                    # First verify the candidate's cell, identity, and fixed layer, and do not
                    # hide it with native relaxation.
                    _validate_retry_candidate(
                        candidate_f, baseline, mobility_mask=mask, config=neb
                    )
                    prepared, valid, proof = prepare(candidate_f, "fs", attempt_case)
                    if not valid:
                        result = failure("endpoint_fs", "FS endpoint did not converge")
                        record(
                            result, "endpoint_unconverged", endpoint_label="fs", **proof
                        )
                        advance()
                        continue
                    state["prepared_final"] = repository.write_retry_structure(
                        case, prepared
                    )
                    state["final_proof"] = proof
                    save()
                prepared_f = repository.read_retry_structure(
                    case, state["prepared_final"]
                )
                phase = "band"
                local = dict(options)
                local.update(
                    case_id=attempt_case,
                    mobility="custom",
                    custom_mask=mask,
                    endpoint_policy="require_converged",
                    atom_mapping=None,
                    final_image_shifts=None,
                    restart_mode="continue",
                    resume_from=None,
                    initial_images=options["initial_images"]
                    if (outer, inner) == (0, 0)
                    else None,
                )
                local["reaction_metadata"] = {
                    "caller": _plain(options["reaction_metadata"]),
                    "retry": {
                        "is_fs_attempt": outer,
                        "fs_attempt": inner,
                        "initial": state["prepared_initial"],
                        "final": state["prepared_final"],
                        "initial_proof": state["initial_proof"],
                        "final_proof": state["final_proof"],
                        "initial_metadata": state["initial_metadata"],
                        "final_metadata": state["final_metadata"],
                        "raw_initial": state["raw_initial"],
                        "raw_final": state["raw_final"],
                        "initial_normalization": state["initial_normalization"],
                        "final_normalization": state["final_normalization"],
                        "input_normalization": state["input_normalization"],
                    },
                }

                def allocated(run_directory):
                    """Determine the restart position immediately after the actual band input completes saving. Input:
                    the run_directory assigned by the previous workflow. Function: commits the
                    pending_band and running states. Return: none. Error: propagates journal
                    save errors. Note: must be called before numerical evaluation to prevent
                    mixing with restarts after interruption.
                    """
                    state["pending_band"] = str(run_directory)
                    state["status"] = "running"
                    save()

                pending = state["pending_band"]
                if pending:
                    pending = str(repository._run_dir(pending))
                    if (Path(pending) / "result.yaml").is_symlink():
                        raise ValueError(
                            "pending retry result must not traverse a symlink"
                        )
                if pending and (Path(pending) / "result.yaml").is_file():
                    from arcas.config.checksums import file_sha256
                    from arcas.config.loader import load_yaml_mapping

                    doc = load_yaml_mapping(Path(pending) / "result.yaml")
                    data = doc["result"]
                    cached = {
                        "run_id": Path(pending).name,
                        "run_directory": pending,
                        "numerical": {k: data[k] for k in NEBResult().metadata_dict()},
                        "summary": doc["summary"],
                        "output_paths": {"result": str(Path(pending) / "result.yaml")},
                        "output_errors": [],
                        "result_sha256": file_sha256(Path(pending) / "result.yaml"),
                    }
                    result = _retry_restore(cached, repository)
                    if result.numerical_result.execution_status == "interrupted":
                        local["resume_from"] = pending
                        result = _run_neb_once(
                            AtomicStructure(
                                prepared_i, metadata=state["initial_metadata"]
                            ),
                            AtomicStructure(
                                prepared_f, metadata=state["final_metadata"]
                            ),
                            _on_prepared=allocated,
                            **local,
                        )
                else:
                    if pending:
                        # Reopening the same band uses only the remaining stage budget of the
                        # existing engine.
                        repository.read_checkpoint(pending)
                        local["resume_from"] = pending
                    result = _run_neb_once(
                        AtomicStructure(prepared_i, metadata=state["initial_metadata"]),
                        AtomicStructure(prepared_f, metadata=state["final_metadata"]),
                        _on_prepared=allocated,
                        **local,
                    )
                numerical = result.numerical_result
                if (
                    result.converged
                    and numerical.execution_status == "completed"
                    and numerical.endpoint_status == "checked_converged"
                ):
                    record(result, "converged")
                    return finish(result, "succeeded")
                if (
                    numerical.execution_status == "completed"
                    and numerical.numerical_status == "unconverged"
                ):
                    record(result, "unconverged")
                    advance()
                    continue
                record(result, numerical.execution_status)
                return finish(
                    result,
                    "interrupted"
                    if numerical.execution_status == "interrupted"
                    else "failed",
                )
            return finish(_retry_restore(state["last_result"], repository), "exhausted")
        except (Exception, KeyboardInterrupt) as exc:
            result = failure(
                phase,
                type(exc).__name__ + ": " + str(exc),
                numerical="invalid_input"
                if phase in {"build_is", "build_fs", "candidate_generation"}
                else "invalid_evaluation",
                endpoint="not_evaluated",
            )
            if isinstance(exc, KeyboardInterrupt):
                result = replace(
                    result,
                    numerical_result=replace(
                        result.numerical_result, execution_status="interrupted"
                    ),
                )
            record(result, result.numerical_result.execution_status)
            return finish(
                result,
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            )


def run_neb(
    initial,
    final,
    *,
    executor: CalculationExecutor,
    neb_config: NEBConfig,
    analysis_config: ReactionPathConfig,
    output_dir,
    case_id: str,
    mobility: str,
    custom_mask=None,
    atom_mapping=None,
    final_image_shifts=None,
    initial_images=None,
    endpoint_policy="require_converged",
    resume_from=None,
    restart_mode="continue",
    reaction_metadata=None,
    retry_config=None,
    build_is=None,
    build_fs=None,
    resume_evaluation_energy_tolerance_eV=None,
    resume_evaluation_force_tolerance_eV_A=None,
) -> NEBRunResult:
    """Execute the specified steps and two layer geometry retries, and return the first convergence
    result.

    Parameters
    ----------
    neb_config: CI includes climbing stage or not; fmax/max_steps are set per stage.
    retry_config: mapping of two additional retry counts or path to workflow YAML. Default YAML
    is 0/0. build_is: build_is(*, is_fs_attempt, previous_initial) -> Atoms | AtomicStructure.
    build_fs: build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final) -> structure.
        initial is a copy of the prepared IS that passed validation in the outer attempt. When
        relaxation policy is applied, it represents the actual relaxed result. The iteration
        starts from 0.
    resume_evaluation_energy_tolerance_eV, resume_evaluation_force_tolerance_eV_A:
        Allow tolerance for re-evaluating and comparing band structures when resuming. If None,
        uses the neb_config value. The config value is stored in physics_signature, allowing
        maintenance of the ongoing checkpoint and used during relaxation.

    Behavior
    --------
    Calls the existing engine and storage, recording the original and configured code identity
    as well as the actual input and output paths.

    Returns
    -------
    Similar to existing NEBRunResult with selected outcomes. When retry is used, it also
    provides attempts and retry_state_path. If only the endpoint fails, summary is None and
    run_directory points to the retry journal instead of band. Derived output failures are
    separated into output_errors.

    Raises
    ------
    Initial type, configuration, mapping, generator, or restart contract violations raise
    exceptions. Execution failures are returned as NEBRunResult when possible; failure to save
    may propagate an exception. Restart after interruption at an endpoint without a checkpoint
    is rejected due to unclear remaining budget. Malconnected or corrupted saved results are
    also rejected.

    Notes
    -----
    Initial attempts use input IS/FS; the generator is only called upon failure. The generator
    must deterministically operate based on iteration and input, and record seed/settings in
    reaction_metadata. retry 1/2 attempts up to six combinations and terminates upon first
    convergence. 0/0 retains the original single run unchanged. As a memory API that does not
    receive input files, the original file path is recorded as null with rationale. Original
    path, generation seed, and setting justification can be stored in reaction_metadata or
    AtomicStructure.metadata. Whether to proceed with CI after ordinary step limit follows
    settings, and geometry retry is performed if final execution fails to converge.
    """
    from arcas.workflows.neb_retry import _settings

    settings = _settings(retry_config)
    options = dict(
        executor=executor,
        neb_config=neb_config,
        analysis_config=analysis_config,
        output_dir=output_dir,
        case_id=case_id,
        mobility=mobility,
        custom_mask=custom_mask,
        atom_mapping=atom_mapping,
        final_image_shifts=final_image_shifts,
        initial_images=initial_images,
        endpoint_policy=endpoint_policy,
        resume_from=resume_from,
        restart_mode=restart_mode,
        reaction_metadata=reaction_metadata,
        resume_evaluation_energy_tolerance_eV=resume_evaluation_energy_tolerance_eV,
        resume_evaluation_force_tolerance_eV_A=resume_evaluation_force_tolerance_eV_A,
    )
    if not any(settings.values()):
        return _run_neb_once(initial, final, **options)
    return _run_neb_retries(
        initial,
        final,
        settings=settings,
        build_is=build_is,
        build_fs=build_fs,
        options=options,
    )
