"""NEB 계산·분석·저장·그림을 연결한다. 물리 공식과 optimizer는 하위 계층이 소유한다."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import tomllib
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
from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import ReactionPathSummary, analyze_reaction_path
from arcas.storage.calculation_repository import CalculationRunRepository
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.neb_repository import NEBRunRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.reaction_path_report import check_plot, export_report, plot_diagram


@dataclass(frozen=True, slots=True)
class NEBRunResult:
    """수치 결과·분석·산출물 위치를 함께 반환하되 출력 실패는 수렴과 분리한다."""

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
        """그림 생성 여부와 무관한 NEB 수치 수렴이다."""
        return self.numerical_result.converged


def _plain(value):
    """numpy 자료형을 안전한 JSON/YAML 값으로 옮기며 물리 산술은 하지 않는다."""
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
    # 기존 fingerprint가 의도적으로 제외한 constraint만 추가로 보존한다.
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


def _environment() -> dict[str, Any]:
    """실행 패키지와 실제 소스의 신원을 공통 workflow에서 기록한다.

    입력값
    ------
    없음. 호출된 ARCAS 모듈의 실제 위치와 설치 metadata를 사용한다.

    기능
    ----
    library를 import하거나 모델을 열지 않고 버전과 Python 소스 SHA를 읽는다.
    generic NEB는 dirty 개발본도 허용하므로, clean checkout만 허용하는 Tower
    배포 정책을 호출하지 않고 Git commit과 clean 여부를 증거로 기록한다.

    반환값
    ------
    versions, Python/platform, arcas_source_sha256, git mapping.
    wheel 등 Git 근거가 없는 환경은 값을 만들지 않고 null과 사유를 반환한다.

    오류
    ----
    소스·metadata 읽기 오류는 전파한다. Git 부재·명령 실패는 git의 사유로 남긴다.

    주의
    ----
    Git dirty 여부는 산출물을 쓰는 것만으로 변할 수 있어 exact resume의 물리
    동일성 문턱으로 쓰지 않는다. 소스 SHA와 유효 설정의 기존 검사는 유지한다.
    """
    versions = {}
    for name in ("arcas", "ase", "sevenn", "torch", "torch-dftd", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    package = Path(__file__).resolve().parents[1]
    root = package.parents[1]
    project = root / "pyproject.toml"
    if versions["arcas"] is None and project.is_file():
        with project.open("rb") as handle:
            metadata = tomllib.load(handle).get("project", {})
        if metadata.get("name") == "arcas":
            versions["arcas"] = metadata.get("version")
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode("utf-8"))
        digest.update(path.read_bytes())
    git = {
        "commit": None,
        "worktree_clean": None,
        "repository": None,
        "unavailable_reason": "ARCAS source has no Git checkout metadata",
    }
    if (root / ".git").exists() and project.is_file():
        git["repository"] = str(root)
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout.strip()
            if len(commit) not in (40, 64) or any(
                c not in "0123456789abcdef" for c in commit
            ):
                raise ValueError("Git returned an invalid commit identity")
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                capture_output=True,
                check=True,
                text=True,
            ).stdout
            git.update(
                commit=commit,
                worktree_clean=not bool(status.strip()),
                unavailable_reason=None,
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            git["unavailable_reason"] = type(exc).__name__ + ": " + str(exc)
    return {
        "versions": versions,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "arcas_source_sha256": digest.hexdigest(),
        "git": git,
    }


def _plot_preflight(config: ReactionPathConfig) -> None:
    """호환 wrapper이며 검사는 공통 report 한 곳에서 수행한다."""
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
    """저장된 수치만 읽어 CSV와 두 그림을 만든다. 모델 객체를 받지 않는다."""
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
            # 큰 좌표 이력 대신 backend 중립 scalar만 report로 넘긴다.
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
    """모델을 열지 않고 committed 결과에서 traj/CSV/PNG/SVG를 다시 만든다.

    입력값
    ------
    run_directory: 기존 NEB run directory.
    analysis_config: 생략하면 원래 사용한 분석/plot 유효 설정을 복원한다.
    반환값
    ------
    생성된 경로 mapping과 출력 오류 tuple. 원본 수치 summary는 수정하지 않는다.
    """
    from arcas.config.loader import load_yaml_mapping

    directory = _source_run(run_directory)
    repository = NEBRunRepository(directory.parent.parent)
    manifest = repository.read_input_manifest(directory)
    config = analysis_config or ReactionPathConfig(**manifest["analysis_config"])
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
    """원자 보존 IS/FS의 NEB 실행을 저장하고 상태와 그림을 함께 반환한다.

    기능
    ----
    수치 엔진에는 원자와 E/F 평가만 전달한다. 이 함수는 원본/준비된 입력, checkpoint
    계보, observed/nominal 구분과 파생 출력만 조율한다. 기본 정책은 힘 확인이며 relax 정책에서만 명시적으로 endpoint를 완화한다.

    주의
    ----
    continue는 원래 prepared endpoints/seed와 동일 물리 서명을 재사용한다.
    warm_start는 checkpoint 좌표만 새로운 seed로 사용하며 optimizer를 초기화한다.
    미수렴·실패 band는 진단값으로 보존하며 장벽을 0으로 채우지 않는다.

    입력값
    ------
    원자 입력과 기존 executor·수치/분석 config, case·저장·이동·mapping·seed 및 재개 설정.
    resume_evaluation_*는 continue 재개의 band 재평가 허용치이며 None이면 neb_config 값을 쓴다.
    _on_prepared는 실제 입력 저장 완료 후 run 위치를 알리는 내부 callback이다.

    반환값
    ------
    수치·summary·실제 run·산출물 위치와 출력 오류가 든 NEBRunResult.

    오류
    ----
    초기 타입·정책·재개 계약 위반은 예외다. 준비·계산 오류는 가능한 경우 실패로 저장하여
    반환한다. 실패 기록을 저장하지 못한 I/O·무결성 오류는 전파될 수 있다."""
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
    # 원본 입력을 준비하는 동안에도 동일 요청을 동시에 실행하지 않는다.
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
                # 명시 seed가 있으면 새 endpoint와 일치하는지 다시 검사한다. 몰래 수정하지 않는다.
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
        # API는 파일을 받지 않는다. 원본 경로를 추측하지 않고 보존한 입력 파일을 연결한다.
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
    """기존 호출 경로를 유지하고 공통 중립 그림 구현에 위임한다."""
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
    """기존 endpoint 완화·저장을 두 workflow에서 재사용한다.
    입력값: repository, executor, endpoint atoms, 이동 mask, case_id와 is/fs label.
    기능: 같은 계산 ID·lock과 executor.relaxation으로 완화하고 기존 저장소에 기록한다.
    반환값: 저장된 RelaxationResult.
    오류: 계산·저장·lock 오류를 전파한다.
    주의: retry 예산과 geometry 변경은 호출자가 관리한다."""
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
    """선택 결과를 재평가 없이 복원할 참조로 바꾼다.
    입력값: 실제 band 또는 endpoint-only 실패의 NEBRunResult.
    기능: run 위치·수치 metadata·summary·산출물과 실제 result 파일 SHA를 연결한다.
    반환값: JSON/YAML로 저장 가능한 dictionary.
    오류: 존재하는 결과 파일을 읽지 못하면 I/O 오류를 전파한다.
    주의: synthetic endpoint는 result_sha256=None이며 실제 band가 아니다."""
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
    """같은 run으로 검증된 실제 저장 결과에서만 선택 결과를 복원한다.

    입력값
    ------
    record: journal에 commit된 결과 참조와 수치 metadata.
    repository: 해당 retry와 band를 소유하는 NEBRunRepository.

    기능
    ----
    실제 band는 저장 계층에서 경계·해시·run identity와 metadata를 교차검증한다.
    endpoint만 실패한 결과는 별도의 synthetic journal 신원으로 확인한다.

    반환값
    ------
    저장 snapshot·summary·output 경로를 가진 NEBRunResult. 모델 평가는 하지 않는다.

    오류
    ----
    다른 run·저장소·손상된 참조 및 잘못된 synthetic 결과는 ValueError로 거부한다.

    주의
    ----
    SHA가 맞더라도 journal의 독립 수치값을 실제 결과보다 우선하지 않는다.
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
    """생성기 코드 신원을 기록하되 숨은 mutable 상태까지 보증하지 않는다.
    입력값: 함수 또는 callable인 build_is/build_fs, 또는 None.
    기능: module·qualified name·bytecode SHA를 읽는다.
    반환값: 생성기 신원 dictionary 또는 None.
    오류: introspection 오류를 호출자에게 전파한다.
    주의: closure·객체 상태·기본 인자는 자동 고정하지 않는다. 결정적 생성기를 쓰고
    seed·생성 설정을 reaction_metadata에 기록해야 한다."""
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
    """IS를 유지하는 FS 반복과 IS·FS 재설계를 저장 가능한 상태기계로 조율한다.

    입력값
    ------
    initial/final은 최초 원본, settings는 최초 제외 추가 횟수, build_is/build_fs는
    결정적 생성기다. options는 run_neb의 수치·분석·저장·이동·endpoint·재개 설정이다.

    기능
    ----
    최종 미수렴이면 FS를 바꾸고, FS 예산 소진 또는 IS 미수렴이면 바깥 회차로 간다.
    첫 성공에서 종료하며 최저 장벽을 검색하지 않는다.
    raw_*는 정규화 전 후보, initial/final은 정규화 후보, prepared_*는 endpoint
    검사를 통과한 구조, previous_*는 다음 생성기에 전달할 보존 입력이다.
    pending_endpoint는 checkpoint 없는 완화의 불명확한 소비 예산, pending_band는
    재개할 실제 run이다. 외부 계산 전에 pending을 commit하고 완료 근거·cursor를
    commit하여 중단 후 이전 시도나 예산을 덮지 않는다.

    반환값
    ------
    첫 성공 또는 마지막 실패의 NEBRunResult에 attempts와 retry_state_path를 연결한다.
    band를 시작하지 못하면 run_directory는 실제 band 대신 retry journal이다.

    오류
    ----
    초기 설정·생성기·입력·재개 계약 위반과 endpoint 잔여 예산 불명확은 예외다.
    반복 중 오류는 가능한 경우 실패로 기록하고 geometry 검색을 멈춘다.

    주의
    ----
    기술 오류를 미수렴 retry로 숨기지 않는다. 같은 band 재개는 잔여 단계 예산만 쓰며,
    완료·소진 journal은 모델 없이 복원한다. 실패 기록의 저장 자체가 실패하면 예외다."""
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
            """현재 retry 상태를 불변 generation으로 commit한다.
            입력값: closure의 state와 case.
            기능: 공용 저장소에 현재 cursor와 참조를 기록한다.
            반환값: 없음.
            오류: 저장·무결성 오류를 전파한다.
            주의: 좌표나 물리적 합격 여부를 새로 판정하지 않는다."""
            repository.write_retry_state(case, state)

        def finish(result, status):
            """선택 결과와 종료 상태를 함께 commit한다.
            입력값: result와 종료 status.
            기능: 마지막 결과 참조를 저장하고 공통 attempts를 연결한다.
            반환값: retry 정보가 추가된 NEBRunResult.
            오류: 참조·상태 저장 오류를 전파한다.
            주의: 추가 geometry를 평가하지 않는다."""
            state["status"] = status
            state["last_result"] = _retry_record(result)
            save()
            return replace(
                result, attempts=tuple(state["attempts"]), retry_state_path=latest
            )

        def failure(stage, reason, *, numerical="unconverged", endpoint="unconverged"):
            """band가 없는 endpoint·기술 실패를 독립 상태로 표현한다.
            입력값: 실패 stage·reason과 수치/endpoint 상태.
            기능: journal 출처를 가진 synthetic 결과를 구성한다.
            반환값: summary=None인 NEBRunResult.
            오류: 값 구성 오류를 전파한다.
            주의: run_directory는 band가 아니라 retry journal이다."""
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
            """한 회차의 상태와 원본·준비 구조 근거를 append한다.
            입력값: result, 회차 status, 추가 실패 근거.
            기능: attempts와 last_result를 갱신한다.
            반환값: 없음.
            오류: 참조 직렬화·읽기 오류를 전파한다.
            주의: commit은 finish/advance가 확정한다."""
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
            """소비된 실패를 보존하고 다음 FS 또는 IS·FS 회차로 이동한다.
            입력값: outer=True이면 현재 IS의 남은 FS를 건너뛴다.
            기능: previous 입력 보존·후보/pending 초기화 후 cursor를 commit한다.
            반환값: 없음.
            오류: 상태 저장 오류를 전파한다.
            주의: 안쪽 반복에서는 통과한 IS를 보존하고 예산을 초기화하지 않는다."""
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
            # endpoint 계산 직전 상태를 남겨, checkpoint 없는 BFGS 중단을 새 예산으로 숨기지 않는다.
            """endpoint 정책으로 구조와 수렴 근거를 준비한다.
            입력값: 정규화 atoms, is/fs label, 회차 case 신원.
            기능: pending을 먼저 commit하고 기존 완화 또는 raw 이동 원자 힘 검사를 호출한다.
            반환값: prepared atoms, 합격 bool, 실제 force/step/run 근거.
            오류: 계산·저장 오류를 전파한다.
            주의: 중단된 BFGS의 소비 예산이 불명확하면 자동 재실행하지 않는다."""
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
                    # 후보의 cell·identity·고정층을 먼저 확인하고 native relaxation으로 숨기지 않는다.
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
                    """실제 band가 입력 저장을 끝낸 직후 재개 위치를 확정한다.
                    입력값: 기존 workflow가 할당한 run_directory.
                    기능: pending_band와 running 상태를 commit한다.
                    반환값: 없음.
                    오류: journal 저장 오류를 전파한다.
                    주의: 수치 평가 전에 호출되어 중단 후 다른 시도와 섞이지 않게 한다."""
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
                        # 같은 band의 재개는 기존 engine이 잔여 stage 예산만 사용한다.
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
    """설정된 단계와 두 계층 geometry retry를 실행하고 첫 수렴 결과를 반환한다.

    입력값
    ------
    neb_config: CI는 climbing stage 포함 여부, fmax/max_steps는 각 stage에서 설정한다.
    retry_config: 두 추가 재시도 횟수 Mapping 또는 workflow YAML 경로. 기본 YAML은 0/0.
    build_is: build_is(*, is_fs_attempt, previous_initial) -> Atoms | AtomicStructure.
    build_fs: build_fs(initial, *, is_fs_attempt, fs_attempt, previous_final) -> 구조.
        initial은 해당 바깥 시도에서 검사를 통과한 prepared IS의 복사다. relax 정책일 때 실제 완화 결과다. 회차는 0부터 시작한다.
    resume_evaluation_energy_tolerance_eV, resume_evaluation_force_tolerance_eV_A:
        continue 재개 때 저장 band 재평가 비교 허용치. None이면 neb_config 값을 쓴다.
        config 값은 physics_signature에 들어가므로 진행 중인 checkpoint를 유지하며 완화할 때 쓴다.

    기능
    ----
    기존 엔진과 저장소를 호출하며 원본·설정·코드 신원과 실제 입출력 경로를 기록한다.

    반환값
    ------
    기존 NEBRunResult와 같은 선택 결과. retry 사용 시 attempts와 retry_state_path도 제공한다.
    endpoint만 실패하면 summary=None이고 run_directory는 band 대신 retry journal이다.
    파생 출력 실패는 output_errors로 분리한다.

    오류
    ----
    초기 타입·설정·mapping·생성기·재개 계약 위반은 예외다. 실행 중 실패는 가능한 경우
    상태가 든 NEBRunResult로 반환한다. 저장 자체가 실패하면 예외가 전파될 수 있다.
    checkpoint 없는 endpoint 도중 중단은 잔여 예산이 불명확하여 재개를 거부한다.
    잘못 연결되거나 손상된 저장 결과도 거부한다.

    주의
    ----
    최초 시도는 입력 IS/FS를 사용하며 생성기는 실패 후에만 호출한다. 생성기는 회차와
    입력으로 결정적으로 동작하고 seed/settings를 reaction_metadata에 기록해야 한다.
    retry 1/2는 최대 6조합이며 첫 수렴에서 종료한다. 0/0은 기존 단일 실행을 그대로 쓴다.
    입력 파일을 받지 않는 메모리 API이므로 원본 파일 경로는 null과 사유를 기록한다.
    원본 경로·생성 seed·설정 근거는 reaction_metadata나 AtomicStructure.metadata로 남길 수 있다.
    ordinary step limit 후 CI 진행 여부는 설정을 따르고 최종 실행 미수렴일 때 geometry retry한다."""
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
