"""누리온 worker에서 Tower VASP task를 한 건씩 실행한다."""

from __future__ import annotations

import gzip
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from arcas.calculations.calculation_identifiers import make_run_id
from arcas.calculations.vasp.vasp_inputs import write_vasp_single_point_inputs
from arcas.calculations.vasp.vasp_parser import parse_vasp_single_point
from arcas.calculations.vasp.vasp_results import VaspInputRecord
from arcas.calculations.vasp.vasp_runner import run_vasp_single_point
from arcas.config import text_sha256
from arcas.storage import write_atomic_yaml
from arcas.storage.vasp_validation_repository import (
    VaspValidationRepository,
    source_to_vasp_cell_basis_permutation_from_prepared_row,
    structure_from_prepared_frame_row,
)
from arcas.workflows.tower_vasp.bundle import verify_arcas_source_snapshot
from arcas.workflows.tower_vasp.configuration import (
    TowerVaspConfig,
    load_campaign_runtime_snapshot,
)
from arcas.workflows.tower_vasp.for_nurion.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


class TowerVaspWorkerError(RuntimeError):
    """한 task 실패의 stage와 동일 protocol retry 가능 여부를 함께 전달한다."""

    def __init__(
        self,
        stage: str,
        failure_category: str,
        retryable: bool,
        error: Exception,
    ) -> None:
        """원본 오류와 stage/category/retry 판정을 한 record로 보존한다."""

        super().__init__(str(error))
        self.stage = stage
        self.failure_category = failure_category
        self.retryable = retryable
        self.original_exception_type = type(error).__name__


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    """누리온 preflight snapshot YAML 하나를 mapping으로 엄격히 읽는다."""

    if not path.is_file():
        raise FileNotFoundError(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError(f"invalid Tower VASP runtime snapshot: {path}")
    return document


# 실패 audit에도 같은 이름으로 들어가는 입력 사실. 입력 작성 전 실패는 전부 None이다.
_VASP_INPUT_FACT_NAMES = ("kpoint_grid", "kpoint_centering", "vasp_binary_variant")


def _vasp_input_facts(input_record: VaspInputRecord) -> dict[str, Any]:
    """결과·실패 row에 남길 KPOINTS 사실과 선택된 실행파일 variant를 만든다."""

    return {
        "kpoint_grid": list(input_record.kpoint_grid),
        "kpoint_centering": input_record.kpoint_centering,
        "vasp_binary_variant": _vasp_binary_variant(input_record),
    }


def _vasp_binary_variant(input_record: VaspInputRecord) -> str:
    """task 입력의 Γ-only 여부로 VASP 실행파일 variant를 정한다.

    입력 계층은 "Γ 한 점이다"라는 사실만 알고, 어느 실행파일이 실수 파동함수를 쓰는지는
    실행 계층인 여기서만 안다. 그래서 protocol 이름에 gamma를 붙일 필요가 없다.
    """

    return "gamma" if input_record.is_gamma_only else "standard"


def _vasp_command(
    runtime_snapshot: Mapping[str, Any],
    mpi_ranks: int,
    binary_variant: str,
) -> tuple[str, ...]:
    """고정된 runtime snapshot의 token template에 rank와 variant별 binary를 채운다."""

    if mpi_ranks < 1:
        raise ValueError("Tower VASP worker MPI ranks must be positive")
    launcher = str(runtime_snapshot.get("mpi_launcher", ""))
    binaries = runtime_snapshot.get("vasp_binaries")
    if not isinstance(binaries, Mapping) or binary_variant not in binaries:
        raise ValueError(
            f"runtime snapshot lacks VASP binary variant {binary_variant!r}"
        )
    binary = str(binaries[binary_variant].get("path", ""))
    arguments = runtime_snapshot.get("mpi_arguments")
    if not Path(launcher).is_absolute() or not Path(binary).is_absolute():
        raise ValueError("runtime snapshot launcher and VASP binary must be absolute")
    if not isinstance(arguments, list) or not arguments:
        raise ValueError("runtime snapshot requires mpi_arguments token list")
    replacements = {
        "{mpi_ranks}": str(mpi_ranks),
        "{vasp_binary}": binary,
    }
    tokens = [launcher]
    for token in arguments:
        value = str(token)
        tokens.append(replacements.get(value, value))
    if binary not in tokens or str(mpi_ranks) not in tokens:
        raise ValueError("runtime mpi_arguments did not use VASP binary/rank placeholders")
    return tuple(tokens)


def _forces_in_arcas_order(forces_poscar, poscar_to_arcas) -> np.ndarray:
    """POSCAR stable-sort 순서 force를 원래 ARCAS atom index 순서로 복원한다."""

    forces = np.asarray(forces_poscar, dtype=float)
    mapping = np.asarray(poscar_to_arcas, dtype=int)
    if forces.shape != (len(mapping), 3) or not np.array_equal(
        np.sort(mapping), np.arange(len(mapping))
    ):
        raise ValueError("invalid POSCAR-to-ARCAS force permutation")
    restored = np.empty_like(forces)
    restored[mapping] = forces
    return restored


def _effective_vasp_timeout_s(
    configured_timeout_s: float,
    worker_walltime_reserve_s: float,
    worker_deadline_epoch_s: float | None,
    *,
    now_epoch_s: float | None = None,
) -> tuple[float, bool]:
    """task 제한과 PBS 잔여시간 중 먼저 오는 안전 종료 시각을 선택한다.

    반환값의 boolean은 PBS deadline이 제한을 줄였는지 나타냅니다. 이 경우 timeout은 계산
    발산이 아니라 infrastructure 중단으로 기록해야 과학적 retry 예산을 소비하지 않습니다.
    """

    if configured_timeout_s <= 0 or worker_walltime_reserve_s <= 0:
        raise ValueError("VASP timeout and worker walltime reserve must be positive")
    if worker_deadline_epoch_s is None:
        return configured_timeout_s, False
    now = time.time() if now_epoch_s is None else float(now_epoch_s)
    available = worker_deadline_epoch_s - now - worker_walltime_reserve_s
    if available <= 0:
        raise RuntimeError("worker has no walltime left for a VASP task")
    if available < configured_timeout_s:
        return available, True
    return configured_timeout_s, False


def _execution_provenance(worker_id: str, mpi_ranks: int) -> dict[str, Any]:
    """PBS script가 명시한 queue/architecture/resource와 실제 node 이름을 기록한다.

    PBS 밖의 단위시험은 ``local-unset``으로 명확히 표시합니다. PBS job에서는 빠진 환경
    변수를 추정하지 않고 즉시 오류로 처리해 SKL/KNL 결과가 섞여도 출처를 잃지 않습니다.
    """

    pbs_job_id = os.environ.get("PBS_JOBID")
    if pbs_job_id is None:
        return {
            "worker_id": worker_id,
            "pbs_job_id": "local-unset",
            "pbs_queue": "local-unset",
            "compute_architecture": "local-unset",
            "pbs_select": 1,
            "mpiprocs_per_node": mpi_ranks,
            "ompthreads": 1,
            "mpi_ranks": mpi_ranks,
            "compute_node_names": ["local-unset"],
        }
    required = {
        "pbs_queue": "ARCAS_TOWER_VASP_QUEUE_NAME",
        "compute_architecture": "ARCAS_TOWER_VASP_ARCHITECTURE",
        "pbs_select": "ARCAS_TOWER_VASP_SELECT",
        "mpiprocs_per_node": "ARCAS_TOWER_VASP_MPIPROCS_PER_NODE",
        "ompthreads": "ARCAS_TOWER_VASP_OMPTHREADS",
    }
    missing = [name for name in required.values() if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"PBS worker provenance environment is missing: {missing}")
    nodefile_value = os.environ.get("PBS_NODEFILE")
    if not nodefile_value:
        raise RuntimeError("PBS worker requires PBS_NODEFILE for compute-node provenance")
    nodefile = Path(nodefile_value).expanduser().resolve()
    if not nodefile.is_file():
        raise FileNotFoundError(nodefile)
    node_names = tuple(
        dict.fromkeys(line.strip() for line in nodefile.read_text().splitlines() if line.strip())
    )
    if not node_names:
        raise ValueError("PBS_NODEFILE contains no compute node names")
    values = {
        key: int(os.environ[environment_name])
        for key, environment_name in required.items()
        if key not in {"pbs_queue", "compute_architecture"}
    }
    if values["pbs_select"] != len(node_names):
        raise ValueError("PBS select does not match unique PBS_NODEFILE node count")
    if values["pbs_select"] * values["mpiprocs_per_node"] != mpi_ranks:
        raise ValueError("PBS resources do not match worker MPI rank count")
    return {
        "worker_id": worker_id,
        "pbs_job_id": str(pbs_job_id),
        "pbs_queue": str(os.environ[required["pbs_queue"]]),
        "compute_architecture": str(os.environ[required["compute_architecture"]]),
        **values,
        "mpi_ranks": mpi_ranks,
        "compute_node_names": list(node_names),
    }


def _copy_or_gzip(source: Path, destination: Path, *, gzip_level: int | None) -> None:
    """작은 artifact는 복사하고 큰 text artifact는 설정된 level로 gzip한다."""

    if gzip_level is None:
        shutil.copy2(source, destination)
        return
    with source.open("rb") as input_handle, destination.open("wb") as raw_output:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            compresslevel=gzip_level,
            fileobj=raw_output,
            mtime=0,
        ) as output_handle:
            shutil.copyfileobj(input_handle, output_handle)


def _commit_success_artifacts(
    campaign: Path,
    reference: TowerVaspTaskReference,
    run_id: str,
    work_directory: Path,
    artifact_config: Mapping[str, Any],
) -> Path:
    """성공 task의 선택 파일과 metadata를 임시 directory 뒤 원자적으로 보존한다."""

    task_key = text_sha256(reference.task_id)
    final = campaign / "artifacts" / task_key
    temporary = campaign / "artifacts" / f".{task_key}-{text_sha256(run_id)[:12]}.tmp"
    if final.exists():
        metadata = _read_yaml_mapping(final / "artifact_metadata.yaml")
        if metadata.get("task_id") != reference.task_id:
            raise ValueError("existing artifact task ID does not match path hash")
        return final
    temporary.mkdir()
    try:
        keep_inputs = bool(artifact_config["keep_successful_inputs"])
        keep_light = bool(artifact_config["keep_successful_light_outputs"])
        if keep_inputs:
            for name in ("POSCAR", "INCAR", "KPOINTS"):
                _copy_or_gzip(work_directory / name, temporary / name, gzip_level=None)
        contcar_is_poscar_copy = not (work_directory / "CONTCAR").is_file()
        contcar_source = work_directory / ("POSCAR" if contcar_is_poscar_copy else "CONTCAR")
        _copy_or_gzip(contcar_source, temporary / "CONTCAR", gzip_level=None)
        if keep_light:
            for name in ("OSZICAR", "vasp.stdout", "vasp.stderr"):
                source = work_directory / name
                if source.is_file():
                    _copy_or_gzip(source, temporary / name, gzip_level=None)
        gzip_level = int(artifact_config["gzip_compression_level"])
        if bool(artifact_config["gzip_outcar"]):
            _copy_or_gzip(
                work_directory / "OUTCAR",
                temporary / "OUTCAR.gz",
                gzip_level=gzip_level,
            )
        elif (work_directory / "OUTCAR").is_file():
            _copy_or_gzip(work_directory / "OUTCAR", temporary / "OUTCAR", gzip_level=None)
        vasprun = work_directory / "vasprun.xml"
        if vasprun.is_file() and bool(artifact_config["gzip_vasprun_xml"]):
            _copy_or_gzip(
                vasprun,
                temporary / "vasprun.xml.gz",
                gzip_level=gzip_level,
            )
        write_atomic_yaml(
            temporary / "artifact_metadata.yaml",
            {
                "schema_version": 1,
                "task_id": reference.task_id,
                "run_id": run_id,
                "attempt": reference.attempt,
                "contcar_is_poscar_copy": contcar_is_poscar_copy,
            },
            replace_existing=False,
        )
        os.replace(temporary, final)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return final


def _successful_result_exists(
    repository: VaspValidationRepository,
    reference: TowerVaspTaskReference,
) -> bool:
    """result commit 뒤 queue update 전에 죽은 task의 성공 정본을 찾는다."""

    row = repository.read_vasp_result_part(text_sha256(reference.task_id))
    if row is None:
        return False
    if row["frame_id"] != reference.frame_id or row["status"] != "success":
        raise ValueError("existing VASP result identity/status is inconsistent")
    return True


def _run_claimed_task(
    campaign: Path,
    worker_id: str,
    reference: TowerVaspTaskReference,
    queue: TowerVaspFileQueue,
    repository: VaspValidationRepository,
    config: TowerVaspConfig,
    runtime_snapshot: Mapping[str, Any],
    potcar_snapshot: Mapping[str, Any],
    mpi_ranks: int,
    execution_provenance: Mapping[str, Any],
    worker_deadline_epoch_s: float | None,
    input_facts: dict[str, Any],
) -> None:
    """claim된 task 하나를 입력 작성부터 result part commit까지 처리한다."""

    if _successful_result_exists(repository, reference):
        if bool(config.nurion.artifacts["remove_successful_work_directory"]):
            task_work_directory = campaign / "work" / text_sha256(reference.task_id)
            if task_work_directory.exists():
                shutil.rmtree(task_work_directory)
        queue.mark_done(reference, worker_id)
        return
    try:
        row = repository.read_prepared_frame(
            reference.frame_id,
            reference.input_part_reference,
        )
        structure = structure_from_prepared_frame_row(row)
    except Exception as exc:
        raise TowerVaspWorkerError("input", "input", False, exc) from exc
    run_id = make_run_id(reference.task_id, reference.attempt)
    task_key = text_sha256(reference.task_id)
    work_directory = campaign / "work" / task_key / f"attempt-{reference.attempt:02d}"
    work_directory.mkdir(parents=True, exist_ok=False)
    try:
        input_record = write_vasp_single_point_inputs(
            structure,
            work_directory,
            config.vasp_protocol,
            potcar_root=str(runtime_snapshot["potcar_root"]),
            potcar_snapshot=potcar_snapshot,
            # 기존 공개 VASP API는 comparison이라는 이름을 유지하지만, 실제 값은
            # storage가 입력 계보별 필드명을 해석해 돌려준 source→VASP cell 순열입니다.
            source_to_comparison_cell_basis_permutation=(
                source_to_vasp_cell_basis_permutation_from_prepared_row(row)
            ),
        )
    except Exception as exc:
        raise TowerVaspWorkerError("input", "input", False, exc) from exc
    # 이 시점부터의 실패는 어떤 grid·실행파일로 시도했는지 audit에 남아야 하므로
    # 호출자가 준 dict에 채워 둔다 (예외 경로는 이 함수 밖에서 row를 만든다).
    input_facts.update(_vasp_input_facts(input_record))
    try:
        last_heartbeat = time.monotonic()

        def heartbeat_if_due() -> None:
            """runner polling은 짧게 유지하되 YAML heartbeat 간격에만 queue를 쓴다."""

            nonlocal last_heartbeat
            now = time.monotonic()
            if now - last_heartbeat >= float(config.nurion.worker["heartbeat_s"]):
                queue.heartbeat(reference, worker_id)
                last_heartbeat = now

        configured_timeout = float(config.nurion.worker["task_timeout_s"])
        try:
            effective_timeout, deadline_limited = _effective_vasp_timeout_s(
                configured_timeout,
                float(config.nurion.worker["worker_walltime_reserve_s"]),
                worker_deadline_epoch_s,
            )
        except RuntimeError as exc:
            raise TowerVaspWorkerError(
                "worker_walltime",
                "infrastructure",
                True,
                exc,
            ) from exc
        try:
            process = run_vasp_single_point(
                _vasp_command(
                    runtime_snapshot, mpi_ranks, _vasp_binary_variant(input_record)
                ),
                work_directory,
                timeout_s=effective_timeout,
                poll_interval_s=float(
                    config.nurion.worker["process_polling_interval_s"]
                ),
                termination_grace_s=float(
                    config.nurion.worker["process_termination_grace_s"]
                ),
                stdout_maximum_bytes=int(
                    config.nurion.artifacts["maximum_retained_stdout_bytes"]
                ),
                stdout_head_bytes=int(
                    config.nurion.artifacts["retained_stdout_head_bytes"]
                ),
                stdout_tail_bytes=int(
                    config.nurion.artifacts["retained_stdout_tail_bytes"]
                ),
                progress_callback=heartbeat_if_due,
            )
        except TimeoutError as exc:
            raise TowerVaspWorkerError(
                "worker_walltime" if deadline_limited else "task_timeout",
                "infrastructure" if deadline_limited else "calculation",
                True,
                exc,
            ) from exc
        except TowerVaspWorkerError:
            raise
        except Exception as exc:
            raise TowerVaspWorkerError(
                "vasp_process",
                "infrastructure",
                True,
                exc,
            ) from exc
        if process.return_code != 0:
            error = RuntimeError(
                f"VASP process returned non-zero code {process.return_code}"
            )
            raise TowerVaspWorkerError(
                "vasp_process",
                "calculation",
                True,
                error,
            )
    except TowerVaspWorkerError:
        raise
    except Exception as exc:
        raise TowerVaspWorkerError(
            "vasp_process",
            "internal",
            False,
            exc,
        ) from exc
    try:
        parsed = parse_vasp_single_point(work_directory, expected_natoms=len(structure))
    except Exception as exc:
        convergence = "EDIFF" in str(exc)
        raise TowerVaspWorkerError(
            "electronic_convergence" if convergence else "parse",
            "calculation" if convergence else "internal",
            convergence,
            exc,
        ) from exc
    forces_poscar = np.asarray(parsed.forces_poscar_order_eV_A, dtype=float)
    forces_arcas = _forces_in_arcas_order(
        forces_poscar,
        input_record.poscar_to_arcas_atom_index,
    )
    try:
        artifact = _commit_success_artifacts(
            campaign,
            reference,
            run_id,
            work_directory,
            config.nurion.artifacts,
        )
        repository.write_vasp_result_part(
            task_key,
            {
                "campaign_id": config.campaign_id,
                "task_id": reference.task_id,
                "run_id": run_id,
                "frame_id": reference.frame_id,
                "attempt": reference.attempt,
                **execution_provenance,
                "status": "success",
                "vasp_e0_eV": parsed.e0_energy_eV,
                "vasp_free_energy_eV": parsed.free_energy_eV,
                "vasp_e0_minus_free_energy_eV": parsed.e0_minus_free_energy_eV,
                "forces_poscar_order_eV_A": forces_poscar.reshape(-1).tolist(),
                "forces_arcas_order_eV_A": forces_arcas.reshape(-1).tolist(),
                "poscar_to_arcas_atom_index": list(
                    input_record.poscar_to_arcas_atom_index
                ),
                "arcas_to_poscar_atom_index": list(
                    input_record.arcas_to_poscar_atom_index
                ),
                "source_to_comparison_cell_basis_permutation": list(
                    input_record.source_to_comparison_cell_basis_permutation
                ),
                "electronic_converged": parsed.electronic_converged,
                "normal_termination": parsed.normal_termination,
                "electronic_step_count": parsed.electronic_step_count,
                "vasp_version": parsed.vasp_version,
                "return_code": process.return_code,
                "walltime_s": process.walltime_s,
                "outcar_maximum_memory_kB": parsed.outcar_maximum_memory_kB,
                "vasp_mpi_rank0_memory_kB": parsed.vasp_mpi_rank0_memory_kB,
                "poscar_sha256": input_record.poscar_sha256,
                "incar_sha256": input_record.incar_sha256,
                "kpoints_sha256": input_record.kpoints_sha256,
                "potcar_sha256": input_record.potcar_sha256,
                "potcar_component_symbols": list(
                    input_record.potcar_component_symbols
                ),
                "potcar_component_variants": list(
                    input_record.potcar_component_variants
                ),
                "potcar_component_titles": list(
                    input_record.potcar_component_titles
                ),
                "potcar_component_sha256": list(
                    input_record.potcar_component_sha256
                ),
                **input_facts,
                "artifact_path": artifact.relative_to(campaign).as_posix(),
            },
        )
    except Exception as exc:
        raise TowerVaspWorkerError("storage", "infrastructure", True, exc) from exc
    for name, enabled_key in (
        ("WAVECAR", "remove_wavecar_after_success"),
        ("CHGCAR", "remove_chgcar_after_success"),
    ):
        if bool(config.nurion.artifacts[enabled_key]):
            (work_directory / name).unlink(missing_ok=True)
    if bool(config.nurion.artifacts["remove_successful_work_directory"]):
        shutil.rmtree(campaign / "work" / task_key)
    queue.mark_done(reference, worker_id)


def run_tower_vasp_worker(
    campaign_directory: str | Path,
    worker_id: str,
    tower_config: TowerVaspConfig,
) -> None:
    """누리온 worker 하나가 YAML 한도 안에서 VASP task를 반복 실행한다.

    입력값
    ------
    campaign_directory
        bundle에서 검증·추출된 campaign root.
    worker_id
        PBS worker를 구분하는 path-safe ID.
    tower_config
        bundled YAML에서 한 번 읽은 immutable root 설정.

    기능
    ------
    queue claim → frame 복원 → VASP 입력/실행/파싱 → force 역순서 복원 → artifact/result
    atomic commit → queue terminal 전이를 수행합니다. 계산 실패와 PBS/worker 인프라 중단은
    서로 다른 YAML retry 예산으로 관리하되 모든 재실행은 같은 수치 protocol을 사용합니다.

    주의
    ------
    MPI rank와 deadline은 PBS launcher가 ``ARCAS_TOWER_VASP_MPI_RANKS`` 및
    ``ARCAS_TOWER_VASP_DEADLINE_EPOCH_S``로 명시합니다. 없는 값을 임의 추정하지 않습니다.
    """

    if not isinstance(tower_config, TowerVaspConfig):
        raise TypeError("tower_config must be TowerVaspConfig")
    campaign = Path(campaign_directory).expanduser().resolve()
    repository = VaspValidationRepository.open_existing(campaign)
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(tower_config.nurion.worker["queue_state_shard_count"]),
    )
    runtime = load_campaign_runtime_snapshot(campaign)
    verify_arcas_source_snapshot(str(runtime["arcas_source_directory"]))
    potcar = _read_yaml_mapping(campaign / "provenance/potcar_snapshot.yaml")
    try:
        mpi_ranks = int(os.environ["ARCAS_TOWER_VASP_MPI_RANKS"])
    except (KeyError, ValueError) as exc:
        raise RuntimeError("worker requires integer ARCAS_TOWER_VASP_MPI_RANKS") from exc
    deadline_text = os.environ.get("ARCAS_TOWER_VASP_DEADLINE_EPOCH_S")
    deadline = None if deadline_text is None else float(deadline_text)
    maximum_tasks = int(tower_config.nurion.worker["maximum_tasks_per_worker"])
    minimum_remaining = float(
        tower_config.nurion.worker["minimum_remaining_walltime_s"]
    )
    maximum_calculation_attempts = int(
        tower_config.nurion.worker["maximum_calculation_attempts"]
    )
    maximum_infrastructure_retries = int(
        tower_config.nurion.worker["maximum_infrastructure_retries"]
    )
    execution = _execution_provenance(worker_id, mpi_ranks)

    for _ in range(maximum_tasks):
        if deadline is not None and deadline - time.time() < minimum_remaining:
            return
        reference = queue.claim(
            worker_id,
            execution_provenance=dict(execution),
        )
        if reference is None:
            return
        input_facts: dict[str, Any] = {}
        try:
            _run_claimed_task(
                campaign,
                worker_id,
                reference,
                queue,
                repository,
                tower_config,
                runtime,
                potcar,
                mpi_ranks,
                execution,
                deadline,
                input_facts,
            )
        except Exception as exc:
            run_id = make_run_id(reference.task_id, reference.attempt)
            if isinstance(exc, TowerVaspWorkerError):
                stage = exc.stage
                failure_category = exc.failure_category
                retryable = exc.retryable
                exception_type = exc.original_exception_type
            else:
                stage = "internal"
                failure_category = "internal"
                retryable = False
                exception_type = type(exc).__name__
            failed_reference = reference.after_failure(failure_category)
            failure_key = text_sha256(f"failure:{run_id}")
            # 실패 audit이 저장되지 않았는데 task만 pending/failed로 옮기면 해당 attempt의
            # 원인이 영구히 사라집니다. 따라서 audit commit이 성공한 뒤에만 queue를 옮깁니다.
            # 저장 자체가 실패하면 claim을 남겨 controller lease recovery가 인프라 실패로
            # 회수하도록 합니다.
            repository.write_failure_part(
                failure_key,
                {
                    "campaign_id": tower_config.campaign_id,
                    "stage": stage,
                    "failure_category": failure_category,
                    "task_id": reference.task_id,
                    "frame_id": reference.frame_id,
                    "attempt": reference.attempt,
                    "calculation_failure_count": (
                        failed_reference.calculation_failure_count
                    ),
                    "infrastructure_retry_count": (
                        failed_reference.infrastructure_retry_count
                    ),
                    **execution,
                    "retryable": retryable,
                    "exception_type": exception_type,
                    "message": str(exc),
                    "work_path": (
                        f"work/{text_sha256(reference.task_id)}/"
                        f"attempt-{reference.attempt:02d}"
                    ),
                    **{name: input_facts.get(name) for name in _VASP_INPUT_FACT_NAMES},
                },
            )
            task_work_directory = campaign / "work" / text_sha256(reference.task_id)
            if bool(
                tower_config.nurion.artifacts[
                    "delete_failed_work_directory_after_audit"
                ]
            ):
                shutil.rmtree(task_work_directory, ignore_errors=False)
            elif bool(
                tower_config.nurion.artifacts["delete_failed_stdout_after_audit"]
            ):
                (
                    task_work_directory
                    / f"attempt-{reference.attempt:02d}"
                    / "vasp.stdout"
                ).unlink(missing_ok=True)
            queue.mark_failed(
                reference,
                worker_id,
                retryable=retryable,
                failure_category=failure_category,
                maximum_calculation_attempts=maximum_calculation_attempts,
                maximum_infrastructure_retries=maximum_infrastructure_retries,
                reason=f"{type(exc).__name__}: {exc}",
            )


__all__ = ["run_tower_vasp_worker"]
