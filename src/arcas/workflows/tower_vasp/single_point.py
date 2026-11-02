"""출처를 모르는 ``AtomicStructure`` iterable을 Tower VASP static 계산으로 연결한다."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow as pa
import yaml

from arcas.calculations.calculation_identifiers import (
    CalculationTask,
    make_calculation_id,
    make_run_id,
)
from arcas.calculations.vasp.vasp_inputs import make_right_handed_cell_copy
from arcas.config import file_sha256, text_sha256
from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.tower_vasp.bundle import (
    copy_tower_vasp_snapshot_files,
    create_tower_vasp_bundle,
    create_tower_vasp_result_bundle,
    extract_tower_vasp_bundle,
    find_arcas_git_repository,
    read_clean_arcas_git_identity,
    verify_tower_vasp_bundle,
)
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig

_SINGLE_POINT_CASE_ID = "vasp-single-point"


def _flatten_f64(values: Any) -> list[float]:
    """좌표·cell 배열을 Parquet list column에 맞는 일차원 실수 목록으로 바꾼다."""

    return np.asarray(values, dtype=np.float64).reshape(-1).tolist()


def _prepared_structure(
    structure: AtomicStructure,
    *,
    campaign_id: str,
    tower_config: TowerVaspConfig,
) -> tuple[AtomicStructure, dict[str, Any]]:
    """원본 PBC를 기록하고 계산용 TTT/right-handed 복사본과 저장 row를 만든다.

    workspace가 선택한 구조의 좌표나 tag는 재판정하지 않습니다. VASP bulk-like static
    비교 계약 때문에 계산 복사본의 PBC만 TTT로 만들고, cell basis를 바꿨다면 그 순열을
    명시적으로 보존합니다.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structures must contain only AtomicStructure objects")
    structure.validate()
    if not isinstance(structure.structure_id, str) or not structure.structure_id:
        raise ValueError("Tower VASP structure requires a non-empty structure_id")

    source_atoms = structure.to_atoms()
    source_pbc = tuple(bool(value) for value in source_atoms.pbc)
    source_atoms.set_pbc((True, True, True))
    if not source_atoms.has("atom_index"):
        source_atoms.new_array(
            "atom_index", np.arange(len(source_atoms), dtype=np.int32)
        )
    candidate = AtomicStructure(
        source_atoms,
        structure_id=structure.structure_id,
        metadata=structure.metadata,
    )
    calculation, permutation = make_right_handed_cell_copy(
        candidate,
        tower_config.vasp_protocol,
    )
    atoms = calculation.to_atoms(copy=False)
    atom_indices = np.asarray(atoms.get_array("atom_index"), dtype=np.int32)
    row = {
        "campaign_id": campaign_id,
        # 기존 runtime 명칭은 frame_id이지만 generic campaign에서는 structure_id와 같다.
        "frame_id": structure.structure_id,
        "structure_id": structure.structure_id,
        "atomic_numbers": np.asarray(atoms.numbers, dtype=np.int16).tolist(),
        "atom_indices": atom_indices.tolist(),
        "tags": np.asarray(atoms.get_tags(), dtype=np.int8).tolist(),
        "positions_A": _flatten_f64(atoms.positions),
        "cell_A": _flatten_f64(atoms.cell.array),
        "source_pbc": list(source_pbc),
        "calculation_pbc": [bool(value) for value in atoms.pbc],
        "source_to_calculation_cell_basis_permutation": list(permutation),
        "content_sha256": atoms_fingerprint(atoms),
    }
    return calculation, row


def _task_row(
    structure: AtomicStructure,
    *,
    campaign_id: str,
    tower_config: TowerVaspConfig,
    input_part_reference: str,
) -> dict[str, Any]:
    """구조 하나를 기존 queue가 읽는 공통 VASP task reference로 바꾼다."""

    structure_id = str(structure.structure_id)
    task_id = make_calculation_id(
        structure_id,
        CalculationTask.SINGLE_POINT_WITH_FORCES,
        _SINGLE_POINT_CASE_ID,
        tower_config.vasp_protocol.method_id,
        tower_config.vasp_protocol.protocol_id,
    )
    return {
        "campaign_id": campaign_id,
        "task_id": task_id,
        "run_id": make_run_id(task_id, 1),
        "frame_id": structure_id,
        "vasp_protocol_id": tower_config.vasp_protocol.protocol_id,
        "attempt": 1,
        "input_part_reference": input_part_reference,
    }


def _copy_generic_config_snapshots(
    tower_config: TowerVaspConfig,
    destination: Path,
) -> dict[str, str]:
    """generic campaign이 실제 읽은 설정 파일을 관례 이름으로 byte-exact 복사한다."""

    sources = {
        "campaign.yaml": tower_config.campaign.source_path,
        "hpc_template.yaml": tower_config.hpc.source_path,
        "vasp_protocol.yaml": tower_config.vasp_protocol.source_path,
        "calculation_methods.yaml": tower_config.method_registry.source_path,
    }
    return copy_tower_vasp_snapshot_files(sources, destination)


def _copy_context_files(
    context_files: Mapping[str, str | Path] | None,
    destination: Path,
) -> dict[str, str]:
    """workspace가 정한 논리 이름으로 context 파일을 안전하게 복사한다.

    논리 이름과 원본 파일명을 분리하면 서로 다른 directory에 같은 basename을 가진 파일도
    충돌 없이 보존할 수 있습니다. 절대경로와 ``..``는 bundle 밖 경로를 표현할 수 있으므로
    쓰기 전에 거부합니다.
    """

    hashes: dict[str, str] = {}
    for logical_name, value in (context_files or {}).items():
        if not isinstance(logical_name, str):
            raise TypeError("Tower VASP context logical names must be strings")
        relative = PurePosixPath(logical_name)
        if (
            not logical_name
            or relative.is_absolute()
            or ".." in relative.parts
            or "." in relative.parts
            or logical_name in hashes
        ):
            raise ValueError(
                f"unsafe or duplicate context logical name: {logical_name!r}"
            )
        source = Path(value).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[logical_name] = file_sha256(target)
        if hashes[logical_name] != file_sha256(source):
            raise RuntimeError(
                f"Tower VASP context changed while copying: {logical_name}"
            )
    return hashes


def _source_tree_sha256(repository: Path) -> str:
    """clean checkout의 Git-tracked ``src/arcas`` 파일 집합을 하나의 hash로 요약한다."""

    import subprocess

    completed = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/arcas"],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    paths = tuple(
        Path(value.decode("utf-8")) for value in completed.stdout.split(b"\0") if value
    )
    if not paths:
        raise RuntimeError("Git has no tracked src/arcas files")
    entries = {path.as_posix(): file_sha256(repository / path) for path in paths}
    canonical = "\n".join(f"{name}\0{entries[name]}" for name in sorted(entries))
    return text_sha256(canonical)


def create_tower_vasp_single_point_bundle(
    structures: Iterable[AtomicStructure],
    *,
    campaign_config_path: str | Path,
    output_tgz: str | Path,
    context_files: Mapping[str, str | Path] | None = None,
    hpc_config_path: str | Path | None = None,
) -> Path:
    """임의 ``AtomicStructure`` iterable을 one-pass로 소비해 누리온 bundle을 만든다.

    입력값
    ------
    structures
        서로 다른 ``structure_id``를 가진 구조 iterable. generator도 한 번만 순회합니다.
    campaign_config_path
        campaign ID, method, VASP protocol, Parquet part 크기를 담은 범용 YAML입니다.
    output_tgz
        새 bundle 경로. 기존 파일은 덮어쓰지 않습니다.
    context_files
        ``logical_name -> source path`` mapping입니다. surface/adslab 관계처럼 workspace만
        해석하는 파일을 계산 schema와 섞지 않고 ``context/<logical_name>``에 복사합니다.
    hpc_config_path
        bundle에 넣을 누리온 template YAML. 생략하면 package 기본값을 사용합니다.
    """

    output = Path(output_tgz).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    tower_config = TowerVaspConfig.from_yaml_paths(
        campaign_config_path=campaign_config_path,
        hpc_config_path=hpc_config_path,
    )
    if tower_config.calculation_type != "vasp_single_point":
        raise ValueError("generic bundle requires calculation_type='vasp_single_point'")
    repository_root = find_arcas_git_repository()
    git_identity = read_clean_arcas_git_identity(repository_root)
    source_tree_sha256 = _source_tree_sha256(repository_root)
    arcas_source = {**git_identity, "source_tree_sha256": source_tree_sha256}

    temporary_parent = Path(tempfile.mkdtemp(prefix=".tower-vasp-", dir=output.parent))
    staged = temporary_parent / tower_config.campaign_id
    try:
        repository = VaspValidationRepository.create_new(
            staged,
            structure_source="generic",
            calculation_type="vasp_single_point",
        )
        config_hashes = _copy_generic_config_snapshots(
            tower_config,
            staged / "configs",
        )
        context_hashes = _copy_context_files(context_files, staged / "context")
        rows_per_part = int(tower_config.campaign.prepared_structures_per_part)
        seen: set[str] = set()
        prepared_rows: list[dict[str, Any]] = []
        task_rows: list[dict[str, Any]] = []
        part_index = 0
        task_count = 0

        def flush() -> None:
            """메모리 buffer 하나를 같은 번호의 structure/task part로 원자 저장한다."""

            nonlocal part_index
            if not prepared_rows:
                return
            part_name = f"prepare-{part_index:05d}"
            repository.write_prepared_structures(part_name, prepared_rows)
            repository.write_tasks(part_name, task_rows)
            prepared_rows.clear()
            task_rows.clear()
            part_index += 1

        for source_structure in structures:
            calculation, prepared = _prepared_structure(
                source_structure,
                campaign_id=tower_config.campaign_id,
                tower_config=tower_config,
            )
            structure_id = str(calculation.structure_id)
            if structure_id in seen:
                raise ValueError(f"duplicate Tower VASP structure_id: {structure_id}")
            seen.add(structure_id)
            input_reference = (
                f"inputs/prepared_structures/part-prepare-{part_index:05d}.parquet"
            )
            prepared_rows.append(prepared)
            task_rows.append(
                _task_row(
                    calculation,
                    campaign_id=tower_config.campaign_id,
                    tower_config=tower_config,
                    input_part_reference=input_reference,
                )
            )
            task_count += 1
            if len(prepared_rows) == rows_per_part:
                flush()
        flush()
        if task_count == 0:
            raise ValueError("Tower VASP bundle requires at least one structure")

        write_atomic_yaml(
            staged / "provenance/arcas_git.yaml",
            {"schema_version": 1, **arcas_source},
            replace_existing=False,
        )
        write_atomic_yaml(
            staged / "provenance/input_hashes.yaml",
            {
                "schema_version": 1,
                "configs": config_hashes,
                "context": context_hashes,
            },
            replace_existing=False,
        )
        write_atomic_yaml(
            staged / "manifest.yaml",
            {
                "schema_version": 2,
                "calculation_type": tower_config.calculation_type,
                "campaign_id": tower_config.campaign_id,
                "structure_source": "generic",
                "method_id": tower_config.method.method_id,
                "vasp_protocol_id": tower_config.vasp_protocol.protocol_id,
                "prepared_structure_count": task_count,
                "task_count": task_count,
                "arcas_source": arcas_source,
            },
            replace_existing=False,
        )
        return create_tower_vasp_bundle(staged, output, tower_config)
    finally:
        shutil.rmtree(temporary_parent, ignore_errors=True)


def _validate_raw_task_identity(
    row: Mapping[str, Any],
    task: Mapping[str, Any],
    *,
    campaign_id: str,
) -> None:
    """raw attempt가 자신이 가리키는 campaign·frame의 결과인지 확인한다.

    Worker가 쓴 raw row를 task ID만으로 신뢰하면 다른 campaign이나 frame의 결과가 최종 표에서
    올바른 이름으로 덮여 보일 수 있습니다. 상세 retry 정책은 건드리지 않고, 결과 연결에 필요한
    최소 신원인 campaign과 frame만 task table에 대조합니다.
    """

    if str(row["campaign_id"]) != campaign_id:
        raise ValueError("raw VASP row campaign_id differs from current campaign")
    if str(row["frame_id"]) != str(task["frame_id"]):
        raise ValueError("raw VASP row frame_id differs from its task")


def _normalized_result_rows(
    repository: VaspValidationRepository,
    *,
    campaign_id: str,
    runtime_snapshot_sha256: str,
) -> tuple[dict[str, Any], ...]:
    """상세 성공/실패 attempt를 task당 한 행의 공통 결과로 합친다."""

    tasks = repository.read_tasks().to_pylist()
    task_ids = [str(row["task_id"]) for row in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("generic input contains duplicate task_id values")
    task_by_id = {str(row["task_id"]): row for row in tasks}
    task_id_set = set(task_by_id)
    successes: dict[str, Mapping[str, Any]] = {}
    for row in repository.read_vasp_results().to_pylist():
        task_id = str(row["task_id"])
        if task_id not in task_id_set:
            raise ValueError(f"VASP result references an unknown task: {task_id}")
        if task_id in successes:
            raise ValueError(f"task has duplicate VASP success results: {task_id}")
        _validate_raw_task_identity(
            row,
            task_by_id[task_id],
            campaign_id=campaign_id,
        )
        if str(row["status"]) != "success":
            raise ValueError("raw VASP success row has an unsupported status")
        successes[task_id] = row
    failures: dict[str, Mapping[str, Any]] = {}
    for row in repository.read_failures().to_pylist():
        task_id = str(row["task_id"])
        if task_id not in task_id_set:
            raise ValueError(f"VASP failure references an unknown task: {task_id}")
        _validate_raw_task_identity(
            row,
            task_by_id[task_id],
            campaign_id=campaign_id,
        )
        if task_id not in failures or int(row["attempt"]) > int(
            failures[task_id]["attempt"]
        ):
            failures[task_id] = row
    rows = []
    for task in sorted(tasks, key=lambda item: str(item["frame_id"])):
        task_id = str(task["task_id"])
        success = successes.get(task_id)
        failure = failures.get(task_id)
        if success is None and failure is None:
            raise ValueError(f"terminal task has neither result nor failure: {task_id}")
        terminal_failure = failure if success is None else None
        rows.append(
            {
                "campaign_id": campaign_id,
                "frame_id": str(task["frame_id"]),
                "structure_id": str(task["frame_id"]),
                "task_id": task_id,
                "status": "done" if success is not None else "failed",
                "vasp_e0_eV": None if success is None else success["vasp_e0_eV"],
                "vasp_free_energy_eV": (
                    None if success is None else success["vasp_free_energy_eV"]
                ),
                "forces_eV_A": (
                    None if success is None else success["forces_arcas_order_eV_A"]
                ),
                "electronic_converged": (
                    None if success is None else success["electronic_converged"]
                ),
                "electronic_step_count": (
                    None if success is None else success["electronic_step_count"]
                ),
                "vasp_binary_variant": (
                    terminal_failure["vasp_binary_variant"]
                    if success is None
                    else success["vasp_binary_variant"]
                ),
                "failure_category": (
                    None
                    if terminal_failure is None
                    else terminal_failure["failure_category"]
                ),
                "failure_type": (
                    None
                    if terminal_failure is None
                    else terminal_failure["exception_type"]
                ),
                "failure_message": (
                    None if terminal_failure is None else terminal_failure["message"]
                ),
                "runtime_snapshot_sha256": runtime_snapshot_sha256,
            }
        )
    return tuple(rows)


def _validate_normalized_result_table(
    repository: VaspValidationRepository,
    table: pa.Table,
    *,
    runtime_snapshot_sha256: str,
) -> dict[str, int]:
    """공통 raw table이 모든 입력 구조를 정확히 한 번 설명하는지 검증한다.

    성공/실패의 물리적 의미는 workspace가 해석하지만, 입력과 결과의 1:1 대응 및 nullable
    컬럼 규칙은 범용 Tower VASP 계약입니다. 이 검증을 collect에도 재사용해 전송 후 변조나
    불완전한 finalize를 조용히 받아들이지 않습니다.
    """

    prepared = repository.read_prepared_structures().to_pylist()
    expected_natoms = {
        str(row["structure_id"]): len(row["atomic_numbers"]) for row in prepared
    }
    if len(expected_natoms) != len(prepared):
        raise ValueError("generic prepared structures contain duplicate structure_id")
    prepared_campaign_ids = {str(row["campaign_id"]) for row in prepared}
    if len(prepared_campaign_ids) != 1:
        raise ValueError("generic prepared structures contain mixed campaign IDs")
    tasks = repository.read_tasks().to_pylist()
    task_by_id = {str(row["task_id"]): row for row in tasks}
    if len(task_by_id) != len(tasks):
        raise ValueError("generic input contains duplicate task_id values")
    task_campaign_ids = {str(row["campaign_id"]) for row in tasks}
    if task_campaign_ids != prepared_campaign_ids:
        raise ValueError("generic task and prepared structure campaign IDs differ")
    task_frame_ids = {str(row["frame_id"]) for row in tasks}
    if task_frame_ids != set(expected_natoms):
        raise ValueError("generic task frame IDs and prepared structure IDs differ")
    rows = table.to_pylist()
    result_ids = [str(row["structure_id"]) for row in rows]
    if len(result_ids) != len(set(result_ids)) or set(result_ids) != set(
        expected_natoms
    ):
        raise ValueError("normalized results and prepared structure IDs differ")
    result_task_ids = [str(row["task_id"]) for row in rows]
    if len(result_task_ids) != len(set(result_task_ids)) or set(result_task_ids) != set(
        task_by_id
    ):
        raise ValueError("normalized result task IDs and input task IDs differ")
    counts = {"done": 0, "failed": 0, "total": len(rows)}
    for row in rows:
        structure_id = str(row["structure_id"])
        task = task_by_id[str(row["task_id"])]
        if str(row["frame_id"]) != structure_id:
            raise ValueError("normalized frame_id must equal structure_id")
        if str(task["frame_id"]) != structure_id:
            raise ValueError("normalized result frame_id differs from its task")
        if str(row["campaign_id"]) != str(task["campaign_id"]):
            raise ValueError("normalized result campaign_id differs from its task")
        if row["runtime_snapshot_sha256"] != runtime_snapshot_sha256:
            raise ValueError("normalized result runtime snapshot hash differs")
        status = str(row["status"])
        if status not in {"done", "failed"}:
            raise ValueError(f"unsupported normalized result status: {status!r}")
        counts[status] += 1
        energy_values = (row["vasp_e0_eV"], row["vasp_free_energy_eV"])
        if status == "done":
            if (
                any(value is None for value in energy_values)
                or row["forces_eV_A"] is None
            ):
                raise ValueError("done normalized result is missing energy or forces")
            if len(row["forces_eV_A"]) != 3 * expected_natoms[structure_id]:
                raise ValueError("done normalized force count differs from atom count")
            if any(
                row[name] is not None
                for name in ("failure_category", "failure_type", "failure_message")
            ):
                raise ValueError("done normalized result contains failure fields")
        else:
            if any(value is not None for value in (*energy_values, row["forces_eV_A"])):
                raise ValueError("failed normalized result contains VASP values")
            if any(
                row[name] is None
                for name in ("failure_category", "failure_type", "failure_message")
            ):
                raise ValueError("failed normalized result is missing failure fields")
    return counts


def _normalized_terminal_task_ids(
    table: pa.Table,
) -> dict[str, frozenset[str]]:
    """검증된 normalized table의 성공·실패 task ID 집합을 반환한다."""

    rows = table.to_pylist()
    return {
        status: frozenset(
            str(row["task_id"]) for row in rows if str(row["status"]) == status
        )
        for status in ("done", "failed")
    }


def finalize_tower_vasp_single_point_campaign(
    campaign_directory: str | Path,
    tower_config: TowerVaspConfig,
) -> Path:
    """terminal generic campaign을 공통 raw table과 검증된 result tgz로 고정한다.

    입력은 누리온 campaign directory와 시작 시 한 번 읽은 immutable config입니다. 모든 task가
    done/failed인지, queue 등록과 input task가 같은지, 성공 force 수가 원자 수와 맞는지를
    검사합니다. 성공과 최종 실패를 task당 한 행으로 정규화한 뒤 artifact와 함께 result tgz를
    반환합니다. 완료된 campaign에 다시 호출하면 기록된 SHA256을 확인하고 같은 파일을
    재사용하며 기존 결과를 덮어쓰지 않습니다.
    """

    from arcas.workflows.tower_vasp.engine.task_queue import TowerVaspFileQueue

    if tower_config.calculation_type != "vasp_single_point":
        raise ValueError("single-point finalize received a different calculation_type")
    campaign = Path(campaign_directory).expanduser().resolve()
    repository = VaspValidationRepository.open_existing(campaign)
    queue = TowerVaspFileQueue(
        campaign,
        shard_count=int(tower_config.hpc.worker["queue_state_shard_count"]),
    )
    terminal_task_ids = queue.validate_terminal_task_ids()
    counts = {
        "pending": 0,
        "claimed": 0,
        "done": len(terminal_task_ids["done"]),
        "failed": len(terminal_task_ids["failed"]),
        "total": len(terminal_task_ids["done"]) + len(terminal_task_ids["failed"]),
    }
    tasks = repository.read_tasks()
    if tasks.num_rows == 0 or tasks.num_rows != counts["total"]:
        raise ValueError("queue task count does not match generic input task table")
    task_ids = [str(value) for value in tasks["task_id"].to_pylist()]
    registration = yaml.safe_load(queue.registration_path.read_text(encoding="utf-8"))
    if (
        not isinstance(registration, dict)
        or len(task_ids) != len(set(task_ids))
        or registration.get("task_count") != len(task_ids)
        or registration.get("task_ids_sha256")
        != text_sha256("\n".join(sorted(task_ids)))
    ):
        raise ValueError("queue registration and generic input task IDs differ")
    runtime_path = campaign / "provenance/runtime_snapshot.yaml"
    if not runtime_path.is_file():
        raise FileNotFoundError(runtime_path)
    result_part = campaign / "results/single_point_results/part-finalize.parquet"
    if not result_part.is_file():
        rows = _normalized_result_rows(
            repository,
            campaign_id=tower_config.campaign_id,
            runtime_snapshot_sha256=file_sha256(runtime_path),
        )
        if len(rows) != counts["done"] + counts["failed"]:
            raise ValueError(
                "normalized result count differs from terminal queue count"
            )
        if sum(row["status"] == "done" for row in rows) != counts["done"]:
            raise ValueError("normalized done count differs from terminal queue count")
        if sum(row["status"] == "failed" for row in rows) != counts["failed"]:
            raise ValueError(
                "normalized failed count differs from terminal queue count"
            )
        repository.write_single_point_results("finalize", rows)
    normalized_table = repository.read_single_point_results()
    normalized_counts = _validate_normalized_result_table(
        repository,
        normalized_table,
        runtime_snapshot_sha256=file_sha256(runtime_path),
    )
    if normalized_counts != {
        "done": counts["done"],
        "failed": counts["failed"],
        "total": counts["total"],
    }:
        raise ValueError("normalized result status counts differ from terminal queue")
    if _normalized_terminal_task_ids(normalized_table) != terminal_task_ids:
        raise ValueError("normalized result task states differ from terminal queue")

    result_bundle = campaign.parent / f"{campaign.name}_result.tgz"
    finalization_path = campaign / "finalization.yaml"
    if finalization_path.is_file():
        state = yaml.safe_load(finalization_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict)
            or state.get("status") != "complete"
            or not result_bundle.is_file()
            or state.get("result_bundle_sha256") != file_sha256(result_bundle)
        ):
            raise ValueError("Tower VASP finalization state is inconsistent")
        return result_bundle
    if result_bundle.is_file():
        # Archive 생성 직후 controller가 종료되면 finalization.yaml만 없을 수 있습니다.
        # 완성 archive를 다시 검증해 재사용하며 같은 900 GB artifact를 다시 만들지 않습니다.
        collected = collect_tower_vasp_single_point_results(result_bundle)
        if collected.num_rows != counts["total"]:
            raise ValueError("existing result bundle task count differs from campaign")
    else:
        create_tower_vasp_result_bundle(campaign, result_bundle, tower_config)
    write_atomic_yaml(
        finalization_path,
        {
            "schema_version": 1,
            "status": "complete",
            "result_bundle_path": str(result_bundle),
            "result_bundle_sha256": file_sha256(result_bundle),
            "task_counts": counts,
        },
        replace_existing=False,
    )
    return result_bundle


def collect_tower_vasp_single_point_results(
    result_bundle_or_directory: str | Path,
) -> pa.Table:
    """result tgz 또는 푼 campaign에서 task당 공통 raw 결과 table을 읽는다.

    tgz는 임시 directory에 안전하게 풀고 전체 checksum을 먼저 검증합니다. 반환 Arrow table은
    입력 ``structure_id``마다 정확히 한 행을 가지며 status, E0/free energy, raw force,
    electronic convergence와 최종 실패 요약을 담습니다. adsorption energy 같은 구조 사이
    물리식은 계산하지 않으며 호출 workspace가 context table과 join해 해석합니다.
    """

    source = Path(result_bundle_or_directory).expanduser().resolve()
    if source.is_dir():
        verify_tower_vasp_bundle(source, allow_runtime_files=True)
        repository = VaspValidationRepository.open_existing(source)
        table = repository.read_single_point_results()
        runtime = source / "provenance/runtime_snapshot.yaml"
        if not runtime.is_file():
            raise FileNotFoundError(runtime)
        _validate_normalized_result_table(
            repository,
            table,
            runtime_snapshot_sha256=file_sha256(runtime),
        )
        return table
    if not source.is_file():
        raise FileNotFoundError(source)
    temporary = Path(tempfile.mkdtemp(prefix=".tower-vasp-collect-"))
    try:
        campaign = extract_tower_vasp_bundle(source, temporary)
        repository = VaspValidationRepository.open_existing(campaign)
        table = repository.read_single_point_results()
        runtime = campaign / "provenance/runtime_snapshot.yaml"
        if not runtime.is_file():
            raise FileNotFoundError(runtime)
        _validate_normalized_result_table(
            repository,
            table,
            runtime_snapshot_sha256=file_sha256(runtime),
        )
        return table
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


__all__ = [
    "collect_tower_vasp_single_point_results",
    "create_tower_vasp_single_point_bundle",
    "finalize_tower_vasp_single_point_campaign",
]
