"""Native VASP endpoint→ordinary→CI orchestration. 물리 공식과 scheduler는 재사용한다."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Mapping

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.io import read, write

from arcas.adsorption.adsorption_config import AdsorptionAnomalyConfig, BondPolicy
from arcas.adsorption.anomalies import check_reaction
from arcas.calculations.neb.execution import relax_idpp
from arcas.calculations.neb.validation import (
    _mic_displacement,
    endpoint_mobile_displacement,
    prepare_band,
    validate_band,
)
from arcas.calculations.vasp.neb_inputs import write_band, write_endpoint
from arcas.calculations.vasp.neb_parser import read_band
from arcas.calculations.vasp.neb_results import BandFrame, StageResult
from arcas.calculations.vasp.neb_validation import check_band
from arcas.calculations.vasp.vasp_inputs import make_right_handed_cell_copy
from arcas.calculations.vasp.vasp_parser import read_endpoint, read_frames, read_steps
from arcas.calculations.vasp.vasp_results import IonicFrame
from arcas.calculations.vasp.vasp_runner import run_vasp, vasp_command
from arcas.config.checksums import file_sha256, text_sha256
from arcas.config.loader import config_root, load_yaml_mapping
from arcas.properties.property_config import ReactionPathConfig
from arcas.properties.reaction_path import analyze_reaction_path
from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.vasp_neb_repository import BandRepository
from arcas.storage.vasp_validation_repository import VaspValidationRepository
from arcas.structures.base import AtomicStructure
from arcas.workflows.reaction_path_report import export_report
from arcas.workflows.tower_vasp.bundle import (
    copy_arcas_source_snapshot,
    find_arcas_git_repository,
    read_clean_arcas_git_identity,
    verify_arcas_source_snapshot,
)
from arcas.workflows.tower_vasp.configuration import (
    TowerVaspConfig,
    load_campaign_runtime_snapshot,
    runtime_for_queue,
)
from arcas.workflows.tower_vasp.engine.scheduler import scheduler_for
from arcas.workflows.tower_vasp.engine.task_queue import (
    TowerVaspFileQueue,
    TowerVaspTaskReference,
)


def _plain(value):
    """immutable 설정을 YAML에 고정하되 caller 객체를 수정하지 않는다."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# 구조 하나가 allocation 전체 rank를 쓰는 task. band 단계와 다른 NCORE/KPAR(single_structure)를 받는다.
SINGLE_STRUCTURE_TASK_KINDS = frozenset({"endpoint_relaxation", "force_validation"})


def _hash(value) -> str:
    """물리·구조·단계 identity를 각각 정규화한 값으로 식별한다."""
    return text_sha256(
        json.dumps(
            _plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )


def _cases(campaign):
    return load_yaml_mapping(Path(campaign) / "inputs/neb_cases.yaml")["cases"]


def _case(campaign, band_id):
    values = [row for row in _cases(campaign) if row["candidate_id"] == band_id]
    if len(values) != 1:
        raise ValueError("missing/duplicate native band ID")
    return values[0]


def _task_id(band, stage):
    return band + "--" + stage


def _indices(values, n, name):
    if (
        not isinstance(values, (tuple, list))
        or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 or x >= n
            for x in values
        )
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"invalid {name}")
    return set(values)


def prepare_neb(config_path, campaign_directory, *, hpc_config_path=None) -> Path:
    """승인된 source를 복사·검증하고 native task DAG와 배포 입력을 만든다.

    입력값/기능
    -----------
    계산·PBS 제출은 하지 않습니다. original endpoint bytes와 normalized trajectory를 별도 보존합니다.
    반환값
    ------
    새 campaign root. clean source guard가 끝난 후에만 release snapshot을 묶습니다.
    오류/주의
    ---------
    미승인 source 변경, 모호한 원자 대응, lower-layer 이동은 준비 단계에서 거부합니다.
    """
    config = TowerVaspConfig.from_yaml_paths(
        campaign_config_path=config_path, hpc_config_path=hpc_config_path
    )
    if config.neb is None:
        raise ValueError("prepare_neb requires native NEB campaign")
    settings = config.neb.document["calculation"]["neb"]
    if (
        settings["seed_policy"] != "regenerate_idpp_from_dft_endpoints"
        or settings["interpolation"]["apply_to_supplied_seed"]
    ):
        raise ValueError(
            "supplied-seed interpolation is not supported in native v1; use verified parent_band for deferred CI"
        )
    if not config.neb.document["validation"]["require_reaction_identity"]:
        raise ValueError("native v1 requires explicit reaction identity validation")
    repository_path = find_arcas_git_repository()
    identity = read_clean_arcas_git_identity(repository_path)
    source = config.neb.document["source"]
    if source["manifest"] is None:
        raise ValueError("source.manifest is required")
    manifest_path = config.neb.resolve(source["manifest"])
    manifest = load_yaml_mapping(manifest_path)
    rows = manifest.get("candidates")
    if not isinstance(rows, list) or not rows:
        raise ValueError("endpoint manifest requires candidates list")
    if config.neb.parent is not None and len(rows) != 1:
        raise ValueError("one external parent identifies exactly one candidate")
    repository = VaspValidationRepository.create_new(
        campaign_directory, structure_source="generic", calculation_type="vasp_neb"
    )
    root = repository.campaign_directory
    # worker의 ARCAS_CONFIG_ROOT가 campaign/configs를 보므로 공통 YAML도 함께 pin합니다.
    shutil.copytree(config_root(), root / "configs", dirs_exist_ok=True)
    configs = root / "configs"
    resolved = _plain(config.neb.document)
    shutil.copyfile(config.vasp_protocol.source_path, configs / "vasp_protocol.yaml")
    shutil.copyfile(
        config.method_registry.source_path, configs / "calculation_methods.yaml"
    )
    shutil.copyfile(config.hpc.source_path, configs / "hpc_template.yaml")
    (root / "inputs/neb_sources").mkdir(parents=True, exist_ok=True)
    cases = []
    tasks = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("candidate must be a mapping")
        if any(key in row for key in ("seed", "seed_path", "initial_band")):
            raise ValueError(
                "supplied seed is not supported in native v1; use verified parent_band"
            )
        candidate = str(row.get("candidate_id", ""))
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", candidate)
            or candidate in seen
        ):
            raise ValueError("candidate IDs must be unique safe identifiers")
        seen.add(candidate)
        material = str(row.get("material", ""))
        if not material or (source["elements"] and material not in source["elements"]):
            raise ValueError("candidate material not in declared source elements")
        folder = root / "inputs/neb_sources" / candidate
        folder.mkdir()
        endpoints = []
        hashes = {}
        paths = {}
        for state in ("initial", "final"):
            path = Path(str(row[state])).expanduser()
            if not path.is_absolute():
                path = (manifest_path.parent / path).resolve()
            expected = row.get(state + "_sha256")
            digest = file_sha256(path)
            if not isinstance(expected, str) or digest != expected:
                raise ValueError(f"{candidate} {state} source SHA mismatch")
            target = folder / (state + ".source" + path.suffix)
            shutil.copyfile(path, target)
            atoms = read(path, index=-1)
            if not isinstance(atoms, Atoms) or len(atoms) == 0:
                raise ValueError("empty/invalid endpoint")
            endpoints.append(atoms)
            hashes[state] = digest
        initial, final = endpoints
        n = len(initial)
        uids = row.get("atom_uids")
        if (
            not isinstance(uids, list)
            or len(uids) != n
            or len(set(uids)) != n
            or any(not isinstance(uid, str) or not uid for uid in uids)
        ):
            raise ValueError("explicit unique atom_uids are required")
        if not np.array_equal(initial.numbers, final.numbers):
            raise ValueError("IS/FS require identical atom correspondence")
        ads = _indices(row.get("adsorbate_indices"), n, "adsorbate_indices")
        surface = _indices(row.get("surface_indices", []), n, "surface_indices")
        if not ads or ads & surface:
            raise ValueError("adsorbate and surface indices must be nonempty/disjoint")
        relax_surface = resolved["calculation"]["surface_relaxation"]["enabled"]
        if relax_surface and not surface:
            raise ValueError("surface relaxation requires explicit surface_indices")
        mobile = ads | (surface if relax_surface else set())
        fixed = set(range(n)) - mobile
        if (
            row.get("fixed_indices") is not None
            and _indices(row["fixed_indices"], n, "fixed_indices") != fixed
        ):
            raise ValueError("fixed_indices conflict with surface relaxation policy")
        for state, atoms in zip(("initial", "final"), endpoints):
            atoms = atoms.copy()
            atoms.calc = None
            tags = np.zeros(n, dtype=int)
            tags[list(surface)] = 1
            tags[list(ads)] = 2
            atoms.set_tags(tags)
            atoms.set_array("atom_uid", np.asarray(uids, dtype=str))
            atoms.set_constraint(FixAtoms(indices=sorted(fixed)))
            structure, permutation = make_right_handed_cell_copy(
                AtomicStructure(atoms), config.vasp_protocol
            )
            atoms = structure.to_atoms()
            if state == "initial":
                initial = atoms
            else:
                final = atoms
            target = folder / (state + ".traj")
            write(target, atoms, format="traj")
            paths[state] = str(target.relative_to(root))
        mask = [i in mobile for i in range(n)]
        prepare_band(initial, final, config=config.neb.geometry(), mobility_mask=mask)
        # FS의 흡착종이 절단 자리에서 멀리 가 있으면 밴드가 표면 이동까지 담아야 해 수렴하지 못한다
        # (한강 v3h). 거부하지 않고 경고와 기록만 남겨 사용자가 FS 정의를 다시 보게 한다.
        displacement = endpoint_mobile_displacement(
            initial, final, mobility_mask=np.asarray(mask)
        )
        threshold = config.neb.band.endpoint_displacement_warning_A
        moved_uid = uids[displacement["atom_index"]]
        exceeds = threshold is not None and displacement["maximum_A"] > threshold
        if exceeds:
            warnings.warn(
                f"{candidate}: IS→FS mobile displacement {displacement['maximum_A']:.2f} Å "
                f"({moved_uid}) exceeds {threshold:.2f} Å; the band must also describe "
                "surface migration and may not converge. Consider a local dissociated FS.",
                UserWarning,
                stacklevel=2,
            )
        item = {
            "candidate_id": candidate,
            "material": material,
            "initial": paths["initial"],
            "final": paths["final"],
            "source_hashes": hashes,
            "atom_uids": uids,
            "numbers": initial.numbers.tolist(),
            "cell": initial.cell.array.tolist(),
            "pbc": initial.pbc.tolist(),
            "mobility_mask": mask,
            "adsorbate_indices": sorted(ads),
            "surface_indices": sorted(surface),
            "endpoint_displacement": {
                "maximum_A": displacement["maximum_A"],
                "atom_uid": moved_uid,
                "warning_threshold_A": threshold,
                "exceeds_threshold": exceeds,
            },
            "geometry_identity": _hash(
                {
                    "uids": uids,
                    "numbers": initial.numbers.tolist(),
                    "cell": initial.cell.array.tolist(),
                    "pbc": initial.pbc.tolist(),
                    "mask": mask,
                    "source": hashes,
                    "images": config.neb.band.n_images_total,
                }
            ),
        }
        if row.get("reaction_policy") is not None:
            item["reaction_policy"] = _plain(row["reaction_policy"])
        cases.append(item)
        stages = []
        if config.neb.parent is None:
            stages.extend(
                [
                    ("endpoint_initial", "endpoint_relaxation", []),
                    ("endpoint_final", "endpoint_relaxation", []),
                ]
            )
            stages.append(
                (
                    "ordinary",
                    "ordinary_neb",
                    [
                        _task_id(candidate, "endpoint_initial"),
                        _task_id(candidate, "endpoint_final"),
                    ],
                )
            )
        else:
            parent = config.neb.parent
            parent_repo = BandRepository(parent.repository)
            document = parent_repo.read(parent.commit_id)
            path = parent_repo.directory / "commits" / (parent.commit_id + ".yaml")
            if (
                file_sha256(path) != parent.manifest_sha256
                or document["stage_id"] != "ordinary"
                or not document["snapshot"].get("parent_eligible")
            ):
                raise ValueError(
                    "external parent must be an eligible immutable ordinary commit"
                )
            parent_path = folder / "ordinary_parent.yaml"
            shutil.copyfile(path, parent_path)
            item["parent_document"] = str(parent_path.relative_to(root))
            captured = []
            for index, commit in enumerate(document["snapshot"]["endpoint_refs"]):
                # 반환값은 쓰지 않아도 원본 endpoint 무결성 확인은 생략하지 않는다.
                parent_repo.read(commit)
                endpoint_file = parent_repo.directory / "commits" / (commit + ".yaml")
                target = folder / ("ordinary_endpoint_" + str(index) + ".yaml")
                shutil.copyfile(endpoint_file, target)
                captured.append(
                    {
                        "path": str(target.relative_to(root)),
                        "commit_id": commit,
                        "sha256": file_sha256(target),
                    }
                )
            item["parent_endpoints"] = captured
            stages.append(("ordinary_parent", "parent_import", []))
        if config.neb.band.climbing.enabled:
            stages.append(
                (
                    "climbing",
                    "climbing_neb",
                    [
                        _task_id(
                            candidate,
                            "ordinary"
                            if config.neb.parent is None
                            else "ordinary_parent",
                        )
                    ],
                )
            )
            stages.append(
                (
                    "force_validation",
                    "force_validation",
                    [_task_id(candidate, "climbing")],
                )
            )
        for stage, kind, parents in stages:
            task = _task_id(candidate, stage)
            tasks.append(
                {
                    "campaign_id": config.campaign_id,
                    "task_id": task,
                    "run_id": task + "--attempt-1",
                    "frame_id": candidate,
                    "vasp_protocol_id": config.vasp_protocol.protocol_id,
                    "attempt": 1,
                    "input_part_reference": "inputs/neb_cases.yaml",
                    "task_kind": kind,
                    "band_id": candidate,
                    "stage_id": stage,
                    "parent_task_ids": parents,
                }
            )
    policy = resolved["validation"].get("reaction_rules_config")
    if policy is not None:
        source_policy = config.neb.resolve(policy)
        shutil.copyfile(source_policy, configs / "reaction_rules.yaml")
        resolved["validation"]["reaction_rules_config"] = "reaction_rules.yaml"
    if (
        resolved["validation"]["require_reaction_identity"]
        and policy is None
        and any("reaction_policy" not in row for row in cases)
    ):
        raise ValueError(
            "each candidate requires reaction_policy or reaction_rules_config"
        )
    resolved["source"]["manifest"] = "../inputs/neb_cases.yaml"
    resolved["calculation"]["vasp_protocol_config"] = "vasp_protocol.yaml"
    if config.neb.parent is not None:
        # 원본 parent 참조는 provenance에 남기고 로더용 경로만 안전한 campaign 내부로 옮깁니다.
        resolved["parent_band"]["repository"] = ".."
    write_atomic_yaml(configs / "campaign.yaml", resolved, replace_existing=False)
    write_atomic_yaml(
        root / "inputs/neb_cases.yaml",
        {"schema_version": 1, "cases": cases},
        replace_existing=False,
    )
    repository.write_tasks("neb", tasks)
    copy_arcas_source_snapshot(
        repository_path,
        root / "provenance/arcas_source",
        expected_commit=identity["commit"],
    )
    source_snapshot = load_yaml_mapping(root / "provenance/arcas_source_snapshot.yaml")
    if source_snapshot["commit"] != identity["commit"]:
        raise ValueError(
            "native source snapshot commit differs from clean Git identity"
        )
    identity = {**identity, "source_tree_sha256": source_snapshot["source_tree_sha256"]}
    write_atomic_yaml(
        root / "provenance/arcas_git.yaml",
        {"schema_version": 1, **identity},
        replace_existing=False,
    )
    write_atomic_yaml(
        root / "provenance/input_hashes.yaml",
        {
            "schema_version": 1,
            "configs": {
                str(path.relative_to(root)): file_sha256(path)
                for path in configs.rglob("*.yaml")
            },
            "endpoint_manifest_sha256": file_sha256(manifest_path),
        },
        replace_existing=False,
    )
    write_atomic_yaml(
        root / "manifest.yaml",
        {
            "schema_version": 3,
            "calculation_type": "vasp_neb",
            "campaign_id": config.campaign_id,
            "structure_source": "generic",
            "method_id": config.method.method_id,
            "vasp_protocol_id": config.vasp_protocol.protocol_id,
            "task_count": len(tasks),
            "candidate_count": len(cases),
            "arcas_source": identity,
            "surface_relaxation": resolved["calculation"]["surface_relaxation"],
        },
        replace_existing=False,
    )
    return root


def register_neb(campaign, config):
    """기존 queue에 한 번 고정한 native DAG를 멱등 등록한다."""
    repository = VaspValidationRepository.open_existing(campaign)
    queue = TowerVaspFileQueue(
        campaign, shard_count=int(config.hpc.worker["queue_state_shard_count"])
    )
    references = []
    names = set(TowerVaspTaskReference.__dataclass_fields__)
    for row in repository.read_tasks().to_pylist():
        references.append(
            TowerVaspTaskReference(
                **{
                    key: row[key]
                    for key in names
                    if key in row and row[key] is not None
                }
            )
        )
    queue.register(references)
    return queue.counts()


def neb_symbols(campaign):
    """POTCAR preflight가 필요한 실제 원소 집합만 반환한다."""
    from ase.data import chemical_symbols

    return tuple(
        sorted(
            {chemical_symbols[n] for row in _cases(campaign) for n in row["numbers"]}
        )
    )


def _manifest_binaries_by_queue(document, queue_names):
    """capability manifest(schema 1·2)를 queue 이름 → variant → record 모양으로 읽는다.

    schema 1(``binaries``)은 누리온처럼 모든 queue가 같은 실행파일을 쓰는 site의 manifest이며
    enabled queue 전부에 같은 record를 적용한다. schema 2(``binaries_by_queue``)는 queue마다
    다른 아키텍처의 실행파일(한강 CPU/GPU)을 따로 증명한다.
    """
    schema = document.get("schema_version")
    if schema == 1 and isinstance(document.get("binaries"), dict):
        return {name: document["binaries"] for name in queue_names}
    if schema == 2 and isinstance(document.get("binaries_by_queue"), dict):
        return {
            str(name): values for name, values in document["binaries_by_queue"].items()
        }
    raise ValueError("invalid VTST capability manifest")


def check_capabilities(campaign, config, vasp_binaries_by_queue):
    """실행하지 않고 queue별 binary hash와 실제 VTST probe 증거를 교차 검증한다.

    입력값
    ------
    vasp_binaries_by_queue
        preflight가 해석한 ``{queue_name: {variant: {"path", "sha256"}}}``.

    주의
    ----
    사용자/site가 만든 capability_manifest가 없으면 제출을 막습니다. 파일명만으로 VTST를 추정하지 않습니다.
    """
    value = config.hpc.neb["capability_manifest"]
    if value is None:
        raise ValueError("verified VTST capability_manifest is required")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = (config.hpc.source_path.parent / path).resolve()
    document = load_yaml_mapping(path)
    by_queue = _manifest_binaries_by_queue(document, tuple(vasp_binaries_by_queue))
    verified_by_queue = {}
    for queue_name, vasp_binaries in vasp_binaries_by_queue.items():
        records = by_queue.get(queue_name)
        if not isinstance(records, dict):
            raise ValueError(f"VTST capability manifest lacks queue {queue_name!r}")
        for variant, actual in vasp_binaries.items():
            record = records.get(variant)
            if (
                not isinstance(record, dict)
                or record.get("path") != actual["path"]
                or record.get("sha256") != actual["sha256"]
            ):
                raise ValueError("VTST capability binary identity mismatch")
            if (
                record.get("vtst_verified") is not True
                or record.get("ordinary_verified") is not True
                or record.get("climbing_verified") is not True
            ):
                raise ValueError("ordinary and climbing VTST probes must be verified")
            proofs = record.get("evidence_files")
            if not isinstance(proofs, list) or not proofs:
                raise ValueError(
                    "native capability requires hashed probe output evidence"
                )
            for proof in proofs:
                source = Path(str(proof["path"]))
                if not source.is_absolute():
                    source = (path.parent / source).resolve()
                if file_sha256(source) != proof["sha256"]:
                    raise ValueError("VTST probe evidence changed")
        verified_by_queue[queue_name] = records
    output = {
        "schema_version": 2,
        "manifest_sha256": file_sha256(path),
        "binaries_by_queue": verified_by_queue,
    }
    target = Path(campaign) / "provenance/neb_capabilities.yaml"
    if target.exists():
        if load_yaml_mapping(target) != output:
            raise ValueError("native capability proof is immutable for this campaign")
    else:
        write_atomic_yaml(target, output, replace_existing=False)
    return output


def _frame(value):
    return value if isinstance(value, IonicFrame) else IonicFrame(**value)


def _band_frame(value):
    return BandFrame(
        value["step"],
        tuple(_frame(v) for v in value["images"]),
        tuple(value["endpoint_refs"]),
    )


def _restore(frame, order):
    """input record의 공통 순열만 사용해 좌표와 힘을 함께 복원한다."""
    positions = np.empty_like(np.asarray(frame.positions, dtype=float))
    forces = np.empty_like(np.asarray(frame.forces, dtype=float))
    positions[list(order)] = frame.positions
    forces[list(order)] = frame.forces
    native = None
    if frame.native_positions is not None:
        native = np.empty_like(np.asarray(frame.native_positions, dtype=float))
        native[list(order)] = frame.native_positions
        native = tuple(map(tuple, native))
    return replace(
        frame,
        positions=tuple(map(tuple, positions)),
        forces=tuple(map(tuple, forces)),
        native_positions=native,
    )


def _sorted(frame, order):
    native = (
        None
        if frame.native_positions is None
        else tuple(map(tuple, np.asarray(frame.native_positions)[list(order)]))
    )
    return replace(
        frame,
        positions=tuple(map(tuple, np.asarray(frame.positions)[list(order)])),
        forces=tuple(map(tuple, np.asarray(frame.forces)[list(order)])),
        native_positions=native,
    )


def _canonical(result, order):
    frames = tuple(
        BandFrame(
            frame.step,
            tuple(_restore(image, order) for image in frame.images),
            frame.endpoint_refs,
        )
        for frame in result.frames
    )
    final = BandFrame(
        result.frame.step,
        tuple(_restore(image, order) for image in result.frame.images),
        result.frame.endpoint_refs,
    )
    return replace(result, frame=final, frames=frames)


def _native_frame(frame, case, reference, config):
    """native 출력 좌표를 기준 구조의 주기 표현으로 되돌린다.

    고정 원자는 기준 좌표로 복원하고(출력 정밀도 안에서만), mobile 원자는 기준 좌표에
    대한 최소 이미지(MIC) 변위만 남긴다. VASP는 CONTCAR/OUTCAR를 쓸 때 원자를 [0,1)로
    wrap하므로, 이를 그대로 두면 IS와 FS에서 다르게 wrap된 표면 원자가 band 보간 때 셀을
    가로질러 이동한다(한강 Cu/Au 2026-11-03). MIC 변위가
    ``native_unwrap_maximum_displacement_A``를 넘으면 unwrap이 모호하므로 거부한다.
    원문 좌표는 ``native_positions``에 그대로 남긴다.
    """
    raw = np.asarray(
        frame.native_positions
        if frame.native_positions is not None
        else frame.positions,
        dtype=float,
    )
    mask = np.asarray(case["mobility_mask"])
    if (
        raw.shape != reference.positions.shape
        or not np.isfinite(raw).all()
        or mask.dtype != bool
        or mask.shape != (len(reference),)
    ):
        raise ValueError("invalid native coordinate record")
    if not np.array_equal(np.asarray(case.get("pbc", reference.pbc)), reference.pbc):
        raise ValueError("native reference PBC differs from case")
    if frame.cell is None:
        raise ValueError("native cell evidence is missing before coordinate comparison")
    cell = np.asarray(frame.cell, dtype=float)
    if (
        cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or not np.allclose(
            cell, reference.cell.array, rtol=0, atol=config.neb.band.cell_tolerance_A
        )
    ):
        raise ValueError("native cell changed before coordinate comparison")
    fixed = ~mask
    delta = _mic_displacement(
        raw[fixed],
        reference.positions[fixed],
        cell=reference.cell.array,
        pbc=reference.pbc,
    )
    if not np.allclose(
        delta, 0, rtol=0, atol=config.neb.band.native_output_position_tolerance_A
    ):
        raise ValueError(
            "native output moved fixed atoms beyond printed-coordinate tolerance"
        )
    positions = raw.copy()
    positions[fixed] = reference.positions[fixed]
    limit = float(config.neb.band.native_unwrap_maximum_displacement_A)
    periodic_lengths = reference.cell.lengths()[np.asarray(reference.pbc, dtype=bool)]
    if periodic_lengths.size and limit >= 0.5 * float(periodic_lengths.min()):
        raise ValueError(
            "native_unwrap_maximum_displacement_A must be below half the shortest "
            "periodic cell vector for an unambiguous minimum image"
        )
    mobile_delta = _mic_displacement(
        raw[mask],
        reference.positions[mask],
        cell=reference.cell.array,
        pbc=reference.pbc,
    )
    if mobile_delta.size and np.linalg.norm(mobile_delta, axis=1).max() > limit:
        raise ValueError(
            "native output moved a mobile atom beyond native_unwrap_maximum_displacement_A"
        )
    positions[mask] = reference.positions[mask] + mobile_delta
    return replace(
        frame,
        positions=tuple(map(tuple, positions)),
        native_positions=tuple(map(tuple, raw)),
    )


def _native_result(result, case, references, config):
    """이미지별 입력 구조에서 출발해, ionic step 순서대로 직전 복원 좌표를 기준으로 unwrap한다.

    band 이미지는 반응 경로를 따라 서로 수 Å 떨어져 있어(OOH 절단에서 O는 IS 대비 3–4 Å
    이동) IS 하나를 기준으로 삼으면 정상 출력도 ``native_unwrap_maximum_displacement_A``를
    넘는다(한강 Pd ordinary 2026-11-04). 이미지마다 자기 입력 구조를 첫 기준으로 쓰고 step마다
    직전 step의 복원 좌표로 기준을 옮기면 비교 대상은 한 ionic step의 이동뿐이므로 한도가
    충분하고, wrap 분기는 입력 이미지에서 끊기지 않고 이어진다. 고정 원자 복원과 E/F 보존은
    ``_native_frame``과 같다.
    """

    first = result.frames[0] if result.frames else result.frame
    if len(references) != len(first.images):
        raise ValueError("native reference count differs from band image count")
    current = [atoms.copy() for atoms in references]

    def normalize(frame):
        images = []
        for index, image in enumerate(frame.images):
            restored = _native_frame(image, case, current[index], config)
            current[index].set_positions(
                np.asarray(restored.positions, dtype=float), apply_constraint=False
            )
            images.append(restored)
        return replace(frame, images=tuple(images))

    frames = tuple(
        normalize(frame) for frame in sorted(result.frames, key=lambda row: row.step)
    )
    return replace(result, frame=normalize(result.frame), frames=frames)


def _atoms(case, frame, reference):
    atoms = reference.copy()
    atoms.calc = None
    atoms.set_array("atom_uid", np.asarray(case["atom_uids"], dtype=str))
    atoms.set_positions(frame.positions, apply_constraint=False)
    if frame.cell is not None:
        atoms.set_cell(frame.cell, scale_atoms=False)
    return atoms


def _traj_atoms(case, reference, frame=None):
    """저장 평가에서 시각화용 구조를 만들고 재시작 근거와 구분한다."""
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = reference.copy() if frame is None else _atoms(case, frame, reference)
    atoms.calc = None
    atoms.info["atom_uids"] = list(case["atom_uids"])
    atoms.info["geometry_identity"] = case["geometry_identity"]
    if frame is None:
        atoms.info["evaluation_status"] = "geometry_only"
    else:
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=frame.free_energy_eV,
            free_energy=frame.free_energy_eV,
            forces=np.asarray(frame.forces),
        )
        atoms.info.update(
            e0_energy_eV=frame.e0_energy_eV,
            evaluation_status="stored_native_evaluation",
            force_source=frame.force_source,
            outcar_sha256=frame.outcar_sha256,
        )
    return atoms


def _write_traj(path, atoms):
    """완결 snapshot을 임시 파일에서 교체하여 부분 출력과 구분한다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    write(temporary, atoms, format="traj")
    temporary.replace(path)


def _save_traj(
    directory, case, reference, frames, *, attempt_id, stage_id, final=False
):
    """매번 선택된 같은 band evaluation을 ASE trajectory로도 남긴다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    history = []
    for band_frame in frames:
        images = []
        for index, frame in enumerate(band_frame.images):
            atoms = _traj_atoms(case, reference, frame)
            atoms.info.update(
                stage_id=stage_id,
                attempt_id=attempt_id,
                band_step=band_frame.step,
                image_index=index,
                endpoint_reference=band_frame.endpoint_refs[0 if index == 0 else 1]
                if index in {0, len(band_frame.images) - 1} and band_frame.endpoint_refs
                else None,
            )
            images.append(atoms)
        history.extend(images)
    if history and not final:
        from ase.io.trajectory import Trajectory

        with Trajectory(str(directory / "band_history.traj"), mode="a") as trajectory:
            for atoms in history:
                trajectory.write(atoms)
    if final and frames:
        _write_traj(directory / "band_final.traj", history[-len(frames[-1].images) :])


def _policy(campaign, case, config):
    if case.get("reaction_policy") is not None:
        return BondPolicy.from_mapping(case["reaction_policy"])
    value = config.neb.document["validation"]["reaction_rules_config"]
    if value is None:
        raise ValueError("reaction policy missing")
    return BondPolicy.from_mapping(load_yaml_mapping(config.neb.resolve(value)))


def _reaction(campaign, case, atoms, state, config):
    initial = read(Path(campaign) / case["initial"])
    initial.set_array("atom_uid", np.asarray(case["atom_uids"], dtype=str))
    result = check_reaction(
        initial,
        atoms,
        policy=_policy(campaign, case, config),
        state=state,
        config=AdsorptionAnomalyConfig.from_yaml(
            Path(campaign) / "configs/adsorption/anomalies.yaml"
        ),
        mobility_mask=np.asarray(case["mobility_mask"], bool),
        position_tolerance_A=config.neb.band.fixed_tolerance_A,
    )
    return result.to_dict()


def _physics(record, config):
    value = {
        "electronic": dict(config.vasp_protocol.incar),
        "kpoints": list(record.kpoint_grid),
        "centering": record.kpoint_centering,
        "potcar": list(
            zip(record.potcar_component_symbols, record.potcar_component_sha256)
        ),
    }
    return {"physics": value, "physics_fingerprint": _hash(value)}


def _parent(queue, repository, task_id):
    receipt = queue.receipt(task_id)
    if receipt is None or not receipt.get("eligible"):
        raise ValueError("parent task has no eligible accepted commit")
    document = repository.read(receipt["commit_id"])
    path = repository.directory / "commits" / (receipt["commit_id"] + ".yaml")
    if file_sha256(path) != receipt["manifest_sha256"]:
        raise ValueError("parent receipt manifest SHA changed")
    return document


def _warm(queue, repository, reference):
    """원자료 디렉터리가 아니라 queue가 fence를 검사한 checkpoint만 재시작에 쓴다."""
    directory = queue.queue_directory / "checkpoints" / text_sha256(reference.task_id)
    values = []
    for path in directory.glob("*/*.yaml"):
        receipt = load_yaml_mapping(path)
        document = repository.read(receipt["commit_id"])
        if (
            file_sha256(
                repository.directory / "commits" / (receipt["commit_id"] + ".yaml")
            )
            != receipt["manifest_sha256"]
        ):
            raise ValueError("warm-start checkpoint changed")
        if (
            document["band_id"] != reference.band_id
            or document["stage_id"] != reference.stage_id
            or not document["checkpoint"]
        ):
            raise ValueError("checkpoint stage/identity mismatch")
        values.append(document)
    return (
        max(values, key=lambda row: (row["generation"], row["iteration"]))
        if values
        else None
    )


def _snapshot(result, *, check=None, reactions=None, kind=None):
    value = asdict(result.frame)
    value["native"] = {
        key: getattr(result, key)
        for key in (
            "numerical_converged",
            "normal_termination",
            "step_limit_reached",
            "consumed_steps",
            "residual_eV_A",
            "climber_index",
            "evidence",
            "source_hashes",
            "residual_history",
        )
    }
    value["coordinate_order"] = "arcas"
    value["stage_kind"] = kind
    if check is not None:
        value["check"] = asdict(check)
    if reactions is not None:
        value["reaction_checks"] = reactions
    value["parent_eligible"] = False
    value["barrier_eligible"] = False
    return value


def _stage_result(snapshot):
    frame = _band_frame(snapshot)
    facts = dict(snapshot["native"])
    return StageResult(frame, **facts, frames=(frame,))


def _validate(case, result, images, config, stage, matched=None):
    check = check_band(
        result,
        images,
        config.neb.band,
        stage,
        mobile_indices=np.flatnonzero(case["mobility_mask"]).tolist(),
        geometry=config.neb.geometry(),
        covalent_radii={int(n): float(covalent_radii[n]) for n in case["numbers"]},
        poscar_to_arcas=list(range(len(case["numbers"]))),
        matched_forces=matched,
    )
    return check


def _analyse(campaign, case, result, config):
    plot_config = replace(
        ReactionPathConfig.from_yaml(
            Path(campaign) / "configs/properties/reaction_path.yaml"
        ),
        peak_energy_tolerance_eV=config.neb.band.energy_tie_eV,
        plot_formats=tuple(config.neb.document["outputs"]["plot_formats"]),
    )
    args = dict(
        cell_A=case["cell"],
        pbc=case["pbc"],
        mobility_mask=case["mobility_mask"],
        config=plot_config,
    )
    positions = [frame.positions for frame in result.frame.images]
    summaries = {
        kind: analyze_reaction_path(
            [getattr(frame, kind) for frame in result.frame.images], positions, **args
        ).to_dict()
        for kind in ("free_energy_eV", "e0_energy_eV")
    }
    difference = abs(
        summaries["free_energy_eV"]["forward_path_height_eV"]
        - summaries["e0_energy_eV"]["forward_path_height_eV"]
    )
    tolerance = float(
        config.neb.document["analysis"][
            "maximum_barrier_energy_convention_difference_eV"
        ]
    )
    summaries["diagnostics"] = {
        "barrier_difference_eV": difference,
        "tolerance_eV": tolerance,
        "within_tolerance": difference <= tolerance,
    }
    return summaries, plot_config


def _export(campaign, band_id, stage_id, commit_id, summary, history, config, status):
    """시각화 실패가 이미 채택된 계산을 취소하지 않도록 파생 출력 상태만 기록한다."""
    root = Path(campaign)
    record = {
        "schema_version": 1,
        "band_id": band_id,
        "stage_id": stage_id,
        "commit_id": commit_id,
    }
    try:
        export_report(
            summary,
            history,
            output_directory=root / "reports/neb" / band_id / stage_id,
            config=config,
            status=status,
        )
        record["status"] = "complete"
    except Exception as exc:
        record.update(
            status="output_failed", exception=type(exc).__name__, message=str(exc)
        )
    try:
        path = root / "reports/neb/output_status" / (commit_id + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic_yaml(path, record, replace_existing=path.exists())
    except Exception:
        # Numerical acceptance is already durable, including during a full output filesystem.
        pass
    return record


def _run_task(
    campaign,
    worker_id,
    reference,
    queue,
    repository,
    config,
    runtime,
    potcar,
    execution,
    runner,
    deadline,
):
    """한 band-level claim의 입력·평가·commit만 처리한다. PBS 제출은 하지 않는다."""
    import time

    root = Path(campaign)
    case = _case(root, reference.band_id)
    initial = read(root / case["initial"])
    final = read(root / case["final"])
    for endpoint in (initial, final):
        endpoint.set_array("atom_uid", np.asarray(case["atom_uids"], dtype=str))
    mask = np.asarray(case["mobility_mask"], bool)
    band = config.neb.band
    stage = reference.stage_id
    work = root / "work" / text_sha256(reference.task_id) / str(reference.attempt_id)
    work.mkdir(parents=True, exist_ok=False)
    base = {
        "geometry_identity": case["geometry_identity"],
        "atom_uids": case["atom_uids"],
        "numbers": case["numbers"],
        "cell": case["cell"],
        "pbc": case["pbc"],
        "mobility_mask": case["mobility_mask"],
        "source_hashes": case["source_hashes"],
        "stage_id": stage,
        "runtime_hash": _hash(runtime),
        "execution": execution,
        "work_directory": str(work.relative_to(root)),
        "protocol_electronic": dict(config.vasp_protocol.incar),
        "native_coordinate_policy": {
            "fixed_atoms": "restore_exact_input_after_mic_equivalence",
            "periodic_policy": "fixed_atom_minimum_image_with_validated_cell_and_pbc",
            "printed_positions_field": "native_positions",
            "raw_source": "OUTCAR linked by frame.outcar_sha256",
            "native_output_position_tolerance_A": band.native_output_position_tolerance_A,
            "native_unwrap_maximum_displacement_A": (
                band.native_unwrap_maximum_displacement_A
            ),
            "strict_fixed_position_tolerance_A": band.fixed_tolerance_A,
            "mobile_positions": "unchanged",
        },
        "capabilities_sha256": file_sha256(root / "provenance/neb_capabilities.yaml"),
        "capabilities": load_yaml_mapping(root / "provenance/neb_capabilities.yaml"),
        "runtime_identity": _hash(
            {
                "vasp_binaries": {
                    key: value["sha256"]
                    for key, value in runtime["vasp_binaries"].items()
                },
                "arcas_commit": load_yaml_mapping(root / "provenance/arcas_git.yaml")[
                    "commit"
                ],
            }
        ),
    }
    if reference.task_kind == "parent_import":
        path = root / case["parent_document"]
        document = load_yaml_mapping(path)
        if (
            file_sha256(path) != config.neb.parent.manifest_sha256
            or document["commit_id"] != config.neb.parent.commit_id
        ):
            raise ValueError("external ordinary parent changed")
        source = document["provenance"]
        if source.get("runtime_identity") != base["runtime_identity"]:
            raise ValueError("external parent binary/source identity changed")
        if source.get("geometry_identity") != case["geometry_identity"] or source.get(
            "protocol_electronic"
        ) != dict(config.vasp_protocol.incar):
            raise ValueError(
                "external parent geometry/mobility/electronic identity mismatch"
            )
        snapshot = document["snapshot"]
        if (
            not snapshot.get("parent_eligible")
            or snapshot.get("stage_kind") != "ordinary"
        ):
            raise ValueError("external ordinary parent is not scientifically eligible")
        imported = []
        for index, record in enumerate(case["parent_endpoints"]):
            endpoint_path = root / record["path"]
            endpoint = load_yaml_mapping(endpoint_path)
            if (
                file_sha256(endpoint_path) != record["sha256"]
                or endpoint["commit_id"] != record["commit_id"]
            ):
                raise ValueError("external endpoint capture changed")
            endpoint_receipt = repository.commit(
                reference.band_id,
                "imported_endpoint_" + str(index),
                reference.attempt_id,
                generation=reference.generation,
                snapshot=endpoint["snapshot"],
                provenance={
                    **endpoint["provenance"],
                    "external_parent_commit": record["commit_id"],
                },
                iteration=endpoint["iteration"],
            )
            imported.append(endpoint_receipt["commit_id"])
        snapshot = {**snapshot, "endpoint_refs": imported}
        receipt = repository.commit(
            reference.band_id,
            stage,
            reference.attempt_id,
            generation=reference.generation,
            snapshot=snapshot,
            provenance={
                **base,
                **{key: source[key] for key in ("physics", "physics_fingerprint")},
                "external_parent": {
                    key: document[key]
                    for key in ("commit_id", "stage_id", "generation")
                },
            },
            iteration=snapshot["step"],
        )
        queue.accept(
            reference,
            worker_id,
            receipt,
            eligible=True,
            validate=lambda r: repository.read(r["commit_id"]),
        )
        return
    resources = dict(
        config.hpc.neb_resources(
            str(execution["queue_name"]),
            single_structure=reference.task_kind in SINGLE_STRUCTURE_TASK_KINDS,
        )
    )
    mpi_ranks = int(execution["mpi_ranks"])
    if reference.task_kind == "endpoint_relaxation":
        source = initial if stage == "endpoint_initial" else final
        relaxation = config.neb.document["calculation"]["endpoints"][
            "relaxation_enabled"
        ]
        budget = repository.budget(
            reference.band_id, stage, maximum=band.endpoint_max_steps
        )
        if budget["blocked"] or budget["remaining"] <= 0:
            raise ValueError("endpoint budget exhausted or consumption unknown")
        warm = _warm(queue, repository, reference)
        if warm is not None:
            if (
                warm["provenance"].get("geometry_identity") != case["geometry_identity"]
                or warm["provenance"].get("runtime_identity")
                != base["runtime_identity"]
            ):
                raise ValueError(
                    "endpoint warm-start geometry/mobility/binary/source changed"
                )
            source = _atoms(case, _frame(warm["snapshot"]["frame"]), source)
        record = write_endpoint(
            source,
            work,
            config.vasp_protocol,
            potcar_root=runtime["potcar_root"],
            potcar_snapshot=potcar,
            fmax=band.endpoint_fmax,
            max_steps=budget["remaining"],
            potim=band.endpoint_potim,
            resources=resources,
            total_ranks=mpi_ranks,
            force_validation=not relaxation,
        )
        base.update(_physics(record, config))
        base["stage_protocol_hash"] = _hash(
            config.neb.document["calculation"]["endpoints"]
        )
        if (
            warm is not None
            and warm["provenance"].get("stage_protocol_hash")
            != base["stage_protocol_hash"]
        ):
            raise ValueError("endpoint warm-start stage protocol changed")
        base.update(
            input_record=asdict(record),
            stage_budget_before=budget["consumed"],
            warm_start=None if warm is None else warm["commit_id"],
        )
        if (
            warm is not None
            and warm["provenance"].get("physics_fingerprint")
            != base["physics_fingerprint"]
        ):
            raise ValueError("endpoint warm-start Hamiltonian changed")
        seen = set()
        saved = set()

        def observe_endpoint(terminal=False):
            queue.heartbeat(reference, worker_id)
            try:
                progress = read_steps(work)
                frames = tuple(
                    _native_frame(
                        _restore(frame, record.poscar_to_arcas_atom_index),
                        case,
                        source,
                        config,
                    )
                    for frame in read_frames(
                        work, expected_natoms=len(source), force_source="raw"
                    )
                )
            except (FileNotFoundError, ValueError):
                return
            repository.charge(
                reference.band_id,
                stage,
                reference.attempt_id,
                maximum=band.endpoint_max_steps,
                consumed=progress,
                reason="endpoint_native_progress",
                evidence={"outcar_sha256": file_sha256(work / "OUTCAR")},
            )
            fresh = [frame for frame in frames if frame.step not in seen]
            interval = config.neb.document["outputs"]["trajectory_interval_steps"]
            selected = [
                frame
                for frame in fresh
                if frame.step % interval == 0 or (not seen and frame is fresh[0])
            ]
            if (
                terminal
                and frames
                and frames[-1].step not in saved
                and all(frame.step != frames[-1].step for frame in selected)
            ):
                selected.append(frames[-1])
            if selected:
                repository.write_frames(
                    reference.band_id,
                    stage,
                    reference.attempt_id,
                    [
                        {"step": frame.step, "images": [asdict(frame)]}
                        for frame in selected
                    ],
                    generation=reference.generation,
                    provenance=base,
                    interval=1,
                )
                saved.update(frame.step for frame in selected)
            for frame in fresh:
                if (
                    frame.step
                    % config.neb.document["outputs"]["checkpoint_interval_steps"]
                    == 0
                    or not seen
                ):
                    snapshot = {
                        "step": frame.step,
                        "frame": asdict(frame),
                        "stage_kind": "endpoint",
                        "coordinate_order": "arcas",
                        "parent_eligible": False,
                        "barrier_eligible": False,
                        "attempt_progress": {"consumed_steps": progress},
                    }
                    receipt = repository.commit(
                        reference.band_id,
                        stage,
                        reference.attempt_id,
                        generation=reference.generation,
                        snapshot=snapshot,
                        provenance=base,
                        iteration=frame.step,
                        checkpoint=True,
                    )
                    queue.checkpoint(
                        reference,
                        worker_id,
                        receipt,
                        validate=lambda r: repository.read(r["commit_id"]),
                    )
                seen.add(frame.step)

        variant = "gamma" if record.is_gamma_only else "standard"
        timeout = float(config.hpc.worker["task_timeout_s"])
        if deadline is not None:
            timeout = min(
                timeout,
                deadline
                - time.time()
                - float(config.hpc.worker["worker_walltime_reserve_s"]),
            )
        if timeout <= 0:
            raise TimeoutError("worker deadline reserve reached before launch")
        process = runner(
            vasp_command(runtime, mpi_ranks, variant),
            work,
            timeout_s=timeout,
            poll_interval_s=float(config.hpc.worker["process_polling_interval_s"]),
            termination_grace_s=float(config.hpc.worker["process_termination_grace_s"]),
            stdout_maximum_bytes=int(
                config.hpc.artifacts["maximum_retained_stdout_bytes"]
            ),
            stdout_head_bytes=int(config.hpc.artifacts["retained_stdout_head_bytes"]),
            stdout_tail_bytes=int(config.hpc.artifacts["retained_stdout_tail_bytes"]),
            progress_callback=observe_endpoint,
            progress_stall_timeout_s=float(
                config.hpc.worker["progress_stall_timeout_s"]
            ),
        )
        observe_endpoint(terminal=True)
        if process.return_code != 0:
            raise RuntimeError(f"native endpoint exit code {process.return_code}")
        indices = [record.arcas_to_poscar_atom_index[i] for i in np.flatnonzero(mask)]
        frame = read_endpoint(
            work,
            expected_natoms=len(source),
            mobile_indices=indices,
            fmax=band.endpoint_fmax,
            require_ionic_converged=relaxation,
        )
        frame = _native_frame(
            _restore(frame, record.poscar_to_arcas_atom_index), case, source, config
        )
        atoms = _atoms(case, frame, source)
        if frame.cell is None or not np.allclose(
            frame.cell, case["cell"], rtol=0, atol=band.cell_tolerance_A
        ):
            raise ValueError("endpoint native cell changed/missing")
        if not np.allclose(
            atoms.positions[~mask],
            source.positions[~mask],
            rtol=0,
            atol=band.fixed_tolerance_A,
        ):
            raise ValueError("endpoint moved fixed atoms")
        reaction = _reaction(
            root, case, atoms, "is" if stage == "endpoint_initial" else "fs", config
        )
        snapshot = {
            "step": frame.step,
            "frame": asdict(frame),
            "reaction_check": reaction,
            "parent_eligible": reaction["valid"],
            "barrier_eligible": False,
            "stage_kind": "endpoint",
            "coordinate_order": "arcas",
        }
        receipt = repository.commit(
            reference.band_id,
            stage,
            reference.attempt_id,
            generation=reference.generation,
            snapshot=snapshot,
            provenance={**base, "process": asdict(process)},
            iteration=frame.step,
        )
        queue.accept(
            reference,
            worker_id,
            receipt,
            eligible=reaction["valid"],
            validate=lambda r: repository.read(r["commit_id"]),
        )
        return
    parent_docs = [
        _parent(queue, repository, task) for task in reference.parent_task_ids
    ]
    if stage == "ordinary":
        endpoint_frames = tuple(_frame(row["snapshot"]["frame"]) for row in parent_docs)
        endpoint_refs = tuple(row["commit_id"] for row in parent_docs)
        images, metadata = prepare_band(
            _atoms(case, endpoint_frames[0], initial),
            _atoms(case, endpoint_frames[1], final),
            config=config.neb.geometry(),
            mobility_mask=mask,
        )
        interp = config.neb.document["calculation"]["neb"]["interpolation"]
        if interp["method"] == "idpp":
            images, idpp = relax_idpp(
                images,
                config=config.neb.idpp(),
                validator=lambda values: validate_band(
                    values,
                    reference=images[0],
                    final_reference=images[-1],
                    mobility_mask=mask,
                    config=config.neb.geometry(),
                ),
            )
            write_atomic_yaml(work / "idpp.yaml", idpp, replace_existing=False)
            if not idpp["converged"]:
                raise ValueError("IDPP did not converge")
    else:
        parent = parent_docs[0]
        if parent["provenance"]["geometry_identity"] != case["geometry_identity"]:
            raise ValueError("parent mapping/mobility/source identity changed")
        parent_frame = _band_frame(parent["snapshot"])
        endpoint_frames = (parent_frame.images[0], parent_frame.images[-1])
        endpoint_refs = parent_frame.endpoint_refs
        images = [_atoms(case, frame, initial) for frame in parent_frame.images]
    if reference.task_kind == "force_validation":
        parent = parent_docs[0]
        result = _stage_result(parent["snapshot"])
        index = result.climber_index
        if index is None or not 0 < index < len(images) - 1:
            raise ValueError("CI parent has no internal climber")
        matched = {}
        if parent["snapshot"]["check"]["needs_force_validation"]:
            record = write_endpoint(
                images[index],
                work,
                config.vasp_protocol,
                potcar_root=runtime["potcar_root"],
                potcar_snapshot=potcar,
                fmax=band.climbing.fmax,
                max_steps=band.endpoint_max_steps,
                potim=band.endpoint_potim,
                resources=resources,
                total_ranks=mpi_ranks,
                force_validation=True,
            )
            if (
                _physics(record, config)["physics_fingerprint"]
                != parent["provenance"]["physics_fingerprint"]
            ):
                raise ValueError("matched static physics differs from CI")
            variant = "gamma" if record.is_gamma_only else "standard"
            timeout = float(config.hpc.worker["task_timeout_s"])
            if deadline is not None:
                timeout = min(
                    timeout,
                    deadline
                    - time.time()
                    - float(config.hpc.worker["worker_walltime_reserve_s"]),
                )
            if timeout <= 0:
                raise TimeoutError(
                    "worker deadline reserve reached before matched-force launch"
                )
            process = runner(
                vasp_command(runtime, mpi_ranks, variant),
                work,
                timeout_s=timeout,
                poll_interval_s=float(config.hpc.worker["process_polling_interval_s"]),
                termination_grace_s=float(
                    config.hpc.worker["process_termination_grace_s"]
                ),
                stdout_maximum_bytes=int(
                    config.hpc.artifacts["maximum_retained_stdout_bytes"]
                ),
                stdout_head_bytes=int(
                    config.hpc.artifacts["retained_stdout_head_bytes"]
                ),
                stdout_tail_bytes=int(
                    config.hpc.artifacts["retained_stdout_tail_bytes"]
                ),
                progress_callback=lambda: queue.heartbeat(reference, worker_id),
                progress_stall_timeout_s=float(
                    config.hpc.worker["progress_stall_timeout_s"]
                ),
            )
            if process.return_code != 0:
                raise RuntimeError("matched force evaluation failed")
            raw = read_endpoint(
                work,
                expected_natoms=len(initial),
                mobile_indices=[
                    record.arcas_to_poscar_atom_index[i] for i in np.flatnonzero(mask)
                ],
                fmax=band.climbing.fmax,
                require_ionic_converged=False,
                check_fmax=False,
            )
            matched[index] = _native_frame(
                _restore(raw, record.poscar_to_arcas_atom_index),
                case,
                images[index],
                config,
            )
        check = _validate(case, result, images, config, "climbing", matched)
        snapshot = dict(parent["snapshot"])
        snapshot.update(
            check=asdict(check),
            matched_forces={str(k): asdict(v) for k, v in matched.items()},
            parent_eligible=False,
            barrier_eligible=check.valid
            and all(row["valid"] for row in parent["snapshot"]["reaction_checks"]),
        )
        receipt = repository.commit(
            reference.band_id,
            stage,
            reference.attempt_id,
            generation=reference.generation,
            snapshot=snapshot,
            provenance={
                **base,
                "physics": parent["provenance"]["physics"],
                "physics_fingerprint": parent["provenance"]["physics_fingerprint"],
                "parent_commits": [parent["commit_id"]],
            },
            iteration=result.frame.step,
        )
        summaries, plot_config = _analyse(root, case, result, config)
        queue.accept(
            reference,
            worker_id,
            receipt,
            eligible=False,
            validate=lambda r: repository.read(r["commit_id"]),
        )
        _export(
            root,
            reference.band_id,
            "climbing",
            receipt["commit_id"],
            summaries["free_energy_eV"],
            [
                {"stage_id": "climbing", "step": step, "residual": residual}
                for step, residual in result.residual_history
            ],
            plot_config,
            "ci_valid" if snapshot["barrier_eligible"] else "ci_invalid",
        )
        return
    maximum = getattr(band, stage).max_steps
    budget = repository.budget(reference.band_id, stage, maximum=maximum)
    if budget["blocked"] or budget["remaining"] <= 0:
        raise ValueError("stage budget exhausted or consumption unknown")
    warm = _warm(queue, repository, reference)
    if warm is not None:
        if warm["provenance"].get("runtime_identity") != base["runtime_identity"]:
            raise ValueError("warm-start binary/source identity changed")
        if warm["provenance"]["geometry_identity"] != case["geometry_identity"]:
            raise ValueError("warm-start geometry/mobility changed")
        images = [
            _atoms(case, frame, initial)
            for frame in _band_frame(warm["snapshot"]).images
        ]
    # IDPP 기록이 있는 ordinary directory를 writer의 빈 입력 계약과 섞지 않습니다.
    native = work / "native"
    native.mkdir()
    trajectory = work / "trajectory"
    _write_traj(
        trajectory / "band_initial.traj", [_traj_atoms(case, image) for image in images]
    )
    inputs = write_band(
        images,
        native,
        config.vasp_protocol,
        band,
        stage,
        potcar_root=runtime["potcar_root"],
        potcar_snapshot=potcar,
        resources=resources,
        total_ranks=mpi_ranks,
        consumed_steps=budget["consumed"],
        atom_ids=case["atom_uids"],
    )
    base.update(_physics(inputs.record, config))
    base.update(
        input_record=asdict(inputs),
        stage_protocol_hash=_hash(asdict(getattr(band, stage))),
        stage_budget_before=budget["consumed"],
        parent_commits=[row["commit_id"] for row in parent_docs],
        warm_start=None if warm is None else warm["commit_id"],
    )
    for parent in parent_docs:
        if (
            parent["provenance"].get("physics_fingerprint")
            != base["physics_fingerprint"]
        ):
            raise ValueError("parent electronic/kmesh/POTCAR physics changed")
    if (
        warm is not None
        and warm["provenance"]["physics_fingerprint"] != base["physics_fingerprint"]
    ):
        raise ValueError("warm-start Hamiltonian changed")
    if (
        warm is not None
        and warm["provenance"].get("stage_protocol_hash") != base["stage_protocol_hash"]
    ):
        raise ValueError("warm-start stage protocol changed")
    variant = "gamma" if inputs.record.is_gamma_only else "standard"
    capability = load_yaml_mapping(root / "provenance/neb_capabilities.yaml")[
        "binaries_by_queue"
    ][str(runtime["queue_name"])][variant]
    force_source = "raw" if capability.get("raw_force_verified") is True else "unknown"
    endpoint_sorted = tuple(
        _sorted(frame, inputs.record.poscar_to_arcas_atom_index)
        for frame in endpoint_frames
    )
    seen = set()
    saved = set()

    def observe(terminal=False):
        queue.heartbeat(reference, worker_id)
        try:
            value = read_band(
                native,
                n_images_total=band.n_images_total,
                expected_natoms=len(initial),
                endpoint_frames=endpoint_sorted,
                endpoint_refs=endpoint_refs,
                force_source=force_source,
                max_steps=inputs.remaining_steps,
                stage=stage,
            )
        except (FileNotFoundError, ValueError):
            return None
        value = _native_result(
            _canonical(value, inputs.record.poscar_to_arcas_atom_index),
            case,
            images,  # 이미지별 입력 구조(native/XX/POSCAR에 쓴 band)
            config,
        )
        fresh = [frame for frame in value.frames if frame.step not in seen]
        interval = config.neb.document["outputs"]["trajectory_interval_steps"]
        selected = [
            frame
            for frame in fresh
            if frame.step % interval == 0 or (not seen and frame is fresh[0])
        ]
        if (
            terminal
            and value.frame.step not in saved
            and all(frame.step != value.frame.step for frame in selected)
        ):
            selected.append(value.frame)
        if selected:
            repository.write_frames(
                reference.band_id,
                stage,
                reference.attempt_id,
                selected,
                generation=reference.generation,
                provenance=base,
                interval=1,
            )
            _save_traj(
                trajectory,
                case,
                initial,
                selected,
                attempt_id=reference.attempt_id,
                stage_id=stage,
            )
            saved.update(frame.step for frame in selected)
        if fresh:
            for frame in fresh:
                if (
                    frame.step
                    % config.neb.document["outputs"]["checkpoint_interval_steps"]
                    == 0
                ):
                    checkpoint_value = replace(
                        value,
                        frame=frame,
                        numerical_converged=False,
                        normal_termination=False,
                        step_limit_reached=False,
                        consumed_steps=frame.step,
                        climber_index=None,
                        residual_eV_A=dict(value.residual_history).get(frame.step),
                        evidence=("coordinate_checkpoint_not_stage_completion",),
                        residual_history=tuple(
                            (step, residual)
                            for step, residual in value.residual_history
                            if step <= frame.step
                        ),
                    )
                    snapshot = _snapshot(checkpoint_value, kind=stage)
                    snapshot["attempt_progress"] = {
                        "consumed_steps": value.consumed_steps
                    }
                    receipt = repository.commit(
                        reference.band_id,
                        stage,
                        reference.attempt_id,
                        generation=reference.generation,
                        snapshot=snapshot,
                        provenance=base,
                        iteration=frame.step,
                        checkpoint=True,
                    )
                    queue.checkpoint(
                        reference,
                        worker_id,
                        receipt,
                        validate=lambda r: repository.read(r["commit_id"]),
                    )
                seen.add(frame.step)
        repository.charge(
            reference.band_id,
            stage,
            reference.attempt_id,
            maximum=maximum,
            consumed=value.consumed_steps,
            reason="native_observation",
            evidence={"source_hashes": value.source_hashes},
        )
        return value

    timeout = float(config.hpc.worker["task_timeout_s"])
    if deadline is not None:
        timeout = min(
            timeout,
            deadline
            - time.time()
            - float(config.hpc.worker["worker_walltime_reserve_s"]),
        )
    if timeout <= 0:
        raise TimeoutError("worker deadline reserve reached before launch")
    process = runner(
        vasp_command(runtime, mpi_ranks, variant),
        native,
        timeout_s=timeout,
        poll_interval_s=float(config.hpc.worker["process_polling_interval_s"]),
        termination_grace_s=float(config.hpc.worker["process_termination_grace_s"]),
        stdout_maximum_bytes=int(config.hpc.artifacts["maximum_retained_stdout_bytes"]),
        stdout_head_bytes=int(config.hpc.artifacts["retained_stdout_head_bytes"]),
        stdout_tail_bytes=int(config.hpc.artifacts["retained_stdout_tail_bytes"]),
        progress_callback=observe,
        progress_stall_timeout_s=float(config.hpc.worker["progress_stall_timeout_s"]),
    )
    if process.return_code != 0:
        raise RuntimeError(f"native band exit code {process.return_code}")
    result = observe(terminal=True)
    if result is None:
        raise ValueError("no final common band frame")
    _save_traj(
        trajectory,
        case,
        initial,
        [result.frame],
        attempt_id=reference.attempt_id,
        stage_id=stage,
        final=True,
    )
    check = _validate(case, result, images, config, stage)
    final_atoms = [_atoms(case, frame, initial) for frame in result.frame.images]
    ts = (
        result.climber_index
        if stage == "climbing"
        and result.climber_index is not None
        and 0 < result.climber_index < len(final_atoms) - 1
        else int(np.argmax([frame.free_energy_eV for frame in result.frame.images]))
    )
    reactions = [
        _reaction(root, case, final_atoms[0], "is", config),
        _reaction(root, case, final_atoms[-1], "fs", config),
        _reaction(root, case, final_atoms[ts], "ts", config),
    ]
    snapshot = _snapshot(result, check=check, reactions=reactions, kind=stage)
    non_force = [
        reason for reason in check.reasons if reason != "awaiting_force_validation"
    ]
    snapshot["parent_eligible"] = not non_force and all(
        row["valid"] for row in reactions
    )
    snapshot["barrier_eligible"] = (
        stage == "climbing" and check.valid and all(row["valid"] for row in reactions)
    )
    summaries, plot_config = _analyse(root, case, result, config)
    snapshot["summaries"] = summaries
    receipt = repository.commit(
        reference.band_id,
        stage,
        reference.attempt_id,
        generation=reference.generation,
        snapshot=snapshot,
        provenance={**base, "process": asdict(process)},
        iteration=result.frame.step,
    )
    queue.accept(
        reference,
        worker_id,
        receipt,
        eligible=snapshot["parent_eligible"],
        validate=lambda r: repository.read(r["commit_id"]),
    )
    _export(
        root,
        reference.band_id,
        stage,
        receipt["commit_id"],
        summaries["free_energy_eV"],
        [
            {"stage_id": stage, "step": step, "residual": residual}
            for step, residual in result.residual_history
        ],
        plot_config,
        "ci_valid"
        if snapshot["barrier_eligible"]
        else "ordinary_path"
        if stage == "ordinary" and check.valid
        else "invalid_or_awaiting_force",
    )


def run_neb_worker(
    campaign,
    worker_id,
    config,
    *,
    runner=run_vasp,
    execution_provenance=None,
    worker_deadline_epoch_s=None,
    cleanup_check=None,
):
    """기존 scheduler worker allocation 안에서 native DAG의 ready task만 실행한다.

    입력값/기능
    -----------
    CPU 검사에서는 runner와 명시적인 PBS provenance를 주입합니다. 실제 계산에는 site preflight가 필수입니다.
    오류/주의
    ---------
    강제 중단 뒤 MPI 전체 종료 증거가 없으면 claim을 회수하지 않습니다. local launcher 종료만으로 재개하지 않습니다.
    """
    root = Path(campaign).expanduser().resolve()
    if config.neb is None:
        raise ValueError("native NEB configuration required")
    verify_arcas_source_snapshot(root / "provenance/arcas_source")
    queue_name = (execution_provenance or {}).get("queue_name") or os.environ.get(
        "ARCAS_TOWER_VASP_QUEUE_NAME"
    )
    runtime = runtime_for_queue(load_campaign_runtime_snapshot(root), queue_name)
    capability = root / "provenance/neb_capabilities.yaml"
    if not capability.is_file():
        raise ValueError(
            "verified native capabilities are required before worker launch"
        )
    verified = load_yaml_mapping(capability)
    if runtime.get("neb_capabilities_sha256") is not None and runtime[
        "neb_capabilities_sha256"
    ] != file_sha256(capability):
        raise ValueError("worker capability proof differs from runtime pin")
    queue_proofs = verified.get("binaries_by_queue", {}).get(queue_name, {})
    for variant, record in runtime["vasp_binaries"].items():
        proof = queue_proofs.get(variant, {})
        if (
            proof.get("sha256") != record["sha256"]
            or proof.get("path") != record["path"]
        ):
            raise ValueError("worker binary differs from native capability proof")
    potcar = load_yaml_mapping(root / "provenance/potcar_snapshot.yaml")
    scheduler = scheduler_for(config)
    execution = dict(execution_provenance or {})
    if not execution:
        job = scheduler.current_job_id()
        if not job:
            raise RuntimeError("native worker requires a scheduler allocation")
        execution = {
            "scheduler_job_id": job,
            "queue_name": queue_name,
            "mpi_ranks": int(os.environ["ARCAS_TOWER_VASP_MPI_RANKS"]),
        }
    if (
        not execution.get("scheduler_job_id")
        or not execution.get("queue_name")
        or not isinstance(execution.get("mpi_ranks"), int)
        or execution["mpi_ranks"] < 1
    ):
        raise ValueError(
            "worker requires scheduler identity, queue name and MPI rank provenance"
        )
    queue = TowerVaspFileQueue(
        root, shard_count=int(config.hpc.worker["queue_state_shard_count"])
    )
    repository = BandRepository(root)
    counts = {"completed": 0, "failed": 0, "cleanup_unproven": 0}
    import time

    for _ in range(int(config.hpc.worker["maximum_tasks_per_worker"])):
        if (
            worker_deadline_epoch_s is not None
            and worker_deadline_epoch_s - time.time()
            < float(config.hpc.worker["minimum_remaining_walltime_s"])
        ):
            break
        reference = queue.claim(worker_id, execution_provenance=execution)
        if reference is None:
            break
        run_state = {"launched": False, "returned": False, "return_code": None}

        def tracked_runner(*args, **kwargs):
            run_state["launched"] = True
            result = runner(*args, **kwargs)
            run_state.update(returned=True, return_code=result.return_code)
            return result

        try:
            _run_task(
                root,
                worker_id,
                reference,
                queue,
                repository,
                config,
                runtime,
                potcar,
                execution,
                tracked_runner,
                worker_deadline_epoch_s,
            )
            counts["completed"] += 1
        except BaseException as exc:
            # 오류 원문과 attempt를 남기고 미확인 소비량은 낙관적으로 0으로 바꾸지 않습니다.
            directory = root / "results/neb/errors"
            directory.mkdir(parents=True, exist_ok=True)
            write_atomic_yaml(
                directory / (str(reference.attempt_id) + ".yaml"),
                {
                    "schema_version": 1,
                    "task_id": reference.task_id,
                    "attempt_id": reference.attempt_id,
                    "exception": type(exc).__name__,
                    "message": str(exc),
                    "scheduler_job_id": execution["scheduler_job_id"],
                    "failure_category": "infrastructure"
                    if isinstance(exc, TimeoutError)
                    else "calculation",
                },
                replace_existing=False,
            )
            if reference.stage_id in {
                "ordinary",
                "climbing",
                "endpoint_initial",
                "endpoint_final",
            }:
                maximum = (
                    config.neb.band.endpoint_max_steps
                    if reference.task_kind == "endpoint_relaxation"
                    else getattr(config.neb.band, reference.stage_id).max_steps
                )
                known = repository.budget(
                    reference.band_id, reference.stage_id, maximum=maximum
                )["attempts"].get(reference.attempt_id)
                terminated_by_worker = run_state["launched"] and isinstance(
                    exc, TimeoutError
                )
                if run_state["returned"] and run_state["return_code"] == 0:
                    consumed = known["consumed"] if known is not None else None
                elif terminated_by_worker:
                    # runner가 process group을 끝낸 뒤 올린 TimeoutError(정체·시간 초과)라
                    # 더 이상 step이 쓰이지 않는다. observer가 polling마다 기록한 누적 step을
                    # 확정값으로 쓴다(마지막 polling 뒤 완결된 step 최대 1개는 lease 복구의
                    # 정확한 재계산이 올릴 수 있다). unknown으로 두면 재시도가 영구히 막힌다.
                    consumed = (
                        known["consumed"]
                        if known is not None and known["consumed"] is not None
                        else 0
                    )
                elif run_state["launched"]:
                    consumed = None
                else:
                    consumed = 0
                repository.charge(
                    reference.band_id,
                    reference.stage_id,
                    reference.attempt_id,
                    maximum=maximum,
                    consumed=consumed,
                    reason="native_attempt_interrupted_or_failed",
                    evidence={
                        "exception": type(exc).__name__,
                        **(
                            {"consumption_source": "observed_native_steps"}
                            if terminated_by_worker
                            else {}
                        ),
                    },
                )
            proof = cleanup_check(execution) if cleanup_check is not None else None
            verified_cleanup = (
                isinstance(proof, Mapping)
                and proof.get("scheduler_job_id") == execution["scheduler_job_id"]
                and proof.get("ranks_gone") is True
                and proof.get("scope") == scheduler.mpi_cleanup_scope()
            )
            safe_prelaunch = not run_state["launched"]
            completed_process = run_state["returned"] and run_state["return_code"] == 0
            if verified_cleanup:
                path = (
                    root
                    / "provenance/mpi_cleanup"
                    / (text_sha256(execution["scheduler_job_id"]) + ".yaml")
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic_yaml(path, dict(proof), replace_existing=path.exists())
            if verified_cleanup or safe_prelaunch or completed_process:
                infrastructure = isinstance(exc, TimeoutError)
                queue.mark_failed(
                    reference,
                    worker_id,
                    retryable=infrastructure,
                    failure_category="infrastructure"
                    if infrastructure
                    else "calculation",
                    maximum_calculation_attempts=int(
                        config.hpc.neb["maximum_calculation_attempts"]
                    ),
                    maximum_infrastructure_retries=int(
                        config.hpc.neb["maximum_infrastructure_retries"]
                    ),
                    reason=str(exc),
                )
                counts["failed"] += 1
            else:
                counts["cleanup_unproven"] += 1
            break
    return counts


def recover_neb(campaign, config, record):
    """PBS 전체 종료가 확인된 attempt의 남은 예산만 복구한다. queue 소유권은 변경하지 않는다."""
    root = Path(campaign)
    reference = TowerVaspTaskReference(**record["reference"])
    endpoint = reference.task_kind == "endpoint_relaxation"
    if reference.stage_id not in {
        "ordinary",
        "climbing",
        "endpoint_initial",
        "endpoint_final",
    }:
        return {"budget": "not_applicable"}
    repository = BandRepository(root)
    maximum = (
        config.neb.band.endpoint_max_steps
        if endpoint
        else getattr(config.neb.band, reference.stage_id).max_steps
    )
    if endpoint:
        work = (
            root / "work" / text_sha256(reference.task_id) / str(reference.attempt_id)
        )
        try:
            consumed = read_steps(work)
            return repository.charge(
                reference.band_id,
                reference.stage_id,
                reference.attempt_id,
                maximum=maximum,
                consumed=consumed,
                reason="verified_dead_endpoint_progress",
                evidence={"outcar_sha256": file_sha256(work / "OUTCAR")},
            )
        except (FileNotFoundError, ValueError):
            return repository.charge(
                reference.band_id,
                reference.stage_id,
                reference.attempt_id,
                maximum=maximum,
                consumed=None,
                reason="endpoint_consumption_unknown_after_recovery",
                evidence={"recovery": record},
            )
    work = (
        root
        / "work"
        / text_sha256(reference.task_id)
        / str(reference.attempt_id)
        / "native"
    )
    from arcas.calculations.vasp.vasp_parser import read_frames

    observed = []
    try:
        for index in range(1, config.neb.band.n_images_total - 1):
            frames = read_frames(
                work / f"{index:02d}",
                expected_natoms=len(_case(root, reference.band_id)["numbers"]),
            )
            if not frames:
                raise ValueError("no complete moving frame")
            observed.append(frames[-1].step)
        # 완결 frame만으로 이후 SCF 시도의 부재까지 증명할 수 없으므로 native 진행 인덱스도 읽습니다.
        from arcas.calculations.vasp.neb_parser import read_progress

        observed.append(
            read_progress(work, n_images_total=config.neb.band.n_images_total)[
                "consumed_steps"
            ]
        )
        consumed = max(observed)
        return repository.charge(
            reference.band_id,
            reference.stage_id,
            reference.attempt_id,
            maximum=maximum,
            consumed=consumed,
            reason="verified_dead_attempt_native_progress",
            evidence={"recovery": record, "native_directory": str(work)},
        )
    except (FileNotFoundError, ValueError):
        return repository.charge(
            reference.band_id,
            reference.stage_id,
            reference.attempt_id,
            maximum=maximum,
            consumed=None,
            reason="native_consumption_unknown_after_recovery",
            evidence={"recovery": record},
        )


def finalize_neb(campaign):
    """완료 상태와 ordinary 경로 높이·검증한 CI 장벽을 분리하여 누락 없이 보고한다."""
    from arcas.workflows.tower_vasp.configuration import load_campaign_tower_vasp_config

    root = Path(campaign).expanduser().resolve()
    config = load_campaign_tower_vasp_config(root)
    repository = BandRepository(root)
    queue = TowerVaspFileQueue(
        root, shard_count=int(config.hpc.worker["queue_state_shard_count"])
    )
    tasks = VaspValidationRepository.open_existing(root).read_tasks().to_pylist()
    states = {task["task_id"]: queue.task_state(task["task_id"]) for task in tasks}
    rows = []
    for case in _cases(root):
        candidate = case["candidate_id"]
        row = {
            "candidate_id": candidate,
            "material": case["material"],
            "status": "pending",
            "ordinary_path_height_eV": None,
            "ci_activation_barrier_eV": None,
            "reaction_energy_eV": None,
            "e0_path_height_eV": None,
            "energy_convention_difference_eV": None,
            "energy_convention_within_tolerance": None,
            "reason": None,
            "commit_id": None,
            "finite_search": True,
        }
        ordinary_stage = "ordinary" if config.neb.parent is None else "ordinary_parent"
        ordinary = queue.receipt(_task_id(candidate, ordinary_stage))
        if ordinary is not None:
            document = repository.read(ordinary["commit_id"])
            snapshot = document["snapshot"]
            summaries = snapshot.get("summaries", {})
            summary = summaries.get("free_energy_eV")
            if summary is not None and snapshot.get("parent_eligible"):
                row.update(
                    ordinary_path_height_eV=summary["forward_path_height_eV"],
                    reaction_energy_eV=summary["reaction_energy_eV"],
                    e0_path_height_eV=summaries["e0_energy_eV"][
                        "forward_path_height_eV"
                    ],
                    status="ordinary_converged",
                    commit_id=ordinary["commit_id"],
                )
                diagnostic = summaries.get("diagnostics", {})
                row.update(
                    energy_convention_difference_eV=diagnostic.get(
                        "barrier_difference_eV"
                    ),
                    energy_convention_within_tolerance=diagnostic.get(
                        "within_tolerance"
                    ),
                )
            elif not snapshot.get("parent_eligible"):
                row.update(
                    status="ordinary_invalid",
                    reason=json.dumps(snapshot.get("check", {}).get("reasons", [])),
                    commit_id=ordinary["commit_id"],
                )
        if config.neb.band.climbing.enabled:
            final = queue.receipt(_task_id(candidate, "force_validation"))
            climbing = queue.receipt(_task_id(candidate, "climbing"))
            receipt = final or climbing
            if receipt is not None:
                document = repository.read(receipt["commit_id"])
                snapshot = document["snapshot"]
                row["commit_id"] = receipt["commit_id"]
                if snapshot.get("barrier_eligible"):
                    summaries = snapshot["summaries"]
                    summary = summaries["free_energy_eV"]
                    row.update(
                        status="ci_valid",
                        ci_activation_barrier_eV=summary["forward_path_height_eV"],
                        reaction_energy_eV=summary["reaction_energy_eV"],
                        e0_path_height_eV=summaries["e0_energy_eV"][
                            "forward_path_height_eV"
                        ],
                    )
                    diagnostic = summaries.get("diagnostics", {})
                    row.update(
                        energy_convention_difference_eV=diagnostic.get(
                            "barrier_difference_eV"
                        ),
                        energy_convention_within_tolerance=diagnostic.get(
                            "within_tolerance"
                        ),
                    )
                elif final is not None or not snapshot.get("parent_eligible"):
                    row.update(
                        status="ci_invalid",
                        reason=json.dumps(snapshot.get("check", {}).get("reasons", [])),
                    )
                else:
                    row["status"] = "awaiting_force_validation"
        for endpoint in ("endpoint_initial", "endpoint_final"):
            receipt = queue.receipt(_task_id(candidate, endpoint))
            if receipt is not None and not receipt.get("eligible"):
                document = repository.read(receipt["commit_id"])
                row.update(
                    status="endpoint_invalid",
                    reason=json.dumps(document["snapshot"].get("reaction_check", {})),
                    commit_id=receipt["commit_id"],
                )
        failed = [
            (task["stage_id"], states[task["task_id"]])
            for task in tasks
            if task["band_id"] == candidate
            and states[task["task_id"]] is not None
            and states[task["task_id"]]["status"] == "failed"
        ]
        if (
            row["status"]
            not in {"ci_valid", "ci_invalid", "ordinary_invalid", "endpoint_invalid"}
            and failed
        ):
            direct = [
                (stage, state)
                for stage, state in failed
                if state.get("reason") != "blocked_parent"
            ]
            stage, state = (direct or failed)[0]
            row.update(
                status="calculation_failed" if direct else "blocked_parent",
                reason=stage + ": " + str(state.get("reason")),
            )
        rows.append(row)
    report = root / "reports/neb"
    report.mkdir(parents=True, exist_ok=True)
    with (report / "candidate_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    counts = queue.counts()
    registered = (
        bool(tasks)
        and counts["total"] == len(tasks)
        and all(state is not None for state in states.values())
    )
    terminal = registered and all(
        state["status"] in {"done", "failed"} for state in states.values()
    )
    status = {
        "schema_version": 1,
        "calculation_type": "vasp_neb",
        "candidate_count": len(rows),
        "valid_ci_candidates": sum(row["status"] == "ci_valid" for row in rows),
        "queue": counts,
        "complete": terminal,
        "interpretation": "finite-search chemical path barriers; not potential-dependent electrochemical kinetics",
        "candidates": rows,
    }
    write_atomic_yaml(
        report / "status.yaml",
        status,
        replace_existing=(report / "status.yaml").exists(),
    )
    return status


def collect_neb(campaign):
    """재계산 없이 채택된 불변 평가만 읽어 파생 출력을 복구하고 동일 기준으로 집계한다."""
    from arcas.workflows.tower_vasp.configuration import load_campaign_tower_vasp_config

    root = Path(campaign).expanduser().resolve()
    config = load_campaign_tower_vasp_config(root)
    queue = TowerVaspFileQueue(
        root, shard_count=int(config.hpc.worker["queue_state_shard_count"])
    )
    repository = BandRepository(root)
    for case in _cases(root):
        ordinary = "ordinary" if config.neb.parent is None else "ordinary_parent"
        choices = [
            ("ordinary", queue.receipt(_task_id(case["candidate_id"], ordinary)))
        ]
        if config.neb.band.climbing.enabled:
            choices.append(
                (
                    "climbing",
                    queue.receipt(_task_id(case["candidate_id"], "force_validation"))
                    or queue.receipt(_task_id(case["candidate_id"], "climbing")),
                )
            )
        for stage, receipt in choices:
            if receipt is None:
                continue
            snapshot = repository.read(receipt["commit_id"])["snapshot"]
            result = _stage_result(snapshot)
            summaries, plot_config = _analyse(root, case, result, config)
            status = (
                "ci_valid"
                if snapshot.get("barrier_eligible")
                else "ordinary_path"
                if stage == "ordinary" and snapshot.get("parent_eligible")
                else "invalid_or_awaiting_force"
            )
            _export(
                root,
                case["candidate_id"],
                stage,
                receipt["commit_id"],
                summaries["free_energy_eV"],
                [
                    {"stage_id": stage, "step": step, "residual": residual}
                    for step, residual in result.residual_history
                ],
                plot_config,
                status,
            )
    return finalize_neb(root)
