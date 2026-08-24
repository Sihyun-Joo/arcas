"""현재 서버와 누리온 사이 Tower VASP tgz bundle을 안전하게 만든다."""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import yaml

from arcas.config.checksums import file_sha256
from arcas.workflows.tower_vasp.configuration import TowerVaspConfig


_BOOTSTRAP_NURION_YAML_MAX_BYTES = 1024 * 1024


def find_arcas_git_repository(start: str | Path | None = None) -> Path:
    """module 또는 명시 경로에서 위로 올라가 ARCAS Git 저장소 root를 찾는다.

    누리온에서는 정확한 commit의 clone을 editable install해 사용합니다. 일반 wheel처럼
    ``.git``이 없는 설치본은 commit 일치를 증명할 수 없으므로 명확히 거부합니다.
    """

    origin = Path(__file__).resolve() if start is None else Path(start).expanduser().resolve()
    candidates = (origin, *origin.parents) if origin.is_dir() else origin.parents
    for candidate in candidates:
        if (candidate / "pyproject.toml").is_file() and (candidate / ".git").exists():
            return candidate
    raise RuntimeError(
        "ARCAS Git repository was not found. Clone the repository, checkout the "
        "required commit, and install it with 'pip install -e .'."
    )


def read_clean_arcas_git_identity(repository_directory: str | Path) -> dict[str, object]:
    """clean ARCAS checkout의 commit·origin remote·branch를 읽는다.

    이 함수는 Git을 변경하지 않습니다. dirty source를 허용하면 같은 commit ID가 서로 다른
    Python 코드를 뜻하게 되므로 bundle 생성과 누리온 제출 모두에서 중단합니다.
    """

    root = Path(repository_directory).expanduser().resolve()

    def output(*arguments: str, allow_no_value: bool = False) -> str | None:
        """읽기 전용 Git 명령 하나를 실행하고 실패를 숨기지 않는다."""

        try:
            completed = subprocess.run(
                ["git", *arguments],
                cwd=root,
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Git executable is required for Tower VASP") from exc
        if completed.returncode != 0:
            if allow_no_value:
                return None
            raise RuntimeError(
                f"Git command failed ({' '.join(arguments)}): "
                f"{completed.stderr.strip()}"
            )
        return completed.stdout.strip()

    commit = str(output("rev-parse", "HEAD"))
    # 누리온 기본 Git 1.8에는 ``git remote get-url``이 없습니다. 같은 값을 오래된
    # Git에서도 지원하는 config 조회로 읽어 login-node PATH 우회에 의존하지 않습니다.
    remote_url = str(output("config", "--get", "remote.origin.url"))
    status = str(output("status", "--porcelain", "--untracked-files=all"))
    branch_reference = output("symbolic-ref", "-q", "HEAD", allow_no_value=True)
    branch = (
        None
        if branch_reference is None
        else str(branch_reference).removeprefix("refs/heads/")
    )
    if len(commit) != 40:
        raise RuntimeError(f"Git returned an invalid commit ID: {commit!r}")
    if not remote_url:
        raise RuntimeError("ARCAS Git repository requires a non-empty origin remote")
    if status:
        changed = status.splitlines()
        preview = changed[:10]
        suffix = " ..." if len(changed) > len(preview) else ""
        raise RuntimeError(
            "ARCAS worktree must be clean before Tower VASP execution: "
            f"{preview}{suffix}"
        )
    return {
        "commit": commit,
        "remote_url": remote_url,
        "branch": branch,
        "worktree_clean": True,
    }


def git_remote_repository_name(remote_url: str) -> str:
    """SSH port 표현이 달라도 같은 GitHub owner/repository를 비교할 이름을 반환한다."""

    value = str(remote_url).strip().rstrip("/")
    if not value:
        raise ValueError("Git remote URL cannot be empty")
    if value.endswith(".git"):
        value = value[:-4]
    path = value.split(":", 1)[-1] if "://" not in value else value.split("/", 3)[-1]
    pieces = [piece for piece in path.replace("\\", "/").split("/") if piece]
    if len(pieces) < 2:
        raise ValueError(f"cannot identify Git repository from remote: {remote_url!r}")
    return "/".join(pieces[-2:])


def verify_arcas_source_snapshot(
    source_directory: str | Path,
) -> dict[str, object]:
    """campaign source snapshot의 원본 파일 집합과 모든 SHA256을 다시 검사한다.

    Python은 import할 때 source 옆 ``__pycache__``에 bytecode를 만들 수 있습니다. 이 cache는
    Git 원본도 실행 계약도 아니므로 파일 집합 비교에서만 제외합니다. 그 밖의 추가 파일과
    metadata에 기록된 원본 파일의 byte 변경은 계속 즉시 거부합니다.
    """

    source = Path(source_directory).expanduser().resolve()
    metadata_path = source.parent / "arcas_source_snapshot.yaml"
    if not source.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError(source if not source.is_dir() else metadata_path)
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    entries = metadata.get("file_sha256") if isinstance(metadata, dict) else None
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != 1
        or not isinstance(entries, dict)
    ):
        raise ValueError("invalid ARCAS runtime source snapshot metadata")
    actual_files = {
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(source).parts
    }
    if actual_files != set(entries):
        raise RuntimeError("ARCAS runtime source snapshot has wrong files")
    for relative, expected in entries.items():
        if file_sha256(source / relative) != expected:
            raise RuntimeError(f"ARCAS runtime source file changed: {relative}")
    canonical = "\n".join(f"{name}\0{entries[name]}" for name in sorted(entries))
    actual_tree = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if actual_tree != metadata.get("source_tree_sha256"):
        raise RuntimeError("ARCAS runtime source tree hash is inconsistent")
    return metadata


def copy_arcas_source_snapshot(
    repository_directory: str | Path,
    destination_directory: str | Path,
    *,
    expected_commit: str,
) -> tuple[Path, dict[str, str]]:
    """검증된 commit의 Git-tracked ``src/arcas``만 campaign runtime에 고정한다.

    누리온 clone을 계산 도중 ``git pull``하면 이미 제출된 PBS job도 새 코드를 import할 수
    있습니다. Controller/worker는 이 snapshot만 PYTHONPATH로 사용하므로 campaign 시작 뒤
    live checkout 변경과 분리됩니다.
    """

    repository = Path(repository_directory).expanduser().resolve()
    destination = Path(destination_directory).expanduser().resolve()
    identity = read_clean_arcas_git_identity(repository)
    if identity["commit"] != expected_commit:
        raise RuntimeError("ARCAS source snapshot commit differs from campaign manifest")
    completed = subprocess.run(
        ["git", "ls-files", "-z", "--", "src/arcas"],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    relative_paths = tuple(
        Path(value.decode("utf-8"))
        for value in completed.stdout.split(b"\0")
        if value
    )
    if not relative_paths:
        raise RuntimeError("Git has no tracked src/arcas files")
    entries = {
        path.relative_to("src").as_posix(): file_sha256(repository / path)
        for path in relative_paths
    }
    canonical = "\n".join(f"{name}\0{entries[name]}" for name in sorted(entries))
    tree_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    metadata = {
        "schema_version": 1,
        "commit": expected_commit,
        "source_tree_sha256": tree_sha256,
        "file_sha256": entries,
    }
    metadata_path = destination.parent / "arcas_source_snapshot.yaml"
    if destination.is_dir():
        if metadata_path.is_file():
            existing = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
            if existing != metadata:
                raise RuntimeError("existing ARCAS runtime source snapshot has changed")
        else:
            from arcas.storage import write_atomic_yaml

            write_atomic_yaml(metadata_path, metadata, replace_existing=False)
        verify_arcas_source_snapshot(destination)
        return destination, entries
    if destination.exists() or metadata_path.exists():
        raise RuntimeError("ARCAS runtime source snapshot is incomplete")
    temporary = Path(
        tempfile.mkdtemp(prefix=".arcas-source-", dir=destination.parent)
    )
    try:
        for source_relative in relative_paths:
            relative = source_relative.relative_to("src")
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repository / source_relative, target)
        for relative, digest in entries.items():
            if file_sha256(temporary / relative) != digest:
                raise RuntimeError(f"ARCAS source changed while copying: {relative}")
        os.replace(temporary, destination)
        from arcas.storage import write_atomic_yaml

        write_atomic_yaml(metadata_path, metadata, replace_existing=False)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination, entries


def _campaign_files(campaign_directory: Path) -> tuple[Path, ...]:
    """checksum 파일 자체를 제외한 일반 파일을 상대경로 순으로 반환한다."""

    return tuple(
        sorted(
            path
            for path in campaign_directory.rglob("*")
            if path.is_file() and path.name != "checksums.sha256"
        )
    )


def write_directory_checksums(directory: str | Path) -> Path:
    """Tower VASP 산출물의 모든 일반 파일 SHA256을 원자적으로 기록한다.

    campaign bundle과 완료 결과 subset이 같은 checksum 형식과 쓰기 안전성을 공유합니다.
    ``checksums.sha256`` 자체는 순환 참조가 되므로 목록에서 제외합니다.
    """

    campaign_directory = Path(directory).expanduser().resolve()
    if not campaign_directory.is_dir():
        raise FileNotFoundError(campaign_directory)
    target = campaign_directory / "checksums.sha256"
    lines = [
        f"{file_sha256(path)}  {path.relative_to(campaign_directory).as_posix()}"
        for path in _campaign_files(campaign_directory)
    ]
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".checksums-",
        suffix=".tmp",
        dir=campaign_directory,
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write("\n".join(lines) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def _read_checksum_lines(bundle_directory: Path) -> dict[str, str]:
    """checksums.sha256를 엄격한 digest→relative path mapping으로 읽는다."""

    path = bundle_directory / "checksums.sha256"
    if not path.is_file():
        raise FileNotFoundError(path)
    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"invalid checksum line {line_number}")
        digest, relative_text = parts
        relative = PurePosixPath(relative_text)
        if relative.is_absolute() or ".." in relative.parts or relative_text in values:
            raise ValueError(f"unsafe or duplicate checksum path: {relative_text!r}")
        values[relative_text] = digest
    if not values:
        raise ValueError("checksums.sha256 cannot be empty")
    return values


def verify_nurion_bundle(
    bundle_directory: str | Path,
    *,
    allow_runtime_files: bool = False,
) -> None:
    """추출된 bundle의 필수 파일, checksum과 중복 task ID를 검사한다.

    입력값
    ------
    bundle_directory
        tgz 내부 최상위 campaign directory.

    오류
    ----
    manifest/config/input/Git provenance/checksum 중 하나라도 없거나 바뀌었으면 누리온 계산을
    시작하지 않습니다.
    """

    root = Path(bundle_directory).expanduser().resolve()
    required = (
        "manifest.yaml",
        "configs/bundle_config.yaml",
        "configs/energy_force.yaml",
        "configs/nurion_template.yaml",
        "configs/execution.yaml",
        "configs/anomalies.yaml",
        "configs/calculation_methods.yaml",
        "configs/execution_batch_profiles.yaml",
        "inputs/prepared_frames",
        "inputs/sevennet_results",
        "inputs/vasp_tasks",
        "provenance/arcas_git.yaml",
        "provenance/reference_pool.yaml",
        "provenance/input_hashes.yaml",
    )
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise ValueError(f"Tower VASP bundle is missing required paths: {missing}")
    # protocol snapshot은 2026-08-18부터 관례 이름을 쓰고, 그 전 campaign(v4 결과 등)은
    # 원본 파일명을 쓴다. 완료된 옛 결과의 재검증(subset export)이 계속 가능해야 하므로
    # 두 이름 중 정확히 하나를 요구한다.
    protocol_snapshots = [
        name
        for name in ("configs/vasp_protocol.yaml", "configs/oc20_rpbe_d3_static.yaml")
        if (root / name).is_file()
    ]
    if len(protocol_snapshots) != 1:
        raise ValueError(
            "Tower VASP bundle requires exactly one VASP protocol snapshot "
            f"(found: {protocol_snapshots})"
        )
    checksums = _read_checksum_lines(root)
    actual_files = {
        path.relative_to(root).as_posix() for path in _campaign_files(root)
    }
    checksum_paths = set(checksums)
    paths_match = (
        checksum_paths.issubset(actual_files)
        if allow_runtime_files
        else checksum_paths == actual_files
    )
    if not paths_match:
        raise ValueError(
            "bundle checksum paths do not match actual files: "
            f"missing={sorted(actual_files.difference(checksums))}, "
            f"extra={sorted(checksum_paths.difference(actual_files))}"
        )
    for relative, expected in checksums.items():
        actual = file_sha256(root / relative)
        if actual != expected:
            raise ValueError(f"bundle checksum mismatch: {relative}")
    manifest = yaml.safe_load((root / "manifest.yaml").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("invalid Tower VASP manifest")
    arcas_source = manifest.get("arcas_source")
    if not isinstance(arcas_source, dict):
        raise ValueError("Tower VASP manifest requires arcas_source provenance")
    commit = str(arcas_source.get("commit", ""))
    source_hash = str(arcas_source.get("source_tree_sha256", ""))
    if (
        len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit.lower())
        or len(source_hash) != 64
        or not bool(arcas_source.get("worktree_clean"))
        or not str(arcas_source.get("remote_url", "")).strip()
    ):
        raise ValueError("Tower VASP manifest has invalid ARCAS Git provenance")

    # PyArrow는 여기서만 지연 import합니다. 일반 bundle 보안 검사 전에 compiled dependency를
    # 불러올 필요가 없고, task table은 수백 행의 작은 입력입니다.
    import pyarrow.parquet as pq

    task_paths = sorted((root / "inputs/vasp_tasks").glob("part-*.parquet"))
    if not task_paths:
        raise ValueError("Tower VASP bundle has no task part")
    task_ids: list[str] = []
    for path in task_paths:
        task_ids.extend(pq.read_table(path, columns=["task_id"])["task_id"].to_pylist())
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Tower VASP bundle contains duplicate task_id values")


def create_nurion_bundle(
    campaign_directory: str | Path,
    output_tgz: str | Path,
    tower_config: TowerVaspConfig,
) -> Path:
    """검증된 campaign directory를 checksum 포함 tgz로 원자적으로 묶는다.

    입력값
    ------
    campaign_directory
        manifest, Git provenance, config snapshot과 prepared input이 있는 directory.
    output_tgz
        새 tgz 경로. 기존 파일은 덮어쓰지 않습니다.
    tower_config
        archive member/비압축 크기 상한을 제공하는 immutable 설정.

    반환값
    ------
    다시 열어 checksum 검증까지 통과한 tgz ``Path``.
    """

    root = Path(campaign_directory).expanduser().resolve()
    output = Path(output_tgz).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    if output.exists():
        raise FileExistsError(output)
    write_directory_checksums(root)
    verify_nurion_bundle(root)

    handle = tempfile.NamedTemporaryFile(
        prefix=".tower-vasp-",
        suffix=".tgz.tmp",
        dir=output.parent,
        delete=False,
    )
    temporary = Path(handle.name)
    handle.close()
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
                    for path in sorted([root, *root.rglob("*")]):
                        relative = path.relative_to(root.parent).as_posix()
                        info = archive.gettarinfo(str(path), arcname=relative)
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.mtime = 0
                        if path.is_file():
                            with path.open("rb") as source:
                                archive.addfile(info, source)
                        else:
                            archive.addfile(info)
        extracted_parent = Path(tempfile.mkdtemp(prefix=".verify-bundle-", dir=output.parent))
        try:
            extracted = extract_nurion_bundle(temporary, extracted_parent)
            verify_nurion_bundle(extracted)
        finally:
            import shutil

            shutil.rmtree(extracted_parent, ignore_errors=True)
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def _safe_member_path(member_name: str) -> PurePosixPath:
    """tar member가 bundle 상대경로 안에만 있는지 검사한다."""

    path = PurePosixPath(member_name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe archive member path: {member_name!r}")
    return path


def extract_nurion_bundle(
    bundle_path: str | Path,
    campaign_parent_directory: str | Path,
    *,
    bundle_validation: Mapping[str, Any] | None = None,
) -> Path:
    """tgz를 path traversal/link/size 검사 후 새 campaign directory에만 푼다.

    누리온 공개 제출은 archive 내부 값을 신뢰하지 않고 사용자가 지정한 외부 runtime YAML의
    bundle-validation 한도를 전달합니다. None fallback은 현재 서버에서 방금 만든 bundle을
    다시 여는 자체 검증에만 사용합니다.
    """

    bundle = Path(bundle_path).expanduser().resolve()
    parent = Path(campaign_parent_directory).expanduser().resolve()
    if not bundle.is_file():
        raise FileNotFoundError(bundle)
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    with tarfile.open(bundle, mode="r:gz") as archive:
        members = archive.getmembers()
        safe_paths = [_safe_member_path(member.name) for member in members]
        roots = {path.parts[0] for path in safe_paths}
        if len(roots) != 1:
            raise ValueError("Tower VASP archive must contain exactly one top-level directory")
        for member in members:
            if member.issym() or member.islnk() or not (member.isdir() or member.isfile()):
                raise ValueError(f"unsupported archive member type: {member.name}")
        template_members = [
            member
            for member, path in zip(members, safe_paths, strict=True)
            if tuple(path.parts[-2:]) == ("configs", "nurion_template.yaml")
        ]
        if len(template_members) != 1:
            raise ValueError(
                "archive requires exactly one configs/nurion_template.yaml"
            )
        try:
            if bundle_validation is None:
                template_member = template_members[0]
                if template_member.size > _BOOTSTRAP_NURION_YAML_MAX_BYTES:
                    raise ValueError(
                        "bundled Nurion template exceeds bootstrap size limit"
                    )
                handle = archive.extractfile(template_member)
                if handle is None:
                    raise ValueError("cannot read bundled Nurion template")
                template_document = yaml.safe_load(handle.read().decode("utf-8"))
                limits = template_document["bundle_validation"]
            else:
                limits = bundle_validation
            maximum_members = int(limits["maximum_archive_members"])
            maximum_bytes = int(limits["maximum_uncompressed_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Nurion bundle-validation limits are invalid") from exc
        if len(members) > maximum_members:
            raise ValueError("archive member count exceeds bundled Nurion limit")
        if sum(member.size for member in members if member.isfile()) > maximum_bytes:
            raise ValueError("archive uncompressed bytes exceed bundled Nurion limit")

        final = parent / next(iter(roots))
        if final.exists():
            # 제출 뒤에는 queue/result/runtime 파일이 추가됩니다. 원래 bundle에 checksum으로
            # 고정된 파일이 그대로인지 모두 검사하되 정상 runtime 산출물의 존재는 허용합니다.
            verify_nurion_bundle(final, allow_runtime_files=True)
            return final
        temporary_root = Path(tempfile.mkdtemp(prefix=".extract-tower-vasp-", dir=parent))
        try:
            for member, safe_path in zip(members, safe_paths, strict=True):
                destination = temporary_root.joinpath(*safe_path.parts)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"cannot read archive file: {member.name}")
                with destination.open("xb") as output_handle:
                    while chunk := source.read(1024 * 1024):
                        output_handle.write(chunk)
            extracted = temporary_root / next(iter(roots))
            verify_nurion_bundle(extracted)
            os.replace(extracted, final)
        except Exception:
            import shutil

            shutil.rmtree(temporary_root, ignore_errors=True)
            raise
        else:
            temporary_root.rmdir()
        return final
