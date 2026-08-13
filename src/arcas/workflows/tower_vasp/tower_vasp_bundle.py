"""현재 서버와 누리온 사이 Tower VASP tgz bundle을 안전하게 만든다."""

from __future__ import annotations

import gzip
import os
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import yaml

from arcas.config.checksums import file_sha256
from arcas.workflows.tower_vasp.tower_vasp_config import TowerVaspConfig


_BOOTSTRAP_NURION_YAML_MAX_BYTES = 1024 * 1024


def _campaign_files(campaign_directory: Path) -> tuple[Path, ...]:
    """checksum 파일 자체를 제외한 일반 파일을 상대경로 순으로 반환한다."""

    return tuple(
        sorted(
            path
            for path in campaign_directory.rglob("*")
            if path.is_file() and path.name != "checksums.sha256"
        )
    )


def _write_checksums(campaign_directory: Path) -> Path:
    """campaign 모든 파일의 SHA256 목록을 임시 파일 뒤 원자적으로 쓴다."""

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
    manifest/config/input/wheel/checksum 중 하나라도 없거나 바뀌었으면 누리온 계산을
    시작하지 않습니다.
    """

    root = Path(bundle_directory).expanduser().resolve()
    required = (
        "manifest.yaml",
        "configs/energy_force.yaml",
        "configs/nurion.yaml",
        "configs/oc20_rpbe_d3_static.yaml",
        "inputs/frames",
        "inputs/sevennet_results",
        "inputs/tasks",
        "package",
    )
    missing = [name for name in required if not (root / name).exists()]
    if missing:
        raise ValueError(f"Tower VASP bundle is missing required paths: {missing}")
    wheels = tuple((root / "package").glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"Tower VASP bundle requires exactly one wheel; found={len(wheels)}")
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

    # PyArrow는 여기서만 지연 import합니다. 일반 bundle 보안 검사 전에 compiled dependency를
    # 불러올 필요가 없고, task table은 수백 행의 작은 입력입니다.
    import pyarrow.parquet as pq

    task_paths = sorted((root / "inputs/tasks").glob("part-*.parquet"))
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
        manifest, exact wheel, config snapshot과 prepared input이 있는 directory.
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
    _write_checksums(root)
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
) -> Path:
    """tgz를 path traversal/link/size 검사 후 새 campaign directory에만 푼다."""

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
        nurion_members = [
            member
            for member, path in zip(members, safe_paths, strict=True)
            if tuple(path.parts[-2:]) == ("configs", "nurion.yaml")
        ]
        if len(nurion_members) != 1:
            raise ValueError("archive requires exactly one configs/nurion.yaml")
        nurion_member = nurion_members[0]
        if nurion_member.size > _BOOTSTRAP_NURION_YAML_MAX_BYTES:
            raise ValueError("bundled nurion.yaml exceeds bootstrap size limit")
        handle = archive.extractfile(nurion_member)
        if handle is None:
            raise ValueError("cannot read bundled nurion.yaml")
        nurion_document = yaml.safe_load(handle.read().decode("utf-8"))
        try:
            limits = nurion_document["bundle_validation"]
            maximum_members = int(limits["maximum_archive_members"])
            maximum_bytes = int(limits["maximum_uncompressed_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("bundled nurion.yaml has invalid archive limits") from exc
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
