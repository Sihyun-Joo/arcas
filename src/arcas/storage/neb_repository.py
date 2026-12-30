"""Saves NEB band and optimizer state in complete manifest units.

Accepts only snapshot datatype to avoid the computational layer being aware of the filesystem.
Physical barrier arithmetic is handled by properties and here preserves the computed summary
unchanged.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import fields
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.io.jsonio import decode, encode
from ase.io.trajectory import Trajectory

from arcas.calculations.neb.results import NEBCheckpoint, NEBResult, NEBSnapshot
from arcas.config.checksums import file_sha256, text_sha256
from arcas.storage.atomic_documents import write_atomic_yaml
from arcas.storage.fingerprints import atoms_fingerprint
from arcas.storage.parquet_parts import validate_part_name, write_temp_table

NEB_SCHEMA_VERSION = 1


def _plain(value: Any) -> Any:
    """Preserve comparable metadata without executing objects or pickle."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    return value


def _digest(value: Any) -> str:
    return text_sha256(json.dumps(_plain(value), sort_keys=True, allow_nan=False))


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"NEB document must be a mapping: {path}")
    return value


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        # The fsync file is required and only directory fsync is delegated to filesystem
        # support.
        pass


def _install_file(temporary: Path, target: Path) -> None:
    """Determine the name to reference in manifest after ensuring data integrity."""
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    if target.exists():
        if file_sha256(target) != file_sha256(temporary):
            raise FileExistsError(f"immutable NEB data differs: {target}")
        temporary.unlink()
    else:
        os.replace(temporary, target)
        _fsync_directory(target.parent)


def _atomic_bytes(target: Path, data: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".arcas-", delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _install_file(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _immutable_yaml(target: Path, document: Mapping[str, Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    plain = _plain(document)
    if target.exists():
        if _read_yaml(target) != plain:
            raise FileExistsError(f"immutable NEB document differs: {target}")
        return target
    return write_atomic_yaml(target, plain, replace_existing=False)


def _checked_data(manifest_path: Path, manifest: Mapping[str, Any], key: str) -> Path:
    entry = manifest[key]
    root = manifest_path.parent
    target = (root / entry["path"]).resolve()
    # Manifest is a restart input, so boundaries are checked to prevent unintended reading of
    # external paths.
    run_root = (
        manifest_path.parents[1]
        if manifest_path.parent.name == "commits"
        else manifest_path.parents[2]
    )
    if not target.is_relative_to(run_root.resolve()):
        raise ValueError("NEB manifest data path escapes run directory")
    if file_sha256(target) != entry["sha256"]:
        raise ValueError(f"NEB data checksum mismatch: {target}")
    return target


def _schema() -> pa.Schema:
    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("calculation_id", pa.string()),
            ("run_id", pa.string()),
            ("stage_id", pa.string()),
            ("stage_type", pa.string()),
            ("stage_step", pa.int64()),
            ("global_step", pa.int64()),
            ("image_index", pa.int32()),
            ("n_images_total", pa.int32()),
            ("natoms", pa.int32()),
            ("positions_A_flat", pa.list_(pa.float64())),
            ("cell_A_flat", pa.list_(pa.float64())),
            ("energy_eV", pa.float64()),
            ("raw_forces_eV_A_flat", pa.list_(pa.float64())),
            ("neb_forces_eV_A_flat", pa.list_(pa.float64())),
            ("idpp_objective", pa.float64()),
            ("idpp_gradient_flat", pa.list_(pa.float64())),
            ("is_endpoint", pa.bool_()),
            ("is_climbing_image", pa.bool_()),
        ]
    )


def _snapshot_rows(
    snapshot: NEBSnapshot, run_id: str, calculation_id: str
) -> list[dict[str, Any]]:
    positions = np.asarray(snapshot.positions_A)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("snapshot positions must have shape (images, atoms, 3)")
    n_images, natoms, _ = positions.shape
    if n_images < 3 or not np.isfinite(positions).all():
        raise ValueError("snapshot must contain a finite complete band")
    rows = []
    for index in range(n_images):
        endpoint = index in (0, n_images - 1)

        def vector(values: Any, *, projected: bool = False) -> list[float] | None:
            if values is None or (projected and endpoint):
                return None
            array = np.asarray(values)
            if array.shape != positions.shape or not np.isfinite(array[index]).all():
                raise ValueError("snapshot force/gradient shape or values are invalid")
            return array[index].reshape(-1).tolist()

        def scalar(values: Any) -> float | None:
            if values is None:
                return None
            array = np.asarray(values)
            if array.shape != (n_images,) or not np.isfinite(array).all():
                raise ValueError(
                    "snapshot energy/objective shape or values are invalid"
                )
            return float(array[index])

        rows.append(
            dict(
                schema_version=NEB_SCHEMA_VERSION,
                calculation_id=calculation_id,
                run_id=run_id,
                stage_id=snapshot.stage_id,
                stage_type=snapshot.stage_type,
                stage_step=snapshot.stage_step,
                global_step=snapshot.global_step,
                image_index=index,
                n_images_total=n_images,
                natoms=natoms,
                positions_A_flat=positions[index].reshape(-1).tolist(),
                cell_A_flat=np.asarray(snapshot.cell_A).reshape(-1).tolist(),
                energy_eV=scalar(snapshot.energies_eV),
                raw_forces_eV_A_flat=vector(snapshot.raw_forces_eV_A),
                neb_forces_eV_A_flat=vector(snapshot.neb_forces_eV_A, projected=True),
                idpp_objective=scalar(snapshot.idpp_objectives),
                idpp_gradient_flat=vector(snapshot.idpp_gradients),
                is_endpoint=endpoint,
                is_climbing_image=index == snapshot.climbing_image_index,
            )
        )
    return rows


def _validate_checkpoint_band(checkpoint: NEBCheckpoint, snapshot: NEBSnapshot) -> None:
    """Verify the structural and physical E/F of the same generation while not comparing the IDPP
    objective.
    """
    if (
        snapshot.stage_id != checkpoint.stage_id
        or snapshot.stage_step != checkpoint.stage_step
        or snapshot.global_step != checkpoint.global_step
        or not np.array_equal(snapshot.positions_A, checkpoint.band_positions_A)
    ):
        raise ValueError("checkpoint and band are different generations")
    for name in ("numbers", "cell_A", "pbc", "mobility_mask"):
        if not np.array_equal(getattr(snapshot, name), getattr(checkpoint, name)):
            raise ValueError(f"checkpoint band mismatch: {name}")
    if checkpoint.energies_eV is not None and snapshot.energies_eV is not None:
        for name in ("energies_eV", "raw_forces_eV_A"):
            if not np.array_equal(getattr(snapshot, name), getattr(checkpoint, name)):
                raise ValueError(
                    f"checkpoint physical reference differs from band: {name}"
                )


class NEBRunRepository:
    """A calculation lock and append-only NEB run repository for a single Linux host.

    Parameters
    ----------
    output_dir
        Root directory for NEB results separate from the existing calculation repository.

    Notes
    -----
    The full execution of the same calculation must be performed within calculation_lock. This
    is not an API that guarantees concurrent execution across multiple hosts in a distributed
    filesystem.
    """

    def __init__(self, output_dir: str | Path):
        self.root = Path(output_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._held_calculations: set[str] = set()

    @contextmanager
    def _file_lock(self, path: Path, *, blocking: bool = False):
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+") as handle:
            try:
                fcntl.flock(
                    handle.fileno(), fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
                )
            except BlockingIOError as error:
                raise RuntimeError(f"NEB writer is already active: {path}") from error
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def calculation_lock(self, calculation_id: str):
        """Prevent the simultaneous execution of r01/r02 calculations for the same calculation before run
        number.
        """
        if calculation_id in self._held_calculations:
            raise RuntimeError("calculation lock is not reentrant")
        with self._file_lock(
            self.root / "locks" / f"{text_sha256(calculation_id)}.lock"
        ):
            self._held_calculations.add(calculation_id)
            try:
                yield
            finally:
                self._held_calculations.remove(calculation_id)

    def _retry_directory(self, case_id: str) -> Path:
        """Retry the boundary saving without interpreting the case name as a file path.

        Input: a non-empty string case_id. Function: creates a case SHA path inside the
        repository and avoids symlink traversal. Returns: a normalized retry journal directory
        Path. The actual directory is not created. Error: empty case or symlink boundary
        violation raises ValueError. Note: the caller holds the calculation_lock when saving
        state and does not interpret physical cursor here.
        """
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("retry case_id must be a nonempty string")
        directory = self.root / "retries" / text_sha256(case_id)
        if directory.resolve() != directory:
            raise ValueError("retry directory must not traverse a symlink")
        return directory

    @staticmethod
    def _checked_retry_reference(
        directory: Path, reference: Mapping[str, Any], *, subdirectory: str
    ) -> Path:
        """Read only subdirectories with matching SHA and same case as the reference.

        Inputs: case directory, path/sha256 mapping, allowed subdirectory names. Function:
        Identifies files by rejecting absolute, parent, and symlink paths as well as invalid
        checksums. Returns: Verified actual file Path. Errors: Invalid reference type raises
        TypeError, boundary or hash violations raise ValueError; I/O errors are propagated.
        Note: Verify boundaries before hash computation to prevent reading other cases or
        external files.
        """
        if not isinstance(reference, Mapping):
            raise TypeError("retry reference must be a mapping")
        relative = reference.get("path")
        checksum = reference.get("sha256")
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(checksum, str)
            or len(checksum) != 64
            or any(character not in "0123456789abcdef" for character in checksum)
        ):
            raise ValueError("retry reference requires path and SHA-256")
        relative_path = Path(relative)
        target = directory / relative_path
        expected_parent = directory / subdirectory
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or target.resolve().parent != expected_parent
            or target.resolve() != target
        ):
            raise ValueError("retry reference path escapes its case directory")
        if file_sha256(target) != checksum:
            raise ValueError("retry reference checksum mismatch")
        return target

    def write_retry_state(self, case_id: str, document: Mapping[str, Any]) -> Path:
        """Preserve the previous attempt and advance the latest pointer atomically.

        Parameters
        ----------
        case_id: identity of the retry case owned by the workflow. document: references to
        request, cursor, attempts, and workflow state structure.

        Behavior
        --------
        First use invariant generation with matching state hash, then update the latest pointer
        atomically.

        Returns
        -------
        Path to generate new invariant YAML file.

        Raises
        ------
        Rejects incorrect case/document, damage to existing journal, and external paths or
        symlinks.

        Notes
        -----
        The caller holds the calculation_lock. It does not reacquire the lock or interpret the
        numerical policy, and generation records that were interrupted before pointer recording
        are not overwritten in the next save.
        """
        if not isinstance(document, Mapping):
            raise TypeError("retry document must be a mapping")
        plain = _plain(document)
        content_hash = _digest(plain)
        directory = self._retry_directory(case_id)
        # Overwrites the existing latest damage with the new state to prevent interruption of
        # the restart lineage.
        if (directory / "latest.yaml").exists() or (
            directory / "latest.yaml"
        ).is_symlink():
            self.read_retry_state(case_id)
        generations = directory / "generations"
        if generations.resolve() != generations:
            raise ValueError("retry generations directory must not traverse a symlink")
        generations.mkdir(parents=True, exist_ok=True)
        numbers = []
        for path in generations.glob("generation-*.yaml"):
            suffix = path.stem.removeprefix("generation-")
            if suffix.isdigit():
                numbers.append(int(suffix))
        generation = max(numbers, default=0) + 1
        target = generations / f"generation-{generation:08d}.yaml"
        if target.resolve() != target:
            raise ValueError("retry generation must not traverse a symlink")
        _immutable_yaml(
            target,
            {
                "schema_version": NEB_SCHEMA_VERSION,
                "kind": "retry_state",
                "case_id": case_id,
                "generation": generation,
                "content_sha256": content_hash,
                "document": plain,
            },
        )
        write_atomic_yaml(
            directory / "latest.yaml",
            {
                "schema_version": NEB_SCHEMA_VERSION,
                "kind": "retry_state_pointer",
                "case_id": case_id,
                "generation": generation,
                "data": {
                    "path": str(target.relative_to(directory)),
                    "sha256": file_sha256(target),
                },
            },
            replace_existing=(directory / "latest.yaml").exists(),
        )
        return target

    def read_retry_state(self, case_id: str) -> dict[str, Any] | None:
        """Return only the workflow for the case generation matching the latest commit.

        Parameters
        ----------
        case_id: Identity of the retry case to be read.

        Behavior
        --------
        Checks both the path and file hash of the latest and the case and content hash of the
        generation.

        Returns
        -------
        dict of workflow state. None if no journal has been committed yet.

        Raises
        ------
        Rejects ValueError for other case/generation issues, checksum damage, and external paths
        or symlinks.

        Notes
        -----
        Orphan generation is not arbitrarily selected, and the physical validity is not
        assessed.
        """
        directory = self._retry_directory(case_id)
        pointer_path = directory / "latest.yaml"
        if pointer_path.is_symlink():
            raise ValueError("retry latest pointer must not be a symlink")
        if not pointer_path.exists():
            return None
        pointer = _read_yaml(pointer_path)
        if (
            pointer.get("schema_version") != NEB_SCHEMA_VERSION
            or pointer.get("kind") != "retry_state_pointer"
            or pointer.get("case_id") != case_id
        ):
            raise ValueError("retry state pointer identity mismatch")
        generation = pointer.get("generation")
        if type(generation) is not int or generation < 1:
            raise ValueError("retry state generation must be a positive integer")
        target = self._checked_retry_reference(
            directory, pointer.get("data"), subdirectory="generations"
        )
        if target.name != f"generation-{generation:08d}.yaml":
            raise ValueError("retry state generation path mismatch")
        state = _read_yaml(target)
        document = state.get("document")
        if (
            state.get("schema_version") != NEB_SCHEMA_VERSION
            or state.get("kind") != "retry_state"
            or state.get("case_id") != case_id
            or state.get("generation") != generation
            or not isinstance(document, dict)
        ):
            raise ValueError("retry state generation identity mismatch")
        if state.get("content_sha256") != _digest(document):
            raise ValueError("retry state content checksum mismatch")
        return document

    def write_retry_structure(self, case_id: str, atoms: Atoms) -> dict[str, str]:
        """Persist the atomic trajectory as an immutable ASE JSON and enable content-based referencing.

        Parameters
        ----------
        case_id: The retry case containing the structure. atoms: ASE Atoms to preserve.

        Behavior
        --------
        Serializes the original coordinates, atomic arrangement, and constraints, and uses the
        content's hash as the filename.

        Returns
        -------
        A dict containing the relative path and sha256 of the same case.

        Raises
        ------
        Inputs other than ASE Atoms raise TypeError; external paths or symlinks raise
        ValueError.

        Notes
        -----
        Does not modify the caller's structure and does not save the calculator or new energy
        evaluation.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError("retry structure must be ASE Atoms")
        directory = self._retry_directory(case_id)
        data = encode(atoms.todict()).encode("utf-8")
        identity = text_sha256(data.decode("utf-8"))
        target = directory / "structures" / f"{identity}.json"
        if target.resolve() != target:
            raise ValueError("retry structure must not traverse a symlink")
        _atomic_bytes(target, data)
        return {"path": str(target.relative_to(directory)), "sha256": identity}

    def read_retry_structure(self, case_id: str, reference: Mapping[str, Any]) -> Atoms:
        """Restore only verified structures from the same case as independent atomic objects.

        Parameters
        ----------
        case_id: The retry case containing the structure. reference: dict of path/sha256
        returned upon saving.

        Behavior
        --------
        Checks file names and checksums based on case boundaries and content, then reads ASE
        JSON.

        Returns
        -------
        Independent ASE Atoms preserving UID·cell·PBC constraints.

        Raises
        ------
        File missing raises FileNotFoundError; invalid reference, path escape, or corruption
        raises ValueError.

        Notes
        -----
        Structure restoration does not invoke the model and modifications to the returned object
        do not affect the original stored data.
        """
        directory = self._retry_directory(case_id)
        target = self._checked_retry_reference(
            directory, reference, subdirectory="structures"
        )
        if target.name != reference["sha256"] + ".json":
            raise ValueError("retry structure content-addressed path mismatch")
        return Atoms.fromdict(decode(target.read_text(encoding="utf-8")))

    def _retry_result(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Verify that the result reference and the actual run history match first, then return the
        original text.

        Parameters
        ----------
        record: a reference containing the actual result_sha256, run_directory, run_id,
        numerical data, and summary.

        Behavior
        --------
        First verifies the repository boundary, then cross-checks immutable identity, input
        manifest, output and journal IDs, configuration signature, numerical metadata, and
        summary.

        Returns
        -------
        Verified result.yaml document. The workflow recovers results only from this original.

        Raises
        ------
        External paths, other runs, different calculations, mixed metadata or summary, or file
        corruption raise a ValueError.

        Notes
        -----
        Endpoint-only synthetic results are not called since the actual result.yaml does not
        exist. They do not recalculate energies or forces and do not reevaluate physical
        validity.
        """
        if not isinstance(record, Mapping):
            raise TypeError("retry result reference must be a mapping")
        # Perform mandatory common run boundary validation before reading the file hash.
        run = self._run_dir(record["run_directory"])
        if record.get("run_id") != run.name:
            raise ValueError("retry result run identity mismatch")
        for name in ("input_manifest.yaml", "result.yaml"):
            if (run / name).resolve() != run / name:
                raise ValueError("retry result reference must not traverse a symlink")
        checksum = record.get("result_sha256")
        if (
            not isinstance(checksum, str)
            or file_sha256(run / "result.yaml") != checksum
        ):
            raise ValueError("retry result checksum mismatch")
        identity = _read_yaml(run / "run_identity.yaml")
        manifest = self.read_input_manifest(run)
        document = _read_yaml(run / "result.yaml")
        result = document.get("result")
        if document.get("schema_version") != NEB_SCHEMA_VERSION or not isinstance(
            result, dict
        ):
            raise ValueError("unsupported retry result document")
        calculation_id = identity.get("calculation_id")
        if (
            not isinstance(calculation_id, str)
            or not calculation_id
            or manifest.get("run_id") != run.name
            or result.get("run_id") != run.name
            or manifest.get("calculation_id") != calculation_id
            or result.get("calculation_id") != calculation_id
            or manifest.get("physics_signature") != identity.get("physics_signature")
        ):
            raise ValueError("retry result calculation or manifest identity mismatch")
        if "calculation_id" in record and record["calculation_id"] != calculation_id:
            raise ValueError("retry record calculation identity mismatch")
        physical_signature = result.get("input_metadata", {}).get("physics_signature")
        if physical_signature is not None and physical_signature != identity.get(
            "physics_signature"
        ):
            raise ValueError("retry result physics signature mismatch")
        numerical = record.get("numerical")
        expected = set(NEBResult().metadata_dict())
        if not isinstance(numerical, Mapping) or set(numerical) != expected:
            raise ValueError("retry result numerical metadata inventory mismatch")
        if any(
            key not in result or _plain(numerical[key]) != _plain(result[key])
            for key in expected
        ):
            raise ValueError("retry result numerical metadata mismatch")
        if "summary" not in record or _plain(record["summary"]) != _plain(
            document.get("summary")
        ):
            raise ValueError("retry result summary mismatch")
        return document

    def allocate_run(
        self,
        calculation_id: str,
        *,
        physics_signature: str,
        requested_run_number: int | None = None,
    ) -> tuple[int, Path]:
        """Return a unique identifier from a registry and reject requests to modify physical conditions of
        identical IDs.
        """
        validate_part_name(calculation_id)
        if calculation_id not in self._held_calculations:
            raise RuntimeError("allocate_run requires calculation_lock")
        if not isinstance(physics_signature, str) or not physics_signature:
            raise ValueError("physics_signature must be a nonempty string")
        with self._file_lock(self.root / "locks" / "registry.lock", blocking=True):
            target = self.root / "registry.yaml"
            registry = (
                _read_yaml(target)
                if target.exists()
                else {"schema_version": 1, "calculations": {}}
            )
            entries = registry["calculations"]
            entry = entries.setdefault(
                calculation_id,
                {"physics_signature": physics_signature, "last_run_number": 0},
            )
            if entry["physics_signature"] != physics_signature:
                raise ValueError(
                    "calculation ID already has a different physics signature"
                )
            number = entry["last_run_number"] + 1
            if requested_run_number is not None and (
                isinstance(requested_run_number, bool) or requested_run_number != number
            ):
                raise ValueError(
                    "requested run number must be the next registry number"
                )
            run_id = f"{calculation_id}__r{number:02d}"
            run_dir = self.root / "runs" / run_id
            # Previous SIGKILL incomplete directories are not overwritten.
            if run_dir.exists():
                raise FileExistsError(f"allocated NEB run already exists: {run_dir}")
            entry["last_run_number"] = number
            # Consume the number first, so even if it dies here, the next execution won't
            # overwrite an orphan.
            write_atomic_yaml(target, registry, replace_existing=target.exists())
            run_dir.mkdir(parents=True, exist_ok=False)
            for directory in ("commits", "bands", "checkpoints", "inputs", "events"):
                (run_dir / directory).mkdir()
            _immutable_yaml(
                run_dir / "run_identity.yaml",
                dict(
                    schema_version=NEB_SCHEMA_VERSION,
                    calculation_id=calculation_id,
                    run_id=run_id,
                    run_number=number,
                    physics_signature=physics_signature,
                ),
            )
            return number, run_dir

    def allocate_input_id(self, atoms: Atoms, supplied_id: str | None = None) -> str:
        """Verify that the structure ID maintains an invariant connection to the actual atomic arrangement
        and constraints in the registry.
        """
        if not isinstance(atoms, Atoms):
            raise TypeError("input must be ASE Atoms")
        identity = _digest(
            {
                "arrays_sha256": atoms_fingerprint(atoms),
                "constraints": [item.todict() for item in atoms.constraints],
            }
        )
        with self._file_lock(self.root / "locks" / "registry.lock", blocking=True):
            target = self.root / "registry.yaml"
            registry = (
                _read_yaml(target)
                if target.exists()
                else {"schema_version": 1, "calculations": {}}
            )
            inputs = registry.setdefault("inputs", {})
            if supplied_id is None:
                existing = next(
                    (key for key, value in inputs.items() if value == identity), None
                )
                if existing is not None:
                    return existing
                number = int(registry.get("last_input_number", 0)) + 1
                supplied_id = f"input-{number:06d}"
                while supplied_id in inputs:
                    number += 1
                    supplied_id = f"input-{number:06d}"
                registry["last_input_number"] = number
            else:
                validate_part_name(supplied_id)
            if supplied_id in inputs and inputs[supplied_id] != identity:
                raise ValueError(
                    "input structure ID already refers to different content"
                )
            inputs[supplied_id] = identity
            write_atomic_yaml(target, registry, replace_existing=target.exists())
            return supplied_id

    def _run_dir(self, run_dir: str | Path) -> Path:
        path = Path(run_dir).expanduser().resolve()
        if path.parent != self.root / "runs" or not path.is_dir():
            raise ValueError(
                "run directory must be an immediate run in this NEB repository"
            )
        identity = path / "run_identity.yaml"
        if identity.resolve() != identity:
            raise ValueError("run directory identity must not traverse a symlink")
        if not identity.is_file() or _read_yaml(identity).get("run_id") != path.name:
            raise ValueError("run directory has no matching immutable identity")
        return path

    def write_input_manifest(
        self, run_dir: str | Path, manifest: Mapping[str, Any]
    ) -> Path:
        return _immutable_yaml(self._run_dir(run_dir) / "input_manifest.yaml", manifest)

    def read_input_manifest(self, run_dir: str | Path) -> dict[str, Any]:
        return _read_yaml(self._run_dir(run_dir) / "input_manifest.yaml")

    def write_inputs(
        self,
        run_dir: str | Path,
        *,
        original_initial: Atoms,
        original_final: Atoms,
        prepared_initial: Atoms | None = None,
        prepared_final: Atoms | None = None,
        initial_images: Any = None,
    ) -> Path:
        """Return a JSON representation of the atomic structure, UID, and constraints while serializing the
        calculator.
        """
        run = self._run_dir(run_dir)
        payload = dict(
            original_initial=original_initial.todict(),
            original_final=original_final.todict(),
            prepared_initial=None
            if prepared_initial is None
            else prepared_initial.todict(),
            prepared_final=None if prepared_final is None else prepared_final.todict(),
            initial_images=None
            if initial_images is None
            else [atoms.todict() for atoms in initial_images],
        )
        path = _atomic_bytes(
            run / "inputs" / "structures.json", encode(payload).encode("utf-8")
        )
        _immutable_yaml(
            run / "inputs" / "manifest.yaml",
            {"schema_version": 1, "sha256": file_sha256(path)},
        )
        return path

    def read_inputs(self, run_dir: str | Path) -> dict[str, Any]:
        run = self._run_dir(run_dir)
        path = run / "inputs" / "structures.json"
        if file_sha256(path) != _read_yaml(run / "inputs" / "manifest.yaml")["sha256"]:
            raise ValueError("NEB input structures checksum mismatch")
        values = decode(path.read_text(encoding="utf-8"))
        return {
            key: (
                None
                if value is None
                else tuple(Atoms.fromdict(item) for item in value)
                if key == "initial_images"
                else Atoms.fromdict(value)
            )
            for key, value in values.items()
        }

    def append_event(self, run_dir: str | Path, event: Mapping[str, Any]) -> Path:
        run = self._run_dir(run_dir)
        plain = _plain(event)
        return _immutable_yaml(run / "events" / f"event-{_digest(plain)}.yaml", plain)

    def write_snapshot(self, run_dir: str | Path, snapshot: NEBSnapshot) -> Path:
        """Fsync the completed band first and then publish the manifest.

        Reentrant events within the same stage/step are idempotent only when their physical
        content is identical. A checkpoint records this event separately in a distinct
        generation after the commit of the corresponding band is verified.
        """
        run = self._run_dir(run_dir)
        validate_part_name(snapshot.stage_id)
        identity = _read_yaml(run / "run_identity.yaml")
        rows = _snapshot_rows(snapshot, run.name, identity["calculation_id"])
        common = {
            name: _plain(getattr(snapshot, name))
            for name in (
                "numbers",
                "pbc",
                "mobility_mask",
                "residual_eV_A",
                "climbing_image_index",
            )
        }
        content_hash = _digest({"rows": rows, "common": common})
        key = f"{snapshot.stage_id}-{snapshot.stage_step:08d}"
        target = run / "commits" / f"band-{key}.yaml"
        if target.exists():
            existing = _read_yaml(target)
            if existing["content_sha256"] != content_hash:
                raise ValueError("same NEB stage/step contains different band content")
            self._load_snapshot(target)
        else:
            table = pa.Table.from_pylist(rows, schema=_schema())
            temporary = write_temp_table(table, run / "bands")
            data_path = run / "bands" / f"part-{key}-{content_hash}.parquet"
            try:
                _install_file(temporary, data_path)
            finally:
                temporary.unlink(missing_ok=True)
            _immutable_yaml(
                target,
                {
                    "schema_version": NEB_SCHEMA_VERSION,
                    "kind": "band",
                    "content_sha256": content_hash,
                    "stage_id": snapshot.stage_id,
                    "stage_step": snapshot.stage_step,
                    "global_step": snapshot.global_step,
                    "n_images_total": len(rows),
                    "common": common,
                    "event": snapshot.event,
                    "metadata": _plain(snapshot.metadata),
                    "data": {
                        "path": str(data_path.relative_to(run)).replace(
                            "bands/", "../bands/", 1
                        ),
                        "sha256": file_sha256(data_path),
                    },
                },
            )
        self.append_event(
            run,
            {
                "kind": "snapshot",
                "stage_id": snapshot.stage_id,
                "stage_step": snapshot.stage_step,
                "event": snapshot.event,
                "save_trajectory": snapshot.metadata.get("save_trajectory", True),
            },
        )
        if snapshot.checkpoint is not None:
            self.write_checkpoint(run, snapshot.checkpoint, band_manifest=target)
        return target

    def _load_snapshot(self, manifest_path: Path) -> NEBSnapshot:
        manifest_path = manifest_path.resolve()
        run = self._run_dir(manifest_path.parents[1])
        if manifest_path.parent != run / "commits":
            raise ValueError("band manifest must belong to the run commits directory")
        manifest = _read_yaml(manifest_path)
        if (
            manifest.get("schema_version") != NEB_SCHEMA_VERSION
            or manifest.get("kind") != "band"
        ):
            raise ValueError("unsupported NEB band manifest")
        data_path = _checked_data(manifest_path, manifest, "data")
        table = pq.read_table(data_path)
        if table.schema.remove_metadata() != _schema():
            raise ValueError("NEB band Parquet schema mismatch")
        rows = table.to_pylist()
        n_images = manifest["n_images_total"]
        if len(rows) != n_images or [row["image_index"] for row in rows] != list(
            range(n_images)
        ):
            raise ValueError("NEB band is incomplete or image order changed")
        if (
            _digest({"rows": rows, "common": manifest["common"]})
            != manifest["content_sha256"]
        ):
            raise ValueError("NEB band content checksum mismatch")
        first = rows[0]
        for name in ("stage_id", "stage_step", "global_step", "n_images_total"):
            if manifest[name] != first[name]:
                raise ValueError(
                    "NEB band manifest counters differ from committed data"
                )
        if first["run_id"] != run.name:
            raise ValueError("NEB band belongs to a different run")
        natoms = first["natoms"]
        for row in rows:
            for name in (
                "stage_id",
                "stage_type",
                "stage_step",
                "global_step",
                "calculation_id",
                "run_id",
                "natoms",
                "n_images_total",
            ):
                if row[name] != first[name]:
                    raise ValueError("mixed generations in NEB band")

        def vector(name: str, *, projected: bool = False):
            values = [row[name] for row in rows]
            if all(value is None for value in values):
                return None
            if projected:
                values = [
                    np.full(natoms * 3, np.nan) if value is None else value
                    for value in values
                ]
            elif any(value is None for value in values):
                raise ValueError("partial force/gradient array in NEB band")
            return np.asarray(values, dtype=float).reshape(n_images, natoms, 3)

        def scalar(name: str):
            values = [row[name] for row in rows]
            if all(value is None for value in values):
                return None
            if any(value is None for value in values):
                raise ValueError("partial energies/objectives in NEB band")
            return np.asarray(values, dtype=float)

        return NEBSnapshot(
            stage_id=first["stage_id"],
            stage_type=first["stage_type"],
            stage_step=first["stage_step"],
            global_step=first["global_step"],
            positions_A=np.asarray([row["positions_A_flat"] for row in rows]).reshape(
                n_images, natoms, 3
            ),
            cell_A=np.asarray(first["cell_A_flat"]).reshape(3, 3),
            pbc=np.asarray(manifest["common"]["pbc"], dtype=bool),
            numbers=np.asarray(manifest["common"]["numbers"], dtype=int),
            mobility_mask=np.asarray(manifest["common"]["mobility_mask"], dtype=bool),
            energies_eV=scalar("energy_eV"),
            raw_forces_eV_A=vector("raw_forces_eV_A_flat"),
            neb_forces_eV_A=vector("neb_forces_eV_A_flat", projected=True),
            residual_eV_A=manifest["common"]["residual_eV_A"],
            idpp_objectives=scalar("idpp_objective"),
            idpp_gradients=vector("idpp_gradient_flat"),
            climbing_image_index=manifest["common"]["climbing_image_index"],
            checkpoint=None,
            event=manifest["event"],
            metadata=manifest["metadata"],
        )

    def iter_snapshots(
        self, run_dir: str | Path, *, include_checkpoint_only: bool = False
    ) -> Iterator[NEBSnapshot]:
        """Read one committed band at a time, so it does not accumulate a long optimizer history in memory."""
        run = self._run_dir(run_dir)
        manifests = []
        for path in (run / "commits").glob("band-*.yaml"):
            manifest = _read_yaml(path)
            order = (
                manifest["global_step"],
                manifest["metadata"].get("stage_index", 0),
                manifest["stage_id"],
                manifest["stage_step"],
            )
            manifests.append(
                (order, path, manifest["metadata"].get("save_trajectory", True))
            )
        manifests.sort(key=lambda item: item[0])
        # The checkpoint-only step is preserved for restarts but is not mixed with
        # user-specified history intervals.
        promoted = set()
        if not include_checkpoint_only:
            for event_path in (run / "events").glob("event-*.yaml"):
                event = _read_yaml(event_path)
                if event.get("kind") == "snapshot" and event.get(
                    "save_trajectory", True
                ):
                    promoted.add((event["stage_id"], event["stage_step"]))
        for order, path, save_trajectory in manifests:
            if (
                not include_checkpoint_only
                and not save_trajectory
                and (order[2], order[3]) not in promoted
            ):
                continue
            yield self._load_snapshot(path)

    read_snapshots = iter_snapshots

    def write_checkpoint(
        self,
        run_dir: str | Path,
        checkpoint: NEBCheckpoint,
        *,
        band_manifest: str | Path | None = None,
    ) -> Path:
        """Connect the band and optimizer for identical coordinate generation without using pickle."""
        run = self._run_dir(run_dir)
        if (
            checkpoint.physics_signature
            != _read_yaml(run / "run_identity.yaml")["physics_signature"]
        ):
            raise ValueError("checkpoint physics signature differs from registered run")
        if band_manifest is None:
            band_manifest = (
                run
                / "commits"
                / f"band-{checkpoint.stage_id}-{checkpoint.stage_step:08d}.yaml"
            )
        band_path = Path(band_manifest).resolve()
        if not band_path.is_relative_to(run / "commits"):
            raise ValueError("checkpoint band must belong to the same run")
        snapshot = self._load_snapshot(band_path)
        _validate_checkpoint_band(checkpoint, snapshot)
        values = {
            field.name: getattr(checkpoint, field.name) for field in fields(checkpoint)
        }
        arrays = {
            name: value
            for name, value in values.items()
            if isinstance(value, np.ndarray)
        }
        metadata = {
            name: _plain(value) for name, value in values.items() if name not in arrays
        }
        identity = _digest(
            {
                "metadata": metadata,
                "arrays": {key: value.tolist() for key, value in arrays.items()},
            }
        )
        generation = (
            run / "checkpoints" / f"generation-{checkpoint.global_step:08d}-{identity}"
        )
        generation.mkdir(parents=True, exist_ok=True)
        data_path = generation / "state.npz"
        handle = tempfile.NamedTemporaryFile(
            dir=generation, prefix=".arcas-", delete=False
        )
        temporary = Path(handle.name)
        try:
            with handle:
                np.savez(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            _install_file(temporary, data_path)
        finally:
            temporary.unlink(missing_ok=True)
        target = generation / "commit.yaml"
        return _immutable_yaml(
            target,
            {
                "schema_version": NEB_SCHEMA_VERSION,
                "kind": "checkpoint",
                "content_sha256": identity,
                "global_step": checkpoint.global_step,
                "state": metadata,
                "array_names": sorted(arrays),
                "data": {"path": "state.npz", "sha256": file_sha256(data_path)},
                "band": {
                    "path": str(Path("../../commits") / band_path.name),
                    "sha256": file_sha256(band_path),
                },
            },
        )

    def read_checkpoint(
        self, path: str | Path, *, expected_signature: str | None = None
    ) -> NEBCheckpoint:
        """Verify the specified generation strictly and recover the directory to the previous valid
        generation.

        If a corrupted latest state is skipped, records the skipped generation and reason as an
        event. Alignment uses only stage/global counter within a commit and is independent of
        mtime.
        """
        target = Path(path).expanduser().resolve()
        if target.is_dir():
            run = self._run_dir(target)
            candidates = []
            skipped = []
            for item in (run / "checkpoints").glob("generation-*/commit.yaml"):
                try:
                    document = _read_yaml(item)
                    state = document["state"]
                    key = (
                        document["global_step"],
                        state["stage_index"],
                        state["stage_step"],
                        bool(state.get("stage_complete", False)),
                    )
                    candidates.append((key, item))
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    yaml.YAMLError,
                ) as error:
                    skipped.append(
                        {"path": str(item.relative_to(run)), "reason": str(error)}
                    )
            if not candidates and not skipped:
                raise FileNotFoundError("no committed NEB checkpoint")
            for _, item in sorted(candidates, key=lambda value: value[0], reverse=True):
                try:
                    checkpoint = self.read_checkpoint(
                        item, expected_signature=expected_signature
                    )
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    yaml.YAMLError,
                ) as error:
                    skipped.append(
                        {"path": str(item.relative_to(run)), "reason": str(error)}
                    )
                    continue
                if skipped:
                    self.append_event(
                        run,
                        {
                            "kind": "checkpoint_recovery",
                            "selected": str(item.relative_to(run)),
                            "skipped": skipped,
                        },
                    )
                return checkpoint
            raise ValueError(f"no valid compatible NEB checkpoint: {skipped}")
        if not target.is_relative_to(self.root / "runs"):
            raise ValueError("checkpoint must belong to repository")
        run = self._run_dir(target.parents[2])
        if (
            target.name != "commit.yaml"
            or target.parent.parent != run / "checkpoints"
            or not target.parent.name.startswith("generation-")
        ):
            raise ValueError("checkpoint must be a committed generation manifest")
        manifest = _read_yaml(target)
        if (
            manifest.get("schema_version") != NEB_SCHEMA_VERSION
            or manifest.get("kind") != "checkpoint"
        ):
            raise ValueError("unsupported NEB checkpoint")
        data_path = _checked_data(target, manifest, "data")
        band_path = _checked_data(target, manifest, "band")
        snapshot = self._load_snapshot(band_path)
        with np.load(data_path, allow_pickle=False) as payload:
            if sorted(payload.files) != manifest["array_names"]:
                raise ValueError("checkpoint array inventory mismatch")
            arrays = {name: payload[name].copy() for name in payload.files}
        values = {**manifest["state"], **arrays}
        if (
            _digest(
                {
                    "metadata": manifest["state"],
                    "arrays": {key: value.tolist() for key, value in arrays.items()},
                }
            )
            != manifest["content_sha256"]
        ):
            raise ValueError("checkpoint content checksum mismatch")
        checkpoint = NEBCheckpoint(**values)
        if manifest["global_step"] != checkpoint.global_step:
            raise ValueError("checkpoint manifest counter differs from optimizer state")
        if (
            checkpoint.physics_signature
            != _read_yaml(run / "run_identity.yaml")["physics_signature"]
        ):
            raise ValueError("checkpoint physics signature differs from registered run")
        if (
            expected_signature is not None
            and checkpoint.physics_signature != expected_signature
        ):
            raise ValueError("checkpoint physics signature mismatch")
        _validate_checkpoint_band(checkpoint, snapshot)
        return checkpoint

    def write_result(
        self,
        run_dir: str | Path,
        result_metadata: Mapping[str, Any],
        summary: Mapping[str, Any] | None = None,
    ) -> Path:
        """Record terminal results unchanged without recomputing the numerical/analytical judgment."""
        return _immutable_yaml(
            self._run_dir(run_dir) / "result.yaml",
            {
                "schema_version": NEB_SCHEMA_VERSION,
                "result": _plain(result_metadata),
                "summary": _plain(summary),
            },
        )

    def write_output_status(self, run_dir: str | Path, data: Mapping[str, Any]) -> Path:
        """Separate the output state from the numerical completion state to prevent plot failure."""
        target = self._run_dir(run_dir) / "output_status.yaml"
        return write_atomic_yaml(target, _plain(data), replace_existing=target.exists())

    def export_trajectories(self, run_dir: str | Path) -> dict[str, Path]:
        """Reconstruct a derived ASE trajectory from a committed band without model calls."""
        run = self._run_dir(run_dir)
        output = run / "trajectories"
        output.mkdir(exist_ok=True)
        template = None
        if (run / "inputs" / "manifest.yaml").exists():
            inputs = self.read_inputs(run)
            template = (
                inputs["prepared_initial"]
                if inputs["prepared_initial"] is not None
                else inputs["original_initial"]
            )
        result_path = run / "result.yaml"
        statuses = _read_yaml(result_path)["result"] if result_path.exists() else {}
        handles: dict[str, Trajectory] = {}
        paths: dict[str, Path] = {}
        final_physical = None

        def atoms_for(snapshot, index):
            atoms = (
                template.copy()
                if template is not None
                else Atoms(numbers=snapshot.numbers)
            )
            if not np.array_equal(atoms.numbers, snapshot.numbers):
                raise ValueError("trajectory template atom order mismatch")
            atoms.set_cell(snapshot.cell_A)
            atoms.set_pbc(snapshot.pbc)
            atoms.positions[:] = snapshot.positions_A[index]
            atoms.set_constraint(
                FixAtoms(mask=~np.asarray(snapshot.mobility_mask, dtype=bool))
            )
            # User-per-atom array preservation in ASE traj is limited, so UID is also recorded
            # in info.
            if "atom_uid" in atoms.arrays:
                atoms.info["atom_uid"] = _plain(atoms.arrays["atom_uid"])
            atoms.info.update(
                run_id=run.name,
                stage_id=snapshot.stage_id,
                stage_type=snapshot.stage_type,
                stage_step=snapshot.stage_step,
                global_step=snapshot.global_step,
                image_index=index,
                n_images_total=len(snapshot.positions_A),
                execution_status=statuses.get("execution_status", "interrupted"),
                numerical_status=statuses.get("numerical_status", "not_evaluated"),
                physical_evaluation=snapshot.energies_eV is not None,
            )
            if snapshot.energies_eV is not None:
                if snapshot.raw_forces_eV_A is None:
                    raise ValueError("physical trajectory requires raw forces")
                atoms.calc = SinglePointCalculator(
                    atoms,
                    energy=float(snapshot.energies_eV[index]),
                    forces=np.asarray(snapshot.raw_forces_eV_A[index]),
                )
            else:
                atoms.calc = None
            return atoms

        try:
            for snapshot in self.iter_snapshots(run):
                if snapshot.stage_id not in handles:
                    path = output / f"{validate_part_name(snapshot.stage_id)}.traj"
                    handles[snapshot.stage_id] = Trajectory(path, mode="w")
                    paths[snapshot.stage_id] = path
                for index in range(len(snapshot.positions_A)):
                    handles[snapshot.stage_id].write(atoms_for(snapshot, index))
                if snapshot.energies_eV is not None:
                    final_physical = snapshot
        finally:
            for handle in handles.values():
                handle.close()
        if final_physical is not None:
            path = run / "final_band.traj"
            with Trajectory(path, mode="w") as handle:
                for index in range(len(final_physical.positions_A)):
                    handle.write(atoms_for(final_physical, index))
            paths["final_band"] = path
        return paths
