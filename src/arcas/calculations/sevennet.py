"""A delayed-loading adapter providing SevenNet energy/force batch and ASE relaxation."""

from __future__ import annotations

import gc
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from ase import Atoms

from arcas.calculations.registry import CalculationMethod
from arcas.config import load_yaml_mapping


def default_artifact_manifest_path() -> Path:
    """Return the path to the artifact manifest of a development repository or wheel data."""

    project_path = Path(__file__).resolve().parents[3] / "resources" / "artifacts.yaml"
    if project_path.is_file():
        return project_path
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "arcas"
        / "resources"
        / "artifacts.yaml"
    )


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Model checkpoint path and integrity information verified in manifest."""

    artifact_id: str
    path: Path
    sha256: str
    size_bytes: int


def resolve_model_artifact(
    artifact_id: str,
    *,
    manifest_path: str | Path | None = None,
) -> ModelArtifact:
    """Find the actual checkpoint by artifact ID and inspect the manifest field.

    First, use the ``packaged_path`` within the repository; if it does not exist, check the
    ``original_path`` recorded in the manifest. If neither exists, raise a ``FileNotFoundError``
    without falling back to an arbitrary model.
    """

    source = (
        default_artifact_manifest_path()
        if manifest_path is None
        else Path(manifest_path).expanduser().resolve()
    )
    document = load_yaml_mapping(source)
    artifacts = document.get("artifacts")
    if not isinstance(artifacts, dict) or artifact_id not in artifacts:
        raise KeyError(f"unknown model artifact_id {artifact_id!r}: {source}")
    raw = artifacts[artifact_id]
    if not isinstance(raw, dict) or raw.get("role") != "mlip_checkpoint":
        raise ValueError(f"artifact {artifact_id!r} is not an MLIP checkpoint")
    sha256 = raw.get("sha256")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ValueError(f"artifact {artifact_id!r} requires a SHA-256")
    try:
        int(sha256, 16)
    except ValueError as exc:
        raise ValueError(
            f"artifact {artifact_id!r} SHA-256 is not hexadecimal"
        ) from exc

    # packaged_path is a repository root-relative path based on resources/artifacts.yaml.
    project_root = source.parent.parent
    packaged = project_root / str(raw["packaged_path"])
    original_value = raw.get("original_path")
    original = (
        None if original_value is None else Path(str(original_value)).expanduser()
    )
    if packaged.is_file():
        path = packaged.resolve()
    elif original is not None and original.is_file():
        path = original.resolve()
    else:
        raise FileNotFoundError(
            f"model artifact {artifact_id!r} is missing; checked {packaged}"
            + ("" if original is None else f" and {original}")
        )
    expected_size = int(raw["size_bytes"])
    if path.stat().st_size != expected_size:
        raise ValueError(
            f"model artifact size mismatch for {artifact_id!r}: "
            f"expected={expected_size}, actual={path.stat().st_size}"
        )
    return ModelArtifact(
        artifact_id=artifact_id,
        path=path,
        sha256=sha256,
        size_bytes=expected_size,
    )


def _require_torch():
    """Import PyTorch with clear installation errors."""

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "calculation execution requires the optional GPU dependencies; "
            "install ARCAS with the 'gpu' extra in the execution environment"
        ) from exc
    return torch


def _pin_cuda_device(device: str) -> None:
    """Match the current CUDA runtime device before creating a FlashTP model.

    In legacy verification, failing to specify the current device before generating a ``cuda:N``
    model leads to FlashTP metadata remaining on a different GPU, causing incorrect energies or
    illegal memory access. While exposing only one GPU via ``CUDA_VISIBLE_DEVICES`` and using
    ``cuda`` is the simplest approach, explicitly pinning ``cuda:N`` here is also safely
    supported.
    """

    if not device.startswith("cuda:"):
        return
    torch = _require_torch()
    torch.cuda.set_device(int(device.split(":", 1)[1]))


def _as_float(value: Any) -> float:
    """Convert a CPU/CUDA tensor, NumPy scalar, or Python number to a finite float."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"energy output must be scalar, got shape={array.shape}")
    result = float(array.reshape(-1)[0])
    if not np.isfinite(result):
        raise ValueError("calculator returned a non-finite energy")
    return result


def _as_force_array(value: Any, natoms: int) -> np.ndarray:
    """Check that the calculator force output is a finite ``(natoms, 3)`` array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    result = np.asarray(value, dtype=float)
    if result.shape != (natoms, 3):
        raise ValueError(
            f"force output must have shape {(natoms, 3)}, got {result.shape}"
        )
    if not np.isfinite(result).all():
        raise ValueError("calculator returned non-finite forces")
    return np.array(result, copy=True)


def _calculate_d3_in_batches(
    calculator: Any,
    atoms_list: Sequence[Atoms],
    *,
    properties: Sequence[str],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Cut the torch-dftd input to the same size as SevenNet and compute.

    TorchDFTD3Calculator.batch_calculate does not split the input structures internally. Thus,
    passing the entire bucket at once outside this function reduces SevenNet batch size but does
    not decrease D3 peak memory usage. Applying the same batch_size ensures that OOM retries in
    the upper executor actually take effect for D3.

    Parameters
    ----------
    calculator
        This is an already created ``TorchDFTD3Calculator``.
    atoms_list
        A list of ASE structures to calculate D3 energies or forces.
    properties
        Properties to request, such as ("energy") or ("energy", "forces").
    batch_size
        The maximum number of structures that can be passed at once to torch-dftd.

    Returns
    -------
    list[dict]
        A list of torch-dftd results in the same order as the input structure.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    results: list[dict[str, Any]] = []
    for start in range(0, len(atoms_list), batch_size):
        chunk = list(atoms_list[start : start + batch_size])
        chunk_results = calculator.batch_calculate(
            atoms_list=chunk,
            properties=list(properties),
        )
        if len(chunk_results) != len(chunk):
            raise RuntimeError("D3 output count does not match its input batch")
        results.extend(chunk_results)
    return results


class SevenNetBackend:
    """A D3 execution adapter for the SevenNet/selected CalculationMethod.

    The energy-only and force models are not loaded simultaneously on GPU. When the task
    changes, the existing model is released and a new one is created accordingly. Energy-only
    mode removes the ``force_output`` module as in legacy and runs within ``torch.no_grad()``.
    Force batch processing and ASE relaxation use a full model requiring gradients.
    """

    def __init__(
        self,
        method: CalculationMethod,
        *,
        device: str,
        flash_tp_enabled: bool,
        artifact: ModelArtifact | None = None,
        artifact_manifest_path: str | Path | None = None,
    ) -> None:
        """Preserve the specified hardware and model artifact and delay-load the actual model."""

        if not isinstance(method, CalculationMethod):
            raise TypeError("method must be CalculationMethod")
        self.method = method
        self.device = str(device)
        self.flash_tp_enabled = bool(flash_tp_enabled)
        self.artifact = artifact or resolve_model_artifact(
            method.model_artifact_id,
            manifest_path=artifact_manifest_path,
        )
        if self.artifact.artifact_id != method.model_artifact_id:
            raise ValueError("model artifact does not match CalculationMethod")

        torch = _require_torch()
        if self.device == "cpu":
            if self.flash_tp_enabled:
                raise ValueError("FlashTP cannot be enabled on CPU")
        elif self.device == "cuda" or self.device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"CUDA device {self.device!r} was requested but CUDA is unavailable"
                )
            _pin_cuda_device(self.device)
            device_index = (
                torch.cuda.current_device()
                if self.device == "cuda"
                else int(self.device.split(":", 1)[1])
            )
            self.gpu_name: str | None = str(torch.cuda.get_device_name(device_index))
            self.gpu_total_memory_bytes: int | None = int(
                torch.cuda.get_device_properties(device_index).total_memory
            )
        else:
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")

        if self.device == "cpu":
            self.gpu_name = None
            self.gpu_total_memory_bytes = None

        self._mode: str | None = None
        self._model = None
        self._cutoff: float | None = None
        self._ase_calculator = None
        self._d3_calculator = None

    @property
    def model_artifact_id(self) -> str:
        return self.artifact.artifact_id

    @property
    def model_artifact_sha256(self) -> str:
        return self.artifact.sha256

    def _release_task_model(self) -> None:
        """Release the current model to prevent multiple task models from residing on the GPU at the same
        time.
        """

        self._model = None
        self._cutoff = None
        self._ase_calculator = None
        self._mode = None
        if self.device.startswith("cuda"):
            _require_torch().cuda.empty_cache()

    def close(self) -> None:
        """Release the model/calculator reference held by the adapter."""

        self._release_task_model()
        self._d3_calculator = None

    def _load_batch_model(self, *, energy_only: bool):
        desired = "batch_energy" if energy_only else "batch_force"
        if self._mode == desired and self._model is not None:
            return self._model, self._cutoff
        self._release_task_model()
        try:
            from sevenn.calculator import SevenNetCalculator
        except ImportError as exc:
            raise ImportError(
                "SevenNet is not installed in the calculation environment"
            ) from exc

        _pin_cuda_device(self.device)
        calculator = SevenNetCalculator(
            str(self.artifact.path),
            modal=self.method.modal,
            device=self.device,
            enable_flash=self.flash_tp_enabled,
        )
        model = calculator.model.to(self.device).eval()
        model.set_is_batch_data(True)
        if energy_only:
            # This module generates energy edge gradients and force/stress outputs. Removing it
            # from energy-only tasks eliminates autograd graph generation overhead.
            model.delete_module_by_key("force_output")
        self._model = model
        self._cutoff = float(calculator.cutoff)
        self._mode = desired
        del calculator
        return self._model, self._cutoff

    def _graph(self, atoms: Atoms, cutoff: float):
        """Convert an ASE Atoms object to a PyG graph used by SevenNet."""

        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.train.dataload import unlabeled_atoms_to_graph

        return AtomGraphData.from_numpy_dict(
            unlabeled_atoms_to_graph(atoms, cutoff, with_shift=False)
        )

    def _loader(self, graphs: Sequence[Any], batch_size: int):
        """Create a PyG DataLoader that preserves input order.

        The multi-modal checkpoint (omni) requires a dataset wrapped by modal names, but
        applying a modal wrapper to a model without modalities (like SevenNet-0) causes the
        forward pass to encounter non-existent modal branches. The two loaders are explicitly
        separated based on the model type.
        """

        from torch_geometric.loader import DataLoader

        if self.method.modal is None:
            return DataLoader(list(graphs), batch_size=batch_size, shuffle=False)
        from sevenn.train.modal_dataset import SevenNetMultiModalDataset

        dataset = SevenNetMultiModalDataset({self.method.modal: list(graphs)})
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def _d3(self):
        """If D3 is present in the method, create the legacy TorchDFTD3Calculator once."""

        if self.method.dispersion is None:
            return None
        if self._d3_calculator is not None:
            return self._d3_calculator
        try:
            from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        except ImportError as exc:
            raise ImportError(
                f"method {self.method.method_id!r} requires the optional torch-dftd package"
            ) from exc
        self._d3_calculator = TorchDFTD3Calculator(
            damping=self.method.d3_damping,
            xc=self.method.d3_xc,
            abc=bool(self.method.d3_three_body),
            device=self.device,
        )
        return self._d3_calculator

    def energies(
        self,
        atoms_list: Sequence[Atoms],
        *,
        batch_size: int,
    ) -> list[float]:
        """Return the total energy of the structure list in input order without computing forces."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not atoms_list:
            return []
        torch = _require_torch()
        model, cutoff = self._load_batch_model(energy_only=True)
        assert cutoff is not None
        graphs = [self._graph(atoms, cutoff) for atoms in atoms_list]
        energies: list[float] = []
        with torch.no_grad():
            for batch in self._loader(graphs, batch_size):
                output = model(batch.to(self.device))
                values = (
                    output["inferred_total_energy"].detach().cpu().numpy().reshape(-1)
                )
                energies.extend(float(value) for value in values)
        if len(energies) != len(atoms_list):
            raise RuntimeError(
                "SevenNet energy output count does not match input structure count"
            )

        d3 = self._d3()
        if d3 is not None:
            # The energy-only batch path in torch-dftd 0.5.3 calls calc_energy and does not
            # construct autograd for forces. To make OOM retries valid, it must use a batch_size
            # like SevenNet rather than passing the entire bucket at once.
            with torch.no_grad():
                d3_results = _calculate_d3_in_batches(
                    d3,
                    atoms_list,
                    properties=("energy",),
                    batch_size=batch_size,
                )
            if len(d3_results) != len(energies):
                raise RuntimeError("D3 energy output count does not match SevenNet")
            energies = [
                energy + _as_float(d3_result["energy"])
                for energy, d3_result in zip(energies, d3_results, strict=True)
            ]
        if not np.isfinite(energies).all():
            raise ValueError("calculator returned non-finite energies")
        return energies

    def energies_and_forces(
        self,
        atoms_list: Sequence[Atoms],
        *,
        batch_size: int,
    ) -> list[tuple[float, np.ndarray]]:
        """Compute the energy and raw forces of all atoms in a rolling batch."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not atoms_list:
            return []
        torch = _require_torch()
        model, cutoff = self._load_batch_model(energy_only=False)
        assert cutoff is not None
        graphs = [self._graph(atoms, cutoff) for atoms in atoms_list]
        results: list[tuple[float, np.ndarray]] = []
        offset = 0

        # SevenNet force_output computes the edge gradient of energy, so no_grad must not be
        # used. Although learning is not performed, autograd must be enabled within the forward
        # pass.
        with torch.enable_grad():
            for batch in self._loader(graphs, batch_size):
                count = min(batch_size, len(atoms_list) - offset)
                chunk_atoms = list(atoms_list[offset : offset + count])
                output = model(batch.to(self.device))
                energy_values = (
                    output["inferred_total_energy"].detach().cpu().numpy().reshape(-1)
                )
                force_values = output["inferred_force"].detach().cpu().numpy()
                if len(energy_values) != count:
                    raise RuntimeError(
                        "SevenNet force batch returned wrong energy count"
                    )
                if force_values.shape != (
                    sum(len(atoms) for atoms in chunk_atoms),
                    3,
                ):
                    raise RuntimeError(
                        "SevenNet force batch returned an unexpected flattened shape"
                    )

                d3_results = None
                d3 = self._d3()
                if d3 is not None:
                    d3_results = _calculate_d3_in_batches(
                        d3,
                        chunk_atoms,
                        properties=("energy", "forces"),
                        batch_size=batch_size,
                    )
                    if len(d3_results) != count:
                        raise RuntimeError(
                            "D3 force output count does not match SevenNet"
                        )

                atom_offset = 0
                for local_index, atoms in enumerate(chunk_atoms):
                    natoms = len(atoms)
                    energy = float(energy_values[local_index])
                    forces = np.array(
                        force_values[atom_offset : atom_offset + natoms],
                        dtype=float,
                        copy=True,
                    )
                    atom_offset += natoms
                    if d3_results is not None:
                        d3_result = d3_results[local_index]
                        energy += _as_float(d3_result["energy"])
                        forces += _as_force_array(d3_result["forces"], natoms)
                    if not np.isfinite(energy) or not np.isfinite(forces).all():
                        raise ValueError("calculator returned non-finite energy/forces")
                    results.append((energy, forces))
                offset += count

        if len(results) != len(atoms_list):
            raise RuntimeError(
                "force result count does not match input structure count"
            )
        return results

    def ase_calculator(self):
        """Return a full-force calculator to be used with fixed cell ASE BFGS."""

        if self._mode == "ase" and self._ase_calculator is not None:
            return self._ase_calculator
        self._release_task_model()
        try:
            from sevenn.calculator import SevenNetCalculator
        except ImportError as exc:
            raise ImportError(
                "SevenNet is not installed in the calculation environment"
            ) from exc

        _pin_cuda_device(self.device)
        ml = SevenNetCalculator(
            str(self.artifact.path),
            modal=self.method.modal,
            device=self.device,
            enable_flash=self.flash_tp_enabled,
        )
        d3 = self._d3()
        if d3 is None:
            calculator = ml
        else:
            from ase.calculators.mixing import SumCalculator

            calculator = SumCalculator([ml, d3])
        self._ase_calculator = calculator
        self._mode = "ase"
        return calculator

    def recover_after_oom(self) -> None:
        """Clean Python cycle and CUDA cache only just before OOM retry."""

        gc.collect()
        if self.device.startswith("cuda"):
            _require_torch().cuda.empty_cache()
