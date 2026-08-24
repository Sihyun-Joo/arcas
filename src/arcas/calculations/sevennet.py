"""SevenNet energy/force batch와 ASE relaxation을 제공하는 지연 로딩 adapter."""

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
    """개발 저장소 또는 wheel data의 artifact manifest 경로를 반환한다."""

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
    """manifest에서 확인한 모델 checkpoint 경로와 무결성 정보."""

    artifact_id: str
    path: Path
    sha256: str
    size_bytes: int


def resolve_model_artifact(
    artifact_id: str,
    *,
    manifest_path: str | Path | None = None,
) -> ModelArtifact:
    """artifact ID로 실제 checkpoint를 찾고 manifest 필드를 검사한다.

    먼저 저장소 안의 ``packaged_path``를 사용하고, 그 파일이 없을 때만 manifest에
    기록된 ``original_path``를 확인합니다. 둘 다 없으면 임의의 모델로 대체하지
    않고 ``FileNotFoundError``를 냅니다.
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
        raise ValueError(f"artifact {artifact_id!r} SHA-256 is not hexadecimal") from exc

    # resources/artifacts.yaml 기준으로 packaged_path는 저장소 루트 상대경로입니다.
    project_root = source.parent.parent
    packaged = project_root / str(raw["packaged_path"])
    original_value = raw.get("original_path")
    original = None if original_value is None else Path(str(original_value)).expanduser()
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
    """선택 GPU dependency인 PyTorch를 명확한 설치 오류와 함께 import한다."""

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "calculation execution requires the optional GPU dependencies; "
            "install ARCAS with the 'gpu' extra in the execution environment"
        ) from exc
    return torch


def _pin_cuda_device(device: str) -> None:
    """FlashTP model을 만들기 전에 CUDA runtime의 현재 device를 맞춘다.

    legacy 실증에서 ``cuda:N`` model 생성 전 current device를 지정하지 않으면
    FlashTP metadata가 다른 GPU에 남아 잘못된 energy 또는 illegal memory access가
    발생했습니다. ``CUDA_VISIBLE_DEVICES``로 GPU 하나만 노출하고 ``cuda``를 쓰는
    방식이 가장 단순하지만, 명시적 ``cuda:N``도 여기서 안전하게 pin합니다.
    """

    if not device.startswith("cuda:"):
        return
    torch = _require_torch()
    torch.cuda.set_device(int(device.split(":", 1)[1]))


def _as_float(value: Any) -> float:
    """CPU/CUDA tensor, NumPy scalar 또는 Python 수를 유한 float로 바꾼다."""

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
    """calculator force 출력을 finite ``(natoms, 3)`` 배열로 검사한다."""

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
    """torch-dftd 입력을 SevenNet과 같은 크기로 잘라 계산한다.

    ``TorchDFTD3Calculator.batch_calculate``는 전달받은 구조를 내부에서 다시
    나누지 않습니다. 따라서 이 함수 밖에서 전체 bucket을 한 번에 넘기면
    SevenNet batch를 줄여도 D3 peak memory는 줄지 않습니다. 여기서 동일한
    ``batch_size``를 적용해야 상위 실행기의 OOM 재시도가 D3에도 실제로
    작동합니다.

    Parameters
    ----------
    calculator
        이미 생성된 ``TorchDFTD3Calculator``입니다.
    atoms_list
        D3 energy 또는 force를 계산할 ASE 구조 목록입니다.
    properties
        ``("energy",)`` 또는 ``("energy", "forces")``처럼 요청할 물성입니다.
    batch_size
        torch-dftd에 한 번에 넘길 최대 구조 수입니다.

    Returns
    -------
    list[dict]
        입력 구조 순서와 같은 torch-dftd 결과 목록입니다.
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
    """한 CalculationMethod의 SevenNet/선택 D3 실행 adapter.

    energy-only model과 force model은 동시에 GPU에 올리지 않습니다. 작업 종류가
    바뀌면 기존 model을 해제한 뒤 필요한 형태를 다시 만듭니다. energy-only 모드는
    legacy와 같이 ``force_output`` module을 제거하고 ``torch.no_grad()``에서 실행합니다.
    force batch와 ASE relaxation은 gradient가 필요한 완전한 model을 사용합니다.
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
        """method, 명시 장비와 모델 artifact를 보존하고 실제 model은 지연 로딩한다."""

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
        """서로 다른 task용 model이 GPU에 동시에 남지 않게 현재 model을 해제한다."""

        self._model = None
        self._cutoff = None
        self._ase_calculator = None
        self._mode = None
        if self.device.startswith("cuda"):
            _require_torch().cuda.empty_cache()

    def close(self) -> None:
        """adapter가 보유한 model/calculator 참조를 명시적으로 해제한다."""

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
            # 이 module이 energy의 edge gradient와 force/stress 출력을 만듭니다.
            # energy-only task에서 제거해야 autograd graph 생성 비용이 사라집니다.
            model.delete_module_by_key("force_output")
        self._model = model
        self._cutoff = float(calculator.cutoff)
        self._mode = desired
        del calculator
        return self._model, self._cutoff

    def _graph(self, atoms: Atoms, cutoff: float):
        """ASE Atoms 하나를 SevenNet이 사용하는 PyG graph로 변환한다."""

        from sevenn.atom_graph_data import AtomGraphData
        from sevenn.train.dataload import unlabeled_atoms_to_graph

        return AtomGraphData.from_numpy_dict(
            unlabeled_atoms_to_graph(atoms, cutoff, with_shift=False)
        )

    def _loader(self, graphs: Sequence[Any], batch_size: int):
        """입력 순서를 바꾸지 않는 PyG DataLoader를 만든다.

        multi-modal checkpoint(omni)는 modal 이름으로 감싼 dataset이 필요하지만,
        SevenNet-0처럼 modal이 없는 모델에 modal wrapper를 씌우면 forward에서 존재하지
        않는 modal 분기를 찾는다. 모델 종류에 따라 두 loader를 명시적으로 나눈다.
        """

        from torch_geometric.loader import DataLoader

        if self.method.modal is None:
            return DataLoader(list(graphs), batch_size=batch_size, shuffle=False)
        from sevenn.train.modal_dataset import SevenNetMultiModalDataset

        dataset = SevenNetMultiModalDataset({self.method.modal: list(graphs)})
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def _d3(self):
        """method에 D3가 있을 때 legacy TorchDFTD3Calculator를 한 번만 만든다."""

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
        """force를 만들지 않고 구조 목록의 total energy를 입력 순서대로 반환한다."""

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
                    output["inferred_total_energy"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
                energies.extend(float(value) for value in values)
        if len(energies) != len(atoms_list):
            raise RuntimeError(
                "SevenNet energy output count does not match input structure count"
            )

        d3 = self._d3()
        if d3 is not None:
            # torch-dftd 0.5.3의 energy-only batch path는 calc_energy를 호출하며
            # force용 autograd를 만들지 않습니다. 전체 bucket을 통째로 넘기지
            # 않고 SevenNet과 같은 batch_size를 써야 OOM retry가 유효합니다.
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
        """rolling batch 한 번씩 energy와 모든 원자의 raw force를 함께 계산한다."""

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

        # SevenNet force_output은 energy의 edge gradient를 계산하므로 no_grad를 쓰면
        # 안 됩니다. 학습은 하지 않지만 forward 내부 autograd는 반드시 켭니다.
        with torch.enable_grad():
            for batch in self._loader(graphs, batch_size):
                count = min(batch_size, len(atoms_list) - offset)
                chunk_atoms = list(atoms_list[offset : offset + count])
                output = model(batch.to(self.device))
                energy_values = (
                    output["inferred_total_energy"]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
                force_values = (
                    output["inferred_force"].detach().cpu().numpy()
                )
                if len(energy_values) != count:
                    raise RuntimeError("SevenNet force batch returned wrong energy count")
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
                        raise RuntimeError("D3 force output count does not match SevenNet")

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
            raise RuntimeError("force result count does not match input structure count")
        return results

    def ase_calculator(self):
        """고정 cell ASE BFGS에 사용할 full-force calculator를 반환한다."""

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
        """OOM 재시도 직전에만 Python cycle과 CUDA cache를 정리한다."""

        gc.collect()
        if self.device.startswith("cuda"):
            _require_torch().cuda.empty_cache()
