"""세 계산 실행기가 공유하는 읽기 전용 YAML 설정."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from arcas.config import default_config_path, load_yaml_mapping


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """장비, FlashTP, CPU batch와 OOM 재시도 설정.

    이 객체는 calculator가 아직 설치되지 않은 환경에서도 만들 수 있습니다. 실제
    CUDA 존재 여부는 SevenNet backend를 만드는 시점에 검사합니다.
    """

    device: str
    gpu_profile_id: str
    flash_tp_enabled: bool
    cpu_batch_size: int
    oom_retry_enabled: bool
    oom_batch_reduction_factor: int
    oom_min_batch_size: int

    def __post_init__(self) -> None:
        """지원 장비 문자열과 batch 관련 양의 정수를 검사한다."""

        if self.device != "cpu" and not (
            self.device == "cuda" or self.device.startswith("cuda:")
        ):
            raise ValueError("device must be 'cpu', 'cuda', or 'cuda:N'")
        if self.device == "cpu" and self.flash_tp_enabled:
            raise ValueError("FlashTP requires an explicit CUDA device")
        if not self.gpu_profile_id.strip():
            raise ValueError("gpu_profile_id cannot be empty")
        if self.cpu_batch_size < 1:
            raise ValueError("cpu_batch_size must be positive")
        if self.oom_batch_reduction_factor < 2:
            raise ValueError("oom_batch_reduction_factor must be at least 2")
        if self.oom_min_batch_size < 1:
            raise ValueError("oom_min_batch_size must be positive")


@dataclass(frozen=True, slots=True)
class SinglePointConfig:
    """두 single-point 작업의 사람이 읽을 수 있는 protocol ID."""

    without_forces_protocol_id: str
    with_forces_protocol_id: str

    def __post_init__(self) -> None:
        if not self.without_forces_protocol_id.strip():
            raise ValueError("without_forces_protocol_id cannot be empty")
        if not self.with_forces_protocol_id.strip():
            raise ValueError("with_forces_protocol_id cannot be empty")


@dataclass(frozen=True, slots=True)
class RelaxationConfig:
    """고정 cell ASE BFGS relaxation 설정.

    ``fmax_eV_A``는 움직일 수 있는 원자에 대해서만 수렴 판정할 최대 force이고,
    ``trajectory_interval``은 optimizer step 기준 저장 간격입니다.
    """

    protocol_id: str
    optimizer: str
    fmax_eV_A: float
    max_steps: int
    maxstep_A: float
    alpha_eV_A2: float
    trajectory_interval: int
    default_mobility: str

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            raise ValueError("relaxation protocol_id cannot be empty")
        # 현재 검증한 legacy optimizer 하나만 둡니다. 다른 optimizer는 실제로
        # 필요해질 때 trajectory/수렴 회귀 테스트와 함께 추가합니다.
        if self.optimizer != "BFGS":
            raise ValueError("only optimizer='BFGS' is currently supported")
        if self.fmax_eV_A <= 0.0:
            raise ValueError("fmax_eV_A must be positive")
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.maxstep_A <= 0.0:
            raise ValueError("maxstep_A must be positive")
        if self.alpha_eV_A2 <= 0.0:
            raise ValueError("alpha_eV_A2 must be positive")
        if self.trajectory_interval < 1:
            raise ValueError("trajectory_interval must be positive")
        allowed = {
            "none",
            "adsorbate_only",
            "surface_only",
            "surface_and_adsorbate",
            "all",
            "custom",
        }
        if self.default_mobility not in allowed:
            raise ValueError(
                f"unknown default_mobility {self.default_mobility!r}; "
                f"available={tuple(sorted(allowed))}"
            )


@dataclass(frozen=True, slots=True)
class CalculationConfig:
    """실행 시작 시 한 번 읽어 세 계산 경로에 공유하는 전체 설정."""

    execution: ExecutionConfig
    single_point: SinglePointConfig
    relaxation: RelaxationConfig

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "CalculationConfig":
        """기본 또는 사용자 execution YAML을 immutable 설정으로 변환한다.

        입력 ``path``를 생략하면 ``configs/calculations/execution.yaml``을 읽습니다.
        YAML은 여기서 한 번만 읽고, 각 batch/구조 계산에는 반환 객체를 전달합니다.
        """

        source = (
            default_config_path("calculations/execution.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError(
                "unsupported simulation config schema_version: "
                f"{document.get('schema_version')!r}"
            )
        sections = {}
        for name in ("execution", "single_point", "relaxation"):
            value = document.get(name)
            if not isinstance(value, dict):
                raise ValueError(f"simulation YAML requires mapping section {name!r}")
            sections[name] = dict(value)
        return cls(
            execution=ExecutionConfig(**sections["execution"]),
            single_point=SinglePointConfig(**sections["single_point"]),
            relaxation=RelaxationConfig(**sections["relaxation"]),
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CalculationConfig":
        """저장된 config snapshot에서 같은 immutable 객체를 복원한다."""

        required = {"execution", "single_point", "relaxation"}
        missing = sorted(required.difference(values))
        if missing:
            raise ValueError(f"simulation config snapshot is missing: {missing}")
        return cls(
            execution=ExecutionConfig(**dict(values["execution"])),
            single_point=SinglePointConfig(**dict(values["single_point"])),
            relaxation=RelaxationConfig(**dict(values["relaxation"])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Calculation/Run provenance에 넣을 plain dictionary를 반환한다."""

        return asdict(self)
