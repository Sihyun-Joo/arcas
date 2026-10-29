"""원자 보존 band의 potential-energy 경로를 분석하는 순수 산술.

계산 상태·GPU·저장 경로를 받지 않아 numerical 실행과 물리 해석의 경계를 지킨다.
이 모듈의 최대점은 saddle 또는 전위 보정된 활성화 자유에너지라는 뜻이 아니다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from arcas.properties.property_config import ReactionPathConfig


@dataclass(frozen=True, slots=True)
class ReactionPathSummary:
    """유한한 완결 band의 관측값. 수렴/반응/saddle 판정은 workflow가 별도로 결합한다."""

    n_images: int
    energies_eV: tuple[float, ...]
    relative_energies_eV: tuple[float, ...]
    cumulative_displacement_A: tuple[float, ...]
    initial_energy_eV: float
    final_energy_eV: float
    path_max_energy_eV: float
    forward_path_height_eV: float
    reverse_path_height_eV: float
    reaction_energy_eV: float
    maximum_index: int
    maximum_indices: tuple[int, ...]
    has_internal_maximum: bool
    internal_maximum_status: str
    is_plateau: bool
    peak_energy_tolerance_eV: float
    mobility_mask: tuple[bool, ...]
    pbc: tuple[bool, bool, bool]
    coordinate_convention: str = "unwrapped_mobile_frobenius"

    def to_dict(self) -> dict:
        """동일 수치를 다시 계산하지 않고 YAML/JSON 호환값으로 내보낸다."""
        return {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(self).items()
        }


def analyze_reaction_path(
    energies_eV: Sequence[float],
    positions_A: Sequence,
    *,
    cell_A: Sequence,
    pbc: Sequence[bool],
    mobility_mask: Sequence[bool],
    config: ReactionPathConfig,
) -> ReactionPathSummary:
    """저장 image maximum과 정·역방향 경로 높이를 원값 그대로 계산한다.

    입력값
    ------
    energies_eV, positions_A
        endpoint를 포함한 M개 image의 물리 에너지와 (M,N,3) 좌표. 이미 같은 원자
        순서와 unwrapped 경로로 준비되어 있어야 하며 같은 calculator를 사용해야 한다.
    cell_A, pbc, mobility_mask
        공통 cell/PBC 및 N개 원자의 이동 mask. 좌표에 별도 MIC를 적용하지 않는다.
    config
        에너지 동률 판정 허용오차. 원래 에너지나 장벽을 clipping하는 문턱이 아니다.

    반환값
    ------
    ReactionPathSummary
        potential-energy 차이와 이동 원자 좌표의 Frobenius 누적거리. 고정 원자의
        잔류 이동으로 반응좌표가 늘어나지 않도록 이동 mask만 사용한다.

    오류
    ----
    누락/비유한 에너지, shape 오류, 이동 원자 부재는 ValueError다. workflow는 이때
    summary를 null로 남기며 원본 결과를 보존해야 한다. 실패를 0 장벽으로 만들지 않는다.

    주의
    ----
    이 함수는 수렴 여부를 모르므로 미수렴 band도 진단용으로 분석할 수 있다. nominal
    사용 가능 여부는 실행·endpoint 상태와 결합해야 하며 TS 검증은 이 함수의 역할이 아니다.
    """
    energy = np.asarray(energies_eV, dtype=float)
    positions = np.asarray(positions_A, dtype=float)
    cell = np.asarray(cell_A, dtype=float)
    periodic = np.asarray(pbc)
    mobile = np.asarray(mobility_mask)
    if energy.ndim != 1 or len(energy) < 3 or not np.isfinite(energy).all():
        raise ValueError(
            "energies_eV must contain at least three finite image energies"
        )
    if (
        positions.ndim != 3
        or positions.shape[0] != len(energy)
        or positions.shape[1] < 1
        or positions.shape[2] != 3
        or not np.isfinite(positions).all()
    ):
        raise ValueError("positions_A must be finite with shape (images, atoms, 3)")
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("cell_A must be finite with shape (3, 3)")
    if periodic.shape != (3,) or periodic.dtype.kind != "b":
        raise ValueError("pbc must contain exactly three booleans")
    if (
        mobile.shape != (positions.shape[1],)
        or mobile.dtype.kind != "b"
        or not mobile.any()
    ):
        raise ValueError(
            "mobility_mask must contain one boolean per atom and at least one True"
        )
    if not isinstance(config, ReactionPathConfig):
        raise TypeError("config must be ReactionPathConfig")

    maximum_index = int(np.argmax(energy))
    path_maximum = float(energy[maximum_index])
    tolerance = config.peak_energy_tolerance_eV
    tied_indices = tuple(
        int(index) for index in np.flatnonzero(path_maximum - energy <= tolerance)
    )
    internal_candidates = [
        index for index in tied_indices if 0 < index < len(energy) - 1
    ]
    # tolerance는 상태에만 적용한다. 작은 양의 실제 높이를 0으로 덮어쓰지 않는다.
    has_internal = bool(np.max(energy[1:-1]) - max(energy[0], energy[-1]) > tolerance)
    if not internal_candidates:
        peak_status = "no_internal_maximum_resolved"
    elif len(tied_indices) > 1:
        peak_status = "tied"
    else:
        peak_status = "resolved"
    displacement = np.linalg.norm(np.diff(positions[:, mobile, :], axis=0), axis=(1, 2))
    coordinate = np.concatenate(([0.0], np.cumsum(displacement)))
    relative = energy - energy[0]

    return ReactionPathSummary(
        n_images=len(energy),
        energies_eV=tuple(float(value) for value in energy),
        relative_energies_eV=tuple(float(value) for value in relative),
        cumulative_displacement_A=tuple(float(value) for value in coordinate),
        initial_energy_eV=float(energy[0]),
        final_energy_eV=float(energy[-1]),
        path_max_energy_eV=path_maximum,
        forward_path_height_eV=path_maximum - float(energy[0]),
        reverse_path_height_eV=path_maximum - float(energy[-1]),
        reaction_energy_eV=float(energy[-1]) - float(energy[0]),
        maximum_index=maximum_index,
        maximum_indices=tied_indices,
        has_internal_maximum=has_internal,
        internal_maximum_status=peak_status,
        is_plateau=any(
            right == left + 1 for left, right in zip(tied_indices, tied_indices[1:])
        ),
        peak_energy_tolerance_eV=tolerance,
        mobility_mask=tuple(bool(value) for value in mobile),
        pbc=tuple(bool(value) for value in periodic),
    )
