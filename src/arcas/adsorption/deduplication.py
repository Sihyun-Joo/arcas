"""SOAP descriptor로 이미 배치된 AdsorbateSlab의 중복을 제거한다.

이 모듈은 site를 찾거나 흡착종을 배치하지 않습니다. 입력 구조를 SOAP으로 비교해
어느 configuration을 남길지만 결정합니다. 따라서 탐색·배치·중복 제거의 책임이
서로 섞이지 않습니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from arcas.adsorption.adsorbate_slab import AdsorbateSlab
from arcas.adsorption.adsorption_config import SamplingConfig


@dataclass(frozen=True, slots=True)
class SoapDeduplicationResult:
    """입력 순서를 기준으로 한 SOAP greedy 중복 제거 결과.

    ``kept_indices``는 남은 구조의 0-based 입력 index입니다. ``kept_descriptors``는
    다음 random 후보 묶음을 비교할 reference로 다시 사용할 수 있습니다.
    """

    kept_indices: tuple[int, ...]
    kept_descriptors: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        """index와 descriptor 개수가 같고 descriptor가 유효한지 검사한다."""

        if len(self.kept_indices) != len(self.kept_descriptors):
            raise ValueError("kept SOAP indices and descriptors must have equal length")
        if any(index < 0 for index in self.kept_indices):
            raise ValueError("SOAP kept indices cannot be negative")
        readonly: list[np.ndarray] = []
        for descriptor in self.kept_descriptors:
            values = np.array(descriptor, dtype=float, copy=True)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError("SOAP descriptors must be finite one-dimensional arrays")
            values.setflags(write=False)
            readonly.append(values)
        object.__setattr__(self, "kept_descriptors", tuple(readonly))


def _cosine_distance(
    left: np.ndarray,
    right: np.ndarray,
    *,
    norm_epsilon: float,
) -> float:
    """두 SOAP vector의 cosine distance를 legacy 식으로 계산한다."""

    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm < norm_epsilon or right_norm < norm_epsilon:
        # legacy는 0-vector를 서로 다른 환경이라고 간주하지 않고 중복으로 처리했습니다.
        return 0.0
    similarity = float(np.dot(left, right) / (left_norm * right_norm))
    return 1.0 - float(np.clip(similarity, -1.0, 1.0))


def _soap_center_index(structure: AdsorbateSlab) -> int:
    """표면 원자와 Cartesian 거리가 가장 가까운 adsorbate 원자 index를 반환한다.

    legacy SOAP 중심 선택과 동일하게 minimum-image 거리가 아닌 현재 좌표의 직접 거리를
    씁니다. placement 단계에서 흡착종과 표면이 같은 cell 위치에 놓이기 때문입니다.
    """

    atoms = structure.to_atoms(copy=False)
    tags = np.asarray(atoms.get_tags(), dtype=int)
    surface_indices = np.flatnonzero(tags == 1)
    adsorbate_indices = np.flatnonzero(tags == 2)
    if adsorbate_indices.size == 0:
        raise ValueError("SOAP deduplication requires tag=2 adsorbate atoms")
    if surface_indices.size == 0:
        raise ValueError("SOAP deduplication requires tag=1 surface atoms")
    adsorbate_positions = atoms.positions[adsorbate_indices]
    surface_positions = atoms.positions[surface_indices]
    squared_distances = np.sum(
        (adsorbate_positions[:, None, :] - surface_positions[None, :, :]) ** 2,
        axis=2,
    )
    local_index = int(np.argmin(np.min(squared_distances, axis=1)))
    return int(adsorbate_indices[local_index])


def _build_soap_descriptor(example: AdsorbateSlab, config: SamplingConfig):
    """입력 원소와 YAML hyperparameter로 DScribe SOAP 객체를 만든다.

    DScribe는 SOAP 기능을 실제 사용할 때만 import합니다. 구조 생성만 사용하는 환경은
    이 선택 의존성 없이도 동작합니다.
    """

    try:
        from dscribe.descriptors import SOAP
    except ImportError as exc:
        raise ImportError(
            "SOAP deduplication requires the optional 'dscribe' dependency; "
            "install ARCAS with the 'soap' extra"
        ) from exc

    atoms = example.to_atoms(copy=False)
    species = sorted(set(atoms.get_chemical_symbols()))
    return SOAP(
        species=species,
        r_cut=config.soap_cutoff_A,
        n_max=config.soap_radial_basis_size,
        l_max=config.soap_max_angular_degree,
        periodic=True,
    )


def _descriptor(structure: AdsorbateSlab, soap) -> np.ndarray:
    """AdsorbateSlab 한 개의 1차원 SOAP vector를 계산한다."""

    atoms = structure.to_atoms(copy=False)
    center_index = _soap_center_index(structure)
    values = np.asarray(soap.create(atoms, centers=[center_index])[0], dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("DScribe returned an invalid SOAP descriptor")
    return values


def deduplicate_adsorbate_slabs(
    configurations: Sequence[AdsorbateSlab],
    *,
    config: SamplingConfig | None = None,
    reference_descriptors: Sequence[np.ndarray] = (),
) -> SoapDeduplicationResult:
    """입력 순서를 보존하는 SOAP cosine-distance greedy 중복 제거를 수행한다.

    입력값
    ------
    configurations
        site 탐색과 배치가 끝난 ARCAS ``AdsorbateSlab`` 목록입니다.
    config
        실행 시작 시 읽은 immutable sampling 설정입니다.
    reference_descriptors
        이미 선택한 heuristic/random 구조의 descriptor입니다. 새 후보는 이 목록과도
        중복되지 않아야 합니다.

    반환값
    ------
    남은 입력 index와 descriptor를 가진 :class:`SoapDeduplicationResult`입니다. 첫
    후보를 우선하는 greedy 방식이며, 같은 입력과 DScribe 버전에서는 결정론적입니다.
    """

    candidates = tuple(configurations)
    if not candidates:
        return SoapDeduplicationResult((), ())
    if any(not isinstance(item, AdsorbateSlab) for item in candidates):
        raise TypeError("SOAP candidates must all be AdsorbateSlab objects")
    cfg = config or SamplingConfig.from_yaml()
    references = tuple(np.asarray(item, dtype=float) for item in reference_descriptors)
    if any(item.ndim != 1 or not np.isfinite(item).all() for item in references):
        raise ValueError("reference SOAP descriptors must be finite one-dimensional arrays")

    soap = _build_soap_descriptor(candidates[0], cfg)
    kept_indices: list[int] = []
    kept_descriptors: list[np.ndarray] = []
    for index, structure in enumerate(candidates):
        descriptor = _descriptor(structure, soap)
        comparisons = (*references, *kept_descriptors)
        if any(other.shape != descriptor.shape for other in comparisons):
            raise ValueError(
                "reference SOAP descriptor dimension does not match the candidates"
            )
        duplicate = any(
            _cosine_distance(
                descriptor,
                other,
                norm_epsilon=cfg.soap_vector_norm_epsilon,
            )
            <= cfg.soap_cosine_distance_threshold
            for other in comparisons
        )
        if duplicate:
            continue
        kept_indices.append(index)
        kept_descriptors.append(descriptor)
    return SoapDeduplicationResult(
        tuple(kept_indices),
        tuple(kept_descriptors),
    )
