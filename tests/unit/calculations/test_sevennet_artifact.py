from __future__ import annotations

from ase import Atoms

from arcas.calculations import resolve_model_artifact
from arcas.calculations.sevennet import _calculate_d3_in_batches


class _FakeD3Calculator:
    """GPU 없이 D3 외부 batch 분할과 입력 순서를 검사하는 대역입니다."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, tuple[str, ...]]] = []

    def batch_calculate(self, *, atoms_list, properties):
        self.calls.append((len(atoms_list), tuple(properties)))
        return [{"energy": float(len(atoms))} for atoms in atoms_list]


def test_sevennet_artifact_is_resolved_from_manifest_without_loading_gpu() -> None:
    """모델 생성 전에도 artifact 경로, 크기와 SHA provenance를 확인할 수 있다."""

    artifact = resolve_model_artifact("sevennet_omni")

    assert artifact.path.is_file()
    assert artifact.path.name == "omni.pth"
    assert artifact.path.stat().st_size == artifact.size_bytes
    assert artifact.sha256 == (
        "076197d71e5ef49c03441f073b45e5763f78f71b093f95b13b83a3b9d60ebc04"
    )


def test_d3_uses_the_requested_external_batch_size_and_preserves_order() -> None:
    """torch-dftd가 전체 bucket을 한 번에 받아 OOM 나는 회귀를 막는다."""

    calculator = _FakeD3Calculator()
    atoms = [Atoms("H" * natoms) for natoms in range(1, 8)]

    results = _calculate_d3_in_batches(
        calculator,
        atoms,
        properties=("energy",),
        batch_size=3,
    )

    assert calculator.calls == [
        (3, ("energy",)),
        (3, ("energy",)),
        (1, ("energy",)),
    ]
    assert [result["energy"] for result in results] == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
    ]
