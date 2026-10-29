"""Static VASP 입력 파일과 원자 순서 mapping을 작성한다."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from ase.io import read
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.inputs import Kpoints

from arcas.calculations.vasp.vasp_config import (
    LengthDensityKpoints,
    ReciprocalDensityKpoints,
    VaspProtocolConfig,
)
from arcas.calculations.vasp.vasp_results import VaspInputRecord
from arcas.config import file_sha256
from arcas.structures.base import AtomicStructure


def _unique_in_order(values: Sequence[str]) -> tuple[str, ...]:
    """문자열 sequence에서 첫 등장 순서를 보존한 unique tuple을 만든다."""

    return tuple(dict.fromkeys(values))


def _potcar_variant(symbol: str, protocol: VaspProtocolConfig) -> str:
    """원소 기호를 protocol의 POTCAR variant directory 이름으로 바꾼다.

    minimal profile(oc20)은 legacy처럼 표에 없는 원소를 bare 이름으로 쓰지만,
    variant 명시를 요구하는 profile(mp_like)에서는 목록 밖 원소가 MP와 다른
    POTCAR로 조용히 계산되는 것을 막기 위해 즉시 거부한다.
    """

    variants = protocol.potcar_element_variants
    if protocol.contract.require_potcar_variant_listing and symbol not in variants:
        raise ValueError(
            f"POTCAR profile {protocol.potcar_setup_profile!r} requires an explicit "
            f"element_variants entry for element {symbol!r}"
        )
    return f"{symbol}{variants.get(symbol, '')}"


def _find_potcar_component(potcar_root: Path, variant: str) -> Path:
    """legacy와 같은 두 POTCAR 배치 형식 중 실제 component를 찾는다."""

    candidates = (
        potcar_root / variant / "POTCAR",
        potcar_root / f"POTCAR.{variant}",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"POTCAR component {variant!r} was not found; tried={tried}"
    )


def _potcar_title(path: Path) -> str:
    """POTCAR component에서 사람이 확인할 TITEL 한 줄을 읽는다."""

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "TITEL" in line.upper():
                return line.strip()
    raise ValueError(f"POTCAR component has no TITEL line: {path}")


def _concatenated_potcar_bytes(component_paths: Sequence[Path]) -> bytes:
    """component 경계에 개행을 보장해 실제 POTCAR bytes를 만든다."""

    chunks: list[bytes] = []
    for path in component_paths:
        data = path.read_bytes()
        chunks.append(data)
        if not data.endswith(b"\n"):
            chunks.append(b"\n")
    return b"".join(chunks)


def build_potcar_snapshot(
    chemical_symbols: Sequence[str],
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
) -> dict[str, Any]:
    """campaign에 필요한 POTCAR component의 신원을 고정한다.

    입력값
    ------
    chemical_symbols
        campaign 구조에 등장하는 원소 기호. 중복과 순서가 있어도 됩니다.
    protocol
        POTCAR family와 variant mapping을 가진 immutable VASP 설정.
    potcar_root
        누리온에서 검증한 PBE POTCAR root.

    기능
    ----
    원소별 variant, TITEL, component SHA-256과 해당 순서로 연결했을 때의 SHA-256을
    계산합니다. POTCAR 원문 자체는 반환하거나 bundle에 넣지 않습니다.

    반환값
    ------
    ``write_atomic_yaml``로 그대로 기록할 수 있는 plain dictionary.

    오류
    ----
    원소가 없거나 component/TITEL이 없으면 명확한 오류가 발생합니다.
    """

    if not isinstance(protocol, VaspProtocolConfig):
        raise TypeError("protocol must be VaspProtocolConfig")
    symbols = _unique_in_order(tuple(str(value) for value in chemical_symbols))
    if not symbols or any(not value for value in symbols):
        raise ValueError("chemical_symbols must contain non-empty element symbols")
    root = Path(potcar_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"POTCAR root is not a directory: {root}")

    components: list[dict[str, str]] = []
    paths: list[Path] = []
    for symbol in symbols:
        variant = _potcar_variant(symbol, protocol)
        path = _find_potcar_component(root, variant)
        paths.append(path)
        components.append(
            {
                "symbol": symbol,
                "variant": variant,
                "title": _potcar_title(path),
                "sha256": file_sha256(path),
            }
        )
    concatenated = _concatenated_potcar_bytes(paths)
    return {
        "schema_version": 1,
        "protocol_id": protocol.protocol_id,
        "potcar_family": protocol.potcar_family,
        "potcar_setup_profile": protocol.potcar_setup_profile,
        "components": components,
        "concatenated_sha256": hashlib.sha256(concatenated).hexdigest(),
    }


def make_right_handed_cell_copy(
    structure: AtomicStructure,
    protocol: VaspProtocolConfig,
) -> tuple[AtomicStructure, tuple[int, int, int]]:
    """VASP 비교용 right-handed cell 복사본을 만든다.

    입력값
    ------
    structure
        이미 완성된 Slab/AdsorbateSlab 등 ARCAS 구조.
    protocol
        최소 허용 cell volume을 가진 VASP 설정.

    기능
    ----
    determinant가 음수일 때만 a/b basis vector를 교환합니다. Cartesian 원자 위치,
    tag, PBC와 원자 순서는 그대로 둡니다. 이 복사본 하나를 SevenNet과 VASP 양쪽에
    넣어 두 engine이 같은 cell 표현을 보게 합니다.

    반환값
    ------
    ``(comparison_structure, basis_permutation)``. 교환이 없으면 ``(0,1,2)``, 있으면
    ``(1,0,2)``입니다.

    오류
    ----
    cell 부피가 protocol tolerance보다 작거나 좌표/cell이 유한하지 않으면 오류입니다.

    주의
    ----
    이것은 surface orientation/canonicalization 기능이 아닙니다. 최종 계산 구조의 basis
    표현만 바꾸며 surface normal이나 tag를 재판정하지 않습니다.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structure must be an ARCAS AtomicStructure")
    if not isinstance(protocol, VaspProtocolConfig):
        raise TypeError("protocol must be VaspProtocolConfig")
    atoms = structure.to_atoms()
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    if (
        cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("structure cell and Cartesian positions must be finite")
    determinant = float(np.linalg.det(cell))
    if abs(determinant) < protocol.minimum_abs_cell_volume_A3:
        raise ValueError(
            "absolute cell volume is below VASP input tolerance: "
            f"{abs(determinant):.6g} A^3"
        )
    permutation = (0, 1, 2)
    if determinant < 0:
        permutation = (1, 0, 2)
        atoms.set_cell(cell[list(permutation), :], scale_atoms=False)
    comparison = AtomicStructure(
        atoms,
        structure_id=structure.structure_id,
        metadata=structure.metadata,
    )
    return comparison, permutation


def _format_incar_value(value: Any) -> str:
    """Python scalar/list를 VASP INCAR 표현으로 바꾼다."""

    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, (tuple, list)):
        return " ".join(_format_incar_value(item) for item in value)
    return str(value)


def _write_incar(
    path: Path, protocol: VaspProtocolConfig, *, incar: Mapping[str, Any] | None = None
) -> None:
    """YAML에 실제로 있는 INCAR tag만 이름순으로 쓴다."""

    lines = [
        f"{name} = {_format_incar_value(value)}"
        for name, value in sorted((protocol.incar if incar is None else incar).items())
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _length_density_grid(
    structure: AtomicStructure,
    policy: LengthDensityKpoints,
) -> tuple[int, int, int]:
    """길이 밀도 공식으로 Monkhorst-Pack grid를 계산한다 (OC20 계보).

    ``k_i = max(minimum_grid, round(density/‖a_i‖∞))``은 legacy OC20 표면식
    그대로다. surface는 진공 축 z에 공식 대신 고정 z_grid를 쓰고, isotropic은 세 축
    모두 같은 공식을 적용한다 — 축 취급만 정책이 정하며 새 상수는 없다.
    """

    cell = np.asarray(structure.to_atoms(copy=False).cell.array, dtype=float)
    formula_axes = 2 if policy.grid_mode == "surface" else 3
    norms = np.max(np.abs(cell[:formula_axes]), axis=1)
    if np.any(norms <= 0):
        raise ValueError("cell vectors require non-zero infinity norm for KPOINTS")
    grids = [
        max(policy.minimum_grid, int(round(policy.density_multiplier / float(norm))))
        for norm in norms
    ]
    if policy.grid_mode == "surface":
        grids.append(int(policy.z_grid))
    return grids[0], grids[1], grids[2]


def _reciprocal_density_kpoints(
    structure: AtomicStructure,
    policy: ReciprocalDensityKpoints,
) -> tuple[tuple[int, int, int], str]:
    """pymatgen MPRelaxSet 규칙으로 grid와 centering을 함께 얻는다 (MPtrj 계보).

    MPRelaxSet은 ``Kpoints.automatic_density_by_vol(structure, reciprocal_density)``를
    호출한다. floor 경계, 홀수 grid → Gamma 전환, hexagonal/face-centered 판정을
    ARCAS가 다시 쓰면 미세하게 어긋날 수 있어 같은 함수를 그대로 호출한다.
    """

    pymatgen_structure = AseAtomsAdaptor.get_structure(structure.to_atoms(copy=False))
    kpoints = Kpoints.automatic_density_by_vol(
        pymatgen_structure, policy.reciprocal_density
    )
    grid = tuple(int(value) for value in kpoints.kpts[0])
    if len(grid) != 3 or tuple(float(v) for v in kpoints.kpts_shift) != (0.0, 0.0, 0.0):
        raise RuntimeError("pymatgen returned an unexpected automatic KPOINTS shape")
    centering = (
        "Gamma" if kpoints.style == Kpoints.supported_modes.Gamma else "Monkhorst-Pack"
    )
    return (grid[0], grid[1], grid[2]), centering


def _write_kpoints(
    path: Path,
    structure: AtomicStructure,
    protocol: VaspProtocolConfig,
) -> tuple[tuple[int, int, int], str]:
    """protocol의 KPOINTS 정책으로 automatic grid를 쓰고 (grid, centering)을 반환한다."""

    policy = protocol.kpoints
    if isinstance(policy, ReciprocalDensityKpoints):
        grid, centering = _reciprocal_density_kpoints(structure, policy)
    else:
        grid, centering = _length_density_grid(structure, policy), policy.centering
    path.write_text(
        "KPOINTS created by ARCAS\n"
        "0\n"
        f"{centering}\n"
        f"{grid[0]} {grid[1]} {grid[2]}\n"
        "0 0 0\n",
        encoding="utf-8",
    )
    return grid, centering


def _validated_snapshot_components(
    symbols: tuple[str, ...],
    protocol: VaspProtocolConfig,
    potcar_root: Path,
    potcar_snapshot: Mapping[str, Any],
) -> tuple[tuple[Path, ...], tuple[dict[str, str], ...], str]:
    """snapshot과 현재 POTCAR tree가 같은지 component별로 확인한다."""

    if potcar_snapshot.get("schema_version") != 1:
        raise ValueError("unsupported POTCAR snapshot schema_version")
    if potcar_snapshot.get("protocol_id") != protocol.protocol_id:
        raise ValueError("POTCAR snapshot protocol_id does not match VASP protocol")
    raw_components = potcar_snapshot.get("components")
    if not isinstance(raw_components, list):
        raise ValueError("POTCAR snapshot requires components list")
    by_symbol: dict[str, Mapping[str, Any]] = {}
    for raw in raw_components:
        if not isinstance(raw, dict):
            raise ValueError("POTCAR snapshot components must be mappings")
        symbol = str(raw.get("symbol", ""))
        if not symbol or symbol in by_symbol:
            raise ValueError(
                "POTCAR snapshot component symbols must be non-empty and unique"
            )
        by_symbol[symbol] = raw
    missing_symbols = sorted(set(symbols).difference(by_symbol))
    if missing_symbols:
        raise ValueError(f"POTCAR snapshot is missing task elements: {missing_symbols}")

    paths: list[Path] = []
    components: list[dict[str, str]] = []
    for requested_symbol in symbols:
        raw = by_symbol[requested_symbol]
        symbol = str(raw["symbol"])
        variant = _potcar_variant(symbol, protocol)
        if raw.get("variant") != variant:
            raise ValueError(f"POTCAR variant changed for {symbol}")
        path = _find_potcar_component(potcar_root, variant)
        title = _potcar_title(path)
        digest = file_sha256(path)
        if raw.get("title") != title or raw.get("sha256") != digest:
            raise ValueError(f"POTCAR identity changed for {symbol}")
        paths.append(path)
        components.append(
            {"symbol": symbol, "variant": variant, "title": title, "sha256": digest}
        )
    payload = _concatenated_potcar_bytes(paths)
    concatenated_sha256 = hashlib.sha256(payload).hexdigest()
    # campaign snapshot은 전체 campaign 원소의 합집합입니다. 개별 task의 POSCAR species
    # 순서/부분집합으로 다시 연결한 hash는 여기서 새로 계산해 input record에 남깁니다.
    snapshot_order = tuple(by_symbol)
    if (
        snapshot_order == symbols
        and potcar_snapshot.get("concatenated_sha256") != concatenated_sha256
    ):
        raise ValueError("concatenated POTCAR hash does not match campaign snapshot")
    return tuple(paths), tuple(components), concatenated_sha256


def write_inputs(
    structure: AtomicStructure,
    output_directory: str | Path,
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    source_to_comparison_cell_basis_permutation: tuple[int, int, int],
    incar: Mapping[str, Any] | None = None,
) -> VaspInputRecord:
    """구조 한 건의 POSCAR/INCAR/KPOINTS/POTCAR를 작성한다.

    입력값
    ------
    structure
        prepare에서 이미 right-handed comparison cell로 만든 ARCAS 구조.
    output_directory
        미리 만든 빈 task directory. 기존 파일은 덮어쓰지 않습니다.
    protocol
        immutable VASP protocol.
    potcar_root, potcar_snapshot
        누리온 preflight가 고정한 POTCAR tree와 신원 snapshot.
    source_to_comparison_cell_basis_permutation
        source cell에서 comparison cell로 바꿀 때 쓴 basis 순서.

    기능
    ----
    공통 ``AtomicStructure.vasp_atom_order``와 ``write_vasp``를 재사용하여 출력용
    복사본만 원소별 stable sort합니다. POSCAR를 다시 읽어 cell·원자번호·Cartesian
    좌표가 왕복되는지 검사하고 모든 hash와 양방향 atom mapping을 반환합니다.

    반환값
    ------
    :class:`VaspInputRecord`.

    오류
    ----
    directory가 비어 있지 않거나 cell/POTCAR/snapshot/round-trip이 맞지 않으면 계산
    전에 중단합니다.

    주의
    ----
    이 함수는 handedness를 고치지 않습니다. prepare와 worker에서 서로 다른 cell을
    만드는 일을 막기 위해 여기서는 양의 determinant를 검사만 합니다.
    """

    if not isinstance(structure, AtomicStructure):
        raise TypeError("structure must be an ARCAS AtomicStructure")
    if incar is not None:
        if protocol.protocol_type != "oc20-rpbe-d3-neb":
            raise ValueError("dynamic INCAR is reserved for native NEB protocol")
        if any(
            tag not in incar or incar[tag] != value
            for tag, value in protocol.incar.items()
        ):
            raise ValueError("dynamic INCAR cannot change electronic protocol tags")
        allowed = {
            "IMAGES",
            "LCLIMB",
            "ICHAIN",
            "IBRION",
            "POTIM",
            "ISIF",
            "IOPT",
            "SPRING",
            "EDIFFG",
            "NSW",
            "TIMESTEP",
            "MAXMOVE",
            "NCORE",
            "KPAR",
            "NPAR",
        }
        if set(incar) - set(protocol.incar) - allowed:
            raise ValueError("unsupported dynamic native INCAR tags")
    output = Path(output_directory).expanduser().resolve()
    if not output.is_dir():
        raise FileNotFoundError(f"VASP output directory does not exist: {output}")
    if any(output.iterdir()):
        raise FileExistsError(f"VASP output directory must be empty: {output}")
    if tuple(source_to_comparison_cell_basis_permutation) not in ((0, 1, 2), (1, 0, 2)):
        raise ValueError("unsupported source-to-comparison cell basis permutation")

    atoms = structure.to_atoms(copy=False)
    cell = np.asarray(atoms.cell.array, dtype=float)
    positions = np.asarray(atoms.positions, dtype=float)
    determinant = float(np.linalg.det(cell))
    if determinant < protocol.minimum_abs_cell_volume_A3:
        raise ValueError("comparison structure must have a positive right-handed cell")
    if not np.isfinite(cell).all() or not np.isfinite(positions).all():
        raise ValueError("VASP input cell and positions must be finite")

    poscar_to_arcas = tuple(int(index) for index in structure.vasp_atom_order())
    arcas_to_poscar_array = np.empty(len(structure), dtype=int)
    arcas_to_poscar_array[np.asarray(poscar_to_arcas, dtype=int)] = np.arange(
        len(structure)
    )
    arcas_to_poscar = tuple(int(value) for value in arcas_to_poscar_array)
    sorted_atoms = atoms[list(poscar_to_arcas)]
    sorted_symbols = tuple(sorted_atoms.get_chemical_symbols())
    species = _unique_in_order(sorted_symbols)

    root = Path(potcar_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"POTCAR root is not a directory: {root}")
    component_paths, components, expected_potcar_sha256 = (
        _validated_snapshot_components(
            species,
            protocol,
            root,
            potcar_snapshot,
        )
    )

    # 공통 writer는 확장자가 없는 이름에 .vasp를 붙입니다. 검증된 writer를 복제하지
    # 않고 임시 이름으로 호출한 뒤 VASP 표준 파일명 POSCAR로 원자적으로 바꿉니다.
    temporary_poscar = structure.write_vasp(
        output / "POSCAR.vasp", direct=True, sort=True
    )
    poscar = output / "POSCAR"
    os.replace(temporary_poscar, poscar)
    _write_incar(output / "INCAR", protocol, incar=incar)
    kpoint_grid, kpoint_centering = _write_kpoints(
        output / "KPOINTS", structure, protocol
    )
    # shift는 writer가 항상 0 0 0을 쓰므로 grid만 보면 되지만, 계약은 "단일 k-point"다.
    is_gamma_only = kpoint_grid == (1, 1, 1)
    if is_gamma_only and int(protocol.incar.get("KPAR", 1)) > 1:
        # k-point가 하나뿐이면 KPAR>1은 랭크 일부를 놀리며 결과도 바꾸지 않는다.
        # 조용히 낭비하지 않고 protocol 설정 오류로 즉시 알린다.
        raise ValueError(
            f"KPOINTS is Gamma-only but INCAR KPAR={protocol.incar['KPAR']} "
            "would idle MPI ranks; use KPAR=1 for this protocol"
        )
    (output / "POTCAR").write_bytes(_concatenated_potcar_bytes(component_paths))

    restored = read(poscar, format="vasp")
    tolerance = protocol.poscar_roundtrip_tolerance_A
    if not np.array_equal(restored.numbers, sorted_atoms.numbers):
        raise RuntimeError("POSCAR atomic numbers changed during round trip")
    if not np.allclose(
        restored.cell.array, sorted_atoms.cell.array, rtol=0.0, atol=tolerance
    ):
        raise RuntimeError("POSCAR cell changed beyond round-trip tolerance")
    if not np.allclose(
        restored.positions, sorted_atoms.positions, rtol=0.0, atol=tolerance
    ):
        raise RuntimeError(
            "POSCAR Cartesian positions changed beyond round-trip tolerance"
        )
    actual_potcar_sha256 = file_sha256(output / "POTCAR")
    if actual_potcar_sha256 != expected_potcar_sha256:
        raise RuntimeError("written POTCAR hash differs from preflight snapshot")

    return VaspInputRecord(
        protocol_id=protocol.protocol_id,
        poscar_to_arcas_atom_index=poscar_to_arcas,
        arcas_to_poscar_atom_index=arcas_to_poscar,
        source_to_comparison_cell_basis_permutation=tuple(
            int(value) for value in source_to_comparison_cell_basis_permutation
        ),
        atomic_numbers_vasp=tuple(int(value) for value in sorted_atoms.numbers),
        chemical_symbols_vasp=sorted_symbols,
        potcar_component_symbols=tuple(item["symbol"] for item in components),
        potcar_component_variants=tuple(item["variant"] for item in components),
        potcar_component_titles=tuple(item["title"] for item in components),
        potcar_component_sha256=tuple(item["sha256"] for item in components),
        kpoint_grid=kpoint_grid,
        kpoint_centering=kpoint_centering,
        is_gamma_only=is_gamma_only,
        poscar_sha256=file_sha256(poscar),
        incar_sha256=file_sha256(output / "INCAR"),
        kpoints_sha256=file_sha256(output / "KPOINTS"),
        potcar_sha256=actual_potcar_sha256,
    )


def write_vasp_single_point_inputs(
    structure: AtomicStructure,
    output_directory: str | Path,
    protocol: VaspProtocolConfig,
    *,
    potcar_root: str | Path,
    potcar_snapshot: Mapping[str, Any],
    source_to_comparison_cell_basis_permutation: tuple[int, int, int],
) -> VaspInputRecord:
    """static 계약을 보존한 공통 writer 진입점.

    입력값/기능
    -----------
    기존 static 호출의 입력을 그대로 받되 native NEB protocol의 오용은 거부합니다.
    반환값/오류
    -----------
    입력 신원 record 또는 공통 writer 검증 오류를 반환합니다.
    """
    if protocol.protocol_type == "oc20-rpbe-d3-neb":
        raise ValueError("native NEB protocol requires write_band or write_endpoint")
    return write_inputs(
        structure,
        output_directory,
        protocol,
        potcar_root=potcar_root,
        potcar_snapshot=potcar_snapshot,
        source_to_comparison_cell_basis_permutation=source_to_comparison_cell_basis_permutation,
    )
