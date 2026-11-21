"""Bader 전하와 전하밀도 차이(Δρ) 결과·그림을 만든다.

```text
ACF.dat + 구조 + ZVAL(OUTCAR/POTCAR 또는 직접)  → q = ZVAL − N → bader_summary.yaml + 색칠 구조
CHGCAR(전체) + CHGCAR(부분들)                    → Δρ → λ(z)·Δq(z) 그래프 + 등치면 그림
```

파일 형식은 ``calculations.vasp.charge_parser``, 물리 정의는 ``properties.charge``, 그림은
``plots.charge``에만 있다. 이 workflow는 순서와 저장 위치만 정한다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from ase.io import read

from arcas.calculations.vasp.charge_parser import (
    read_bader_acf,
    read_charge_density,
    read_valence_electrons,
)
from arcas.config.checksums import file_sha256
from arcas.plots.charge import (
    plot_bader_charges,
    plot_charge_isosurface,
    plot_charge_profile,
)
from arcas.plots.plot_config import RenderConfig, SheetConfig
from arcas.plots.sheet import save_sheet
from arcas.properties.charge import (
    bader_net_charges,
    density_difference,
    normal_heights,
    plane_integrated_profile,
)
from arcas.storage.atomic_documents import write_atomic_yaml


def _prepare_output(directory, names: list[str]) -> Path:
    output = Path(directory).expanduser().resolve()
    existing = [name for name in names if (output / name).exists()]
    if existing:
        raise FileExistsError(f"charge output already exists: {existing}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def run_bader(
    acf: str | Path,
    *,
    structure: str | Path,
    valence: Mapping[str, float] | str | Path,
    output_directory: str | Path,
    reference_charges_e: Sequence[float] | None = None,
    role: str = "slab",
    mode: str | None = None,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
    webgl_python: str | None = None,
) -> np.ndarray:
    """Bader 순전하를 계산해 원자별 YAML과 색칠 구조 그림을 저장한다.

    입력값
    ------
    acf
        bader 프로그램의 ``ACF.dat``.
    structure
        Bader에 쓴 밀도와 같은 원자 순서의 구조 파일(CONTCAR 등).
    valence
        원소 → ZVAL mapping, 또는 그것을 읽을 OUTCAR/POTCAR 경로.
    reference_charges_e
        주면 그림 색을 q − q_ref(Δq)로 칠한다. 원자 순서가 같아야 한다.

    반환값
    ------
    원자별 순전하 q (e) 배열(기준을 줘도 q 자체).

    오류
    ----
    원자 수가 다르거나 ZVAL이 없거나 결과가 이미 있으면 멈춘다.
    """
    output = _prepare_output(output_directory, ["bader_summary.yaml"])
    data = read_bader_acf(acf)
    atoms = read(str(structure))
    symbols = atoms.get_chemical_symbols()
    if isinstance(valence, Mapping):
        zval, valence_source = dict(valence), "user_mapping"
    else:
        zval, valence_source = read_valence_electrons(valence), str(valence)
    charges = bader_net_charges(data.electron_counts, symbols, zval)
    shown = charges
    if reference_charges_e is not None:
        reference = np.asarray(reference_charges_e, dtype=float)
        if reference.shape != charges.shape:
            raise ValueError("reference charges must match the atom count")
        shown = charges - reference
    structure_path = Path(structure).expanduser().resolve()
    provenance = {
        "workflow": "arcas.workflows.charge_run.run_bader",
        "source_files": {
            **data.source_files,
            str(structure_path): file_sha256(structure_path),
        },
        "valence_electrons": zval,
        "valence_source": valence_source,
        "colored_quantity": "q - q_ref" if reference_charges_e is not None else "q",
    }
    save_sheet(
        plot_bader_charges(
            atoms,
            shown,
            role=role,
            mode=mode,
            render_config=render_config,
            sheet_config=sheet_config,
            python=webgl_python,
        ),
        output,
        "bader_charges",
        provenance=provenance,
    )
    totals = {
        element: float(charges[[s == element for s in symbols]].sum())
        for element in dict.fromkeys(symbols)
    }
    write_atomic_yaml(
        output / "bader_summary.yaml",
        {
            "schema_version": 1,
            "definition": "q = ZVAL - N_Bader (e); positive = electron loss",
            "total_electrons_acf": data.total_electrons,
            "net_charge_sum_e": float(charges.sum()),
            "net_charge_by_element_e": totals,
            "atoms": [
                {"index": index, "element": symbol, "net_charge_e": float(value)}
                for index, (symbol, value) in enumerate(
                    zip(symbols, charges, strict=True)
                )
            ],
            "provenance": provenance,
        },
        replace_existing=False,
    )
    return charges


def run_charge_difference(
    total: str | Path,
    parts: Sequence[str | Path],
    *,
    output_directory: str | Path,
    role: str = "slab",
    isosurface: bool = True,
    render_config: RenderConfig | None = None,
    sheet_config: SheetConfig | None = None,
) -> dict[str, float]:
    """Δρ = ρ_전체 − Σρ_부분을 계산해 λ(z)·Δq(z) 그래프와 등치면 그림을 저장한다.

    입력값
    ------
    total, parts
        같은 cell·격자로 계산한 CHGCAR 경로들(예: Pt/CeO₂ 전체, Pt만, CeO₂만).
    isosurface
        ``False``면 등치면 그림을 만들지 않는다(scikit-image가 없는 환경 등).

    반환값
    ------
    요약 값(Δq(z)의 최소·최대, 마지막 값).

    오류
    ----
    격자나 cell이 다르면 ``ValueError``. 보간하지 않는다.
    """
    output = _prepare_output(output_directory, ["charge_difference_summary.yaml"])
    whole = read_charge_density(total)
    pieces = [read_charge_density(path) for path in parts]
    for piece in pieces:
        if not np.allclose(piece.cell_A, whole.cell_A, atol=1e-6):
            raise ValueError("all charge densities must share the same cell")
    delta = density_difference(whole.density, [piece.density for piece in pieces])
    profile = plane_integrated_profile(delta, whole.cell_A)
    heights = normal_heights(whole.positions_A, whole.cell_A)
    sources = dict(whole.source_files)
    for piece in pieces:
        sources.update(piece.source_files)
    provenance = {
        "workflow": "arcas.workflows.charge_run.run_charge_difference",
        "source_files": sources,
        "definition": "delta_rho = rho_total - sum(rho_parts)",
    }
    save_sheet(
        plot_charge_profile(profile, atom_heights_A=heights, sheet_config=sheet_config),
        output,
        "charge_profile",
        provenance=provenance,
    )
    if isosurface:
        from ase import Atoms

        atoms = Atoms(
            symbols=list(whole.symbols),
            positions=whole.positions_A,
            cell=whole.cell_A,
            pbc=True,
        )
        save_sheet(
            plot_charge_isosurface(
                atoms,
                delta,
                role=role,
                render_config=render_config,
                sheet_config=sheet_config,
            ),
            output,
            "charge_isosurface",
            provenance=provenance,
        )
    summary = {
        "cumulative_min_e": float(profile.cumulative_e.min()),
        "cumulative_max_e": float(profile.cumulative_e.max()),
        "cumulative_end_e": float(profile.cumulative_e[-1]),
    }
    write_atomic_yaml(
        output / "charge_difference_summary.yaml",
        {"schema_version": 1, **summary, "provenance": provenance},
        replace_existing=False,
    )
    return summary
