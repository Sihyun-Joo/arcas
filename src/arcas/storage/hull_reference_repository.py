"""Reads a reference phase dataset for use in convex hull construction and indexes it by chemical
composition.

Contents
--------
The reference dataset is derived from the composition and **PBE(+U) DFT** energy of LeMat-Bulk
bulk. It reads two input formats, both yielding the same :class:`HullReferenceEntry` signature.

```text
[A] Reference directory (default since 2026-11-02)
    reference.csv     id, formula, system, natoms, energy, epa, functional, compatibility
    provenance.json   reference_id, counts, filter, energy_policy …
    Example: assets/databases/bulk/hull_reference_lemat/ → 5.15 million rows, reference_id
        "lemat_pbe17_filtered_20261026" (excludes max force > 0.05 eV/Å and OQMD Bi, no envelope)

[B] Parquet file (legacy)
    immutable_id, composition, elements, energy_per_atom_eV, e_above_hull_eVA, hull_system
    Example: hull_reference_lemat.parquet → 1.99 million rows filtered by the OC20 envelope (issues identified on 2026-11-02)
```

Thermal response (CSV → entry): ``id``→``entry_id``, ``formula``→``composition``,
``system``→Miller index and ``elements``(``"Sb-Sr".split("-")``),
``epa``→``energy_per_atom_eV``. CSV lacks the ``e_above_hull`` column, so ``e_above_hull_eVA``
is ``None`` (the workflow uses it only as a reference value and allows ``None``). ``energy`` and
``natoms`` are not read (empirical check shows ``epa == energy / natoms``, difference 0.0).

Indexing by ``hull_system``
---------------------------
To construct the hull of a ternary A-B-C system, all phases of its subsystems are required.

```text
{A}, {B}, {C}, {A,B}, {A,C}, {B,C}, {A,B,C}
```

Indexes the `hull_system` once into a list of rows to avoid scanning millions of rows
repeatedly; lookup ends by constructing a partial system name to find the corresponding
dictionary.

Tracking ``reference_id``
-------------------------
The ``hull_reference_id`` column in the results part indicates which reference surface was used
to construct the hull. For Parquet files, the file name uses the ``reference_id`` from
``provenance.json``. Since the number of rows and filters differ between the two tables, the EAH
for the same bulk may vary, and this column distinguishes such cases.

Energy scale
------------
The energies in this table are DFT values. When computing a new structure with SevenNet and
placing it on this hull, the PBE-trained ``mpa`` mode (= ARCAS ``mpa`` method) must be used;
using the RPBE-trained ``oc20`` mode causes misalignment. From experimental data (250 bulk
compounds), ``E_mpa/atom - E_DFT/atom`` had a mean of +0.0012 eV/atom and a standard deviation
of 0.0106 eV/atom, representing the lower bound of EAH uncertainty.
"""

from __future__ import annotations

import collections
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
import pyarrow.parquet as pq

#: Columns that must be read from the parquet(legacy) format; other property columns are not
#: used in the hull calculation.
PARQUET_COLUMNS = (
    "immutable_id",
    "elements",
    "composition",
    "energy_per_atom_eV",
    "e_above_hull_eVA",
    "hull_system",
)

#: Columns read from ``reference.csv`` in the reference folder. ``functional`` and
#: ``compatibility`` are checked upon reading but are not stored in the entry.
CSV_COLUMNS = ("id", "formula", "system", "epa", "functional", "compatibility")

#: Filename inside the reference folder.
REFERENCE_CSV_NAME = "reference.csv"
PROVENANCE_NAME = "provenance.json"


def default_hull_reference_path() -> Path:
    """Return the package base hull reference path (reference folder).

    If the ``ARCAS_HULL_REFERENCE`` environment variable is set, use that path first. If a
    Parquet file path is provided, read it in legacy format.
    """

    import os

    configured = os.environ.get("ARCAS_HULL_REFERENCE")
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        Path(__file__).resolve().parents[3]
        / "assets"
        / "databases"
        / "bulk"
        / "hull_reference_lemat"
    )


def hull_system_name(elements: Iterable[str]) -> str:
    """Return a sorted chemical formula name in "Ir-Os-Y" element list format."""

    unique = sorted({str(symbol) for symbol in elements})
    if not unique:
        raise ValueError("a hull system needs at least one element")
    return "-".join(unique)


def subsystem_names(elements: Iterable[str]) -> tuple[str, ...]:
    """Return all subsystem names for the given chemical system.

    Parameters
    ----------
    elements
        Example: ``["Ir", "Os", "Y"]``

    Returns
    -------
    Tuple of sorted partial system names starting from smaller ones, such as ("Ir", "Os", "Y",
    "Ir-Os", "Ir-Y", "Os-Y", "Ir-Os-Y"). The convex hull requires all of these.
    """

    unique = sorted({str(symbol) for symbol in elements})
    if not unique:
        raise ValueError("a hull system needs at least one element")
    names: list[str] = []
    for size in range(1, len(unique) + 1):
        for combination in itertools.combinations(unique, size):
            names.append("-".join(combination))
    return tuple(names)


@dataclass(frozen=True, slots=True)
class HullReferenceEntry:
    """A reference slab that forms the hull."""

    entry_id: str
    composition: str
    elements: tuple[str, ...]
    energy_per_atom_eV: float
    e_above_hull_eVA: float | None


def _read_parquet_entries(path: Path) -> Iterator[tuple[str, HullReferenceEntry]]:
    """Yield each ``(hull_system, entry)`` from the legacy parquet in sequence.

    Rows with null energy are skipped. The thermal list and conversion procedures are identical
    to the previous CSV-supported code.
    """

    table = pq.read_table(path, columns=list(PARQUET_COLUMNS))
    for row in table.to_pylist():
        energy = row["energy_per_atom_eV"]
        if energy is None:
            continue
        entry = HullReferenceEntry(
            entry_id=str(row["immutable_id"]),
            composition=str(row["composition"]),
            elements=tuple(str(symbol) for symbol in row["elements"]),
            energy_per_atom_eV=float(energy),
            e_above_hull_eVA=(
                None
                if row["e_above_hull_eVA"] is None
                else float(row["e_above_hull_eVA"])
            ),
        )
        yield str(row["hull_system"]), entry


def _single_distinct_value(column: pa.ChunkedArray, name: str) -> object:
    """Return the value of the energy and verify whether it corresponds to a single type; otherwise
    raise a ValueError.
    """

    distinct = pc.unique(column).to_pylist()
    if len(distinct) != 1:
        raise ValueError(
            f"hull reference column {name!r} must hold a single value, found {distinct!r}"
        )
    return distinct[0]


def _read_csv_entries(directory: Path) -> Iterator[tuple[str, HullReferenceEntry]]:
    """Return the tuple ``(hull_system, entry)`` sequentially from ``reference.csv`` in the reference
    folder.

    Checks when reading (storage does not assess the physical plausibility of values):

    - ``functional`` is one type; the actual file is a string containing quotes (e.g.,
      ``"pbe"``), so the value itself is not used, only the type is considered. Which functional
      is appropriate is determined by the workflow (``HULL_REFERENCE_FUNCTIONAL``).
    - compatibility is all true. pyarrow treats it the same whether read as bool or string.
    """

    csv_path = directory / REFERENCE_CSV_NAME
    table = pyarrow.csv.read_csv(
        csv_path,
        convert_options=pyarrow.csv.ConvertOptions(include_columns=list(CSV_COLUMNS)),
    )
    _single_distinct_value(table["functional"], "functional")
    compatibility = _single_distinct_value(table["compatibility"], "compatibility")
    if compatibility is not True and str(compatibility).strip().lower() != "true":
        raise ValueError(
            f"hull reference {csv_path} contains rows with compatibility={compatibility!r}"
        )
    for row in table.select(["id", "formula", "system", "epa"]).to_pylist():
        system = str(row["system"])
        entry = HullReferenceEntry(
            entry_id=str(row["id"]),
            composition=str(row["formula"]),
            elements=tuple(system.split("-")),
            energy_per_atom_eV=float(row["epa"]),
            e_above_hull_eVA=None,
        )
        yield system, entry


def _provenance_reference_id(directory: Path) -> str:
    """Read the ``reference_id`` from ``provenance.json``. If it does not exist, raise an error."""

    provenance_path = directory / PROVENANCE_NAME
    document = json.loads(provenance_path.read_text(encoding="utf-8"))
    reference_id = document.get("reference_id") if isinstance(document, dict) else None
    if not reference_id:
        raise ValueError(f"{provenance_path} has no 'reference_id'")
    return str(reference_id)


class HullReferenceRepository:
    """It reads a hull reference and queries by chemical species.

    Parameters
    ----------
    path
        Path to reference folder (``reference.csv`` + ``provenance.json``) or legacy parquet
        file. If ``None``, uses the package's default path (folder). The format is determined as
        a path: if a folder, treats as CSV; if a ``.parquet`` file, treats as parquet; otherwise
        raises an error.

    Attributes
    ----------
    reference_id
        Identifier to retain in the results. The folder uses the ``reference_id`` from
        ``provenance.json``, while the Parquet file uses the filename.

    Notes
    -----
    Created once at startup to reuse, not recreated for each calculation due to memory footprint
    of millions of rows.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_hull_reference_path()
        if self.path.is_dir():
            for name in (REFERENCE_CSV_NAME, PROVENANCE_NAME):
                if not (self.path / name).is_file():
                    raise FileNotFoundError(
                        f"hull reference directory {self.path} has no {name}"
                    )
            self.reference_id = _provenance_reference_id(self.path)
            rows = _read_csv_entries(self.path)
        elif self.path.is_file():
            if self.path.suffix != ".parquet":
                raise ValueError(
                    "hull reference must be a parquet file or a directory with "
                    f"{REFERENCE_CSV_NAME} and {PROVENANCE_NAME}: {self.path}"
                )
            self.reference_id = self.path.name
            rows = _read_parquet_entries(self.path)
        else:
            raise FileNotFoundError(
                f"hull reference dataset was not found: {self.path}. "
                "Set ARCAS_HULL_REFERENCE or place the file under assets/."
            )
        index: dict[str, list[HullReferenceEntry]] = collections.defaultdict(list)
        by_id: dict[str, HullReferenceEntry] = {}
        for hull_system, entry in rows:
            index[hull_system].append(entry)
            by_id[entry.entry_id] = entry
        self._index: Mapping[str, tuple[HullReferenceEntry, ...]] = {
            name: tuple(items) for name, items in index.items()
        }
        self._by_id = by_id

    def __len__(self) -> int:
        return len(self._by_id)

    @property
    def hull_systems(self) -> int:
        """Return the number of distinct chemical formulas indexed."""

        return len(self._index)

    def get(self, entry_id: str) -> HullReferenceEntry | None:
        """Return the reference bulk configuration for the given bulk_id. If not found, return None."""

        return self._by_id.get(str(entry_id))

    def entries_for_elements(
        self,
        elements: Sequence[str],
    ) -> tuple[HullReferenceEntry, ...]:
        """Return all possible subsystem configurations required to construct the hull of the given
        chemical system.

        Parameters
        ----------
        elements
            Example: ``["Ir", "Os", "Y"]``

        Returns
        -------
        A tuple of :class:`HullReferenceEntry` entries sorted lexicographically. Sorting ensures
        the same hull is generated for the same input.
        """

        collected: list[HullReferenceEntry] = []
        for name in subsystem_names(elements):
            collected.extend(self._index.get(name, ()))
        return tuple(sorted(collected, key=lambda item: item.entry_id))

    def missing_elemental_references(
        self,
        elements: Sequence[str],
    ) -> tuple[str, ...]:
        """Return the element that has no differing elements with respect to the single element.

        The convex hull is defined only when each element has a unique monoelement. If a
        non-empty result is obtained, the EAH for that chemical system cannot be calculated.
        """

        return tuple(
            symbol
            for symbol in sorted({str(value) for value in elements})
            if not self._index.get(symbol)
        )
