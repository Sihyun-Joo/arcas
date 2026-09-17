"""계산에서 유도한 물성(property)을 단계별로 저장하고 합쳐서 조회한다.

왜 stage를 나누는가
------------------
legacy ``property_stability.parquet``의 컬럼은 한 번에 채울 수 없다. 다음처럼 **의존 사슬**이
있고, 뒤 단계는 앞 단계 여러 건을 모아야만 계산된다.

```text
L0  구조만 있으면 채워짐        surface_id, bulk_id, miller, area_A2
L1  bulk single-point 1회       E_bulk_per_atom_eV
L2  slab single-point (면마다)  E_slab_eV
L3  L1+L2 산술                  gamma = (E_slab - N*E_bulk_per_atom) / (2*area)
L4  같은 (bulk, miller) 집계    gamma_min_in_miller, is_best_termination
L5  같은 bulk 전체 Wulff        wulff_ok, gamma_hull, is_miller_on_wulff, ...
```

한 개의 wide 테이블을 계속 덮어쓰면 260만 행을 여러 shard가 동시에 갱신할 때 lost update가
난다. 그래서 **stage마다 독립된 append-only dataset**에 쓰고, 조회할 때 join으로 합친다.
아직 계산하지 않은 stage의 컬럼은 join miss가 되어 자동으로 ``NaN``/``null``이 된다.
빠진 stage만 나중에 다시 실행하면 그 컬럼이 채워지며, 이미 계산한 것은 재계산하지 않는다.

```text
<property_root>/
├── surface_energy/    part-*.parquet   L1~L3   key = surface_id     (legacy gamma_all 대응)
├── surface_ranking/   part-*.parquet   L4      key = surface_id
├── bulk_stability/    part-*.parquet   독립    key = bulk_id        (legacy eah_eV_atom 대응)
├── bulk_wulff/        part-*.parquet   L5      key = bulk_id        (legacy bulk_wulff 대응)
└── adsorption/        part-*.parquet   독립    key = configuration_id  ← long 형식
```

``bulk_stability``와 ``adsorption``은 surface 사슬과 **독립**이다. 앞 단계를 기다리지 않고
따로 채울 수 있다.

adsorption만 long인 이유
-----------------------
legacy ``property_adsorption.parquet``은 흡착종 4종 × 7필드 = 28컬럼이라 흡착종이 하나 늘 때마다
컬럼이 7개 늘어난다. 따라서 저장은 한 행 = 한 configuration인 long으로 하고, legacy 형태가
필요할 때 :meth:`PropertyRepository.build_adsorption_table`로 wide 변환한다. 나머지 세 stage는
컬럼이 고정이라 좁은 wide가 자연스럽다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from arcas.storage.parquet_parts import part_paths, read_dataset, write_part

if TYPE_CHECKING:  # 조회 시점에만 필요한 설정 타입. 실행 중 import 순환을 만들지 않는다.
    from arcas.properties import PropertyConfig

PROPERTY_SCHEMA_VERSION = 2

#: stage 이름 → 하위 디렉터리 이름. 조회/집계에서 이 순서를 그대로 쓴다.
STAGE_NAMES = (
    "surface_energy",
    "surface_ranking",
    "bulk_stability",
    "bulk_wulff",
    "adsorption",
)

#: 흡착 configuration의 PBC 계약. legacy는 clean slab TTT / adslab TTF를 섞어 썼고,
#: ARCAS도 기존 DB 재현을 위해 그대로 유지한다(2026-08-06 결정). paired audit에서 이
#: 혼합 계약의 E_ads 편향은 32개 구조 평균 약 0.049 eV였다.
LEGACY_MIXED_PBC = "legacy_mixed_ttf_adslab_ttt_slab"


def _surface_energy_schema() -> pa.Schema:
    """한 surface의 γ와 그 재료가 된 두 energy를 담는 schema(L1~L3)."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("t_idx", pa.int32()),
            ("shift", pa.float64()),
            ("E_bulk_per_atom_eV", pa.float64()),
            ("E_slab_eV", pa.float64()),
            ("slab_natoms", pa.int32()),
            ("area_A2", pa.float64()),
            ("gamma", pa.float64()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("bulk_run_id", pa.string()),
            ("slab_run_id", pa.string()),
        ]
    )


def _surface_ranking_schema() -> pa.Schema:
    """같은 (bulk, miller) 안에서의 termination 순위를 담는 schema(L4)."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("gamma_min_in_miller", pa.float64()),
            ("is_best_termination", pa.bool_()),
        ]
    )


def _bulk_stability_schema() -> pa.Schema:
    """Bulk 하나의 convex hull 대비 안정성을 담는 schema.

    surface 사슬(L1~L5)과 **독립**이다. bulk 구조만 있으면 계산할 수 있고, legacy
    ``property_stability.parquet``의 ``eah_eV_atom`` 컬럼에 대응한다.
    """

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("bulk_id", pa.string()),
            ("composition", pa.string()),
            ("natoms", pa.int32()),
            ("E_total_eV", pa.float64()),
            ("E_per_atom_eV", pa.float64()),
            ("hull_energy_per_atom_eV", pa.float64()),
            ("eah_eV_atom", pa.float64()),
            # 기존 reference hull과의 signed 차이. 음수이면 새 안정상 후보이다.
            ("reference_hull_delta_eV_atom", pa.float64()),
            ("is_new_stable_phase", pa.bool_()),
            ("is_stable", pa.bool_()),
            ("is_metastable", pa.bool_()),
            ("n_reference_entries", pa.int32()),
            ("hull_reference_id", pa.string()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("run_id", pa.string()),
            # 참조표에 같은 bulk_id 가 있으면 그 DFT 값을 함께 남겨 비교할 수 있게 한다.
            ("reference_eah_eV_atom", pa.float64()),
        ]
    )


def _bulk_wulff_schema() -> pa.Schema:
    """Bulk 하나의 Wulff scalar와 stable/unstable raw column을 담는 schema(L5).

    컬럼 이름과 형식은 legacy ``bulk_wulff.parquet``을 그대로 따른다.
    """

    string_list = pa.list_(pa.string())
    float_list = pa.list_(pa.float64())
    # 한 Miller가 동률 termination을 여러 개 가질 수 있으므로 legacy와 같이 중첩 list다.
    nested_int_list = pa.list_(pa.list_(pa.int64()))
    nested_float_list = pa.list_(pa.list_(pa.float64()))
    nested_string_list = pa.list_(pa.list_(pa.string()))
    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("bulk_id", pa.string()),
            ("spacegroup", pa.int64()),
            ("wulff_ok", pa.bool_()),
            ("fail_reason", pa.string()),
            # γ<0 인 면이 하나라도 있었는지. 관측 사실만 담고 원인은 판단하지 않는다.
            ("is_negative_gamma_in_bulk", pa.bool_()),
            ("n_millers", pa.int64()),
            ("n_millers_invalid", pa.int64()),
            ("n_stable", pa.int64()),
            ("gamma_min", pa.float64()),
            ("gamma_cutoff", pa.float64()),
            ("weighted_gamma", pa.float64()),
            ("wulff_volume", pa.float64()),
            ("wulff_surface_area", pa.float64()),
            ("effective_radius", pa.float64()),
            ("shape_factor", pa.float64()),
            ("anisotropy", pa.float64()),
            ("wulff_metastable_volume_ratio", pa.float64()),
            ("stable_miller", string_list),
            ("stable_gamma", float_list),
            ("stable_gamma_hull", float_list),
            ("stable_gamma_hull_neighbors", float_list),
            ("stable_area", float_list),
            ("stable_term_idx", nested_int_list),
            ("stable_shift", nested_float_list),
            ("stable_surface_id", nested_string_list),
            ("unstable_miller", string_list),
            ("unstable_gamma", float_list),
            ("unstable_gamma_hull", float_list),
            # 값은 ``unstable_gamma_hull`` 과 같다 (안 나타나는 면은 빼도 다면체가 안 변한다).
            # 항등식이지만 열을 비워 두면 stage 를 직접 읽는 쪽이 그 사실을 알아야 하므로
            # 채운다. legacy v5 는 30열, 우리는 31열이 된다 (2026-08-10).
            ("unstable_gamma_hull_neighbors", float_list),
            ("unstable_term_idx", nested_int_list),
            ("unstable_shift", nested_float_list),
            ("unstable_surface_id", nested_string_list),
            ("method_id", pa.string()),
        ]
    )


def _adsorption_schema() -> pa.Schema:
    """흡착 configuration 한 건이 한 row인 long schema."""

    return pa.schema(
        [
            ("schema_version", pa.int16()),
            ("surface_id", pa.string()),
            ("bulk_id", pa.string()),
            ("miller", pa.string()),
            ("adsorbate_id", pa.string()),
            ("adsorbate_smiles", pa.string()),
            ("configuration_id", pa.string()),
            ("source", pa.string()),
            ("config_index", pa.int32()),
            ("E_adslab_eV", pa.float64()),
            ("E_slab_eV", pa.float64()),
            ("E_adsorbate_ref_eV", pa.float64()),
            ("E_ads_eV", pa.float64()),
            ("converged", pa.bool_()),
            ("primary_anomaly_code", pa.int16()),
            ("detected_anomaly_codes", pa.list_(pa.int16())),
            ("is_best", pa.bool_()),
            ("soap_fallback_without_dedup", pa.bool_()),
            ("method_id", pa.string()),
            ("protocol_id", pa.string()),
            ("run_id", pa.string()),
            ("adsorbate_reference_set_id", pa.string()),
            # legacy가 clean slab TTT와 adslab TTF를 섞어 쓴 사실을 결과에 남긴다.
            ("pbc_convention", pa.string()),
        ]
    )


_STAGE_SCHEMAS = {
    "surface_energy": _surface_energy_schema,
    "surface_ranking": _surface_ranking_schema,
    "bulk_stability": _bulk_stability_schema,
    "bulk_wulff": _bulk_wulff_schema,
    "adsorption": _adsorption_schema,
}

#: stage별 primary key. ``missing_stages``와 join에서 사용한다.
_STAGE_KEYS = {
    "surface_energy": "surface_id",
    "surface_ranking": "surface_id",
    "bulk_stability": "bulk_id",
    "bulk_wulff": "bulk_id",
    "adsorption": "configuration_id",
}


@dataclass(frozen=True, slots=True)
class StageCoverage:
    """한 stage가 얼마나 채워졌는지 요약한다."""

    stage: str
    n_rows: int
    n_keys: int
    n_parts: int


class PropertyRepository:
    """물성 stage dataset을 쓰고, 합치고, 무엇이 비었는지 알려준다.

    입력값
    ------
    root
        property dataset을 둘 최상위 디렉터리.
    create
        ``True``이면 없는 하위 stage 디렉터리를 만든다. 기본값은 ``False``다.

    주의
    ----
    이 클래스는 계산을 하지 않는다. workflow 계층이 계산한 값을 받아 저장하고, 조회할 때
    stage를 join해서 돌려줄 뿐이다.
    """

    def __init__(self, root: str | Path, *, create: bool = False) -> None:
        self.root = Path(root).expanduser().resolve()
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            for stage in STAGE_NAMES:
                (self.root / stage).mkdir(exist_ok=True)
        if not self.root.is_dir():
            raise FileNotFoundError(f"property root does not exist: {self.root}")

    # ------------------------------------------------------------------ 경로

    def stage_dir(self, stage: str) -> Path:
        """stage 이름에 해당하는 하위 디렉터리 경로를 반환한다."""

        if stage not in _STAGE_SCHEMAS:
            raise ValueError(f"unknown property stage: {stage!r}")
        return self.root / stage

    def stage_parts(self, stage: str) -> tuple[Path, ...]:
        """stage 안의 ``part-*.parquet`` 목록을 반환한다."""

        return part_paths(self.stage_dir(stage))

    # ------------------------------------------------------------------ 쓰기

    def write_stage(
        self,
        stage: str,
        part_name: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        metadata: Mapping[bytes, bytes] | None = None,
    ) -> Path:
        """stage 하나에 새 part를 원자적으로 추가한다.

        입력값
        ------
        stage
            ``surface_energy``/``surface_ranking``/``bulk_wulff``/``adsorption`` 중 하나.
        part_name
            ``part-<이름>.parquet``의 이름 부분. 같은 이름이 있으면 오류를 낸다.
        rows
            해당 stage schema의 컬럼을 가진 dictionary 목록.
        metadata
            workflow가 제공하는 실행 설정 기록. storage는 물리적 의미를 해석하지 않고
            같은 part에 함께 저장하여 데이터와 설정이 따로 commit되는 일을 막습니다.

        반환값
        ------
        기록한 part 파일 경로.
        """

        schema = _STAGE_SCHEMAS[stage]() if stage in _STAGE_SCHEMAS else None
        if schema is None:
            raise ValueError(f"unknown property stage: {stage!r}")
        if not rows:
            raise ValueError(f"cannot write an empty {stage} part")
        directory = self.stage_dir(stage)
        directory.mkdir(parents=True, exist_ok=True)

        prepared = [
            {
                **{name: None for name in schema.names},
                "schema_version": PROPERTY_SCHEMA_VERSION,
                **dict(row),
            }
            for row in rows
        ]
        unexpected = set(prepared[0]) - set(schema.names)
        if unexpected:
            raise ValueError(f"unknown {stage} columns: {sorted(unexpected)}")
        key = _STAGE_KEYS[stage]
        keys = [row[key] for row in prepared]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{stage} part contains duplicate {key} values")

        table = pa.Table.from_pylist(prepared, schema=schema.with_metadata(metadata))
        return write_part(table, directory, part_name)

    # ------------------------------------------------------------------ 읽기

    def read_stage(self, stage: str) -> pa.Table:
        """stage 행을 합쳐 읽는다. 개별 실행 metadata는 각 part에서 조회한다.

        Arrow concat은 첫 part의 metadata를 전체 결과에 붙이므로 이를 제거합니다.
        배율이 다른 part들을 합친 표가 첫 배율로 평가된 것처럼 보이면 안 됩니다.
        """

        schema = _STAGE_SCHEMAS[stage]() if stage in _STAGE_SCHEMAS else None
        if schema is None:
            raise ValueError(f"unknown property stage: {stage!r}")
        return read_dataset(self.stage_dir(stage), schema=schema).replace_schema_metadata(None)

    def coverage(self) -> dict[str, StageCoverage]:
        """stage별 행 수, 고유 key 수, part 수를 요약한다."""

        summary: dict[str, StageCoverage] = {}
        for stage in STAGE_NAMES:
            table = self.read_stage(stage)
            key = _STAGE_KEYS[stage]
            n_keys = (
                len(set(table.column(key).to_pylist())) if table.num_rows else 0
            )
            summary[stage] = StageCoverage(
                stage=stage,
                n_rows=table.num_rows,
                n_keys=n_keys,
                n_parts=len(self.stage_parts(stage)),
            )
        return summary

    def missing_stages(self) -> dict[str, int]:
        """``surface_energy``에는 있는데 뒤 stage에 없는 key 수를 stage별로 센다.

        반환값
        ------
        ``{"surface_ranking": 12034, "bulk_wulff": 340}``처럼 **아직 계산하지 않은 key 수**.
        값이 0인 stage는 넣지 않는다. 여기 나오는 stage만 다시 실행하면 되고, 이미 계산한
        것은 재계산하지 않는다.
        """

        base = self.read_stage("surface_energy")
        if base.num_rows == 0:
            return {}
        surface_ids = set(base.column("surface_id").to_pylist())
        bulk_ids = set(base.column("bulk_id").to_pylist())

        missing: dict[str, int] = {}
        ranking = self.read_stage("surface_ranking")
        done = set(ranking.column("surface_id").to_pylist()) if ranking.num_rows else set()
        if remaining := len(surface_ids - done):
            missing["surface_ranking"] = remaining

        stability = self.read_stage("bulk_stability")
        done = set(stability.column("bulk_id").to_pylist()) if stability.num_rows else set()
        if remaining := len(bulk_ids - done):
            missing["bulk_stability"] = remaining

        wulff = self.read_stage("bulk_wulff")
        done = set(wulff.column("bulk_id").to_pylist()) if wulff.num_rows else set()
        if remaining := len(bulk_ids - done):
            missing["bulk_wulff"] = remaining
        return missing

    def known_surface_ids(self) -> frozenset[str]:
        """γ가 이미 계산된 surface_id 집합을 반환한다."""

        table = self.read_stage("surface_energy")
        if table.num_rows == 0:
            return frozenset()
        return frozenset(table.column("surface_id").to_pylist())

    def missing_gamma(self, surface_ids: Iterable[str]) -> tuple[str, ...]:
        """요청한 surface 중 γ가 아직 없는 것을 정렬해 반환한다.

        Wulff workflow가 "계산하러 가는" 대신 **무엇이 부족한지 보고**하는 데 사용한다.
        """

        known = self.known_surface_ids()
        return tuple(sorted(set(surface_ids) - known))

    # ---------------------------------------------------------------- 합치기

    def _wulff_by_miller_table(self) -> pa.Table:
        """``bulk_wulff``의 Miller list 컬럼을 (bulk_id, miller) 한 줄씩으로 편다.

        기능
        ----
        ``bulk_wulff``는 Bulk 하나가 한 행이고 Miller 목록을 list 컬럼으로 갖는다.
        ``surface_energy``는 surface 하나가 한 행이므로, join하려면 Miller 단위로 펴야 한다.
        펴는 규칙 자체는 :func:`arcas.properties.flatten_by_miller`에만 있고 여기서는 그
        결과를 표로 옮기기만 한다.

        ``wulff_ok=False``인 Bulk는 Miller 목록이 비어 있어 아무 행도 만들지 않는다. 그러면
        left join에서 자연스럽게 ``null``이 되어, "Wulff를 만들었지만 이 면은 없었다"와
        "Wulff 자체가 없다"가 섞이지 않는다.
        """

        from arcas.properties import flatten_by_miller

        table = self.read_stage("bulk_wulff")
        bulk_ids: list[str] = []
        millers: list[str] = []
        on_wulff: list[bool] = []
        hulls: list[float] = []
        neighbors: list[float | None] = []
        areas: list[float] = []
        for row in table.to_pylist():
            for miller, values in flatten_by_miller(row).items():
                bulk_ids.append(str(row["bulk_id"]))
                millers.append(miller)
                on_wulff.append(bool(values["is_miller_on_wulff"]))
                hulls.append(values["gamma_hull_in_miller"])
                neighbors.append(values["gamma_hull_neighbors_in_miller"])
                areas.append(values["wulff_area_ratio_in_miller"])
        return pa.table(
            {
                "bulk_id": pa.array(bulk_ids, type=pa.string()),
                "miller": pa.array(millers, type=pa.string()),
                "is_miller_on_wulff": pa.array(on_wulff, type=pa.bool_()),
                "gamma_hull_in_miller": pa.array(hulls, type=pa.float64()),
                "gamma_hull_neighbors_in_miller": pa.array(
                    neighbors, type=pa.float64()
                ),
                "wulff_area_ratio_in_miller": pa.array(areas, type=pa.float64()),
            }
        )

    def build_stability_table(
        self,
        *,
        property_config: "PropertyConfig | None" = None,
    ) -> pa.Table:
        """네 stage를 left join해 legacy ``property_stability`` 형태로 합친다.

        입력값
        ------
        property_config
            ``is_surface_on_wulff`` 판정에 쓸 허용오차를 읽을 설정. ``None``이면 기본 YAML.

        기능
        ----
        기준은 ``surface_energy``이며, 아직 계산하지 않은 stage의 컬럼은 join miss가 되어
        ``null``(부동소수는 조회 측에서 ``NaN``으로 읽힘)로 남는다. 별도의 채우기 로직이
        필요 없다는 것이 stage 분리 저장의 이점이다.

        ``eah_eV_atom``은 ``bulk_stability`` stage에서 온다. 이 stage는
        :func:`arcas.workflows.energy_above_hull_run.run_energy_above_hull`이 채운다.

        hull 거리 세 컬럼
        ----------------
        ```text
        gah_termination   같은 Miller 안에서 최선 termination 보다 얼마나 손해인가   ≥ 0
        gah_miller        이 Miller 가 Wulff 에 나타나려면 γ 가 얼마나 더 내려가야 하나  ≥ 0
        gamma_above_hull  둘의 합. 0 이면 Wulff 위의 최선 termination.
        ```

        세 값은 **허용오차 없이 원값 그대로** 저장한다. 허용오차는 ``is_surface_on_wulff``를
        판정할 때만 쓰므로, 나중에 기준을 바꿔도 원본을 다시 계산할 필요가 없다.

        ``gah_termination``은 Wulff 없이 계산되므로 ``wulff_ok=False``인 Bulk에서도 채워진다.
        나머지 두 값과 Wulff 파생 컬럼은 ``null``이 된다.

        계층
        ----
        이 메서드는 물리 정의를 직접 쓰지 않는다. 세 값의 정의는
        :func:`arcas.properties.surface_hull_distances`에만 있고 여기서는 호출만 한다.
        """

        import numpy as np

        from arcas.properties import (
            PropertyConfig,
            is_surface_on_wulff,
            surface_hull_distances,
        )

        base = self.read_stage("surface_energy")
        if base.num_rows == 0:
            return base

        ranking = self.read_stage("surface_ranking").drop_columns(
            ["schema_version", "bulk_id", "miller"]
        )
        joined = base.join(ranking, keys="surface_id", join_type="left outer")

        stability = self.read_stage("bulk_stability").select(
            ["bulk_id", "eah_eV_atom", "is_stable", "is_metastable"]
        )
        joined = joined.join(stability, keys="bulk_id", join_type="left outer")

        wulff = self.read_stage("bulk_wulff").select(
            [
                "bulk_id",
                "wulff_ok",
                "fail_reason",
                "is_negative_gamma_in_bulk",
                "gamma_min",
                "gamma_cutoff",
                "weighted_gamma",
            ]
        )
        joined = joined.join(wulff, keys="bulk_id", join_type="left outer")
        joined = joined.join(
            self._wulff_by_miller_table(),
            keys=["bulk_id", "miller"],
            join_type="left outer",
        )

        gamma = joined.column("gamma").to_numpy(zero_copy_only=False).astype(float)
        gamma_min = (
            joined.column("gamma_min_in_miller")
            .to_numpy(zero_copy_only=False)
            .astype(float)
        )
        neighbors = (
            joined.column("gamma_hull_neighbors_in_miller")
            .to_numpy(zero_copy_only=False)
            .astype(float)
        )
        termination, miller_term, above_hull = surface_hull_distances(
            gamma=gamma,
            gamma_min_in_miller=gamma_min,
            gamma_hull_neighbors=neighbors,
        )
        tolerance = (
            property_config or PropertyConfig.from_yaml()
        ).wulff.on_wulff_tolerance_J_m2
        joined = joined.append_column(
            "gah_termination", pa.array(termination, type=pa.float64())
        )
        joined = joined.append_column(
            "gah_miller", pa.array(miller_term, type=pa.float64())
        )
        joined = joined.append_column(
            "gamma_above_hull", pa.array(above_hull, type=pa.float64())
        )
        joined = joined.append_column(
            "is_surface_on_wulff",
            pa.array(
                is_surface_on_wulff(above_hull, tolerance=tolerance),
                type=pa.bool_(),
            ),
        )
        return joined.sort_by([("bulk_id", "ascending"), ("surface_id", "ascending")])

    def build_adsorption_table(
        self,
        adsorbates: Sequence[str] | None = None,
    ) -> pa.Table:
        """long adsorption dataset을 legacy ``property_adsorption`` wide 형태로 바꾼다.

        입력값
        ------
        adsorbates
            컬럼으로 펼칠 흡착종 이름 순서. ``None``이면 저장된 ``adsorbate_id``를
            사전순으로 사용한다.

        반환값
        ------
        surface 하나가 한 row이고, 흡착종마다
        ``E_ads_best_<X>``, ``E_ads_<X>``, ``converged_<X>``, ``anomaly_<X>``,
        ``n_valid_<X>``, ``is_best_<X>``, ``source_<X>`` 7개 컬럼을 가진 Table.

        주의
        ----
        저장 형식은 long이고 이 함수는 조회 편의를 위한 변환이다. 흡착종이 늘어도 저장
        schema는 바뀌지 않는다.
        """

        table = self.read_stage("adsorption")
        if table.num_rows == 0:
            return table

        rows = table.to_pylist()
        labels = (
            tuple(adsorbates)
            if adsorbates is not None
            else tuple(sorted({str(row["adsorbate_id"]) for row in rows}))
        )

        surfaces: dict[str, dict[str, Any]] = {}
        for row in rows:
            surface_id = str(row["surface_id"])
            record = surfaces.setdefault(
                surface_id,
                {
                    "surface_id": surface_id,
                    "bulk_id": row["bulk_id"],
                    "miller": row["miller"],
                },
            )
            label = str(row["adsorbate_id"])
            if label not in labels:
                continue
            record.setdefault(f"_rows_{label}", []).append(row)

        output: list[dict[str, Any]] = []
        for surface_id in sorted(surfaces):
            record = surfaces[surface_id]
            flat: dict[str, Any] = {
                "surface_id": record["surface_id"],
                "bulk_id": record["bulk_id"],
                "miller": record["miller"],
            }
            for label in labels:
                group = sorted(
                    record.get(f"_rows_{label}", []),
                    key=lambda item: (str(item["source"]), int(item["config_index"])),
                )
                energies = [float(item["E_ads_eV"]) for item in group]
                anomalies = [int(item["primary_anomaly_code"]) for item in group]
                best = [item for item in group if bool(item["is_best"])]
                flat[f"E_ads_best_{label}"] = (
                    float(best[0]["E_ads_eV"]) if best else math.nan
                )
                flat[f"E_ads_{label}"] = energies
                flat[f"converged_{label}"] = [
                    int(bool(item["converged"])) for item in group
                ]
                flat[f"anomaly_{label}"] = anomalies
                flat[f"n_valid_{label}"] = float(
                    sum(1 for code in anomalies if code == 0)
                )
                flat[f"is_best_{label}"] = [bool(item["is_best"]) for item in group]
                flat[f"source_{label}"] = [str(item["source"]) for item in group]
            output.append(flat)
        return pa.Table.from_pylist(output)

    # ------------------------------------------------------------ legacy 내보내기

    def export_gamma_all(self, path: str | Path) -> Path:
        """``surface_energy`` stage를 legacy ``gamma_all.parquet``처럼 내보낸다."""

        table = self.read_stage("surface_energy")
        return self._write_export(table, path)

    def export_bulk_wulff(self, path: str | Path) -> Path:
        """``bulk_wulff`` stage를 legacy ``bulk_wulff.parquet``처럼 내보낸다."""

        return self._write_export(self.read_stage("bulk_wulff"), path)

    def export_stability(self, path: str | Path) -> Path:
        """합친 stability 테이블을 legacy ``property_stability.parquet``처럼 내보낸다."""

        return self._write_export(self.build_stability_table(), path)

    def export_adsorption(
        self,
        path: str | Path,
        adsorbates: Sequence[str] | None = None,
    ) -> Path:
        """wide 변환 결과를 legacy ``property_adsorption.parquet``처럼 내보낸다."""

        return self._write_export(self.build_adsorption_table(adsorbates), path)

    @staticmethod
    def _write_export(table: pa.Table, path: str | Path) -> Path:
        """조회용 단일 파일을 원자적으로 기록한다. dataset part와 달리 덮어쓸 수 있다."""

        import pyarrow.parquet as pq

        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        pq.write_table(table, temporary, compression="snappy")
        temporary.replace(target)
        return target
