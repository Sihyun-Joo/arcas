from __future__ import annotations

import math

import pytest

from arcas.storage import LEGACY_MIXED_PBC, PropertyRepository


def _surface_energy_row(surface_id: str, t_idx: int, gamma: float) -> dict:
    return {
        "surface_id": surface_id,
        "bulk_id": "mp-1",
        "miller": "(1,1,1)",
        "t_idx": t_idx,
        "shift": 0.0,
        "E_bulk_per_atom_eV": -3.5,
        "E_slab_eV": -100.0,
        "slab_natoms": 32,
        "area_A2": 25.0,
        "gamma": gamma,
        "method_id": "oc20",
        "protocol_id": "static-v1",
        "bulk_run_id": "r-bulk",
        "slab_run_id": f"r-{surface_id}",
    }


@pytest.fixture
def repository(tmp_path) -> PropertyRepository:
    repo = PropertyRepository(tmp_path / "properties", create=True)
    repo.write_stage(
        "surface_energy",
        "p0001",
        [
            _surface_energy_row("mp-1_h1k1l1_t1", 1, 3.84),
            _surface_energy_row("mp-1_h1k1l1_t3", 3, 4.16),
        ],
    )
    return repo


def test_part_metadata_is_not_misrepresented_as_merged_stage_metadata(tmp_path) -> None:
    """다른 실행을 합친 표에 한 part의 설정을 전체 설정처럼 붙이지 않는다."""

    import pyarrow.parquet as pq

    repository = PropertyRepository(tmp_path / "properties", create=True)
    for index, setting in enumerate((b"first-settings", b"second-settings"), start=1):
        path = repository.write_stage(
            "surface_energy",
            f"p{index:04d}",
            [_surface_energy_row(f"mp-1_h1k1l1_t{index}", index, 4.2)],
            metadata={b"test_run_settings": setting},
        )
        assert pq.read_schema(path).metadata[b"test_run_settings"] == setting
    assert repository.read_stage("surface_energy").schema.metadata is None


def test_missing_stage_columns_become_null_until_filled(repository) -> None:
    """뒤 stage가 없으면 join miss로 자동 null이 되고, 채우면 그대로 나타난다."""

    table = repository.build_stability_table()
    assert table.column("gamma_min_in_miller").to_pylist() == [None, None]
    assert table.column("wulff_ok").to_pylist() == [None, None]
    assert repository.missing_stages() == {
        "surface_ranking": 2,
        "bulk_stability": 1,
        "bulk_wulff": 1,
    }

    repository.write_stage(
        "surface_ranking",
        "p0001",
        [
            {
                "surface_id": "mp-1_h1k1l1_t1",
                "bulk_id": "mp-1",
                "miller": "(1,1,1)",
                "gamma_min_in_miller": 3.84,
                "is_best_termination": True,
            },
            {
                "surface_id": "mp-1_h1k1l1_t3",
                "bulk_id": "mp-1",
                "miller": "(1,1,1)",
                "gamma_min_in_miller": 3.84,
                "is_best_termination": False,
            },
        ],
    )

    table = repository.build_stability_table()
    assert table.column("gamma_min_in_miller").to_pylist() == [3.84, 3.84]
    assert table.column("is_best_termination").to_pylist() == [True, False]

    # gah_termination 은 L4 만으로 계산되므로 Wulff 가 없어도 채워진다.
    termination = table.column("gah_termination").to_pylist()
    assert termination[0] == pytest.approx(0.0)
    assert termination[1] == pytest.approx(0.32)

    # gah_miller 와 그 합은 Wulff 가 있어야 정해진다. 아직 없으므로 NaN 이다.
    assert math.isnan(table.column("gah_miller").to_pylist()[0])
    assert math.isnan(table.column("gamma_above_hull").to_pylist()[0])
    assert table.column("is_surface_on_wulff").to_pylist() == [None, None]
    assert repository.missing_stages() == {"bulk_stability": 1, "bulk_wulff": 1}


def _ranking_rows(gamma_min: float = 3.84) -> list[dict]:
    return [
        {
            "surface_id": "mp-1_h1k1l1_t1",
            "bulk_id": "mp-1",
            "miller": "(1,1,1)",
            "gamma_min_in_miller": gamma_min,
            "is_best_termination": True,
        },
        {
            "surface_id": "mp-1_h1k1l1_t3",
            "bulk_id": "mp-1",
            "miller": "(1,1,1)",
            "gamma_min_in_miller": gamma_min,
            "is_best_termination": False,
        },
    ]


def _wulff_row(*, on_wulff: bool, neighbors: float) -> dict:
    """(1,1,1) 하나만 가진 최소 bulk_wulff row 를 만든다."""

    group = "stable" if on_wulff else "unstable"
    row = {
        "bulk_id": "mp-1",
        "spacegroup": 225,
        "wulff_ok": True,
        "fail_reason": None,
        "is_negative_gamma_in_bulk": False,
        "n_millers": 1,
        "n_millers_invalid": 0,
        "n_stable": 1 if on_wulff else 0,
        "gamma_min": 3.84,
        f"{group}_miller": ["(1,1,1)"],
        f"{group}_gamma": [3.84],
        f"{group}_gamma_hull": [3.84 if on_wulff else neighbors],
    }
    if on_wulff:
        row["stable_area"] = [1.0]
        row["stable_gamma_hull_neighbors"] = [neighbors]
    return row


def test_hull_distance_splits_into_termination_and_miller_terms(repository) -> None:
    """gah 두 항이 각자 맡은 손해만 담고, 합이 legacy gamma_above_hull 과 같아야 한다."""

    repository.write_stage("surface_ranking", "p0001", _ranking_rows())
    # 이웃 hull 4.0 > gamma_min 3.84 → 이 Miller 는 Wulff 위 → miller 항 0
    repository.write_stage(
        "bulk_wulff", "p0001", [_wulff_row(on_wulff=True, neighbors=4.0)]
    )

    table = repository.build_stability_table()
    rows = {row["surface_id"]: row for row in table.to_pylist()}

    best = rows["mp-1_h1k1l1_t1"]
    assert best["gah_termination"] == pytest.approx(0.0)
    assert best["gah_miller"] == pytest.approx(0.0)
    assert best["gamma_above_hull"] == pytest.approx(0.0)
    assert best["is_surface_on_wulff"] is True
    assert best["is_miller_on_wulff"] is True

    worse = rows["mp-1_h1k1l1_t3"]
    assert worse["gah_termination"] == pytest.approx(0.32)
    assert worse["gah_miller"] == pytest.approx(0.0)
    assert worse["gamma_above_hull"] == pytest.approx(0.32)
    assert worse["is_surface_on_wulff"] is False


def test_miller_term_measures_how_far_the_facet_is_from_appearing(repository) -> None:
    """Wulff 에 없는 Miller 는 그 차이가 그대로 gah_miller 가 된다."""

    repository.write_stage("surface_ranking", "p0001", _ranking_rows())
    # 이웃 hull 3.5 < gamma_min 3.84 → 이 Miller 는 나타나지 않음 → 0.34 만큼 부족
    repository.write_stage(
        "bulk_wulff", "p0001", [_wulff_row(on_wulff=False, neighbors=3.5)]
    )

    rows = {
        row["surface_id"]: row
        for row in repository.build_stability_table().to_pylist()
    }
    best = rows["mp-1_h1k1l1_t1"]
    assert best["is_miller_on_wulff"] is False
    assert best["gah_termination"] == pytest.approx(0.0)
    assert best["gah_miller"] == pytest.approx(0.34)
    assert best["gamma_above_hull"] == pytest.approx(0.34)
    assert best["is_surface_on_wulff"] is False
    # 나타나지 않는 Miller 는 이웃을 빼도 다면체가 같으므로 전체 hull 을 그대로 쓴다.
    assert best["gamma_hull_in_miller"] == pytest.approx(3.5)


def test_failed_wulff_fills_l4_columns_and_nulls_the_l5_ones(repository) -> None:
    """Wulff 가 없으면 L5 파생은 null 이고 L4 파생과 실패 이유는 채워져야 한다."""

    repository.write_stage("surface_ranking", "p0001", _ranking_rows())
    repository.write_stage(
        "bulk_wulff",
        "p0001",
        [
            {
                "bulk_id": "mp-1",
                "spacegroup": 225,
                "wulff_ok": False,
                "fail_reason": "negative_gamma",
                "is_negative_gamma_in_bulk": True,
                "n_millers": 1,
                "n_millers_invalid": 0,
                "n_stable": 0,
                "gamma_min": -0.2,
                "stable_miller": [],
                "unstable_miller": [],
            }
        ],
    )

    row = {
        item["surface_id"]: item
        for item in repository.build_stability_table().to_pylist()
    }["mp-1_h1k1l1_t3"]

    # 관측 사실과 L4 파생은 남는다.
    assert row["wulff_ok"] is False
    assert row["fail_reason"] == "negative_gamma"
    assert row["is_negative_gamma_in_bulk"] is True
    assert row["gah_termination"] == pytest.approx(0.32)

    # L5 파생은 판단할 수 없으므로 비운다. False 로 채우면 "Wulff 에 없다" 와
    # "Wulff 자체가 없다" 가 섞인다.
    assert row["is_miller_on_wulff"] is None
    assert row["is_surface_on_wulff"] is None
    assert row["gamma_hull_in_miller"] is None
    assert math.isnan(row["gah_miller"])
    assert math.isnan(row["gamma_above_hull"])


def test_missing_gamma_reports_uncalculated_surfaces(repository) -> None:
    """Wulff가 계산하러 가는 대신 무엇이 부족한지 보고할 수 있어야 한다."""

    assert repository.missing_gamma(["mp-1_h1k1l1_t1"]) == ()
    assert repository.missing_gamma(
        ["mp-1_h1k1l1_t1", "mp-1_h1k1l1_t9"]
    ) == ("mp-1_h1k1l1_t9",)


def test_parts_are_append_only(repository) -> None:
    """같은 part 이름을 다시 쓰면 덮어쓰지 않고 오류를 낸다."""

    with pytest.raises(FileExistsError):
        repository.write_stage(
            "surface_energy",
            "p0001",
            [_surface_energy_row("mp-1_h1k1l1_t5", 5, 4.0)],
        )


def test_duplicate_keys_in_one_part_are_rejected(repository) -> None:
    with pytest.raises(ValueError, match="duplicate surface_id"):
        repository.write_stage(
            "surface_energy",
            "p0002",
            [
                _surface_energy_row("mp-1_h1k1l1_t7", 7, 4.0),
                _surface_energy_row("mp-1_h1k1l1_t7", 7, 4.1),
            ],
        )


def test_adsorption_long_rows_convert_to_legacy_wide_columns(repository) -> None:
    """저장은 long, 조회는 legacy property_adsorption 형태 wide여야 한다."""

    rows = []
    for index, (label, source, config_index, code, energy) in enumerate(
        [
            ("H", "heuristic", 0, 0, -1.5),
            ("H", "random", 1, 0, -2.5),
            ("H", "random", 2, 2, -3.5),
            ("O", "heuristic", 0, 0, -0.9),
        ]
    ):
        rows.append(
            {
                "surface_id": "mp-1_h1k1l1_t1",
                "bulk_id": "mp-1",
                "miller": "(1,1,1)",
                "adsorbate_id": label,
                "adsorbate_smiles": f"*{label}",
                "configuration_id": f"cfg-{index}",
                "source": source,
                "config_index": config_index,
                "E_adslab_eV": -100.0 + energy,
                "E_slab_eV": -100.0,
                "E_adsorbate_ref_eV": 0.0,
                "E_ads_eV": energy,
                "converged": True,
                "primary_anomaly_code": code,
                "detected_anomaly_codes": [code] if code else [],
                "is_best": index == 1,
                "soap_fallback_without_dedup": False,
                "method_id": "oc20-d3",
                "protocol_id": "adsfree-v1",
                "run_id": f"run-{index}",
                "adsorbate_reference_set_id": "rpbe_d3bj_rhe_refs_v1",
                "pbc_convention": LEGACY_MIXED_PBC,
            }
        )
    repository.write_stage("adsorption", "a0001", rows)

    wide = repository.build_adsorption_table(["H", "O", "OH"]).to_pylist()[0]
    assert wide["E_ads_best_H"] == pytest.approx(-2.5)
    assert wide["E_ads_H"] == [-1.5, -2.5, -3.5]
    assert wide["anomaly_H"] == [0, 0, 2]
    assert wide["n_valid_H"] == pytest.approx(2.0)
    assert wide["is_best_H"] == [False, True, False]
    assert wide["source_H"] == ["heuristic", "random", "random"]
    # anomaly만 있는 흡착종과 아예 없는 흡착종은 best가 NaN이어야 한다.
    assert math.isnan(wide["E_ads_best_O"])
    assert math.isnan(wide["E_ads_best_OH"])
    assert wide["E_ads_OH"] == []


def test_unknown_stage_and_column_are_rejected(repository) -> None:
    with pytest.raises(ValueError, match="unknown property stage"):
        repository.write_stage("not_a_stage", "x", [{"surface_id": "a"}])
    with pytest.raises(ValueError, match="unknown surface_energy columns"):
        row = _surface_energy_row("mp-1_h1k1l1_t9", 9, 4.0)
        row["typo_column"] = 1.0
        repository.write_stage("surface_energy", "p0003", [row])
