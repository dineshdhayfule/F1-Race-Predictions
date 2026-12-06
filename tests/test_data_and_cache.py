"""Tests for data loading, caching, grid retrieval, roster resolution, and cleanup isolation."""

import json

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.data_loader import DataLoader, is_historical_sprint_round
from apexgrid.data.data_manager import DataManager
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.grid_retriever import StartingGridRetriever
from apexgrid.data.roster_resolver import RosterResolver
from apexgrid.data.session_validation import validate_session_dataframe
from apexgrid.utils import json_cache
from apexgrid.utils.season_utils import get_active_season


def test_safe_read_csv_distinguishes_empty_and_malformed_files(tmp_path):
    empty = tmp_path / "empty.csv"
    malformed = tmp_path / "malformed.csv"
    empty.write_text("", encoding="utf-8")
    malformed.write_text('a,b\n1,"unterminated\n', encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        DataLoader.safe_read_csv(empty, strict=True)
    with pytest.raises(ValueError, match="Malformed"):
        DataLoader.safe_read_csv(malformed, strict=True)


def test_data_loader_respects_configured_dirs_and_sprint_fallback(isolated_root, monkeypatch):
    (isolated_root / "config" / "settings.json").write_text(
        json.dumps({"paths": {"raw_data_dir": "custom_raw", "processed_data_dir": "custom_proc"}}),
        encoding="utf-8",
    )
    raw_season = isolated_root / "custom_raw" / "season" / "2024"
    proc_season = isolated_root / "custom_proc" / "season" / "2024"
    raw_season.mkdir(parents=True)
    proc_season.mkdir(parents=True)

    pd.DataFrame([{"Abbreviation": "VER", "Position": 1}]).to_csv(
        raw_season / "2024_round_1_race.csv", index=False
    )
    pd.DataFrame([{"Abbreviation": "VER", "Position": 1}]).to_csv(
        raw_season / "2024_round_1_sprint_race.csv", index=False
    )
    pd.DataFrame([{"Abbreviation": "VER", "LapTimeSeconds": 80.0}]).to_csv(
        proc_season / "2024_round_1_fp1.csv", index=False
    )

    assert is_historical_sprint_round(2024, 1) is True

    loader = DataLoader(root_dir=isolated_root)
    monkeypatch.setattr(loader, "is_sprint_weekend", lambda **_: True)
    sessions = loader.load_all_practice_sessions(2024, [1])
    assert sessions[1]["fp1"] is not None
    assert sessions[1]["sprint_race"] is not None


def test_cache_namespace_discovery_and_durable_raw_protection(isolated_root):
    cache_root = isolated_root / "data" / "cache"
    ff1_file = cache_root / "fastf1" / "http_cache.sqlite"
    grid_file = cache_root / "grids" / "2026" / "monza" / "round_1" / "after_qualifying" / "openf1.json"
    cal_file = cache_root / "calendar" / "schedule_2026.json"
    raw_file = isolated_root / "data" / "raw" / "season" / "2026" / "2026_round_1_race.csv"
    for path in (ff1_file, grid_file, cal_file, raw_file):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    dm = DataManager(root_dir=isolated_root)
    assert dm.discover_cache_data(namespaces={"fastf1"}) == [ff1_file]
    assert set(dm.discover_cache_data(namespaces={"grids", "calendar"})) == {grid_file, cal_file}

    plan = dm.build_deletion_preview(
        [ff1_file],
        operation_name="Delete FastF1 Cache",
        include_historical=False,
        operation_type="cache",
    )
    res = dm.execute_deletion_plan(plan, confirmed=True)
    assert res["status"] == "COMPLETED"
    assert not ff1_file.exists()
    assert grid_file.exists()
    assert cal_file.exists()
    assert raw_file.exists()


def test_historical_data_protection_and_deletion_plan_validation(isolated_root):
    dm = DataManager(root_dir=isolated_root)
    active_year = get_active_season()
    historical_file = (
        isolated_root / "data" / "raw" / "season" / str(active_year - 1) / f"{active_year - 1}_round_1_race.csv"
    )
    current_file = (
        isolated_root / "data" / "raw" / "season" / str(active_year) / f"{active_year}_round_1_race.csv"
    )
    historical_file.parent.mkdir(parents=True, exist_ok=True)
    current_file.parent.mkdir(parents=True, exist_ok=True)
    historical_file.write_text("Abbreviation,Position\nVER,1\n", encoding="utf-8")
    current_file.write_text("Abbreviation,Position\nNOR,1\n", encoding="utf-8")

    discovered = dm.discover_collected_datasets(categories=["race"], include_historical=False)
    assert discovered["race"] == [current_file]
    assert dm.is_protected(historical_file)[0] is True

    preview = dm.build_deletion_preview(
        [historical_file, current_file],
        operation_name="Delete Collected Datasets",
        include_historical=False,
        operation_type="collected",
    )
    assert preview["target_files"] == [current_file.resolve()]
    assert preview["historical_included"] is False
    assert any("historical" in reason.lower() for _, reason in preview["excluded_files"])

    empty_paths = dm.execute_deletion_plan({"target_files": [current_file], "target_paths": []}, confirmed=True)
    assert empty_paths["status"] == "REJECTED"
    assert current_file.exists()


def test_atomic_json_cache_preserves_previous_entry_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    context = {"kind": "test", "round": 1}
    json_cache.write_json_cache(path, {"value": "old"}, context=context, ttl_seconds=60)
    original_bytes = path.read_bytes()

    def fail_replace(*_):
        raise OSError("simulated interrupted replacement")

    monkeypatch.setattr(json_cache.os, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted"):
        json_cache.write_json_cache(path, {"value": "new"}, context=context, ttl_seconds=60)

    assert path.read_bytes() == original_bytes
    entry = json_cache.read_json_cache(path)
    assert entry is not None
    assert entry.payload == {"value": "old"}


def test_grid_retriever_openf1_contiguity_manifest_and_stale_cache(isolated_root, monkeypatch):
    retriever = StartingGridRetriever(root_dir=isolated_root)

    # Gap at P2 + pit-lane starter must produce contiguous simulation_start_rank [1, 2, 3]
    df = retriever._openf1_to_dataframe(
        {
            "grid": [
                {"driver_number": 1, "position": 1},
                {"driver_number": 4, "position": 3},
                {"driver_number": 16, "position": None, "is_pit_lane_start": 1},
            ],
            "drivers": [
                {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"},
                {"driver_number": 4, "name_acronym": "NOR", "team_name": "McLaren"},
                {"driver_number": 16, "name_acronym": "LEC", "team_name": "Ferrari"},
            ],
        },
        expected_grid_size=4,
    )
    assert df["simulation_start_rank"].tolist() == [1.0, 2.0, 3.0]
    assert df["grid_norm"].max() <= 1.0
    valid, errors = retriever.validate_grid_dataframe(df, expected_grid_size=4)
    assert valid, errors

    manifest_df = retriever._manifest_to_dataframe(
        manifest_data={
            "grid": [
                {
                    "driver": "VER",
                    "team": "Red Bull",
                    "grid_pos": 1,
                    "qualifying_pos": 1,
                    "grid_penalty_places": None,
                    "GridPenalty": None,
                    "is_pit_lane_start": None,
                    "grid_vs_quali_delta": None,
                }
            ]
        },
        expected_grid_size=1,
    )
    assert manifest_df["grid_penalty_places"].iloc[0] == 0

    legacy_path = retriever._legacy_grid_cache_path("openf1", 2026, 1)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps(
            {
                "season": 2026,
                "round": 1,
                "circuit_key": "monza",
                "grid": [{"driver_number": 1, "position": 1}],
                "drivers": [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(retriever, "_fetch_openf1_live", lambda **_: None)
    blocked, _ = retriever._retrieve_openf1("monza", 2026, 1, "after_qualifying", expected_grid_size=1)
    assert blocked is None
    allowed, _ = retriever._retrieve_openf1(
        "monza", 2026, 1, "after_qualifying", expected_grid_size=1, allow_stale=True
    )
    assert allowed["Abbreviation"].iloc[0] == "VER"


def test_grid_retriever_rejects_duplicate_positions_and_drivers(isolated_root):
    retriever = StartingGridRetriever(root_dir=isolated_root)
    dup_pos = pd.DataFrame(
        [
            {"Abbreviation": "VER", "GridPosition": 1, "ActualStartingGrid": 1, "simulation_start_rank": 1, "is_pit_lane_start": 0},
            {"Abbreviation": "NOR", "GridPosition": 1, "ActualStartingGrid": 1, "simulation_start_rank": 2, "is_pit_lane_start": 0},
        ]
    )
    dup_drv = pd.DataFrame(
        [
            {"Abbreviation": "VER", "GridPosition": 1, "ActualStartingGrid": 1, "simulation_start_rank": 1, "is_pit_lane_start": 0},
            {"Abbreviation": "VER", "GridPosition": 2, "ActualStartingGrid": 2, "simulation_start_rank": 2, "is_pit_lane_start": 0},
        ]
    )
    assert retriever.validate_grid_dataframe(dup_pos)[0] is False
    assert retriever.validate_grid_dataframe(dup_drv)[0] is False


def test_historical_grid_fallback_blocked_without_completed_race(isolated_root, monkeypatch):
    retriever = StartingGridRetriever(root_dir=isolated_root)
    race_file = isolated_root / "data" / "raw" / "season" / "2026" / "2026_round_1_race.csv"
    race_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"Abbreviation": "VER", "GridPosition": 1}]).to_csv(race_file, index=False)
    monkeypatch.setattr("apexgrid.utils.season_utils.get_active_season", lambda: 2026)

    grid, metadata = retriever._retrieve_historical_race_grid(
        "bahrain", 2026, 1, stage="after_qualifying", expected_grid_size=1
    )
    assert grid is None
    assert metadata == {}


def test_data_validator_and_session_validation_contracts():
    train_df = pd.DataFrame(
        [
            {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "GridPosition": 1, "races_completed": 0},
            {"Round": 1, "Abbreviation": "NOR", "ActualFinish": 15, "GridPosition": 0, "races_completed": 0},
        ]
    )
    assert DataValidator.validate_training_dataset(train_df, expected_grid_size=20)[0] is True

    target_df = pd.DataFrame(
        [
            {"Abbreviation": "VER", "ActualStartingGrid": 1, "simulation_start_rank": 1, "is_pit_lane_start": 0},
            {"Abbreviation": "NOR", "ActualStartingGrid": np.nan, "simulation_start_rank": 2, "is_pit_lane_start": 1},
        ]
    )
    assert DataValidator.validate_target_grid(target_df, expected_grid_size=3)[0] is True

    untimed_fp1 = pd.DataFrame({"Abbreviation": ["VER", "NOR"], "LapNumber": [1, 1], "LapTimeSeconds": [np.nan, np.nan]})
    assert validate_session_dataframe(untimed_fp1, "fp1") == (True, [])
    assert validate_session_dataframe(pd.DataFrame(), "qualifying")[0] is False
    assert validate_session_dataframe(pd.DataFrame({"Abbreviation": ["VER"], "Position": [np.nan]}), "qualifying")[0] is False
    assert validate_session_dataframe(pd.DataFrame({"Abbreviation": ["VER"], "Position": [1.0]}), "qualifying") == (True, [])


def test_roster_resolver_repairs_dns_and_honors_official_entry_list():
    resolver = RosterResolver()
    races = pd.DataFrame(
        [
            {"Round": 19, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1},
            {"Round": 19, "Abbreviation": "BEA", "TeamName": "Haas F1 Team", "Position": 18},
        ]
    )
    qualis = pd.DataFrame(
        [
            {"Round": 19, "Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1},
            {"Round": 19, "Abbreviation": "BEA", "TeamName": "Haas F1 Team", "Position": 14},
            {"Round": 19, "Abbreviation": "HIR", "TeamName": "Haas F1 Team", "Position": 18},
        ]
    )
    roster = resolver.resolve_roster(
        year=2026, round_num=20, stage="pre_fp1", season_races_df=races, season_qualis_df=qualis, expected_grid_size=22
    )
    haas = roster[roster["TeamName"] == "Haas F1 Team"]["Abbreviation"].tolist()
    assert len(haas) == 2
    assert "BEA" in haas

    entry_list = pd.DataFrame(
        [
            {"Abbreviation": "BEA", "TeamName": "Haas F1 Team", "FullName": "Oliver Bearman"},
            {"Abbreviation": "OCO", "TeamName": "Haas F1 Team", "FullName": "Esteban Ocon"},
        ]
        + [{"Abbreviation": f"D{i}", "TeamName": f"Team{i // 2}", "FullName": f"Driver {i}"} for i in range(2, 22)]
    )
    official = resolver.resolve_roster(
        year=2026, round_num=20, stage="pre_fp1", entry_list_df=entry_list, expected_grid_size=22
    )
    assert "OCO" in official["Abbreviation"].values
    assert "HIR" not in official["Abbreviation"].values
