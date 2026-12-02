import json
import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError
from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.grid_retriever import StartingGridRetriever
from apexgrid.features.build_features import FeatureEngineer
from apexgrid.features.track_profile_resolver import TrackProfileResolver
from apexgrid.historical.api_client import HistoricalAPIClient
from apexgrid.historical.in_memory_cache import InMemoryTTLCache
from apexgrid.utils import circuit_mapping, json_cache


def test_leakage_audit_checks_stage_unavailable_feature_values():
    training = pd.DataFrame({"Round": [1]})
    target = pd.DataFrame({
        "Abbreviation": ["VER"],
        "practice_gap_pct": [0.2],
    })

    report = DataValidator.audit_leakage(
        training,
        target,
        target_round=2,
        stage="pre_fp1",
    )

    assert not report["is_clean"]
    assert any("Stage-unavailable features" in item for item in report["violations"])

    training_leak = pd.DataFrame({"Round": [1], "practice_gap_pct": [0.2]})
    target_clean = pd.DataFrame({"Abbreviation": ["VER"]})
    train_report = DataValidator.audit_leakage(
        training_leak,
        target_clean,
        target_round=2,
        stage="pre_fp1",
    )
    assert not train_report["is_clean"]
    assert any("training_df" in item for item in train_report["violations"])


def _schedule(event_name):
    return pd.DataFrame([{
        "RoundNumber": 1,
        "EventName": event_name,
        "OfficialEventName": event_name,
        "Country": "Testland",
        "Location": "Test City",
        "EventFormat": "conventional",
        "EventDate": pd.Timestamp("2026-03-01"),
    }])


def _race_rows():
    rows = []
    for round_number, positions in ((1, (1, 2)), (2, (2, 1)), (3, (1, 2))):
        for driver, team, grid, finish, points in (
            ("VER", "Team A", 1, positions[0], 25 if positions[0] == 1 else 18),
            ("HAM", "Team B", 2, positions[1], 25 if positions[1] == 1 else 18),
        ):
            rows.append({
                "Round": round_number,
                "Abbreviation": driver,
                "TeamName": team,
                "GridPosition": grid,
                "Position": finish,
                "ActualFinish": finish,
                "Status": "Finished",
                "Race": "Test GP",
                "Points": points,
            })
    return pd.DataFrame(rows)


def test_historical_grid_fallback_is_blocked_for_live_after_qualifying(tmp_path, monkeypatch):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    year, round_num = 2026, 1
    race_file = (
        tmp_path / "data" / "raw" / "season" / str(year)
        / f"{year}_round_{round_num}_race.csv"
    )
    race_file.parent.mkdir(parents=True)
    pd.DataFrame([{"Abbreviation": "VER", "GridPosition": 1}]).to_csv(
        race_file, index=False
    )
    monkeypatch.setattr("apexgrid.utils.season_utils.get_active_season", lambda: year)

    grid, metadata = retriever._retrieve_historical_race_grid(
        "bahrain",
        year,
        round_num,
        stage="after_qualifying",
        expected_grid_size=1,
    )

    assert grid is None
    assert metadata == {}


def test_historical_grid_requires_completed_race_evidence_for_retrospective_stage(
    tmp_path, monkeypatch
):
    current_year = 2026
    year, round_num = current_year - 1, 1
    retriever = StartingGridRetriever(root_dir=tmp_path)
    race_file = (
        tmp_path / "data" / "raw" / "season" / str(year)
        / f"{year}_round_{round_num}_race.csv"
    )
    race_file.parent.mkdir(parents=True)
    pd.DataFrame([{"Abbreviation": "VER", "GridPosition": 1}]).to_csv(
        race_file, index=False
    )
    monkeypatch.setattr(
        "apexgrid.utils.season_utils.get_active_season",
        lambda: current_year,
    )

    grid, metadata = retriever._retrieve_historical_race_grid(
        "bahrain",
        year,
        round_num,
        stage="after_qualifying",
        expected_grid_size=1,
    )

    assert grid is None
    assert metadata == {}


def test_historical_api_cache_uses_canonical_parameter_keys_and_is_mutation_safe():
    cache = InMemoryTTLCache()
    client = HistoricalAPIClient(base_url="https://cache.test", cache=cache)
    fetched_urls = []

    def fetch(url):
        fetched_urls.append(url)
        return {"rows": [{"season": 2026 if "season=2026" in url else 2025, "round": 1}]}

    client._fetch_with_retries = fetch
    first = client.get_json("races", {"season": 2026, "round": 1})
    reordered = client.get_json("races", {"round": 1, "season": 2026})
    first["rows"].append({"season": 1900, "round": 99})
    repeated = client.get_json("races", {"season": 2026, "round": 1})
    changed_parameter = client.get_json("races", {"season": 2025, "round": 1})

    assert len(fetched_urls) == 2
    assert fetched_urls == [
        "https://cache.test/races.json?round=1&season=2026",
        "https://cache.test/races.json?round=1&season=2025",
    ]
    assert reordered["rows"] == [{"season": 2026, "round": 1}]
    assert repeated["rows"] == [{"season": 2026, "round": 1}]
    assert changed_parameter["rows"] == [{"season": 2025, "round": 1}]
    assert_frame_equal(pd.DataFrame(reordered["rows"]), pd.DataFrame(repeated["rows"]))


def test_memory_cache_updates_lru_and_expires_entries(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("apexgrid.historical.in_memory_cache.time.monotonic", lambda: clock[0])
    cache = InMemoryTTLCache(default_ttl_seconds=20, max_entries=2)
    cache.set("a", {"nested": [1]}, ttl_seconds=5)
    cache.set("b", "least-recent")

    value = cache.get("a")
    value["nested"].append(2)
    assert cache.get("a") == {"nested": [1]}

    cache.set("c", "new")
    assert cache.get("b") is None
    assert cache.get("c") == "new"

    clock[0] = 105.0
    assert cache.get("a") is None


def test_atomic_json_cache_update_preserves_previous_entry_and_ignores_corruption(
    tmp_path, monkeypatch
):
    path = tmp_path / "cache.json"
    context = {"kind": "test", "round": 1}
    json_cache.write_json_cache(path, {"value": "old"}, context=context, ttl_seconds=60)
    original_bytes = path.read_bytes()

    def fail_replace(*_):
        raise OSError("simulated interrupted replacement")

    monkeypatch.setattr(json_cache.os, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted"):
        json_cache.write_json_cache(
            path, {"value": "new"}, context=context, ttl_seconds=60
        )

    assert path.read_bytes() == original_bytes
    assert path.stat().st_size > 0
    assert list(tmp_path.glob("*.tmp")) == []
    assert json_cache.read_json_cache(path).payload == {"value": "old"}

    path.write_text("{invalid json", encoding="utf-8")
    assert json_cache.read_json_cache(path) is None


def test_json_cache_entry_with_future_timestamp_is_not_fresh():
    entry = json_cache.JSONCacheEntry(
        payload={},
        context={},
        fetched_at=datetime.now(timezone.utc) + timedelta(minutes=1),
        ttl_seconds=3600,
    )

    assert not entry.is_fresh()


def test_calendar_expired_memory_entry_refreshes_and_returned_values_are_isolated(
    tmp_path, monkeypatch
):
    service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(service, "_fetch_schedule", lambda *_: _schedule("Cached GP"))
    returned = service.get_season_schedule(2026)
    returned[0].event_name = "Mutated by caller"

    cache_path = service.get_schedule_cache_path(2026)
    cached_entry = json.loads(cache_path.read_text(encoding="utf-8"))
    cached_entry["fetched_at"] = (
        datetime.now(timezone.utc) - timedelta(hours=7)
    ).isoformat()
    cache_path.write_text(json.dumps(cached_entry), encoding="utf-8")

    refreshed = []

    def fetch_fresh(*_):
        refreshed.append(True)
        return _schedule("Fresh GP")

    monkeypatch.setattr(service, "_fetch_schedule", fetch_fresh)
    events = service.get_season_schedule(2026)

    assert refreshed == [True]
    assert events[0].event_name == "Fresh GP"


def test_grid_cache_keys_separate_round_circuit_stage_and_source(tmp_path):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    openf1 = retriever.get_openf1_cache_path(2026, 1, "monza", "after_qualifying")

    assert openf1 != retriever.get_openf1_cache_path(2026, 2, "monza", "after_qualifying")
    assert openf1 != retriever.get_openf1_cache_path(2026, 1, "spa", "after_qualifying")
    assert openf1 != retriever.get_openf1_cache_path(2026, 1, "monza", "pre_fp1")
    assert openf1 != retriever.get_f1_website_cache_path(2026, 1, "monza", "after_qualifying")


def test_feature_builds_are_deterministic_and_exclude_future_rounds():
    races = _race_rows()
    qualis = races[["Round", "Abbreviation", "TeamName", "Position"]].copy()
    engineer = FeatureEngineer(
        expected_grid_size=2,
        capabilities={"race_pace_intelligence": False},
    )
    kwargs = (races, qualis, {}, [2])

    first = engineer.build_training_dataset(*kwargs)
    repeated = engineer.build_training_dataset(*kwargs)
    assert_frame_equal(first, repeated)

    changed_future = races.copy()
    future_rows = changed_future["Round"] == 3
    changed_future.loc[future_rows, "Position"] = [20, 1]
    changed_future.loc[future_rows, "ActualFinish"] = [20, 1]
    changed_future.loc[future_rows, "Points"] = [0, 25]
    changed_future_qualis = qualis.copy()
    changed_future_qualis.loc[changed_future_qualis["Round"] == 3, "Position"] = [20, 1]

    changed_features = engineer.build_training_dataset(
        changed_future, changed_future_qualis, {}, [2]
    )
    assert_frame_equal(first, changed_features)


def test_track_configuration_reloads_after_mtime_change(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    tracks_path = config_dir / "tracks.json"
    tracks_path.write_text(json.dumps({
        "tracks": {
            "test_circuit": {
                "display_name": "Test Circuit",
                "aliases": ["Old Alias"],
                "circuit_type": "permanent",
                "laps": 55,
                "track_length_km": 5.0,
                "turns": 16,
                "overtaking_ease": 0.5,
            }
        }
    }), encoding="utf-8")

    assert circuit_mapping.resolve_circuit_key("Old Alias", root_dir=tmp_path) == "test_circuit"
    assert TrackProfileResolver.get_profile("test_circuit", root_dir=tmp_path).laps == 55
    old_mtime_ns = tracks_path.stat().st_mtime_ns
    tracks_path.write_text(json.dumps({
        "tracks": {
            "test_circuit": {
                "display_name": "Test Circuit",
                "aliases": ["New Alias"],
                "circuit_type": "permanent",
                "laps": 60,
                "track_length_km": 5.0,
                "turns": 16,
                "overtaking_ease": 0.5,
            }
        }
    }), encoding="utf-8")
    os.utime(tracks_path, ns=(old_mtime_ns + 2_000_000_000, old_mtime_ns + 2_000_000_000))

    assert circuit_mapping.resolve_circuit_key("Old Alias", root_dir=tmp_path) is None
    assert circuit_mapping.resolve_circuit_key("New Alias", root_dir=tmp_path) == "test_circuit"
    assert TrackProfileResolver.get_profile("test_circuit", root_dir=tmp_path).laps == 60


def test_legacy_grid_fallback_warns_and_prequalifying_cutoff_blocks_retrieval(
    tmp_path, caplog, monkeypatch
):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    legacy_path = retriever._legacy_grid_cache_path("openf1", 2026, 1)
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_text(json.dumps({
        "season": 2026,
        "round": 1,
        "circuit_key": "monza",
        "grid": [{"driver": "VER", "grid_pos": 1}],
    }), encoding="utf-8")
    context = retriever._cache_context("openf1", 2026, 1, "monza", "after_qualifying")

    with caplog.at_level(logging.WARNING, logger="apexgrid.grid_retriever"):
        payload, is_fresh = retriever._load_grid_cache(
            retriever.get_openf1_cache_path(2026, 1, "monza"),
            legacy_path,
            context,
            2026,
            1,
            "monza",
        )

    assert payload is not None
    assert is_fresh is False
    assert "legacy grid cache" in caplog.text.lower()
    assert str(legacy_path) in caplog.text
    assert "season=2026" in caplog.text
    assert "round=1" in caplog.text
    assert "source=openf1" in caplog.text
    assert "age:" in caplog.text.lower()

    monkeypatch.setattr(
        retriever,
        "_retrieve_fia_manifest",
        lambda **_: pytest.fail("pre-qualifying cutoff must stop before grid lookup"),
    )
    grid, metadata = retriever.get_starting_grid(
        "monza", 2026, 1, stage="pre_fp1", expected_grid_size=20
    )
    assert grid is None
    assert metadata["provenance"] == "unpublished"


def test_practice_sessions_fall_back_to_local_sprint_files_when_calendar_is_unavailable(
    tmp_path, monkeypatch
):
    season_dir = tmp_path / "data" / "raw" / "season" / "2021"
    season_dir.mkdir(parents=True)
    (season_dir / "2021_round_1_sprint_race.csv").write_text(
        "Abbreviation,Position\nVER,1\n", encoding="utf-8"
    )
    loader = DataLoader(root_dir=tmp_path)
    monkeypatch.setattr(
        loader,
        "is_sprint_weekend",
        lambda **_: (_ for _ in ()).throw(CalendarUnavailableError("offline")),
    )

    sessions = loader.load_all_practice_sessions(2021, [1])

    assert sessions[1]["sprint_race"] is not None
    assert sessions[1]["sprint_race"].iloc[0]["Abbreviation"] == "VER"
