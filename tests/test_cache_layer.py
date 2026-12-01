import json

import pandas as pd
import pytest

from apexgrid.data.calendar_service import CalendarRetrievalError, CalendarService
from apexgrid.data.data_manager import DataManager
from apexgrid.data.grid_retriever import StartingGridRetriever


def _schedule(event_name):
    return pd.DataFrame([{
        "RoundNumber": 1,
        "EventName": event_name,
        "OfficialEventName": event_name,
        "Country": "Testland",
        "Location": "Test City",
        "EventFormat": "conventional",
        "EventDate": pd.Timestamp("2026-03-01"),
        "Session1": "Practice 1",
        "Session1Date": pd.Timestamp("2026-02-27 10:00"),
        "Session1DateUtc": pd.Timestamp("2026-02-27 09:00", tz="UTC"),
    }])


def test_calendar_schedule_is_persisted_and_reused(tmp_path, monkeypatch):
    service = CalendarService(root_dir=tmp_path)
    calls = []

    def fetch(year, force_refresh):
        calls.append((year, force_refresh))
        return _schedule("Initial Grand Prix")

    monkeypatch.setattr(service, "_fetch_schedule", fetch)
    events = service.get_calendar(2026)
    cache_path = tmp_path / "data" / "cache" / "calendar" / "schedule_2026.json"

    assert events[0].event_name == "Initial Grand Prix"
    assert cache_path.exists()
    entry = json.loads(cache_path.read_text(encoding="utf-8"))
    assert entry["context"] == {
        "type": "calendar_schedule",
        "year": 2026,
        "schema_version": 1,
    }
    assert entry["domain"] == "calendar_schedule"
    assert entry["domain_version"] == 1
    assert entry["fetched_at"]
    assert entry["ttl_seconds"] > 0

    next_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(
        next_service,
        "_fetch_schedule",
        lambda *_: pytest.fail("fresh disk cache should avoid a network fetch"),
    )
    assert next_service.get_calendar(2026)[0].event_name == "Initial Grand Prix"
    assert calls == [(2026, False)]


def test_calendar_force_refresh_updates_disk_entry(tmp_path, monkeypatch):
    service = CalendarService(root_dir=tmp_path)
    responses = iter([_schedule("Old Grand Prix"), _schedule("Updated Grand Prix")])
    refresh_flags = []

    def fetch(year, force_refresh):
        refresh_flags.append(force_refresh)
        return next(responses)

    monkeypatch.setattr(service, "_fetch_schedule", fetch)
    assert service.get_calendar(2026)[0].event_name == "Old Grand Prix"
    assert service.get_calendar(2026, force_refresh=True)[0].event_name == "Updated Grand Prix"
    assert refresh_flags == [False, True]

    refreshed_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(
        refreshed_service,
        "_fetch_schedule",
        lambda *_: pytest.fail("refreshed disk cache should be reused"),
    )
    assert refreshed_service.get_calendar(2026)[0].event_name == "Updated Grand Prix"


def test_calendar_force_refresh_falls_back_to_cached_schedule_offline(tmp_path, monkeypatch):
    service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(service, "_fetch_schedule", lambda *_: _schedule("Cached Grand Prix"))
    assert service.get_calendar(2026)[0].event_name == "Cached Grand Prix"

    offline_service = CalendarService(root_dir=tmp_path)

    def fail_fetch(*_):
        raise OSError("offline")

    monkeypatch.setattr(offline_service, "_fetch_schedule", fail_fetch)
    events = offline_service.get_calendar(2026, force_refresh=True)
    assert events[0].event_name == "Cached Grand Prix"


def test_calendar_without_cache_propagates_fetch_failure(tmp_path, monkeypatch):
    service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(service, "_fetch_schedule", lambda *_: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(CalendarRetrievalError):
        service.get_calendar(2026)


def test_data_manager_cache_cleanup_excludes_durable_data_and_manifests(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        json.dumps({"paths": {"cache_dir": "custom-cache"}}),
        encoding="utf-8",
    )
    cache_root = tmp_path / "custom-cache"
    schedule_cache = cache_root / "calendar" / "schedule_2026.json"
    grid_cache = cache_root / "grids" / "2026" / "monza" / "round_1" / "after_qualifying" / "openf1.json"
    fastf1_cache = cache_root / "fastf1" / "fastf1_http_cache.sqlite"
    for path in (schedule_cache, grid_cache, fastf1_cache):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    year = 2026
    dataset = tmp_path / "data" / "raw" / "season" / str(year) / f"{year}_round_1_race.csv"
    legacy_grid = tmp_path / "data" / "raw" / "grids" / str(year) / f"{year}_round_1_openf1_grid.json"
    malformed_legacy_grid = (
        tmp_path / "data" / "raw" / "grids" / str(year) / f"{year}_round_2_f1_website_grid.json"
    )
    official_manifest = tmp_path / "data" / "grids" / str(year) / f"{year}_round_1_starting_grid.json"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_text("Driver,Position\nVER,1\n", encoding="utf-8")
    legacy_grid.parent.mkdir(parents=True, exist_ok=True)
    legacy_grid.write_text(
        json.dumps({"season": year, "round": 1, "circuit_key": "monza", "grid": []}),
        encoding="utf-8",
    )
    malformed_legacy_grid.write_text("[]", encoding="utf-8")
    official_manifest.parent.mkdir(parents=True, exist_ok=True)
    official_manifest.write_text("{}", encoding="utf-8")

    manager = DataManager(root_dir=tmp_path)
    assert set(manager.discover_cache_data()) == {
        schedule_cache,
        grid_cache,
        fastf1_cache,
        legacy_grid,
        malformed_legacy_grid,
    }
    assert set(manager.discover_cache_data(year=year, track="monza")) == {grid_cache, legacy_grid}
    assert dataset not in manager.discover_cache_data()
    assert manager.is_protected(official_manifest)[0]
    assert manager.discover_collected_datasets(categories=["race"], year=year)["race"] == [dataset]


def test_grid_cache_is_scoped_and_force_refresh_replaces_entry(tmp_path, monkeypatch):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    expected_path = (
        tmp_path
        / "data"
        / "cache"
        / "grids"
        / "2026"
        / "monza"
        / "round_1"
        / "after_qualifying"
        / "openf1.json"
    )
    assert retriever.get_openf1_cache_path(2026, 1, "monza") == expected_path

    responses = iter([
        {
            "season": 2026,
            "round": 1,
            "circuit_key": "monza",
            "session_key": 100,
            "grid": [{"position": 1}],
        },
        {
            "season": 2026,
            "round": 1,
            "circuit_key": "monza",
            "session_key": 200,
            "grid": [{"position": 1}],
        },
    ])
    monkeypatch.setattr(retriever, "_fetch_openf1_live", lambda **_: next(responses))
    monkeypatch.setattr(
        retriever,
        "_openf1_to_dataframe",
        lambda *args, **kwargs: pd.DataFrame([{"Abbreviation": "VER"}]),
    )
    monkeypatch.setattr(retriever, "validate_grid_dataframe", lambda *args, **kwargs: (True, []))

    _, first_metadata = retriever._retrieve_openf1("monza", 2026, 1, "after_qualifying", expected_grid_size=1)
    _, refreshed_metadata = retriever._retrieve_openf1(
        "monza",
        2026,
        1,
        "after_qualifying",
        expected_grid_size=1,
        force_refresh=True,
    )

    assert first_metadata["session_key"] == 100
    assert refreshed_metadata["session_key"] == 200
    assert expected_path.exists()


def test_data_manager_can_clean_an_explicit_external_cache_root(tmp_path):
    repo_root = tmp_path / "repo"
    external_cache = tmp_path / "apexgrid-cache"
    config_dir = repo_root / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "settings.json").write_text(
        json.dumps({"paths": {"cache_dir": str(external_cache)}}),
        encoding="utf-8",
    )
    cache_file = external_cache / "calendar" / "schedule_2026.json"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text("cache", encoding="utf-8")

    manager = DataManager(root_dir=repo_root)
    plan = manager.build_deletion_preview(
        manager.discover_cache_data(),
        operation_name="Delete Cached Data",
        operation_type="cache",
    )
    result = manager.execute_deletion_plan(plan, confirmed=True)

    assert result["status"] == "COMPLETED"
    assert not cache_file.exists()
