"""Tests for historical API client, in-memory TTL cache, parsers, and analytics services."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pandas as pd
import pytest

from apexgrid.historical.analytics import (
    AllTimeRecordsService,
    DominanceAnalyticsService,
    EraAnalyticsService,
    ReliabilityAnalyticsService,
    SessionResultsService,
    TeammateAnalyticsService,
)
from apexgrid.historical.api_client import HistoricalAPIClient, HistoricalAPIError
from apexgrid.historical.classification_service import HistoricalClassificationService
from apexgrid.historical.events_service import HistoricalEventsService
from apexgrid.historical.in_memory_cache import InMemoryTTLCache
from apexgrid.historical.models import RaceResultEntry, interpret_grid_position


def test_in_memory_ttl_cache_lru_expiration_and_mutation_safety(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("apexgrid.historical.in_memory_cache.time.monotonic", lambda: clock[0])

    cache = InMemoryTTLCache(default_ttl_seconds=20, max_entries=2)
    cache.set("a", {"nested": [1]}, ttl_seconds=5)
    cache.set("b", "least-recent")

    val = cache.get("a")
    val["nested"].append(2)
    assert cache.get("a") == {"nested": [1]}

    cache.set("c", "new")
    assert cache.get("b") is None
    assert cache.get("c") == "new"

    clock[0] = 105.0
    assert cache.get("a") is None

    with pytest.raises(ValueError):
        cache.set("bad", "x", ttl_seconds=float("nan"))


def test_historical_api_client_canonical_keys_shared_cache_and_pagination():
    HistoricalAPIClient.clear_shared_cache()
    c1 = HistoricalAPIClient()
    c2 = HistoricalAPIClient()
    assert c1.cache is c2.cache
    HistoricalAPIClient.clear_shared_cache()

    client = HistoricalAPIClient(base_url="https://cache.test", cache=InMemoryTTLCache())
    fetched_urls = []

    def fake_fetch(url):
        fetched_urls.append(url)
        return {"rows": [{"season": 2026 if "season=2026" in url else 2025, "round": 1}]}

    client._fetch_with_retries = fake_fetch
    first = client.get_json("races", {"season": 2026, "round": 1})
    reordered = client.get_json("races", {"round": 1, "season": 2026})
    first["rows"].append({"season": 1900, "round": 99})
    repeated = client.get_json("races", {"season": 2026, "round": 1})
    other = client.get_json("races", {"season": 2025, "round": 1})

    assert fetched_urls == [
        "https://cache.test/races.json?round=1&season=2026",
        "https://cache.test/races.json?round=1&season=2025",
    ]
    assert reordered["rows"] == repeated["rows"] == [{"season": 2026, "round": 1}]
    assert other["rows"] == [{"season": 2025, "round": 1}]

    client.get_json = MagicMock(return_value={"MRData": {"total": "0"}})
    assert client.get_all_pages("2024/results", "RaceTable", "Races") == []

    for bad_mrdata in (
        {"limit": "10", "RaceTable": {"Races": []}},
        {"total": "2", "limit": "invalid", "RaceTable": {"Races": [{"round": "1"}]}},
        {"total": "2", "RaceTable": {"Races": [{"round": "1"}]}},
    ):
        client.get_json = MagicMock(return_value={"MRData": bad_mrdata})
        with pytest.raises(HistoricalAPIError, match="pagination response"):
            client.get_all_pages("2024/results", "RaceTable", "Races")


def test_events_and_classification_parsers():
    events_svc = HistoricalEventsService()
    c1, u1, x1, lbl1 = events_svc._evaluate_event_status(
        date_str="", time_str="", race_name="2026 Grand Prix", now_utc=datetime.now(timezone.utc)
    )
    assert (c1, u1, x1, lbl1) == (False, False, False, "Date Unknown")

    c2, u2, x2, lbl2 = events_svc._evaluate_event_status(
        date_str="2026-03-01",
        time_str="12:00",
        race_name="2026 Grand Prix [Cancelled]",
        now_utc=datetime.now(timezone.utc),
    )
    assert (c2, u2, x2) == (False, False, False)
    assert "Cancelled" in lbl2

    assert interpret_grid_position("0")[0] is None
    assert interpret_grid_position(None) == (None, "Grid position unrecorded")

    cls_svc = HistoricalClassificationService()
    entries = cls_svc._parse_race_results(
        [
            {
                "position": None,
                "positionText": "R",
                "grid": "10",
                "laps": 3,
                "status": "Did not start",
                "Driver": {"driverId": "test", "givenName": "Test", "familyName": "Driver"},
                "Constructor": {"constructorId": "test_team", "name": "Test Team"},
            }
        ]
    )
    assert len(entries) == 1
    assert entries[0].status == "Did not start"


def test_session_results_service_practice_and_sprint():
    mock_loader = MagicMock()
    mock_loader.load_all_practice_sessions.return_value = {
        1: {"fp1": pd.DataFrame({"Driver": ["VER", "NOR", "LEC"], "LapTimeSeconds": [80.500, 80.650, 81.100]})}
    }
    practice_svc = SessionResultsService(data_loader=mock_loader)
    assert practice_svc.get_practice_classification(2017, 1, "fp1") == []
    res = practice_svc.get_practice_classification(2024, 1, "fp1")
    assert [r["driver"] for r in res] == ["VER", "NOR", "LEC"]
    assert res[0]["gap"] == "P1"
    assert "+0.150s" in res[1]["gap"]

    mock_api = MagicMock()
    mock_api.get_json.return_value = {
        "MRData": {
            "RaceTable": {
                "Races": [
                    {
                        "SprintResults": [
                            {
                                "position": "1",
                                "positionText": "1",
                                "points": "8",
                                "grid": "1",
                                "laps": "17",
                                "status": "Finished",
                                "Driver": {"driverId": "perez", "givenName": "Sergio", "familyName": "Perez"},
                                "Constructor": {"name": "Red Bull"},
                                "Time": {"time": "33:17.667"},
                            }
                        ]
                    }
                ]
            }
        }
    }
    sprint_svc = SessionResultsService(api_client=mock_api)
    sprint_res = sprint_svc.get_sprint_results(2023, 4)
    assert len(sprint_res) == 1
    assert sprint_res[0].driver_id == "perez"
    assert sprint_res[0].points == pytest.approx(8.0)


def test_dominance_records_reliability_and_era_analytics_invariants():
    dom = DominanceAnalyticsService()
    constructors = dom.get_constructor_dominance()
    assert len(constructors) >= 15
    for entry in constructors:
        assert entry["win_percentage"] == pytest.approx(round((entry["wins"] / entry["starts"]) * 100, 2))

    seasons = dom.get_highest_win_rate_seasons(top_n=5)
    assert len(seasons) == 5
    assert all(seasons[i]["win_pct"] >= seasons[i + 1]["win_pct"] for i in range(4))

    records = AllTimeRecordsService()
    wins = records.get_all_time_wins(top_n=5)
    assert len(wins) == 5
    assert all(wins[i]["wins"] >= wins[i + 1]["wins"] for i in range(4))

    rel = ReliabilityAnalyticsService()
    eras_rel = rel.get_season_attrition_rates()
    assert len(eras_rel) > 0

    eras = EraAnalyticsService()
    era_list = eras.get_era_overview()
    assert len(era_list) == 8


def test_teammate_analytics_includes_sprint_points_across_cohabited_rounds():
    mock_api = MagicMock()
    mock_api.get_all_pages.return_value = [
        {
            "round": "1",
            "SprintResults": [
                {"Driver": {"driverId": "russell"}, "Constructor": {"constructorId": "mercedes"}, "points": "8"},
                {"Driver": {"driverId": "antonelli"}, "Constructor": {"constructorId": "mercedes"}, "points": "5"},
            ],
        },
        {
            # Round 2 was not cohabited -> must not be added
            "round": "2",
            "SprintResults": [
                {"Driver": {"driverId": "russell"}, "Constructor": {"constructorId": "mercedes"}, "points": "7"},
            ],
        },
    ]
    cls_svc = MagicMock()
    cls_svc.get_season_classifications.return_value = {
        1: [
            RaceResultEntry(
                position=1, position_text="1", driver_id="russell", driver_name="George Russell",
                driver_number="63", constructor_id="mercedes", constructor_name="Mercedes",
                grid_position=1, raw_grid_value="1", positions_gained=0, race_time_or_gap="1:30:00",
                laps_completed=50, points=25.0, status="Finished",
            ),
            RaceResultEntry(
                position=2, position_text="2", driver_id="antonelli", driver_name="Andrea Kimi Antonelli",
                driver_number="12", constructor_id="mercedes", constructor_name="Mercedes",
                grid_position=2, raw_grid_value="2", positions_gained=0, race_time_or_gap="+2.0s",
                laps_completed=50, points=18.0, status="Finished",
            ),
        ]
    }
    quali_svc = MagicMock()
    quali_svc.get_season_qualifying.return_value = {}

    svc = TeammateAnalyticsService(
        api_client=mock_api, classification_service=cls_svc, qualifying_service=quali_svc
    )
    stats = svc.compare_teammates("russell", "antonelli", season=2026)
    assert stats is not None
    assert stats.points_comparison == (33.0, 23.0)
    assert any("Sprint race points" in note for note in stats.notes)

    mock_api.get_all_pages.side_effect = HistoricalAPIError("sprint unavailable")
    fallback_stats = svc.compare_teammates("russell", "antonelli", season=2026)
    assert fallback_stats.points_comparison == (25.0, 18.0)
    assert any("Sprint points unavailable" in note for note in fallback_stats.notes)
