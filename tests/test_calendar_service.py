from datetime import date

import pandas as pd
import pytest

from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError


def _schedule(year: int, event_format: str = "conventional", **sessions: str) -> pd.DataFrame:
    row = {
        "RoundNumber": 1,
        "EventName": "Bahrain Grand Prix",
        "OfficialEventName": "Formula 1 Bahrain Grand Prix",
        "Country": "Bahrain",
        "Location": "Sakhir",
        "EventFormat": event_format,
        "EventDate": f"{year}-03-02",
    }
    row.update({f"Session{number}": name for number, name in enumerate(sessions.values(), start=1)})
    return pd.DataFrame([row])


def test_schedule_is_persisted_and_read_from_calendar_cache(tmp_path, monkeypatch):
    year = 2026
    expected_path = tmp_path / "data" / "cache" / "calendar" / f"schedule_{year}.json"
    service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(service, "_fetch_schedule", lambda requested_year, force: _schedule(requested_year))

    events = service.get_season_schedule(year)

    assert expected_path.is_file()
    assert events[0].year == year
    cached_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(cached_service, "_fetch_schedule", lambda *_: pytest.fail("unexpected fetch"))
    cached_events = cached_service.get_season_schedule(year)
    assert cached_events[0].event_name == events[0].event_name


def test_force_refresh_falls_back_to_persistent_schedule_when_offline(tmp_path, monkeypatch):
    year = 2026
    initial_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(initial_service, "_fetch_schedule", lambda requested_year, force: _schedule(requested_year))
    cached_events = initial_service.get_season_schedule(year)

    refresh_service = CalendarService(root_dir=tmp_path)

    def offline_fetch(*_):
        raise OSError("offline")

    monkeypatch.setattr(refresh_service, "_fetch_schedule", offline_fetch)
    assert refresh_service.get_season_schedule(year, force_refresh=True) == cached_events


def test_offline_cache_miss_raises_calendar_unavailable(tmp_path, monkeypatch):
    service = CalendarService(root_dir=tmp_path)

    def offline_fetch(*_):
        raise OSError("offline")

    monkeypatch.setattr(service, "_fetch_schedule", offline_fetch)
    with pytest.raises(CalendarUnavailableError):
        service.get_season_schedule(2027, force_refresh=True)


def test_empty_refresh_does_not_replace_valid_cached_schedule(tmp_path, monkeypatch):
    year = 2026
    initial_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(initial_service, "_fetch_schedule", lambda requested_year, force: _schedule(requested_year))
    cached_events = initial_service.get_season_schedule(year)

    refresh_service = CalendarService(root_dir=tmp_path)
    monkeypatch.setattr(refresh_service, "_fetch_schedule", lambda *_: pd.DataFrame())
    assert refresh_service.get_season_schedule(year, force_refresh=True) == cached_events


def test_incomplete_cached_schedule_is_rejected(tmp_path, monkeypatch):
    year = date.today().year
    service = CalendarService(root_dir=tmp_path)
    incomplete = pd.concat(
        [_schedule(year), _schedule(year).assign(RoundNumber=3)],
        ignore_index=True,
    )
    service._write_schedule_cache(year, service._normalize_schedule(year, incomplete))
    monkeypatch.setattr(
        service,
        "_fetch_schedule",
        lambda *_: (_ for _ in ()).throw(OSError("offline")),
    )

    with pytest.raises(CalendarUnavailableError):
        service.get_season_schedule(year, force_refresh=True)


@pytest.mark.parametrize(
    ("year", "event_format"),
    [
        (2021, "sprint"),
        (2023, "sprint_shootout"),
        (2024, "sprint_qualifying"),
        (2026, "sprint_qualifying"),
    ],
)
def test_sprint_detection_supports_event_format_variants(tmp_path, year, event_format):
    service = CalendarService(root_dir=tmp_path)
    events = service._normalize_schedule(year, _schedule(year, event_format))
    assert events[0].is_sprint


def test_sprint_detection_falls_back_to_session_names(tmp_path):
    service = CalendarService(root_dir=tmp_path)
    events = service._normalize_schedule(
        2026,
        _schedule(2026, "conventional", session1="Practice 1", session2="Sprint"),
    )
    assert events[0].is_sprint
