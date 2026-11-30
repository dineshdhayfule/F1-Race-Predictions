from types import SimpleNamespace

import pandas as pd

from apexgrid.data.collect_season import validate_and_format_session_laps
from apexgrid.data.session_validation import validate_session_dataframe


def test_session_lap_extraction_preserves_columns_and_original_positions():
    session = SimpleNamespace(
        laps=pd.DataFrame(
            {
                "Driver": ["VER", "HAM", "SC"],
                "LapNumber": [1, 1, 1],
                "LapTime": pd.to_timedelta(
                    ["0 days 00:01:30", "0 days 00:01:31", "0 days 00:02:00"]
                ),
                "Position": [3, 7, 99],
                "Sector1Time": pd.to_timedelta(
                    ["0 days 00:00:28", "0 days 00:00:29", "0 days 00:00:30"]
                ),
                "Compound": ["SOFT", "MEDIUM", None],
            }
        ),
        date="2026-03-08",
        event=None,
    )

    valid, message, result = validate_and_format_session_laps(
        session=session,
        expected_year=2026,
        expected_round=1,
        event_name="Australian Grand Prix",
        circuit_name="Albert Park",
        country="Australia",
        canonical_type="Race",
        original_session_name="Race",
    )

    assert valid is True
    assert message == "VALID"
    assert result is not None
    assert result["Abbreviation"].tolist() == ["VER", "HAM"]
    assert result["Position"].tolist() == [3, 7]
    assert {"LapNumber", "LapTime", "LapTimeSeconds", "Sector1Time", "Compound"}.issubset(
        result.columns
    )
    assert result["LapTimeSeconds"].tolist() == [90.0, 91.0]
    assert result["Session"].eq("Race").all()
    assert result["Year"].eq(2026).all()


def test_session_lap_extraction_does_not_fall_back_to_driver_results():
    session = SimpleNamespace(
        laps=pd.DataFrame(),
        results=pd.DataFrame(
            {"Abbreviation": ["VER"], "Position": [1]}
        ),
        date=None,
        event=None,
    )

    valid, message, result = validate_and_format_session_laps(
        session=session,
        expected_year=2026,
        expected_round=1,
        event_name="Australian Grand Prix",
        circuit_name="Albert Park",
        country="Australia",
        canonical_type="Qualifying",
    )

    assert valid is False
    assert "No lap-level records" in message
    assert result is None



def test_session_validation_accepts_lap_level_qualifying_and_race_data():
    laps = pd.DataFrame(
        {
            "Abbreviation": ["VER", "HAM"],
            "LapNumber": [1, 2],
            "LapTime": pd.to_timedelta(
                ["0 days 00:01:30", "0 days 00:01:31"]
            ),
            "LapTimeSeconds": [90.0, 91.0],
        }
    )

    for session_slug in ("qualifying", "sprint_qualifying", "sprint_race", "race"):
        valid, errors = validate_session_dataframe(laps, session_slug)
        assert valid is True, errors
