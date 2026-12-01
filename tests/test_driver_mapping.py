import pandas as pd

from apexgrid.utils.driver_mapping import resolve_driver_metadata


def test_driver_metadata_uses_catalog_when_session_values_are_missing():
    session = pd.DataFrame([{
        "Abbreviation": "VER",
        "FullName": pd.NA,
        "DriverNumber": pd.NA,
        "TeamName": pd.NA,
    }])

    metadata = resolve_driver_metadata("VER", session)

    assert metadata == {
        "full_name": "Max Verstappen",
        "number": 3,
        "default_team": "Red Bull Racing",
    }
