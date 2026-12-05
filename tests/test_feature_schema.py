import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apexgrid.features.build_features import FeatureEngineer
from apexgrid.features.weather_features import WeatherModel
from apexgrid.features.tire_degradation import TIRE_FEATURE_COLUMNS, build_tire_degradation_features


def _race_data():
    return pd.DataFrame([
        {
            "Round": 1,
            "Abbreviation": "VER",
            "TeamName": "Team A",
            "GridPosition": 1,
            "Position": 1,
            "ActualFinish": 1,
            "Status": "Finished",
            "Race": "Test GP",
            "Points": 25,
        },
        {
            "Round": 1,
            "Abbreviation": "HAM",
            "TeamName": "Team B",
            "GridPosition": 2,
            "Position": 2,
            "ActualFinish": 2,
            "Status": "Finished",
            "Race": "Test GP",
            "Points": 18,
        },
    ])


def test_empty_tire_input_preserves_schema():
    features = build_tire_degradation_features({}, ["VER", "HAM"], circuit_key="las_vegas")

    assert list(features.columns) == TIRE_FEATURE_COLUMNS
    assert features["Abbreviation"].tolist() == ["VER", "HAM"]


def test_missing_driver_telemetry_keeps_other_driver_rows():
    telemetry = {
        "fp1": pd.DataFrame([
            {"Abbreviation": "VER", "LapTimeSeconds": 90.0, "Stint": 1, "Compound": "MEDIUM"},
        ])
    }
    features = build_tire_degradation_features(
        telemetry, ["VER", "HAM"], circuit_key="las_vegas"
    )

    assert features["Abbreviation"].tolist() == ["VER", "HAM"]


def test_training_and_target_builders_tolerate_disabled_empty_subsystems():
    races = _race_data()
    qualis = races[["Abbreviation", "TeamName", "Position"]].assign(Round=1)
    engineer = FeatureEngineer(
        expected_grid_size=2,
        capabilities={
            "tire_degradation_modeling": False,
            "weather_aware_prediction": False,
        },
    )

    training = engineer.build_training_dataset(races, qualis, {1: {}}, [1])
    target = engineer.build_target_dataset(
        target_round=2,
        track_name="Test GP",
        quali_df=qualis,
        practice_sessions={},
        season_races_df=races,
        expected_grid_size=2,
    )

    assert training["Abbreviation"].tolist() == ["VER", "HAM"]
    assert target["Abbreviation"].tolist() == ["VER", "HAM"]
    circuit_features = [
        "circuit_laps",
        "circuit_length_km",
        "circuit_turns",
        "circuit_overtaking_ease",
        "circuit_is_street",
    ]
    for features in (training, target):
        assert set(circuit_features).issubset(features.columns)
        assert np.isfinite(features[circuit_features].to_numpy(dtype=float)).all()
        for col in (
            "clean_air_long_run_gap_pct",
            "grid_penalty_places",
            "team_quali_ewma",
            "tyre_compound_adjusted_quali_delta",
            "driver_circuit_history_ewma",
        ):
            assert col in features.columns


def test_target_builder_accepts_reduced_starter_count_and_rejects_oversized_grid():
    races = _race_data()
    qualis = races[["Abbreviation", "TeamName", "Position"]].assign(Round=1)
    engineer = FeatureEngineer(expected_grid_size=2)

    target = engineer.build_target_dataset(
        target_round=2,
        track_name="Test GP",
        quali_df=qualis,
        practice_sessions={},
        season_races_df=races,
        expected_grid_size=3,
    )
    assert len(target) == 2

    with pytest.raises(ValueError, match=r"Target feature count is 2 \(expected 1\.\.1\)"):
        engineer.build_target_dataset(
            target_round=2,
            track_name="Test GP",
            quali_df=qualis,
            practice_sessions={},
            season_races_df=races,
            expected_grid_size=1,
        )


def test_weather_features_use_weekend_sessions_and_respect_pre_fp1_mask():
    races = _race_data()
    qualis = races[["Abbreviation", "TeamName", "Position"]].assign(Round=1)
    weather = pd.DataFrame({
        "AirTemp": [35.0],
        "TrackTemp": [48.0],
        "Humidity": [30.0],
        "WindSpeed": [7.0],
        "Rainfall": [False],
    })
    engineer = FeatureEngineer(
        expected_grid_size=2,
        capabilities={"weather_aware_prediction": True},
    )

    training = engineer.build_training_dataset(
        races, qualis, {1: {"fp1": weather}}, [1], stage="after_fp1"
    )
    assert training["weather_confidence"].eq(0.85).all()

    model = WeatherModel()
    pre_fp1 = model.build_weather_features_for_stage(
        ["VER"], "australia", [weather], stage="pre_fp1"
    )
    after_fp1 = model.build_weather_features_for_stage(
        ["VER"], "australia", [weather], stage="after_fp1"
    )
    assert pre_fp1["weather_confidence"].iloc[0] == 0.30
    assert after_fp1["weather_confidence"].iloc[0] == 0.85


def test_track_lap_count_is_loaded_from_configuration():
    assert FeatureEngineer._get_track_total_laps("spa") == 44


def test_target_weather_uses_stage_filtered_sessions_and_respects_disabled_race_pace(monkeypatch):
    observed_sessions = []

    def capture_weather(drivers, circuit_key=None, session_weather_list=None, stage="after_qualifying"):
        observed_sessions.extend(session_weather_list or [])
        return pd.DataFrame({
            "Abbreviation": drivers,
            "weather_confidence": [0.85] * len(drivers),
        })

    monkeypatch.setattr(
        "apexgrid.features.build_features.build_weather_features", capture_weather
    )
    monkeypatch.setattr(
        "apexgrid.features.build_features.build_race_pace_features",
        lambda *args, **kwargs: pytest.fail("race-pace features should be disabled"),
    )
    fp1 = pd.DataFrame({"AirTemp": [20.0]})
    fp2 = pd.DataFrame({"AirTemp": [35.0]})
    grid = pd.DataFrame([
        {
            "Abbreviation": driver,
            "TeamName": team,
            "ActualStartingGrid": position,
            "simulation_start_rank": position,
            "GridPosition": position,
            "is_pit_lane_start": 0,
            "StartingGridStatus": "CLASSIFIED",
        }
        for driver, team, position in (("VER", "Team A", 1), ("HAM", "Team B", 2))
    ])
    engineer = FeatureEngineer(
        expected_grid_size=2,
        capabilities={
            "race_pace_intelligence": False,
            "weather_aware_prediction": True,
        },
    )

    target = engineer.build_target_dataset(
        target_round=2,
        track_name="Test GP",
        quali_df=None,
        practice_sessions={"fp1": fp1, "fp2": fp2},
        starting_grid_df=grid,
        stage="after_fp1",
        expected_grid_size=2,
        weekend_only=True,
    )

    assert len(observed_sessions) == 1
    assert observed_sessions[0] is fp1
    assert target["weather_confidence"].eq(0.85).all()


def test_track_profiles_have_valid_lap_counts_and_no_season_schedule_fields():
    config_path = Path(__file__).resolve().parents[1] / "src" / "apexgrid" / "config" / "tracks.json"
    tracks = json.loads(config_path.read_text(encoding="utf-8"))["tracks"]
    assert all(isinstance(track.get("laps"), int) and track["laps"] > 0 for track in tracks.values())
    assert all(
        not any(
            key.startswith(("round_", "sprint_weekend_", "known_penalties_"))
            for key in track
        )
        for track in tracks.values()
    )
