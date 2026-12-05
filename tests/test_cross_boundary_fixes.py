import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.data_loader import DataLoader, is_historical_sprint_round
from apexgrid.features.grid_conversion import compute_grid_conversion_map
from apexgrid.features.season_features import build_season_form
from apexgrid.features.weather_features import WeatherModel
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline


def test_season_form_team_ewma_order_invariant_and_dnf_imputed():
    r1 = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": 1, "GridPosition": 1, "Status": "Finished", "Points": 25},
        {"Round": 1, "Abbreviation": "PER", "TeamName": "Red Bull", "Position": 5, "GridPosition": 5, "Status": "Finished", "Points": 10},
        {"Round": 2, "Abbreviation": "VER", "TeamName": "Red Bull", "Position": np.nan, "GridPosition": 1, "Status": "Engine", "Points": 0},
        {"Round": 2, "Abbreviation": "PER", "TeamName": "Red Bull", "Position": 3, "GridPosition": 4, "Status": "Finished", "Points": 15},
    ])
    r1_rev = r1.iloc[[1, 0, 3, 2]].copy()

    d1, t1 = build_season_form(target_round=3, races_df=r1)
    d2, t2 = build_season_form(target_round=3, races_df=r1_rev)

    assert t1["Red Bull"]["team_finish_ewma"] == t2["Red Bull"]["team_finish_ewma"]
    assert d1["VER"]["avg_finish"] == 1.0
    assert d1["VER"]["driver_finish_ewma"] == 1.0
    assert d1["VER"]["driver_dnf_rate"] == 0.5


def test_weather_preserves_rain_prob_without_rainfall_col_and_resolves_root_dir(tmp_path):
    cfg_dir = tmp_path / "src" / "apexgrid" / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "tracks.json").write_text(json.dumps({
        "tracks": {
            "spa": {
                "display_name": "Spa",
                "aliases": ["custom_spa_alias"],
                "circuit_type": "permanent",
                "laps": 44,
                "track_length_km": 7.004,
                "turns": 19,
                "overtaking_ease": 0.7,
            }
        }
    }), encoding="utf-8")
    (cfg_dir / "strategy_config.json").write_text(json.dumps({"wet_weather": {}}), encoding="utf-8")

    model = WeatherModel(root_dir=tmp_path)
    obs = pd.DataFrame({"AirTemp": [18.0], "TrackTemp": [26.0]})
    feats = model.build_weather_features_for_stage(["VER"], "custom_spa_alias", [obs], stage="after_fp1")
    assert feats["rain_probability"].iloc[0] == 0.50


def test_grid_conversion_includes_p24_in_backmarkers():
    df = pd.DataFrame([
        {"GridPosition": 24, "Position": 24, "Status": "Finished"},
    ])
    conv = compute_grid_conversion_map(df, expected_grid_size=24, shrinkage_m=0.0)
    assert conv[24]["expected_grid_finish"] == 24.0


def test_data_loader_respects_configured_dirs_and_processed_practice_fallback(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "settings.json").write_text(json.dumps({
        "paths": {
            "raw_data_dir": "custom_raw",
            "processed_data_dir": "custom_proc",
        }
    }), encoding="utf-8")
    raw_season = tmp_path / "custom_raw" / "season" / "2024"
    proc_season = tmp_path / "custom_proc" / "season" / "2024"
    raw_season.mkdir(parents=True)
    proc_season.mkdir(parents=True)

    pd.DataFrame([{"Abbreviation": "VER", "Position": 1}]).to_csv(raw_season / "2024_round_1_race.csv", index=False)
    pd.DataFrame([{"Abbreviation": "VER", "Position": 1}]).to_csv(raw_season / "2024_round_1_sprint_race.csv", index=False)
    pd.DataFrame([{"Abbreviation": "VER", "LapTimeSeconds": 80.0}]).to_csv(proc_season / "2024_round_1_fp1.csv", index=False)

    monkeypatch.setattr("apexgrid.utils.paths.get_runtime_root", lambda: tmp_path)
    assert is_historical_sprint_round(2024, 1) is True

    loader = DataLoader(root_dir=tmp_path)
    monkeypatch.setattr(loader, "is_sprint_weekend", lambda **_: True)
    sessions = loader.load_all_practice_sessions(2024, [1])
    assert sessions[1]["fp1"] is not None
    assert sessions[1]["sprint_race"] is not None


def _write_multi_round_workspace(tmp_path: Path, sprint_round: int = 2) -> None:
    season_dir = tmp_path / "data" / "raw" / "season" / "2026"
    season_dir.mkdir(parents=True, exist_ok=True)
    drivers = [(f"D{i:02d}", f"Team_{i // 2}") for i in range(1, 23)]
    for rnd in range(1, 5):
        pd.DataFrame([
            {"Round": rnd, "Abbreviation": d, "TeamName": t, "Position": i, "GridPosition": i, "Status": "Finished", "Points": max(0, 26 - i), "Race": "Italian Grand Prix"}
            for i, (d, t) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2026_round_{rnd}_race.csv", index=False)
        pd.DataFrame([
            {"Round": rnd, "Abbreviation": d, "TeamName": t, "Position": i, "Q1": f"1:2{i // 10}.{i % 10}00"}
            for i, (d, t) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2026_round_{rnd}_qualifying.csv", index=False)
        pd.DataFrame([
            {"Abbreviation": d, "TeamName": t, "LapNumber": 5, "LapTimeSeconds": 81.0 + i * 0.2}
            for i, (d, t) in enumerate(drivers, start=1)
        ]).to_csv(season_dir / f"2026_round_{rnd}_fp1.csv", index=False)
        if rnd == sprint_round:
            pd.DataFrame([
                {"Abbreviation": d, "TeamName": t, "Position": i}
                for i, (d, t) in enumerate(drivers, start=1)
            ]).to_csv(season_dir / f"2026_round_{rnd}_sprint_race.csv", index=False)

    # Round 5 target weekend
    pd.DataFrame([
        {"Abbreviation": d, "TeamName": t, "LapNumber": 5, "LapTimeSeconds": 80.5 + i * 0.2}
        for i, (d, t) in enumerate(drivers, start=1)
    ]).to_csv(season_dir / "2026_round_5_fp1.csv", index=False)
    pd.DataFrame([
        {"Abbreviation": d, "TeamName": t, "Position": i, "Q1": f"1:2{i // 10}.{i % 10}00"}
        for i, (d, t) in enumerate(drivers, start=1)
    ]).to_csv(season_dir / "2026_round_5_qualifying.csv", index=False)


@pytest.mark.slow
def test_qualifying_and_race_auto_end_to_end_without_mocking_loaders(tmp_path):
    _write_multi_round_workspace(tmp_path, sprint_round=2)
    pipeline = RacePredictionPipeline(root_dir=tmp_path)

    events = {
        rnd: SimpleNamespace(round_number=rnd, circuit_key="monza", event_name="Italian Grand Prix", is_sprint=(rnd == 2))
        for rnd in range(1, 6)
    }

    with (
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_round", side_effect=lambda y, r: events.get(r)),
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_circuit", return_value=events[5]),
        patch("apexgrid.data.grid_retriever.StartingGridRetriever._fetch_f1_website_live", return_value=None),
        patch("apexgrid.data.grid_retriever.StartingGridRetriever._fetch_openf1_live", return_value=None),
    ):
        q_res = pipeline.qualifying_predictor.predict(track_key="monza", year=2026, round_num=5, stage="after_fp1", model="auto")
        assert len(q_res["predictions"]) == 22
        assert q_res["calibration_source"] == "walk_forward_oof"

        r_res = pipeline.run(track_key="monza", year=2026, round_num=5, stage="after_qualifying", model="auto", n_simulations=100)
        assert len(r_res["predictions"]) == 22
        assert r_res["is_out_of_sample"] is True
        assert r_res["selected_mae"] is not None
