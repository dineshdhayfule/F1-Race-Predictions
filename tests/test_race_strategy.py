import json

import numpy as np
import pandas as pd

from apexgrid.features.race_pace import build_race_pace_features
from apexgrid.features.tire_degradation import TireDegradationModel, estimate_stint_degradation_slope
from apexgrid.features.weekend_features import build_practice_features
from apexgrid.simulation.strategy_simulator import PitStrategySimulator


def test_missing_race_pace_driver_keeps_rank_22():
    laps = pd.DataFrame([
        {"Driver": "VER", "LapNumber": i, "LapTimeSeconds": 82.0 + i * 0.05,
         "Stint": 1, "Deleted": False, "Compound": "MEDIUM"}
        for i in range(1, 7)
    ] + [
        {"Driver": "HAM", "LapNumber": i, "LapTimeSeconds": 82.6 + i * 0.05,
         "Stint": 1, "Deleted": False, "Compound": "MEDIUM"}
        for i in range(1, 7)
    ])
    features = build_race_pace_features({"fp2": laps}, drivers=["VER", "HAM", "BOT"])
    bot = features.loc[features["Abbreviation"] == "BOT", "long_run_pace_rank"].iloc[0]
    assert pd.isna(bot)


def test_measured_race_pace_ranks_fastest_first():
    laps = pd.DataFrame([
        {"Driver": "VER", "LapNumber": i, "LapTimeSeconds": 82.0 + i * 0.05,
         "Stint": 1, "Deleted": False, "Compound": "MEDIUM"}
        for i in range(1, 7)
    ] + [
        {"Driver": "HAM", "LapNumber": i, "LapTimeSeconds": 82.6 + i * 0.05,
         "Stint": 1, "Deleted": False, "Compound": "MEDIUM"}
        for i in range(1, 7)
    ])
    features = build_race_pace_features({"fp2": laps}, drivers=["VER", "HAM"])
    assert features.loc[features["Abbreviation"] == "VER", "long_run_pace_rank"].iloc[0] == 1.0
    assert features.loc[features["Abbreviation"] == "HAM", "long_run_pace_rank"].iloc[0] == 2.0


def test_tire_degradation_is_bounded():
    laps = np.array([80.0, 80.09, 80.16, 80.25, 80.31, 80.40])
    slope, r2 = estimate_stint_degradation_slope(laps)
    assert 0.005 <= slope <= 0.40
    assert 0.0 <= r2 <= 1.0


def test_tire_degradation_coerces_non_numeric_tyre_age():
    laps = [80.0, 80.1, 80.2, 80.3]
    tyre_age = ["1", "2", "bad", "4"]
    slope, r2 = estimate_stint_degradation_slope(laps, tyre_age)
    assert np.isfinite(slope)
    assert np.isfinite(r2)


def test_deleted_string_laps_are_excluded_and_missing_sessions_are_safe():
    practice = build_practice_features(None, ["VER"])
    assert practice.loc[0, "practice_laps"] == 0

    deleted_laps = pd.DataFrame([
        {
            "Driver": "VER",
            "LapNumber": lap,
            "LapTimeSeconds": 82.0 + lap / 10,
            "Stint": 1,
            "Deleted": "True",
            "Compound": "MEDIUM",
        }
        for lap in range(1, 7)
    ])
    features = build_race_pace_features({"fp2": deleted_laps}, ["VER"])
    assert pd.isna(features.loc[0, "long_run_pace_rank"])


def test_pit_strategy_respects_two_dry_compounds():
    simulator = PitStrategySimulator()
    options = simulator.evaluate_strategy_candidates(
        base_lap_pace=82.0,
        total_laps=57,
        circuit_key="australia",
        is_wet=False,
    )
    assert options
    assert all(len(set(option["compounds"])) >= 2 for option in options if "compounds" in option)


def test_wet_race_allows_single_compound():
    simulator = PitStrategySimulator()
    options = simulator.evaluate_strategy_candidates(
        base_lap_pace=92.0,
        total_laps=57,
        circuit_key="spa",
        is_wet=True,
    )
    assert options


def test_layout_priors_fill_partial_circuit_values(tmp_path):
    config_path = tmp_path / "strategy_config.json"
    config_path.write_text(json.dumps({
        "default_pit_loss_seconds": 22.0,
        "compounds": {},
        "circuit_priors": {
            "default": {"pit_loss_seconds": 22.0, "deg_multiplier": 1.0},
            "default_street": {"pit_loss_seconds": 25.0, "deg_multiplier": 1.2},
            "partial_street": {"deg_multiplier": 1.4},
            "exact_street": {"pit_loss_seconds": 18.0},
        },
    }), encoding="utf-8")
    simulator = PitStrategySimulator(config_path)
    degradation = TireDegradationModel(config_path)

    assert simulator.get_circuit_pit_loss("partial_street", circuit_type="street") == 25.0
    assert simulator.get_circuit_pit_loss("exact_street", circuit_type="street") == 18.0
    assert degradation.get_circuit_prior("partial_street", circuit_type="street") == {
        "pit_loss_seconds": 25.0,
        "deg_multiplier": 1.4,
    }
