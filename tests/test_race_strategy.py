import json

import numpy as np
import pandas as pd

from apexgrid.features.race_pace import build_race_pace_features, extract_stints_from_laps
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


def test_fuel_correction_normalizes_lighter_later_laps():
    laps = pd.DataFrame([
        {
            "Driver": "VER",
            "LapNumber": lap,
            "LapTimeSeconds": 90.0,
            "Stint": 1,
            "Deleted": False,
            "Compound": "MEDIUM",
        }
        for lap in range(1, 7)
    ] + [{
        "Driver": "VER",
        "LapNumber": 7,
        "LapTimeSeconds": 90000.0,
        "Stint": 1,
        "Deleted": False,
        "Compound": "MEDIUM",
    }])
    stint = extract_stints_from_laps(laps)[0]
    assert stint["lap_count"] == 6
    # Later laps have lower fuel, so normalizing back to start-of-stint fuel load adds fuel_correction_per_lap * idx
    assert stint["fuel_adj_times"][-1] > stint["fuel_adj_times"][0]


def test_practice_features_exclude_pit_in_and_pit_out_laps():
    laps = pd.DataFrame([
        {"Driver": "VER", "LapTimeSeconds": 80.0, "PitInTime": pd.to_timedelta(1, unit="s")},
        {"Driver": "VER", "LapTimeSeconds": 81.0, "PitOutTime": pd.to_timedelta(1, unit="s")},
        {"Driver": "VER", "LapTimeSeconds": 90.0},
        {"Driver": "VER", "LapTimeSeconds": 90000.0},
    ])
    features = build_practice_features({"fp1": laps}, ["VER"])

    assert features.loc[0, "fp1_best_lap"] == 90.0
    assert features.loc[0, "fp1_laps"] == 1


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


def test_pre_qualifying_pit_strategy_ignores_qualifying_position():
    simulator = PitStrategySimulator()
    df_a = pd.DataFrame([
        {"Abbreviation": "VER", "QualifyingPosition": 1.0},
        {"Abbreviation": "HAM", "QualifyingPosition": 20.0},
    ])
    df_b = pd.DataFrame([
        {"Abbreviation": "VER", "QualifyingPosition": 20.0},
        {"Abbreviation": "HAM", "QualifyingPosition": 1.0},
    ])
    res_a = simulator.simulate_grid_strategies(df_a, total_laps=56, circuit_key="monza", stage="after_fp1")
    res_b = simulator.simulate_grid_strategies(df_b, total_laps=56, circuit_key="monza", stage="after_fp1")
    pd.testing.assert_frame_equal(res_a, res_b)
    assert (res_a["strategy_time_loss_sec"] == 0.0).all()


def test_feature_engineer_masks_before_pit_strategy_in_pre_qualifying():
    from apexgrid.features.build_features import FeatureEngineer

    fe = FeatureEngineer(
        expected_grid_size=2,
        capabilities={"pit_strategy_simulator": True, "race_pace_intelligence": False},
    )
    quali = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 1},
        {"Abbreviation": "HAM", "TeamName": "Ferrari", "Position": 20},
    ])
    quali_swapped = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull Racing", "Position": 20},
        {"Abbreviation": "HAM", "TeamName": "Ferrari", "Position": 1},
    ])
    t_a = fe.build_target_dataset(
        target_round=2,
        track_name="Monza",
        quali_df=quali,
        practice_sessions={},
        stage="after_fp1",
        track_key="monza",
        expected_grid_size=2,
    )
    t_b = fe.build_target_dataset(
        target_round=2,
        track_name="Monza",
        quali_df=quali_swapped,
        practice_sessions={},
        stage="after_fp1",
        track_key="monza",
        expected_grid_size=2,
    )
    assert t_a["QualifyingPosition"].isna().all()
    assert t_a.set_index("Abbreviation")["strategy_time_loss_sec"].sort_index().equals(
        t_b.set_index("Abbreviation")["strategy_time_loss_sec"].sort_index()
    )
