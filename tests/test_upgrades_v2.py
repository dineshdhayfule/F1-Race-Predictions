from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from apexgrid.cli import menu, menu_helpers
from apexgrid.features.build_features import FeatureEngineer
from apexgrid.models.evaluate import ModelEvaluator, compute_pairwise_ordering_accuracy
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.simulation.strategy_simulator import PitStrategySimulator


def test_capability_ablation_preserves_feature_engineer_flags(tmp_path):
    pipeline = RacePredictionPipeline(root_dir=tmp_path)
    pipeline.feature_engineer.enable_tire_degradation = False
    pipeline.feature_engineer.enable_pit_strategy = False
    pipeline.feature_engineer.enable_weather = False

    races = pd.DataFrame([
        {"Round": r, "Abbreviation": d, "TeamName": t, "GridPosition": p, "Position": p, "ActualFinish": p, "Status": "Finished"}
        for r in (1, 2)
        for p, (d, t) in enumerate([("VER", "Red Bull"), ("NOR", "McLaren")], start=1)
    ])
    qualis = races[["Round", "Abbreviation", "TeamName", "Position"]].copy()

    ablation = pipeline.evaluate_capability_ablation(
        races_df=races,
        qualis_df=qualis,
        practice_sessions_by_round={1: {}, 2: {}},
        train_rounds=[1, 2],
        capability_profiles={
            "baseline": {"race_pace_intelligence": True, "tire_degradation_modeling": False, "pit_strategy_simulator": False, "weather_aware_prediction": False},
            "all_enabled": {"race_pace_intelligence": True, "tire_degradation_modeling": True, "pit_strategy_simulator": True, "weather_aware_prediction": True},
        },
    )
    assert [p["profile"] for p in ablation["profiles"]] == ["baseline", "all_enabled"]
    assert pipeline.feature_engineer.enable_tire_degradation is False
    assert pipeline.feature_engineer.enable_pit_strategy is False
    assert pipeline.feature_engineer.enable_weather is False


def test_strategy_simulator_circuit_scaled_pace_and_dynamic_windows():
    sim = PitStrategySimulator()
    spa_pace = sim.resolve_nominal_lap_pace(circuit_key="spa")
    unknown_pace = sim.resolve_nominal_lap_pace(circuit_key="nonexistent_circuit_xyz")
    assert spa_pace > 100.0
    assert unknown_pace == 85.0

    cands = sim.evaluate_strategy_candidates(85.0, total_laps=57, circuit_key="bahrain", is_wet=False)
    mh_splits = sorted(c["pit_laps"][0] for c in cands if c["compounds"] == ["MEDIUM", "HARD"])
    assert len(mh_splits) >= 3


def test_monte_carlo_grid_tier_variance_and_pairwise_metric():
    assert compute_pairwise_ordering_accuracy([1, 2, 3], [1.0, 2.0, 3.0]) == 1.0
    assert compute_pairwise_ordering_accuracy([1, 2, 3], [3.0, 2.0, 1.0]) == 0.0

    target = pd.DataFrame({
        "Abbreviation": [f"D{i}" for i in range(1, 21)],
        "TeamName": [f"T{i // 2}" for i in range(1, 21)],
        "GridPosition": list(range(1, 21)),
        "StartingGridStatus": ["CLASSIFIED"] * 20,
        "is_pit_lane_start": [0] * 20,
    })
    scores = np.arange(1.0, 21.0)
    sim_flat = MonteCarloSimulator({"random_seed": 42, "monte_carlo": {"default_simulations": 200, "grid_tier_variance_scale": 0.0}})
    sim_tiered = MonteCarloSimulator({"random_seed": 42, "monte_carlo": {"default_simulations": 200, "grid_tier_variance_scale": 0.25}})
    res_flat, _ = sim_flat.simulate(target, scores, n_simulations=200)
    res_tiered, _ = sim_tiered.simulate(target, scores, n_simulations=200)
    assert not np.allclose(res_flat["ExpectedFinish"].values, res_tiered["ExpectedFinish"].values)

    df = pd.DataFrame([
        {"Round": r, "Abbreviation": f"D{i}", "ActualFinish": float(i), "PaceEligible": 1, "f": float(i) + (r % 2) * 0.1}
        for r in range(1, 6)
        for i in range(1, 5)
    ])
    evaluator = ModelEvaluator({"features": ["f"], "validation": {"min_train_rounds": 3, "min_train_samples": 6}, "models": {}, "random_seed": 42})
    wf = evaluator.evaluate_walk_forward(df)
    assert all("pairwise_accuracy" in row for row in wf["ensemble_comparisons"])


def test_weekend_only_provisional_grid_filters_deleted_and_normalizes_compound():
    engineer = FeatureEngineer(expected_grid_size=2)
    fp1 = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull", "LapTimeSeconds": 78.0, "Compound": "SOFT", "Deleted": True},
        {"Abbreviation": "VER", "TeamName": "Red Bull", "LapTimeSeconds": 80.0, "Compound": "HARD", "Deleted": False},
        {"Abbreviation": "NOR", "TeamName": "McLaren", "LapTimeSeconds": 79.8, "Compound": "SOFT", "Deleted": False},
    ])
    # VER on HARD (80.0 - 0.55 = 79.45) beats NOR on SOFT (79.8 - (-0.65) = 80.45)
    target = engineer.build_target_dataset(
        target_round=1,
        track_name="Bahrain",
        quali_df=None,
        practice_sessions={"fp1": fp1},
        stage="after_fp1",
        expected_grid_size=2,
        weekend_only=True,
    )
    ver_grid = target.loc[target["Abbreviation"] == "VER", "provisional_grid_position"].iloc[0]
    nor_grid = target.loc[target["Abbreviation"] == "NOR", "provisional_grid_position"].iloc[0]
    assert ver_grid == 1.0
    assert nor_grid == 2.0


def test_menu_helpers_reexports_match_menu():
    assert menu.get_available_stages_for_event is menu_helpers.get_available_stages_for_event
    assert menu.format_grid_display is menu_helpers.format_grid_display
    assert menu.select_probability_podium is menu_helpers.select_probability_podium
    assert menu.ReadinessAuditResult is menu_helpers.ReadinessAuditResult
