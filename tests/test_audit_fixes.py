from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from apexgrid.cli.menu import InteractiveMenu
from apexgrid.data.grid_retriever import StartingGridRetriever
from apexgrid.features.build_features import FeatureEngineer, apply_stage_feature_mask
from apexgrid.features.tire_degradation import build_tire_degradation_features
from apexgrid.historical.qualifying_service import HistoricalQualifyingService
from apexgrid.models.predict import Predictor
from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator
from apexgrid.pipeline.report_writer import PredictionReportWriter
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.simulation.race_control_model import RaceControlModel
from apexgrid.simulation.strategy_simulator import PitStrategySimulator


def test_predict_deterministic_respects_permanent_35_pct_grid_weight():
    cfg = {
        "features": ["grid_norm"],
        "blending": {
            "ml_weight": 0.65,
            "grid_weight": 0.35,
            "circuit_aware": True,
            "circuit_weights": {
                "permanent": {"grid_weight": 0.35, "ml_weight": 0.65},
            },
        },
        "model_selection": {"mode": "rf"},
    }
    predictor = Predictor(cfg)
    imputer = MagicMock()
    imputer.transform.side_effect = lambda X: X.values
    rf = MagicMock()
    rf.predict.return_value = np.array([10.0, 10.0])

    df = pd.DataFrame([
        {"Abbreviation": "VER", "TeamName": "Red Bull", "GridPosition": 1, "grid_norm": 0.0},
        {"Abbreviation": "NOR", "TeamName": "McLaren", "GridPosition": 2, "grid_norm": 0.05},
    ])
    _, scores = predictor.predict_deterministic(
        df,
        imputer=imputer,
        rf_model=rf,
        circuit_type="permanent",
        model_mode="rf",
        stage="after_qualifying",
    )
    # 0.65 * 10.0 + 0.35 * 1.0 = 6.85 (not 0.55 * 10 + 0.45 * 1 = 5.95)
    assert np.isclose(scores[0], 6.85, atol=1e-4)


def test_weekend_only_provisional_grid_parses_raw_laptime():
    engineer = FeatureEngineer(expected_grid_size=2)
    fp1 = pd.DataFrame([
        {"Abbreviation": "NOR", "TeamName": "McLaren", "LapTime": "1:20.500"},
        {"Abbreviation": "VER", "TeamName": "Red Bull", "LapTime": "1:20.100"},
    ])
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


def test_pre_fp1_masks_all_pit_strategy_columns():
    df = pd.DataFrame([{
        "Abbreviation": "VER",
        "optimal_strategy_stops": 1,
        "strategy_time_loss_sec": 0.5,
        "recommended_strategy": "1-Stop (M-H)",
        "alternative_strategy": "2-Stop (M-H-M)",
        "strategy_delta_seconds": 1.2,
        "strategy_confidence": 0.8,
    }])
    masked = apply_stage_feature_mask(df, "pre_fp1")
    for col in (
        "optimal_strategy_stops",
        "strategy_time_loss_sec",
        "recommended_strategy",
        "alternative_strategy",
        "strategy_delta_seconds",
        "strategy_confidence",
    ):
        assert pd.isna(masked[col].iloc[0])


def test_menu_display_prediction_results_handles_nan_optimal_stops(tmp_path, capsys):
    menu = InteractiveMenu(root_dir=tmp_path)
    menu._display_prediction_results({
        "predictions": pd.DataFrame([{
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "ExpectedFinish": 1.0,
            "WinProbability": 70.0,
            "Top3Probability": 90.0,
            "PointsProbability": 98.0,
            "P5": 1,
            "P95": 3,
            "RecommendedStrategy": "1-Stop",
            "OptimalStops": np.nan,
            "StrategyDeltaSec": None,
        }]),
        "track_name": "Bahrain",
        "year": 2026,
        "stage": "after_qualifying",
        "output_dir": "",
    })
    out = capsys.readouterr().out
    assert "VER" in out
    assert "1-Stop" in out


def test_grid_retriever_handles_null_penalty_fields(tmp_path):
    retriever = StartingGridRetriever(root_dir=tmp_path)
    df = retriever._manifest_to_dataframe(
        manifest_data={
            "grid": [{
                "driver": "VER",
                "team": "Red Bull",
                "grid_pos": 1,
                "qualifying_pos": 1,
                "grid_penalty_places": None,
                "GridPenalty": None,
                "is_pit_lane_start": None,
                "grid_vs_quali_delta": None,
            }]
        },
        expected_grid_size=1,
    )
    assert len(df) == 1
    assert df["grid_penalty_places"].iloc[0] == 0


def test_post_race_evaluator_validates_columns_and_nan_predictions():
    evaluator = PostRaceEvaluator()
    with pytest.raises(ValueError, match="Position"):
        evaluator.evaluate(
            pd.DataFrame([{"Abbreviation": "VER", "PredictedPosition": 1, "ExpectedFinish": 1.0, "Top3Probability": 50.0}]),
            pd.DataFrame([{"Abbreviation": "VER", "Status": "Finished"}]),
        )

    metrics = evaluator.evaluate(
        pd.DataFrame([{"Abbreviation": "VER", "ExpectedFinish": np.nan, "PredictedPosition": np.nan, "Top3Probability": 50.0}]),
        pd.DataFrame([{"Abbreviation": "VER", "Position": 1, "Status": "Finished"}]),
    )
    assert metrics["top1_overlap"] == 0


def test_race_control_single_sim_vsc_mutually_exclusive_with_sc():
    model = RaceControlModel()
    rng = np.random.default_rng(123)
    for _ in range(20):
        _, events = model.simulate_race_control_disruptions(
            np.array([1.0, 2.0, 3.0]),
            p_sc=1.0,
            p_vsc=1.0,
            p_red_flag=0.0,
            rng=rng,
        )
        assert events["safety_car"] is True
        assert events["vsc"] is False


def test_strategy_simulator_handles_zero_laps_and_empty_grid():
    sim = PitStrategySimulator()
    assert sim.evaluate_strategy_candidates(85.0, total_laps=0, is_wet=False) == []
    empty_res = sim.simulate_grid_strategies(pd.DataFrame())
    assert empty_res.empty


def test_monte_carlo_zero_active_resets_last_sim_finishes():
    sim = MonteCarloSimulator({"random_seed": 42, "monte_carlo": {"default_simulations": 20}})
    sim.last_sim_finishes = np.array([[1, 2]])
    dns_only = pd.DataFrame([{
        "Abbreviation": "VER",
        "TeamName": "Red Bull",
        "GridPosition": 1,
        "StartingGridStatus": "DNS",
        "is_pit_lane_start": 0,
    }])
    sim.simulate(dns_only, np.array([1.0]), n_simulations=20)
    assert sim.last_sim_finishes.shape == (0, 0)


def test_report_writer_renders_na_for_nan_probabilities(tmp_path):
    writer = PredictionReportWriter({})
    out_path = tmp_path / "report.md"
    writer.write_markdown_report(
        report_path=out_path,
        track_name="Bahrain",
        year=2026,
        stage="after_qualifying",
        target_round=1,
        penalties={},
        sim_results=pd.DataFrame([{
            "PredictedPosition": 1,
            "Abbreviation": "VER",
            "TeamName": "Red Bull",
            "ActualStartingGrid": 1,
            "is_pit_lane_start": 0,
            "ExpectedFinish": 1.0,
            "MedianFinish": 1,
            "WinProbability": np.nan,
            "Top3Probability": np.nan,
            "Top5Probability": np.nan,
            "PointsProbability": np.nan,
            "P5": 1,
            "P95": 2,
        }]),
        comp_df=pd.DataFrame(),
        sim_meta={"n_simulations": 100},
    )
    text = out_path.read_text(encoding="utf-8")
    assert "nan%" not in text.lower()
    assert "| N/A | N/A | N/A | N/A |" in text


def test_tire_degradation_coerces_string_laptimeseconds():
    df = pd.DataFrame([
        {"Driver": "VER", "LapNumber": i, "LapTimeSeconds": str(82.0 + i * 0.1), "Stint": 1, "Compound": "MEDIUM"}
        for i in range(1, 7)
    ])
    res = build_tire_degradation_features({"fp2": df}, ["VER"], circuit_key="bahrain")
    assert res["tyre_deg_confidence"].iloc[0] > 0.20


def test_qualifying_service_pagination_and_three_part_timestamp():
    api = MagicMock()
    api.get_json.side_effect = [
        {
            "MRData": {
                "total": "2",
                "limit": "1",
                "RaceTable": {
                    "Races": [{
                        "round": "1",
                        "QualifyingResults": [{
                            "position": "1",
                            "Driver": {"driverId": "verstappen", "givenName": "Max", "familyName": "Verstappen"},
                            "Constructor": {"constructorId": "red_bull", "name": "Red Bull"},
                            "Q1": "1:30.000",
                        }],
                    }],
                },
            },
        },
        {
            "MRData": {
                "total": "2",
                "limit": "1",
                "RaceTable": {
                    "Races": [{
                        "round": "1",
                        "QualifyingResults": [{
                            "position": "2",
                            "Driver": {"driverId": "norris", "givenName": "Lando", "familyName": "Norris"},
                            "Constructor": {"constructorId": "mclaren", "name": "McLaren"},
                            "Q1": "1:30.200",
                        }],
                    }],
                },
            },
        },
    ]
    svc = HistoricalQualifyingService(api_client=api)
    res = svc.get_season_qualifying(2024)
    assert len(res[1]) == 2
    assert api.get_json.call_count == 2
    assert svc._calculate_gap("1:00:00.000", "1:00:01.250") == "+1.250"


def test_post_race_evaluator_excludes_dnf_with_numeric_position():
    evaluator = PostRaceEvaluator()
    sim_results = pd.DataFrame([
        {"Abbreviation": "VER", "PredictedPosition": 1, "ExpectedFinish": 1.0, "Top3Probability": 90.0},
        {"Abbreviation": "NOR", "PredictedPosition": 2, "ExpectedFinish": 2.0, "Top3Probability": 80.0},
        {"Abbreviation": "LEC", "PredictedPosition": 3, "ExpectedFinish": 3.0, "Top3Probability": 70.0},
    ])
    actual_race = pd.DataFrame([
        {"Abbreviation": "VER", "Position": 1, "Status": "Finished"},
        {"Abbreviation": "NOR", "Position": 2, "Status": "+1 Lap"},
        {"Abbreviation": "LEC", "Position": 3, "Status": "Engine"},
    ])
    metrics = evaluator.evaluate(sim_results, actual_race)
    assert metrics["classified_count"] == 2
    assert metrics["retirements_count"] == 1
    assert metrics["mae_expected"] == 0.0
