"""Tests for RacePredictionPipeline, PostRaceEvaluator, and PredictionReportWriter."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.pipeline.report_writer import format_optional_metric


def test_pipeline_restores_state_on_failure_and_clears_dnf_in_weekend_only(isolated_root):
    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    orig_cols = list(pipeline.model_trainer.feature_cols)
    orig_grid_size = pipeline.feature_engineer.expected_grid_size
    orig_tire_deg = pipeline.feature_engineer.enable_tire_degradation
    orig_pit_strategy = pipeline.feature_engineer.enable_pit_strategy

    event = SimpleNamespace(
        round_number=5, circuit_key="monza", event_name="Italian Grand Prix", is_sprint=False
    )
    with (
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_round", return_value=event),
        patch.object(pipeline, "_load_and_build_features", side_effect=RuntimeError("boom")),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            pipeline.run(
                track_key="monza",
                year=2026,
                round_num=5,
                capabilities={
                    "tire_degradation_modeling": not orig_tire_deg,
                    "pit_strategy_simulator": not orig_pit_strategy,
                },
            )

    assert pipeline.feature_engineer.enable_tire_degradation is orig_tire_deg
    assert pipeline.feature_engineer.enable_pit_strategy is orig_pit_strategy
    assert pipeline.feature_engineer.expected_grid_size == orig_grid_size
    assert list(pipeline.model_trainer.feature_cols) == orig_cols

    assert not hasattr(pipeline, "dnf_hazard_model")
    ctx = {
        "year": 2026,
        "stage": "after_qualifying",
        "model_choice": "weekend_only",
        "custom_weights": None,
        "weekend_only": True,
        "track_profile": SimpleNamespace(circuit_type="permanent"),
    }
    data_ctx = {
        "starting_grid_df": None,
        "training_features": None,
        "target_features": pd.DataFrame([{"Abbreviation": "VER", "TeamName": "Red Bull", "GridPosition": 1}]),
        "effective_features": ["GridPosition"],
    }
    model_ctx = pipeline._fit_and_evaluate_models(ctx, data_ctx)
    assert model_ctx["driver_dnf_probs"] is None
    assert model_ctx["dnf_model_status"] == "DEFAULT_FALLBACK"
    assert not hasattr(pipeline, "dnf_hazard_model")


def test_hybrid_mode_uses_own_residuals_not_winner_residuals(isolated_root):
    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    eval_stub = {
        "validation_rounds": [4, 5],
        "is_out_of_sample": True,
        "validation_status": "CHRONOLOGICAL_WALK_FORWARD",
        "best_model_name": "100% Ridge",
        "best_mae": 1.0,
        "selected_residuals": np.array([9.0, 9.0]),
        "actuals": np.array([1.0, 2.0]),
        "round_predictions": {
            "100% Ridge": [10.0, 11.0],
            "100% RF": [1.0, 2.0],
            "100% XGB": [1.0, 2.0],
            "60% RF / 40% XGB": [1.0, 2.0],
        },
        "rf_residuals": np.array([0.0, 0.0]),
        "xgb_residuals": np.array([0.0, 0.0]),
        "ensemble_comparisons": [
            {"model_name": "100% Ridge", "mae": 1.0, "rf_weight": 0.0},
            {"model_name": "60% RF / 40% XGB", "mae": 0.0, "rf_weight": 0.60},
        ],
    }
    dummy_imputer = SimpleNamespace(transform=lambda X: X.to_numpy())
    dummy_model = SimpleNamespace(predict=lambda X: np.ones(len(X), dtype=float))
    pipeline.model_evaluator.evaluate_walk_forward = lambda *a, **kw: eval_stub
    pipeline.model_trainer.fit = lambda *a, **kw: (dummy_imputer, dummy_model, dummy_model, ["f"])

    ctx = {
        "year": 2026,
        "stage": "after_qualifying",
        "model_choice": "hybrid",
        "custom_weights": None,
        "weekend_only": False,
        "track_profile": SimpleNamespace(circuit_type="permanent"),
    }
    data_ctx = {
        "starting_grid_df": None,
        "training_features": pd.DataFrame([{"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "PaceEligible": 1, "f": 1.0}]),
        "target_features": pd.DataFrame([{"Abbreviation": "VER", "TeamName": "Red Bull", "GridPosition": 1, "f": 1.0}]),
        "effective_features": ["f"],
    }
    model_ctx = pipeline._fit_and_evaluate_models(ctx, data_ctx)
    np.testing.assert_array_equal(model_ctx["residuals"], np.array([0.0, 0.0]))
    assert model_ctx["selection_method"] == "User Selected Hybrid (60% RF / 40% XGB)"


def test_post_race_evaluator_metrics_and_validation():
    evaluator = PostRaceEvaluator()
    with pytest.raises(ValueError, match="Position"):
        evaluator.evaluate(
            pd.DataFrame([{"Abbreviation": "VER", "PredictedPosition": 1, "ExpectedFinish": 1.0, "Top3Probability": 50.0}]),
            pd.DataFrame([{"Abbreviation": "VER", "Status": "Finished"}]),
        )

    nan_metrics = evaluator.evaluate(
        pd.DataFrame([{"Abbreviation": "VER", "ExpectedFinish": np.nan, "PredictedPosition": np.nan, "Top3Probability": 50.0}]),
        pd.DataFrame([{"Abbreviation": "VER", "Position": 1, "Status": "Finished"}]),
    )
    assert nan_metrics["top1_overlap"] == 0

    simulated = pd.DataFrame(
        [
            {"Abbreviation": "VER", "ExpectedFinish": 1.0, "PredictedPosition": 1, "Top3Probability": 80.0, "DNFProbability": np.nan},
            {"Abbreviation": "HAM", "ExpectedFinish": np.nan, "PredictedPosition": 2, "Top3Probability": 20.0, "DNFProbability": 90.0},
        ]
    )
    actual = pd.DataFrame(
        [
            {"Abbreviation": "VER", "Position": 1, "Status": "Finished"},
            {"Abbreviation": "HAM", "Position": np.nan, "Status": "Engine"},
        ]
    )
    metrics = evaluator.evaluate(simulated, actual)
    assert metrics["mae_expected"] == pytest.approx(0.0)
    assert metrics["dnf_brier_score"] == pytest.approx(0.01)
    assert metrics["dnf_accuracy"] == pytest.approx(1.0)

    # Omitting ExpectedFinish and PredictedPosition should not raise KeyError
    minimal_sim = pd.DataFrame([{"Abbreviation": "VER", "Top3Probability": 80.0}])
    minimal_metrics = evaluator.evaluate(minimal_sim, actual.iloc[:1])
    assert np.isnan(minimal_metrics["mae_expected"])
    assert np.isnan(minimal_metrics["mae_predicted"])
    assert minimal_metrics["top1_overlap"] == 0


def test_report_formatter_and_markdown_output(isolated_root):
    assert format_optional_metric(1.23456) == "1.235"
    assert format_optional_metric(None) == "N/A"
    assert format_optional_metric(np.nan) == "N/A"
    assert format_optional_metric(np.inf) == "N/A"
    assert format_optional_metric("-inf") == "N/A"

    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    sim_results = pd.DataFrame(
        [
            {
                "PredictedPosition": 1,
                "Abbreviation": "VER",
                "TeamName": "Red Bull",
                "ActualStartingGrid": 1,
                "is_pit_lane_start": 0,
                "ExpectedFinish": 1.2,
                "MedianFinish": 1,
                "WinProbability": 55.0,
                "Top3Probability": 80.0,
                "Top5Probability": 90.0,
                "PointsProbability": 95.0,
                "P5": 1,
                "P95": 3,
            },
            {
                "PredictedPosition": 2,
                "Abbreviation": "HAM",
                "TeamName": "Mercedes",
                "ActualStartingGrid": 2,
                "is_pit_lane_start": 0,
                "ExpectedFinish": 2.1,
                "MedianFinish": 2,
                "WinProbability": 25.0,
                "Top3Probability": 70.0,
                "Top5Probability": 85.0,
                "PointsProbability": 90.0,
                "P5": 1,
                "P95": 4,
            },
        ]
    )
    original_order = sim_results[["Abbreviation", "PredictedPosition"]].copy()
    comp_df = pd.DataFrame([{"model_name": "Manual RF", "mae": None, "medae": np.nan, "rmse": np.inf, "spearman": None}])
    report_path = isolated_root / "outputs" / "prediction.md"

    pipeline._write_markdown_report(
        report_path=report_path,
        track_name="Qatar",
        year=2026,
        stage="pre_fp1",
        target_round=22,
        penalties={},
        sim_results=sim_results,
        comp_df=comp_df,
        sim_meta={
            "n_simulations": 25000,
            "selected_model": "Random Forest (100%)",
            "selection_method": "User Selected (Random Forest)",
            "is_out_of_sample": False,
            "selected_mae": None,
        },
    )
    report = report_path.read_text(encoding="utf-8")
    assert "| Manual RF | N/A | N/A | N/A | N/A |" in report
    assert "**Predicted Winner**: **VER**" in report
    pd.testing.assert_frame_equal(sim_results[["Abbreviation", "PredictedPosition"]], original_order)
