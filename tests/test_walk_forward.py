"""Tests for chronological walk-forward validation, residual clearing, and calibration metrics."""

import numpy as np
import pandas as pd
import pytest

from apexgrid.models.evaluate import ModelEvaluator, compute_pairwise_ordering_accuracy
from apexgrid.models.train import prepare_pace_training_rows


def _capture_model_fit_targets(monkeypatch):
    import apexgrid.models.evaluate as evaluate_module

    fitted_targets = []

    class CaptureRegressor:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y, **kwargs):
            fitted_targets.append(np.asarray(y, dtype=float).copy())
            return self

        def predict(self, X):
            return np.asarray(X, dtype=float)[:, 0]

    monkeypatch.setattr(evaluate_module, "RandomForestRegressor", CaptureRegressor)
    monkeypatch.setattr(evaluate_module.xgb, "XGBRegressor", CaptureRegressor)
    monkeypatch.setattr(evaluate_module, "Pipeline", lambda steps: CaptureRegressor())
    return fitted_targets


def _wf_config(features):
    return {
        "features": features,
        "random_seed": 42,
        "validation": {"min_train_rounds": 3, "min_train_samples": 6},
        "models": {},
    }


def test_chronological_folds_fit_only_prior_round_targets(monkeypatch):
    fitted_targets = _capture_model_fit_targets(monkeypatch)
    rows = [
        {
            "Round": round_num,
            "Abbreviation": f"D{driver_num}",
            "ActualFinish": round_num * 10 + driver_num,
            "PaceEligible": 1,
            "f": float(driver_num),
        }
        for round_num in range(1, 8)
        for driver_num in (1, 2)
    ]
    evaluator = ModelEvaluator(_wf_config(["f"]))
    result = evaluator.evaluate_walk_forward(pd.DataFrame(rows))

    assert result["validation_rounds"] == [4, 5, 6, 7]
    assert len(fitted_targets) == len(result["validation_rounds"]) * 3
    for fold_idx, validation_round in enumerate(result["validation_rounds"]):
        expected = np.array(
            [
                round_num * 10 + driver_num
                for round_num in range(1, validation_round)
                for driver_num in (1, 2)
            ],
            dtype=float,
        )
        for targets in fitted_targets[fold_idx * 3 : (fold_idx + 1) * 3]:
            np.testing.assert_array_equal(targets, expected)


def test_empty_and_insufficient_history_do_not_succeed():
    evaluator = ModelEvaluator(_wf_config(["f"]))

    no_prior = evaluator.evaluate_walk_forward(
        pd.DataFrame([{"Round": 4, "Abbreviation": "VER", "ActualFinish": 4, "PaceEligible": 1, "f": 4.0}])
    )
    assert no_prior["validation_status"] != "SUCCESS"

    insufficient_rounds = evaluator.evaluate_walk_forward(
        pd.DataFrame(
            [
                {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
                {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2, "PaceEligible": 1, "f": 2.0},
            ]
        )
    )
    assert insufficient_rounds["validation_rounds"] == []
    assert insufficient_rounds["is_out_of_sample"] is False

    empty = evaluator.evaluate_walk_forward(pd.DataFrame(columns=["Round", "Abbreviation", "ActualFinish", "f"]))
    assert empty["validation_status"] == "UNAVAILABLE"
    assert empty["sample_count"] == 0


def test_walk_forward_excludes_nan_targets_and_enforces_min_samples(monkeypatch):
    fitted_targets = _capture_model_fit_targets(monkeypatch)
    df = pd.DataFrame(
        [
            {"Round": 1, "Abbreviation": "VER", "ActualFinish": 10.0, "PaceEligible": 1, "f": 1.0},
            {"Round": 1, "Abbreviation": "NOR", "ActualFinish": np.nan, "PaceEligible": 1, "f": 2.0},
            {"Round": 2, "Abbreviation": "VER", "ActualFinish": 20.0, "PaceEligible": 1, "f": 1.0},
            {"Round": 2, "Abbreviation": "NOR", "ActualFinish": np.nan, "PaceEligible": 1, "f": 2.0},
        ]
    )
    evaluator = ModelEvaluator(
        {**_wf_config(["f"]), "validation": {"min_train_rounds": 1, "min_train_samples": 1}}
    )
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_rounds"] == [2]
    assert result["actuals"].tolist() == [20.0]
    for targets in fitted_targets:
        np.testing.assert_array_equal(targets, np.array([10.0]))

    min_sample_df = pd.DataFrame(
        [
            {"Round": rnd, "Abbreviation": f"D{drv}", "ActualFinish": drv, "PaceEligible": 1, "f": float(drv)}
            for rnd in range(1, 6)
            for drv in range(1, 4)
        ]
    )
    eval_min = ModelEvaluator(
        {**_wf_config(["f"]), "validation": {"min_train_rounds": 3, "min_train_samples": 10}}
    )
    res_min = eval_min.evaluate_walk_forward(min_sample_df)
    assert res_min["validation_rounds"] == [5]
    assert res_min["sample_count"] == 3


def test_failed_fold_returns_blocked_and_clears_all_residuals():
    df = pd.DataFrame(
        [
            {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
            {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2, "PaceEligible": 1, "f": 2.0},
            {"Round": 3, "Abbreviation": "VER", "ActualFinish": 3, "PaceEligible": 1, "f": 3.0},
            {"Round": 4, "Abbreviation": "VER", "ActualFinish": np.nan, "PaceEligible": 1, "f": 4.0},
        ]
    )
    evaluator = ModelEvaluator(
        {**_wf_config(["f"]), "validation": {"min_train_rounds": 3, "min_train_samples": 3}}
    )
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] == "BLOCKED"
    assert result["is_out_of_sample"] is False
    assert result["failed_folds"][0]["round"] == 4
    for key in ("selected_residuals", "rf_residuals", "xgb_residuals", "ridge_residuals", "multi_residuals"):
        assert isinstance(result[key], np.ndarray)
        assert len(result[key]) == 0


def test_partial_fold_failure_retains_valid_folds_as_degraded(monkeypatch):
    _capture_model_fit_targets(monkeypatch)
    df = pd.DataFrame(
        [
            {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1.0, "PaceEligible": 1, "f": 1.0},
            {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2.0, "PaceEligible": 1, "f": 2.0},
            {"Round": 3, "Abbreviation": "VER", "ActualFinish": 3.0, "PaceEligible": 1, "f": 3.0},
            {"Round": 4, "Abbreviation": "VER", "ActualFinish": np.nan, "PaceEligible": 1, "f": 4.0},
            {"Round": 5, "Abbreviation": "VER", "ActualFinish": 2.0, "PaceEligible": 1, "f": 5.0},
        ]
    )
    evaluator = ModelEvaluator(
        {**_wf_config(["f"]), "validation": {"min_train_rounds": 3, "min_train_samples": 3}}
    )
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] == "DEGRADED"
    assert result["is_out_of_sample"] is True
    assert result["completed_folds"] == [5]
    assert len(result["failed_folds"]) == 1
    assert result["failed_folds"][0]["round"] == 4


def test_pace_eligibility_grid_sweep_pairwise_and_rps():
    df = pd.DataFrame(
        [
            {"ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
            {"ActualFinish": 2, "PaceEligible": 0, "f": 2.0},
            {"ActualFinish": 3, "PaceEligible": 0, "f": 3.0},
        ]
    )
    assert len(prepare_pace_training_rows(df)) == 1

    evaluator = ModelEvaluator(_wf_config(["f"]))
    assert evaluator.evaluate_grid_blend_sweep(pd.DataFrame(columns=["Round", "Abbreviation", "ActualFinish", "f"])) == {}
    assert compute_pairwise_ordering_accuracy([1, 2, 3], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert compute_pairwise_ordering_accuracy([1, 2, 3], [3.0, 2.0, 1.0]) == pytest.approx(0.0)

    perfect_ranks = np.tile(np.arange(1, 11), (50, 1))
    assert evaluator.compute_ranked_probability_score(perfect_ranks, np.arange(1, 11)) == pytest.approx(0.0)
