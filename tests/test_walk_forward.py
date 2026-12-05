import numpy as np
import pandas as pd
import pytest

from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.models.train import ModelTrainer, prepare_pace_training_rows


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


def _config(features):
    return {
        "features": features,
        "random_seed": 42,
        "validation": {"min_train_rounds": 3, "min_train_samples": 6},
        "models": {},
    }


def test_chronological_folds_fit_only_prior_round_targets(monkeypatch):
    fitted_targets = _capture_model_fit_targets(monkeypatch)
    rows = []
    for round_num in range(1, 8):
        for driver_num in (1, 2):
            rows.append({
                "Round": round_num,
                "Abbreviation": f"D{driver_num}",
                "ActualFinish": round_num * 10 + driver_num,
                "PaceEligible": 1,
                "f": float(driver_num),
            })
    df = pd.DataFrame(rows)

    evaluator = ModelEvaluator(_config(["f"]))
    result = evaluator.evaluate_walk_forward(df)

    assert result["validation_rounds"] == [4, 5, 6, 7]
    assert len(fitted_targets) == len(result["validation_rounds"]) * 3
    for fold_idx, validation_round in enumerate(result["validation_rounds"]):
        expected = np.array([
            round_num * 10 + driver_num
            for round_num in range(1, validation_round)
            for driver_num in (1, 2)
        ], dtype=float)
        for targets in fitted_targets[fold_idx * 3:(fold_idx + 1) * 3]:
            np.testing.assert_array_equal(targets, expected)


def test_empty_training_fold_must_not_produce_validation_success():
    df = pd.DataFrame([
        {"Round": 4, "Abbreviation": "VER", "ActualFinish": 4, "PaceEligible": 1, "f": 4.0},
    ])
    evaluator = ModelEvaluator(_config(["f"]))
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] != "SUCCESS"


def test_empty_validation_fold_must_not_be_silently_skipped_as_success():
    df = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
        {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2, "PaceEligible": 1, "f": 2.0},
    ])
    evaluator = ModelEvaluator(_config(["f"]))
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_rounds"] == []
    assert result["is_out_of_sample"] is False


def test_austin_pre_fp1_insufficient_history_is_actionable():
    df = pd.DataFrame(columns=["Round", "Abbreviation", "ActualFinish", "f"])
    evaluator = ModelEvaluator(_config(["f"]))
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] == "UNAVAILABLE"
    assert result["sample_count"] == 0


def test_walk_forward_excludes_nan_targets_from_fit_and_validation(monkeypatch):
    fitted_targets = _capture_model_fit_targets(monkeypatch)
    df = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": 10.0, "PaceEligible": 1, "f": 1.0},
        {"Round": 1, "Abbreviation": "NOR", "ActualFinish": np.nan, "PaceEligible": 1, "f": 2.0},
        {"Round": 2, "Abbreviation": "VER", "ActualFinish": 20.0, "PaceEligible": 1, "f": 1.0},
        {"Round": 2, "Abbreviation": "NOR", "ActualFinish": np.nan, "PaceEligible": 1, "f": 2.0},
    ])
    evaluator = ModelEvaluator({
        **_config(["f"]),
        "validation": {"min_train_rounds": 1, "min_train_samples": 1},
    })

    result = evaluator.evaluate_walk_forward(df)

    assert result["validation_rounds"] == [2]
    assert result["actuals"].tolist() == [20.0]
    assert len(fitted_targets) == 3
    for targets in fitted_targets:
        np.testing.assert_array_equal(targets, np.array([10.0]))


def test_failed_fold_returns_blocked_validation_status():
    df = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
        {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2, "PaceEligible": 1, "f": 2.0},
        {"Round": 3, "Abbreviation": "VER", "ActualFinish": 3, "PaceEligible": 1, "f": 3.0},
        {"Round": 4, "Abbreviation": "VER", "ActualFinish": np.nan, "PaceEligible": 1, "f": 4.0},
    ])
    evaluator = ModelEvaluator({
        **_config(["f"]),
        "validation": {"min_train_rounds": 3, "min_train_samples": 3},
    })
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] == "BLOCKED"
    assert result["is_out_of_sample"] is False
    assert len(result["failed_folds"]) > 0
    assert result["failed_folds"][0]["round"] == 4
    # All five residual arrays must be strictly empty (zero partial residual leakage into Monte Carlo)
    for key in ("selected_residuals", "rf_residuals", "xgb_residuals", "ridge_residuals", "multi_residuals"):
        assert isinstance(result[key], np.ndarray)
        assert len(result[key]) == 0


def test_partial_fold_failure_retains_valid_folds_as_degraded(monkeypatch):
    _capture_model_fit_targets(monkeypatch)
    df = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": 1.0, "PaceEligible": 1, "f": 1.0},
        {"Round": 2, "Abbreviation": "VER", "ActualFinish": 2.0, "PaceEligible": 1, "f": 2.0},
        {"Round": 3, "Abbreviation": "VER", "ActualFinish": 3.0, "PaceEligible": 1, "f": 3.0},
        {"Round": 4, "Abbreviation": "VER", "ActualFinish": np.nan, "PaceEligible": 1, "f": 4.0},
        {"Round": 5, "Abbreviation": "VER", "ActualFinish": 2.0, "PaceEligible": 1, "f": 5.0},
    ])
    evaluator = ModelEvaluator({
        **_config(["f"]),
        "validation": {"min_train_rounds": 3, "min_train_samples": 3},
    })
    result = evaluator.evaluate_walk_forward(df)
    assert result["validation_status"] == "DEGRADED"
    assert result["is_out_of_sample"] is True
    assert result["completed_folds"] == [5]
    assert len(result["failed_folds"]) == 1
    assert result["failed_folds"][0]["round"] == 4


def test_walk_forward_requires_minimum_eligible_training_samples(monkeypatch):
    _capture_model_fit_targets(monkeypatch)
    df = pd.DataFrame([
        {
            "Round": round_num,
            "Abbreviation": f"D{driver_num}",
            "ActualFinish": driver_num,
            "PaceEligible": 1,
            "f": float(driver_num),
        }
        for round_num in range(1, 6)
        for driver_num in range(1, 4)
    ])
    evaluator = ModelEvaluator({
        **_config(["f"]),
        "validation": {"min_train_rounds": 3, "min_train_samples": 10},
    })

    result = evaluator.evaluate_walk_forward(df)

    assert result["validation_rounds"] == [5]
    assert result["requested_rounds"] == [5]
    assert result["sample_count"] == 3


def test_grid_blend_sweep_with_empty_actuals_returns_empty_dict():
    df = pd.DataFrame(columns=["Round", "Abbreviation", "ActualFinish", "f"])
    evaluator = ModelEvaluator(_config(["f"]))
    sweep = evaluator.evaluate_grid_blend_sweep(df)
    assert sweep == {}


@pytest.mark.slow
def test_pace_training_excludes_non_finished_status_rows():
    config = {"features": ["f"], "models": {}, "random_seed": 42}
    df = pd.DataFrame([
        {"ActualFinish": 1, "PaceEligible": 1, "f": 1.0},
        {"ActualFinish": 2, "PaceEligible": 0, "f": 2.0},
        {"ActualFinish": 3, "PaceEligible": 0, "f": 3.0},
    ])
    assert len(prepare_pace_training_rows(df)) == 1
    _, rf, _, _ = ModelTrainer(config).fit(df)
    assert rf.n_features_in_ == 1


@pytest.mark.slow
def test_ranked_probability_score_and_probabilistic_calibration():
    rng = np.random.default_rng(42)
    rows = []
    for rnd in range(1, 6):
        for pos in range(1, 11):
            rows.append({
                "Round": rnd,
                "Abbreviation": f"D{pos}",
                "ActualFinish": float(pos),
                "PaceEligible": 1,
                "f": float(pos) + rng.normal(0.0, 0.2),
            })
    df = pd.DataFrame(rows)
    evaluator = ModelEvaluator(_config(["f"]))
    res = evaluator.evaluate_probabilistic_calibration(df, n_simulations=500)

    assert res["status"] == "CHRONOLOGICAL_WALK_FORWARD"
    assert res["validation_rounds"] == [4, 5]
    assert 0.0 <= res["win_brier_score"] <= 1.0
    assert 0.0 <= res["top3_brier_score"] <= 1.0
    assert 0.0 <= res["points_brier_score"] <= 1.0
    assert 0.0 <= res["ranked_probability_score"] <= 1.0
    assert len(res["folds"]) == 2

    perfect_ranks = np.tile(np.arange(1, 11), (100, 1))
    assert evaluator.compute_ranked_probability_score(perfect_ranks, np.arange(1, 11)) == 0.0


@pytest.mark.slow
def test_walk_forward_records_circuit_and_layout_breakdown():
    rng = np.random.default_rng(7)
    circuit_map = {1: "monza", 2: "monaco", 3: "silverstone", 4: "baku", 5: "spa"}
    rows = []
    for rnd in range(1, 6):
        for pos in range(1, 11):
            rows.append({
                "Round": rnd,
                "Track": circuit_map[rnd],
                "Abbreviation": f"D{pos}",
                "ActualFinish": float(pos),
                "PaceEligible": 1,
                "f": float(pos) + rng.normal(0.0, 0.25),
            })
    df = pd.DataFrame(rows)
    evaluator = ModelEvaluator(_config(["f"]))
    res = evaluator.evaluate_walk_forward(df)

    assert res["validation_status"] == "CHRONOLOGICAL_WALK_FORWARD"
    assert [m["round"] for m in res["fold_metadata"]] == [4, 5]
    assert [m["circuit_key"] for m in res["fold_metadata"]] == ["baku", "spa"]
    assert [m["circuit_type"] for m in res["fold_metadata"]] == ["street", "permanent"]
    assert set(res["circuit_type_breakdown"].keys()) == {"street", "permanent"}
    assert set(res["circuit_breakdown"].keys()) == {"baku", "spa"}
    assert res["circuit_type_breakdown"]["street"]["rounds"] == 1
    assert res["circuit_type_breakdown"]["permanent"]["rounds"] == 1
    assert np.isfinite(res["circuit_type_breakdown"]["street"]["mae"])
    assert np.isfinite(res["circuit_type_breakdown"]["permanent"]["mae"])
