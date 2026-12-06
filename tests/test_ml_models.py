"""Tests for ML training, imputation, stage-gated ensemble weights, blending, and DNF hazard."""

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from apexgrid.models.dnf_hazard import DNFHazardModel
from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.models.predict import (
    Predictor,
    calculate_analytical_weekend_score,
    resolve_stage_ensemble_weights,
    resolve_stage_grid_discount,
)
from apexgrid.models.train import ModelTrainer, compute_race_sample_weights, create_feature_imputer


def test_trainer_evaluator_predictor_feature_parity(model_config):
    assert list(ModelTrainer(model_config).feature_cols) == model_config["features"]
    assert list(ModelEvaluator(model_config).feature_cols) == model_config["features"]
    assert list(Predictor(model_config).feature_cols) == model_config["features"]


def test_imputer_handles_all_nan_column():
    df = pd.DataFrame({"all_nan": [np.nan, np.nan, np.nan], "usable": [1.0, 2.0, 3.0]})
    result = create_feature_imputer(strategy="median").fit_transform(df)
    assert result.shape == (3, 2)
    assert np.isfinite(result).all()


def test_ridge_architecture_and_config_random_state(model_config, rng):
    features = model_config["features"]
    df = pd.DataFrame({f: rng.standard_normal(40) for f in features})
    y = rng.integers(1, 21, size=40).astype(float)

    trainer = ModelTrainer(model_config)
    X = create_feature_imputer(strategy="median").fit_transform(df)
    pipe = trainer.fit_ridge(X, y)
    assert isinstance(pipe, Pipeline)
    assert isinstance(pipe.named_steps["scaler"], StandardScaler)
    assert isinstance(pipe.named_steps["ridge"], Ridge)
    assert pipe.named_steps["ridge"].alpha == pytest.approx(100.0)
    assert pipe.named_steps["ridge"].random_state == 42

    model_config["models"]["ridge"]["random_state"] = 7
    pipe_custom = ModelTrainer(model_config).fit_ridge(np.array([[0.0], [1.0], [2.0]]), np.array([1.0, 2.0, 3.0]))
    assert pipe_custom.named_steps["ridge"].random_state == 7


def test_training_requires_explicit_pace_eligibility(model_config, rng):
    df = pd.DataFrame({f: rng.standard_normal(20) for f in model_config["features"]})
    df["ActualFinish"] = np.arange(1.0, 21.0)
    with pytest.raises(ValueError, match="PaceEligible or DNFTarget"):
        ModelTrainer(model_config).fit(df)


def test_compute_race_sample_weights_properties():
    df = pd.DataFrame({"Round": [1, 1, 5, 5], "ActualFinish": [1, 15, 1, 15]})
    w = compute_race_sample_weights(df, recency_lambda=0.05, top10_boost=0.5)
    assert len(w) == 4
    assert np.mean(w) == pytest.approx(1.0)
    assert w[2] > w[0]
    assert (w[2] / w[3]) == pytest.approx(1.5)
    assert len(compute_race_sample_weights(df.iloc[:0])) == 0


def test_stage_ensemble_weights_shift_from_40_30_30_to_25_25_50(model_config):
    for early_stage in ("pre_fp1", "after_fp1", "after_fp2", "after_fp3", "after_sprint_qualifying", "after_sprint_race"):
        w_rf, w_xgb, w_ridge = resolve_stage_ensemble_weights(model_config, stage=early_stage)
        assert (w_rf, w_xgb, w_ridge) == pytest.approx((0.40, 0.30, 0.30))

    for late_stage in ("after_qualifying", "before_race"):
        w_rf, w_xgb, w_ridge = resolve_stage_ensemble_weights(model_config, stage=late_stage)
        assert (w_rf, w_xgb, w_ridge) == pytest.approx((0.25, 0.25, 0.50))


def test_predictor_3way_ensemble_and_hybrid_math(model_config):
    cfg = {
        **model_config,
        "features": ["f1"],
        "blending": {"circuit_aware": False, "ml_weight": 1.0, "grid_weight": 0.0},
    }
    predictor = Predictor(cfg)
    imputer = MagicMock()
    imputer.transform.side_effect = lambda X: X.values
    rf = MagicMock()
    rf.predict.return_value = np.array([4.0])
    xgb_model = MagicMock()
    xgb_model.predict.return_value = np.array([8.0])
    ridge_model = MagicMock()
    ridge_model.predict.return_value = np.array([12.0])
    target = pd.DataFrame({"Abbreviation": ["VER"], "f1": [1.0]})

    # pre_fp1 -> 0.40*4 + 0.30*8 + 0.30*12 = 7.6
    _, early = predictor.predict_deterministic(
        target, imputer, rf, xgb_model, ridge_model=ridge_model, model_mode="multi_model", stage="pre_fp1"
    )
    assert early[0] == pytest.approx(7.6)

    # after_qualifying -> 0.25*4 + 0.25*8 + 0.50*12 = 9.0
    _, late = predictor.predict_deterministic(
        target, imputer, rf, xgb_model, ridge_model=ridge_model, model_mode="multi_model", stage="after_qualifying"
    )
    assert late[0] == pytest.approx(9.0)

    # default hybrid -> 0.60*4 + 0.40*8 = 5.6
    _, hybrid = predictor.predict_deterministic(
        target, imputer, rf, xgb_model, model_mode="hybrid", stage="after_qualifying"
    )
    assert hybrid[0] == pytest.approx(5.6)

    with pytest.raises(ValueError, match="rf_model is None"):
        predictor.predict_deterministic(target, imputer, None, xgb_model, model_mode="rf")


def test_circuit_blending_provisional_discount_pre2018_override_and_missing_grid(model_config):
    predictor = Predictor(model_config)
    predictor.feature_cols = ["grid_norm"]

    assert predictor.resolve_blending_weights("street") == pytest.approx((0.50, 0.50))
    assert predictor.resolve_blending_weights("permanent") == pytest.approx((0.65, 0.35))
    assert predictor.resolve_blending_weights("temporary") == pytest.approx((0.55, 0.45))
    assert predictor.resolve_blending_weights("unknown") == pytest.approx((0.65, 0.35))

    assert resolve_stage_grid_discount("after_fp2") == pytest.approx(0.50)
    assert resolve_stage_grid_discount("after_fp3") == pytest.approx(0.65)
    assert resolve_stage_grid_discount("after_fp2", circuit_type="street") == pytest.approx(0.55)
    assert resolve_stage_grid_discount("after_fp3", overtaking_ease=0.30) == pytest.approx(min(0.85, 0.65 * 1.10))

    imputer = MagicMock()
    imputer.transform.side_effect = lambda X: X.values
    rf = MagicMock()
    rf.predict.return_value = np.array([10.0, 10.0])

    df_actual = pd.DataFrame(
        [
            {"Abbreviation": "VER", "TeamName": "Red Bull", "GridPosition": 2, "grid_norm": 0.05},
            {"Abbreviation": "NOR", "TeamName": "McLaren", "GridPosition": 4, "grid_norm": 0.15},
        ]
    )
    # Permanent: 0.65*10 + 0.35*2 = 7.20
    _, actual_scores = predictor.predict_deterministic(
        df_actual, imputer=imputer, rf_model=rf, circuit_type="permanent", model_mode="rf"
    )
    assert actual_scores[0] == pytest.approx(7.20)

    # Provisional: 0.5x discount -> 0.175 grid / 0.825 ML -> 0.825*10 + 0.175*2 = 8.60
    df_prov = df_actual.rename(columns={"GridPosition": "provisional_grid_position"})
    _, prov_scores = predictor.predict_deterministic(
        df_prov, imputer=imputer, rf_model=rf, circuit_type="permanent", model_mode="rf"
    )
    assert prov_scores[0] == pytest.approx(8.60)

    # Pre-2018 explicit override: 0.75 grid / 0.25 ML -> 0.25*10 + 0.75*2 = 4.00
    _, pre2018_scores = predictor.predict_deterministic(
        df_actual, imputer=imputer, rf_model=rf, circuit_type="permanent", grid_weight=0.75, ml_weight=0.25, model_mode="rf"
    )
    assert pre2018_scores[0] == pytest.approx(4.00)

    # Missing grid disables blending (no P12 fallback)
    df_no_grid = df_actual.assign(GridPosition=np.nan)
    _, no_grid_scores = predictor.predict_deterministic(
        df_no_grid, imputer=imputer, rf_model=rf, circuit_type="permanent", model_mode="rf"
    )
    assert no_grid_scores[0] == pytest.approx(10.0)


def test_predictor_rejects_non_finite_model_scores():
    class IdentityImputer:
        def transform(self, values):
            return values.to_numpy()

    class InvalidModel:
        def predict(self, values):
            return np.full(len(values), np.nan)

    predictor = Predictor({"features": ["grid_norm"]})
    target = pd.DataFrame({"Abbreviation": ["VER", "HAM"], "grid_norm": [0.0, 1.0]})
    with pytest.raises(ValueError, match="finite score"):
        predictor.predict_deterministic(target, IdentityImputer(), InvalidModel(), model_mode="rf")


def test_analytical_weekend_score_all_stages_and_fallbacks(synthetic_weekend_target_20):
    for stage in (
        "pre_fp1",
        "after_fp1",
        "after_fp2",
        "after_fp3",
        "after_sprint_qualifying",
        "after_sprint_race",
        "after_qualifying",
    ):
        scores = calculate_analytical_weekend_score(synthetic_weekend_target_20, stage=stage, circuit_type="permanent")
        assert scores.shape == (20,)
        assert np.isfinite(scores).all()
        assert (scores >= 1.0).all() and (scores <= 22.0).all()

    scores = calculate_analytical_weekend_score(synthetic_weekend_target_20, stage="after_qualifying", circuit_type="permanent")
    assert scores[0] < scores[-1]

    # Street circuits weight starting grid more heavily than permanent circuits
    disagree = synthetic_weekend_target_20.copy()
    disagree.loc[0, ["GridPosition", "simulation_start_rank", "ActualStartingGrid"]] = 20.0
    perm = calculate_analytical_weekend_score(disagree, stage="after_qualifying", circuit_type="permanent")
    street = calculate_analytical_weekend_score(disagree, stage="after_qualifying", circuit_type="street")
    assert street[0] > perm[0]

    # Missing telemetry fallback
    sparse = synthetic_weekend_target_20.copy()
    for col in ("long_run_pace_gap_pct", "practice_gap_pct", "best_practice_lap", "estimated_tyre_deg_rate", "fp_tyre_deg_slope"):
        sparse[col] = np.nan
    sparse_scores = calculate_analytical_weekend_score(sparse, stage="after_qualifying", circuit_type="permanent")
    assert np.isfinite(sparse_scores).all()
    assert len(calculate_analytical_weekend_score(pd.DataFrame(), stage="after_qualifying")) == 0


def test_dnf_hazard_model_fit_and_bounded_predictions():
    df = pd.DataFrame(
        [
            {
                "Round": r,
                "DNFTarget": 1 if (i % 4 == 0) else 0,
                "driver_dnf_rate": 0.25 if (i % 4 == 0) else 0.05,
                "GridPosition": float(i + 1),
                "rain_probability": 0.2,
                "wet_conditions_indicator": 0.0,
            }
            for r in (1, 2)
            for i in range(10)
        ]
    )
    model = DNFHazardModel()
    model.fit(df)
    probs = model.predict_proba(df[df["Round"] == 2])
    assert probs.shape == (10,)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()
