"""
Model Training Module
=====================
Fits machine learning models (Random Forest, XGBoost, and Ridge Regression) on completed historical rounds.
Uses SimpleImputer for robust handling of missing weekend telemetry (e.g. Q3 laps for non-Q3 drivers).
"""

import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from apexgrid.utils.logging_utils import get_logger

logger = get_logger("model_train")


def prepare_pace_training_rows(training_df: pd.DataFrame) -> pd.DataFrame:
    """Return rows eligible for pace regression under the explicit status policy.

    Feature-engineered data carries ``PaceEligible`` derived from the canonical
    race status classifier; callers must supply that or ``DNFTarget`` explicitly.
    """
    if "PaceEligible" in training_df.columns:
        return training_df[training_df["PaceEligible"].eq(1)].copy()
    if "DNFTarget" in training_df.columns:
        return training_df[training_df["DNFTarget"].eq(0)].copy()
    raise ValueError(
        "Pace training requires an explicit PaceEligible or DNFTarget column; "
        "race status cannot be inferred safely."
    )


def create_feature_imputer(strategy: str = "median") -> SimpleImputer:
    """
    Creates a SimpleImputer configured to retain empty (all-NaN) feature columns,
    preventing dimension mismatches and scikit-learn all-NaN UserWarnings across
    early prediction stages and walk-forward training folds.
    """
    try:
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    except TypeError as exc:
        raise RuntimeError(
            "The installed scikit-learn does not support keep_empty_features; "
            "install scikit-learn>=1.2 to preserve feature dimensions."
        ) from exc


def compute_race_sample_weights(
    df: pd.DataFrame,
    recency_lambda: float = 0.05,
    top10_boost: float = 0.0,
    target_year: Optional[int] = None,
    prior_year_discount: float = 0.30,
) -> np.ndarray:
    """Computes normalized recency-decayed and season-discounted sample weights.

    ``top10_boost`` defaults to ``0.0`` because target-conditioned weighting on
    ``ActualFinish <= 10`` biases the conditional expectation ``E[y | X]``.
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)

    if "Round" in df.columns:
        rounds = pd.to_numeric(df["Round"], errors="coerce").to_numpy(dtype=float)
        finite_rounds = rounds[np.isfinite(rounds)]
        if finite_rounds.size > 0 and float(np.ptp(finite_rounds)) > 0.0:
            max_round = float(np.max(finite_rounds))
            recency_w = np.where(
                np.isfinite(rounds),
                np.exp(-float(recency_lambda) * np.maximum(0.0, max_round - rounds)),
                1.0,
            )
        else:
            recency_w = np.ones(n, dtype=float)
    else:
        recency_w = np.ones(n, dtype=float)

    if "ActualFinish" in df.columns:
        finishes = pd.to_numeric(df["ActualFinish"], errors="coerce").fillna(99.0).to_numpy(dtype=float)
        top10_w = 1.0 + float(top10_boost) * (finishes <= 10.0).astype(float)
    else:
        top10_w = np.ones(n, dtype=float)

    year_w: np.ndarray[Any, Any] = np.ones(n, dtype=float)
    if "Year" in df.columns:
        years = pd.to_numeric(df["Year"], errors="coerce").to_numpy(dtype=float)
        finite_years = years[np.isfinite(years)]
        if finite_years.size > 0:
            eff_target_year = (
                float(target_year)
                if target_year is not None
                else (float(np.max(finite_years)) if len(np.unique(finite_years)) > 1 else None)
            )
            if eff_target_year is not None:
                year_w = np.where(
                    np.isfinite(years) & (years < eff_target_year),
                    float(prior_year_discount),
                    1.0,
                )

    weights = recency_w * top10_w * year_w
    mean_w = float(np.mean(weights))
    if mean_w > 0.0 and np.isfinite(mean_w):
        weights = weights / mean_w
    else:
        weights = np.ones(n, dtype=float)
    return weights


def resolve_rf_n_jobs(model_cfg: Dict[str, Any]) -> int:
    """Resolve Random Forest worker count, honoring ``APEXGRID_RF_N_JOBS`` override."""
    rf_cfg = model_cfg.get("random_forest", {})
    env_jobs = os.environ.get("APEXGRID_RF_N_JOBS")
    if env_jobs is not None and env_jobs.strip():
        return int(env_jobs)
    return int(rf_cfg.get("n_jobs", -1))


def build_random_forest(model_cfg: Dict[str, Any], random_state: int) -> RandomForestRegressor:
    """Construct a configured RandomForestRegressor."""
    rf_cfg = model_cfg.get("random_forest", {})
    return RandomForestRegressor(
        n_estimators=rf_cfg.get("n_estimators", 500),
        max_depth=rf_cfg.get("max_depth", 8),
        min_samples_leaf=rf_cfg.get("min_samples_leaf", 2),
        random_state=random_state,
        n_jobs=resolve_rf_n_jobs(model_cfg),
    )


def build_ridge_pipeline(model_cfg: Dict[str, Any], random_state: int) -> Pipeline:
    """Construct a standardized L2-regularized Ridge Regression pipeline."""
    ridge_cfg = model_cfg.get("ridge", {})
    alpha = float(ridge_cfg.get("alpha", 100.0))
    ridge_random_state = ridge_cfg.get("random_state", random_state)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha, random_state=ridge_random_state)),
    ])


def fit_xgb_estimator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_cfg: Dict[str, Any],
    random_state: int,
    sample_weight: Optional[np.ndarray] = None,
    round_values: Optional[np.ndarray] = None,
    expected_grid_size: int = 22,
) -> Tuple[Union[xgb.XGBRegressor, xgb.XGBRanker], bool]:
    """Fit either XGBRanker (when enabled and Round is present) or XGBRegressor.

    Returns ``(fitted_model, is_ranker)``.
    """
    xgb_cfg = model_cfg.get("xgboost", {})
    if bool(xgb_cfg.get("use_ranker", False)) and round_values is not None:
        rounds_arr = np.asarray(round_values, dtype=float)
        sort_idx = np.argsort(rounds_arr, kind="mergesort")
        X_tr_r = X_train[sort_idx]
        y_tr_r = y_train[sort_idx]
        rounds_sorted = rounds_arr[sort_idx]
        _, grp_counts = np.unique(rounds_sorted, return_counts=True)
        max_g_tr = float(max(int(expected_grid_size), 22))
        y_rel = np.maximum(0.0, max_g_tr + 1.0 - y_tr_r)
        n_est = xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 250))
        model_xgb: Union[xgb.XGBRegressor, xgb.XGBRanker] = xgb.XGBRanker(
            n_estimators=n_est,
            max_depth=xgb_cfg.get("max_depth", 3),
            learning_rate=xgb_cfg.get("learning_rate", 0.015),
            subsample=xgb_cfg.get("subsample", 0.8),
            colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
            min_child_weight=xgb_cfg.get("min_child_weight", 2),
            reg_alpha=xgb_cfg.get("reg_alpha", 1.0),
            reg_lambda=xgb_cfg.get("reg_lambda", 2.0),
            random_state=random_state,
            objective="rank:ndcg",
        )
        logger.info(f"Fitting XGBoost Ranker ({n_est} estimators) on {len(X_train)} samples...")
        if sample_weight is not None:
            sw_sorted = np.asarray(sample_weight, dtype=float)[sort_idx]
            group_weights = []
            offset = 0
            for cnt in grp_counts:
                group_weights.append(float(np.mean(sw_sorted[offset : offset + int(cnt)])))
                offset += int(cnt)
            model_xgb.fit(
                X_tr_r,
                y_rel,
                group=grp_counts.tolist(),
                sample_weight=np.asarray(group_weights, dtype=float),
            )
        else:
            model_xgb.fit(X_tr_r, y_rel, group=grp_counts.tolist())
        return model_xgb, True

    n_est = xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 300))
    model_xgb = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=xgb_cfg.get("max_depth", 4),
        learning_rate=xgb_cfg.get("learning_rate", 0.03),
        subsample=xgb_cfg.get("subsample", 0.8),
        colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
        min_child_weight=xgb_cfg.get("min_child_weight", 1),
        reg_alpha=xgb_cfg.get("reg_alpha", 0.0),
        reg_lambda=xgb_cfg.get("reg_lambda", 1.0),
        random_state=random_state,
        objective="reg:squarederror",
    )
    logger.info(f"Fitting XGBoost ({n_est} estimators) on {len(X_train)} samples...")
    if sample_weight is not None:
        model_xgb.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model_xgb.fit(X_train, y_train)
    return model_xgb, False


def predict_xgb_positions(
    xgb_model: Union[xgb.XGBRegressor, xgb.XGBRanker],
    X_test: np.ndarray,
    is_ranker: bool,
    n_drivers: int,
) -> np.ndarray:
    """Predict finishing positions from an XGBRegressor or normalized XGBRanker."""
    raw_scores = xgb_model.predict(X_test)
    if not is_ranker:
        return raw_scores
    s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
    if s_max - s_min > 1e-9:
        return 1.0 + ((s_max - raw_scores) / (s_max - s_min)) * float(max(n_drivers - 1, 1))
    return np.full(n_drivers, float(max(n_drivers, 1)) / 2.0)


class ModelTrainer:
    """Trains and manages predictive models for F1 race finishing positions."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_cfg = config.get("models", {})
        self.feature_cols = config.get("features", config.get("feature_columns", []))
        self.random_state = config.get("random_seed", 42)
        self.ridge_model: Optional[Pipeline] = None

    def fit_ridge(
        self,
        X_imputed: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> Pipeline:
        """
        Fits standardized L2-regularized Ridge Regression pipeline on imputed features.
        Scaling is fitted strictly on training data; alpha is pulled from validated config.
        """
        pipe = build_ridge_pipeline(self.model_cfg, self.random_state)
        if sample_weight is not None:
            pipe.fit(X_imputed, y, ridge__sample_weight=sample_weight)
        else:
            pipe.fit(X_imputed, y)
        return pipe

    def fit(
        self,
        training_df: pd.DataFrame,
        return_ridge: bool = False,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> Union[
        Tuple[SimpleImputer, RandomForestRegressor, xgb.XGBRegressor, np.ndarray],
        Tuple[SimpleImputer, RandomForestRegressor, xgb.XGBRegressor, Pipeline, np.ndarray]
    ]:
        """
        Fits imputer, Random Forest, XGBoost, and Ridge Regression on the training dataframe.

        Parameters
        ----------
        training_df : pd.DataFrame
            Historical training features with 'ActualFinish' target.
        return_ridge : bool, optional
            If True, returns 5-tuple including fitted Ridge pipeline.
            Defaults to False for strict 4-tuple backward compatibility.

        Returns
        -------
        tuple of (imputer, rf_model, xgb_model, feature_names) if return_ridge=False,
        or (imputer, rf_model, xgb_model, ridge_model, feature_names) if return_ridge=True.
        """
        if "ActualFinish" not in training_df.columns:
            raise ValueError("Training DataFrame must contain 'ActualFinish' target column.")

        training_df = prepare_pace_training_rows(training_df).copy()
        if training_df.empty:
            raise ValueError("No classified-finisher rows are eligible for pace regression.")

        active_feature_cols = list(feature_cols) if feature_cols is not None else list(self.feature_cols)

        # Ensure all required feature columns exist, filling missing with NaN for imputer
        for col in active_feature_cols:
            if col not in training_df.columns:
                training_df[col] = np.nan

        X = training_df[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        y = pd.to_numeric(training_df["ActualFinish"], errors="coerce").values

        valid_idx = np.isfinite(y)
        valid_df = training_df.iloc[valid_idx]
        X = X[valid_idx]
        y = y[valid_idx]
        if X.empty:
            raise ValueError("No valid non-NaN 'ActualFinish' target rows remain for training.")

        sample_weight = compute_race_sample_weights(valid_df)
        imputer = create_feature_imputer(strategy="median")
        X_imputed = imputer.fit_transform(X)

        rf = build_random_forest(self.model_cfg, self.random_state)
        logger.info(f"Fitting Random Forest on {len(X_imputed)} samples...")
        rf.fit(X_imputed, y, sample_weight=sample_weight)

        round_values = (
            pd.to_numeric(valid_df["Round"], errors="coerce").to_numpy(dtype=float)
            if "Round" in valid_df.columns
            else None
        )
        xgb_model, _ = fit_xgb_estimator(
            X_imputed,
            y,
            self.model_cfg,
            self.random_state,
            sample_weight=sample_weight,
            round_values=round_values,
            expected_grid_size=int(self.config.get("expected_grid_size", 22)),
        )

        # Fit Ridge Regression
        ridge_model = self.fit_ridge(X_imputed, y, sample_weight=sample_weight)
        self.ridge_model = ridge_model
        logger.info(f"Fitting Ridge Regression (alpha={self.model_cfg.get('ridge', {}).get('alpha', 100.0)}) on {len(X_imputed)} samples...")

        if return_ridge:
            return imputer, rf, xgb_model, ridge_model, np.array(active_feature_cols)

        return imputer, rf, xgb_model, np.array(active_feature_cols)
