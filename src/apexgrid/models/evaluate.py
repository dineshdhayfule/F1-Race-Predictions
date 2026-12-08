"""
Walk-Forward Model Evaluation Module
====================================
Performs chronological out-of-fold walk-forward validation across season rounds.
Calculates MAE, RMSE, Spearman correlation, Top-K overlap, and calibration residuals.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from apexgrid.features.build_features import PRE_QUALI_STAGES, apply_stage_feature_mask
from apexgrid.features.track_profile_resolver import TrackProfileResolver
from apexgrid.models.predict import resolve_stage_ensemble_weights, resolve_stage_grid_discount
from apexgrid.models.train import (
    compute_race_sample_weights,
    create_feature_imputer,
    prepare_pace_training_rows,
)
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("model_evaluate")


def compute_pairwise_ordering_accuracy(actuals: np.ndarray, preds: np.ndarray) -> float:
    """Compute fraction of distinct actual pairs ordered consistently by predictions."""
    y = np.asarray(actuals, dtype=float)
    p = np.asarray(preds, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) < 2:
        return float("nan")
    dy = y[:, None] - y[None, :]
    dp = p[:, None] - p[None, :]
    valid_pairs = dy < 0.0
    total = int(valid_pairs.sum())
    if total == 0:
        return float("nan")
    concordant = int(((dp < 0.0) & valid_pairs).sum() + 0.5 * ((dp == 0.0) & valid_pairs).sum())
    return float(concordant / total)


class ModelEvaluator:
    """Evaluates predictive models using chronological walk-forward cross-validation."""

    def __init__(self, config: Dict[str, Any], root_dir: Optional[Path] = None):
        self.config = config
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.feature_cols = config.get("features", config.get("feature_columns", []))
        self.random_state = config.get("random_seed", 42)
        self.val_cfg = config.get("validation", {})

        self.min_train_rounds = self.val_cfg.get("min_train_rounds", 3)
        raw_min_samples = self.val_cfg.get(
            "min_train_samples", max(10, self.min_train_rounds * 2)
        )
        try:
            min_samples_numeric = float(raw_min_samples)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("validation.min_train_samples must be a positive integer.") from exc
        if (
            isinstance(raw_min_samples, bool)
            or not np.isfinite(min_samples_numeric)
            or min_samples_numeric < 1
            or not min_samples_numeric.is_integer()
        ):
            raise ValueError("validation.min_train_samples must be a positive integer.")
        self.min_train_samples = int(min_samples_numeric)
        self.model_cfg = config.get("models", {})
        blend_cfg = config.get("blending", {})
        ens_cfg = config.get("model_selection", {}).get("promoted_ensemble", {})
        self.grid_weight = blend_cfg.get("grid_weight", ens_cfg.get("grid_weight", 0.35))
        self.ml_weight = blend_cfg.get("ml_weight", ens_cfg.get("ml_weight", 0.65))
        self.circuit_weights = blend_cfg.get("circuit_weights", {
            "street": {"grid_weight": 0.50, "ml_weight": 0.50},
            "permanent": {"grid_weight": 0.35, "ml_weight": 0.65},
            "temporary": {"grid_weight": 0.45, "ml_weight": 0.55},
            "default": {"grid_weight": 0.35, "ml_weight": 0.65},
        })
    def _resolve_circuit_info(self, test_df: pd.DataFrame, round_num: Any) -> Tuple[str, str]:
        year_val = (
            int(test_df["Year"].iloc[0])
            if "Year" in test_df.columns and pd.notna(test_df["Year"].iloc[0])
            else None
        )
        if year_val is not None:
            from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError

            try:
                event = CalendarService(root_dir=self.root_dir).get_event_by_round(year_val, int(round_num))
            except CalendarUnavailableError as exc:
                logger.warning(
                    "Calendar unavailable for %s Round %s during evaluation; using profile fallback: %s",
                    year_val,
                    round_num,
                    exc,
                )
                event = None
            if event is not None:
                profile = TrackProfileResolver.get_profile(
                    event.circuit_key or event.event_name,
                    root_dir=self.root_dir,
                )
                return profile.track_key, profile.circuit_type

        for col in ("Race", "Track", "Circuit", "track_key"):
            if col in test_df.columns and pd.notna(test_df[col].iloc[0]):
                profile = TrackProfileResolver.get_profile(
                    str(test_df[col].iloc[0]).strip(),
                    root_dir=self.root_dir,
                )
                return profile.track_key, profile.circuit_type
        if "circuit_type" in test_df.columns and pd.notna(test_df["circuit_type"].iloc[0]):
            circuit_type = str(test_df["circuit_type"].iloc[0]).lower().strip()
            if circuit_type in {"permanent", "street", "temporary"}:
                return f"round_{round_num}", circuit_type
        if "circuit_is_street" in test_df.columns and pd.notna(test_df["circuit_is_street"].iloc[0]):
            is_street = float(test_df["circuit_is_street"].iloc[0]) >= 0.5
            return f"round_{round_num}", ("street" if is_street else "permanent")
        return f"round_{round_num}", "default"

    def _resolve_circuit_type(self, test_df: pd.DataFrame, round_num: Any) -> str:
        return self._resolve_circuit_info(test_df, round_num)[1]

    def evaluate_walk_forward(
        self,
        training_df: pd.DataFrame,
        stage: Optional[str] = None,
        custom_weights: Optional[Tuple[float, float]] = None,
        apply_grid_blending: bool = True,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Executes chronological walk-forward validation.
        For each round r (where r > min_train_rounds):
          - Train on rounds < r
          - Test on round r
        If stage is an early pre-qualifying stage (e.g. pre_fp1..after_fp3),
        Sunday starting-grid features are masked out in evaluation to prevent leakage.
        """
        active_feature_cols = list(feature_cols) if feature_cols is not None else list(self.feature_cols)
        empirical_dnf_rate = 0.158
        if training_df is not None and "driver_dnf_rate" in training_df.columns:
            mean_val = pd.to_numeric(training_df["driver_dnf_rate"], errors="coerce").mean()
            if pd.notna(mean_val):
                empirical_dnf_rate = float(mean_val)

        if training_df is not None and not training_df.empty and "Round" in training_df.columns:
            training_df = training_df.copy()
            training_df["Round"] = pd.to_numeric(training_df["Round"], errors="coerce")
            rounds = sorted([int(r) for r in training_df["Round"].dropna().unique()])
        else:
            rounds = []

        if not rounds:
            return {
                "validation_rounds": [],
                "requested_rounds": [],
                "is_out_of_sample": False,
                "validation_status": "UNAVAILABLE",
                "validation_method": "none",
                "sample_count": 0,
                "failed_folds": [],
                "completed_folds": [],
                "diagnostic_message": "Insufficient history: training dataset is empty or contains no rounds.",
                "ensemble_comparisons": [],
                "best_w_rf": 0.40,
                "best_w_xgb": 0.30,
                "best_w_ridge": 0.30,
                "best_model_name": "Unavailable",
                "best_mae": None,
                "selected_residuals": np.array([]),
                "team_residuals": {},
                "rf_residuals": np.array([]),
                "xgb_residuals": np.array([]),
                "ridge_residuals": np.array([]),
                "multi_residuals": np.array([]),
                "rf_mae": None,
                "xgb_mae": None,
                "ridge_mae": None,
                "multi_mae": None,
                "custom_mae": None,
                "custom_residuals": None,
                "empirical_dnf_rate": empirical_dnf_rate,
                "grid_positions": np.array([]),
                "round_predictions": {},
                "actuals": np.array([]),
            }

        training_df = prepare_pace_training_rows(training_df.copy())
        if training_df.empty:
            return {
                "validation_rounds": [],
                "requested_rounds": [],
                "is_out_of_sample": False,
                "validation_status": "BLOCKED",
                "validation_method": "none",
                "sample_count": 0,
                "failed_folds": [],
                "completed_folds": [],
                "diagnostic_message": "No classified-finisher rows are eligible for pace regression.",
                "ensemble_comparisons": [],
                "best_w_rf": 0.40,
                "best_w_xgb": 0.30,
                "best_w_ridge": 0.30,
                "best_model_name": "Unavailable",
                "best_mae": None,
                "selected_residuals": np.array([]),
                "team_residuals": {},
                "rf_residuals": np.array([]),
                "xgb_residuals": np.array([]),
                "ridge_residuals": np.array([]),
                "multi_residuals": np.array([]),
                "rf_mae": None,
                "xgb_mae": None,
                "ridge_mae": None,
                "multi_mae": None,
                "custom_mae": None,
                "custom_residuals": None,
                "empirical_dnf_rate": empirical_dnf_rate,
                "grid_positions": np.array([]),
                "round_predictions": {},
                "actuals": np.array([]),
            }
        if "ActualFinish" not in training_df.columns:
            raise ValueError("Walk-forward evaluation requires an ActualFinish target column.")
        training_df["ActualFinish"] = pd.to_numeric(
            training_df["ActualFinish"], errors="coerce"
        )
        training_df.loc[
            ~np.isfinite(training_df["ActualFinish"]), "ActualFinish"
        ] = np.nan

        min_priors = self.min_train_rounds
        eligible_rounds = sorted(
            pd.to_numeric(training_df["Round"], errors="coerce").dropna().astype(int).unique()
        )
        val_rounds = [
            r for r in eligible_rounds
            if len([pr for pr in eligible_rounds if pr < r]) >= min_priors
            and len(
                training_df[
                    (training_df["Round"] < r)
                    & training_df["ActualFinish"].notna()
                ]
            ) >= self.min_train_samples
        ]

        tested_weights = [
            (1.0, 0.0, "100% RF"),
            (0.75, 0.25, "75% RF / 25% XGB"),
            (0.60, 0.40, "60% RF / 40% XGB"),
            (0.50, 0.50, "50% RF / 50% XGB"),
            (0.40, 0.60, "40% RF / 60% XGB"),
            (0.25, 0.75, "25% RF / 75% XGB"),
            (0.0, 1.0, "100% XGB"),
        ]

        custom_name = None
        if custom_weights is not None:
            c_w_rf, c_w_xgb = custom_weights
            match_custom = next(
                (tw[2] for tw in tested_weights if abs(tw[0] - c_w_rf) < 1e-4 and abs(tw[1] - c_w_xgb) < 1e-4),
                None
            )
            if match_custom:
                custom_name = match_custom
            else:
                rf_pct = int(round(c_w_rf * 100))
                xgb_pct = int(round(c_w_xgb * 100))
                custom_name = f"{rf_pct}% RF / {xgb_pct}% XGB"
                tested_weights = list(tested_weights) + [(c_w_rf, c_w_xgb, custom_name)]

        if not val_rounds:
            logger.info(
                f"No walk-forward validation rounds available ({len(rounds)} completed rounds <= min_train_rounds={self.min_train_rounds}). "
                f"Falling back to PRIOR_FALLBACK without out-of-sample evaluation."
            )
            train_copy = prepare_pace_training_rows(training_df.copy())
            if train_copy.empty:
                return {
                    "validation_rounds": [],
                    "requested_rounds": [],
                    "is_out_of_sample": False,
                    "validation_status": "BLOCKED",
                    "validation_method": "none",
                    "sample_count": 0,
                    "failed_folds": [],
                    "completed_folds": [],
                    "diagnostic_message": "No classified-finisher rows are eligible for pace regression.",
                    "ensemble_comparisons": [],
                    "best_w_rf": 0.40,
                    "best_w_xgb": 0.30,
                    "best_w_ridge": 0.30,
                    "best_model_name": "Unavailable",
                    "best_mae": None,
                    "selected_residuals": np.array([]),
                    "team_residuals": {},
                    "rf_residuals": np.array([]),
                    "xgb_residuals": np.array([]),
                    "ridge_residuals": np.array([]),
                    "multi_residuals": np.array([]),
                    "rf_mae": None,
                    "xgb_mae": None,
                    "ridge_mae": None,
                    "multi_mae": None,
                    "custom_mae": None,
                    "custom_residuals": None,
                    "empirical_dnf_rate": 0.158,
                    "grid_positions": np.array([]),
                    "round_predictions": {},
                    "actuals": np.array([]),
                }
            logger.info(
                f"Early-season (< {min_priors} rounds): skipping in-sample evaluation; "
                f"using prior fallback."
            )
            sel_cfg = self.config.get("model_selection", {})
            sel_mode = str(sel_cfg.get("mode", "multi_model")).lower().strip()
            if sel_mode in ("multi_model", "ensemble", "multi") and isinstance(sel_cfg.get("promoted_ensemble"), dict):
                pe = sel_cfg["promoted_ensemble"]
                best_w_rf = float(pe.get("rf_weight", 0.40))
                best_w_xgb = float(pe.get("xgb_weight", 0.30))
                best_w_ridge = float(pe.get("ridge_weight", 0.30))
            else:
                best_w_rf = float(sel_cfg.get("fixed_rf_weight", 0.60))
                best_w_xgb = float(sel_cfg.get("fixed_xgb_weight", 0.40))
                best_w_ridge = float(sel_cfg.get("fixed_ridge_weight", 0.0))

            total_w = best_w_rf + best_w_xgb + best_w_ridge
            if total_w > 1e-6:
                best_w_rf /= total_w
                best_w_xgb /= total_w
                best_w_ridge /= total_w
            else:
                best_w_rf, best_w_xgb, best_w_ridge = 0.40, 0.30, 0.30

            best_name = (
                f"Prior Ensemble ({best_w_rf * 100:.0f}% RF / "
                f"{best_w_xgb * 100:.0f}% XGB / {best_w_ridge * 100:.0f}% Ridge)"
            )
            prior_sigma = float(self.config.get("monte_carlo", {}).get("fallback_sigma", 2.85))
            logger.info(
                f"Early-season (< {min_priors} rounds): using prior sigma={prior_sigma:.2f} "
                f"and clearing residuals/team_residuals."
            )
            return {
                "validation_rounds": [],
                "requested_rounds": [],
                "is_out_of_sample": False,
                "validation_status": "PRIOR_FALLBACK",
                "validation_method": "prior_sigma_fallback",
                "calibration_source": "prior_fallback",
                "prior_sigma": prior_sigma,
                "sample_count": len(train_copy),
                "failed_folds": [],
                "completed_folds": [],
                "ensemble_comparisons": [],
                "best_w_rf": best_w_rf,
                "best_w_xgb": best_w_xgb,
                "best_w_ridge": best_w_ridge,
                "best_model_name": best_name,
                "best_mae": None,
                "selected_residuals": np.array([]),
                "team_residuals": {},
                "rf_residuals": np.array([]),
                "xgb_residuals": np.array([]),
                "ridge_residuals": np.array([]),
                "multi_residuals": np.array([]),
                "rf_mae": None,
                "xgb_mae": None,
                "ridge_mae": None,
                "multi_mae": None,
                "custom_mae": None,
                "custom_residuals": None,
                "empirical_dnf_rate": round(empirical_dnf_rate, 4),
                "grid_positions": np.array([]),
                "round_predictions": {},
                "actuals": np.array([]),
            }

        logger.info(f"Starting Walk-Forward Validation across rounds: {val_rounds}")

        rf_residuals = []
        xgb_residuals = []
        ridge_residuals = []
        multi_residuals = []

        p_rf, p_xgb, p_ridge = resolve_stage_ensemble_weights(self.config, stage=stage)
        multi_label = (
            f"Validated Multi-Model ({p_rf * 100:.0f}% RF / {p_xgb * 100:.0f}% XGB / {p_ridge * 100:.0f}% Ridge)"
        )

        round_predictions = {name: [] for _, _, name in tested_weights}
        round_predictions["100% Ridge"] = []
        round_predictions[multi_label] = []
        round_actuals = []
        round_grids = []
        round_teams = []
        round_circuit_keys = []
        round_circuit_types = []
        fold_metadata = []

        failed_folds = []
        completed_folds = []

        for r in val_rounds:
            train = training_df[training_df["Round"] < r].copy()
            test = training_df[training_df["Round"] == r].copy()

            if "ActualFinish" in train.columns:
                train = train.dropna(subset=["ActualFinish"])
            if "ActualFinish" in test.columns:
                test = test.dropna(subset=["ActualFinish"])

            if len(train) < self.min_train_samples:
                failed_folds.append({
                    "round": r,
                    "reason": f"insufficient_eligible_training_samples:{len(train)}<{self.min_train_samples}",
                })
                continue
            if test.empty:
                logger.warning(f"Walk-forward fold Round {r} has an empty testing set; skipping fold.")
                failed_folds.append({"round": r, "reason": "empty_testing_fold"})
                continue

            for col in active_feature_cols:
                if col not in train.columns:
                    train[col] = np.nan
                if col not in test.columns:
                    test[col] = np.nan

            if stage:
                train = apply_stage_feature_mask(train, stage)
                test = apply_stage_feature_mask(test, stage)

            imputer = create_feature_imputer(strategy="median")
            X_train_df = train[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            X_test_df = test[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            X_train = imputer.fit_transform(X_train_df)
            X_test = imputer.transform(X_test_df)

            y_train = train["ActualFinish"].values
            y_test = test["ActualFinish"].values
            train_sample_weights = compute_race_sample_weights(train)

            # Random Forest
            rf_cfg = self.model_cfg.get("random_forest", {})
            env_jobs = os.environ.get("APEXGRID_RF_N_JOBS")
            rf_n_jobs = int(env_jobs) if env_jobs is not None and env_jobs.strip() else int(rf_cfg.get("n_jobs", -1))
            rf = RandomForestRegressor(
                n_estimators=rf_cfg.get("n_estimators", 500),
                max_depth=rf_cfg.get("max_depth", 8),
                min_samples_leaf=rf_cfg.get("min_samples_leaf", 2),
                random_state=self.random_state,
                n_jobs=rf_n_jobs,
            )
            rf.fit(X_train, y_train, sample_weight=train_sample_weights)
            rf_pred = rf.predict(X_test)

            # XGBoost (Regressor or opt-in XGBRanker)
            xgb_cfg = self.model_cfg.get("xgboost", {})
            if bool(xgb_cfg.get("use_ranker", False)) and "Round" in train.columns:
                train_sorted_idx = np.argsort(train["Round"].to_numpy(dtype=float), kind="mergesort")
                X_tr_r = X_train[train_sorted_idx]
                y_tr_r = y_train[train_sorted_idx]
                rounds_sorted = train["Round"].to_numpy(dtype=float)[train_sorted_idx]
                _, grp_counts = np.unique(rounds_sorted, return_counts=True)
                max_g_tr = float(max(int(self.config.get("expected_grid_size", 22)), len(test), 1))
                y_rel = np.maximum(0.0, max_g_tr + 1.0 - y_tr_r)
                model_xgb = xgb.XGBRanker(
                    n_estimators=xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 250)),
                    max_depth=xgb_cfg.get("max_depth", 3),
                    learning_rate=xgb_cfg.get("learning_rate", 0.015),
                    subsample=xgb_cfg.get("subsample", 0.8),
                    colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
                    min_child_weight=xgb_cfg.get("min_child_weight", 2),
                    reg_alpha=xgb_cfg.get("reg_alpha", 1.0),
                    reg_lambda=xgb_cfg.get("reg_lambda", 2.0),
                    random_state=self.random_state,
                    objective="rank:ndcg",
                )
                model_xgb.fit(X_tr_r, y_tr_r if False else y_rel, group=grp_counts.tolist())
                raw_scores = model_xgb.predict(X_test)
                s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
                if s_max - s_min > 1e-9:
                    xgb_pred = 1.0 + ((s_max - raw_scores) / (s_max - s_min)) * float(max(len(test) - 1, 1))
                else:
                    xgb_pred = np.full(len(test), float(max(len(test), 1)) / 2.0)
            else:
                model_xgb = xgb.XGBRegressor(
                    n_estimators=xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 300)),
                    max_depth=xgb_cfg.get("max_depth", 4),
                    learning_rate=xgb_cfg.get("learning_rate", 0.03),
                    subsample=xgb_cfg.get("subsample", 0.8),
                    colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
                    min_child_weight=xgb_cfg.get("min_child_weight", 1),
                    reg_alpha=xgb_cfg.get("reg_alpha", 0.0),
                    reg_lambda=xgb_cfg.get("reg_lambda", 1.0),
                    random_state=self.random_state,
                    objective="reg:squarederror",
                )
                model_xgb.fit(X_train, y_train, sample_weight=train_sample_weights)
                xgb_pred = model_xgb.predict(X_test)

            # Ridge Regression
            ridge_cfg = self.model_cfg.get("ridge", {})
            alpha = float(ridge_cfg.get("alpha", 100.0))
            ridge_random_state = ridge_cfg.get("random_state", self.random_state)
            ridge_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha, random_state=ridge_random_state)),
            ])
            ridge_pipe.fit(X_train, y_train, ridge__sample_weight=train_sample_weights)
            max_grid = float(max(int(self.config.get("expected_grid_size", 22)), len(test), 1))
            ridge_pred_raw = ridge_pipe.predict(X_test)
            multi_pred = np.clip(p_rf * rf_pred + p_xgb * xgb_pred + p_ridge * ridge_pred_raw, 1.0, max_grid)
            ridge_pred = np.clip(ridge_pred_raw, 1.0, max_grid)

            grid_col = (
                "simulation_start_rank"
                if "simulation_start_rank" in test.columns
                and pd.to_numeric(test["simulation_start_rank"], errors="coerce").notna().any()
                else ("ActualStartingGrid" if "ActualStartingGrid" in test.columns else "GridPosition")
            )
            has_grid_data = False
            if grid_col in test.columns:
                raw_grids = pd.to_numeric(test[grid_col], errors="coerce")
                raw_grids = raw_grids.where(np.isfinite(raw_grids))
                if raw_grids.notna().any():
                    has_grid_data = True
                    median_grid = float(raw_grids.median())
                    grids = raw_grids.fillna(median_grid).values
                else:
                    grids = np.full(len(test), np.nan)
            else:
                grids = np.full(len(test), np.nan)
            round_grids.extend(grids)
            grid_component = np.where(np.isfinite(grids), grids, 0.0)

            # Resolve circuit-aware grid blending weights matching deployment Predictor
            c_key, c_type = self._resolve_circuit_info(test, r)
            stage_str = str(stage or "after_qualifying").lower().strip()
            is_pre_quali = stage_str in PRE_QUALI_STAGES
            eff_ot_ease = None
            if "circuit_overtaking_ease" in test.columns and not test.empty:
                ot_val = pd.to_numeric(test["circuit_overtaking_ease"].iloc[0], errors="coerce")
                if pd.notna(ot_val) and np.isfinite(float(ot_val)):
                    eff_ot_ease = float(ot_val)

            if apply_grid_blending and (not is_pre_quali) and has_grid_data:
                c_weights = self.circuit_weights.get(c_type, self.circuit_weights.get("default", {"grid_weight": 0.35, "ml_weight": 0.65}))
                eff_grid_w = float(c_weights.get("grid_weight", self.grid_weight))
                if eff_ot_ease is not None:
                    ot_delta = (0.50 - eff_ot_ease) * 0.15
                    eff_grid_w = float(np.clip(eff_grid_w + ot_delta, 0.20, 0.55))
                    eff_ml_w = 1.0 - eff_grid_w
                else:
                    eff_ml_w = float(c_weights.get("ml_weight", self.ml_weight))
            elif apply_grid_blending and is_pre_quali:
                # Build strictly leakage-free OOF provisional grid proxy from unmasked pre-quali signals
                prov_proxy = None
                if "provisional_grid_position" in test.columns:
                    cand = pd.to_numeric(test["provisional_grid_position"], errors="coerce")
                    cand = cand.where(np.isfinite(cand))
                    if cand.notna().any():
                        prov_proxy = cand.fillna(float(cand.median())).to_numpy(dtype=float)

                if prov_proxy is None and not test.empty:
                    signal_parts = []
                    if "driver_quali_ewma" in test.columns:
                        q_ewma = pd.to_numeric(test["driver_quali_ewma"], errors="coerce")
                        if q_ewma.notna().any():
                            signal_parts.append(q_ewma.fillna(float(q_ewma.median())).rank(method="min").to_numpy(dtype=float))
                    if stage_str in {"after_fp1", "after_fp2", "after_fp3", "after_sprint_qualifying", "after_sprint_race", "after_sprint"} and "practice_gap_pct" in test.columns:
                        p_gap = pd.to_numeric(test["practice_gap_pct"], errors="coerce")
                        if p_gap.notna().any():
                            signal_parts.append(p_gap.fillna(float(p_gap.median())).rank(method="min").to_numpy(dtype=float))
                    if stage_str in {"after_sprint_race", "after_sprint"} and "sprint_finish_pos" in test.columns:
                        s_pos = pd.to_numeric(test["sprint_finish_pos"], errors="coerce")
                        if s_pos.notna().any():
                            signal_parts.append(s_pos.fillna(float(s_pos.median())).rank(method="min").to_numpy(dtype=float))
                    if signal_parts:
                        combined_score = np.mean(signal_parts, axis=0)
                        prov_proxy = (np.argsort(np.argsort(combined_score)) + 1).astype(float)

                if prov_proxy is not None:
                    c_weights = self.circuit_weights.get(c_type, self.circuit_weights.get("default", {"grid_weight": 0.35, "ml_weight": 0.65}))
                    base_grid_w = float(c_weights.get("grid_weight", self.grid_weight))
                    default_disc = float(self.config.get("blending", {}).get("provisional_grid_discount", 0.5))
                    discount = resolve_stage_grid_discount(
                        stage=stage_str,
                        circuit_type=c_type,
                        overtaking_ease=eff_ot_ease,
                        default_discount=default_disc,
                    )
                    eff_grid_w = float(base_grid_w * discount)
                    eff_ml_w = 1.0 - eff_grid_w
                    grid_component = prov_proxy
                else:
                    eff_grid_w = 0.0
                    eff_ml_w = 1.0
            else:
                eff_grid_w = 0.0
                eff_ml_w = 1.0

            blended_rf = eff_ml_w * rf_pred + eff_grid_w * grid_component
            blended_xgb = eff_ml_w * xgb_pred + eff_grid_w * grid_component
            blended_ridge = eff_ml_w * ridge_pred + eff_grid_w * grid_component
            blended_multi = eff_ml_w * multi_pred + eff_grid_w * grid_component

            rf_residuals.extend(y_test - blended_rf)
            xgb_residuals.extend(y_test - blended_xgb)
            ridge_residuals.extend(y_test - blended_ridge)
            multi_residuals.extend(y_test - blended_multi)
            round_actuals.extend(y_test)
            if "TeamName" in test.columns:
                fold_teams = test["TeamName"].fillna("").astype(str).tolist()
            elif "Constructor" in test.columns:
                fold_teams = test["Constructor"].fillna("").astype(str).tolist()
            else:
                fold_teams = [""] * len(test)
            round_teams.extend(fold_teams)

            for w_rf, w_xgb, name in tested_weights:
                blend_pred = w_rf * rf_pred + w_xgb * xgb_pred
                final_blended = eff_ml_w * blend_pred + eff_grid_w * grid_component
                round_predictions[name].extend(final_blended)

            round_predictions["100% Ridge"].extend(blended_ridge)
            round_predictions[multi_label].extend(blended_multi)
            round_circuit_keys.extend([c_key] * len(y_test))
            round_circuit_types.extend([c_type] * len(y_test))
            fold_metadata.append({
                "round": int(r),
                "circuit_key": c_key,
                "circuit_type": c_type,
                "samples": int(len(y_test)),
            })
            completed_folds.append(r)

        if len(completed_folds) == 0:
            if failed_folds:
                fold_details = ", ".join(f"Round {f['round']}: {f['reason']}" for f in failed_folds)
                diagnostic = f"Walk-forward validation blocked: {len(failed_folds)} of {len(val_rounds)} fold(s) failed ({fold_details})."
            else:
                diagnostic = "Walk-forward validation blocked: no validation folds completed successfully."
            logger.warning(diagnostic)
            return {
                "validation_rounds": completed_folds,
                "requested_rounds": val_rounds,
                "is_out_of_sample": False,
                "validation_status": "BLOCKED",
                "validation_method": "chronological_walk_forward",
                "sample_count": len(round_actuals),
                "failed_folds": failed_folds,
                "completed_folds": completed_folds,
                "diagnostic_message": diagnostic,
                "ensemble_comparisons": [
                    {
                        "model_name": name,
                        "rf_weight": w_rf,
                        "xgb_weight": w_xgb,
                        "mae": None,
                        "medae": None,
                        "rmse": None,
                        "spearman": None,
                    }
                    for w_rf, w_xgb, name in tested_weights
                ] + [
                    {
                        "model_name": "100% Ridge",
                        "rf_weight": 0.0,
                        "xgb_weight": 0.0,
                        "ridge_weight": 1.0,
                        "mae": None,
                        "medae": None,
                        "rmse": None,
                        "spearman": None,
                    },
                    {
                        "model_name": multi_label,
                        "rf_weight": p_rf,
                        "xgb_weight": p_xgb,
                        "ridge_weight": p_ridge,
                        "mae": None,
                        "medae": None,
                        "rmse": None,
                        "spearman": None,
                    },
                ],
                "best_w_rf": p_rf,
                "best_w_xgb": p_xgb,
                "best_w_ridge": p_ridge,
                "best_model_name": f"Fallback Baseline ({p_rf * 100:.0f}% RF / {p_xgb * 100:.0f}% XGB / {p_ridge * 100:.0f}% Ridge)",
                "best_mae": None,
                "team_residuals": {},
                "selected_residuals": np.array([]),
                "rf_residuals": np.array([]),
                "xgb_residuals": np.array([]),
                "ridge_residuals": np.array([]),
                "multi_residuals": np.array([]),
                "rf_mae": None,
                "xgb_mae": None,
                "ridge_mae": None,
                "multi_mae": None,
                "custom_mae": None,
                "custom_residuals": None,
                "empirical_dnf_rate": empirical_dnf_rate,
                "grid_positions": np.array(round_grids),
                "round_predictions": round_predictions,
                "actuals": np.array(round_actuals),
            }

        # Compute summary metrics across all validation rounds
        actuals = np.array(round_actuals)
        ensemble_results = []

        for w_rf, w_xgb, name in tested_weights:
            preds = np.array(round_predictions[name])
            mae = float(mean_absolute_error(actuals, preds))
            medae = float(median_absolute_error(actuals, preds))
            rmse = float(np.sqrt(mean_squared_error(actuals, preds)))
            spearman_corr = float(spearmanr(actuals, preds).statistic)
            pairwise_acc = compute_pairwise_ordering_accuracy(actuals, preds)

            ensemble_results.append({
                "model_name": name,
                "rf_weight": w_rf,
                "xgb_weight": w_xgb,
                "mae": round(mae, 4),
                "medae": round(medae, 4),
                "rmse": round(rmse, 4),
                "spearman": round(spearman_corr, 4) if np.isfinite(spearman_corr) else None,
                "pairwise_accuracy": round(pairwise_acc, 4) if np.isfinite(pairwise_acc) else None,
            })

        # Add Ridge and Multi-Model evaluations
        ridge_preds = np.array(round_predictions["100% Ridge"])
        ridge_mae = float(mean_absolute_error(actuals, ridge_preds))
        ridge_medae = float(median_absolute_error(actuals, ridge_preds))
        ridge_rmse = float(np.sqrt(mean_squared_error(actuals, ridge_preds)))
        ridge_spearman = float(spearmanr(actuals, ridge_preds).statistic)
        ridge_pairwise = compute_pairwise_ordering_accuracy(actuals, ridge_preds)

        ensemble_results.append({
            "model_name": "100% Ridge",
            "rf_weight": 0.0,
            "xgb_weight": 0.0,
            "ridge_weight": 1.0,
            "mae": round(ridge_mae, 4),
            "medae": round(ridge_medae, 4),
            "rmse": round(ridge_rmse, 4),
            "spearman": round(ridge_spearman, 4) if np.isfinite(ridge_spearman) else None,
            "pairwise_accuracy": round(ridge_pairwise, 4) if np.isfinite(ridge_pairwise) else None,
        })

        multi_preds = np.array(round_predictions[multi_label])
        multi_mae = float(mean_absolute_error(actuals, multi_preds))
        multi_medae = float(median_absolute_error(actuals, multi_preds))
        multi_rmse = float(np.sqrt(mean_squared_error(actuals, multi_preds)))
        multi_spearman = float(spearmanr(actuals, multi_preds).statistic)
        multi_pairwise = compute_pairwise_ordering_accuracy(actuals, multi_preds)

        ensemble_results.append({
            "model_name": multi_label,
            "rf_weight": p_rf,
            "xgb_weight": p_xgb,
            "ridge_weight": p_ridge,
            "mae": round(multi_mae, 4),
            "medae": round(multi_medae, 4),
            "rmse": round(multi_rmse, 4),
            "spearman": round(multi_spearman, 4) if np.isfinite(multi_spearman) else None,
            "pairwise_accuracy": round(multi_pairwise, 4) if np.isfinite(multi_pairwise) else None,
        })

        # Rank configurations strictly by walk-forward MAE (Option 1: dynamic auto-selection)
        sorted_ensembles = sorted(ensemble_results, key=lambda x: x["mae"])
        best_cfg = sorted_ensembles[0]
        best_w_rf = best_cfg["rf_weight"]
        best_w_xgb = best_cfg["xgb_weight"]
        best_w_ridge = best_cfg.get("ridge_weight", 0.0)
        best_name = best_cfg["model_name"]
        best_mae = best_cfg["mae"]

        if best_name in round_predictions and len(round_predictions[best_name]) == len(actuals):
            selected_residuals = np.array(actuals) - np.array(round_predictions[best_name])
        elif best_w_ridge >= 0.5:
            selected_residuals = np.array(ridge_residuals)
        elif best_cfg.get("ridge_weight", 0.0) > 0.2:
            selected_residuals = np.array(multi_residuals)
        elif best_w_rf >= 0.5:
            selected_residuals = np.array(rf_residuals)
        else:
            selected_residuals = np.array(xgb_residuals)
        logger.info(f"Dynamic walk-forward selection winner: {best_name} (MAE={best_mae:.4f})")

        custom_mae = None
        custom_residuals = None
        if custom_name is not None:
            custom_match = next((x for x in ensemble_results if x["model_name"] == custom_name), None)
            if custom_match is not None:
                custom_mae = custom_match["mae"]
            if custom_name in round_predictions:
                custom_preds = np.array(round_predictions[custom_name])
                custom_residuals = np.array(actuals) - custom_preds

        xgb_match = next((x for x in ensemble_results if x["model_name"] == "100% XGB"), ensemble_results[6])

        team_residuals_map: Dict[str, List[float]] = {}
        for team_name, res_val in zip(round_teams, selected_residuals):
            if team_name:
                team_residuals_map.setdefault(team_name, []).append(float(res_val))
        team_residuals: Dict[str, np.ndarray] = {
            team: np.array(vals, dtype=float) for team, vals in team_residuals_map.items()
        }

        best_preds_arr = (
            np.array(round_predictions[best_name], dtype=float)
            if best_name in round_predictions and len(round_predictions[best_name]) == len(actuals)
            else actuals - selected_residuals
        )
        circuit_type_breakdown: Dict[str, Dict[str, Any]] = {}
        for c_type_val in sorted(set(round_circuit_types)):
            mask = np.array([ct == c_type_val for ct in round_circuit_types], dtype=bool)
            if mask.any():
                ct_actuals = actuals[mask]
                ct_preds = best_preds_arr[mask]
                ct_rounds = len({fm["round"] for fm in fold_metadata if fm["circuit_type"] == c_type_val})
                circuit_type_breakdown[c_type_val] = {
                    "rounds": ct_rounds,
                    "samples": int(mask.sum()),
                    "mae": round(float(mean_absolute_error(ct_actuals, ct_preds)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(ct_actuals, ct_preds))), 4),
                }

        circuit_breakdown: Dict[str, Dict[str, Any]] = {}
        for c_key_val in sorted(set(round_circuit_keys)):
            mask = np.array([ck == c_key_val for ck in round_circuit_keys], dtype=bool)
            if mask.any():
                ck_actuals = actuals[mask]
                ck_preds = best_preds_arr[mask]
                ck_type = next((fm["circuit_type"] for fm in fold_metadata if fm["circuit_key"] == c_key_val), "default")
                circuit_breakdown[c_key_val] = {
                    "circuit_type": ck_type,
                    "samples": int(mask.sum()),
                    "mae": round(float(mean_absolute_error(ck_actuals, ck_preds)), 4),
                    "rmse": round(float(np.sqrt(mean_squared_error(ck_actuals, ck_preds))), 4),
                }

        if circuit_type_breakdown:
            summary_str = ", ".join(
                f"{ct}: MAE={stats['mae']:.3f} ({stats['rounds']}r)"
                for ct, stats in circuit_type_breakdown.items()
            )
            logger.info(f"Walk-forward circuit-type breakdown [{best_name}]: {summary_str}")

        val_status = "DEGRADED" if failed_folds else "CHRONOLOGICAL_WALK_FORWARD"
        diag_msg = (
            f"Walk-forward validation degraded: {len(completed_folds)} of {len(val_rounds)} fold(s) completed ({len(failed_folds)} skipped)."
            if failed_folds
            else f"Successfully completed chronological walk-forward validation across {len(completed_folds)} rounds."
        )
        return {
            "validation_rounds": completed_folds if failed_folds else val_rounds,
            "requested_rounds": val_rounds,
            "is_out_of_sample": True,
            "validation_status": val_status,
            "validation_method": "chronological_walk_forward",
            "sample_count": len(actuals),
            "failed_folds": failed_folds,
            "completed_folds": completed_folds,
            "fold_metadata": fold_metadata,
            "circuit_type_breakdown": circuit_type_breakdown,
            "circuit_breakdown": circuit_breakdown,
            "diagnostic_message": diag_msg,
            "ensemble_comparisons": ensemble_results,
            "best_w_rf": best_w_rf,
            "best_w_xgb": best_w_xgb,
            "best_w_ridge": best_w_ridge,
            "best_model_name": best_name,
            "best_mae": best_mae,
            "selected_residuals": selected_residuals,
            "team_residuals": team_residuals,
            "rf_residuals": np.array(rf_residuals),
            "xgb_residuals": np.array(xgb_residuals),
            "ridge_residuals": np.array(ridge_residuals),
            "multi_residuals": np.array(multi_residuals),
            "rf_mae": ensemble_results[0]["mae"],
            "xgb_mae": xgb_match["mae"],
            "ridge_mae": round(ridge_mae, 4),
            "multi_mae": round(multi_mae, 4),
            "custom_mae": custom_mae,
            "custom_residuals": custom_residuals,
            "empirical_dnf_rate": round(empirical_dnf_rate, 4),
            "grid_positions": np.array(round_grids),
            "round_predictions": round_predictions,
            "actuals": actuals,
        }

    def evaluate_grid_blend_sweep(
        self,
        training_df: pd.DataFrame,
        ml_models: Optional[Dict[str, Tuple[float, float]]] = None,
        grid_weights: Optional[List[float]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Evaluates ML + ActualStartingGrid blending across specified grid weights
        using the exact same chronological OOF walk-forward predictions.

        Parameters
        ----------
        training_df : pd.DataFrame
            Completed training features dataset.
        ml_models : dict, optional
            Mapping of model_name -> (w_rf, w_xgb). Default evaluates:
            100% RF, 75% RF / 25% XGB, and 60% RF / 40% XGB.
        grid_weights : list of float, optional
            Grid weight values to sweep (e.g. [0.0, 0.05, ..., 0.50]).
        """
        eval_base = self.evaluate_walk_forward(training_df, apply_grid_blending=False)
        actuals = eval_base.get("actuals", np.array([]))
        if len(actuals) == 0:
            return {}
        grids = eval_base["grid_positions"]
        if not np.isfinite(grids).all():
            return {}
        round_preds = eval_base["round_predictions"]

        if ml_models is None:
            ml_models = {
                "100% RF": (1.0, 0.0),
                "75% RF / 25% XGB": (0.75, 0.25),
                "60% RF / 40% XGB": (0.60, 0.40),
            }

        if grid_weights is None:
            grid_weights = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

        sweep_results = {}

        for m_name, (w_rf, w_xgb) in ml_models.items():
            if m_name in round_preds:
                ml_pred = np.array(round_preds[m_name])
            else:
                rf_p = np.array(round_preds["100% RF"])
                xgb_p = np.array(round_preds["100% XGB"])
                ml_pred = w_rf * rf_p + w_xgb * xgb_p

            pure_ml_mae = float(mean_absolute_error(actuals, ml_pred))
            model_evals = []

            for w_grid in grid_weights:
                w_ml = round(1.0 - w_grid, 4)
                blended = w_ml * ml_pred + w_grid * grids
                mae = float(mean_absolute_error(actuals, blended))
                medae = float(median_absolute_error(actuals, blended))
                rmse = float(np.sqrt(mean_squared_error(actuals, blended)))
                spearman_corr = float(spearmanr(actuals, blended).statistic)

                model_evals.append({
                    "ml_model": m_name,
                    "ml_weight": w_ml,
                    "grid_weight": round(w_grid, 4),
                    "mae": round(mae, 4),
                    "delta_mae": round(mae - pure_ml_mae, 4),
                    "medae": round(medae, 4),
                    "rmse": round(rmse, 4),
                    "spearman": round(spearman_corr, 4) if np.isfinite(spearman_corr) else None,
                })

            sweep_results[m_name] = model_evals

        return sweep_results

    @staticmethod
    def compute_ranked_probability_score(
        sim_finishes: np.ndarray,
        actual_finishes: np.ndarray,
        n_positions: Optional[int] = None,
    ) -> float:
        """
        Compute mean Ranked Probability Score (RPS) across drivers for simulated
        finishing rank distributions ``sim_finishes`` of shape ``(S, N)`` against
        observed finishing positions ``actual_finishes`` of shape ``(N,)``.
        """
        if sim_finishes.size == 0 or len(actual_finishes) == 0:
            return float("nan")
        n_pos = int(n_positions or sim_finishes.shape[1])
        if n_pos <= 1:
            return 0.0
        rps_vals = []
        for idx, actual in enumerate(actual_finishes):
            if not np.isfinite(actual):
                continue
            ranks = sim_finishes[:, idx]
            cutoffs = np.arange(1, n_pos)
            pred_cdf = np.mean(ranks[:, None] <= cutoffs[None, :], axis=0)
            obs_cdf = (actual <= cutoffs).astype(float)
            rps_vals.append(float(np.mean((pred_cdf - obs_cdf) ** 2)))
        return float(np.mean(rps_vals)) if rps_vals else float("nan")

    def evaluate_probabilistic_calibration(
        self,
        training_df: pd.DataFrame,
        stage: Optional[str] = None,
        n_simulations: int = 2000,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate out-of-fold probabilistic calibration (Brier scores for Win, Top3,
        Points, and Ranked Probability Score) across chronological walk-forward folds
        without leaking future rounds.
        """
        from apexgrid.simulation.monte_carlo import MonteCarloSimulator

        active_feature_cols = list(feature_cols) if feature_cols is not None else list(self.feature_cols)
        if training_df is None or training_df.empty or "Round" not in training_df.columns:
            return {
                "status": "UNAVAILABLE",
                "validation_rounds": [],
                "sample_count": 0,
                "win_brier_score": None,
                "top3_brier_score": None,
                "points_brier_score": None,
                "ranked_probability_score": None,
                "folds": [],
            }

        raw_df = training_df.copy()
        if "ActualFinish" not in raw_df.columns:
            raise ValueError("Probabilistic calibration requires an ActualFinish target column.")
        raw_df["ActualFinish"] = pd.to_numeric(raw_df["ActualFinish"], errors="coerce")
        raw_df.loc[~np.isfinite(raw_df["ActualFinish"]), "ActualFinish"] = np.nan

        pace_df = prepare_pace_training_rows(raw_df.copy())
        rounds = sorted([int(r) for r in pace_df["Round"].dropna().unique()])
        val_rounds = [
            r for r in rounds
            if len([pr for pr in rounds if pr < r]) >= self.min_train_rounds
            and len(
                pace_df[
                    (pace_df["Round"] < r)
                    & pace_df["ActualFinish"].notna()
                ]
            ) >= self.min_train_samples
        ]
        if not val_rounds:
            return {
                "status": "PRIOR_FALLBACK",
                "validation_rounds": [],
                "sample_count": 0,
                "win_brier_score": None,
                "top3_brier_score": None,
                "points_brier_score": None,
                "ranked_probability_score": None,
                "folds": [],
            }

        simulator = MonteCarloSimulator(self.config)
        prior_residuals: list[float] = []
        win_briers: list[float] = []
        top3_briers: list[float] = []
        points_briers: list[float] = []
        rps_scores: list[float] = []
        fold_summaries: list[Dict[str, Any]] = []

        for r in val_rounds:
            train = pace_df[pace_df["Round"] < r].dropna(subset=["ActualFinish"]).copy()
            test = raw_df[raw_df["Round"] == r].copy()
            if "RaceStatus" in test.columns:
                test = test[test["RaceStatus"].astype(str).str.upper() != "DNS"].copy()
            if train.empty or test.empty:
                logger.warning(f"Skipping probabilistic calibration fold Round {r}: empty train or test.")
                continue

            for col in active_feature_cols:
                if col not in train.columns:
                    train[col] = np.nan
                if col not in test.columns:
                    test[col] = np.nan

            if stage:
                train = apply_stage_feature_mask(train, stage)
                test = apply_stage_feature_mask(test, stage)

            imputer = create_feature_imputer(strategy="median")
            X_train_df = train[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            X_test_df = test[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            X_train = imputer.fit_transform(X_train_df)
            X_test = imputer.transform(X_test_df)
            y_train = train["ActualFinish"].values
            y_test = test["ActualFinish"].values
            cal_sample_weights = compute_race_sample_weights(train)

            rf_cfg = self.model_cfg.get("random_forest", {})
            env_jobs = os.environ.get("APEXGRID_RF_N_JOBS")
            rf_n_jobs = int(env_jobs) if env_jobs is not None and env_jobs.strip() else int(rf_cfg.get("n_jobs", -1))
            rf = RandomForestRegressor(
                n_estimators=rf_cfg.get("n_estimators", 500),
                max_depth=rf_cfg.get("max_depth", 8),
                min_samples_leaf=rf_cfg.get("min_samples_leaf", 2),
                random_state=self.random_state,
                n_jobs=rf_n_jobs,
            )
            rf.fit(X_train, y_train, sample_weight=cal_sample_weights)

            xgb_cfg = self.model_cfg.get("xgboost", {})
            if bool(xgb_cfg.get("use_ranker", False)) and "Round" in train.columns:
                train_sorted_idx = np.argsort(train["Round"].to_numpy(dtype=float), kind="mergesort")
                X_tr_r = X_train[train_sorted_idx]
                y_tr_r = y_train[train_sorted_idx]
                rounds_sorted = train["Round"].to_numpy(dtype=float)[train_sorted_idx]
                _, grp_counts = np.unique(rounds_sorted, return_counts=True)
                max_g_tr = float(max(int(self.config.get("expected_grid_size", 22)), len(test), 1))
                y_rel = np.maximum(0.0, max_g_tr + 1.0 - y_tr_r)
                model_xgb = xgb.XGBRanker(
                    n_estimators=xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 250)),
                    max_depth=xgb_cfg.get("max_depth", 3),
                    learning_rate=xgb_cfg.get("learning_rate", 0.015),
                    subsample=xgb_cfg.get("subsample", 0.8),
                    colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
                    min_child_weight=xgb_cfg.get("min_child_weight", 2),
                    reg_alpha=xgb_cfg.get("reg_alpha", 1.0),
                    reg_lambda=xgb_cfg.get("reg_lambda", 2.0),
                    random_state=self.random_state,
                    objective="rank:ndcg",
                )
                model_xgb.fit(X_tr_r, y_rel, group=grp_counts.tolist())
                raw_scores = model_xgb.predict(X_test)
                s_min, s_max = float(np.min(raw_scores)), float(np.max(raw_scores))
                if s_max - s_min > 1e-9:
                    xgb_pred_cal = 1.0 + ((s_max - raw_scores) / (s_max - s_min)) * float(max(len(test) - 1, 1))
                else:
                    xgb_pred_cal = np.full(len(test), float(max(len(test), 1)) / 2.0)
            else:
                model_xgb = xgb.XGBRegressor(
                    n_estimators=xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 300)),
                    max_depth=xgb_cfg.get("max_depth", 4),
                    learning_rate=xgb_cfg.get("learning_rate", 0.03),
                    subsample=xgb_cfg.get("subsample", 0.8),
                    colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
                    min_child_weight=xgb_cfg.get("min_child_weight", 1),
                    reg_alpha=xgb_cfg.get("reg_alpha", 0.0),
                    reg_lambda=xgb_cfg.get("reg_lambda", 1.0),
                    random_state=self.random_state,
                    objective="reg:squarederror",
                )
                model_xgb.fit(X_train, y_train, sample_weight=cal_sample_weights)
                xgb_pred_cal = model_xgb.predict(X_test)

            ridge_cfg = self.model_cfg.get("ridge", {})
            ridge_random_state = ridge_cfg.get("random_state", self.random_state)
            ridge_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=float(ridge_cfg.get("alpha", 100.0)), random_state=ridge_random_state)),
            ])
            ridge_pipe.fit(X_train, y_train, ridge__sample_weight=cal_sample_weights)

            p_rf, p_xgb, p_ridge = resolve_stage_ensemble_weights(self.config, stage=stage)
            max_grid = float(max(int(self.config.get("expected_grid_size", 22)), len(test), 1))
            ridge_pred_cal = ridge_pipe.predict(X_test)
            preds = np.clip(
                p_rf * rf.predict(X_test) + p_xgb * xgb_pred_cal + p_ridge * ridge_pred_cal,
                1.0,
                max_grid,
            )

            # Strictly use residuals from prior OOF folds (< r)
            res_arr = np.asarray(prior_residuals, dtype=float) if prior_residuals else None
            target_sim_df = test.copy().reset_index(drop=True)
            if "Abbreviation" not in target_sim_df.columns:
                target_sim_df["Abbreviation"] = [f"D{i}" for i in range(len(target_sim_df))]
            target_sim_df["__actual_finish"] = y_test
            c_key, _ = self._resolve_circuit_info(test, r)

            sim_df, sim_meta = simulator.simulate(
                target_sim_df,
                preds,
                residuals=res_arr,
                circuit_key=c_key,
                n_simulations=n_simulations,
                seed=self.random_state + int(r),
                return_finish_matrix=True,
            )
            merged = pd.merge(
                sim_df,
                target_sim_df[["Abbreviation", "__actual_finish"]],
                on="Abbreviation",
                how="inner",
            )
            y_act = merged["__actual_finish"].to_numpy(dtype=float)
            finite_act = np.isfinite(y_act)
            if finite_act.any():
                y_act_f = y_act[finite_act]
                win_b = float(np.mean((merged.loc[finite_act, "WinProbability"].to_numpy() / 100.0 - (y_act_f == 1).astype(float)) ** 2))
                top3_b = float(np.mean((merged.loc[finite_act, "Top3Probability"].to_numpy() / 100.0 - (y_act_f <= 3).astype(float)) ** 2))
                pts_b = float(np.mean((merged.loc[finite_act, "PointsProbability"].to_numpy() / 100.0 - (y_act_f <= 10).astype(float)) ** 2))
            else:
                win_b = top3_b = pts_b = float("nan")

            # Align simulated rank columns to active target_sim_df rows for exact RPS
            sim_finishes = sim_meta.pop("sim_finishes", None)
            if "StartingGridStatus" in target_sim_df.columns:
                active_mask = ~target_sim_df["StartingGridStatus"].astype(str).str.upper().isin({"DNS", "DSQ"})
            else:
                active_mask = pd.Series(True, index=target_sim_df.index)
            y_test_active = y_test[active_mask.to_numpy()]
            rps = (
                self.compute_ranked_probability_score(sim_finishes, y_test_active, n_positions=len(y_test_active))
                if sim_finishes is not None and len(y_test_active) > 0 and sim_finishes.shape[1] == len(y_test_active)
                else float("nan")
            )

            if np.isfinite(win_b):
                win_briers.append(win_b)
            if np.isfinite(top3_b):
                top3_briers.append(top3_b)
            if np.isfinite(pts_b):
                points_briers.append(pts_b)
            if np.isfinite(rps):
                rps_scores.append(rps)

            fold_summaries.append({
                "round": r,
                "win_brier_score": round(win_b, 4) if np.isfinite(win_b) else None,
                "top3_brier_score": round(top3_b, 4) if np.isfinite(top3_b) else None,
                "points_brier_score": round(pts_b, 4) if np.isfinite(pts_b) else None,
                "ranked_probability_score": round(rps, 4) if np.isfinite(rps) else None,
            })

            if "PaceEligible" in test.columns:
                pace_mask = pd.to_numeric(test["PaceEligible"], errors="coerce").fillna(0).to_numpy() == 1
            elif "DNFTarget" in test.columns:
                pace_mask = pd.to_numeric(test["DNFTarget"], errors="coerce").fillna(0).to_numpy() == 0
            else:
                pace_mask = np.ones(len(y_test), dtype=bool)
            prior_residuals.extend((y_test - preds)[np.isfinite(y_test) & pace_mask].tolist())

        if not fold_summaries:
            return {
                "status": "BLOCKED",
                "validation_rounds": [],
                "sample_count": 0,
                "win_brier_score": None,
                "top3_brier_score": None,
                "points_brier_score": None,
                "ranked_probability_score": None,
                "folds": [],
            }

        completed_cal_rounds = [f["round"] for f in fold_summaries]
        return {
            "status": "CHRONOLOGICAL_WALK_FORWARD",
            "validation_rounds": completed_cal_rounds,
            "sample_count": sum(len(raw_df[raw_df["Round"] == r]) for r in completed_cal_rounds),
            "win_brier_score": round(float(np.mean(win_briers)), 4),
            "top3_brier_score": round(float(np.mean(top3_briers)), 4),
            "points_brier_score": round(float(np.mean(points_briers)), 4),
            "ranked_probability_score": round(float(np.mean(rps_scores)), 4) if rps_scores else None,
            "folds": fold_summaries,
        }


