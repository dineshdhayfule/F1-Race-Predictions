"""
Inference and Deterministic Prediction Module
=============================================
Generates point predictions from trained estimators and produces blended grid expectations.
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from apexgrid.utils.logging_utils import get_logger

logger = get_logger("model_predict")


STAGE_GRID_DISCOUNTS: Dict[str, float] = {
    "pre_fp1": 0.40,
    "after_fp1": 0.45,
    "after_fp2": 0.50,
    "after_fp3": 0.65,
    "after_sprint_qualifying": 0.55,
    "after_sprint_race": 0.65,
    "after_sprint": 0.65,
}


def resolve_stage_grid_discount(
    stage: Optional[str],
    circuit_type: Optional[str] = None,
    overtaking_ease: Optional[float] = None,
    default_discount: float = 0.5,
) -> float:
    """
    Resolves the provisional-grid discount factor for a pre-qualifying stage,
    optionally adjusting for circuit overtaking characteristics.
    """
    stage_clean = str(stage).lower().strip() if stage is not None else ""
    base = float(STAGE_GRID_DISCOUNTS.get(stage_clean, default_discount))

    c_type = str(circuit_type or "").lower().strip()
    ot_val: Optional[float] = None
    if overtaking_ease is not None:
        try:
            f_ot = float(overtaking_ease)
            if np.isfinite(f_ot):
                ot_val = f_ot
        except (TypeError, ValueError):
            ot_val = None

    if c_type == "street" or (ot_val is not None and ot_val < 0.40):
        return float(min(0.85, base * 1.10))
    if ot_val is not None and ot_val > 0.60:
        return float(base * 0.90)
    return base


def resolve_stage_ensemble_weights(
    config: Dict[str, Any],
    stage: Optional[str] = None,
) -> Tuple[float, float, float]:
    """
    Resolves (rf_weight, xgb_weight, ridge_weight) for a prediction stage.
    Checks model_selection.stage_weights[stage] first, falling back to promoted_ensemble (0.40/0.30/0.30).
    """
    sel_cfg = config.get("model_selection", {})
    promoted = sel_cfg.get("promoted_ensemble", {})
    stage_weights = sel_cfg.get("stage_weights", {})
    stage_clean = str(stage).lower().strip() if stage is not None else ""
    stage_src = stage_weights.get(stage_clean) if (stage_clean and isinstance(stage_weights, dict)) else None
    src: Dict[str, Any] = stage_src if isinstance(stage_src, dict) else promoted

    w_rf = float(src.get("rf_weight", promoted.get("rf_weight", 0.40)))
    w_xgb = float(src.get("xgb_weight", promoted.get("xgb_weight", 0.30)))
    w_ridge = float(src.get("ridge_weight", promoted.get("ridge_weight", 0.30)))
    tot = w_rf + w_xgb + w_ridge
    if tot > 0.0 and np.isfinite(tot):
        return w_rf / tot, w_xgb / tot, w_ridge / tot
    return 0.40, 0.30, 0.30


class Predictor:
    """Generates deterministic finishing predictions for target race."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.feature_cols = config.get("features", config.get("feature_columns", []))
        self.ens_cfg = config.get("model_selection", {}).get("promoted_ensemble", {})
        blend_cfg = config.get("blending", {})
        self.rf_weight = self.ens_cfg.get("rf_weight", 0.40)
        self.xgb_weight = self.ens_cfg.get("xgb_weight", 0.30)
        self.ridge_weight = self.ens_cfg.get("ridge_weight", 0.30)
        self.grid_weight = blend_cfg.get("grid_weight", self.ens_cfg.get("grid_weight", 0.35))
        self.ml_weight = blend_cfg.get("ml_weight", self.ens_cfg.get("ml_weight", 0.65))
        self.circuit_aware = blend_cfg.get("circuit_aware", True)
        self.circuit_weights = blend_cfg.get("circuit_weights", {
            "street": {"grid_weight": 0.50, "ml_weight": 0.50},
            "permanent": {"grid_weight": 0.35, "ml_weight": 0.65},
            "temporary": {"grid_weight": 0.45, "ml_weight": 0.55},
            "default": {"grid_weight": 0.35, "ml_weight": 0.65}
        })

    def resolve_blending_weights(
        self,
        circuit_type: Optional[str] = None,
        custom_grid_weight: Optional[float] = None,
        custom_ml_weight: Optional[float] = None,
        stage: Optional[str] = None,
        overtaking_ease: Optional[float] = None,
        is_provisional: bool = False,
        completed_season_rounds: Optional[int] = None,
    ) -> Tuple[float, float]:
        """
        Resolves ML and starting-grid blending weights.
        Prioritizes custom caller weights, then circuit-type specific rules, then config defaults.
        """
        if custom_grid_weight is not None and custom_ml_weight is not None:
            return float(custom_ml_weight), float(custom_grid_weight)
        if custom_grid_weight is not None:
            gw = float(np.clip(float(custom_grid_weight), 0.0, 1.0))
            return 1.0 - gw, gw
        if custom_ml_weight is not None:
            mw = float(np.clip(float(custom_ml_weight), 0.0, 1.0))
            return mw, 1.0 - mw

        base_grid_w = float(self.grid_weight)
        if self.circuit_aware and circuit_type:
            c_key = str(circuit_type).lower().strip()
            if c_key in self.circuit_weights:
                cw = self.circuit_weights[c_key]
                base_grid_w = float(cw.get("grid_weight", self.grid_weight))

        if is_provisional:
            default_disc = float(self.config.get("blending", {}).get("provisional_grid_discount", 0.5))
            discount = resolve_stage_grid_discount(
                stage=stage,
                circuit_type=circuit_type,
                overtaking_ease=overtaking_ease,
                default_discount=default_disc,
            )
            grid_w = base_grid_w * discount
            return 1.0 - grid_w, grid_w

        ot_val = None
        if overtaking_ease is not None:
            try:
                cand = float(overtaking_ease)
                if np.isfinite(cand):
                    ot_val = cand
            except (TypeError, ValueError):
                ot_val = None

        if ot_val is not None:
            ot_delta = (0.50 - ot_val) * 0.15
            grid_w = float(np.clip(base_grid_w + ot_delta, 0.20, 0.55))
        else:
            grid_w = base_grid_w

        # Early-season ramp: lean more on current-weekend grid when < 8 current-season rounds exist.
        if completed_season_rounds is not None and int(completed_season_rounds) < 8:
            early_boost = 0.15 * max(0, 8 - int(completed_season_rounds)) / 8.0
            grid_w = float(np.clip(grid_w + early_boost, 0.20, 0.65))

        return 1.0 - grid_w, grid_w

    def predict_deterministic(
        self,
        target_df: pd.DataFrame,
        imputer: SimpleImputer,
        rf_model: Optional[RandomForestRegressor],
        xgb_model: Optional[xgb.XGBRegressor] = None,
        rf_weight: Optional[float] = None,
        xgb_weight: Optional[float] = None,
        ridge_model: Optional[Any] = None,
        ridge_weight: Optional[float] = None,
        circuit_type: Optional[str] = None,
        grid_weight: Optional[float] = None,
        ml_weight: Optional[float] = None,
        model_mode: Optional[str] = None,
        stage: Optional[str] = None,
        completed_season_rounds: Optional[int] = None,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Calculates deterministic finishing position expectations for each driver.
        Supports RF, XGBoost, Ridge Regression, 2-way Hybrids, and 3-way Multi-Model Ensembles.

        Parameters
        ----------
        target_df : pd.DataFrame
            Target features for upcoming race.
        imputer : SimpleImputer
            Fitted imputer from training pipeline.
        rf_model : RandomForestRegressor
            Fitted Random Forest model.
        xgb_model : XGBRegressor, optional
            Fitted XGBoost model.
        rf_weight : float, optional
            Dynamic or configured Random Forest weight.
        xgb_weight : float, optional
            Dynamic or configured XGBoost weight.
        ridge_model : Pipeline or Ridge, optional
            Fitted Ridge Regression model pipeline.
        ridge_weight : float, optional
            Ridge Regression weight in multi-model ensemble.
        circuit_type : str, optional
            Circuit type ('permanent', 'street', 'temporary') for circuit-aware grid blending.
        grid_weight : float, optional
            Override starting-grid blending weight.
        ml_weight : float, optional
            Override ML blending weight.
        model_mode : str, optional
            Explicit model mode ('rf', 'xgb', 'ridge', 'hybrid', 'ensemble', 'multi').

        Returns
        -------
        tuple of (results_df, blended_deterministic_scores)
        """
        target_df = target_df.copy()
        if "Abbreviation" not in target_df.columns:
            if "Driver" in target_df.columns:
                target_df["Abbreviation"] = target_df["Driver"]
            else:
                raise ValueError("target_df must contain 'Abbreviation' or 'Driver' column.")
        if target_df.empty:
            empty_out = target_df[["Abbreviation"]].copy()
            empty_out["TeamName"] = []
            empty_out["GridPosition"] = []
            empty_out["MLExpectedFinish"] = []
            empty_out["DeterministicRank"] = []
            return empty_out, np.empty(0, dtype=float)

        sel_cfg = self.config.get("model_selection", {})
        mode = str(model_mode or sel_cfg.get("mode", "fixed_ensemble")).lower().strip()

        active_feature_cols = list(feature_cols) if feature_cols is not None else list(self.feature_cols)
        for col in active_feature_cols:
            if col not in target_df.columns:
                target_df[col] = np.nan

        X = target_df[active_feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X_imputed = imputer.transform(X)

        max_grid = float(max(int(self.config.get("expected_grid_size", 22)), len(target_df), 1))
        rf_pred = rf_model.predict(X_imputed) if rf_model is not None else None
        if xgb_model is not None:
            raw_xgb = xgb_model.predict(X_imputed)
            is_ranker = "Ranker" in type(xgb_model).__name__ or str(getattr(xgb_model, "objective", "")).startswith("rank:")
            if is_ranker:
                s_min, s_max = float(np.min(raw_xgb)), float(np.max(raw_xgb))
                if s_max - s_min > 1e-9:
                    xgb_pred = 1.0 + ((s_max - raw_xgb) / (s_max - s_min)) * float(max(len(target_df) - 1, 1))
                else:
                    xgb_pred = np.full(len(target_df), float(max(len(target_df), 1)) / 2.0)
            else:
                xgb_pred = raw_xgb
        else:
            xgb_pred = None
        ridge_pred = (
            np.clip(ridge_model.predict(X_imputed), 1.0, max_grid)
            if ridge_model is not None
            else None
        )

        # Determine ML prediction based on mode and weights
        if mode == "ridge":
            if ridge_pred is None:
                raise ValueError("Requested model mode 'ridge' but ridge_model is None.")
            ml_pred = ridge_pred
        elif mode in ("ensemble", "multi", "multi_model", "auto"):
            stg_rf, stg_xgb, stg_ridge = resolve_stage_ensemble_weights(self.config, stage=stage)
            w_rf = stg_rf if rf_weight is None else float(rf_weight)
            w_xgb = stg_xgb if xgb_weight is None else float(xgb_weight)
            w_ridge = stg_ridge if ridge_weight is None else float(ridge_weight)
            if rf_pred is None:
                w_rf = 0.0
            if xgb_pred is None:
                w_xgb = 0.0
            if ridge_pred is None:
                w_ridge = 0.0
            w_rf = w_rf if np.isfinite(w_rf) and w_rf > 0 else 0.0
            w_xgb = w_xgb if np.isfinite(w_xgb) and w_xgb > 0 else 0.0
            w_ridge = w_ridge if np.isfinite(w_ridge) and w_ridge > 0 else 0.0
            total_w = w_rf + w_xgb + w_ridge
            if total_w <= 0:
                if rf_pred is not None:
                    logger.warning("Ensemble weights sum to 0 or active models missing; falling back to RF prediction.")
                    ml_pred = rf_pred
                else:
                    raise ValueError("No valid models or positive weights available for ensemble prediction.")
            else:
                w_rf, w_xgb, w_ridge = w_rf / total_w, w_xgb / total_w, w_ridge / total_w
                ml_pred = (
                    (w_rf * rf_pred if rf_pred is not None else 0.0)
                    + (w_xgb * xgb_pred if xgb_pred is not None else 0.0)
                    + (w_ridge * ridge_pred if ridge_pred is not None else 0.0)
                )
        elif mode in ("fixed_rf", "rf"):
            if rf_pred is None:
                raise ValueError(f"Requested model mode '{mode}' but rf_model is None.")
            ml_pred = rf_pred
        elif mode in ("fixed_xgb", "xgb"):
            if xgb_pred is None:
                raise ValueError(f"Requested model mode '{mode}' but xgb_model is None.")
            ml_pred = xgb_pred
        elif mode == "hybrid":
            if rf_pred is None or xgb_pred is None:
                missing = "rf_model" if rf_pred is None else "xgb_model"
                raise ValueError(f"Requested model mode 'hybrid' but {missing} is None.")
            w_rf = float(sel_cfg.get("fixed_rf_weight", 0.60)) if rf_weight is None else float(rf_weight)
            w_xgb = float(sel_cfg.get("fixed_xgb_weight", 0.40)) if xgb_weight is None else float(xgb_weight)
            w_rf = w_rf if np.isfinite(w_rf) and w_rf > 0 else 0.0
            w_xgb = w_xgb if np.isfinite(w_xgb) and w_xgb > 0 else 0.0
            total_w = w_rf + w_xgb
            if total_w <= 0:
                raise ValueError("Hybrid model weights must have a finite positive sum.")
            ml_pred = (w_rf / total_w) * rf_pred + (w_xgb / total_w) * xgb_pred
        elif rf_weight is not None and xgb_weight is not None:
            try:
                w_rf = float(rf_weight)
                w_xgb = float(xgb_weight)
                w_ridge = float(ridge_weight) if ridge_weight is not None else 0.0
                if not np.isfinite(w_rf) or w_rf < 0:
                    w_rf = 0.0
                if not np.isfinite(w_xgb) or w_xgb < 0:
                    w_xgb = 0.0
                if not np.isfinite(w_ridge) or w_ridge < 0:
                    w_ridge = 0.0
            except (ValueError, TypeError):
                w_rf, w_xgb, w_ridge = 0.60, 0.40, 0.0

            if rf_pred is None:
                w_rf = 0.0
            if xgb_pred is None:
                w_xgb = 0.0
            if ridge_pred is None:
                w_ridge = 0.0
            total_w = w_rf + w_xgb + w_ridge
            if total_w <= 0:
                if rf_pred is not None:
                    logger.warning("Deterministic weights sum to 0 or models missing; falling back to RF prediction")
                    ml_pred = rf_pred
                else:
                    raise ValueError("No valid models available for deterministic prediction.")
            else:
                w_rf, w_xgb, w_ridge = w_rf / total_w, w_xgb / total_w, w_ridge / total_w
                ml_pred = (
                    (w_rf * rf_pred if rf_pred is not None else 0.0)
                    + (w_xgb * xgb_pred if xgb_pred is not None else 0.0)
                    + (w_ridge * ridge_pred if ridge_pred is not None else 0.0)
                )
        elif mode == "fixed_ensemble":
            w_rf = float(sel_cfg.get("fixed_rf_weight", 0.6)) if rf_pred is not None else 0.0
            w_xgb = float(sel_cfg.get("fixed_xgb_weight", 0.4)) if xgb_pred is not None else 0.0
            w_rf = w_rf if np.isfinite(w_rf) and w_rf > 0 else 0.0
            w_xgb = w_xgb if np.isfinite(w_xgb) and w_xgb > 0 else 0.0
            tot_w = w_rf + w_xgb
            if tot_w > 0:
                ml_pred = ((w_rf / tot_w) * rf_pred if rf_pred is not None else 0.0) + ((w_xgb / tot_w) * xgb_pred if xgb_pred is not None else 0.0)
            elif rf_pred is not None:
                ml_pred = rf_pred
            else:
                raise ValueError("No valid models available for fixed_ensemble prediction.")
        else:
            w_rf = float(self.ens_cfg.get("rf_weight", 1.0)) if rf_pred is not None else 0.0
            w_xgb = float(self.ens_cfg.get("xgb_weight", 0.0)) if xgb_pred is not None else 0.0
            w_rf = w_rf if np.isfinite(w_rf) and w_rf > 0 else 0.0
            w_xgb = w_xgb if np.isfinite(w_xgb) and w_xgb > 0 else 0.0
            tot_w = w_rf + w_xgb
            if tot_w > 0 and w_xgb > 0 and xgb_pred is not None:
                ml_pred = ((w_rf / tot_w) * rf_pred if rf_pred is not None else 0.0) + (w_xgb / tot_w) * xgb_pred
            elif rf_pred is not None:
                ml_pred = rf_pred
            else:
                raise ValueError("No valid models available for deterministic prediction.")

        ml_pred = np.clip(np.asarray(ml_pred, dtype=float), 1.0, max_grid)
        if ml_pred.ndim != 1 or len(ml_pred) != len(target_df) or not np.isfinite(ml_pred).all():
            raise ValueError(
                "Deterministic model prediction must contain one finite score per target driver."
            )

        grid_series = None
        grid_source_kind = "none"
        for col_cand in ["simulation_start_rank", "GridPosition", "provisional_grid_position"]:
            if col_cand in target_df.columns:
                s = pd.to_numeric(target_df[col_cand], errors="coerce")
                s = s.where(np.isfinite(s))
                if s.notna().any():
                    grid_series = s
                    grid_source_kind = "provisional" if col_cand == "provisional_grid_position" else "actual"
                    break

        eff_ot_ease: Optional[float] = None
        if "circuit_overtaking_ease" in target_df.columns and not target_df.empty:
            ot_val = pd.to_numeric(target_df["circuit_overtaking_ease"].iloc[0], errors="coerce")
            if pd.notna(ot_val) and np.isfinite(float(ot_val)):
                eff_ot_ease = float(ot_val)

        # Resolve circuit-type, stage, and overtaking-ease aware blending weights
        eff_ml_w, eff_grid_w = self.resolve_blending_weights(
            circuit_type=circuit_type,
            custom_grid_weight=grid_weight,
            custom_ml_weight=ml_weight,
            stage=stage,
            overtaking_ease=eff_ot_ease,
            is_provisional=(grid_source_kind == "provisional"),
            completed_season_rounds=completed_season_rounds,
        )

        if grid_series is not None and grid_series.notna().any():
            median_pos = float(grid_series.median())
            grid_positions = grid_series.fillna(median_pos).values
            blended = np.clip(eff_ml_w * ml_pred + eff_grid_w * grid_positions, 1.0, max_grid)
        else:
            eff_ml_w, eff_grid_w = 1.0, 0.0
            grid_positions = np.full(len(target_df), np.nan)
            blended = np.clip(ml_pred, 1.0, max_grid)

        logger.info(
            f"Grid blending: {eff_grid_w:.2f} Grid / {eff_ml_w:.2f} ML (source={grid_source_kind})"
        )

        team_col = "TeamName" if "TeamName" in target_df.columns else ("Team" if "Team" in target_df.columns else None)
        if team_col is not None:
            out = target_df[["Abbreviation", team_col]].rename(columns={team_col: "TeamName"}).copy()
        else:
            out = target_df[["Abbreviation"]].copy()
            out["TeamName"] = "Unknown"
        if "GridPosition" in target_df.columns:
            out["GridPosition"] = target_df["GridPosition"]
        elif "provisional_grid_position" in target_df.columns:
            out["GridPosition"] = target_df["provisional_grid_position"]
        else:
            out["GridPosition"] = np.nan

        if "QualifyingPosition" in target_df.columns:
            out["QualifyingPosition"] = target_df["QualifyingPosition"]
        else:
            out["QualifyingPosition"] = np.nan

        out["ML_PredictedScore"] = np.round(ml_pred, 3)
        out["BlendedScore"] = np.round(blended, 3)
        out["DeterministicRank"] = np.argsort(np.argsort(blended)) + 1

        return out, blended

    def calculate_analytical_weekend_score(
        self,
        target_df: pd.DataFrame,
        stage: str = "after_qualifying",
        circuit_type: Optional[str] = None,
    ) -> np.ndarray:
        """Computes analytical weekend score delegating to module function."""
        return calculate_analytical_weekend_score(
            target_df=target_df,
            stage=stage,
            circuit_type=circuit_type or "permanent",
        )


def calculate_analytical_weekend_score(
    target_df: pd.DataFrame,
    stage: str = "after_qualifying",
    circuit_type: str = "permanent",
) -> np.ndarray:
    """
    Computes an analytical weekend physical pace score for each driver
    based strictly on active weekend session telemetry (FP1-FP3, SQ, Sprint, Quali, Grid).

    Parameters
    ----------
    target_df : pd.DataFrame
        DataFrame of target race drivers with weekend features.
    stage : str
        Prediction stage cutoff, including sprint qualifying/race cutoffs.
    circuit_type : str
        Type of circuit ('street', 'permanent', 'temporary').

    Returns
    -------
    np.ndarray
        Continuous pace scores bounded within [1.0, 22.0] matching ML prediction space.
    """
    n = len(target_df)
    if n == 0:
        return np.array([], dtype=float)

    stage_clean = str(stage or "after_qualifying").lower().strip()
    if stage_clean == "after_sprint":
        stage_clean = "after_sprint_race"

    # 1. Base Practice / Long-Run Pace Score
    # Prefer long_run_pace_gap_pct; fallback to practice_gap_pct, best_practice_lap, or session gaps
    lr_gap = (
        pd.to_numeric(target_df["long_run_pace_gap_pct"], errors="coerce")
        if "long_run_pace_gap_pct" in target_df.columns
        else None
    )

    if lr_gap is not None and lr_gap.notna().any():
        lr_rank = lr_gap.rank(method="average", na_option="bottom")
        # In F1, a 0.0% gap is ~P1, 1.0% is ~P5, 2.5% is ~P15
        gap_pos = 1.0 + np.clip(lr_gap.fillna(lr_rank * 0.15), 0.0, 5.0) * 4.0
        base_pace = 0.50 * lr_rank + 0.50 * gap_pos
    else:
        # Fall back to single-lap practice metrics
        prac_gap = None
        for col in ["practice_gap_pct", "fp3_gap_pct", "fp2_gap_pct", "fp1_gap_pct"]:
            if col in target_df.columns:
                s = pd.to_numeric(target_df[col], errors="coerce")
                if s.notna().any():
                    prac_gap = s
                    break

        if prac_gap is not None and prac_gap.notna().any():
            prac_rank = prac_gap.rank(method="average", na_option="bottom")
            gap_pos = 1.0 + np.clip(prac_gap.fillna(prac_rank * 0.15), 0.0, 5.0) * 4.0
            base_pace = 0.50 * prac_rank + 0.50 * gap_pos
        else:
            # Fall back to best practice lap or neutral order
            best_lap = (
                pd.to_numeric(target_df["best_practice_lap"], errors="coerce")
                if "best_practice_lap" in target_df.columns
                else None
            )
            if best_lap is not None and best_lap.notna().any():
                base_pace = best_lap.rank(method="average", na_option="bottom")
            else:
                base_pace = pd.Series(np.linspace(1.0, float(n), n), index=target_df.index)

    # 2. Tyre Degradation Adjustment
    deg_col = None
    for col in ["fp_tyre_deg_slope", "estimated_tyre_deg_rate", "medium_tyre_deg_rate", "soft_tyre_deg_rate"]:
        if col in target_df.columns:
            s = pd.to_numeric(target_df[col], errors="coerce")
            if s.notna().nunique() > 1:
                deg_col = s
                break

    if deg_col is not None and deg_col.notna().any():
        med_deg = deg_col.median()
        deg_delta = deg_col.fillna(med_deg) - med_deg
        # Scale: +/- 0.05 s/lap difference contributes up to +/- 1.0 position
        deg_penalty = np.clip(deg_delta * 15.0, -2.0, 2.0)
        base_pace = base_pace + deg_penalty

    # 3. Sprint Telemetry Adjustment (if available on Sprint weekends)
    sprint_fin = (
        pd.to_numeric(target_df["sprint_finish_pos"], errors="coerce")
        if "sprint_finish_pos" in target_df.columns
        else None
    )
    sprint_delta = (
        pd.to_numeric(target_df["sprint_pos_delta"], errors="coerce")
        if "sprint_pos_delta" in target_df.columns
        else None
    )
    if stage_clean == "after_sprint_qualifying":
        sprint_quali = (
            pd.to_numeric(target_df["sprint_quali_pos"], errors="coerce")
            if "sprint_quali_pos" in target_df.columns
            else None
        )
        if sprint_quali is not None and sprint_quali.notna().any():
            sprint_score = sprint_quali.fillna(base_pace)
            base_pace = 0.75 * base_pace + 0.25 * sprint_score
    elif sprint_fin is not None and sprint_fin.notna().any():
        if stage_clean == "after_sprint_race":
            delta_val = sprint_delta.fillna(0.0) if sprint_delta is not None else 0.0
            sprint_score = sprint_fin.fillna(base_pace) - 0.20 * np.clip(delta_val, -5.0, 5.0)
            base_pace = 0.40 * sprint_score + 0.40 * base_pace + 0.20 * base_pace.rank()

        elif stage_clean in ["after_qualifying", "before_race", "post_race"]:
            # On Sprint weekends, persist live Sprint Race finishing order into base pace
            valid_sprint = sprint_fin.fillna(base_pace)
            base_pace = 0.80 * base_pace + 0.20 * valid_sprint

    # 4. Qualifying / Starting Grid Blending
    # Circuit-aware weights
    c_key = str(circuit_type or "permanent").lower().strip()
    if c_key == "street":
        w_grid, w_pace = 0.50, 0.50
    elif c_key == "temporary":
        w_grid, w_pace = 0.45, 0.55
    else:
        w_grid, w_pace = 0.35, 0.65

    # Look for confirmed grid or qualifying
    grid_series = None
    if stage_clean in ["after_qualifying", "before_race", "post_race"]:
        for col_cand in ["simulation_start_rank", "ActualStartingGrid", "GridPosition", "QualifyingPosition"]:
            if col_cand in target_df.columns:
                s = pd.to_numeric(target_df[col_cand], errors="coerce")
                if s.notna().any():
                    grid_series = s
                    break
    elif stage_clean in ["after_fp1", "after_fp2", "after_fp3"]:
        # If provisional qualifying prediction exists in pre-qualifying stages
        if "provisional_grid_position" in target_df.columns:
            s = pd.to_numeric(target_df["provisional_grid_position"], errors="coerce")
            s = s.where(np.isfinite(s))
            if s.notna().any():
                grid_series = s
                # Pre-qualifying provisional grid uses conservative weight
                w_grid, w_pace = 0.25, 0.75

    if grid_series is not None and grid_series.notna().any():
        med_grid = float(grid_series.median())
        grid_positions = grid_series.fillna(med_grid)
        final_score = w_grid * grid_positions + w_pace * base_pace
    else:
        final_score = base_pace

    # 5. Sanitize and bound
    final_arr = pd.to_numeric(final_score, errors="coerce").to_numpy(dtype=float)
    if final_arr.ndim != 1 or len(final_arr) != n or not np.isfinite(final_arr).all():
        raise ValueError(
            "Analytical weekend score contains missing or non-finite driver scores."
        )

    # Ensure strictly bounded in [1.0, 22.0]
    final_arr = np.clip(final_arr, 1.0, max(22.0, float(n)))
    return final_arr
