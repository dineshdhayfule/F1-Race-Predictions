"""
Qualifying & Pole Position Prediction Module
============================================
Predicts Saturday Qualifying outcomes for pre-qualifying stages using
completed same-season rounds, practice/sprint telemetry, and Monte Carlo simulation.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import median_abs_deviation, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from apexgrid.features.build_features import apply_stage_feature_mask
from apexgrid.features.season_features import build_season_form
from apexgrid.features.teammate_features import compute_rolling_teammate_h2h
from apexgrid.features.track_profile_resolver import TrackProfile, TrackProfileResolver
from apexgrid.features.weekend_features import (
    build_practice_features,
    build_sprint_qualifying_features,
    build_sprint_race_features,
)
from apexgrid.models.train import create_feature_imputer
from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.driver_mapping import normalize_driver_series
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.season_utils import (
    MissingSessionTelemetryError,
    get_active_season,
    load_cross_season_training_context,
)

logger = get_logger("qualifying_pipeline")


def _coerce_numeric_features(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Coerce feature columns to numeric and replace +/-inf with NaN before imputation."""
    return df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


class QualifyingPredictor:
    """Forecasts Saturday qualifying order and pole position probabilities."""

    QUALI_FEATURE_COLS = [
        "circuit_laps", "circuit_length_km", "circuit_turns",
        "circuit_overtaking_ease", "circuit_is_street",
        "practice_gap_pct", "practice_rank", "practice_laps_norm",
        "fp1_gap_pct", "fp2_gap_pct", "fp3_gap_pct",
        "driver_quali_ewma", "driver_finish_ewma", "driver_dnf_rate", "recent_grid",
        "avg_grid", "recent_finish", "avg_finish", "team_finish_ewma", "team_points_rate",
        "team_avg_finish", "sprint_quali_pos", "sprint_finish_pos", "sprint_pos_delta",
        "driver_teammate_h2h_ratio",
    ]

    def __init__(
        self,
        root_dir: Path,
        output_dir: Path,
        tracks_config: Dict[str, Any],
        model_config: Dict[str, Any],
        data_loader: Any,
        feature_engineer: Any,
        model_trainer: Any,
        report_writer: Any,
    ):
        self.root_dir = root_dir
        self.output_dir = output_dir
        self.tracks_config = tracks_config
        self.model_config = model_config
        self.data_loader = data_loader
        self.feature_engineer = feature_engineer
        self.model_trainer = model_trainer
        self.report_writer = report_writer

    def predict(
        self,
        track_key: str,
        year: Optional[int] = None,
        stage: str = "after_sprint_race",
        round_num: Optional[int] = None,
        track_profile: Optional[TrackProfile] = None,
        preloaded_races_df: Optional[pd.DataFrame] = None,
        preloaded_qualis_df: Optional[pd.DataFrame] = None,
        preloaded_sessions_by_round: Optional[Dict[int, Dict[str, pd.DataFrame]]] = None,
        preloaded_train_features: Optional[pd.DataFrame] = None,
        preloaded_train_rounds: Optional[List[int]] = None,
        preloaded_effective_target_round: Optional[int] = None,
        model: str = "ensemble",
        output_dir: Optional[Path] = None,
        data_loader: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Predicts Race Qualifying outcome when qualifying has not yet occurred."""
        eff_output_dir = Path(output_dir) if output_dir is not None else self.output_dir
        eff_data_loader = data_loader if data_loader is not None else self.data_loader
        year = year or get_active_season()
        track_key_clean = (
            resolve_circuit_key(track_key, root_dir=self.root_dir)
            or track_key.lower().strip()
        )
        tracks = self.tracks_config.get("tracks", {})
        default_track_info = {
            "display_name": track_key_clean.replace("_", " ").title(),
            "circuit_type": "permanent",
            "track_length_km": 5.0,
            "straightness": 0.50,
            "speed_bias": 0.50,
            "overtaking_ease": 0.50,
            "historical_data_available": False,
        }
        track_info = tracks.get(track_key_clean, default_track_info)
        from apexgrid.data.calendar_service import CalendarService

        calendar = CalendarService(root_dir=self.root_dir)
        if round_num is not None:
            try:
                target_round = int(round_num)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid championship round: {round_num!r}.") from exc
            event = calendar.get_event_by_round(year, target_round)
            if (
                event is not None
                and event.circuit_key
                and resolve_circuit_key(track_key_clean, root_dir=self.root_dir)
            ):
                requested_key = resolve_circuit_key(track_key_clean, root_dir=self.root_dir)
                if event.circuit_key != requested_key:
                    raise ValueError(
                        f"Round {target_round} in {year} is {event.circuit_key}, not the requested circuit {requested_key}."
                    )
        else:
            event = calendar.get_event_by_circuit(year, track_key_clean)
            target_round = event.round_number if event is not None else None

        if target_round is None or event is None:
            raise MissingSessionTelemetryError(year=year, round_num=None)
        track_profile = TrackProfileResolver.get_profile(
            event.circuit_key
            or (track_profile.track_key if track_profile is not None else track_key_clean),
            root_dir=self.root_dir,
        )
        track_key_clean = track_profile.track_key
        if event.circuit_key:
            track_info = tracks.get(track_key_clean, default_track_info)
        track_name = event.event_name or track_info.get("display_name", track_key_clean.title())

        stage = str(stage or "after_sprint_race").lower().strip()
        if stage == "after_sprint":
            stage = "after_sprint_race"

        if stage == "after_qualifying":
            raise ValueError(
                "Provisional qualifying prediction model cannot be executed for stage 'after_qualifying'. "
                "Stage 'after_qualifying' strictly requires actual observed qualifying results."
            )

        if preloaded_races_df is not None:
            races_df = preloaded_races_df
            qualis_df = preloaded_qualis_df if preloaded_qualis_df is not None else pd.DataFrame()
            sessions_by_round = preloaded_sessions_by_round
            if preloaded_train_rounds is not None:
                train_rounds = list(preloaded_train_rounds)
            elif "Round" in races_df.columns:
                train_rounds = sorted(
                    pd.to_numeric(races_df["Round"], errors="coerce").dropna().astype(int).unique().tolist()
                )
            else:
                train_rounds = [r for r in range(1, target_round)]
            effective_target_round = (
                int(preloaded_effective_target_round)
                if preloaded_effective_target_round is not None
                else (max(train_rounds) + 1 if train_rounds else target_round)
            )
            if not train_rounds:
                raise ValueError(
                    f"Cannot generate qualifying prediction for Round {target_round} ({track_name} {year}): "
                    "No prior historical rounds exist to train qualifying models. "
                    "The qualifying prediction pipeline requires at least 1 completed round."
                )
        else:
            (
                races_df,
                qualis_df,
                sessions_by_round,
                train_rounds,
                effective_target_round,
                used_cross_season,
            ) = load_cross_season_training_context(eff_data_loader, year, target_round)
            if used_cross_season:
                logger.info(
                    "Cross-season fallback active for qualifying %s Round %s: prepended %s rounds.",
                    year,
                    target_round,
                    year - 1,
                )

        if preloaded_train_features is not None:
            train_features = apply_stage_feature_mask(preloaded_train_features.copy(), stage)
            if "Round" in train_features.columns:
                train_features["Round"] = pd.to_numeric(train_features["Round"], errors="coerce")
                train_features = train_features.dropna(subset=["Round"]).copy()
                train_features["Round"] = train_features["Round"].astype(int)
                train_features = train_features[train_features["Round"] < effective_target_round].copy()
            if "Abbreviation" in train_features.columns:
                train_features["Abbreviation"] = normalize_driver_series(train_features["Abbreviation"])
        else:
            sessions_by_round = (
                sessions_by_round
                if sessions_by_round is not None
                else eff_data_loader.load_all_practice_sessions(year, train_rounds)
            )
            train_features = self.feature_engineer.build_training_dataset(
                races_df=races_df,
                qualis_df=qualis_df,
                practice_sessions_by_round=sessions_by_round,
                train_rounds=train_rounds,
                stage=stage,
            )
        for col in self.QUALI_FEATURE_COLS:
            if col not in train_features.columns:
                train_features[col] = np.nan

        quali_target_map = {}
        if qualis_df is not None and not qualis_df.empty and "Round" in qualis_df.columns and "Abbreviation" in qualis_df.columns:
            q_norm = qualis_df.copy()
            q_norm["Round"] = pd.to_numeric(q_norm["Round"], errors="coerce")
            q_norm = q_norm.dropna(subset=["Round"]).copy()
            q_norm["Abbreviation"] = normalize_driver_series(q_norm["Abbreviation"])
            pos_col = "Position" if "Position" in q_norm.columns else "QualifyingPosition"
            if pos_col in q_norm.columns:
                for _, row in q_norm.iterrows():
                    qp = pd.to_numeric(row.get(pos_col), errors="coerce")
                    if pd.notna(qp) and np.isfinite(float(qp)) and float(qp) > 0:
                        quali_target_map[(int(row["Round"]), row["Abbreviation"])] = float(qp)

        train_rounds_num = pd.to_numeric(train_features["Round"], errors="coerce")
        train_features["TargetQualifyingPosition"] = [
            quali_target_map.get((int(r_val), drv), np.nan) if pd.notna(r_val) else np.nan
            for r_val, drv in zip(train_rounds_num, train_features["Abbreviation"])
        ]
        train_features = train_features.dropna(subset=["TargetQualifyingPosition"]).copy()
        if train_features.empty:
            raise ValueError(
                f"Cannot train qualifying prediction for {track_name} {year}: "
                "prior rounds contain no actual qualifying-position targets."
            )

        weekend_sessions = eff_data_loader.load_weekend_sessions(
            track_key=track_key_clean,
            year=year,
            stage=stage,
            round_num=target_round,
            historical_rounds=tracks,
        )
        weekend_sessions = weekend_sessions or {}

        from apexgrid.data.roster_resolver import RosterResolver
        obs_dfs = list(weekend_sessions.values()) if weekend_sessions else []
        if races_df is not None and not races_df.empty and "Round" in races_df.columns:
            latest_r = pd.to_numeric(races_df["Round"], errors="coerce").max()
            if pd.notna(latest_r):
                obs_dfs.append(races_df[races_df["Round"] == latest_r])
        expected_grid_size = RosterResolver.get_expected_grid_size(year, target_round, observed_dfs=obs_dfs)
        roster_resolver = RosterResolver(self.root_dir)
        roster_df = roster_resolver.resolve_roster(
            year=year,
            round_num=target_round,
            track_id=track_key_clean,
            stage=stage,
            weekend_sessions=weekend_sessions,
            season_races_df=races_df,
            season_qualis_df=qualis_df,
            expected_grid_size=expected_grid_size,
        )
        drivers = roster_df["Abbreviation"].tolist()
        team_map = roster_df.set_index("Abbreviation")["TeamName"].to_dict()
        driver_teams_df = roster_df[["Abbreviation", "TeamName"]].copy()

        p_feats = build_practice_features(weekend_sessions, drivers)
        sq_feats = build_sprint_qualifying_features(weekend_sessions.get("sprint_qualifying"), drivers)
        sr_feats = build_sprint_race_features(weekend_sessions.get("sprint_race"), drivers)
        if races_df is None or races_df.empty:
            raise MissingSessionTelemetryError(year=year, round_num=target_round)

        dform, tform = build_season_form(
            effective_target_round, races_df, qualis_df, alpha=self.feature_engineer.ewma_alpha
        )
        races_round_num = pd.to_numeric(races_df["Round"], errors="coerce") if "Round" in races_df.columns else pd.Series(dtype=float)
        tm_h2h = compute_rolling_teammate_h2h(
            races_df[races_round_num < effective_target_round] if "Round" in races_df.columns else races_df,
            driver_teams_df,
        )

        target_rows = []
        for drv in drivers:
            team = team_map.get(drv, "Unknown")
            pf = p_feats[p_feats["Abbreviation"] == drv].iloc[0].to_dict() if not p_feats[p_feats["Abbreviation"] == drv].empty else {}
            sqf = sq_feats[sq_feats["Abbreviation"] == drv].iloc[0].to_dict() if not sq_feats[sq_feats["Abbreviation"] == drv].empty else {}
            srf = sr_feats[sr_feats["Abbreviation"] == drv].iloc[0].to_dict() if not sr_feats[sr_feats["Abbreviation"] == drv].empty else {}
            dfv = dform.get(drv, {})
            tfv = tform.get(team, {})

            target_rows.append({
                "Abbreviation": drv,
                "TeamName": team,
                "circuit_laps": float(track_profile.laps),
                "circuit_length_km": float(track_profile.track_length_km),
                "circuit_turns": float(track_profile.turns),
                "circuit_overtaking_ease": float(track_profile.overtaking_ease),
                "circuit_is_street": float(track_profile.circuit_type in {"street", "temporary"}),
                "practice_gap_pct": pf.get("practice_gap_pct", np.nan),
                "practice_rank": pf.get("practice_rank", np.nan),
                "practice_laps_norm": pf.get("practice_laps_norm", 0.0),
                "fp1_gap_pct": pf.get("fp1_gap_pct", np.nan),
                "fp2_gap_pct": pf.get("fp2_gap_pct", np.nan),
                "fp3_gap_pct": pf.get("fp3_gap_pct", np.nan),
                "driver_quali_ewma": dfv.get("driver_quali_ewma", 12.0),
                "driver_finish_ewma": dfv.get("driver_finish_ewma", 12.0),
                "driver_dnf_rate": dfv.get("driver_dnf_rate", 0.0),
                "recent_grid": dfv.get("recent_grid", 12.0),
                "avg_grid": dfv.get("avg_grid", 12.0),
                "recent_finish": dfv.get("recent_finish", 12.0),
                "avg_finish": dfv.get("avg_finish", 12.0),
                "team_finish_ewma": tfv.get("team_finish_ewma", 12.0),
                "team_points_rate": tfv.get("team_points_rate", 0.0),
                "team_avg_finish": tfv.get("team_avg_finish", 12.0),
                "sprint_quali_pos": sqf.get("sprint_quali_pos", np.nan),
                "sprint_finish_pos": srf.get("sprint_finish_pos", np.nan),
                "sprint_pos_delta": srf.get("sprint_pos_delta", np.nan),
                "driver_teammate_h2h_ratio": tm_h2h.get(drv, 0.50),
            })

        target_df = apply_stage_feature_mask(pd.DataFrame(target_rows), stage)
        for col in self.QUALI_FEATURE_COLS:
            if col not in target_df.columns:
                target_df[col] = np.nan
        if target_df.empty:
            raise ValueError(
                f"Cannot generate provisional qualifying prediction for {track_name} {year} "
                f"(Round {target_round}): no target roster rows were resolved."
            )

        min_train_rounds = int(self.model_config.get("validation", {}).get("min_train_rounds", 3))
        sorted_train_rounds = sorted(train_rounds)
        val_rounds = [
            r for r in sorted_train_rounds
            if sum(1 for pr in sorted_train_rounds if pr < r) >= min_train_rounds
        ]
        rf_res, xgb_res, ridge_res, actuals, oof_teams = [], [], [], [], []
        valid_folds = 0

        models_cfg = self.model_config.get("models", {})
        rf_cfg = models_cfg.get("random_forest", {})
        xgb_cfg = models_cfg.get("xgboost", {})
        seed = int(self.model_config.get("random_seed", 42))

        for r in val_rounds:
            tr = train_features[train_features["Round"] < r]
            te = train_features[train_features["Round"] == r]
            if tr.empty or te.empty:
                missing_part = "training" if tr.empty else "validation"
                logger.warning(
                    f"Skipping chronological qualifying validation for Round {r}: "
                    f"{missing_part} fold is empty."
                )
                continue
            valid_folds += 1
            imp = create_feature_imputer(strategy="median")
            X_tr = imp.fit_transform(_coerce_numeric_features(tr, self.QUALI_FEATURE_COLS))
            X_te = imp.transform(_coerce_numeric_features(te, self.QUALI_FEATURE_COLS))
            y_tr = tr["TargetQualifyingPosition"].values
            y_te = te["TargetQualifyingPosition"].values

            rf = RandomForestRegressor(
                n_estimators=int(rf_cfg.get("n_estimators", 500)),
                max_depth=rf_cfg.get("max_depth", 8),
                min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
                random_state=seed,
                n_jobs=int(rf_cfg.get("n_jobs", -1)),
            )
            rf.fit(X_tr, y_tr)
            p_rf = rf.predict(X_te)

            model_xgb = xgb.XGBRegressor(
                n_estimators=int(xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 250))),
                max_depth=int(xgb_cfg.get("max_depth", 3)),
                learning_rate=float(xgb_cfg.get("learning_rate", 0.015)),
                subsample=float(xgb_cfg.get("subsample", 0.8)),
                colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
                min_child_weight=int(xgb_cfg.get("min_child_weight", 2)),
                reg_alpha=float(xgb_cfg.get("reg_alpha", 1.0)),
                reg_lambda=float(xgb_cfg.get("reg_lambda", 2.0)),
                random_state=seed,
                objective=xgb_cfg.get("objective", "reg:squarederror"),
            )
            model_xgb.fit(X_tr, y_tr)
            p_xgb = model_xgb.predict(X_te)

            ridge_fold = self.model_trainer.fit_ridge(X_tr, y_tr)
            p_ridge = np.clip(ridge_fold.predict(X_te), 1.0, float(max(expected_grid_size, len(te), 1)))

            rf_res.extend(p_rf)
            xgb_res.extend(p_xgb)
            ridge_res.extend(p_ridge)
            actuals.extend(y_te)
            if "TeamName" in te.columns:
                oof_teams.extend(te["TeamName"].fillna("").astype(str).tolist())
            else:
                oof_teams.extend([""] * len(te))

        promoted = self.model_config.get("model_selection", {}).get("promoted_ensemble", {})
        p_rf = float(promoted.get("rf_weight", 0.40))
        p_xgb = float(promoted.get("xgb_weight", 0.30))
        p_ridge = float(promoted.get("ridge_weight", 0.30))
        p_tot = p_rf + p_xgb + p_ridge
        if p_tot > 0:
            p_rf, p_xgb, p_ridge = p_rf / p_tot, p_xgb / p_tot, p_ridge / p_tot
        else:
            p_rf, p_xgb, p_ridge = 0.40, 0.30, 0.30
        default_ens_label = (
            f"Validated Multi-Model Qualifying Ensemble ({p_rf * 100:.0f}% RF / {p_xgb * 100:.0f}% XGB / {p_ridge * 100:.0f}% Ridge)"
        )

        mode_clean = str(model or "ensemble").lower().strip()
        if mode_clean == "rf":
            w_rf, w_xgb, w_ridge = 1.0, 0.0, 0.0
            selected_model_name = "100% RF"
        elif mode_clean == "xgb":
            w_rf, w_xgb, w_ridge = 0.0, 1.0, 0.0
            selected_model_name = "100% XGB"
        elif mode_clean == "ridge":
            w_rf, w_xgb, w_ridge = 0.0, 0.0, 1.0
            selected_model_name = "100% Ridge"
        else:
            w_rf, w_xgb, w_ridge = p_rf, p_xgb, p_ridge
            selected_model_name = default_ens_label

        team_residuals: Dict[str, np.ndarray] = {}
        if valid_folds > 0 and len(actuals) > 0:
            actuals_arr = np.array(actuals)
            rf_arr = np.array(rf_res)
            xgb_arr = np.array(xgb_res)
            ridge_arr = np.array(ridge_res)
            if mode_clean == "auto":
                candidates = [
                    (default_ens_label, p_rf, p_xgb, p_ridge),
                    ("100% RF", 1.0, 0.0, 0.0),
                    ("100% XGB", 0.0, 1.0, 0.0),
                    ("100% Ridge", 0.0, 0.0, 1.0),
                    ("60% RF / 40% XGB", 0.60, 0.40, 0.0),
                ]
                best_cand = min(
                    candidates,
                    key=lambda c: float(mean_absolute_error(actuals_arr, c[1] * rf_arr + c[2] * xgb_arr + c[3] * ridge_arr)),
                )
                selected_model_name, w_rf, w_xgb, w_ridge = best_cand

            ens_arr = w_rf * rf_arr + w_xgb * xgb_arr + w_ridge * ridge_arr
            mae = float(mean_absolute_error(actuals_arr, ens_arr))
            residuals = actuals_arr - ens_arr
            for team_name, res_val in zip(oof_teams, residuals):
                if team_name:
                    team_residuals.setdefault(team_name, []).append(float(res_val))
            team_residuals = {t: np.asarray(vals, dtype=float) for t, vals in team_residuals.items()}
            sigma = max(1.5, float(median_abs_deviation(residuals) * 1.4826))
            corr, _ = spearmanr(actuals_arr, ens_arr)
            if not np.isfinite(corr):
                corr = None
                spearman_status = "UNAVAILABLE"
            else:
                corr = float(corr)
                spearman_status = "AVAILABLE"
            calibration_source = "walk_forward_oof"
        else:
            fallback_sigma = float(self.model_config.get("monte_carlo", {}).get("fallback_sigma", 2.85))
            sigma = fallback_sigma
            mae = None
            corr = None
            spearman_status = "UNAVAILABLE"
            calibration_source = "prior_fallback"
            logger.info(
                f"Early-season qualifying calibration (Round {target_round}): Walk-forward validation unavailable "
                f"({len(train_rounds)} rounds < 4). Using prior fallback_sigma={sigma:.2f} with empty team_residuals."
            )

        imp_full = create_feature_imputer(strategy="median")
        X_tr_full = imp_full.fit_transform(_coerce_numeric_features(train_features, self.QUALI_FEATURE_COLS))
        y_tr_full = train_features["TargetQualifyingPosition"].values
        X_tgt = imp_full.transform(_coerce_numeric_features(target_df, self.QUALI_FEATURE_COLS))

        rf_final = RandomForestRegressor(
            n_estimators=int(rf_cfg.get("n_estimators", 500)),
            max_depth=rf_cfg.get("max_depth", 8),
            min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
            random_state=seed,
            n_jobs=int(rf_cfg.get("n_jobs", -1)),
        )
        rf_final.fit(X_tr_full, y_tr_full)
        p_rf_final = rf_final.predict(X_tgt)

        xgb_final = xgb.XGBRegressor(
            n_estimators=int(xgb_cfg.get("final_n_estimators", xgb_cfg.get("n_estimators", 250))),
            max_depth=int(xgb_cfg.get("max_depth", 3)),
            learning_rate=float(xgb_cfg.get("learning_rate", 0.015)),
            subsample=float(xgb_cfg.get("subsample", 0.8)),
            colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.8)),
            min_child_weight=int(xgb_cfg.get("min_child_weight", 2)),
            reg_alpha=float(xgb_cfg.get("reg_alpha", 1.0)),
            reg_lambda=float(xgb_cfg.get("reg_lambda", 2.0)),
            random_state=seed,
            objective=xgb_cfg.get("objective", "reg:squarederror"),
        )
        xgb_final.fit(X_tr_full, y_tr_full)
        p_xgb_final = xgb_final.predict(X_tgt)

        max_q_pos = float(max(expected_grid_size, len(target_df), 1))
        ridge_final = self.model_trainer.fit_ridge(X_tr_full, y_tr_full)
        p_ridge_final = np.clip(ridge_final.predict(X_tgt), 1.0, max_q_pos)

        scores = np.clip(w_rf * p_rf_final + w_xgb * p_xgb_final + w_ridge * p_ridge_final, 1.0, max_q_pos)
        logger.info(
            f"Qualifying model '{selected_model_name}' weights: "
            f"{w_rf*100:.0f}% RF / {w_xgb*100:.0f}% XGB / {w_ridge*100:.0f}% Ridge"
        )

        rng = np.random.default_rng(seed)
        n_sims = int(self.model_config.get("monte_carlo", {}).get("default_simulations", 10000))
        n_drivers = len(target_df)
        sigma_safe = float(sigma)
        if not np.isfinite(sigma_safe):
            sigma_safe = float(self.model_config.get("monte_carlo", {}).get("fallback_sigma", 2.85))
        sigma_safe = max(1.5, sigma_safe)
        sigma = sigma_safe
        sim_scores = scores[None, :] + rng.normal(0.0, sigma_safe, size=(n_sims, n_drivers))
        sim_ranks = np.argsort(np.argsort(sim_scores, axis=1), axis=1) + 1

        target_df = target_df.reset_index(drop=True)
        res_rows = []
        for idx, row in target_df.iterrows():
            ranks = sim_ranks[:, idx]
            res_rows.append({
                "Abbreviation": row["Abbreviation"],
                "TeamName": row["TeamName"],
                "ExpectedQualifyingPosition": round(float(ranks.mean()), 2),
                "MedianPosition": int(np.median(ranks)),
                "PoleProbability": round(float(np.mean(ranks == 1) * 100), 1),
                "Top3Probability": round(float(np.mean(ranks <= 3) * 100), 1),
                "Top5Probability": round(float(np.mean(ranks <= 5) * 100), 1),
                "P5": int(np.percentile(ranks, 5)),
                "P95": int(np.percentile(ranks, 95)),
                "DeterministicScore": round(float(scores[idx]), 2),
            })

        res_df = pd.DataFrame(res_rows).sort_values("ExpectedQualifyingPosition").reset_index(drop=True)
        res_df["PredictedPosition"] = np.arange(1, len(res_df) + 1)

        track_output_dir = eff_output_dir / track_key_clean
        track_output_dir.mkdir(parents=True, exist_ok=True)

        pred_csv = track_output_dir / f"{track_key_clean}_{year}_qualifying_predictions.csv"
        res_df.to_csv(pred_csv, index=False)
        logger.info(f"Saved qualifying predictions to: {pred_csv}")

        top3_report = track_output_dir / f"{track_key_clean}_{year}_qualifying_top3_report.md"
        self.report_writer.write_qualifying_top3_report(
            report_path=top3_report,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            res_df=res_df,
            mae=mae,
            sigma=sigma,
            spearman=corr,
            n_simulations=n_sims,
            selected_model_name=selected_model_name,
        )
        logger.info(f"Saved Top 3 qualifying report to: {top3_report}")

        return {
            "track_key": track_key_clean,
            "track_name": track_name,
            "year": year,
            "stage": stage,
            "target_round": target_round,
            "selected_model": selected_model_name,
            "selected_mae": mae,
            "spearman": corr,
            "spearman_status": spearman_status,
            "calibrated_sigma": sigma,
            "calibration_source": calibration_source,
            "team_residuals": team_residuals,
            "predictions": res_df,
            "top3": res_df.iloc[:3].copy(),
            "output_dir": str(track_output_dir),
        }
