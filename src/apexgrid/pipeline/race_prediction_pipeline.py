"""
Master Race Prediction Pipeline Orchestrator
============================================
Coordinates data loading, leakage validation, feature engineering, model training,
walk-forward cross-validation, and Monte Carlo simulation for any F1 Grand Prix.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_validator import DataValidator
from apexgrid.features.build_features import (
    PRE_QUALI_STAGES,
    WEEKEND_ONLY_FEATURES,
    FeatureEngineer,
    get_effective_feature_columns,
    validate_stage_feature_contract,
)
from apexgrid.features.grid_features import (
    GridProvenance,
    StartingGridStatus,
    normalize_starting_grid_status,
)
from apexgrid.features.track_profile_resolver import TrackProfileResolver
from apexgrid.models.dnf_hazard import DNFHazardModel
from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.models.predict import Predictor, resolve_stage_ensemble_weights
from apexgrid.models.train import ModelTrainer
from apexgrid.pipeline.contracts import CapabilitiesSpec, RunExecutionSpec
from apexgrid.pipeline.post_race_evaluator import PostRaceEvaluator
from apexgrid.pipeline.qualifying_pipeline import QualifyingPredictor
from apexgrid.pipeline.report_writer import PredictionReportWriter
from apexgrid.services.storage import (
    ArtifactStore,
    CacheBackend,
    DiskCacheBackend,
    LocalArtifactStore,
)
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import (
    get_feature_cache_dir,
    get_runtime_root,
    get_walk_forward_cache_dir,
    resolve_config_file,
)
from apexgrid.utils.season_utils import (
    MissingSessionTelemetryError,
    get_active_season,
    load_cross_season_training_context,
)

logger = get_logger("pipeline")


class RacePredictionPipeline:
    """Config-driven, multi-track race prediction pipeline."""

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        artifact_store: Optional[ArtifactStore] = None,
        cache_backend: Optional[CacheBackend] = None,
        data_loader: Optional[DataLoader] = None,
        feature_cache_backend: Optional[CacheBackend] = None,
    ):
        self.root_dir = Path(root_dir) if root_dir is not None else get_runtime_root()

        # Load configurations
        with open(resolve_config_file("tracks.json", root_dir), "r", encoding="utf-8") as f:
            self.tracks_config = json.load(f)

        with open(resolve_config_file("model_config.json", root_dir), "r", encoding="utf-8") as f:
            self.model_config = json.load(f)

        with open(resolve_config_file("settings.json", root_dir), "r", encoding="utf-8") as f:
            self.settings = json.load(f)

        paths_cfg = self.settings.get("paths", {})
        raw_path = Path(paths_cfg.get("raw_data_dir") or paths_cfg.get("data_raw") or "data/raw").expanduser()
        out_path = Path(paths_cfg.get("outputs_dir") or paths_cfg.get("outputs") or "outputs").expanduser()
        self.data_dir = raw_path if raw_path.is_absolute() else (self.root_dir / raw_path)
        self.output_dir = out_path if out_path.is_absolute() else (self.root_dir / out_path)
        self.artifact_store: ArtifactStore = artifact_store or LocalArtifactStore(self.output_dir)
        self.cache_backend: CacheBackend = cache_backend or DiskCacheBackend(
            get_walk_forward_cache_dir(self.root_dir)
        )
        self.feature_cache_backend: CacheBackend = feature_cache_backend or DiskCacheBackend(
            get_feature_cache_dir(self.root_dir)
        )

        self.data_loader = data_loader or DataLoader(root_dir=self.root_dir)
        self.data_validator = DataValidator()
        self.feature_engineer = FeatureEngineer(
            ewma_alpha=self.model_config.get(
                "ewma_alpha",
                self.model_config.get("feature_engineering", {}).get("ewma_alpha", 0.3),
            ),
            capabilities=self.model_config.get("capabilities", {}),
            root_dir=self.root_dir,
        )
        self.model_trainer = ModelTrainer(self.model_config)
        self.model_evaluator = ModelEvaluator(self.model_config, root_dir=self.root_dir)
        self.predictor = Predictor(self.model_config)
        self.simulator = MonteCarloSimulator(self.model_config, root_dir=self.root_dir)
        self.report_writer = PredictionReportWriter(self.model_config)
        self.post_race_evaluator = PostRaceEvaluator()
        self.qualifying_predictor = QualifyingPredictor(
            root_dir=self.root_dir,
            output_dir=self.output_dir,
            tracks_config=self.tracks_config,
            model_config=self.model_config,
            data_loader=self.data_loader,
            feature_engineer=self.feature_engineer,
            model_trainer=self.model_trainer,
            report_writer=self.report_writer,
        )

    def run_spec(
        self,
        spec: RunExecutionSpec,
        round_num: Optional[int] = None,
        weekend_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute the race prediction pipeline from an immutable RunExecutionSpec contract."""
        rf_w = spec.custom_weights[0] if spec.custom_weights else None
        xgb_w = spec.custom_weights[1] if spec.custom_weights else None
        caps = {
            "race_pace_intelligence": spec.capabilities.race_pace_intelligence,
            "tire_degradation_modeling": spec.capabilities.tire_degradation_modeling,
            "pit_strategy_simulator": spec.capabilities.pit_strategy_simulator,
            "race_control_model": spec.capabilities.race_control_model,
            "weather_aware_prediction": spec.capabilities.weather_aware_prediction,
        }
        return self.run(
            track_key=spec.track_key,
            year=spec.year,
            stage=spec.stage,
            model=spec.model_choice,
            rf_weight=rf_w,
            xgb_weight=xgb_w,
            capabilities=caps,
            n_simulations=spec.n_simulations,
            round_num=round_num,
            weekend_only=spec.weekend_only,
            weekend_weight=weekend_weight,
        )

    def run(
        self,
        track_key: Optional[str] = None,
        year: Optional[int] = None,
        stage: str = "after_qualifying",
        model: Optional[str] = "ensemble",
        rf_weight: Optional[float] = None,
        xgb_weight: Optional[float] = None,
        capabilities: Optional[Dict[str, bool]] = None,
        n_simulations: Optional[int] = None,
        round_num: Optional[int] = None,
        track_id: Optional[str] = None,
        weekend_only: bool = False,
        weekend_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes end-to-end race prediction for the specified track.

        Parameters
        ----------
        track_key : str, optional
            Identifier in tracks.json (e.g. 'sepang', 'baku', 'monza').
        year : int
            Championship season year.
        stage : str
            Prediction stage cutoff ('pre_fp1', 'after_fp1', 'after_fp2', 'after_fp3', 'after_qualifying').
        model : str, optional
            Prediction model ('rf', 'xgb', 'ridge', 'hybrid', 'ensemble', 'multi', 'auto', 'weekend_only'). Default is 'ensemble'.
        rf_weight : float, optional
            Custom Random Forest weight (0-1.0 or 0-100%). Must be supplied with xgb_weight.
        xgb_weight : float, optional
            Custom XGBoost weight (0-1.0 or 0-100%). Must be supplied with rf_weight.

        Returns
        -------
        dict containing prediction results, evaluation metrics, and simulation stats.
        """
        ctx = self._resolve_run_context(
            track_key=track_key,
            year=year,
            stage=stage,
            model=model,
            rf_weight=rf_weight,
            xgb_weight=xgb_weight,
            capabilities=capabilities,
            round_num=round_num,
            track_id=track_id,
            weekend_only=weekend_only,
        )
        data_ctx = self._load_and_build_features(ctx)
        model_ctx = self._fit_and_evaluate_models(ctx, data_ctx, weekend_weight=weekend_weight)
        return self._run_simulation_and_exports(ctx, data_ctx, model_ctx, n_simulations=n_simulations)

    def _resolve_run_context(
        self,
        track_key: Optional[str],
        year: Optional[int],
        stage: str,
        model: Optional[str],
        rf_weight: Optional[float],
        xgb_weight: Optional[float],
        capabilities: Optional[Dict[str, bool]],
        round_num: Optional[int],
        track_id: Optional[str],
        weekend_only: bool,
    ) -> Dict[str, Any]:
        """Validate run arguments, resolve circuit/round metadata, and configure simulator flags."""
        t_key = track_key or track_id
        if not t_key:
            raise ValueError("A track identifier ('track_key' or 'track_id') must be provided.")
        track_key = str(t_key).lower().strip()
        valid_models = {"rf", "xgb", "ridge", "hybrid", "ensemble", "multi", "auto", "weekend_only"}
        model_choice = (model or "ensemble").lower().strip()
        if weekend_only or model_choice == "weekend_only":
            weekend_only = True
            model_choice = "weekend_only"
        elif model_choice not in valid_models:
            raise ValueError(
                f"Invalid model '{model}'. Supported models are: 'rf' (Random Forest only), "
                f"'xgb' (XGBoost only), 'ridge' (Ridge Regression only), 'hybrid' (60% RF / 40% XGBoost ensemble), 'ensemble' or 'multi' (Validated Multi-Model), 'auto' (Walk-Forward Winner), 'weekend_only' (Active Weekend Telemetry)."
            )

        custom_weights = None
        if rf_weight is not None or xgb_weight is not None:
            if rf_weight is None or xgb_weight is None:
                raise ValueError("Both rf_weight and xgb_weight must be supplied together for custom weights.")
            try:
                rf_w = float(rf_weight)
                xgb_w = float(xgb_weight)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid weight values: rf_weight={rf_weight}, xgb_weight={xgb_weight}. Both must be numeric.")
            if rf_w > 1.0 or xgb_w > 1.0:
                rf_w = rf_w / 100.0
                xgb_w = xgb_w / 100.0
            if not (0.0 <= rf_w <= 1.0 and 0.0 <= xgb_w <= 1.0):
                raise ValueError(f"Weights must each be between 0 and 1.0 (or 0 and 100%). Got rf_weight={rf_weight}, xgb_weight={xgb_weight}.")
            if abs((rf_w + xgb_w) - 1.0) > 1e-4:
                raise ValueError(f"Weight sum must equal 1.0 (or 100%). Got {rf_w + xgb_w:.4f}.")
            if model_choice in {"rf", "xgb", "ridge", "ensemble", "multi", "auto", "weekend_only"}:
                raise ValueError(f"Custom weights cannot be used with '{model_choice}' model. Custom weights require hybrid model.")
            model_choice = "hybrid"
            custom_weights = (rf_w, xgb_w)

        active_caps = dict(self.model_config.get("capabilities", {}))
        if capabilities:
            active_caps.update(capabilities)
        capabilities_spec = CapabilitiesSpec.from_mapping(active_caps)

        year = year or get_active_season()
        canon_key = resolve_circuit_key(track_key, root_dir=self.root_dir)
        if canon_key:
            track_key = canon_key

        tracks = self.tracks_config.get("tracks", {})
        from apexgrid.data.calendar_service import CalendarService

        calendar = CalendarService(root_dir=self.root_dir)
        if round_num is not None:
            try:
                target_round = int(round_num)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid championship round: {round_num!r}.") from exc
            event = calendar.get_event_by_round(year, target_round)
            if event is not None:
                event_key = event.circuit_key
                if event_key and canon_key and event_key != canon_key:
                    raise ValueError(
                        f"Round {target_round} in {year} is {event_key}, not the requested circuit {canon_key}."
                    )
        else:
            event = calendar.get_event_by_circuit(year, track_key)
            target_round = event.round_number if event is not None else None

        if target_round is None or event is None:
            raise MissingSessionTelemetryError(year=year, round_num=None)

        if event.circuit_key:
            track_key = event.circuit_key
        track_profile = TrackProfileResolver.get_profile(
            track_key,
            root_dir=self.root_dir,
            allow_online=True,
            year=year,
        )
        track_key = track_profile.track_key
        track_info = {
            **tracks.get(track_key, {}),
            "display_name": track_profile.display_name,
            "circuit_type": track_profile.circuit_type,
            "laps": track_profile.laps,
            "track_length_km": track_profile.track_length_km,
            "turns": track_profile.turns,
            "overtaking_ease": track_profile.overtaking_ease,
        }
        track_name = event.event_name or track_profile.display_name
        penalties = {}
        stage = str(stage or "after_qualifying").lower().strip()
        if stage == "after_sprint":
            stage = "after_sprint_race"

        logger.info("=" * 80)
        logger.info(f"STARTING PREDICTION PIPELINE: {track_name.upper()} {year} (ROUND {target_round})")
        logger.info(f"STAGE: {stage}")
        logger.info("=" * 80)

        return {
            "track_key": track_key,
            "year": year,
            "stage": stage,
            "model_choice": model_choice,
            "custom_weights": custom_weights,
            "weekend_only": weekend_only,
            "tracks": tracks,
            "track_info": track_info,
            "track_profile": track_profile,
            "track_name": track_name,
            "target_round": target_round,
            "event": event,
            "penalties": penalties,
            "capabilities": capabilities_spec,
        }

    def _load_and_build_features(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Load historical/weekend sessions, resolve starting grid, and construct validated features."""
        track_key = ctx["track_key"]
        year = ctx["year"]
        stage = ctx["stage"]
        weekend_only = ctx["weekend_only"]
        tracks = ctx["tracks"]
        track_name = ctx["track_name"]
        target_round = ctx["target_round"]
        penalties = ctx["penalties"]

        if not weekend_only:
            (
                races_df,
                season_qualis_df,
                sessions_by_round,
                train_rounds,
                effective_target_round,
                used_cross_season,
            ) = load_cross_season_training_context(self.data_loader, year, target_round)
            if used_cross_season:
                logger.info(
                    "Cross-season fallback active for %s Round %s: prepended %s prior-season rounds for training/calibration.",
                    year,
                    target_round,
                    year - 1,
                )
        else:
            train_rounds = []
            races_df = pd.DataFrame()
            season_qualis_df = pd.DataFrame()
            sessions_by_round = {}
            effective_target_round = target_round
            logger.info("Weekend-Only mode active: bypassing historical season-long training rounds.")
            if year < 2018:
                logger.info(
                    "Pre-2018 races lack practice lap telemetry. Predictions in weekend-only mode "
                    "rely strictly on starting grid / historical baseline signals."
                )

        weekend_sessions = self.data_loader.load_weekend_sessions(
            track_key=track_key,
            year=year,
            stage=stage,
            round_num=target_round,
            historical_rounds=tracks
        )

        target_quali_df = None
        is_provisional_quali = False
        provisional_quali_meta = None
        training_features = None
        if stage in ["after_qualifying", "before_race", "post_race"]:
            target_quali_df = self.data_loader.load_target_qualifying(track_key, year, round_num=target_round, historical_tracks=tracks)

        from apexgrid.data.roster_resolver import RosterResolver
        obs_dfs = [target_quali_df] + (list(weekend_sessions.values()) if weekend_sessions else [])
        if races_df is not None and not races_df.empty and "Round" in races_df.columns:
            latest_r = pd.to_numeric(races_df["Round"], errors="coerce").max()
            if pd.notna(latest_r):
                obs_dfs.append(races_df[races_df["Round"] == latest_r])
        expected_grid_size = RosterResolver.get_expected_grid_size(year, target_round, observed_dfs=obs_dfs)

        starting_grid_df, grid_meta = self.data_loader.load_starting_grid(
            track_id=track_key,
            year=year,
            round_num=target_round,
            stage=stage,
            quali_df=target_quali_df,
            penalties=penalties,
            expected_grid_size=expected_grid_size,
        )

        prov = str(grid_meta.get("provenance", "")).lower()
        verified_grid_provenances = {
            GridProvenance.FIA_OFFICIAL.value,
            GridProvenance.F1_WEBSITE.value,
            "f1_website_grid",
            GridProvenance.OPENF1_API.value,
            GridProvenance.ALGORITHMIC_FALLBACK.value,
            GridProvenance.HISTORICAL_RACE_RESULTS.value,
        }
        historical_grid_complete = (
            stage == "post_race"
            or (
                year < get_active_season()
                and grid_meta.get("completed_race_verified") is True
            )
        )
        if (
            starting_grid_df is not None
            and not starting_grid_df.empty
            and stage in {"after_qualifying", "before_race", "post_race"}
            and (prov not in verified_grid_provenances or (
                prov == GridProvenance.HISTORICAL_RACE_RESULTS.value
                and not historical_grid_complete
            ))
        ):
            raise ValueError(
                f"Starting grid provenance '{prov or 'unknown'}' is not verified for "
                f"{year} Round {target_round} at stage '{stage}'."
            )

        if target_quali_df is None or target_quali_df.empty:
            verified_historical_provenances = {
                GridProvenance.HISTORICAL_RACE_RESULTS.value,
                GridProvenance.F1_WEBSITE.value,
                "f1_website_grid",
                GridProvenance.FIA_OFFICIAL.value,
                GridProvenance.OPENF1_API.value,
                GridProvenance.ALGORITHMIC_FALLBACK.value,
            }
            if starting_grid_df is not None and not starting_grid_df.empty and (
                prov in verified_historical_provenances
                and (prov != GridProvenance.HISTORICAL_RACE_RESULTS.value or historical_grid_complete)
            ):
                logger.info(
                    f"Using verified starting grid directly for {track_name} {year} "
                    f"({len(starting_grid_df)} drivers; provenance={prov})."
                )
                target_quali_df = None
            elif stage == "after_qualifying":
                raise ValueError(
                    f"Cannot execute prediction for stage 'after_qualifying': Official qualifying results "
                    f"are unavailable for {track_name} {year} (Round {target_round}). "
                    f"Stage 'after_qualifying' strictly mandates verified official qualifying results. "
                    f"To generate provisional predictions prior to official qualifying, "
                    f"use an appropriate pre-qualifying stage ('pre_fp1', 'after_fp1', 'after_fp2', 'after_fp3')."
                )
            elif weekend_only:
                logger.info(
                    f"Weekend-only mode active for {track_name} {year} (Round {target_round}, stage '{stage}'): "
                    "using practice/roster-based provisional grid ranking instead of season-trained qualifying model."
                )
                is_provisional_quali = True
                target_quali_df = None
            else:
                if stage in ["before_race", "post_race"]:
                    logger.warning(
                        f"MISSING SESSION: Target qualifying data was not found for stage '{stage}'. "
                        f"Falling back to provisional pre-race qualifying prediction model. "
                        f"Predictions are PROVISIONAL and do not reflect actual qualifying results."
                    )
                else:
                    logger.info(
                        f"Target qualifying not yet completed/observed for stage '{stage}'. Running pre-race qualifying prediction model..."
                    )
                training_features = self.feature_engineer.build_training_dataset(
                    races_df=races_df,
                    qualis_df=season_qualis_df,
                    practice_sessions_by_round=sessions_by_round,
                    train_rounds=train_rounds,
                    stage=stage,
                    capabilities=ctx.get("capabilities"),
                    expected_grid_size=expected_grid_size,
                )
                provisional_quali_meta = self.predict_qualifying(
                    track_key=track_key,
                    year=year,
                    stage=stage,
                    round_num=target_round,
                    preloaded_races_df=races_df,
                    preloaded_qualis_df=season_qualis_df,
                    preloaded_sessions_by_round=sessions_by_round,
                    preloaded_train_features=training_features,
                    preloaded_train_rounds=train_rounds,
                    preloaded_effective_target_round=effective_target_round,
                )
                is_provisional_quali = True
                target_quali_df = provisional_quali_meta["predictions"][["Abbreviation", "TeamName", "PredictedPosition"]].copy()
                target_quali_df.rename(columns={"PredictedPosition": "Position"}, inplace=True)
                target_quali_df["QualifyingPosition"] = target_quali_df["Position"]
        else:
            logger.info(f"Loaded actual qualifying session results for {track_name} ({len(target_quali_df)} drivers).")

        prov = grid_meta.get("provenance", "unknown")
        pub_status = grid_meta.get("publication_status", "UNKNOWN")
        doc_ref = grid_meta.get("document_reference", "None")
        if prov in ["official_manifest", "fia_official"]:
            logger.info(
                f"Starting Grid: Official FIA Starting Grid Manifest loaded (Ref: {doc_ref}, Status: {pub_status}). Verified official starting grid."
            )
        elif prov == "f1_website":
            logger.info(
                f"Starting Grid: Official Formula 1 Website published grid loaded (Status: {pub_status})."
            )
        elif prov == "openf1_api":
            logger.info(
                f"Starting Grid: OpenF1 Published Starting Grid loaded (Ref: {doc_ref}, Status: {pub_status}). Structured published grid."
            )
        elif prov in ["algorithmic_fallback", "algorithmic_provisional"]:
            logger.info(
                f"Starting Grid: Algorithmic Provisional Grid (Ref: {doc_ref}, Status: {pub_status}). Deterministic resolution under FIA Art 42.3."
            )
        elif prov in ["historical_race_results", GridProvenance.HISTORICAL_RACE_RESULTS.value]:
            logger.info(
                f"Starting Grid: Official Historical Grid (Ref: {doc_ref}, Status: {pub_status}). "
                "Retrospectively reconstructed from Ergast / FastF1 historical race results."
            )
        elif prov == "unpublished":
            logger.info(
                f"Starting Grid: Unpublished at stage '{stage}'. Provisional pre-race starting grid applied."
            )
        else:
            logger.warning(
                f"Starting Grid: Unverified or unknown provenance '{prov}' (Status: {pub_status})."
            )

        if not weekend_only:
            if training_features is None:
                bypass_feature_cache = (
                    os.environ.get("APEXGRID_NO_FEATURE_CACHE", "").strip() == "1"
                )
                feat_cache_key = self._training_features_cache_key(
                    year=year,
                    train_rounds=train_rounds,
                    used_cross_season=used_cross_season,
                    stage=stage,
                    capabilities=ctx.get("capabilities"),
                    expected_grid_size=expected_grid_size,
                    races_df=races_df,
                    season_qualis_df=season_qualis_df,
                    sessions_by_round=sessions_by_round,
                )
                cached_features = (
                    None
                    if bypass_feature_cache
                    else self.feature_cache_backend.get(feat_cache_key)
                )
                if isinstance(cached_features, pd.DataFrame) and not cached_features.empty:
                    training_features = cached_features
                    logger.info(
                        "Loaded built training feature set from cache (%d driver-race samples).",
                        len(training_features),
                    )
                else:
                    training_features = self.feature_engineer.build_training_dataset(
                        races_df=races_df,
                        qualis_df=season_qualis_df,
                        practice_sessions_by_round=sessions_by_round,
                        train_rounds=train_rounds,
                        stage=stage,
                        capabilities=ctx.get("capabilities"),
                        expected_grid_size=expected_grid_size,
                    )
                    if (
                        not bypass_feature_cache
                        and isinstance(training_features, pd.DataFrame)
                        and not training_features.empty
                    ):
                        self.feature_cache_backend.set(
                            feat_cache_key, training_features, ttl_seconds=604800.0
                        )
        else:
            training_features = None

        target_features = self.feature_engineer.build_target_dataset(
            target_round=effective_target_round,
            track_name=track_name,
            quali_df=target_quali_df,
            practice_sessions=weekend_sessions,
            season_races_df=races_df,
            season_qualis_df=season_qualis_df,
            penalties=penalties,
            starting_grid_df=starting_grid_df,
            stage=stage,
            track_key=track_key,
            expected_grid_size=expected_grid_size,
            weekend_only=weekend_only,
            track_profile=ctx["track_profile"],
            capabilities=ctx.get("capabilities"),
        )
        configured_features = list(self.model_config.get("features", []))
        if weekend_only:
            configured_features = [f for f in configured_features if f in WEEKEND_ONLY_FEATURES]

        effective_features = get_effective_feature_columns(configured_features, stage)
        if not weekend_only and training_features is not None:
            validate_stage_feature_contract(training_features, stage, effective_features)
        validate_stage_feature_contract(
            target_features,
            stage,
            effective_features,
            weekend_only=weekend_only,
        )
        logger.info(
            "Using %d/%d configured model features for stage '%s'.",
            len(effective_features),
            len(configured_features),
            stage,
        )

        if not weekend_only and training_features is not None:
            leakage_report = self.data_validator.audit_leakage(
                training_df=training_features,
                target_df=target_features,
                target_round=effective_target_round,
                stage=stage,
            )
            if not leakage_report["is_clean"]:
                raise AssertionError(f"Leakage check failed: {leakage_report['violations']}")

        if "StartingGridStatus" in target_features.columns:
            status_values = target_features["StartingGridStatus"]
            if stage in PRE_QUALI_STAGES:
                status_values = status_values.fillna(StartingGridStatus.CLASSIFIED.value)
            target_features["StartingGridStatus"] = status_values.map(
                lambda value: normalize_starting_grid_status(value).value
            )

        sort_candidates = ["simulation_start_rank", "ActualStartingGrid", "GridPosition", "provisional_grid_position"]
        sort_col = next((c for c in sort_candidates if c in target_features.columns and target_features[c].notna().any()), None)
        if sort_col:
            target_features = target_features.sort_values(sort_col).reset_index(drop=True)

        return {
            "train_rounds": train_rounds,
            "starting_grid_df": starting_grid_df,
            "grid_meta": grid_meta,
            "is_provisional_quali": is_provisional_quali,
            "provisional_quali_meta": provisional_quali_meta,
            "training_features": training_features,
            "target_features": target_features,
            "effective_features": effective_features,
        }

    @staticmethod
    def _dataframe_signature(df: Optional[pd.DataFrame]) -> str:
        """Return a deterministic shape, column, and content signature for a DataFrame."""
        if df is None:
            return "none"
        if df.empty:
            return f"empty:{list(df.columns)}"
        try:
            row_hash = int(pd.util.hash_pandas_object(df, index=True).sum())
        except TypeError:
            row_hash = int(len(df))
        return f"{df.shape}:{list(df.columns)}:{row_hash}"

    def _capabilities_signature(self, capabilities: Optional[CapabilitiesSpec]) -> Dict[str, Any]:
        """Normalize capability flags for cache keys."""
        if capabilities is not None:
            return {
                "race_pace_intelligence": capabilities.race_pace_intelligence,
                "tire_degradation_modeling": capabilities.tire_degradation_modeling,
                "pit_strategy_simulator": capabilities.pit_strategy_simulator,
                "race_control_model": capabilities.race_control_model,
                "weather_aware_prediction": capabilities.weather_aware_prediction,
            }
        return dict(self.model_config.get("capabilities", {}))

    def _training_features_cache_key(
        self,
        year: Optional[int],
        train_rounds: List[int],
        used_cross_season: bool,
        stage: str,
        capabilities: Optional[CapabilitiesSpec],
        expected_grid_size: int,
        races_df: Optional[pd.DataFrame],
        season_qualis_df: Optional[pd.DataFrame],
        sessions_by_round: Optional[Dict[Any, Dict[str, pd.DataFrame]]],
    ) -> str:
        """Build a deterministic cache key for built historical training features."""
        sessions_sig = {
            str(rnd): {
                str(sess_name): self._dataframe_signature(sess_df)
                for sess_name, sess_df in sorted(sess_map.items())
            }
            for rnd, sess_map in sorted((sessions_by_round or {}).items(), key=lambda kv: str(kv[0]))
        }
        payload = json.dumps(
            {
                "schema_version": 1,
                "year": year,
                "train_rounds": [int(r) for r in (train_rounds or [])],
                "used_cross_season": bool(used_cross_season),
                "stage": stage,
                "expected_grid_size": int(expected_grid_size),
                "ewma_alpha": self.feature_engineer.ewma_alpha,
                "capabilities": self._capabilities_signature(capabilities),
                "feature_config": getattr(self.feature_engineer, "feature_config", {}),
                "races_sig": self._dataframe_signature(races_df),
                "qualis_sig": self._dataframe_signature(season_qualis_df),
                "sessions_sig": sessions_sig,
            },
            sort_keys=True,
            default=str,
        )
        return f"feat:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"

    def _walk_forward_cache_key(
        self,
        training_features: pd.DataFrame,
        stage: str,
        custom_weights: Any,
        effective_features: Any,
        year: Optional[int] = None,
        round_num: Optional[int] = None,
        capabilities: Optional[CapabilitiesSpec] = None,
    ) -> str:
        """Build a deterministic cache key for walk-forward OOF evaluation results."""
        df_sig = self._dataframe_signature(training_features)
        caps_sig = self._capabilities_signature(capabilities)
        payload = json.dumps(
            {
                "schema_version": 1,
                "year": year,
                "round_num": round_num,
                "stage": stage,
                "custom_weights": list(custom_weights) if custom_weights else None,
                "features": list(effective_features) if effective_features else [],
                "capabilities": caps_sig,
                "df_sig": df_sig,
                "models": self.model_config.get("models", {}),
                "model_selection": self.model_config.get("model_selection", {}),
                "blending": self.model_config.get("blending", {}),
                "validation": self.model_config.get("validation", {}),
                "expected_grid_size": self.model_config.get("expected_grid_size", 22),
                "random_seed": self.model_config.get("random_seed", 42),
            },
            sort_keys=True,
            default=str,
        )
        return f"wf:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"

    def _fit_and_evaluate_models(
        self,
        ctx: Dict[str, Any],
        data_ctx: Dict[str, Any],
        weekend_weight: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run walk-forward validation, train final estimators, and compute blended deterministic scores."""
        dnf_hazard_model: Optional[DNFHazardModel] = None
        effective_features = data_ctx.get("effective_features")
        year = ctx["year"]
        stage = ctx["stage"]
        model_choice = ctx["model_choice"]
        custom_weights = ctx["custom_weights"]
        weekend_only = ctx["weekend_only"]
        circuit_type = ctx["track_profile"].circuit_type

        starting_grid_df = data_ctx["starting_grid_df"]
        training_features = data_ctx["training_features"]
        target_features = data_ctx["target_features"]

        w_ml, w_grid = self.predictor.resolve_blending_weights(circuit_type=circuit_type)

        if weekend_only:
            selected_rf_weight, selected_xgb_weight, selected_ridge_weight = 0.0, 0.0, 0.0
            selected_model_name = "Analytical Weekend Telemetry Scorer (Physical Pace & Grid)"
            selected_mae = None
            selection_method = "Active Weekend Telemetry (Analytical)"
            residuals = None
            team_residuals = None
            empirical_dnf = float(self.model_config.get("monte_carlo", {}).get("fallback_dnf_prob", 0.158))
            driver_dnf_probs = None
            dnf_model_status = "DEFAULT_FALLBACK"
            dnf_validation = {"status": "UNAVAILABLE", "folds": []}
            eval_results = {
                "validation_status": "WEEKEND_ONLY_ANALYTICAL",
                "validation_method": "analytical_weekend_telemetry",
                "is_out_of_sample": False,
                "selected_mae": None,
                "best_model_name": selected_model_name,
                "selection_method": selection_method,
                "ensemble_comparisons": [],
                "validation_rounds": [],
            }
            logger.info(f"Selected model: {selected_model_name} via {selection_method}")

            blended_scores = self.predictor.calculate_analytical_weekend_score(
                target_df=target_features,
                stage=stage,
                circuit_type=circuit_type,
            )
            if year < 2018 and starting_grid_df is not None and not starting_grid_df.empty:
                grid_col = "ActualStartingGrid" if "ActualStartingGrid" in target_features.columns else "GridPosition"
                if grid_col in target_features.columns:
                    grid_vals = pd.to_numeric(target_features[grid_col], errors="coerce").fillna(
                        pd.Series(blended_scores, index=target_features.index)
                    ).to_numpy(dtype=float)
                    blended_scores = 0.75 * grid_vals + 0.25 * blended_scores
                    logger.info(
                        f"Pre-2018 telemetry-sparse race ({year}): prioritizing verified starting grid (75% Grid / 25% Analytical)."
                    )
        else:
            bypass_wf_cache = os.environ.get("APEXGRID_NO_WF_CACHE", "").strip() == "1"
            wf_cache_key = self._walk_forward_cache_key(
                training_features=training_features,
                stage=stage,
                custom_weights=custom_weights,
                effective_features=effective_features,
                year=year,
                round_num=ctx.get("target_round"),
                capabilities=ctx.get("capabilities"),
            )
            cached_eval = None if bypass_wf_cache else self.cache_backend.get(wf_cache_key)
            if cached_eval is not None:
                eval_results = copy.deepcopy(cached_eval)
            else:
                eval_results = self.model_evaluator.evaluate_walk_forward(
                    training_features,
                    stage=stage,
                    custom_weights=custom_weights,
                    feature_cols=effective_features,
                )
                if not bypass_wf_cache:
                    try:
                        self.cache_backend.set(wf_cache_key, copy.deepcopy(eval_results), ttl_seconds=1800.0)
                    except OSError as exc:
                        logger.warning("Failed to persist walk-forward cache entry: %s", exc)

            sel_cfg = self.model_config.get("model_selection", {})
            selected_ridge_weight = 0.0
            if model_choice == "rf":
                selected_rf_weight, selected_xgb_weight, selected_ridge_weight = 1.0, 0.0, 0.0
                selected_model_name = "Random Forest (100%)"
                selected_mae = eval_results.get("rf_mae")
                selection_method = "User Selected (Random Forest)"
                residuals = eval_results.get("rf_residuals", np.array([]))
            elif model_choice == "xgb":
                selected_rf_weight, selected_xgb_weight, selected_ridge_weight = 0.0, 1.0, 0.0
                selected_model_name = "XGBoost (100%)"
                selected_mae = eval_results.get("xgb_mae")
                selection_method = "User Selected (XGBoost)"
                residuals = eval_results.get("xgb_residuals", np.array([]))
            elif model_choice == "ridge":
                selected_rf_weight, selected_xgb_weight, selected_ridge_weight = 0.0, 0.0, 1.0
                selected_model_name = "Ridge Regression (100%)"
                selected_mae = eval_results.get("ridge_mae", eval_results.get("best_mae"))
                selection_method = "User Selected (Ridge Regression)"
                residuals = eval_results.get("ridge_residuals", eval_results.get("selected_residuals", np.array([])))
            elif model_choice in {"ensemble", "multi"}:
                selected_rf_weight, selected_xgb_weight, selected_ridge_weight = resolve_stage_ensemble_weights(
                    self.model_config, stage=stage
                )
                selected_model_name = (
                    f"Validated Multi-Model Ensemble ({int(round(selected_rf_weight * 100))}% RF / "
                    f"{int(round(selected_xgb_weight * 100))}% XGB / {int(round(selected_ridge_weight * 100))}% Ridge)"
                )
                selected_mae = eval_results.get("multi_mae", eval_results.get("best_mae"))
                selection_method = "Validated Multi-Model Ensemble (Phase 4)"
                residuals = eval_results.get("multi_residuals", eval_results.get("selected_residuals", np.array([])))
            elif model_choice == "auto":
                selected_rf_weight = float(eval_results.get("best_w_rf", 0.40))
                selected_xgb_weight = float(eval_results.get("best_w_xgb", 0.30))
                selected_ridge_weight = float(eval_results.get("best_w_ridge", 0.30))
                tot_w = selected_rf_weight + selected_xgb_weight + selected_ridge_weight
                if tot_w > 0:
                    selected_rf_weight /= tot_w
                    selected_xgb_weight /= tot_w
                    selected_ridge_weight /= tot_w
                else:
                    selected_rf_weight, selected_xgb_weight, selected_ridge_weight = 0.40, 0.30, 0.30
                selected_model_name = str(
                    eval_results.get("best_model_name")
                    or f"Auto Ensemble ({int(round(selected_rf_weight * 100))}% RF / {int(round(selected_xgb_weight * 100))}% XGB / {int(round(selected_ridge_weight * 100))}% Ridge)"
                )
                selected_mae = eval_results.get("best_mae")
                selection_method = "Dynamic Walk-Forward Tournament Winner"
                residuals = eval_results.get("selected_residuals", np.array([]))
            elif model_choice == "hybrid":
                if custom_weights is not None:
                    selected_rf_weight, selected_xgb_weight = custom_weights
                    rf_pct = int(round(selected_rf_weight * 100))
                    xgb_pct = int(round(selected_xgb_weight * 100))
                    selected_model_name = f"Hybrid Ensemble ({rf_pct}% RF / {xgb_pct}% XGB)"
                    selection_method = f"User Selected Hybrid ({rf_pct}% RF / {xgb_pct}% XGB)"
                    selected_mae = eval_results.get("custom_mae")
                    if selected_mae is None:
                        match = next((x for x in eval_results.get("ensemble_comparisons", []) if abs(x["rf_weight"] - selected_rf_weight) < 1e-4), None)
                        selected_mae = match["mae"] if match else eval_results.get("best_mae")
                    residuals = eval_results.get("custom_residuals")
                    if residuals is None:
                        residuals = eval_results.get("selected_residuals", np.array([]))
                else:
                    selected_rf_weight = float(sel_cfg.get("fixed_rf_weight", 0.60))
                    selected_xgb_weight = float(sel_cfg.get("fixed_xgb_weight", 0.40))
                    rf_pct = int(round(selected_rf_weight * 100))
                    xgb_pct = int(round(selected_xgb_weight * 100))
                    selected_model_name = f"Hybrid Ensemble ({rf_pct}% RF / {xgb_pct}% XGB)"
                    selection_method = f"User Selected Hybrid ({rf_pct}% RF / {xgb_pct}% XGB)"
                    match = next((x for x in eval_results.get("ensemble_comparisons", []) if abs(x["rf_weight"] - selected_rf_weight) < 1e-4), None)
                    selected_mae = match["mae"] if match else eval_results.get("best_mae")
                    round_preds = eval_results.get("round_predictions", {})
                    actuals_arr = eval_results.get("actuals", np.array([]))
                    if match and match["model_name"] in round_preds and len(round_preds[match["model_name"]]) == len(actuals_arr):
                        residuals = np.asarray(actuals_arr) - np.asarray(round_preds[match["model_name"]])
                    else:
                        residuals = eval_results.get("selected_residuals", np.array([]))
            else:
                selected_rf_weight = float(sel_cfg.get("fixed_rf_weight", 0.60))
                selected_xgb_weight = float(sel_cfg.get("fixed_xgb_weight", 0.40))
                rf_pct = int(round(selected_rf_weight * 100))
                xgb_pct = int(round(selected_xgb_weight * 100))
                selected_model_name = f"Hybrid Ensemble ({rf_pct}% RF / {xgb_pct}% XGB)"
                selection_method = "Fixed Configuration (Manual Ensemble)"
                match = next((x for x in eval_results.get("ensemble_comparisons", []) if abs(x["rf_weight"] - selected_rf_weight) < 1e-4), None)
                selected_mae = match["mae"] if match else eval_results.get("best_mae")
                round_preds = eval_results.get("round_predictions", {})
                actuals_arr = eval_results.get("actuals", np.array([]))
                if match and match["model_name"] in round_preds and len(round_preds[match["model_name"]]) == len(actuals_arr):
                    residuals = np.asarray(actuals_arr) - np.asarray(round_preds[match["model_name"]])
                else:
                    residuals = eval_results.get("selected_residuals", np.array([]))

            if not eval_results.get("is_out_of_sample"):
                selected_mae = None
                residuals = np.array([])

            empirical_dnf = eval_results.get("empirical_dnf_rate", 0.158)
            team_residuals = eval_results.get("team_residuals") if eval_results.get("is_out_of_sample") else None
            mae_disp = f"MAE={selected_mae:.4f}" if selected_mae is not None else "MAE=N/A"
            wf_winner = eval_results.get("best_model_name")
            wf_mae = eval_results.get("best_mae")
            if eval_results.get("is_out_of_sample") and wf_winner:
                wf_mae_disp = f"MAE={wf_mae:.4f}" if wf_mae is not None else "MAE=N/A"
                logger.info(
                    f"Walk-forward tournament winner: {wf_winner} ({wf_mae_disp}) | "
                    f"Selected model: {selected_model_name} via {selection_method} ({mae_disp})"
                )
            else:
                logger.info(f"Selected model: {selected_model_name} via {selection_method} ({mae_disp})")

            fit_result = self.model_trainer.fit(
                training_features,
                return_ridge=True,
                feature_cols=effective_features,
            )
            if len(fit_result) == 5:
                imputer, rf_model, xgb_model, ridge_model, _ = fit_result
            else:
                imputer, rf_model, xgb_model, _ = fit_result
                ridge_model = getattr(self.model_trainer, "ridge_model", None)

            driver_dnf_probs = None
            dnf_model_status = "UNAVAILABLE"
            dnf_validation = {"status": "UNAVAILABLE", "folds": []}
            try:
                dnf_hazard_model = DNFHazardModel(
                    random_state=self.model_config.get("random_seed", 42)
                ).fit(training_features)
                driver_dnf_probs = dnf_hazard_model.predict_proba(target_features)
                dnf_validation = dnf_hazard_model.evaluate_chronological(training_features)
                dnf_model_status = "CALIBRATED_RUNTIME_MODEL"
            except ValueError as exc:
                logger.warning(
                    "Driver-specific DNF model unavailable; using validated scalar fallback: %s",
                    exc,
                )

            sparse_grid_w, sparse_ml_w = (None, None)
            if year < 2018 and starting_grid_df is not None and not starting_grid_df.empty:
                sparse_grid_w, sparse_ml_w = 0.75, 0.25
                logger.info(
                    f"Pre-2018 telemetry-sparse race ({year}): prioritizing verified starting grid (75% Grid / 25% ML)."
                )
            det_results, blended_scores = self.predictor.predict_deterministic(
                target_df=target_features,
                imputer=imputer,
                rf_model=rf_model,
                xgb_model=xgb_model,
                rf_weight=selected_rf_weight,
                xgb_weight=selected_xgb_weight,
                ridge_model=ridge_model,
                ridge_weight=selected_ridge_weight,
                circuit_type=circuit_type,
                grid_weight=sparse_grid_w,
                ml_weight=sparse_ml_w,
                model_mode=model_choice,
                stage=stage,
                completed_season_rounds=(
                    max(0, int(ctx["target_round"]) - 1)
                    if ctx.get("target_round") is not None
                    else None
                ),
                feature_cols=effective_features,
            )

            if weekend_weight is not None and 0.0 < weekend_weight < 1.0:
                weekend_scores = self.predictor.calculate_analytical_weekend_score(
                    target_df=target_features,
                    stage=stage,
                    circuit_type=circuit_type,
                )
                blended_scores = float(weekend_weight) * weekend_scores + (1.0 - float(weekend_weight)) * blended_scores
                det_results["BlendedScore"] = np.round(blended_scores, 3)
                det_results["DeterministicRank"] = np.argsort(np.argsort(blended_scores)) + 1

        return {
            "circuit_type": circuit_type,
            "w_ml": w_ml,
            "w_grid": w_grid,
            "selected_rf_weight": selected_rf_weight,
            "selected_xgb_weight": selected_xgb_weight,
            "selected_ridge_weight": selected_ridge_weight,
            "selected_model_name": selected_model_name,
            "selected_mae": selected_mae,
            "selection_method": selection_method,
            "residuals": residuals,
            "team_residuals": team_residuals,
            "empirical_dnf": empirical_dnf,
            "driver_dnf_probs": driver_dnf_probs,
            "dnf_model_status": dnf_model_status,
            "dnf_validation": dnf_validation,
            "eval_results": eval_results,
            "blended_scores": blended_scores,
        }

    def _run_simulation_and_exports(
        self,
        ctx: Dict[str, Any],
        data_ctx: Dict[str, Any],
        model_ctx: Dict[str, Any],
        n_simulations: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run Monte Carlo simulation, integrity audit, CSV/Markdown exports, and optional post-race eval."""
        track_key = ctx["track_key"]
        year = ctx["year"]
        stage = ctx["stage"]
        model_choice = ctx["model_choice"]
        weekend_only = ctx["weekend_only"]
        tracks = ctx["tracks"]
        track_name = ctx["track_name"]
        target_round = ctx["target_round"]
        penalties = ctx["penalties"]

        train_rounds = data_ctx["train_rounds"]
        starting_grid_df = data_ctx["starting_grid_df"]
        grid_meta = data_ctx["grid_meta"]
        is_provisional_quali = data_ctx["is_provisional_quali"]
        provisional_quali_meta = data_ctx["provisional_quali_meta"]
        target_features = data_ctx["target_features"]

        circuit_type = model_ctx["circuit_type"]
        w_ml = model_ctx["w_ml"]
        w_grid = model_ctx["w_grid"]
        selected_rf_weight = model_ctx["selected_rf_weight"]
        selected_xgb_weight = model_ctx["selected_xgb_weight"]
        selected_ridge_weight = model_ctx["selected_ridge_weight"]
        selected_model_name = model_ctx["selected_model_name"]
        selected_mae = model_ctx["selected_mae"]
        selection_method = model_ctx["selection_method"]
        residuals = model_ctx["residuals"]
        team_residuals = model_ctx["team_residuals"]
        empirical_dnf = model_ctx["empirical_dnf"]
        driver_dnf_probs = model_ctx["driver_dnf_probs"]
        dnf_model_status = model_ctx["dnf_model_status"]
        dnf_validation = model_ctx["dnf_validation"]
        eval_results = model_ctx["eval_results"]
        blended_scores = model_ctx["blended_scores"]

        mc_cfg = self.model_config.get("monte_carlo", {})
        stage_sigma_map = mc_cfg.get("stage_sigma_map", {})
        fallback_sigma = float(mc_cfg.get("fallback_sigma", 2.85))
        pace_sigma = float(stage_sigma_map.get(stage, fallback_sigma)) if weekend_only else None

        caps_spec = ctx.get("capabilities")
        simulation_kwargs = {
            "target_df": target_features,
            "deterministic_scores": blended_scores,
            "residuals": residuals,
            "empirical_dnf_rate": empirical_dnf,
            "driver_dnf_probs": driver_dnf_probs,
            "driver_dnf_driver_ids": target_features["Abbreviation"].tolist() if driver_dnf_probs is not None else None,
            "circuit_key": track_key,
            "pace_sigma": pace_sigma,
            "team_residuals": team_residuals,
        }
        if caps_spec is not None:
            simulation_kwargs["enable_race_control"] = caps_spec.race_control_model
            simulation_kwargs["enable_weather"] = caps_spec.weather_aware_prediction
            simulation_kwargs["enable_pit_strategy"] = caps_spec.pit_strategy_simulator
        if n_simulations is not None:
            simulation_kwargs["n_simulations"] = n_simulations

        sim_results, sim_meta = self.simulator.simulate(
            **simulation_kwargs,
        )
        is_oos = False if weekend_only else eval_results.get("is_out_of_sample", bool(eval_results.get("validation_rounds")))
        val_status = "WEEKEND_ONLY_ANALYTICAL" if weekend_only else eval_results.get("validation_status", "CHRONOLOGICAL_WALK_FORWARD" if is_oos else "UNAVAILABLE")
        readiness_cls = "WEEKEND_ONLY" if weekend_only else ("VALIDATED" if is_oos else ("EXPERIMENTAL" if len(train_rounds) > 0 else "BLOCKED"))
        sim_meta["model"] = "weekend_only" if weekend_only else model_choice
        sim_meta["selected_model"] = selected_model_name
        sim_meta["selection_method"] = selection_method
        sim_meta["selected_mae"] = selected_mae
        sim_meta["is_out_of_sample"] = is_oos
        sim_meta["validation_status"] = val_status
        sim_meta["readiness_classification"] = readiness_cls
        sim_meta["validation_method"] = eval_results.get("validation_method", "chronological_walk_forward" if is_oos else "in_sample_training_baseline")
        sim_meta["dnf_model_status"] = dnf_model_status
        sim_meta["dnf_validation"] = dnf_validation
        sim_meta["selected_rf_weight"] = selected_rf_weight
        sim_meta["selected_xgb_weight"] = selected_xgb_weight
        sim_meta["selected_ridge_weight"] = selected_ridge_weight
        sim_meta["circuit_type"] = circuit_type
        sim_meta["circuit_type_breakdown"] = eval_results.get("circuit_type_breakdown", {})
        sim_meta["circuit_breakdown"] = eval_results.get("circuit_breakdown", {})
        sim_meta["grid_weight"] = w_grid
        sim_meta["ml_weight"] = w_ml

        self._audit_prediction_integrity(
            sim_results=sim_results,
            track_key=track_key,
            year=year,
            stage=stage
        )

        track_output_dir = self.output_dir / track_key
        track_output_dir.mkdir(parents=True, exist_ok=True)

        def _atomic_write_csv(df: pd.DataFrame, dest: Path) -> None:
            rel_key = f"{track_key}/{dest.name}"
            self.artifact_store.put_bytes(rel_key, df.to_csv(index=False).encode("utf-8"))

        pred_csv_path = track_output_dir / f"{track_key}_{year}_{stage}_predictions.csv"
        std_pred_cols = [
            "Abbreviation", "TeamName", "QualifyingPosition", "GridPenalty",
            "ActualStartingGrid", "ExpectedFinish", "ExpFinishClassified", "MedianFinish",
            "WinProbability", "Top3Probability", "Top5Probability",
            "PointsProbability", "P5", "P10", "P25", "P50", "P75", "P90", "P95",
            "MLExpectedFinish", "PredictedPosition", "DNFProbability",
            "StartingGridStatus", "is_pit_lane_start", "RecommendedStrategy",
            "OptimalStops", "StrategyDeltaSec",
        ]
        export_df = sim_results[[c for c in std_pred_cols if c in sim_results.columns]].copy()
        _atomic_write_csv(export_df, pred_csv_path)
        logger.info(f"Saved prediction table to: {pred_csv_path}")

        comp_csv_path = track_output_dir / f"{track_key}_{year}_model_comparison.csv"
        comp_df = pd.DataFrame(eval_results["ensemble_comparisons"])
        _atomic_write_csv(comp_df, comp_csv_path)
        logger.info(f"Saved model comparison to: {comp_csv_path}")

        report_path = track_output_dir / f"{track_key}_{year}_{stage}_report.md"
        self._write_markdown_report(
            report_path=report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta
        )
        self.artifact_store.put_bytes(f"{track_key}/{report_path.name}", report_path.read_bytes())
        logger.info(f"Saved markdown report to: {report_path}")

        top3_race_report_path = track_output_dir / f"{track_key}_{year}_race_top3_report.md"
        self._write_race_top3_report(
            report_path=top3_race_report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta
        )
        self.artifact_store.put_bytes(f"{track_key}/{top3_race_report_path.name}", top3_race_report_path.read_bytes())
        logger.info(f"Saved Top 3 race report to: {top3_race_report_path}")

        top10_race_report_path = track_output_dir / f"{track_key}_{year}_race_top10_report.md"
        self._write_race_top10_report(
            report_path=top10_race_report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta
        )
        self.artifact_store.put_bytes(f"{track_key}/{top10_race_report_path.name}", top10_race_report_path.read_bytes())
        logger.info(f"Saved Top 10 race report to: {top10_race_report_path}")

        actual_race_df = None
        post_race_metrics = None
        if stage == "post_race":
            actual_race_df = self.data_loader.load_target_race(track_key, year, round_num=target_round)
            if actual_race_df is not None and not actual_race_df.empty:
                logger.info(f"Target race results successfully loaded for {track_name} ({len(actual_race_df)} drivers).")
                post_race_metrics = self._evaluate_race_predictions(sim_results, actual_race_df)
                eval_report_path = track_output_dir / f"{track_key}_{year}_post_race_evaluation.md"
                self._write_post_race_evaluation_report(
                    report_path=eval_report_path,
                    track_name=track_name,
                    year=year,
                    target_round=target_round,
                    sim_results=sim_results,
                    actual_race_df=actual_race_df,
                    metrics=post_race_metrics,
                    is_provisional_quali=is_provisional_quali,
                    walk_forward_mae=selected_mae if is_oos else None,
                )
                self.artifact_store.put_bytes(f"{track_key}/{eval_report_path.name}", eval_report_path.read_bytes())
                logger.info(f"Saved post-race evaluation report to: {eval_report_path}")
            else:
                logger.warning(
                    "MISSING SESSION: Target race results not found for stage 'post_race'. "
                    "Post-race prediction generated without ground-truth race evaluation."
                )

        return {
            "track_key": track_key,
            "track_name": track_name,
            "year": year,
            "stage": stage,
            "model": model_choice,
            "selected_model": selected_model_name,
            "selection_method": selection_method,
            "selected_mae": selected_mae,
            "is_out_of_sample": is_oos,
            "validation_status": val_status,
            "validation_rounds": eval_results.get("validation_rounds", []),
            "selected_rf_weight": selected_rf_weight,
            "selected_xgb_weight": selected_xgb_weight,
            "selected_ridge_weight": selected_ridge_weight,
            "circuit_type": circuit_type,
            "grid_weight": w_grid,
            "ml_weight": w_ml,
            "predictions": sim_results,
            "model_comparison": comp_df,
            "simulation_meta": sim_meta,
            "readiness_classification": sim_meta.get("readiness_classification", "VALIDATED"),
            "leakage_clean": True,
            "output_dir": str(track_output_dir),
            "is_provisional_quali": is_provisional_quali,
            "qualifying_meta": provisional_quali_meta,
            "starting_grid_df": starting_grid_df,
            "grid_meta": grid_meta,
            "telemetry_fallbacks": target_features.attrs.get("telemetry_fallbacks", []),
            "actual_race_df": actual_race_df,
            "post_race_metrics": post_race_metrics,
        }

    def predict_qualifying(
        self,
        track_key: str,
        year: Optional[int] = None,
        stage: str = "after_sprint_race",
        round_num: Optional[int] = None,
        preloaded_races_df: Optional[pd.DataFrame] = None,
        preloaded_qualis_df: Optional[pd.DataFrame] = None,
        preloaded_sessions_by_round: Optional[Dict[int, Dict[str, pd.DataFrame]]] = None,
        preloaded_train_features: Optional[pd.DataFrame] = None,
        preloaded_train_rounds: Optional[List[int]] = None,
        preloaded_effective_target_round: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Delegate provisional qualifying prediction to QualifyingPredictor."""
        return self.qualifying_predictor.predict(
            track_key=track_key,
            year=year,
            stage=stage,
            round_num=round_num,
            preloaded_races_df=preloaded_races_df,
            preloaded_qualis_df=preloaded_qualis_df,
            preloaded_sessions_by_round=preloaded_sessions_by_round,
            preloaded_train_features=preloaded_train_features,
            preloaded_train_rounds=preloaded_train_rounds,
            preloaded_effective_target_round=preloaded_effective_target_round,
            output_dir=self.output_dir,
            data_loader=self.data_loader,
        )

    def _audit_prediction_integrity(
        self,
        sim_results: pd.DataFrame,
        track_key: str,
        year: int,
        stage: str
    ) -> None:
        """
        Validates the output of Monte Carlo race simulation against core integrity rules:
        1. Non-empty DataFrame with all target drivers represented.
        2. Unique driver abbreviations.
        3. Zero NaNs in critical prediction metrics.
        4. Probabilities bounded between 0% and 100%.
        5. Contiguous predicted finishing ranks (1..N).
        """
        if sim_results is None or sim_results.empty:
            raise ValueError(f"Prediction integrity violation: Simulation output is empty for {track_key} {year} [{stage}].")

        n_drivers = len(sim_results)
        if n_drivers < 10:
            raise ValueError(
                f"Prediction integrity violation: Simulation produced only {n_drivers} driver rows "
                f"for {track_key} {year} [{stage}], expected standard grid size."
            )

        # Unique drivers
        if "Abbreviation" not in sim_results.columns:
            raise ValueError("Prediction integrity violation: 'Abbreviation' column missing from simulation results.")
        if sim_results["Abbreviation"].nunique() != n_drivers:
            duplicates = sim_results["Abbreviation"][sim_results["Abbreviation"].duplicated()].tolist()
            raise ValueError(f"Prediction integrity violation: Duplicate drivers found in simulation output: {duplicates}")

        # Separate active classified starters from non-starters (DNS/DSQ)
        status_col = sim_results.get("StartingGridStatus", pd.Series(["CLASSIFIED"] * n_drivers, index=sim_results.index))
        status_col = status_col.map(
            lambda value: normalize_starting_grid_status(value).value
        )
        active_sim = sim_results[
            ~status_col.isin({StartingGridStatus.DNS.value, StartingGridStatus.DSQ.value})
        ]
        n_active = len(active_sim)

        # Mandatory prediction columns that MUST NOT contain NaN for active starters
        mandatory_prediction_cols = [
            "ExpectedFinish", "ExpFinishClassified", "MedianFinish", "WinProbability", "Top3Probability",
            "Top5Probability", "PointsProbability", "PredictedPosition",
            "P5", "P10", "P25", "P50", "P75", "P90", "P95"
        ]
        for col in mandatory_prediction_cols:
            if col in active_sim.columns:
                if col == "ExpFinishClassified" and "DNFProbability" in active_sim.columns:
                    all_dnf = pd.to_numeric(active_sim["DNFProbability"], errors="coerce").fillna(0.0) >= (100.0 - 1e-6)
                    nan_count = int(active_sim.loc[~all_dnf, col].isna().sum())
                else:
                    nan_count = int(active_sim[col].isna().sum())
                if nan_count > 0:
                    raise ValueError(
                        f"Prediction integrity violation: Column '{col}' contains {nan_count} NaN values "
                        f"for active entrants in {track_key} {year} [{stage}]."
                    )

        # Probabilities within [0.0, 100.0]
        prob_cols = ["WinProbability", "Top3Probability", "Top5Probability", "PointsProbability"]
        for p_col in prob_cols:
            if p_col in sim_results.columns:
                vals = sim_results[p_col].dropna()
                if (vals < -1e-5).any() or (vals > 100.0 + 1e-5).any():
                    invalid = vals[(vals < 0) | (vals > 100)].tolist()
                    raise ValueError(f"Prediction integrity violation: Probability column '{p_col}' has values outside [0, 100]: {invalid}")

        # Contiguous predicted positions 1..N for active starters
        if "PredictedPosition" in active_sim.columns:
            sorted_ranks = sorted(active_sim["PredictedPosition"].astype(int).tolist())
            expected_ranks = list(range(1, n_active + 1))
            if sorted_ranks != expected_ranks:
                raise ValueError(
                    f"Prediction integrity violation: PredictedPosition is non-contiguous for active starters. "
                    f"Expected 1..{n_active}, got {sorted_ranks}"
                )

        logger.info(
            f"Prediction integrity verified: {n_drivers} drivers ({n_active} active starters, ranks 1..{n_active}), "
            f"bounded probabilities, zero NaNs in active prediction metrics for {track_key} {year} [{stage}]."
        )

    def _write_markdown_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Delegate Markdown race report generation to PredictionReportWriter."""
        self.report_writer.write_markdown_report(
            report_path=report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta,
        )

    def _write_race_top3_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Delegate Top 3 race report generation to PredictionReportWriter."""
        self.report_writer.write_race_top3_report(
            report_path=report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta,
        )

    def _write_race_top10_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        stage: str,
        target_round: int,
        penalties: Dict[str, int],
        sim_results: pd.DataFrame,
        comp_df: pd.DataFrame,
        sim_meta: Dict[str, Any],
    ) -> None:
        """Delegate Top 10 race report generation to PredictionReportWriter."""
        self.report_writer.write_race_top10_report(
            report_path=report_path,
            track_name=track_name,
            year=year,
            stage=stage,
            target_round=target_round,
            penalties=penalties,
            sim_results=sim_results,
            comp_df=comp_df,
            sim_meta=sim_meta,
        )

    def _evaluate_race_predictions(self, sim_results: pd.DataFrame, actual_race_df: pd.DataFrame) -> Dict[str, Any]:
        """Delegate post-race evaluation metrics to PostRaceEvaluator."""
        return self.post_race_evaluator.evaluate(sim_results, actual_race_df)

    def _write_post_race_evaluation_report(
        self,
        report_path: Path,
        track_name: str,
        year: int,
        target_round: int,
        sim_results: pd.DataFrame,
        actual_race_df: pd.DataFrame,
        metrics: Dict[str, Any],
        is_provisional_quali: bool,
        walk_forward_mae: Optional[float] = None,
    ) -> None:
        """Delegate post-race evaluation report generation to PredictionReportWriter."""
        self.report_writer.write_post_race_evaluation_report(
            report_path=report_path,
            track_name=track_name,
            year=year,
            target_round=target_round,
            sim_results=sim_results,
            actual_race_df=actual_race_df,
            metrics=metrics,
            is_provisional_quali=is_provisional_quali,
            walk_forward_mae=walk_forward_mae,
        )

    def evaluate_capability_ablation(
        self,
        races_df: pd.DataFrame,
        qualis_df: pd.DataFrame,
        practice_sessions_by_round: Dict[int, Dict[str, pd.DataFrame]],
        train_rounds: List[int],
        stage: str = "after_qualifying",
        capability_profiles: Optional[Dict[str, Dict[str, bool]]] = None,
    ) -> Dict[str, Any]:
        """
        Compares chronological walk-forward MAE across capability combinations
        without mutating configured defaults.
        """
        baseline = {
            "race_pace_intelligence": True,
            "tire_degradation_modeling": False,
            "pit_strategy_simulator": False,
            "race_control_model": True,
            "weather_aware_prediction": False,
        }
        profiles = capability_profiles or {
            "baseline": dict(baseline),
            "with_tire_deg": {**baseline, "tire_degradation_modeling": True},
            "with_pit_strategy": {
                **baseline,
                "tire_degradation_modeling": True,
                "pit_strategy_simulator": True,
            },
            "with_weather": {**baseline, "weather_aware_prediction": True},
            "all_enabled": {k: True for k in baseline},
        }

        results: List[Dict[str, Any]] = []
        for name, caps in profiles.items():
            caps_spec = CapabilitiesSpec.from_mapping(caps)
            training_features = self.feature_engineer.build_training_dataset(
                races_df=races_df,
                qualis_df=qualis_df,
                practice_sessions_by_round=practice_sessions_by_round,
                train_rounds=train_rounds,
                stage=stage,
                capabilities=caps_spec,
            )
            base_cols = list(self.model_config.get("features", []))
            cap_extra_cols: List[str] = []
            if caps_spec.tire_degradation_modeling:
                cap_extra_cols.extend([
                    "soft_tyre_deg_rate", "medium_tyre_deg_rate", "hard_tyre_deg_rate",
                    "estimated_tyre_deg_rate", "fp_tyre_deg_slope",
                ])
            if caps_spec.pit_strategy_simulator:
                cap_extra_cols.extend(["strategy_time_loss_sec"])
            if caps_spec.weather_aware_prediction:
                cap_extra_cols.extend([
                    "air_temperature", "track_temperature", "humidity",
                    "rain_probability", "wet_conditions_indicator", "driver_wet_skill_bonus",
                ])
            ablation_cols = list(dict.fromkeys(
                base_cols + [c for c in cap_extra_cols if c in training_features.columns]
            ))
            wf = self.model_evaluator.evaluate_walk_forward(
                training_features, stage=stage, feature_cols=ablation_cols
            )
            results.append({
                "profile": name,
                "capabilities": dict(caps),
                "best_model_name": wf.get("best_model_name"),
                "best_mae": wf.get("best_mae"),
                "validation_status": wf.get("validation_status"),
                "sample_count": int(wf.get("sample_count", 0)),
            })

        scored = [r for r in results if r["best_mae"] is not None]
        best_profile = min(scored, key=lambda r: r["best_mae"])["profile"] if scored else None
        return {"profiles": results, "best_profile": best_profile, "stage": stage}
