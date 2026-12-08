"""
Unified Feature Engineering Pipeline
====================================
Orchestrates training and target feature matrix construction for any F1 circuit.
Enforces zero data leakage: target race result is strictly excluded from target features.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from apexgrid.features.grid_conversion import compute_grid_conversion_map, get_conversion_features_for_grid
from apexgrid.features.grid_features import resolve_fia_starting_grid
from apexgrid.features.race_pace import COMPOUND_PACE_DELTAS, build_race_pace_features
from apexgrid.features.season_features import build_season_form, classify_race_status
from apexgrid.features.teammate_features import (
    compute_rolling_teammate_h2h,
    compute_teammate_grid_delta,
    compute_teammate_quali_gap,
)
from apexgrid.features.tire_degradation import (
    TIRE_FEATURE_COLUMNS,
    TyreDegWarningTracker,
    build_tire_degradation_features,
)
from apexgrid.features.track_profile_resolver import TrackProfile, TrackProfileResolver
from apexgrid.features.weather_features import build_weather_features
from apexgrid.features.weekend_features import (
    build_practice_features,
    build_qualifying_features,
    build_sprint_qualifying_features,
    build_sprint_race_features,
)
from apexgrid.simulation.race_control_model import build_race_control_features
from apexgrid.simulation.strategy_simulator import build_pit_strategy_features
from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.driver_mapping import filter_competing_drivers, normalize_driver_series
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.timing import timedelta_to_seconds

logger = get_logger("build_features")


def _ensure_driver_feature_schema(
    features: pd.DataFrame,
    subsystem: str,
    columns: Optional[List[str]] = None,
    warn_on_missing: bool = True,
) -> pd.DataFrame:
    """Keep optional subsystem frames indexable when observations are absent."""
    if features is None or features.empty:
        return pd.DataFrame(columns=columns or ["Abbreviation"])
    if "Abbreviation" not in features.columns:
        if warn_on_missing:
            logger.warning(
                "%s produced features without an Abbreviation column; "
                "using per-driver fallback values.",
                subsystem,
            )
        return pd.DataFrame(columns=columns or ["Abbreviation"])
    return features

STAGE_UNAVAILABLE_FEATURES: Dict[str, List[str]] = {
    "pre_fp1": [
        # Practice
        "fp1_best_lap", "fp2_best_lap", "fp3_best_lap", "best_practice_lap",
        "avg_practice_lap", "practice_gap_pct", "practice_rank", "practice_laps",
        "practice_laps_norm", "practice_sessions", "fp1_gap_pct", "fp2_gap_pct", "fp3_gap_pct",
        # Sprint
        "sprint_quali_pos", "sprint_finish_pos", "sprint_pos_delta",
        # Qualifying
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Grid
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace Intelligence
        "long_run_pace_gap_pct", "clean_air_long_run_gap_pct", "long_run_pace_rank", "race_pace_consistency",
        "race_pace_sample_count", "long_run_stint_length", "race_pace_vs_quali_delta", "race_pace_confidence",
        "tyre_compound_adjusted_quali_delta",
        # Tire Degradation
        "soft_tyre_deg_rate", "medium_tyre_deg_rate", "hard_tyre_deg_rate",
        "estimated_tyre_deg_rate", "compound_pace_delta", "tyre_deg_confidence",
        # Strategy
        "optimal_strategy_stops", "strategy_time_loss_sec",
        "recommended_strategy", "alternative_strategy", "strategy_delta_seconds", "strategy_confidence",
        # Weather
        "wet_conditions_indicator", "weather_confidence",
    ],
    "after_fp1": [
        # FP2, FP3
        "fp2_best_lap", "fp3_best_lap", "fp2_gap_pct", "fp3_gap_pct",
        # Sprint
        "sprint_quali_pos", "sprint_finish_pos", "sprint_pos_delta",
        # Qualifying
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Grid
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_sprint_qualifying": [
        # FP2, FP3 (if not run)
        "fp2_best_lap", "fp3_best_lap", "fp2_gap_pct", "fp3_gap_pct",
        # Sprint Race (not yet run at after_sprint_qualifying)
        "sprint_finish_pos", "sprint_pos_delta",
        # Sunday Qualifying (not yet run)
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Sunday Grid (not yet published)
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_sprint_race": [
        # FP2, FP3
        "fp2_best_lap", "fp3_best_lap", "fp2_gap_pct", "fp3_gap_pct",
        # Note: sprint_quali_pos, sprint_finish_pos, and sprint_pos_delta ARE LEGITIMATELY AVAILABLE!
        # Sunday Qualifying (not yet run)
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Sunday Grid (not yet published)
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_sprint": [
        # Alias for after_sprint_race
        "fp2_best_lap", "fp3_best_lap", "fp2_gap_pct", "fp3_gap_pct",
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_fp2": [
        # FP3
        "fp3_best_lap", "fp3_gap_pct",
        # Sprint
        "sprint_quali_pos", "sprint_finish_pos", "sprint_pos_delta",
        # Qualifying
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Grid
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_fp3": [
        # Sprint
        "sprint_quali_pos", "sprint_finish_pos", "sprint_pos_delta",
        # Qualifying
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "teammate_quali_gap_pct",
        # Grid
        "GridPosition", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start",
        "StartingGridStatus", "GridPenalty", "grid_penalty_places", "grid_vs_quali_delta",
        "grid_norm", "expected_grid_finish", "grid_retention_prob", "teammate_grid_delta",
        # Race Pace vs Qualifying
        "race_pace_vs_quali_delta",
        "tyre_compound_adjusted_quali_delta",
    ],
    "after_qualifying": [],
    "before_race": [],
    "post_race": [],
}

_STAGE_ALLOWED_WEEKEND_SESSIONS: Dict[str, set] = {
    "pre_fp1": set(),
    "after_fp1": {"fp1"},
    "after_fp2": {"fp1", "fp2"},
    "after_fp3": {"fp1", "fp2", "fp3"},
    "after_sprint_qualifying": {"fp1", "sprint_qualifying"},
    "after_sprint_race": {"fp1", "sprint_qualifying", "sprint_race"},
    "after_sprint": {"fp1", "sprint_qualifying", "sprint_race"},
}
PRE_QUALI_STAGES = set(_STAGE_ALLOWED_WEEKEND_SESSIONS.keys())
_PRE_QUALIFYING_STAGES = PRE_QUALI_STAGES
CIRCUIT_FEATURE_COLUMNS = [
    "circuit_laps",
    "circuit_length_km",
    "circuit_turns",
    "circuit_overtaking_ease",
    "circuit_is_street",
]
SUPPORTED_FEATURE_STAGES = {
    "pre_fp1",
    "after_fp1",
    "after_sprint_qualifying",
    "after_sprint_race",
    "after_sprint",
    "after_fp2",
    "after_fp3",
    "after_qualifying",
    "before_race",
    "post_race",
}

# Columns that are valid model inputs but represent the current target weekend
# rather than historical outcomes.  Historical form features remain available at
# every stage because they are computed strictly from prior rounds.
_TARGET_OUTCOME_COLUMNS = {
    "ActualFinish", "Position", "Points", "Status", "RaceStatus",
    "DNFTarget", "PaceEligible", "Laps", "Time", "ClassifiedPosition",
}
_TARGET_METADATA_COLUMNS = {
    "Round",
    "RaceName",
    "Abbreviation",
    "TeamName",
    "QualifyingDataAvailable",
    "GridBasedComparisonAvailable",
    "provisional_grid_position",
}


# Pure weekend feature metrics (25 features) excluding all multi-race rolling form & EWMA metrics
WEEKEND_ONLY_FEATURES: List[str] = [
    *CIRCUIT_FEATURE_COLUMNS,
    "GridPosition",
    "grid_norm",
    "expected_grid_finish",
    "grid_retention_prob",
    "QualifyingPosition",
    "quali_pos_norm",
    "quali_gap_pct",
    "quali_no_time",
    "q1_gap_pct",
    "q2_gap_pct",
    "q3_gap_pct",
    "practice_gap_pct",
    "practice_rank",
    "practice_laps_norm",
    "fp1_gap_pct",
    "fp2_gap_pct",
    "fp3_gap_pct",
    "sprint_finish_pos",
    "sprint_pos_delta",
    "teammate_quali_gap_pct",
    "teammate_grid_delta",
    "is_pit_lane_start",
    "long_run_pace_gap_pct",
    "long_run_pace_rank",
    "race_pace_consistency",
]

HISTORICAL_FORM_FEATURES: set = {
    "driver_finish_ewma",
    "driver_quali_ewma",
    "driver_dnf_rate",
    "recent_finish",
    "recent_grid",
    "recent_points",
    "avg_finish",
    "avg_grid",
    "total_points",
    "races_completed",
    "team_finish_ewma",
    "team_quali_ewma",
    "team_points_rate",
    "team_avg_finish",
    "team_points",
    "driver_teammate_h2h_ratio",
    "driver_circuit_history_ewma",
}


def _known_generated_features() -> set:
    known_generated = set()
    for cols in STAGE_UNAVAILABLE_FEATURES.values():
        known_generated.update(cols)
    known_generated.update(HISTORICAL_FORM_FEATURES)
    known_generated.update({
        *CIRCUIT_FEATURE_COLUMNS,
        "GridPosition", "grid_norm", "expected_grid_finish", "grid_retention_prob",
        "QualifyingPosition", "quali_pos_norm", "quali_gap_pct", "quali_no_time",
        "q1_gap_pct", "q2_gap_pct", "q3_gap_pct", "practice_gap_pct", "practice_rank",
        "practice_laps_norm", "fp1_gap_pct", "fp2_gap_pct", "fp3_gap_pct",
        "driver_finish_ewma", "driver_quali_ewma", "driver_dnf_rate", "recent_finish",
        "recent_grid", "recent_points", "avg_finish", "avg_grid", "total_points",
        "races_completed", "team_finish_ewma", "team_points_rate", "team_avg_finish",
        "team_points", "sprint_finish_pos", "sprint_pos_delta", "driver_teammate_h2h_ratio",
        "p_safety_car", "p_vsc", "p_red_flag",
        "air_temperature", "track_temperature", "humidity", "wind_speed", "rain_probability",
        "recommended_strategy", "alternative_strategy", "strategy_delta_seconds", "strategy_confidence",
        "optimal_strategy_stops", "strategy_time_loss_sec",
    })
    return known_generated


def get_effective_feature_columns(
    feature_cols: List[str],
    stage: Optional[str],
) -> List[str]:
    """Return configured features available at a prediction-stage cutoff."""
    stage_clean = str(stage or "after_qualifying").lower().strip()
    if stage_clean == "after_sprint":
        stage_clean = "after_sprint_race"
    if stage_clean not in SUPPORTED_FEATURE_STAGES:
        raise ValueError(f"Unsupported prediction stage '{stage}'.")

    configured = list(dict.fromkeys(feature_cols))
    unknown = set(configured) - _known_generated_features()
    if unknown:
        raise ValueError(
            f"Unknown model features for stage contract '{stage_clean}': {sorted(unknown)}"
        )

    leaked = set(configured) & _TARGET_OUTCOME_COLUMNS
    if stage_clean != "post_race" and leaked:
        raise ValueError(
            f"Target-race outcome features are forbidden before post_race: {sorted(leaked)}"
        )

    unavailable = set(STAGE_UNAVAILABLE_FEATURES.get(stage_clean, []))
    return [col for col in configured if col not in unavailable]


def validate_stage_feature_contract(
    df: pd.DataFrame,
    stage: Optional[str],
    feature_cols: List[str],
    weekend_only: bool = False,
) -> None:
    """Validate configured model inputs against the supported stage contract."""
    stage_clean = str(stage or "after_qualifying").lower().strip()
    if stage_clean == "after_sprint":
        stage_clean = "after_sprint_race"
    if stage_clean not in SUPPORTED_FEATURE_STAGES:
        raise ValueError(f"Unsupported prediction stage '{stage}'.")

    configured = set(feature_cols)
    if weekend_only:
        # Enforce pure weekend features: historical form metrics are strictly forbidden
        forbidden_hist = configured & HISTORICAL_FORM_FEATURES
        if forbidden_hist:
            raise ValueError(
                f"Historical form features forbidden in weekend_only mode: {sorted(forbidden_hist)}"
            )

    if stage_clean != "post_race":
        leaked = configured & _TARGET_OUTCOME_COLUMNS
        if leaked:
            raise ValueError(
                f"Target-race outcome features are forbidden before post_race: {sorted(leaked)}"
            )

    known_generated = _known_generated_features()
    unknown = configured - known_generated
    if unknown:
        raise ValueError(
            f"Unknown model features for stage contract '{stage_clean}': {sorted(unknown)}"
        )

    unavailable = set(STAGE_UNAVAILABLE_FEATURES.get(stage_clean, []))
    invalid = configured & unavailable
    if invalid:
        raise ValueError(
            f"Features unavailable at stage '{stage_clean}': {sorted(invalid)}"
        )

    if df is not None and not df.empty and stage_clean != "post_race":
        unmasked = [c for c in unavailable if c in df.columns and df[c].notna().any()]
        if unmasked:
            raise ValueError(
                f"DataFrame contains unmasked values for stage-unavailable features at stage '{stage_clean}': {sorted(unmasked)}"
            )


def apply_stage_feature_mask(df: pd.DataFrame, stage: Optional[str]) -> pd.DataFrame:
    """
    Masks features that are not yet available at the given prediction stage cutoff.
    Prevents temporal data leakage into early-stage models.
    """
    if df is None or df.empty or not stage:
        return df

    df = df.copy()
    stage_clean = str(stage).lower().strip()
    if stage_clean == "after_sprint":
        stage_clean = "after_sprint_race"
    if stage_clean not in SUPPORTED_FEATURE_STAGES:
        raise ValueError(f"Unsupported prediction stage '{stage}'.")
    masked_cols = STAGE_UNAVAILABLE_FEATURES.get(stage_clean, [])
    for col in masked_cols:
        if col in df.columns:
            df[col] = np.nan
    return df


def load_prior_circuit_history(
    races_df: Optional[pd.DataFrame],
    target_year: Optional[int],
    target_round: Optional[int],
    root_dir: Optional[Path] = None,
    lookback_years: int = 3,
) -> pd.DataFrame:
    """Load deduplicated historical race finishes strictly prior to (target_year, target_round)."""
    frames: List[pd.DataFrame] = []
    if races_df is not None and not races_df.empty:
        frames.append(races_df.copy())

    if target_year is not None and root_dir is not None:
        season_base = Path(root_dir) / "data" / "raw" / "season"
        for prev_y in range(int(target_year) - lookback_years, int(target_year)):
            prev_dir = season_base / str(prev_y)
            if not prev_dir.exists():
                continue
            for csv_path in sorted(prev_dir.glob(f"{prev_y}_round_*_race.csv")):
                try:
                    df_csv = pd.read_csv(csv_path)
                    if "Year" not in df_csv.columns:
                        df_csv["Year"] = prev_y
                    frames.append(df_csv)
                except Exception:
                    continue

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    if "Abbreviation" not in combined.columns and "Driver" in combined.columns:
        combined["Abbreviation"] = combined["Driver"]
    if "Abbreviation" not in combined.columns or "Round" not in combined.columns:
        return pd.DataFrame()

    combined["Abbreviation"] = normalize_driver_series(combined["Abbreviation"])
    combined["Round"] = pd.to_numeric(combined["Round"], errors="coerce")
    if "Year" in combined.columns:
        combined["Year"] = pd.to_numeric(combined["Year"], errors="coerce")
    elif target_year is not None:
        combined["Year"] = int(target_year)
    else:
        combined["Year"] = 0

    combined = combined.dropna(subset=["Year", "Round", "Abbreviation"]).copy()
    if combined.empty:
        return pd.DataFrame()
    combined["Year"] = combined["Year"].astype(int)
    combined["Round"] = combined["Round"].astype(int)

    if target_year is not None and target_round is not None:
        strict_prior = (combined["Year"] < int(target_year)) | (
            (combined["Year"] == int(target_year)) & (combined["Round"] < int(target_round))
        )
        combined = combined.loc[strict_prior].copy()

    combined = combined.sort_values(["Year", "Round", "Abbreviation"], kind="mergesort")
    combined = combined.drop_duplicates(subset=["Year", "Round", "Abbreviation"], keep="first")
    return combined.reset_index(drop=True)


class FeatureEngineer:
    """Unified feature engineering engine for Formula 1 race prediction."""

    def __init__(
        self,
        ewma_alpha: float = 0.3,
        expected_grid_size: int = 22,
        capabilities: Optional[Dict[str, bool]] = None,
        root_dir: Optional[Path] = None,
    ):
        self.ewma_alpha = ewma_alpha
        self.expected_grid_size = expected_grid_size
        self.root_dir = Path(root_dir) if root_dir is not None else None
        caps = capabilities or {}
        self.enable_race_pace = caps.get("race_pace_intelligence", True)
        self.enable_tire_degradation = caps.get("tire_degradation_modeling", False)
        self.enable_pit_strategy = caps.get("pit_strategy_simulator", False)
        self.enable_race_control = caps.get("race_control_model", True)
        self.enable_weather = caps.get("weather_aware_prediction", False)

    @staticmethod
    def _is_truthy(val: Any) -> bool:
        """Safely evaluate boolean flags without treating NaN/NA as True."""
        if val is None or pd.isna(val):
            return False
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes", "y"}
        return bool(val)

    @staticmethod
    def _extract_weather_dataframes(
        sessions: Optional[Dict[str, Optional[pd.DataFrame]]],
    ) -> Optional[List[pd.DataFrame]]:
        if not sessions:
            return None
        weather_cols = {"AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall"}
        dfs = [
            s_df for s_df in sessions.values()
            if isinstance(s_df, pd.DataFrame) and not s_df.empty and (weather_cols & set(s_df.columns))
        ]
        return dfs or None

    @staticmethod
    def _get_track_total_laps(
        circuit_key: Optional[str],
        root_dir: Optional[Path] = None,
    ) -> int:
        """Backward-compatible lap-count helper backed by the profile resolver."""
        return TrackProfileResolver.get_profile(
            circuit_key or "unknown",
            root_dir=root_dir,
        ).laps

    @staticmethod
    def _circuit_feature_values(profile: TrackProfile) -> Dict[str, float]:
        return {
            "circuit_laps": float(profile.laps),
            "circuit_length_km": float(profile.track_length_km),
            "circuit_turns": float(profile.turns),
            "circuit_overtaking_ease": float(profile.overtaking_ease),
            "circuit_is_street": float(profile.circuit_type in {"street", "temporary"}),
        }

    def _resolve_capabilities(self, capabilities: Optional[Any]) -> Dict[str, bool]:
        if capabilities is None:
            return {
                "race_pace_intelligence": self.enable_race_pace,
                "tire_degradation_modeling": self.enable_tire_degradation,
                "pit_strategy_simulator": self.enable_pit_strategy,
                "race_control_model": self.enable_race_control,
                "weather_aware_prediction": self.enable_weather,
            }
        if hasattr(capabilities, "race_pace_intelligence"):
            return {
                "race_pace_intelligence": bool(capabilities.race_pace_intelligence),
                "tire_degradation_modeling": bool(capabilities.tire_degradation_modeling),
                "pit_strategy_simulator": bool(capabilities.pit_strategy_simulator),
                "race_control_model": bool(capabilities.race_control_model),
                "weather_aware_prediction": bool(capabilities.weather_aware_prediction),
            }
        caps = dict(capabilities)
        return {
            "race_pace_intelligence": bool(caps.get("race_pace_intelligence", self.enable_race_pace)),
            "tire_degradation_modeling": bool(caps.get("tire_degradation_modeling", self.enable_tire_degradation)),
            "pit_strategy_simulator": bool(caps.get("pit_strategy_simulator", self.enable_pit_strategy)),
            "race_control_model": bool(caps.get("race_control_model", self.enable_race_control)),
            "weather_aware_prediction": bool(caps.get("weather_aware_prediction", self.enable_weather)),
        }

    def build_training_dataset(
        self,
        races_df: pd.DataFrame,
        qualis_df: pd.DataFrame,
        practice_sessions_by_round: Dict[int, Dict[str, pd.DataFrame]],
        train_rounds: List[int],
        stage: Optional[str] = None,
        capabilities: Optional[Any] = None,
        expected_grid_size: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Builds the training dataset across completed historical rounds.
        For each round r in train_rounds:
          - Uses only rounds < r for rolling driver/team form.
          - Uses round r's practice and qualifying sessions.
          - Target is round r's ActualFinish.

        Parameters
        ----------
        races_df : pd.DataFrame
            All completed season race results.
        qualis_df : pd.DataFrame
            All completed season qualifying results.
        practice_sessions_by_round : dict
            Mapping of round_number -> {'fp1': df, 'fp2': df, 'fp3': df}.
        train_rounds : list of int
            List of completed round numbers to include in training.

        Returns
        -------
        pd.DataFrame
            Complete training feature matrix with 'ActualFinish'.
        """
        rows = []
        profiles_by_round: Dict[int, TrackProfile] = {}
        prior_circuit_finishes: Dict[Tuple[str, str], List[float]] = {}
        caps_resolved = self._resolve_capabilities(capabilities)
        default_grid_size = (
            int(expected_grid_size)
            if (expected_grid_size is not None and int(expected_grid_size) > 0)
            else self.expected_grid_size
        )
        logger.info(f"Building training features across {len(train_rounds)} rounds: {train_rounds}")

        stage_clean = str(stage).lower().strip() if stage else None
        allowed_sessions = _STAGE_ALLOWED_WEEKEND_SESSIONS.get(stage_clean) if stage_clean else None
        is_pre_qualifying = stage_clean in _PRE_QUALIFYING_STAGES if stage_clean else False
        td_warning_tracker = TyreDegWarningTracker()

        ordered_train_rounds = sorted(int(r) for r in train_rounds)
        if ordered_train_rounds and races_df is not None and not races_df.empty and "Round" in races_df.columns:
            min_r = ordered_train_rounds[0]
            round_num_s = pd.to_numeric(races_df["Round"], errors="coerce")
            min_r_rows = races_df[round_num_s == min_r]
            min_r_year: Optional[int] = None
            if not min_r_rows.empty and "Year" in min_r_rows.columns:
                yr_vals = pd.to_numeric(min_r_rows["Year"], errors="coerce").dropna()
                if not yr_vals.empty:
                    min_r_year = int(yr_vals.min())
            elif "Year" in races_df.columns:
                yr_vals = pd.to_numeric(races_df["Year"], errors="coerce").dropna()
                if not yr_vals.empty:
                    min_r_year = int(yr_vals.min())

            pre_races = load_prior_circuit_history(
                races_df=races_df[round_num_s < min_r].copy(),
                target_year=min_r_year,
                target_round=min_r,
                root_dir=self.root_dir,
            )
            if not pre_races.empty:
                for _, pr in pre_races.iterrows():
                    if classify_race_status(pr.get("Status")) == "FINISHED":
                        p_fin = pd.to_numeric(pr.get("Position"), errors="coerce")
                        p_drv = str(pr.get("Abbreviation", "")).strip()
                        if pd.notna(p_fin) and p_drv:
                            p_raw_c = next(
                                (str(pr[c]) for c in ("Race", "EventName", "Circuit", "Track") if c in pr.index and pd.notna(pr[c])),
                                "",
                            )
                            p_ckey = TrackProfileResolver.get_profile(p_raw_c, root_dir=self.root_dir).track_key
                            prior_circuit_finishes.setdefault((p_drv, p_ckey), []).append(float(p_fin))

        for r in ordered_train_rounds:
            race = races_df[pd.to_numeric(races_df["Round"], errors="coerce") == r].copy()
            if race.empty:
                logger.warning(f"Round {r} has no race data; skipping.")
                continue

            if "Abbreviation" not in race.columns:
                if "Driver" in race.columns:
                    race["Abbreviation"] = race["Driver"]
                else:
                    raise ValueError("races_df must contain 'Abbreviation' or 'Driver' column.")
            race["Abbreviation"] = normalize_driver_series(race["Abbreviation"])
            race = filter_competing_drivers(race)
            drivers = race["Abbreviation"].dropna().unique().tolist()

            raw_weekend_sessions = practice_sessions_by_round.get(r, {})
            if allowed_sessions is not None and raw_weekend_sessions:
                weekend_sessions = {
                    k: v for k, v in raw_weekend_sessions.items() if k in allowed_sessions
                }
            else:
                weekend_sessions = raw_weekend_sessions
            practice = build_practice_features(weekend_sessions, drivers)

            round_quali = qualis_df[qualis_df["Round"] == r].copy() if (qualis_df is not None and not qualis_df.empty) else None
            quali = build_qualifying_features(round_quali, drivers)

            # Sprint features (if sprint sessions were held and available prior to cutoff)
            sq_df = weekend_sessions.get("sprint_qualifying") if weekend_sessions else None
            sr_df = weekend_sessions.get("sprint_race") if weekend_sessions else None
            sq_feats = build_sprint_qualifying_features(sq_df, drivers)
            sr_feats = build_sprint_race_features(sr_df, drivers)

            # Strict chronological cutoff: form and grid conversion computed ONLY on rounds < r
            from apexgrid.data.roster_resolver import RosterResolver
            year_val = None
            if "Year" in race.columns and race["Year"].notna().any():
                try:
                    year_val = int(pd.to_numeric(race["Year"], errors="coerce").dropna().iloc[0])
                except (TypeError, ValueError, IndexError):
                    year_val = None
            round_grid_size = (
                RosterResolver.get_expected_grid_size(year_val, r)
                if year_val is not None
                else default_grid_size
            )
            dform, tform = build_season_form(
                r, races_df, qualis_df, alpha=self.ewma_alpha, target_year=year_val
            )
            prior_races = races_df[races_df["Round"] < r]
            grid_conv_map = compute_grid_conversion_map(prior_races, expected_grid_size=round_grid_size)

            # Teammate features
            tm_quali_feats = compute_teammate_quali_gap(round_quali, drivers)
            tm_grid_feats = compute_teammate_grid_delta(
                race, drivers, grid_col="GridPosition", expected_grid_size=round_grid_size
            )
            race_team_col = "TeamName" if "TeamName" in race.columns else ("Team" if "Team" in race.columns else ("Constructor" if "Constructor" in race.columns else None))
            if race_team_col is not None:
                race_for_h2h = race[["Abbreviation", race_team_col]].rename(columns={race_team_col: "TeamName"})
            else:
                race_for_h2h = race[["Abbreviation"]].assign(TeamName="Unknown")
            tm_h2h_map = compute_rolling_teammate_h2h(prior_races, race_for_h2h)

            # Capability 1: Race Pace Intelligence
            if is_pre_qualifying:
                q_pos_map = None
            else:
                q_pos_map = {
                    d: float(quali[quali["Abbreviation"] == d]["QualifyingPosition"].iloc[0])
                    for d in drivers
                    if not quali.empty and not quali[quali["Abbreviation"] == d].empty
                }
            rp_feats = (
                build_race_pace_features(
                    weekend_sessions,
                    drivers,
                    quali_positions=q_pos_map,
                    expected_grid_size=round_grid_size
                )
                if caps_resolved["race_pace_intelligence"]
                else pd.DataFrame(columns=["Abbreviation"])
            )

            # Capability 2: Tire Degradation Modeling
            first_race = race.iloc[0]
            circuit_raw = next(
                (str(first_race[col]) for col in ("Race", "EventName")
                 if col in first_race.index and pd.notna(first_race[col])),
                f"round_{r}",
            )
            track_profile = TrackProfileResolver.get_profile(
                circuit_raw,
                root_dir=self.root_dir,
            )
            profiles_by_round[int(r)] = track_profile
            circuit_key = track_profile.track_key
            circuit_features = self._circuit_feature_values(track_profile)
            team_map = race.set_index("Abbreviation")["TeamName"].to_dict() if "TeamName" in race.columns else {}
            td_feats = (
                build_tire_degradation_features(
                    weekend_sessions,
                    drivers,
                    circuit_key=circuit_key,
                    team_map=team_map,
                    circuit_type=track_profile.circuit_type,
                    track_profile=track_profile,
                    stage=stage_clean,
                    warning_tracker=td_warning_tracker,
                )
                if caps_resolved["tire_degradation_modeling"]
                else pd.DataFrame(columns=TIRE_FEATURE_COLUMNS)
            )
            td_feats = _ensure_driver_feature_schema(
                td_feats, "Tyre degradation", columns=TIRE_FEATURE_COLUMNS
            )

            # Capability 4: Race Control Probabilities
            rc_feats = (
                build_race_control_features(
                    circuit_key=circuit_key,
                    drivers=drivers,
                    circuit_type=track_profile.circuit_type,
                    track_profile=track_profile,
                )
                if caps_resolved["race_control_model"]
                else pd.DataFrame(columns=["Abbreviation"])
            )

            # Capability 5: Weather Features
            w_feats = (
                build_weather_features(
                    drivers=drivers,
                    circuit_key=circuit_key,
                    session_weather_list=self._extract_weather_dataframes(weekend_sessions),
                    stage=stage or "after_qualifying",
                    season_races_df=races_df[races_df["Round"] < r] if "Round" in races_df.columns else None,
                )
                if caps_resolved["weather_aware_prediction"]
                else pd.DataFrame()
            )
            rp_feats = _ensure_driver_feature_schema(rp_feats, "Race pace")
            rc_feats = _ensure_driver_feature_schema(rc_feats, "Race control")
            w_feats = _ensure_driver_feature_schema(w_feats, "Weather")

            for _, rr in race.iterrows():
                drv = rr["Abbreviation"]
                team = str(rr.get("TeamName", rr.get("Team", "Unknown")))

                p = practice[practice["Abbreviation"] == drv]
                q = quali[quali["Abbreviation"] == drv]
                sq_row = sq_feats[sq_feats["Abbreviation"] == drv]
                sr_row = sr_feats[sr_feats["Abbreviation"] == drv]

                p_dict = p.iloc[0].to_dict() if not p.empty else {}
                q_dict = q.iloc[0].to_dict() if not q.empty else {}
                sq_dict = sq_row.iloc[0].to_dict() if not sq_row.empty else {}
                sr_dict = sr_row.iloc[0].to_dict() if not sr_row.empty else {}

                tm_q_row = tm_quali_feats[tm_quali_feats["Abbreviation"] == drv]
                tm_g_row = tm_grid_feats[tm_grid_feats["Abbreviation"] == drv]
                tm_q_gap = tm_q_row["teammate_quali_gap_pct"].iloc[0] if not tm_q_row.empty else np.nan
                tm_g_delta = tm_g_row["teammate_grid_delta"].iloc[0] if not tm_g_row.empty else np.nan
                tm_h2h = tm_h2h_map.get(drv, 0.50)

                rp_row = rp_feats[rp_feats["Abbreviation"] == drv]
                rp_dict = rp_row.iloc[0].to_dict() if not rp_row.empty else {}

                td_row = td_feats[td_feats["Abbreviation"] == drv]
                td_dict = td_row.iloc[0].to_dict() if not td_row.empty else {}

                rc_row = rc_feats[rc_feats["Abbreviation"] == drv]
                rc_dict = rc_row.iloc[0].to_dict() if not rc_row.empty else {}

                w_row = w_feats[w_feats["Abbreviation"] == drv]
                w_dict = w_row.iloc[0].to_dict() if not w_row.empty else {}

                race_status = classify_race_status(rr.get("Status"))
                raw_grid = pd.to_numeric(rr.get("GridPosition"), errors="coerce")
                if race_status == "DNS":
                    is_pit = 0.0
                else:
                    is_pit = (
                        1.0
                        if (pd.notna(raw_grid) and raw_grid <= 0)
                        or self._is_truthy(rr.get("is_pit_lane"))
                        or self._is_truthy(rr.get("is_pit_lane_start"))
                        else 0.0
                    )

                if is_pit == 1.0:
                    actual_grid = np.nan
                    sim_rank = float(round_grid_size)
                    effective_grid = float(round_grid_size)
                    grid_norm = 1.0
                elif race_status == "DNS" and (pd.isna(raw_grid) or raw_grid <= 0):
                    actual_grid = np.nan
                    sim_rank = np.nan
                    effective_grid = np.nan
                    grid_norm = np.nan
                elif pd.isna(raw_grid):
                    actual_grid = 12.0
                    sim_rank = 12.0
                    effective_grid = 12.0
                    grid_norm = (12.0 - 1.0) / float(max(round_grid_size - 1, 1))
                else:
                    actual_grid = float(raw_grid)
                    sim_rank = float(raw_grid)
                    effective_grid = float(raw_grid)
                    grid_norm = (float(raw_grid) - 1.0) / float(max(round_grid_size - 1, 1))

                dfv = dform.get(drv, {})
                tfv = tform.get(team, {})
                rookie_warm = min(float(round_grid_size), float(tfv["team_finish_ewma"]) + 1.0) if "team_finish_ewma" in tfv else 12.0
                rookie_quali_warm = min(float(round_grid_size), float(tfv["team_quali_ewma"]) + 1.0) if "team_quali_ewma" in tfv else rookie_warm

                conv_feat = get_conversion_features_for_grid(effective_grid, grid_conv_map, expected_grid_size=round_grid_size)

                finish = pd.to_numeric(rr.get("Position"), errors="coerce")
                dnf_target = (
                    1 if race_status == "RETIRED"
                    else 0 if race_status == "FINISHED"
                    else np.nan
                )
                q_pos_val = q_dict.get("QualifyingPosition")
                q_pos_val = float(q_pos_val) if (q_pos_val is not None and pd.notna(q_pos_val)) else np.nan
                pen_places = (
                    float(max(0.0, effective_grid - q_pos_val))
                    if (is_pit == 0.0 and pd.notna(effective_grid) and pd.notna(q_pos_val))
                    else 0.0
                )
                fp2_g = pd.to_numeric(p_dict.get("fp2_gap_pct"), errors="coerce")
                q_g = pd.to_numeric(q_dict.get("quali_gap_pct"), errors="coerce")
                tyre_quali_delta = (
                    float(fp2_g - q_g)
                    if (pd.notna(fp2_g) and pd.notna(q_g) and np.isfinite(fp2_g) and np.isfinite(q_g))
                    else np.nan
                )
                c_hist = prior_circuit_finishes.get((drv, circuit_key), [])
                if c_hist:
                    from apexgrid.features.season_features import ewma as _ewma
                    drv_circuit_hist_ewma = float(_ewma(c_hist, alpha=self.ewma_alpha))
                else:
                    drv_circuit_hist_ewma = np.nan
                if race_status == "FINISHED" and pd.notna(finish):
                    prior_circuit_finishes.setdefault((drv, circuit_key), []).append(float(finish))

                rows.append({
                    "Round": r,
                    "RaceName": next(
                        (str(rr[col]) for col in ("Race", "EventName")
                         if col in rr.index and pd.notna(rr[col])),
                        f"Round_{r}",
                    ),
                    "Abbreviation": drv,
                    "TeamName": team,
                    **circuit_features,
                    "ActualFinish": finish,
                    "RaceStatus": race_status,
                    "DNFTarget": dnf_target,
                    "PaceEligible": int(race_status == "FINISHED"),

                    "GridPosition": float(effective_grid) if pd.notna(effective_grid) else np.nan,
                    "ActualStartingGrid": actual_grid,
                    "simulation_start_rank": float(sim_rank) if pd.notna(sim_rank) else np.nan,
                    "is_pit_lane_start": float(is_pit),
                    "grid_penalty_places": pen_places,
                    "grid_vs_quali_delta": float(effective_grid - q_pos_val) if (pd.notna(effective_grid) and pd.notna(q_pos_val)) else np.nan,
                    "grid_norm": grid_norm,
                    "expected_grid_finish": conv_feat["expected_grid_finish"],
                    "grid_retention_prob": conv_feat["grid_retention_prob"],
                    "QualifyingDataAvailable": 1 if (round_quali is not None and not round_quali.empty) else 0,
                    "GridBasedComparisonAvailable": 1 if ("GridPosition" in race.columns or "grid" in race.columns) else 0,

                    "teammate_quali_gap_pct": float(tm_q_gap) if pd.notna(tm_q_gap) else np.nan,
                    "teammate_grid_delta": float(tm_g_delta) if pd.notna(tm_g_delta) else np.nan,
                    "driver_teammate_h2h_ratio": float(tm_h2h),

                    # Experimental Sprint features: supported and leakage-free, but Phase 6E showed only marginal/mixed predictive improvement.
                    "sprint_quali_pos": float(sq_dict["sprint_quali_pos"]) if pd.notna(sq_dict.get("sprint_quali_pos")) else np.nan,
                    "sprint_finish_pos": float(sr_dict["sprint_finish_pos"]) if pd.notna(sr_dict.get("sprint_finish_pos")) else np.nan,
                    "sprint_pos_delta": float(sr_dict["sprint_pos_delta"]) if pd.notna(sr_dict.get("sprint_pos_delta")) else np.nan,

                    "fp1_best_lap": p_dict.get("fp1_best_lap", np.nan),
                    "fp2_best_lap": p_dict.get("fp2_best_lap", np.nan),
                    "fp3_best_lap": p_dict.get("fp3_best_lap", np.nan),
                    "best_practice_lap": p_dict.get("best_practice_lap", np.nan),
                    "avg_practice_lap": p_dict.get("avg_practice_lap", np.nan),
                    "practice_gap_pct": p_dict.get("practice_gap_pct", np.nan),
                    "practice_rank": p_dict.get("practice_rank", np.nan),
                    "practice_laps": p_dict.get("practice_laps", 0),
                    "practice_laps_norm": p_dict.get("practice_laps_norm", 0.0),
                    "practice_sessions": p_dict.get("practice_sessions", 0),
                    "fp1_gap_pct": p_dict.get("fp1_gap_pct", np.nan),
                    "fp2_gap_pct": p_dict.get("fp2_gap_pct", np.nan),
                    "fp3_gap_pct": p_dict.get("fp3_gap_pct", np.nan),

                    "QualifyingPosition": q_pos_val,
                    "quali_pos_norm": float(
                        q_dict.get("quali_pos_norm")
                        if pd.notna(q_dict.get("quali_pos_norm"))
                        else ((q_pos_val - 1.0) / float(max(round_grid_size - 1, 1)) if pd.notna(q_pos_val) else np.nan)
                    ),
                    "quali_gap_pct": q_dict.get("quali_gap_pct", np.nan),
                    "quali_no_time": q_dict.get("quali_no_time", 1),
                    "q1_gap_pct": q_dict.get("q1_gap_pct", np.nan),
                    "q2_gap_pct": q_dict.get("q2_gap_pct", np.nan),
                    "q3_gap_pct": q_dict.get("q3_gap_pct", np.nan),

                    "avg_finish": dfv.get("avg_finish", 12.0),
                    "avg_grid": dfv.get("avg_grid", 12.0),
                    "total_points": dfv.get("total_points", 0.0),
                    "races_completed": dfv.get("races_completed", 0),
                    "recent_finish": dfv.get("recent_finish", 12.0),
                    "recent_grid": dfv.get("recent_grid", 12.0),
                    "recent_points": dfv.get("recent_points", 0.0),
                    "driver_finish_ewma": dfv.get("driver_finish_ewma", rookie_warm),
                    "driver_quali_ewma": dfv.get("driver_quali_ewma", rookie_quali_warm),
                    "driver_dnf_rate": dfv.get("driver_dnf_rate_shrunk", dfv.get("driver_dnf_rate", 0.0)),
                    "driver_circuit_history_ewma": drv_circuit_hist_ewma,

                    "team_avg_finish": tfv.get("team_avg_finish", 12.0),
                    "team_points": tfv.get("team_points", 0.0),
                    "team_finish_ewma": tfv.get("team_finish_ewma", 12.0),
                    "team_quali_ewma": tfv.get("team_quali_ewma", tfv.get("team_finish_ewma", 12.0)),
                    "team_points_rate": tfv.get("team_points_rate", 0.0),

                    # Capability 1: Race Pace Intelligence
                    "long_run_pace_gap_pct": rp_dict.get("long_run_pace_gap_pct", np.nan),
                    "clean_air_long_run_gap_pct": rp_dict.get("clean_air_long_run_gap_pct", rp_dict.get("long_run_pace_gap_pct", np.nan)),
                    "long_run_pace_rank": rp_dict.get("long_run_pace_rank", np.nan),
                    "race_pace_consistency": rp_dict.get("race_pace_consistency", np.nan),
                    "race_pace_sample_count": rp_dict.get("race_pace_sample_count", 0),
                    "long_run_stint_length": rp_dict.get("long_run_stint_length", 0),
                    "race_pace_vs_quali_delta": rp_dict.get("race_pace_vs_quali_delta", np.nan),
                    "tyre_compound_adjusted_quali_delta": tyre_quali_delta,
                    "race_pace_confidence": rp_dict.get("race_pace_confidence", 0.0),

                    # Capability 2: Tire Degradation Modeling
                    "soft_tyre_deg_rate": td_dict.get("soft_tyre_deg_rate", 0.110),
                    "medium_tyre_deg_rate": td_dict.get("medium_tyre_deg_rate", 0.065),
                    "hard_tyre_deg_rate": td_dict.get("hard_tyre_deg_rate", 0.038),
                    "estimated_tyre_deg_rate": td_dict.get("estimated_tyre_deg_rate", 0.065),
                    "compound_pace_delta": td_dict.get("compound_pace_delta", 0.65),
                    "tyre_deg_confidence": td_dict.get("tyre_deg_confidence", 0.20),

                    # Capability 3: Pit Stop Strategy Features
                    "optimal_strategy_stops": np.nan,
                    "strategy_time_loss_sec": np.nan,

                    # Capability 4: Race Control Probabilities
                    "p_safety_car": rc_dict.get("p_safety_car", 0.50),
                    "p_vsc": rc_dict.get("p_vsc", 0.40),
                    "p_red_flag": rc_dict.get("p_red_flag", 0.15),

                    # Capability 5: Weather Features
                    "air_temperature": w_dict.get("air_temperature", 23.0),
                    "track_temperature": w_dict.get("track_temperature", 35.0),
                    "humidity": w_dict.get("humidity", 60.0),
                    "wind_speed": w_dict.get("wind_speed", 3.5),
                    "rain_probability": w_dict.get("rain_probability", 0.15),
                    "wet_conditions_indicator": w_dict.get("wet_conditions_indicator", 0.0),
                    "weather_confidence": w_dict.get("weather_confidence", 0.30),
                })

        td_warning_tracker.flush()

        df = pd.DataFrame(rows)
        if df.empty:
            raise ValueError("Training dataset generation produced 0 rows.")

        if stage is not None:
            df = apply_stage_feature_mask(df, stage)

        if caps_resolved["pit_strategy_simulator"]:
            for rnd_val, rnd_group in df.groupby("Round"):
                try:
                    rnd_race = races_df[races_df["Round"] == rnd_val] if "Round" in races_df.columns else pd.DataFrame()
                    rnd_ckey = None
                    if not rnd_race.empty:
                        for c in ("Circuit", "Track", "EventName", "Race"):
                            if c in rnd_race.columns and pd.notna(rnd_race[c].iloc[0]):
                                rnd_ckey = resolve_circuit_key(str(rnd_race[c].iloc[0]))
                                break
                    is_wet_rnd = bool(
                        "wet_conditions_indicator" in rnd_group.columns
                        and pd.to_numeric(rnd_group["wet_conditions_indicator"], errors="coerce").max() >= 0.5
                    )
                    profile = profiles_by_round.get(int(rnd_val))
                    if profile is None:
                        profile = TrackProfileResolver.get_profile(
                            rnd_ckey or "unknown",
                            root_dir=self.root_dir,
                        )
                    strat_rnd = build_pit_strategy_features(
                        target_df=rnd_group,
                        total_laps=self._get_track_total_laps(
                            profile.track_key,
                            root_dir=self.root_dir,
                        ),
                        circuit_key=profile.track_key,
                        is_wet=is_wet_rnd,
                        circuit_type=profile.circuit_type,
                        track_profile=profile,
                        stage=stage_clean,
                    )
                    if not strat_rnd.empty:
                        for col in ("optimal_strategy_stops", "strategy_time_loss_sec"):
                            if col in strat_rnd.columns:
                                cmap = dict(zip(strat_rnd["Abbreviation"], strat_rnd[col]))
                                df.loc[rnd_group.index, col] = df.loc[rnd_group.index, "Abbreviation"].map(cmap)
                except Exception as exc:
                    logger.debug(f"Training pit strategy fallback for round {rnd_val}: {exc}")

        if stage is not None:
            df = apply_stage_feature_mask(df, stage)

        logger.info(f"Built training feature set: {len(df)} total driver-race samples.")
        return df

    def build_target_dataset(
        self,
        target_round: int,
        track_name: str,
        quali_df: Optional[pd.DataFrame],
        practice_sessions: Dict[str, Optional[pd.DataFrame]],
        season_races_df: Optional[pd.DataFrame] = None,
        season_qualis_df: Optional[pd.DataFrame] = None,
        penalties: Optional[Dict[str, int]] = None,
        starting_grid_df: Optional[pd.DataFrame] = None,
        stage: str = "after_qualifying",
        track_key: Optional[str] = None,
        expected_grid_size: Optional[int] = None,
        weekend_only: bool = False,
        track_profile: Optional[TrackProfile] = None,
        capabilities: Optional[Any] = None,
    ) -> pd.DataFrame:
        """
        Builds the target feature dataset for the upcoming race.
        STRICT PRE-RACE GUARANTEES:
        - NEVER includes 'ActualFinish' or any post-race data.
        - Calculates effective starting grid applying known penalties or authoritative manifest.
        - Strictly evaluates rolling form on rounds < target_round.

        Parameters
        ----------
        target_round : int
            Round number of the target race (e.g. 16 for Sepang).
        track_name : str
            Display name of the track (e.g. 'Sepang').
        quali_df : pd.DataFrame, optional
            Qualifying session results.
        practice_sessions : dict
            Mapping of 'fp1', 'fp2', 'fp3' to practice DataFrames.
        season_races_df : pd.DataFrame
            Historical completed races of the current season.
        season_qualis_df : pd.DataFrame, optional
            Historical completed qualifying sessions of the season.
        penalties : dict, optional
            Driver grid penalties (e.g. {'HAD': 5, 'COL': 15, 'LIN': 30}).
        starting_grid_df : pd.DataFrame, optional
            Authoritative starting grid DataFrame (e.g. from StartingGridRetriever).
        stage : str
            Prediction stage cutoff.

        Returns
        -------
        pd.DataFrame
            Target features with exactly expected_grid_size rows and no ActualFinish column.
        """
        effective_expected_size = expected_grid_size if (expected_grid_size is not None and expected_grid_size > 0) else self.expected_grid_size
        caps_resolved = self._resolve_capabilities(capabilities)
        logger.info(f"Building target features for {track_name} (Round {target_round}, Stage: {stage})...")

        stage_clean = str(stage).lower().strip() if stage else None
        allowed_sessions = _STAGE_ALLOWED_WEEKEND_SESSIONS.get(stage_clean) if stage_clean else None
        is_pre_qualifying = stage_clean in _PRE_QUALIFYING_STAGES if stage_clean else False
        filtered_sessions = (
            {k: v for k, v in practice_sessions.items() if k in allowed_sessions}
            if (allowed_sessions is not None and practice_sessions)
            else practice_sessions
        )

        has_actual_qualifying = (quali_df is not None and not quali_df.empty)
        if has_actual_qualifying:
            q_sess = quali_df.copy()
            if "Abbreviation" not in q_sess.columns:
                if "Driver" in q_sess.columns:
                    q_sess["Abbreviation"] = q_sess["Driver"]
                else:
                    raise ValueError("quali_df must contain 'Abbreviation' or 'Driver' column.")
            q_sess["Abbreviation"] = normalize_driver_series(q_sess["Abbreviation"])
        elif starting_grid_df is not None and not starting_grid_df.empty:
            q_sess = starting_grid_df.copy()
            if "Abbreviation" not in q_sess.columns:
                if "Driver" in q_sess.columns:
                    q_sess["Abbreviation"] = q_sess["Driver"]
                else:
                    raise ValueError("starting_grid_df must contain 'Abbreviation' or 'Driver' column.")
            q_sess["Abbreviation"] = normalize_driver_series(q_sess["Abbreviation"])
        elif weekend_only and filtered_sessions:
            # Build provisional lineup from stage-filtered weekend practice sessions when qualifying is unpublished
            driver_best: Dict[str, Tuple[float, str]] = {}
            for s_df in (filtered_sessions or {}).values():
                if s_df is None or s_df.empty:
                    continue
                s_copy = s_df.copy()
                if "Abbreviation" not in s_copy.columns and "Driver" in s_copy.columns:
                    s_copy["Abbreviation"] = s_copy["Driver"]
                if "Abbreviation" not in s_copy.columns:
                    continue
                s_copy["Abbreviation"] = normalize_driver_series(s_copy["Abbreviation"])
                s_copy = filter_competing_drivers(s_copy)
                team_col = "TeamName" if "TeamName" in s_copy.columns else ("Team" if "Team" in s_copy.columns else None)
                has_lt_sec = "LapTimeSeconds" in s_copy.columns
                has_lt_raw = "LapTime" in s_copy.columns
                has_deleted = "Deleted" in s_copy.columns
                has_pit_in = "PitInTime" in s_copy.columns
                has_pit_out = "PitOutTime" in s_copy.columns
                has_compound = "Compound" in s_copy.columns
                for _, srow in s_copy.iterrows():
                    abbr = str(srow.get("Abbreviation", "")).strip()
                    if not abbr:
                        continue
                    team_val = str(srow.get(team_col, "Unknown")) if team_col else "Unknown"
                    is_deleted = has_deleted and str(srow.get("Deleted", "")).strip().lower() in {"true", "1", "yes"}
                    is_pit = (has_pit_in and pd.notna(srow.get("PitInTime"))) or (has_pit_out and pd.notna(srow.get("PitOutTime")))
                    if is_deleted or is_pit:
                        best_lt = float("inf")
                    else:
                        lt_val = pd.to_numeric(srow.get("LapTimeSeconds"), errors="coerce") if has_lt_sec else np.nan
                        if pd.isna(lt_val) and has_lt_raw:
                            lt_val = timedelta_to_seconds(srow.get("LapTime"))
                        if pd.notna(lt_val) and np.isfinite(lt_val):
                            comp = str(srow.get("Compound", "MEDIUM")).upper().strip() if has_compound else "MEDIUM"
                            comp_delta = COMPOUND_PACE_DELTAS.get(comp, 0.0)
                            best_lt = float(lt_val) - comp_delta
                        else:
                            best_lt = float("inf")
                    if abbr not in driver_best or best_lt < driver_best[abbr][0]:
                        prev_team = driver_best[abbr][1] if abbr in driver_best and driver_best[abbr][1] != "Unknown" else team_val
                        driver_best[abbr] = (best_lt, team_val if team_val != "Unknown" else prev_team)
            if not driver_best:
                raise ValueError(f"Target qualifying or starting grid data is required for {track_name}.")
            ordered = sorted(driver_best.items(), key=lambda kv: (kv[1][0], kv[0]))
            q_sess = pd.DataFrame([
                {
                    "Abbreviation": abbr,
                    "TeamName": meta[1],
                    "Position": idx,
                    "provisional_grid_position": float(idx),
                }
                for idx, (abbr, meta) in enumerate(ordered, start=1)
            ])
        else:
            raise ValueError(f"Target qualifying or starting grid data is required for {track_name}.")

        q = q_sess.copy()
        q = filter_competing_drivers(q)
        pos_col = "Position" if "Position" in q.columns else "QualifyingPosition"
        if pos_col in q.columns:
            q["Position"] = pd.to_numeric(q[pos_col], errors="coerce")
        else:
            q["Position"] = np.nan

        if has_actual_qualifying:
            q = q.dropna(subset=["Abbreviation", "Position"]).drop_duplicates("Abbreviation")
        else:
            # When qualifying session was not held, retain all physical starting grid entrants
            # Do not drop rows because qualifying Position is NaN
            q = q.dropna(subset=["Abbreviation"]).drop_duplicates("Abbreviation")

        if starting_grid_df is not None and not starting_grid_df.empty:
            q_grid = starting_grid_df.copy()
            if "Abbreviation" not in q_grid.columns:
                if "Driver" in q_grid.columns:
                    q_grid["Abbreviation"] = q_grid["Driver"]
                else:
                    raise ValueError("starting_grid_df must contain 'Abbreviation' or 'Driver' column.")
            q_grid["Abbreviation"] = normalize_driver_series(q_grid["Abbreviation"])
            q_grid = filter_competing_drivers(q_grid)
            q_grid = q_grid.dropna(subset=["Abbreviation"]).drop_duplicates(subset=["Abbreviation"])
        else:
            penalties = penalties or {}
            q_grid = resolve_fia_starting_grid(q, penalties=penalties, expected_grid_size=effective_expected_size)
            q_grid = filter_competing_drivers(q_grid)

        if len(q_grid) != effective_expected_size:
            logger.warning(
                f"Starting grid lineup has {len(q_grid)} drivers (expected {effective_expected_size})."
            )

        grid_lookup = {}
        for _, grow in q_grid.iterrows():
            d = grow["Abbreviation"]
            grid_lookup[d] = grow.to_dict()

        drivers = q_grid["Abbreviation"].tolist()
        q_grid_team_col = "TeamName" if "TeamName" in q_grid.columns else ("Team" if "Team" in q_grid.columns else None)
        q_sess_team_col = "TeamName" if "TeamName" in q_sess.columns else ("Team" if "Team" in q_sess.columns else None)
        if q_grid_team_col is not None:
            team_map = q_grid.set_index("Abbreviation")[q_grid_team_col].to_dict()
        elif q_sess_team_col is not None:
            team_map = q_sess.set_index("Abbreviation")[q_sess_team_col].to_dict()
        else:
            team_map = {}

        practice = build_practice_features(filtered_sessions, drivers)
        # If qualifying occurred, compute actual qualifying features; otherwise return neutral features
        quali_feats = build_qualifying_features(q_sess if has_actual_qualifying else None, drivers)

        # Sprint features (if sprint sessions were held and available prior to stage cutoff)
        sq_df = filtered_sessions.get("sprint_qualifying") if filtered_sessions else None
        sr_df = filtered_sessions.get("sprint_race") if filtered_sessions else None
        sq_feats = build_sprint_qualifying_features(sq_df, drivers)
        sr_feats = build_sprint_race_features(sr_df, drivers)

        target_year_val = None
        if season_races_df is not None and not season_races_df.empty and "Year" in season_races_df.columns:
            yr_nums = pd.to_numeric(season_races_df["Year"], errors="coerce").dropna()
            if not yr_nums.empty:
                target_year_val = int(yr_nums.max())

        # Strict chronological form and grid conversion up to Round < target_round
        if not weekend_only and season_races_df is not None and not season_races_df.empty:
            dform, tform = build_season_form(
                target_round,
                season_races_df,
                season_qualis_df,
                alpha=self.ewma_alpha,
                target_year=target_year_val,
            )
            prior_target_races = season_races_df[season_races_df["Round"] < target_round]
            target_conv_map = compute_grid_conversion_map(prior_target_races, expected_grid_size=effective_expected_size)
        else:
            dform, tform = {}, {}
            prior_target_races = pd.DataFrame()
            target_conv_map = {}

        # Teammate features
        # If qualifying occurred, compute teammate qualifying gap; otherwise leave neutral/NaN
        tm_quali_feats = compute_teammate_quali_gap(q if has_actual_qualifying else None, drivers)
        grid_col_for_tm = "ActualStartingGrid" if "ActualStartingGrid" in q_grid.columns else "GridPosition"
        tm_grid_feats = compute_teammate_grid_delta(
            q_grid, drivers, grid_col=grid_col_for_tm, expected_grid_size=effective_expected_size
        )
        if has_actual_qualifying and not q.empty:
            q_for_tm = q
        elif q_grid_team_col is not None:
            q_for_tm = q_grid[["Abbreviation", q_grid_team_col]].rename(columns={q_grid_team_col: "TeamName"})
        else:
            q_for_tm = q_grid[["Abbreviation"]].assign(TeamName="Unknown")
        tm_h2h_map = compute_rolling_teammate_h2h(prior_target_races, q_for_tm)

        # Capability 1: Race Pace Intelligence
        if has_actual_qualifying and not is_pre_qualifying and not q.empty:
            q_pos_map = {
                d: float(q[q["Abbreviation"] == d]["Position"].iloc[0])
                for d in drivers
                if not q[q["Abbreviation"] == d].empty and pd.notna(q[q["Abbreviation"] == d]["Position"].iloc[0])
            }
        else:
            q_pos_map = None
        rp_feats = (
            build_race_pace_features(
                filtered_sessions,
                drivers,
                quali_positions=q_pos_map,
                expected_grid_size=effective_expected_size
            )
            if caps_resolved["race_pace_intelligence"]
            else pd.DataFrame(columns=["Abbreviation"])
        )

        resolved_profile = track_profile or TrackProfileResolver.get_profile(
            resolve_circuit_key(track_key) or resolve_circuit_key(track_name) or track_key or track_name,
            root_dir=self.root_dir,
        )
        canonical_key = resolved_profile.track_key
        circuit_features = self._circuit_feature_values(resolved_profile)

        circuit_hist_map: Dict[str, float] = {}
        if not weekend_only:
            from apexgrid.features.season_features import ewma as _ewma
            combined_hist = load_prior_circuit_history(
                races_df=prior_target_races if not prior_target_races.empty else None,
                target_year=target_year_val,
                target_round=target_round,
                root_dir=self.root_dir,
            )
            if not combined_hist.empty:
                c_col = next((c for c in ("Circuit", "Track", "EventName", "Race") if c in combined_hist.columns), None)
                if c_col is not None:
                    matched = combined_hist[
                        combined_hist[c_col].astype(str).apply(lambda v: resolve_circuit_key(v, root_dir=self.root_dir) == canonical_key)
                    ].copy()
                    for c_drv, c_grp in matched.groupby("Abbreviation"):
                        fin_vals = pd.to_numeric(c_grp.get("Position"), errors="coerce").dropna().tolist()
                        if "Status" in c_grp.columns:
                            fin_vals = [
                                float(p) for p, st in zip(
                                    pd.to_numeric(c_grp["Position"], errors="coerce"),
                                    c_grp["Status"],
                                )
                                if pd.notna(p) and classify_race_status(st) == "FINISHED"
                            ]
                        if fin_vals:
                            circuit_hist_map[str(c_drv)] = float(
                                _ewma(fin_vals, alpha=self.ewma_alpha)
                            )

        # Capability 2: Tire Degradation Modeling
        td_target_tracker = TyreDegWarningTracker()
        td_feats = (
            build_tire_degradation_features(
                filtered_sessions,
                drivers,
                circuit_key=canonical_key,
                team_map=team_map,
                circuit_type=resolved_profile.circuit_type,
                track_profile=resolved_profile,
                stage=stage_clean,
                warning_tracker=td_target_tracker,
            )
            if caps_resolved["tire_degradation_modeling"]
            else pd.DataFrame(columns=TIRE_FEATURE_COLUMNS)
        )
        td_target_tracker.flush()
        td_feats = _ensure_driver_feature_schema(
            td_feats, "Tyre degradation", columns=TIRE_FEATURE_COLUMNS
        )

        # Capability 4: Race Control Probabilities
        rc_feats = (
            build_race_control_features(
                circuit_key=canonical_key,
                drivers=drivers,
                circuit_type=resolved_profile.circuit_type,
                track_profile=resolved_profile,
            )
            if caps_resolved["race_control_model"]
            else pd.DataFrame(columns=["Abbreviation"])
        )

        # Capability 5: Weather Features
        w_feats = (
            build_weather_features(
                drivers=drivers,
                circuit_key=canonical_key,
                session_weather_list=self._extract_weather_dataframes(filtered_sessions),
                stage=stage,
                season_races_df=(
                    season_races_df[season_races_df["Round"] < target_round]
                    if season_races_df is not None and not season_races_df.empty and "Round" in season_races_df.columns
                    else season_races_df
                ),
            )
            if caps_resolved["weather_aware_prediction"]
            else pd.DataFrame()
        )
        rp_feats = _ensure_driver_feature_schema(rp_feats, "Race pace")
        rc_feats = _ensure_driver_feature_schema(rc_feats, "Race control")
        w_feats = _ensure_driver_feature_schema(w_feats, "Weather")

        rows = []
        for drv in drivers:
            p = practice[practice["Abbreviation"] == drv]
            qq = quali_feats[quali_feats["Abbreviation"] == drv]
            sq_row = sq_feats[sq_feats["Abbreviation"] == drv]
            sr_row = sr_feats[sr_feats["Abbreviation"] == drv]

            p_dict = p.iloc[0].to_dict() if not p.empty else {}
            q_dict = qq.iloc[0].to_dict() if not qq.empty else {}
            sq_dict = sq_row.iloc[0].to_dict() if not sq_row.empty else {}
            sr_dict = sr_row.iloc[0].to_dict() if not sr_row.empty else {}

            rp_row = rp_feats[rp_feats["Abbreviation"] == drv] if not rp_feats.empty else pd.DataFrame()
            td_row = td_feats[td_feats["Abbreviation"] == drv] if not td_feats.empty else pd.DataFrame()
            rc_row = rc_feats[rc_feats["Abbreviation"] == drv] if not rc_feats.empty else pd.DataFrame()
            w_row = w_feats[w_feats["Abbreviation"] == drv] if not w_feats.empty else pd.DataFrame()

            rp_dict = rp_row.iloc[0].to_dict() if not rp_row.empty else {}
            td_dict = td_row.iloc[0].to_dict() if not td_row.empty else {}
            rc_dict = rc_row.iloc[0].to_dict() if not rc_row.empty else {}
            w_dict = w_row.iloc[0].to_dict() if not w_row.empty else {}

            tm_q_row = tm_quali_feats[tm_quali_feats["Abbreviation"] == drv]
            tm_g_row = tm_grid_feats[tm_grid_feats["Abbreviation"] == drv]
            tm_q_gap = tm_q_row["teammate_quali_gap_pct"].iloc[0] if not tm_q_row.empty else np.nan
            tm_g_delta = tm_g_row["teammate_grid_delta"].iloc[0] if not tm_g_row.empty else np.nan
            tm_h2h = tm_h2h_map.get(drv, 0.50)

            team = str(team_map.get(drv, "Unknown"))
            dfv = dform.get(drv, {})
            tfv = tform.get(team, {})

            g_info = grid_lookup.get(drv, {})
            actual_grid = g_info.get("ActualStartingGrid", g_info.get("GridPosition"))
            sim_rank = g_info.get("simulation_start_rank", actual_grid)
            is_pit = float(g_info.get("is_pit_lane_start", 0))
            if is_pit == 0.0 and pd.notna(actual_grid) and float(actual_grid) <= 0:
                is_pit = 1.0
            raw_status = g_info.get("StartingGridStatus")
            status = (
                str(raw_status)
                if raw_status is not None and pd.notna(raw_status) and str(raw_status).strip()
                else "CLASSIFIED"
            )
            pen_places = float(g_info.get("grid_penalty_places", g_info.get("GridPenalty", 0)))
            delta = float(g_info.get("grid_vs_quali_delta", 0))

            if is_pit == 1.0 or pd.isna(actual_grid):
                effective_grid = float(sim_rank) if pd.notna(sim_rank) else float(effective_expected_size)
                actual_grid_val = np.nan
            else:
                effective_grid = float(actual_grid)
                actual_grid_val = float(actual_grid)

            quali_pos = q_dict.get("QualifyingPosition")
            quali_pos = float(quali_pos) if (quali_pos is not None and pd.notna(quali_pos)) else np.nan
            conv_feat = get_conversion_features_for_grid(effective_grid, target_conv_map, expected_grid_size=effective_expected_size)
            grid_norm_val = (effective_grid - 1.0) / float(max(effective_expected_size - 1, 1))

            rows.append({
                "Round": target_round,
                "RaceName": track_name,
                "Abbreviation": drv,
                "TeamName": team,
                **circuit_features,

                # STRICT PRE-RACE: ActualFinish is intentionally excluded!

                "GridPosition": effective_grid,
                "ActualStartingGrid": actual_grid_val,
                "simulation_start_rank": float(sim_rank) if pd.notna(sim_rank) else effective_grid,
                "is_pit_lane_start": is_pit,
                "StartingGridStatus": status,
                "GridPenalty": int(pen_places),
                "grid_penalty_places": pen_places,
                "grid_vs_quali_delta": delta,
                "grid_norm": grid_norm_val,
                "expected_grid_finish": conv_feat["expected_grid_finish"],
                "grid_retention_prob": conv_feat["grid_retention_prob"],
                "QualifyingDataAvailable": 1 if (has_actual_qualifying and not is_pre_qualifying) else 0,
                "GridBasedComparisonAvailable": 1 if (starting_grid_df is not None and not starting_grid_df.empty) else 0,

                "teammate_quali_gap_pct": float(tm_q_gap) if pd.notna(tm_q_gap) else np.nan,
                "teammate_grid_delta": float(tm_g_delta) if pd.notna(tm_g_delta) else np.nan,
                "driver_teammate_h2h_ratio": float(tm_h2h),

                # Experimental Sprint features: supported and leakage-free, but Phase 6E showed only marginal/mixed predictive improvement.
                "sprint_quali_pos": float(sq_dict["sprint_quali_pos"]) if pd.notna(sq_dict.get("sprint_quali_pos")) else np.nan,
                "sprint_finish_pos": float(sr_dict["sprint_finish_pos"]) if pd.notna(sr_dict.get("sprint_finish_pos")) else np.nan,
                "sprint_pos_delta": float(sr_dict["sprint_pos_delta"]) if pd.notna(sr_dict.get("sprint_pos_delta")) else np.nan,

                "fp1_best_lap": p_dict.get("fp1_best_lap", np.nan),
                "fp2_best_lap": p_dict.get("fp2_best_lap", np.nan),
                "fp3_best_lap": p_dict.get("fp3_best_lap", np.nan),
                "best_practice_lap": p_dict.get("best_practice_lap", np.nan),
                "avg_practice_lap": p_dict.get("avg_practice_lap", np.nan),
                "practice_gap_pct": p_dict.get("practice_gap_pct", np.nan),
                "practice_rank": p_dict.get("practice_rank", np.nan),
                "practice_laps": p_dict.get("practice_laps", 0),
                "practice_laps_norm": p_dict.get("practice_laps_norm", 0.0),
                "practice_sessions": p_dict.get("practice_sessions", 0),
                "fp1_gap_pct": p_dict.get("fp1_gap_pct", np.nan),
                "fp2_gap_pct": p_dict.get("fp2_gap_pct", np.nan),
                "fp3_gap_pct": p_dict.get("fp3_gap_pct", np.nan),

                "QualifyingPosition": quali_pos,
                "quali_pos_norm": (
                    (quali_pos - 1.0) / float(max(effective_expected_size - 1, 1))
                    if pd.notna(quali_pos)
                    else np.nan
                ),
                "quali_gap_pct": q_dict.get("quali_gap_pct", np.nan),
                "quali_no_time": q_dict.get("quali_no_time", 1),
                "q1_gap_pct": q_dict.get("q1_gap_pct", np.nan),
                "q2_gap_pct": q_dict.get("q2_gap_pct", np.nan),
                "q3_gap_pct": q_dict.get("q3_gap_pct", np.nan),

                "avg_finish": dfv.get("avg_finish", 12.0),
                "avg_grid": dfv.get("avg_grid", 12.0),
                "total_points": dfv.get("total_points", 0.0),
                "races_completed": dfv.get("races_completed", 0),
                "recent_finish": dfv.get("recent_finish", 12.0),
                "recent_grid": dfv.get("recent_grid", 12.0),
                "recent_points": dfv.get("recent_points", 0.0),
                "driver_finish_ewma": dfv.get("driver_finish_ewma", min(22.0, float(tfv["team_finish_ewma"]) + 1.0) if "team_finish_ewma" in tfv else 12.0),
                "driver_quali_ewma": dfv.get("driver_quali_ewma", min(22.0, float(tfv.get("team_quali_ewma", tfv["team_finish_ewma"])) + 1.0) if "team_finish_ewma" in tfv else 12.0),
                "driver_dnf_rate": dfv.get("driver_dnf_rate_shrunk", dfv.get("driver_dnf_rate", 0.0)),
                "driver_circuit_history_ewma": circuit_hist_map.get(drv, np.nan),

                "team_avg_finish": tfv.get("team_avg_finish", 12.0),
                "team_points": tfv.get("team_points", 0.0),
                "team_finish_ewma": tfv.get("team_finish_ewma", 12.0),
                "team_quali_ewma": tfv.get("team_quali_ewma", tfv.get("team_finish_ewma", 12.0)),
                "team_points_rate": tfv.get("team_points_rate", 0.0),

                # Capability 1: Race Pace Intelligence
                "long_run_pace_gap_pct": rp_dict.get("long_run_pace_gap_pct", np.nan),
                "clean_air_long_run_gap_pct": rp_dict.get("clean_air_long_run_gap_pct", rp_dict.get("long_run_pace_gap_pct", np.nan)),
                "long_run_pace_rank": rp_dict.get("long_run_pace_rank", np.nan),
                "race_pace_consistency": rp_dict.get("race_pace_consistency", np.nan),
                "race_pace_sample_count": rp_dict.get("race_pace_sample_count", 0),
                "long_run_stint_length": rp_dict.get("long_run_stint_length", 0),
                "race_pace_vs_quali_delta": rp_dict.get("race_pace_vs_quali_delta", np.nan),
                "tyre_compound_adjusted_quali_delta": (
                    float(pd.to_numeric(p_dict.get("fp2_gap_pct"), errors="coerce") - pd.to_numeric(q_dict.get("quali_gap_pct"), errors="coerce"))
                    if (
                        pd.notna(pd.to_numeric(p_dict.get("fp2_gap_pct"), errors="coerce"))
                        and pd.notna(pd.to_numeric(q_dict.get("quali_gap_pct"), errors="coerce"))
                        and np.isfinite(float(pd.to_numeric(p_dict.get("fp2_gap_pct"), errors="coerce")))
                        and np.isfinite(float(pd.to_numeric(q_dict.get("quali_gap_pct"), errors="coerce")))
                    )
                    else np.nan
                ),
                "race_pace_confidence": rp_dict.get("race_pace_confidence", 0.0),

                # Capability 2: Tire Degradation Modeling
                "soft_tyre_deg_rate": td_dict.get("soft_tyre_deg_rate", 0.110),
                "medium_tyre_deg_rate": td_dict.get("medium_tyre_deg_rate", 0.065),
                "hard_tyre_deg_rate": td_dict.get("hard_tyre_deg_rate", 0.038),
                "estimated_tyre_deg_rate": td_dict.get("estimated_tyre_deg_rate", 0.065),
                "compound_pace_delta": td_dict.get("compound_pace_delta", 0.65),
                "tyre_deg_confidence": td_dict.get("tyre_deg_confidence", 0.20),

                # Capability 3: Pit Stop Strategy Features (defaults, will be refined below if enabled)
                "optimal_strategy_stops": np.nan,
                "strategy_time_loss_sec": np.nan,

                # Capability 4: Race Control Probabilities
                "p_safety_car": rc_dict.get("p_safety_car", 0.50),
                "p_vsc": rc_dict.get("p_vsc", 0.40),
                "p_red_flag": rc_dict.get("p_red_flag", 0.15),

                # Capability 5: Weather Features
                "air_temperature": w_dict.get("air_temperature", 23.0),
                "track_temperature": w_dict.get("track_temperature", 35.0),
                "humidity": w_dict.get("humidity", 60.0),
                "wind_speed": w_dict.get("wind_speed", 3.5),
                "rain_probability": w_dict.get("rain_probability", 0.15),
                "wet_conditions_indicator": w_dict.get("wet_conditions_indicator", 0.0),
                "weather_confidence": w_dict.get("weather_confidence", 0.30),
            })

        target_df = pd.DataFrame(rows)
        if stage is not None:
            target_df = apply_stage_feature_mask(target_df, stage)

        defaulted_groups: List[str] = []
        if not caps_resolved["tire_degradation_modeling"] or td_feats.empty:
            defaulted_groups.append("tyre_degradation")
        if rc_feats.empty:
            defaulted_groups.append("race_control")
        if not caps_resolved["weather_aware_prediction"] or w_feats.empty:
            defaulted_groups.append("weather")

        # Capability 3: Grid Strategy Simulation
        try:
            is_wet_target = bool(
                "wet_conditions_indicator" in target_df.columns
                and pd.to_numeric(target_df["wet_conditions_indicator"], errors="coerce").max() >= 0.5
            )
            strat_df = (
                build_pit_strategy_features(
                    target_df=target_df,
                    total_laps=resolved_profile.laps,
                    circuit_key=canonical_key,
                    is_wet=is_wet_target,
                    circuit_type=resolved_profile.circuit_type,
                    track_profile=resolved_profile,
                    stage=stage_clean,
                )
                if caps_resolved["pit_strategy_simulator"]
                else pd.DataFrame()
            )
            if not strat_df.empty:
                for col in ["optimal_strategy_stops", "strategy_time_loss_sec", "recommended_strategy", "alternative_strategy", "strategy_delta_seconds", "strategy_confidence"]:
                    if col in strat_df.columns:
                        col_map = dict(zip(strat_df["Abbreviation"], strat_df[col]))
                        target_df[col] = target_df["Abbreviation"].map(col_map)
            else:
                defaulted_groups.append("pit_strategy")
        except Exception as e:
            defaulted_groups.append("pit_strategy")
            logger.warning(f"Error simulating pit stop strategy features (using prior defaults): {e}")

        if defaulted_groups:
            unique_defaults = sorted(set(defaulted_groups))
            target_df.attrs["telemetry_fallbacks"] = unique_defaults
            logger.warning(
                f"Telemetry/capability fallbacks active for {track_name}: {', '.join(unique_defaults)}"
            )
        else:
            target_df.attrs["telemetry_fallbacks"] = []

        # Attach legitimate pre-qualifying provisional grid predictions for downstream blending
        # (Preserves strict temporal stage mask on official GridPosition and QualifyingPosition)
        stage_clean = str(stage).lower().strip() if stage else ""
        if stage_clean in _PRE_QUALIFYING_STAGES:
            # Never leak actual qualifying session results (with Q1/Q2/Q3) into pre-qualifying stages;
            # only accept provisional predictions or weekend-only practice rankings.
            has_real_quali_cols = (
                quali_df is not None
                and not quali_df.empty
                and any(c in quali_df.columns for c in ("Q1", "Q2", "Q3"))
            )
            prov_src = (
                quali_df
                if (quali_df is not None and not quali_df.empty and not has_real_quali_cols)
                else (q_sess if (weekend_only and "provisional_grid_position" in q_sess.columns) else None)
            )
            if prov_src is not None and not prov_src.empty:
                pos_col = (
                    "provisional_grid_position"
                    if "provisional_grid_position" in prov_src.columns
                    else ("Position" if "Position" in prov_src.columns else "QualifyingPosition")
                )
                abbr_col = "Abbreviation" if "Abbreviation" in prov_src.columns else ("Driver" if "Driver" in prov_src.columns else None)
                if pos_col in prov_src.columns and abbr_col is not None:
                    norm_abbr = normalize_driver_series(prov_src[abbr_col])
                    q_map = dict(zip(norm_abbr, pd.to_numeric(prov_src[pos_col], errors="coerce")))
                    target_df["provisional_grid_position"] = target_df["Abbreviation"].map(q_map)

        if weekend_only:
            # Completely strip out all historical multi-race rolling form & EWMA metrics
            for h_col in HISTORICAL_FORM_FEATURES:
                if h_col in target_df.columns:
                    target_df.drop(columns=[h_col], inplace=True)

        if "ActualFinish" in target_df.columns:
            raise AssertionError("LEAKAGE DETECTED: ActualFinish found in target dataset!")

        if stage is not None:
            target_df = apply_stage_feature_mask(target_df, stage)

        stage_clean = str(stage or "after_qualifying").lower().strip()
        if stage_clean == "after_sprint":
            stage_clean = "after_sprint_race"
        outcome_columns = set(target_df.columns) & _TARGET_OUTCOME_COLUMNS
        if stage_clean != "post_race" and outcome_columns:
            raise ValueError(
                f"Target race outcome columns are forbidden at stage '{stage_clean}': "
                f"{sorted(outcome_columns)}"
            )
        unexpected_columns = set(target_df.columns) - _known_generated_features() - _TARGET_METADATA_COLUMNS
        if unexpected_columns:
            raise ValueError(
                f"Unexpected target feature output columns: {sorted(unexpected_columns)}"
            )
        active_feature_cols = [
            col for col in target_df.columns
            if col in _known_generated_features() and target_df[col].notna().any()
        ]
        validate_stage_feature_contract(target_df, stage_clean, active_feature_cols, weekend_only=weekend_only)

        if target_df.empty or len(target_df) > effective_expected_size:
            raise ValueError(
                f"Target feature count is {len(target_df)} (expected 1..{effective_expected_size}) "
                f"for {track_name}."
            )
        if len(target_df) < effective_expected_size:
            logger.warning(
                f"Target feature count is {len(target_df)} (< expected {effective_expected_size}) "
                f"for {track_name}; proceeding with available active/confirmed entrants."
            )

        logger.info(f"Target dataset built successfully for {track_name}: {len(target_df)} drivers.")
        return target_df
