"""
Race Pace Intelligence Feature Module
======================================
Extracts representative multi-lap long-run stints from practice session telemetry,
filters out in/out/abnormal laps, estimates fuel-corrected pace, and calculates
long-run race pace features for Formula 1 race prediction.
"""

from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import pandas as pd

from apexgrid.utils.driver_mapping import normalize_driver, normalize_driver_series
from apexgrid.utils.timing import timedelta_to_seconds
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("race_pace")

# Compound pace deltas in seconds relative to Medium baseline (0.0s)
COMPOUND_PACE_DELTAS: Dict[str, float] = {
    "SOFT": -0.65,
    "MEDIUM": 0.0,
    "HARD": 0.55,
    "INTERMEDIATE": 3.50,
    "WET": 7.50,
    "UNKNOWN": 0.0,
}

# Twilight/representativeness session weights (FP2/Sprint Race match race dusk conditions)
SESSION_WEIGHTS: Dict[str, float] = {
    "sprint_race": 1.0,
    "fp2": 1.0,
    "fp3": 0.60,
    "fp1": 0.45,
}


def extract_stints_from_laps(
    laps_df: pd.DataFrame,
    min_consecutive_laps: int = 4,
    max_lap_time_multiplier: float = 1.12,
    fuel_correction_per_lap: float = 0.035,
) -> List[Dict[str, Any]]:
    """
    Extracts valid multi-lap stints from session lap data for a driver or session.
    Filters out:
    - In-laps (PitInTime or flag)
    - Out-laps (PitOutTime or flag)
    - Deleted laps (Deleted == True)
    - Unrepresentative or anomalous laps (> max_lap_time_multiplier * median stint time)

    Parameters
    ----------
    laps_df : pd.DataFrame
        DataFrame of session laps containing at minimum:
        ['Driver' or 'Abbreviation', 'LapTime' or 'LapTimeSeconds', 'Stint', 'Compound']
    min_consecutive_laps : int
        Minimum clean laps required for a stint to qualify as a representative long-run.
    max_lap_time_multiplier : float
        Laps exceeding this multiple of the stint median are filtered out as anomalous.
    fuel_correction_per_lap : float
        Estimated seconds gained per lap as fuel is burned off during a stint.

    Returns
    -------
    list of dict
        List of extracted valid stint dictionaries.
    """
    if laps_df is None or laps_df.empty:
        return []

    df = laps_df.copy()

    # Standardize driver abbreviation
    driver_col = "Abbreviation" if "Abbreviation" in df.columns else ("Driver" if "Driver" in df.columns else None)
    if driver_col is None:
        return []
    df["Abbreviation"] = normalize_driver_series(df[driver_col])

    # Standardize lap time to seconds
    if "LapTimeSeconds" not in df.columns:
        if "LapTime" in df.columns:
            df["LapTimeSeconds"] = df["LapTime"].apply(timedelta_to_seconds)
        elif "LapSeconds" in df.columns:
            df["LapTimeSeconds"] = df["LapSeconds"].apply(timedelta_to_seconds)
        else:
            return []
    else:
        df["LapTimeSeconds"] = df["LapTimeSeconds"].apply(timedelta_to_seconds)

    # Exclude non-positive or unrealistically short lap times (< 50 seconds for F1 circuits)
    df = df[df["LapTimeSeconds"] > 50.0].copy()
    if df.empty:
        return []

    # Exclude deleted laps
    if "Deleted" in df.columns:
        deleted = df["Deleted"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        df = df.loc[~deleted]

    # Stint grouping column (fill NaNs inside existing columns so laps are not dropped by groupby)
    if "Stint" not in df.columns:
        df["Stint"] = 1
    else:
        df["Stint"] = df["Stint"].fillna(1)

    if "Compound" not in df.columns:
        df["Compound"] = "UNKNOWN"
    else:
        df["Compound"] = df["Compound"].fillna("UNKNOWN")

    stints = []

    # Group by driver, session (if available), stint number, and compound
    group_cols = ["Abbreviation", "Session", "Stint", "Compound"] if "Session" in df.columns else ["Abbreviation", "Stint", "Compound"]
    for group_key, group in df.groupby(group_cols):
        if "Session" in df.columns:
            drv, _sess, stint_no, compound = group_key
            sess_name = str(_sess).lower().strip()
        else:
            drv, stint_no, compound = group_key
            sess_name = ""
        # Sort chronologically by lap number
        lap_col = "LapNumber" if "LapNumber" in group.columns else None
        if lap_col:
            group = group.sort_values(lap_col).reset_index(drop=True)
        else:
            group = group.reset_index(drop=True)

        # Exclude pit-in and pit-out laps if indicators are present
        clean_mask = pd.Series(True, index=group.index)
        if "PitOutTime" in group.columns:
            clean_mask &= group["PitOutTime"].isna()
        if "PitInTime" in group.columns:
            clean_mask &= group["PitInTime"].isna()

        clean_laps = group[clean_mask].copy()
        if len(clean_laps) < min_consecutive_laps:
            continue

        # Filter anomalous laps using median threshold
        med_lap = clean_laps["LapTimeSeconds"].median()
        valid_laps = clean_laps[clean_laps["LapTimeSeconds"] <= med_lap * max_lap_time_multiplier].copy()

        if len(valid_laps) < min_consecutive_laps:
            continue

        raw_times = valid_laps["LapTimeSeconds"].values
        n_laps = len(raw_times)

        # Clean-air subset: exclude non-green TrackStatus and slow traffic-affected laps (> 1.035 * median)
        ca_mask = pd.Series(True, index=valid_laps.index)
        if "TrackStatus" in valid_laps.columns:
            ts_str = valid_laps["TrackStatus"].astype(str).str.strip()
            ca_mask &= valid_laps["TrackStatus"].isna() | ts_str.isin({"", "1", "1.0", "nan", "None"})
        if "IsAccurate" in valid_laps.columns:
            acc_mask = ca_mask & valid_laps["IsAccurate"].fillna(False).astype(bool)
            if int(acc_mask.sum()) >= 2:
                ca_mask = acc_mask
        ca_mask &= valid_laps["LapTimeSeconds"] <= med_lap * 1.035
        ca_laps = valid_laps.loc[ca_mask]
        if len(ca_laps) >= 2:
            ca_raw = ca_laps["LapTimeSeconds"].values
            ca_fuel_adj = ca_raw + (fuel_correction_per_lap * np.arange(len(ca_raw)))
            ca_fuel_adj_mean = float(np.mean(ca_fuel_adj))
        else:
            ca_fuel_adj_mean = None

        # Estimated fuel-load correction: later laps are lighter/faster, so add fuel burn back
        # to normalize all laps in the stint to the start-of-stint fuel load
        lap_indices = np.arange(n_laps)
        fuel_adj_times = raw_times + (fuel_correction_per_lap * lap_indices)

        # Robust linear degradation slope (seconds per lap increase)
        if n_laps >= 4:
            poly = np.polyfit(lap_indices, raw_times, 1)
            deg_slope = float(poly[0])
        else:
            deg_slope = 0.0

        stint_info = {
            "driver": drv,
            "session": sess_name,
            "stint_number": int(stint_no) if pd.notna(stint_no) else 1,
            "compound": str(compound).upper(),
            "lap_count": n_laps,
            "raw_lap_times": raw_times.tolist(),
            "fuel_adj_times": fuel_adj_times.tolist(),
            "mean_lap": float(np.mean(raw_times)),
            "median_lap": float(np.median(raw_times)),
            "best_lap": float(np.min(raw_times)),
            "std_lap": float(np.std(raw_times)),
            "fuel_adj_mean_lap": float(np.mean(fuel_adj_times)),
            "clean_air_fuel_adj_mean_lap": ca_fuel_adj_mean if ca_fuel_adj_mean is not None else float(np.mean(fuel_adj_times)),
            "deg_slope": round(deg_slope, 4),
        }
        stints.append(stint_info)

    return stints


def compute_driver_race_pace(
    stints: List[Dict[str, Any]],
    drivers: List[str],
    reference_compound: str = "MEDIUM",
) -> pd.DataFrame:
    """
    Aggregates driver-level long-run race pace metrics across extracted stints.

    Parameters
    ----------
    stints : list of dict
        Extracted valid stint dictionaries.
    drivers : list of str
        Target list of driver abbreviations.
    reference_compound : str
        Default reference compound for baseline comparisons.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by driver with calculated race pace statistics.
    """
    records = []
    stints_by_driver: Dict[str, List[Dict[str, Any]]] = {d: [] for d in drivers}
    for s in stints:
        drv = s["driver"]
        if drv in stints_by_driver:
            stints_by_driver[drv].append(s)

    for drv in drivers:
        d_stints = stints_by_driver.get(drv, [])
        if not d_stints:
            records.append({
                "Abbreviation": drv,
                "has_long_run": False,
                "best_stint_mean": np.nan,
                "best_stint_median": np.nan,
                "fuel_adj_pace": np.nan,
                "clean_air_fuel_adj_pace": np.nan,
                "race_pace_consistency": np.nan,
                "race_pace_sample_count": 0,
                "long_run_stint_length": 0,
                "primary_compound": "NONE",
                "deg_slope": np.nan,
            })
            continue

        # Work on shallow copies so input stint dicts are never mutated in-place
        d_stints = [dict(s) for s in d_stints]

        # Normalize each stint to Medium compound baseline
        for s in d_stints:
            cmp_key = str(s.get("compound", "MEDIUM")).upper()
            c_delta = COMPOUND_PACE_DELTAS.get(cmp_key, 0.0)
            s["compound_pace_delta"] = c_delta
            s["normalized_mean_lap"] = s["fuel_adj_mean_lap"] - c_delta
            ca_mean = s.get("clean_air_fuel_adj_mean_lap", s["fuel_adj_mean_lap"])
            s["normalized_clean_air_lap"] = float(ca_mean) - c_delta

        # Prioritize dry race-relevant stints when available; weight by session twilight relevance and lap count
        dry_stints = [s for s in d_stints if str(s.get("compound", "")).upper() not in {"INTERMEDIATE", "WET"}]
        rep_stints = dry_stints if dry_stints else d_stints

        weighted_stints = []
        for s in rep_stints:
            raw_sess = s.get("session")
            if raw_sess is None or str(raw_sess).strip() == "":
                sess_w = 1.0
            else:
                sess_w = SESSION_WEIGHTS.get(str(raw_sess).lower().strip(), 0.5)
            eff_w = float(sess_w) * float(s["lap_count"])
            weighted_stints.append((eff_w, s))

        weighted_stints.sort(key=lambda item: (-item[0], item[1].get("normalized_mean_lap", item[1]["fuel_adj_mean_lap"])))
        best_stint = weighted_stints[0][1]

        total_weight = sum(w for w, _ in weighted_stints)
        if total_weight > 0.0:
            weighted_norm_pace = sum(
                w * s.get("normalized_mean_lap", s["fuel_adj_mean_lap"])
                for w, s in weighted_stints
            ) / total_weight
            weighted_clean_air_pace = sum(
                w * s.get("normalized_clean_air_lap", s["normalized_mean_lap"])
                for w, s in weighted_stints
            ) / total_weight
        else:
            weighted_norm_pace = best_stint.get("normalized_mean_lap", best_stint["fuel_adj_mean_lap"])
            weighted_clean_air_pace = best_stint.get("normalized_clean_air_lap", weighted_norm_pace)

        total_laps = sum(s["lap_count"] for s in d_stints)
        max_stint_len = max(s["lap_count"] for s in d_stints)
        # Pooled standard deviation of lap times across long runs
        all_laps = [lap for s in d_stints for lap in s["raw_lap_times"]]
        consistency = float(np.std(all_laps)) if len(all_laps) > 1 else best_stint["std_lap"]

        records.append({
            "Abbreviation": drv,
            "has_long_run": True,
            "best_stint_mean": round(best_stint["mean_lap"], 3),
            "best_stint_median": round(best_stint["median_lap"], 3),
            "fuel_adj_pace": round(weighted_norm_pace, 3),
            "clean_air_fuel_adj_pace": round(weighted_clean_air_pace, 3),
            "raw_fuel_adj_pace": round(best_stint["fuel_adj_mean_lap"], 3),
            "normalized_mean_lap": round(weighted_norm_pace, 3),
            "race_pace_consistency": round(consistency, 3),
            "race_pace_sample_count": int(total_laps),
            "long_run_stint_length": int(max_stint_len),
            "primary_compound": best_stint["compound"],
            "deg_slope": round(best_stint["deg_slope"], 4),
        })

    df = pd.DataFrame(records)
    return df


def build_race_pace_features(
    session_dfs: Dict[str, Optional[pd.DataFrame]],
    drivers: List[str],
    quali_positions: Optional[Dict[str, float]] = None,
    expected_grid_size: int = 22,
) -> pd.DataFrame:
    """
    Unified entry point for race pace feature extraction across available practice sessions.
    Respects stage cutoffs by operating only on sessions passed in session_dfs.

    Parameters
    ----------
    session_dfs : dict
        Mapping of session names ('fp1', 'fp2', 'fp3') to session DataFrames.
    drivers : list of str
        List of driver abbreviations.
    quali_positions : dict, optional
        Mapping of driver -> qualifying rank (to calculate race_pace_vs_quali_delta).
    expected_grid_size : int
        Championship grid size (default 22).

    Returns
    -------
    pd.DataFrame
        DataFrame containing standard engineered race pace features:
        - long_run_pace_gap_pct
        - long_run_pace_rank
        - race_pace_consistency
        - race_pace_sample_count
        - long_run_stint_length
        - race_pace_vs_quali_delta
        - race_pace_confidence
    """
    master = pd.DataFrame({"Abbreviation": list(drivers)})

    # Pool laps across all available practice sessions (FP1, FP2, FP3)
    all_laps_list = []
    # Normalize dictionary keys to lowercase for robust lookup
    clean_sessions = {str(k).lower(): v for k, v in session_dfs.items()} if session_dfs else {}
    # Prioritize Sprint Race / FP2 (twilight race-like conditions) followed by FP1, then FP3
    for s_name in ("sprint_race", "fp2", "fp1", "fp3"):
        s_df = clean_sessions.get(s_name)
        if s_df is not None and not s_df.empty and ("LapTime" in s_df.columns or "LapTimeSeconds" in s_df.columns):
            tagged = s_df.copy()
            if "Session" not in tagged.columns:
                tagged["Session"] = s_name
            all_laps_list.append(tagged)

    if not all_laps_list:
        # Leave unmeasured ranks/deltas as NaN so downstream SimpleImputer handles missingness
        master["long_run_pace_gap_pct"] = np.nan
        master["clean_air_long_run_gap_pct"] = np.nan
        master["long_run_pace_rank"] = np.nan
        master["race_pace_consistency"] = np.nan
        master["race_pace_sample_count"] = 0
        master["long_run_stint_length"] = 0
        master["race_pace_vs_quali_delta"] = np.nan
        master["race_pace_confidence"] = 0.0
        return master

    pooled_laps = pd.concat(all_laps_list, ignore_index=True)
    stints = extract_stints_from_laps(pooled_laps, min_consecutive_laps=4)
    driver_pace = compute_driver_race_pace(stints, drivers)

    merged = master.merge(driver_pace, on="Abbreviation", how="left")

    # Determine field benchmark pace (fastest observed long run)
    valid_paces = merged["fuel_adj_pace"].dropna()
    if not valid_paces.empty:
        pole_race_pace = valid_paces.min()
        merged["long_run_pace_gap_pct"] = (
            (merged["fuel_adj_pace"] - pole_race_pace) / pole_race_pace * 100.0
        ).round(3)
        # Compute ordinal rank of long-run pace (1 = fastest); unmeasured drivers stay NaN
        merged["long_run_pace_rank"] = merged["fuel_adj_pace"].rank(method="min", ascending=True)
    else:
        merged["long_run_pace_gap_pct"] = np.nan
        merged["long_run_pace_rank"] = np.nan

    valid_ca_paces = merged["clean_air_fuel_adj_pace"].dropna() if "clean_air_fuel_adj_pace" in merged.columns else pd.Series(dtype=float)
    if not valid_ca_paces.empty:
        pole_ca_pace = valid_ca_paces.min()
        merged["clean_air_long_run_gap_pct"] = (
            (merged["clean_air_fuel_adj_pace"] - pole_ca_pace) / pole_ca_pace * 100.0
        ).round(3)
    else:
        merged["clean_air_long_run_gap_pct"] = merged["long_run_pace_gap_pct"]

    # Confidence based on valid sample count: 12+ laps = high confidence (1.0)
    merged["race_pace_confidence"] = (merged["race_pace_sample_count"] / 12.0).clip(0.0, 1.0).round(2)

    # Race pace vs qualifying position delta
    # Positive delta means driver has stronger race pace than single-lap qualifying (a "Sunday car")
    if quali_positions:
        q_series = pd.to_numeric(merged["Abbreviation"].map(quali_positions), errors="coerce")
        merged["race_pace_vs_quali_delta"] = (q_series - merged["long_run_pace_rank"]).round(1)
    else:
        merged["race_pace_vs_quali_delta"] = np.nan

    output_cols = [
        "Abbreviation",
        "long_run_pace_gap_pct",
        "clean_air_long_run_gap_pct",
        "long_run_pace_rank",
        "race_pace_consistency",
        "race_pace_sample_count",
        "long_run_stint_length",
        "race_pace_vs_quali_delta",
        "race_pace_confidence",
    ]
    return merged[output_cols].copy()

