"""
Season Form and Historical Trajectory Feature Engineering
==========================================================
Computes driver and team rolling performance features strictly up to Round < target_round.
Zero forward leakage: target round race data is never included in form statistics.
"""

import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from apexgrid.utils.driver_mapping import normalize_driver_series


def classify_race_status(status: Any) -> str:
    """
    Standardized classification of F1 race finishing status.
    
    Returns one of:
      - 'FINISHED': Completed race as a classified/running finisher ('Finished', '+1 Lap', '+2 Laps', 'Lapped', etc.)
      - 'RETIRED': Retired / DNF during the race (mechanical failure, accident, collision, damage, etc.)
      - 'DNS': Did not start / withdrew prior to start ('Did not start', 'DNS', 'Withdrew', 'Withdrawn')
      - 'DSQ': Disqualified / excluded ('Disqualified', 'DSQ', 'Excluded')
      - 'NC': Not classified ('Not classified', 'NC')
      - 'UNKNOWN': Unrecognized or missing status
    """
    if pd.isna(status):
        return "UNKNOWN"
    text = str(status).strip()
    if not text:
        return "UNKNOWN"
    t_lower = text.lower()

    # Finished / running statuses (e.g. 'Finished', '+1 Lap', '+2 Laps', 'Lapped')
    if t_lower == "finished" or t_lower == "lapped" or bool(re.fullmatch(r"\+\d+\s*laps?", t_lower)):
        return "FINISHED"

    # DNS / Withdrew
    if any(k in t_lower for k in ["did not start", "dns", "withdrew", "withdrawn"]):
        return "DNS"

    # DSQ / Excluded
    if any(k in t_lower for k in ["disqualified", "dsq", "excluded"]):
        return "DSQ"

    # NC (Not classified)
    if t_lower in ["nc", "not classified"]:
        return "NC"

    # In FastF1/Ergast, specific terminal mechanical/accident failure strings represent retirements:
    retirement_terms = [
        "retired", "collision", "accident", "engine", "gearbox",
        "hydraulics", "electrical", "brakes", "suspension",
        "power unit", "puncture", "water pressure", "oil pressure",
        "wheel", "damage", "spins off", "dnf", "turbo", "vibrations",
        "overheating", "mechanical", "technical", "out of fuel", "clutch",
        "exhaust", "throttle", "steering", "radiator", "battery"
    ]
    if any(term in t_lower for term in retirement_terms):
        return "RETIRED"

    return "UNKNOWN"


def is_classified_finish(status: Any) -> bool:
    """Classifies finishing status string into classified/running finish (True) or non-finish (False)."""
    return classify_race_status(status) == "FINISHED"


def is_retired(status: Any) -> bool:
    """Classifies finishing status string into in-race mechanical/incident retirement (True) or False."""
    return classify_race_status(status) == "RETIRED"


def is_dns(status: Any) -> bool:
    """Classifies finishing status string into did-not-start / withdrawn before start (True) or False."""
    return classify_race_status(status) == "DNS"


def is_dsq(status: Any) -> bool:
    """Classifies finishing status string into disqualified / excluded (True) or False."""
    return classify_race_status(status) == "DSQ"


def is_nc(status: Any) -> bool:
    """Classifies finishing status string into not-classified finish (True) or False."""
    return classify_race_status(status) == "NC"


def is_dnf(
    status: Any,
    include_dns: bool = False,
    include_dsq: bool = False,
    include_nc: bool = False
) -> bool:
    """
    Classifies race finishing status into DNF (mechanical/incident retirement).

    By default:
      - RETIRED (engine, accident, collision, gearbox, etc.): True
      - FINISHED ('Finished', '+1 Lap', etc.): False
      - DNS ('Did not start', 'DNS'): False (tracked separately; True if include_dns=True)
      - DSQ ('Disqualified', 'DSQ'): False (tracked separately; True if include_dsq=True)
      - NC ('Not classified', 'NC'): False (tracked separately; True if include_nc=True)
      - UNKNOWN (missing, NaN, unparsed): False (never counted as DNF)

    Parameters
    ----------
    status : Any
        Finishing status string or value from race results.
    include_dns : bool, optional
        Whether to count Did Not Start as DNF (default False).
    include_dsq : bool, optional
        Whether to count Disqualification as DNF (default False).
    include_nc : bool, optional
        Whether to count Not Classified as DNF (default False).

    Returns
    -------
    bool
        True if the status is classified as a retirement/DNF, False otherwise.
    """
    if pd.isna(status):
        return False
    cat = classify_race_status(status)
    if cat == "RETIRED":
        return True
    if cat == "DNS" and include_dns:
        return True
    if cat == "DSQ" and include_dsq:
        return True
    if cat == "NC" and include_nc:
        return True
    return False


def ewma(values: list, alpha: float = 0.3) -> float:
    """Exponentially weighted moving average with newest values having highest weight."""
    s = pd.Series(values).dropna()
    if s.empty:
        return np.nan
    return float(s.ewm(alpha=alpha, adjust=False).mean().iloc[-1])


def compute_season_driver_stats(
    prior_races_df: pd.DataFrame,
    prior_qualis_df: Optional[pd.DataFrame] = None,
    alpha: float = 0.3,
    default_pos: float = 12.0,
    target_year: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes rolling driver form and status-specific outcome rates up to target round.

    Status Metric Definitions & Statistical Denominators:
      - total_races (races_completed): Total scheduled rounds entered by driver (len(grp)).
      - valid_entries: Total rounds with known, valid classification (total_races - n_unknown).
        UNKNOWN statuses are excluded from valid outcome denominators to avoid dilution bias.
      - valid_starts: Total rounds where the driver took the start (valid_entries - n_dns).
      - driver_dns_rate: Non-start rate per valid race entry (n_dns / valid_entries).
      - driver_dnf_rate: Mechanical/accident retirement rate per actual race start (n_retired / valid_starts).
      - driver_dsq_rate: Disqualification rate per valid race entry (n_dsq / valid_entries).
      - driver_nc_rate: Unclassified finish rate (<90% distance) per actual race start (n_nc / valid_starts).

    Parameters
    ----------
    prior_races_df : pd.DataFrame
        Historical races strictly before target round (must contain 'Abbreviation', 'Position', 'GridPosition').
    prior_qualis_df : pd.DataFrame, optional
        Historical qualifying strictly before target round.
    alpha : float, optional
        EWMA decay parameter (default 0.3).
    default_pos : float, optional
        Default position for drivers with missing data (default 12.0).

    Returns
    -------
    dict
        Mapping of driver abbreviation to dictionary of performance and outcome metrics.
    """
    driver_stats: Dict[str, Dict[str, Any]] = {}
    if prior_races_df is None or prior_races_df.empty:
        return driver_stats

    prior = prior_races_df.copy()
    if "Abbreviation" not in prior.columns and "Driver" in prior.columns:
        prior["Abbreviation"] = prior["Driver"]
    if "Abbreviation" in prior.columns:
        prior["Abbreviation"] = normalize_driver_series(prior["Abbreviation"])
    prior_q = (
        prior_qualis_df.copy()
        if (prior_qualis_df is not None and not prior_qualis_df.empty)
        else pd.DataFrame()
    )
    if not prior_q.empty:
        if "Abbreviation" not in prior_q.columns and "Driver" in prior_q.columns:
            prior_q["Abbreviation"] = prior_q["Driver"]
        if "Abbreviation" in prior_q.columns:
            prior_q["Abbreviation"] = normalize_driver_series(prior_q["Abbreviation"])

    has_status = "Status" in prior.columns

    for drv, grp in prior.groupby("Abbreviation"):
        sort_cols = [c for c in ("Year", "Round") if c in grp.columns]
        grp = grp.sort_values(sort_cols) if sort_cols else grp
        q_sort_cols = [c for c in ("Year", "Round") if not prior_q.empty and c in prior_q.columns]
        qgrp = (
            prior_q[prior_q["Abbreviation"] == drv].sort_values(q_sort_cols)
            if (not prior_q.empty and "Round" in prior_q.columns and "Abbreviation" in prior_q.columns)
            else pd.DataFrame()
        )
        if target_year is not None and "Year" in grp.columns:
            grp_curr_year = grp[pd.to_numeric(grp["Year"], errors="coerce") == int(target_year)]
        else:
            grp_curr_year = grp

        finishes = []
        for _, row in grp.iterrows():
            pos_val = pd.to_numeric(row.get("Position"), errors="coerce")
            if has_status:
                is_classified = classify_race_status(row.get("Status")) == "FINISHED"
            elif "is_dnf" in grp.columns:
                is_classified = not bool(row.get("is_dnf", False))
            else:
                is_classified = True
            if pd.notna(pos_val) and is_classified:
                finishes.append(float(pos_val))
        grid_series = pd.to_numeric(grp["GridPosition"], errors="coerce")
        grid_series = grid_series.where(grid_series.isna() | (grid_series > 0), float(default_pos * 1.5))
        grids = grid_series.dropna().tolist()
        points = (
            pd.to_numeric(grp_curr_year["Points"], errors="coerce").fillna(0).tolist()
            if "Points" in grp_curr_year.columns
            else [0.0] * len(grp_curr_year)
        )
        qvals = (
            pd.to_numeric(qgrp["Position"], errors="coerce").dropna().tolist()
            if not qgrp.empty and "Position" in qgrp.columns
            else []
        )

        total_races = len(grp)
        season_races_completed = len(grp_curr_year)

        if has_status:
            statuses = grp["Status"].apply(classify_race_status)
            n_retired = int((statuses == "RETIRED").sum())
            n_dns = int((statuses == "DNS").sum())
            n_dsq = int((statuses == "DSQ").sum())
            n_nc = int((statuses == "NC").sum())
            n_unknown = int((statuses == "UNKNOWN").sum())

            # Valid outcome denominators excluding unknown/missing records
            valid_entries = total_races - n_unknown
            valid_starts = max(valid_entries - n_dns, 0)

            # Statistical rates per appropriate population at risk
            dns_rate = float(n_dns / valid_entries) if valid_entries > 0 else 0.0
            dnf_rate = float(n_retired / valid_starts) if valid_starts > 0 else 0.0
            dsq_rate = float(n_dsq / valid_entries) if valid_entries > 0 else 0.0
            nc_rate = float(n_nc / valid_starts) if valid_starts > 0 else 0.0
        elif "is_dnf" in grp.columns:
            n_retired = int(grp["is_dnf"].sum())
            n_dns = 0
            n_dsq = 0
            n_nc = 0
            dnf_rate = float(n_retired / total_races) if total_races > 0 else 0.0
            dns_rate = 0.0
            dsq_rate = 0.0
            nc_rate = 0.0
        else:
            dnf_rate = 0.0
            dns_rate = 0.0
            dsq_rate = 0.0
            nc_rate = 0.0

        team_col = "TeamName" if "TeamName" in grp.columns else ("Team" if "Team" in grp.columns else None)
        last_team = str(grp[team_col].dropna().iloc[-1]) if (team_col and not grp[team_col].dropna().empty) else ""
        driver_stats[str(drv)] = {
            "avg_finish": float(np.mean(finishes)) if finishes else default_pos,
            "avg_grid": float(np.mean(grids)) if grids else default_pos,
            "total_points": float(sum(points)),
            "races_completed": int(season_races_completed),
            "classified_finishes": int(len(finishes)),
            "last_team": last_team,
            "recent_finish": float(finishes[-1]) if finishes else default_pos,
            "recent_grid": float(grids[-1]) if grids else default_pos,
            "recent_points": float(points[-1]) if points else 0.0,
            "driver_finish_ewma": float(ewma(finishes, alpha=alpha)) if finishes else default_pos,
            "driver_quali_ewma": float(ewma(qvals, alpha=alpha)) if qvals else (
                float(ewma(grids, alpha=alpha)) if grids else default_pos
            ),
            "driver_dnf_rate": dnf_rate,
            "driver_dnf_rate_shrunk": (
                float((n_retired + 4.0 * 0.15) / (valid_starts + 4.0))
                if (has_status and valid_starts > 0)
                else (float((n_retired + 4.0 * 0.15) / (total_races + 4.0)) if ("is_dnf" in grp.columns and total_races > 0) else 0.15)
            ),
            "driver_dns_rate": dns_rate,
            "driver_dsq_rate": dsq_rate,
            "driver_nc_rate": nc_rate,
        }

    return driver_stats


def build_season_form(
    target_round: int,
    races_df: pd.DataFrame,
    qualis_df: Optional[pd.DataFrame] = None,
    alpha: float = 0.3,
    default_pos: float = 12.0,
    target_year: Optional[int] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Computes driver and team form metrics strictly from completed rounds where Round < target_round.

    Parameters
    ----------
    target_round : int
        Current round being predicted.
    races_df : pd.DataFrame
        Historical season race results (must contain 'Round', 'Abbreviation', 'Position', 'GridPosition', 'Points').
    qualis_df : pd.DataFrame, optional
        Historical season qualifying results.
    alpha : float
        Decay parameter for EWMA form calculation.
    default_pos : float
        Default position for drivers/teams with no prior completed races (midfield = 12.0).

    Returns
    -------
    tuple of (driver_stats, team_stats)
    """
    # Strict chronological cutoff: Round < target_round
    if "Round" not in races_df.columns:
        raise ValueError("races_df must contain 'Round' column.")

    prior = races_df[races_df["Round"] < target_round].copy()
    prior_q = (
        qualis_df[qualis_df["Round"] < target_round].copy()
        if (qualis_df is not None and not qualis_df.empty and "Round" in qualis_df.columns)
        else pd.DataFrame()
    )

    if "is_dnf" not in prior.columns and "Status" in prior.columns:
        prior["is_dnf"] = prior["Status"].apply(is_dnf)

    if target_year is None and "Year" in races_df.columns:
        yr_vals = pd.to_numeric(races_df["Year"], errors="coerce").dropna()
        if not yr_vals.empty:
            target_year = int(yr_vals.max())

    driver_stats = compute_season_driver_stats(
        prior_races_df=prior,
        prior_qualis_df=prior_q,
        alpha=alpha,
        default_pos=default_pos,
        target_year=target_year,
    )

    team_stats: Dict[str, Dict[str, Any]] = {}
    if not prior.empty:
        team_col = "TeamName" if "TeamName" in prior.columns else "Team"
        if team_col in prior.columns:
            for team, grp in prior.groupby(team_col):
                sort_cols = [c for c in ("Year", "Round") if c in grp.columns]
                grp = grp.sort_values(sort_cols).copy() if sort_cols else grp.copy()
                if target_year is not None and "Year" in grp.columns:
                    grp_curr_year = grp[pd.to_numeric(grp["Year"], errors="coerce") == int(target_year)]
                else:
                    grp_curr_year = grp
                grp["_pos_num"] = pd.to_numeric(grp["Position"], errors="coerce")
                if "Status" in grp.columns:
                    st_series = grp["Status"].apply(classify_race_status)
                    grp.loc[
                        grp["_pos_num"].isna() & st_series.isin({"RETIRED", "NC", "DSQ"}),
                        "_pos_num",
                    ] = float(default_pos * 1.5)
                group_keys = [c for c in ("Year", "Round") if c in grp.columns] or ["Round"]
                round_means = grp.groupby(group_keys, sort=True)["_pos_num"].mean().dropna().tolist()
                finishes = grp["_pos_num"].dropna().tolist()
                points = (
                    pd.to_numeric(grp_curr_year["Points"], errors="coerce").fillna(0).tolist()
                    if "Points" in grp_curr_year.columns
                    else [0.0] * len(grp_curr_year)
                )
                team_finish_ewma = float(ewma(round_means, alpha=alpha)) if round_means else default_pos
                team_quali_ewma = team_finish_ewma
                if not prior_q.empty and "Position" in prior_q.columns:
                    q_team_col = "TeamName" if "TeamName" in prior_q.columns else ("Team" if "Team" in prior_q.columns else None)
                    if q_team_col:
                        q_tgrp = prior_q[prior_q[q_team_col] == team].copy()
                        if not q_tgrp.empty:
                            q_tgrp["_qpos"] = pd.to_numeric(q_tgrp["Position"], errors="coerce")
                            q_group_keys = [c for c in ("Year", "Round") if c in q_tgrp.columns]
                            q_round_means = (
                                q_tgrp.groupby(q_group_keys, sort=True)["_qpos"].mean().dropna().tolist()
                                if q_group_keys
                                else q_tgrp["_qpos"].dropna().tolist()
                            )
                            if q_round_means:
                                team_quali_ewma = float(ewma(q_round_means, alpha=alpha))

                team_stats[str(team)] = {
                    "team_avg_finish": float(np.mean(finishes)) if finishes else default_pos,
                    "team_finish_ewma": team_finish_ewma,
                    "team_quali_ewma": team_quali_ewma,
                    "team_points": float(sum(points)),
                    "team_points_rate": float(sum(points) / max(len(grp_curr_year), 1)),
                }

    # Warm-start zero-classified-finish drivers from their constructor's baseline + 1.0 rookie offset,
    # and gently shrink sparse early-season form (< 3 classified finishes) toward constructor pace.
    for drv_key, d_info in driver_stats.items():
        n_fin = int(d_info.get("classified_finishes", 0))
        t_name = d_info.get("last_team", "")
        if n_fin == 0:
            if t_name and t_name in team_stats:
                warm_start = float(team_stats[t_name]["team_finish_ewma"]) + 1.0
                d_info["driver_finish_ewma"] = warm_start
                if d_info.get("driver_quali_ewma") == default_pos:
                    d_info["driver_quali_ewma"] = warm_start
        elif n_fin < 3 and t_name and t_name in team_stats:
            t_ewma = float(team_stats[t_name]["team_finish_ewma"])
            w = n_fin / 3.0
            d_info["driver_finish_ewma"] = w * float(d_info["driver_finish_ewma"]) + (1.0 - w) * t_ewma

    return driver_stats, team_stats
