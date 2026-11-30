"""
Authoritative FastF1 Full Season Data Collector.
================================================
Discovers all championship rounds in a season, automatically detects Sprint vs.
Standard Grand Prix formats, and collects session datasets:

Standard Weekend:
- Practice 1, Practice 2, Practice 3 (Full mode / Practice mode)
- Qualifying
- Race

Sprint Weekend:
- Practice 1 (Full mode / Practice mode)
- Sprint Qualifying / Sprint Shootout
- Sprint Race
- Qualifying
- Race

Supports interactive mode selection, idempotency, resumption, incremental updates,
and fault-tolerant collection.
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import argparse
import json
import fastf1
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple, Union

from apexgrid.utils.driver_mapping import filter_competing_drivers
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("collect_season")


def get_allowed_stage_sessions(stage: Optional[str], is_sprint: bool) -> Optional[List[str]]:
    """
    Returns the list of session slugs permitted up to the active prediction stage cutoff.
    Matches the stage cutoffs defined in DataLoader.load_weekend_sessions.
    """
    if not stage:
        return None
    stg = str(stage).lower().strip()
    if stg == "after_sprint":
        stg = "after_sprint_race"

    if is_sprint:
        if stg == "pre_fp1":
            return []
        elif stg == "after_fp1":
            return ["fp1"]
        elif stg == "after_sprint_qualifying":
            return ["fp1", "sprint_qualifying"]
        elif stg == "after_sprint_race":
            return ["fp1", "sprint_qualifying", "sprint_race"]
        elif stg in ("after_qualifying", "before_race"):
            return ["fp1", "sprint_qualifying", "sprint_race", "qualifying"]
        elif stg == "post_race":
            return ["fp1", "sprint_qualifying", "sprint_race", "qualifying", "race"]
        return None
    else:
        if stg == "pre_fp1":
            return []
        elif stg == "after_fp1":
            return ["fp1"]
        elif stg == "after_fp2":
            return ["fp1", "fp2"]
        elif stg == "after_fp3":
            return ["fp1", "fp2", "fp3"]
        elif stg in ("after_qualifying", "before_race"):
            return ["fp1", "fp2", "fp3", "qualifying"]
        elif stg == "post_race":
            return ["fp1", "fp2", "fp3", "qualifying", "race"]
        return None


def detect_event_format_and_sessions(
    event_row: pd.Series,
    session_mode: str = "prediction_only",
    include_practice: Optional[bool] = None,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyzes event schedule metadata to determine if the event is a Sprint or Standard weekend,
    and dynamically resolves the session candidate names without hardcoding rounds.

    Parameters
    ----------
    event_row : pd.Series
        Event row from FastF1 event schedule.
    session_mode : str, default 'prediction_only'
        Session collection mode:
          - 'full': Collect all available weekend sessions (FP1, FP2, FP3, Quali, Race / Sprint)
          - 'prediction_only': Collect sessions strictly required for race prediction (Quali + Race, Sprint Quali + Sprint Race)
          - 'practice_only': Collect practice sessions only (FP1, FP2, FP3)
    include_practice : bool, optional
        Compatibility toggle. If True and session_mode=='prediction_only', upgraded to 'full'.
    stage : str, optional
        Active prediction stage cutoff (e.g. 'after_fp1', 'after_fp2', 'after_qualifying').
        When provided, scopes the planned sessions to only those required up to that stage.
    """
    if include_practice is True and session_mode == "prediction_only":
        session_mode = "full"
    elif include_practice is False and session_mode == "full":
        session_mode = "prediction_only"

    fmt_raw = str(event_row.get("EventFormat", "")).strip().lower()

    # Collect all declared session names from schedule columns (Session1 .. Session5)
    session_names = []
    for i in range(1, 6):
        col = f"Session{i}"
        if col in event_row and pd.notna(event_row[col]):
            val = str(event_row[col]).strip()
            if val:
                session_names.append(val)

    # Determine if sprint format
    is_sprint = (
        "sprint" in fmt_raw
        or any("sprint" in s.lower() for s in session_names)
    )

    allowed_slugs = get_allowed_stage_sessions(stage, is_sprint) if stage else None
    if allowed_slugs is not None:
        session_mode = "full"

    # Discover specific sprint session names from schedule
    sq_declared = None
    sr_declared = None

    for s in session_names:
        s_lower = s.lower()
        if "shootout" in s_lower or "sprint qualifying" in s_lower or "sprint quali" in s_lower or s_lower == "sq":
            sq_declared = s
        elif "sprint" in s_lower and "shootout" not in s_lower and "qualifying" not in s_lower and "quali" not in s_lower:
            sr_declared = s

    # Sanitize declared sprint qualifying if colloquial
    if sq_declared and sq_declared.lower() in ("sprint quali", "sq"):
        sq_declared = "Sprint Qualifying"

    # Qualifying declared name (sanitize colloquial 'quali')
    q_declared = next((s for s in session_names if "qualifying" in s.lower() and "sprint" not in s.lower()), "Qualifying")
    if q_declared and q_declared.lower() == "quali":
        q_declared = "Qualifying"

    # Race declared name
    r_declared = next((s for s in session_names if s.lower() == "race" or ("race" in s.lower() and "sprint" not in s.lower())), "Race")

    session_plan = []

    if is_sprint:
        # 1. Practice 1 (Sprint format has only FP1)
        if session_mode in ("full", "practice_only"):
            session_plan.append({
                "canonical": "Practice 1",
                "slug": "fp1",
                "candidates": ["Practice 1", "FP1", "Practice"],
            })

        if session_mode in ("full", "prediction_only"):
            # 2. Sprint Qualifying / Shootout
            # FastF1 accepts: "Sprint Qualifying", "Sprint Shootout", "SQ"
            sq_candidates = [sq_declared] if sq_declared else []
            for default_candidate in ("Sprint Qualifying", "Sprint Shootout", "SQ"):
                if default_candidate not in sq_candidates:
                    sq_candidates.append(default_candidate)
            # Remove any invalid colloquial identifiers
            sq_candidates = [c for c in sq_candidates if c.lower() not in ("sprint quali", "quali")]
            session_plan.append({
                "canonical": "Sprint Qualifying",
                "slug": "sprint_qualifying",
                "candidates": sq_candidates,
            })

            # 3. Sprint Race
            sr_candidates = [sr_declared] if sr_declared else []
            for default_candidate in ("Sprint", "Sprint Race", "SR"):
                if default_candidate not in sr_candidates:
                    sr_candidates.append(default_candidate)
            session_plan.append({
                "canonical": "Sprint Race",
                "slug": "sprint_race",
                "candidates": sr_candidates,
            })

            # 4. GP Qualifying
            # FastF1 accepts: "Qualifying", "Q". FastF1 rejects colloquial "Quali".
            q_candidates = [q_declared] if q_declared else []
            for default_candidate in ("Qualifying", "Q"):
                if default_candidate not in q_candidates:
                    q_candidates.append(default_candidate)
            q_candidates = [c for c in q_candidates if c.lower() not in ("quali", "qualifying session")]
            session_plan.append({
                "canonical": "Qualifying",
                "slug": "qualifying",
                "candidates": q_candidates,
            })

            # 5. GP Race
            r_candidates = [r_declared] if r_declared else []
            for default_candidate in ("Race", "R"):
                if default_candidate not in r_candidates:
                    r_candidates.append(default_candidate)
            session_plan.append({
                "canonical": "Race",
                "slug": "race",
                "candidates": r_candidates,
            })
    else:
        # Standard Weekend
        if session_mode in ("full", "practice_only"):
            # Practice 1
            session_plan.append({
                "canonical": "Practice 1",
                "slug": "fp1",
                "candidates": ["Practice 1", "FP1", "Practice"],
            })
            # Practice 2
            session_plan.append({
                "canonical": "Practice 2",
                "slug": "fp2",
                "candidates": ["Practice 2", "FP2"],
            })
            # Practice 3
            session_plan.append({
                "canonical": "Practice 3",
                "slug": "fp3",
                "candidates": ["Practice 3", "FP3"],
            })

        if session_mode in ("full", "prediction_only"):
            # GP Qualifying
            # FastF1 accepts: "Qualifying", "Q". FastF1 rejects colloquial "Quali".
            q_candidates = [q_declared] if q_declared else []
            for default_candidate in ("Qualifying", "Q"):
                if default_candidate not in q_candidates:
                    q_candidates.append(default_candidate)
            q_candidates = [c for c in q_candidates if c.lower() not in ("quali", "qualifying session")]
            session_plan.append({
                "canonical": "Qualifying",
                "slug": "qualifying",
                "candidates": q_candidates,
            })

            # GP Race
            r_candidates = [r_declared] if r_declared else []
            for default_candidate in ("Race", "R"):
                if default_candidate not in r_candidates:
                    r_candidates.append(default_candidate)
            session_plan.append({
                "canonical": "Race",
                "slug": "race",
                "candidates": r_candidates,
            })

    if allowed_slugs is not None:
        session_plan = [item for item in session_plan if item["slug"] in allowed_slugs]

    return {
        "is_sprint": is_sprint,
        "format": "sprint" if is_sprint else "standard",
        "format_name": fmt_raw or ("sprint" if is_sprint else "conventional"),
        "session_mode": session_mode,
        "session_plan": session_plan,
        "sq_declared": sq_declared,
        "sr_declared": sr_declared,
    }


def resolve_session_scheduled_time(
    event_row: pd.Series,
    canonical_type: str,
    slug: str,
    candidates: List[str]
) -> Optional[datetime]:
    """
    Extracts timezone-aware UTC scheduled datetime for a given session from the FastF1 event schedule row.
    """
    if event_row is None or not isinstance(event_row, (pd.Series, dict)):
        return None

    tokens = {canonical_type.lower(), slug.lower()} | {c.lower() for c in candidates}

    # 1. Search declared session slots Session1..5
    for i in range(1, 6):
        s_name = str(event_row.get(f"Session{i}", "")).strip().lower()
        if not s_name:
            continue
        is_match = (
            s_name in tokens
            or (slug in ("fp1", "fp2", "fp3") and slug in s_name.replace(" ", ""))
            or ("qualifying" in slug and "qualifying" in s_name and ("sprint" in slug) == ("sprint" in s_name))
            or (slug == "sprint_race" and "sprint" in s_name and "shootout" not in s_name and "qualifying" not in s_name)
            or (slug == "race" and ("race" in s_name or s_name == "r") and "sprint" not in s_name)
        )
        if is_match:
            for col in [f"Session{i}DateUtc", f"Session{i}Date"]:
                val = event_row.get(col)
                if pd.notna(val):
                    try:
                        ts = pd.to_datetime(val)
                        if ts.tzinfo is None:
                            return ts.tz_localize(timezone.utc).to_pydatetime()
                        return ts.tz_convert(timezone.utc).to_pydatetime()
                    except (ValueError, TypeError) as e:
                        logger.debug(f"Could not parse session timestamp '{val}': {e}")

    # 2. Fallback to EventDate for race or main event
    if slug == "race" or "race" in canonical_type.lower():
        event_date = event_row.get("EventDate")
        if pd.notna(event_date):
            try:
                ts = pd.to_datetime(event_date)
                if ts.tzinfo is None:
                    return ts.tz_localize(timezone.utc).to_pydatetime()
                return ts.tz_convert(timezone.utc).to_pydatetime()
            except (ValueError, TypeError) as e:
                logger.debug(f"Could not parse event_date '{event_date}': {e}")

    return None


def validate_and_format_session_results(
    session,
    expected_year: int,
    expected_round: int,
    event_name: str,
    circuit_name: str,
    country: str,
    canonical_type: str,
    original_session_name: str = ""
) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """
    Validates FastF1 session results and enriches with standard metadata columns.

    Checks:
    - Session results are non-empty.
    - Valid position and driver identifiers exist.
    - Session round matches expected round if present on session event.
    - Resolves duplicates if present.

    Enriches with metadata:
    - Year, Round, Race, Circuit, Country, Session, SessionDate, DataSource, CollectedAt
    """
    res = session.results.copy() if hasattr(session, "results") and session.results is not None else pd.DataFrame()
    if res.empty:
        return False, "Session results table is empty.", None

    # Check position column
    pos_col = "Position" if "Position" in res.columns else ("ClassifiedPosition" if "ClassifiedPosition" in res.columns else None)
    if not pos_col:
        return False, "Missing Position or ClassifiedPosition column.", None

    valid_positions = res[pos_col].dropna()
    if len(valid_positions) == 0:
        return False, "Session results contain no classified or finishing positions.", None

    # Check driver identifier column
    driver_col = next((c for c in ["Abbreviation", "Driver", "BroadcastName", "DriverNumber"] if c in res.columns), None)
    if not driver_col:
        return False, "No valid driver identifier column found in session results.", None

    # Check session round identity if available on session.event
    if hasattr(session, "event") and session.event is not None:
        if hasattr(session.event, "RoundNumber") and pd.notna(session.event.RoundNumber):
            try:
                sess_r = int(session.event.RoundNumber)
                if sess_r > 0 and sess_r != expected_round:
                    return False, f"Round identity mismatch: session event is round {sess_r}, expected {expected_round}.", None
            except (ValueError, TypeError):
                pass

    # Normalize driver identifiers first to ensure valid Abbreviation values
    from apexgrid.utils.driver_mapping import normalize_driver
    res = normalize_driver(res)

    # Exclude non-driver FIA course/service vehicles
    res = filter_competing_drivers(res)

    # Deduplicate drivers if duplicate records exist.
    # Never use empty or whitespace-only abbreviations as unique driver identifiers.
    # Reliable fallback order: DriverId -> FullName -> BroadcastName -> DriverNumber -> valid Abbreviation
    dedup_col = None
    for cand in ["DriverId", "FullName", "BroadcastName", "DriverNumber"]:
        if cand in res.columns:
            vals = res[cand].fillna("").astype(str).str.strip()
            if vals.ne("").all():
                dedup_col = cand
                break

    if dedup_col is None and "Abbreviation" in res.columns:
        vals = res["Abbreviation"].fillna("").astype(str).str.strip()
        if vals.ne("").all():
            dedup_col = "Abbreviation"

    if dedup_col and res[dedup_col].duplicated().any():
        dups = res[res[dedup_col].duplicated()][dedup_col].tolist()
        logger.warning(f"Deduplicating multiple rows for {dedup_col} in {canonical_type}: {dups}")
        res = res.drop_duplicates(subset=[dedup_col]).copy()

    # Session date resolution
    session_date = None
    if hasattr(session, "date") and session.date is not None:
        session_date = str(session.date)
    elif hasattr(session, "event") and session.event is not None and hasattr(session.event, "EventDate"):
        session_date = str(session.event.EventDate)

    # Attach canonical metadata columns
    res["Year"] = expected_year
    res["Round"] = expected_round
    res["Race"] = event_name
    res["Circuit"] = circuit_name
    res["Country"] = country
    res["Session"] = canonical_type
    res["OriginalSessionName"] = original_session_name or canonical_type
    res["SessionDate"] = session_date or ""
    res["DataSource"] = "FastF1"
    res["CollectedAt"] = datetime.now(timezone.utc).isoformat()

    return True, "VALID", res


def validate_and_format_practice_laps(
    session,
    expected_year: int,
    expected_round: int,
    event_name: str,
    circuit_name: str,
    country: str,
    canonical_type: str,
    original_session_name: str = "",
) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """
    Validates and formats practice lap telemetry from FastF1 for FP1, FP2, and FP3.
    Extracts lap times, stint, tire compound, and driver identifiers needed for
    race pace and tire degradation feature engineering.
    Falls back gracefully to session.results if lap-level telemetry is not present.
    Safely handles FastF1 DataNotLoadedError on historical sessions without lap data.
    """
    laps = None
    try:
        has_f1_support = getattr(session, "f1_api_support", True)
        if hasattr(session, "event") and session.event is not None and hasattr(session.event, "F1ApiSupport"):
            if session.event.F1ApiSupport is False:
                has_f1_support = False

        if has_f1_support:
            laps = getattr(session, "laps", None)
    except Exception as e:
        logger.info(f"Lap telemetry not loaded or unavailable for {session}: {e}")
        laps = None

    if laps is None or not isinstance(laps, pd.DataFrame) or laps.empty:
        return validate_and_format_session_results(
            session=session,
            expected_year=expected_year,
            expected_round=expected_round,
            event_name=event_name,
            circuit_name=circuit_name,
            country=country,
            canonical_type=canonical_type,
            original_session_name=original_session_name,
        )

    laps = laps.copy().reset_index(drop=True)
    if "LapTime" in laps.columns:
        try:
            if hasattr(laps["LapTime"], "dt"):
                laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()
            else:
                from apexgrid.utils.timing import timedelta_to_seconds
                laps["LapTimeSeconds"] = laps["LapTime"].apply(timedelta_to_seconds)
        except (ValueError, TypeError, AttributeError, KeyError) as e:
            logger.warning(f"Could not derive LapTimeSeconds for {session}: {e}")

    if "LapTimeSeconds" not in laps.columns:
        laps["LapTimeSeconds"] = np.nan

    # Filter competing drivers
    laps = filter_competing_drivers(laps)
    if laps is None or laps.empty:
        return False, "No competing drivers found in practice laps.", None

    driver_col = next((c for c in ["Abbreviation", "Driver", "BroadcastName", "DriverNumber"] if c in laps.columns), None)
    if not driver_col or laps[driver_col].dropna().empty:
        return False, "No valid driver identifier found in practice laps.", None

    keep_cols = [
        "Driver", "DriverNumber", "LapTime", "LapTimeSeconds", "LapNumber",
        "Stint", "Compound", "TyreLife", "Team", "Deleted"
    ]
    available = [c for c in keep_cols if c in laps.columns]
    practice_df = laps[available].copy()
    if "Driver" in practice_df.columns and "Abbreviation" not in practice_df.columns:
        practice_df["Abbreviation"] = practice_df["Driver"]
    if "LapTimeSeconds" not in practice_df.columns:
        practice_df["LapTimeSeconds"] = np.nan

    # Session date resolution
    session_date = None
    if hasattr(session, "date") and session.date is not None:
        session_date = str(session.date)
    elif hasattr(session, "event") and session.event is not None and hasattr(session.event, "EventDate"):
        session_date = str(session.event.EventDate)

    practice_df["Year"] = expected_year
    practice_df["Round"] = expected_round
    practice_df["Race"] = event_name
    practice_df["Circuit"] = circuit_name
    practice_df["Country"] = country
    practice_df["Session"] = canonical_type
    practice_df["OriginalSessionName"] = original_session_name or canonical_type
    practice_df["SessionDate"] = session_date or ""
    practice_df["DataSource"] = "FastF1"
    practice_df["CollectedAt"] = datetime.now(timezone.utc).isoformat()

    return True, "VALID", practice_df



def validate_and_format_session_laps(
    session,
    expected_year: int,
    expected_round: int,
    event_name: str,
    circuit_name: str,
    country: str,
    canonical_type: str,
    original_session_name: str = "",
) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """
    Extract and validate individual FastF1 laps for qualifying and race sessions.

    All available FastF1 lap columns are retained. This function deliberately
    does not fall back to driver-level session results when lap data is missing.
    """
    try:
        laps = getattr(session, "laps", None)
    except Exception as exc:
        return False, f"Lap data unavailable for {canonical_type}: {exc}", None

    if laps is None or not isinstance(laps, pd.DataFrame) or laps.empty:
        return False, f"No lap-level records available for {canonical_type}.", None

    laps = laps.copy().reset_index(drop=True)

    lap_observation_columns = {"LapNumber", "LapTime", "LapTimeSeconds"}
    if not lap_observation_columns.intersection(laps.columns):
        return False, f"{canonical_type} data does not contain lap-level fields.", None

    driver_columns = {
        "Abbreviation", "Driver", "FullName", "BroadcastName",
        "DriverId", "DriverNumber", "driver", "code",
    }
    from apexgrid.utils.driver_mapping import normalize_driver

    if not driver_columns.intersection(laps.columns):
        return False, f"No driver identifier column found in {canonical_type} laps.", None

    # normalize_driver() filters course vehicles internally. Its filter can
    # re-rank Position, so omit Position during normalization and retain the
    # original per-lap position values from the untouched frame.
    position_values = laps["Position"].copy() if "Position" in laps.columns else None
    normalized_input = laps.drop(columns=["Position"], errors="ignore")
    try:
        normalized = normalize_driver(normalized_input)
    except (TypeError, ValueError) as exc:
        return False, f"Could not normalize {canonical_type} lap drivers: {exc}", None

    if normalized is None or normalized.empty:
        return False, f"No competing driver laps found for {canonical_type}.", None

    laps = laps.loc[normalized.index].copy()
    laps["Abbreviation"] = normalized["Abbreviation"]

    if position_values is not None:
        laps["Position"] = position_values.loc[laps.index]

    if laps["Abbreviation"].fillna("").astype(str).str.strip().eq("").all():
        return False, f"No valid driver identifiers in {canonical_type} laps.", None

    # Derive numeric lap time while preserving the original LapTime column.
    if "LapTime" in laps.columns:
        from apexgrid.utils.timing import timedelta_to_seconds

        if pd.api.types.is_timedelta64_dtype(laps["LapTime"]):
            laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()
        else:
            laps["LapTimeSeconds"] = laps["LapTime"].apply(timedelta_to_seconds)
    elif "LapTimeSeconds" not in laps.columns:
        laps["LapTimeSeconds"] = np.nan

    session_date = None
    try:
        session_date = getattr(session, "date", None)
        if session_date is None:
            event = getattr(session, "event", None)
            session_date = getattr(event, "EventDate", None) if event is not None else None
    except Exception as exc:
        logger.debug(f"Could not resolve session date for {canonical_type}: {exc}")

    laps["Year"] = expected_year
    laps["Round"] = expected_round
    laps["Race"] = event_name
    laps["Circuit"] = circuit_name
    laps["Country"] = country
    laps["Session"] = canonical_type
    laps["OriginalSessionName"] = original_session_name or canonical_type
    laps["SessionDate"] = str(session_date) if session_date is not None else ""
    laps["DataSource"] = "FastF1"
    laps["CollectedAt"] = datetime.now(timezone.utc).isoformat()

    return True, "VALID", laps

def collect_round_data(
    year: int,
    round_num: int,
    event_row: pd.Series,
    output_dir: Path,
    track_dir: Optional[Path] = None,
    force: bool = False,
    session_mode: str = "prediction_only",
    include_practice: Optional[bool] = None,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collects required session data for a single Grand Prix round based on session_mode and stage.
    """
    event_name = str(event_row.get("EventName", f"Round {round_num}"))
    circuit_name = str(event_row.get("Location", event_row.get("Circuit", "")))
    country = str(event_row.get("Country", ""))

    format_info = detect_event_format_and_sessions(
        event_row,
        session_mode=session_mode,
        include_practice=include_practice,
        stage=stage,
    )
    is_sprint = format_info["is_sprint"]
    session_plan = format_info["session_plan"]

    round_successes = []
    round_skips = []
    round_failures = []
    round_unavailable = []
    session_statuses = {}

    for item in session_plan:
        c_type = item["canonical"]
        slug = item["slug"]
        candidates = item["candidates"]

        if year < 2018 and slug in ("fp1", "fp2", "fp3"):
            skip_msg = f"{c_type}: Practice telemetry unavailable in FastF1/Ergast for pre-2018 season {year}."
            round_unavailable.append(f"[PRE_2018_UNSUPPORTED] {skip_msg}")
            logger.info(f"    [SKIP] {skip_msg}")
            session_statuses[slug] = {
                "canonical": c_type,
                "status": "DATA_MISSING",
                "detail": skip_msg,
                "scheduled_date": None,
            }
            continue

        target_file = output_dir / f"{year}_round_{round_num}_{slug}.csv"
        track_target_file = (track_dir / f"{slug}.csv") if track_dir else None

        # Check if already present and valid (Incremental / Resumable)
        if target_file.exists() and not force:
            try:
                from apexgrid.data.session_validation import validate_session_csv
                valid, errors = validate_session_csv(target_file, slug)
                if valid:
                    existing_df = pd.read_csv(target_file)
                    skip_msg = f"{c_type} (file exists: {target_file.name}, {len(existing_df)} records)"
                    round_skips.append(skip_msg)
                    logger.info(f"    [SKIP] {skip_msg}")
                    session_statuses[slug] = {
                        "canonical": c_type,
                        "status": "SUCCESS",
                        "detail": skip_msg,
                        "scheduled_date": None,
                    }
                    # Also sync track dir if requested
                    if track_target_file and not track_target_file.exists():
                        track_target_file.parent.mkdir(parents=True, exist_ok=True)
                        existing_df.to_csv(track_target_file, index=False)
                    continue
                else:
                    logger.warning(f"Existing file {target_file.name} invalid ({'; '.join(errors)}). Re-collecting.")
            except Exception as e:
                logger.warning(f"Existing file {target_file.name} corrupted ({e}). Re-collecting.")

        # Check future session schedules BEFORE FastF1 downloads
        sched_dt = resolve_session_scheduled_time(event_row, c_type, slug, candidates)
        now_utc = datetime.now(timezone.utc)
        if sched_dt is not None and sched_dt > now_utc:
            status = "FUTURE_SESSION"
            err_summary = f"{c_type}: Scheduled for {sched_dt.strftime('%Y-%m-%d %H:%M UTC')}. Session has not yet taken place."
            round_unavailable.append(f"[FUTURE_SESSION] {err_summary}")
            logger.info(f"    [FUTURE] {err_summary}")
            session_statuses[slug] = {
                "canonical": c_type,
                "status": status,
                "detail": err_summary,
                "scheduled_date": sched_dt.isoformat(),
            }
            continue

        # Attempt download across candidates
        collected = False
        last_error = None
        source_unavailable = False

        for cand in candidates:
            if source_unavailable:
                break
            try:
                sess = fastf1.get_session(year, round_num, cand)

                # Detect historical session capabilities (pre-2018 or F1ApiSupport=False)
                has_f1_support = getattr(sess, "f1_api_support", True)
                if hasattr(sess, "event") and sess.event is not None and hasattr(sess.event, "F1ApiSupport"):
                    if sess.event.F1ApiSupport is False:
                        has_f1_support = False
                if year < 2018:
                    has_f1_support = False

                if has_f1_support:
                    # Qualifying sessions require race-control messages so FastF1 can determine
                    # deleted laps (track limits) when Ergast results are absent.
                    # Telemetry and weather remain disabled for performance and cache efficiency.
                    load_messages = slug in ("qualifying", "sprint_qualifying")
                    sess.load(telemetry=False, weather=False, messages=load_messages)
                else:
                    sess.load(laps=False, telemetry=False, weather=False, messages=False)

                # Avoid redundant candidate queries if historical archive has no data for this session
                if not has_f1_support and hasattr(sess, "results") and (sess.results is None or sess.results.empty):
                    last_error = f"{c_type} data is not available in Ergast archive for season {year}."
                    source_unavailable = True
                    break

                if slug in ("fp1", "fp2", "fp3"):
                    # Preserve the existing Practice extraction behaviour.
                    valid, msg, df = validate_and_format_practice_laps(
                        session=sess,
                        expected_year=year,
                        expected_round=round_num,
                        event_name=event_name,
                        circuit_name=circuit_name,
                        country=country,
                        canonical_type=c_type,
                        original_session_name=cand,
                    )
                elif has_f1_support:
                    # Modern FastF1 sessions: save individual Q/R and sprint laps.
                    valid, msg, df = validate_and_format_session_laps(
                        session=sess,
                        expected_year=year,
                        expected_round=round_num,
                        event_name=event_name,
                        circuit_name=circuit_name,
                        country=country,
                        canonical_type=c_type,
                        original_session_name=cand,
                    )
                else:
                    # Historical sources without FastF1 lap support retain results.
                    valid, msg, df = validate_and_format_session_results(
                        session=sess,
                        expected_year=year,
                        expected_round=round_num,
                        event_name=event_name,
                        circuit_name=circuit_name,
                        country=country,
                        canonical_type=c_type,
                        original_session_name=cand,
                    )

                if valid and df is not None and not df.empty:
                    tmp_file = target_file.with_suffix(".csv.tmp")
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    df.to_csv(tmp_file, index=False)
                    os.replace(tmp_file, target_file)

                    if track_target_file:
                        track_tmp = track_target_file.with_suffix(".csv.tmp")
                        track_target_file.parent.mkdir(parents=True, exist_ok=True)
                        df.to_csv(track_tmp, index=False)
                        os.replace(track_tmp, track_target_file)

                    success_msg = f"{c_type} ({len(df)} records via '{cand}')"
                    round_successes.append(success_msg)
                    logger.info(f"    [OK] Saved {success_msg}")
                    collected = True
                    break
                else:
                    last_error = msg
            except ValueError as ve:
                last_error = f"Invalid session identifier '{cand}': {ve}"
                logger.warning(f"FastF1 rejected candidate identifier '{cand}' for {c_type}: {ve}", exc_info=True)
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                logger.debug(f"Candidate '{cand}' for {c_type} failed: {e}", exc_info=True)

        if collected:
            session_statuses[slug] = {
                "canonical": c_type,
                "status": "SUCCESS",
                "detail": f"Saved {len(df)} records via '{cand}'",
                "scheduled_date": sched_dt.isoformat() if sched_dt else None,
            }
        else:
            if sched_dt is not None and (now_utc - sched_dt).total_seconds() < 86400 * 2:
                status = "NOT_YET_AVAILABLE"
                err_summary = f"{c_type}: Scheduled for {sched_dt.strftime('%Y-%m-%d %H:%M UTC')}; official results not yet available upstream ({last_error or 'no data published'})."
                round_unavailable.append(f"[NOT_YET_AVAILABLE] {err_summary}")
                logger.info(f"    [PENDING] {err_summary}")
            else:
                is_archive_gap = (
                    source_unavailable
                    or not last_error
                    or "not available" in last_error.lower()
                    or "empty" in last_error.lower()
                    or "archive" in last_error.lower()
                    or "not found" in last_error.lower()
                    or "zero drivers" in last_error.lower()
                    or "missing information" in last_error.lower()
                )
                if is_archive_gap:
                    status = "DATA_MISSING"
                    err_summary = f"{c_type}: {last_error or 'Session data not available in upstream archive.'}"
                    round_unavailable.append(f"[DATA_MISSING] {err_summary}")
                    logger.info(f"    [INFO] {err_summary}")
                else:
                    status = "COLLECTION_FAILED"
                    err_summary = f"{c_type}: Collection failed ({last_error})"
                    round_failures.append(err_summary)
                    logger.warning(f"    [FAIL] {err_summary}")

            session_statuses[slug] = {
                "canonical": c_type,
                "status": status,
                "detail": err_summary,
                "scheduled_date": sched_dt.isoformat() if sched_dt else None,
            }

    return {
        "round": round_num,
        "event_name": event_name,
        "circuit_name": circuit_name,
        "country": country,
        "is_sprint": is_sprint,
        "successes": round_successes,
        "skips": round_skips,
        "failures": round_failures,
        "unavailable": round_unavailable,
        "session_statuses": session_statuses,
    }


def collect_season_data(
    year: int,
    rounds: Optional[List[int]] = None,
    output_dir: Optional[Path] = None,
    force: bool = False,
    verbose: bool = True,
    session_mode: str = "prediction_only",
    include_practice: Optional[bool] = None,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collects season sessions for any championship year.
    Discovers all rounds, detects Sprint vs. Standard format, and collects sessions
    according to the chosen session_mode:
      - 'full': FP1, FP2, FP3, Qualifying, Race / Sprint
      - 'prediction_only': Qualifying, Race / Sprint (fast default)
      - 'practice_only': FP1, FP2, FP3

    Parameters
    ----------
    year : int
        Championship year (e.g. 2026, 2024).
    rounds : list of int, optional
        Explicit round numbers to collect. If None, dynamically discovers all positive rounds.
    output_dir : Path, optional
        Target directory. Defaults to data/raw/season/{year}/.
    force : bool, default False
        If True, re-downloads and overwrites existing valid CSV files.
    verbose : bool, default True
        If True, prints formatted terminal output.
    session_mode : str, default 'prediction_only'
        Session collection scope ('full', 'prediction_only', 'practice_only').
    include_practice : bool, optional
        If True, upgrades session_mode to 'full'.

    Returns
    -------
    dict with full summary statistics:
      - 'year', 'rounds_discovered', 'standard_count', 'sprint_count',
      - 'successes', 'skips', 'failures', 'unavailable', 'round_summaries'
    """
    if include_practice is True and session_mode == "prediction_only":
        session_mode = "full"
    elif include_practice is False and session_mode == "full":
        session_mode = "prediction_only"

    from apexgrid.utils.paths import get_runtime_root
    root = get_runtime_root()
    out_dir = output_dir or (root / "data" / "raw" / "season" / str(year))
    cache_dir = root / "data" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    fastf1.Cache.enable_cache(str(cache_dir))

    if verbose:
        print("\n" + "=" * 80)
        print(f"FASTF1 FULL SEASON DATA COLLECTION: {year}")
        print("=" * 80)
        mode_str = "Full Weekend (Practice, Quali & Race)" if session_mode == "full" else (
            "Race Prediction (Quali & Race)" if session_mode == "prediction_only" else "Practice Sessions Only"
        )
        print(f"Collection Mode: {mode_str}")
        print("=" * 80 + "\n")

    logger.info(f"Discovering schedule for championship season {year}...")
    try:
        schedule = fastf1.get_event_schedule(year)
    except Exception as e:
        err_msg = f"Failed to retrieve season schedule for {year}: {e}"
        logger.error(err_msg)
        if verbose:
            print(f"[ERROR] {err_msg}\n")
        return {
            "year": year,
            "rounds_discovered": [],
            "standard_count": 0,
            "sprint_count": 0,
            "successes": [],
            "skips": [],
            "failures": [err_msg],
            "unavailable": [],
            "round_summaries": [],
        }

    # Discover valid championship rounds
    if rounds is None:
        if not schedule.empty and "RoundNumber" in schedule.columns:
            valid_rounds = pd.to_numeric(schedule["RoundNumber"], errors="coerce").dropna()
            rounds = sorted([int(r) for r in valid_rounds.unique() if int(r) > 0])
        else:
            rounds = []

    if not rounds:
        warn_msg = f"Could not discover any positive championship rounds for {year}."
        logger.warning(warn_msg)
        if verbose:
            print(f"[WARNING] {warn_msg}\n")
        return {
            "year": year,
            "rounds_discovered": [],
            "standard_count": 0,
            "sprint_count": 0,
            "successes": [],
            "skips": [],
            "failures": [warn_msg],
            "unavailable": [],
            "round_summaries": [],
        }

    if verbose:
        print(f"Discovered {len(rounds)} championship rounds for season {year}.\n")

    total_successes = []
    total_skips = []
    total_failures = []
    total_unavailable = []
    round_summaries = []
    standard_count = 0
    sprint_count = 0

    for r in rounds:
        match = schedule[schedule["RoundNumber"] == r]
        if match.empty:
            msg = f"Round {r} not found in {year} schedule."
            logger.info(msg)
            total_unavailable.append(msg)
            continue

        event_row = match.iloc[0]
        event_name = str(event_row.get("EventName", f"Round {r}"))
        circuit_loc = str(event_row.get("Location", event_row.get("Country", "")))

        format_info = detect_event_format_and_sessions(
            event_row,
            session_mode=session_mode,
            include_practice=include_practice,
            stage=stage,
        )
        is_sprint = format_info["is_sprint"]

        if is_sprint:
            sprint_count += 1
            fmt_label = "[SPRINT WEEKEND]"
        else:
            standard_count += 1
            fmt_label = "[STANDARD]"

        if verbose:
            loc_str = f" ({circuit_loc})" if circuit_loc else ""
            print(f"Round {r:2d}: {event_name}{loc_str} {fmt_label}")

        r_summary = collect_round_data(
            year=year,
            round_num=r,
            event_row=event_row,
            output_dir=out_dir,
            force=force,
            session_mode=session_mode,
            include_practice=include_practice,
            stage=stage,
        )

        round_summaries.append(r_summary)
        for s in r_summary["successes"]:
            total_successes.append(f"R{r} {s}")
            if verbose:
                print(f"  -> {s}")
        for s in r_summary["skips"]:
            total_skips.append(f"R{r} {s}")
            if verbose:
                print(f"  -> [SKIPPED] {s}")
        for u in r_summary["unavailable"]:
            total_unavailable.append(f"R{r} {u}")
            if verbose:
                print(f"  -> [UNAVAILABLE] {u}")
        for f in r_summary["failures"]:
            total_failures.append(f"R{r} {f}")
            if verbose:
                print(f"  -> [FAILED] {f}")
        if verbose:
            print()

    # Final summary report
    if verbose:
        print("=" * 80)
        print(f"SEASON {year} DATA COLLECTION SUMMARY")
        print("=" * 80)
        print(f"Total Rounds Discovered  : {len(rounds)}")
        print(f"Standard Grand Prix      : {standard_count}")
        print(f"Sprint Grand Prix        : {sprint_count}")
        print(f"Sessions Collected (New) : {len(total_successes)}")
        print(f"Sessions Skipped (Exist) : {len(total_skips)}")
        print(f"Sessions Unavailable    : {len(total_unavailable)}")
        print(f"Sessions Failed          : {len(total_failures)}")
        print(f"Storage Directory        : {out_dir}")
        print("=" * 80 + "\n")

    return {
        "year": year,
        "rounds_discovered": rounds,
        "standard_count": standard_count,
        "sprint_count": sprint_count,
        "successes": total_successes,
        "skips": total_skips,
        "failures": total_failures,
        "unavailable": total_unavailable,
        "round_summaries": round_summaries,
    }


def collect_grand_prix(
    track_id: str,
    year: Optional[int] = None,
    force: bool = False,
    output_dir: Optional[Path] = None,
    season_output_dir: Optional[Path] = None,
    verbose: bool = True,
    session_mode: str = "prediction_only",
    include_practice: Optional[bool] = None,
    stage: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Collects required session data for an individual Grand Prix circuit based on session_mode and stage.
    """
    from apexgrid.utils.season_utils import get_active_season
    year = year or get_active_season()
    if include_practice is True and session_mode == "prediction_only":
        session_mode = "full"
    elif include_practice is False and session_mode == "full":
        session_mode = "prediction_only"

    from apexgrid.utils.paths import get_runtime_root
    root = get_runtime_root()
    from apexgrid.utils.paths import get_config_path
    config_file = get_config_path("tracks.json")
    with open(config_file, "r", encoding="utf-8") as f:
        tracks_config = json.load(f).get("tracks", {})

    from apexgrid.data.collect_track import get_event_by_track_id

    event_row = get_event_by_track_id(year, track_id, tracks_config)
    round_num = int(event_row["RoundNumber"])
    event_name = event_row["EventName"]
    circuit_loc = event_row.get("Location", "")

    s_dir = season_output_dir or (root / "data" / "raw" / "season" / str(year))
    t_dir = output_dir or (root / "data" / "raw" / "tracks" / track_id.lower().strip() / str(year))
    cache_dir = root / "data" / "cache"

    s_dir.mkdir(parents=True, exist_ok=True)
    t_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    fastf1.Cache.enable_cache(str(cache_dir))

    format_info = detect_event_format_and_sessions(
        event_row,
        session_mode=session_mode,
        include_practice=include_practice,
        stage=stage,
    )
    is_sprint = format_info["is_sprint"]

    if verbose:
        print("\n" + "=" * 80)
        print(f"INDIVIDUAL GRAND PRIX DATA COLLECTION: {event_name.upper()} ({track_id.upper()}) {year}")
        print("=" * 80)
        print(f"Championship Round: Round {round_num}")
        print(f"Circuit Location  : {circuit_loc}")
        print(f"Weekend Format    : {'SPRINT WEEKEND' if is_sprint else 'STANDARD GRAND PRIX'}")
        mode_str = "Full Weekend (Practice, Quali & Race)" if session_mode == "full" else (
            "Race Prediction (Quali & Race)" if session_mode == "prediction_only" else "Practice Sessions Only"
        )
        print(f"Collection Scope  : {mode_str}")
        print("=" * 80 + "\n")

    r_summary = collect_round_data(
        year=year,
        round_num=round_num,
        event_row=event_row,
        output_dir=s_dir,
        track_dir=t_dir,
        force=force,
        session_mode=session_mode,
        include_practice=include_practice,
        stage=stage,
    )

    if verbose:
        for s in r_summary["successes"]:
            print(f"  [OK] {s}")
        for s in r_summary["skips"]:
            print(f"  [SKIP] {s}")
        for u in r_summary["unavailable"]:
            print(f"  [INFO] {u}")
        for f in r_summary["failures"]:
            print(f"  [FAIL] {f}")
        print("\n" + "=" * 80)
        print(f"COLLECTION SUMMARY: {track_id.upper()} {year}")
        print("=" * 80)
        print(f"Sessions Collected (New) : {len(r_summary['successes'])}")
        print(f"Sessions Skipped (Exist) : {len(r_summary['skips'])}")
        print(f"Sessions Unavailable    : {len(r_summary['unavailable'])}")
        print(f"Sessions Failed          : {len(r_summary['failures'])}")
        print(f"Track Data Directory     : {t_dir}")
        print(f"Season Data Directory    : {s_dir}")
        print("=" * 80 + "\n")

    return r_summary


if __name__ == "__main__":
    from apexgrid.utils.season_utils import get_active_season
    parser = argparse.ArgumentParser(description="Collect FastF1 Season Data (Qualifying & Race)")
    parser.add_argument("--year", type=int, default=get_active_season(), help="Season championship year")
    parser.add_argument("--rounds", type=int, nargs="+", default=None, help="Explicit round numbers to collect")
    parser.add_argument("--force", action="store_true", help="Force re-collection of existing session files")
    parser.add_argument(
        "--session-mode",
        choices=["full", "prediction_only", "practice_only"],
        default="prediction_only",
        help="Session mode: 'full' (all sessions), 'prediction_only' (Quali + Race), 'practice_only' (FP only)"
    )
    parser.add_argument(
        "--include-practice",
        action="store_true",
        help="Include practice sessions (FP1, FP2, FP3)"
    )
    args = parser.parse_args()

    collect_season_data(
        year=args.year,
        rounds=args.rounds,
        force=args.force,
        session_mode=args.session_mode,
        include_practice=args.include_practice
    )
