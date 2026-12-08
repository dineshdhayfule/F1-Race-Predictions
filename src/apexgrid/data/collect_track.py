"""
Reusable Track Weekend Data Collector.
Collects current weekend sessions (FP1, FP2, FP3, Qualifying) for any configured track.
Strictly excludes target race result during pre-race data collection.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import fastf1
import pandas as pd

from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("collect_track")


def format_year_range(years: Optional[List[int]]) -> str:
    """
    Format a list of years into readable ranges (e.g., '2022–2025' or '2018–2019, 2022–2025').
    """
    if not years:
        return "None configured"

    valid_years = []
    for y in years:
        try:
            valid_years.append(int(y))
        except (ValueError, TypeError):
            continue

    if not valid_years:
        return "None configured"

    sorted_years = sorted(set(valid_years))
    ranges = []
    start = sorted_years[0]
    prev = start

    for y in sorted_years[1:]:
        if y == prev + 1:
            prev = y
        else:
            if start == prev:
                ranges.append(str(start))
            else:
                ranges.append(f"{start}–{prev}")
            start = y
            prev = y

    if start == prev:
        ranges.append(str(start))
    else:
        ranges.append(f"{start}–{prev}")

    return ", ".join(ranges)


def get_event_by_track_id(
    year: int,
    track_id: str,
    tracks_config: Optional[dict] = None,
    root_dir: Optional[Path] = None,
):
    track_key = resolve_circuit_key(track_id, root_dir=root_dir)
    if not track_key and isinstance(tracks_config, dict):
        raw_id = str(track_id).lower().strip().replace("-", "_").replace(" ", "_")
        if raw_id in tracks_config:
            track_key = raw_id
    track_key = track_key or str(track_id).lower().strip().replace("-", "_").replace(" ", "_")
    from apexgrid.data.calendar_service import CalendarService

    event = CalendarService(root_dir=root_dir).get_event_by_circuit(year, track_key)
    if event is None:
        raise RuntimeError(f"Could not locate {track_id} in the {year} season schedule.")

    event_row = {
        "RoundNumber": event.round_number,
        "EventName": event.event_name,
        "OfficialEventName": event.official_event_name,
        "Country": event.country,
        "Location": event.location,
        "EventDate": event.event_date,
        "EventFormat": event.event_format,
    }
    for session_index, (session_name, session_date) in enumerate(event.sessions.items(), start=1):
        if session_index > 5:
            break
        event_row[f"Session{session_index}"] = session_name
        event_row[f"Session{session_index}DateUtc"] = session_date
    return pd.Series(event_row)


def save_practice_laps(session, target_path: Path, force: bool = False):
    if target_path.exists() and not force:
        logger.info(f"  [SKIP] {target_path.name} already exists.")
        return pd.read_csv(target_path)

    try:
        if getattr(session, "f1_api_support", True):
            session.load(telemetry=False, weather=False, messages=False)
            laps = getattr(session, "laps", None)
        else:
            session.load(laps=False, telemetry=False, weather=False, messages=False)
            laps = None

        if laps is None or len(laps) == 0:
            logger.info(f"  [INFO] No lap data found for {session.name}.")
            return None

        laps = laps.copy().reset_index(drop=True)
        if "LapTime" in laps.columns:
            lap_times = laps["LapTime"]
            if hasattr(lap_times, "dt"):
                laps["LapTimeSeconds"] = lap_times.dt.total_seconds()
            else:
                laps["LapTimeSeconds"] = pd.to_timedelta(lap_times, errors="coerce").dt.total_seconds()
        else:
            return None

        # Filter keep columns
        keep = [
            "Driver", "DriverNumber", "LapTime", "LapTimeSeconds", "LapNumber",
            "Stint", "Compound", "TyreLife", "Team", "Deleted", "PitInTime", "PitOutTime"
        ]
        available = [c for c in keep if c in laps.columns]
        practice_data = laps[available].copy()
        event_date = getattr(session.event, "EventDate", None)
        if pd.notna(event_date):
            try:
                event_year = int(pd.Timestamp(event_date).year)
            except (ValueError, TypeError):
                event_year = datetime.now(timezone.utc).year
        else:
            event_year = datetime.now(timezone.utc).year
        practice_data["Year"] = event_year
        practice_data["Race"] = session.event.EventName
        practice_data["Session"] = session.name

        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target_path.with_suffix(".csv.tmp")
        practice_data.to_csv(tmp_target, index=False)
        os.replace(tmp_target, target_path)
        driver_col = next((c for c in ("Driver", "Abbreviation", "DriverNumber") if c in practice_data.columns), None)
        n_drivers = practice_data[driver_col].nunique() if driver_col else 0
        logger.info(f"  [OK] Saved {target_path.name}: {n_drivers} drivers, {len(practice_data)} laps.")
        return practice_data
    except Exception as e:
        logger.info(f"  [INFO] {session.name} not available: {e}")
        return None


def collect_track_data(
    track_id: str,
    year: Optional[int] = None,
    force: bool = False,
    session_mode: str = "prediction_only",
    stage: Optional[str] = None,
) -> dict:
    """
    Collects session data for a specific Grand Prix track.
    Respects stage and session_mode when specified, defaulting to race prediction sessions.
    """
    from apexgrid.data.collect_season import collect_grand_prix
    from apexgrid.utils.season_utils import get_active_season
    track_id = resolve_circuit_key(track_id) or str(track_id).lower().strip().replace("-", "_").replace(" ", "_")
    year = year or get_active_season()
    return collect_grand_prix(
        track_id=track_id,
        year=year,
        force=force,
        session_mode=session_mode,
        stage=stage,
    )



def collect_historical_track_data(
    track_id: str,
    years: Optional[List[int]] = None,
    output_dir: Optional[Path] = None,
    force: bool = False,
    tracks_config: Optional[dict] = None,
) -> dict:
    """
    Collects historical Race and Qualifying session data for a configured track
    using the year ranges specified in config/tracks.json (or passed explicitly).

    Saves individual session files:
      {track_id}_{year}_race.csv
      {track_id}_{year}_qualifying.csv
    and combined historical files:
      {track_id}_historical_races.csv
      {track_id}_historical_qualifying.csv
    compatible with DataLoader.load_historical_track_data.

    Safely skips existing files when force=False.
    Returns a dict with successes, skips, and failures.
    """
    from apexgrid.utils.circuit_mapping import load_tracks_config
    from apexgrid.utils.paths import get_runtime_root
    root = get_runtime_root()
    if tracks_config is None:
        tracks_config = load_tracks_config(root_dir=root)

    t_key = resolve_circuit_key(track_id) or track_id.lower().strip().replace("-", "_").replace(" ", "_")
    info = tracks_config.get(t_key)
    display_name = info.get("display_name", t_key.title()) if info else t_key.title()

    successes = []
    skips = []
    failures = []

    if not info:
        msg = f"Unknown circuit key '{track_id}'."
        failures.append(msg)
        logger.error(msg)
        return {
            "track": t_key,
            "circuit_name": display_name,
            "successes": successes,
            "skips": skips,
            "failures": failures,
        }

    # Determine years to collect dynamically up to the active championship season
    if years is None:
        from apexgrid.utils.season_utils import get_active_season

        active_year = get_active_season()
        hist_avail = info.get("historical_data_available", True)
        configured_years = sorted(
            {int(y) for y in info.get("historical_years", []) if int(y) >= 2018}
        )
        if configured_years:
            last_cfg = max(configured_years)
            if active_year > last_cfg:
                configured_years.extend(range(last_cfg + 1, active_year + 1))
            years = [y for y in configured_years if y <= active_year]
        elif hist_avail:
            start_year = max(2018, int(info.get("first_gp_year") or 2018))
            years = list(range(start_year, active_year + 1))
        else:
            msg = f"Historical collection disabled for {display_name} (historical_data_available: {hist_avail})."
            skips.append(msg)
            logger.info(f"  [SKIP] {msg}")
            return {
                "track": t_key,
                "circuit_name": display_name,
                "successes": successes,
                "skips": skips,
                "failures": failures,
            }

    # Target directory setup
    from apexgrid.utils.paths import enable_fastf1_cache, resolve_config_file
    raw_dir_rel = "data/raw"
    settings_path = resolve_config_file("settings.json", root)
    if settings_path.exists():
        try:
            raw_dir_rel = json.loads(settings_path.read_text(encoding="utf-8")).get("paths", {}).get("raw_data_dir") or raw_dir_rel
        except (OSError, ValueError, TypeError):
            pass
    raw_base = Path(raw_dir_rel).expanduser()
    raw_root = raw_base.resolve() if raw_base.is_absolute() else (root / raw_base).resolve()
    hist_dir = output_dir or (raw_root / "tracks" / t_key / "history")
    hist_dir.mkdir(parents=True, exist_ok=True)

    enable_fastf1_cache(root)
    logger.info(f"Collecting historical data for {display_name} ({t_key}) across years: {years}")

    newly_saved_race = False
    newly_saved_quali = False

    for y in sorted(years):
        # 1. Locate event in season schedule
        try:
            event = get_event_by_track_id(y, t_key, tracks_config, root_dir=root)
            round_num = int(event["RoundNumber"])
            event_name = event["EventName"]
        except Exception as e:
            msg = f"{y}: Could not locate event in schedule ({e})"
            skips.append(msg)
            logger.info(f"  [SKIP] {msg}")
            continue

        # 2. Race session
        race_file = hist_dir / f"{t_key}_{y}_race.csv"
        from apexgrid.data.session_validation import validate_session_csv
        race_is_valid = False
        if race_file.exists() and not force:
            race_is_valid, _ = validate_session_csv(race_file, "race")
            if race_is_valid:
                skips.append(f"{y} Race: file already exists ({race_file.name})")
                logger.info(f"  [SKIP] {y} Race already exists ({race_file.name}).")

        if not race_is_valid:
            try:
                r_sess = fastf1.get_session(y, round_num, "R")
                if y < 2018 or not getattr(r_sess, "f1_api_support", True):
                    r_sess.load(laps=False, telemetry=False, weather=False, messages=False)
                else:
                    r_sess.load(telemetry=False, weather=False, messages=False)
                res = r_sess.results.copy()
                if not res.empty and "Position" in res.columns and res["Position"].dropna().shape[0] > 0:
                    from apexgrid.utils.driver_mapping import filter_competing_drivers, normalize_driver_series
                    if "Abbreviation" in res.columns:
                        res["Abbreviation"] = normalize_driver_series(res["Abbreviation"])
                    res = filter_competing_drivers(res)
                    res["Year"] = y
                    res["Race"] = event_name
                    res["Session"] = "Race"
                    tmp_race = race_file.with_suffix(".csv.tmp")
                    res.to_csv(tmp_race, index=False)
                    os.replace(tmp_race, race_file)
                    successes.append(f"{y} Race ({len(res)} drivers)")
                    newly_saved_race = True
                    logger.info(f"  [OK] Saved {y} Race: {len(res)} drivers.")
                else:
                    msg = f"{y} Race: session results empty or no classified positions"
                    skips.append(msg)
                    logger.info(f"  [SKIP] {msg}")
            except Exception as e:
                msg = f"{y} Race: {e}"
                failures.append(msg)
                logger.warning(f"  [FAIL] {msg}")

        # 3. Qualifying session
        quali_file = hist_dir / f"{t_key}_{y}_qualifying.csv"
        quali_is_valid = False
        if quali_file.exists() and not force:
            quali_is_valid, _ = validate_session_csv(quali_file, "qualifying")
            if quali_is_valid:
                skips.append(f"{y} Qualifying: file already exists ({quali_file.name})")
                logger.info(f"  [SKIP] {y} Qualifying already exists ({quali_file.name}).")

        if not quali_is_valid:
            try:
                q_sess = fastf1.get_session(y, round_num, "Q")
                if y < 2018 or not getattr(q_sess, "f1_api_support", True):
                    q_sess.load(laps=False, telemetry=False, weather=False, messages=False)
                else:
                    q_sess.load(telemetry=False, weather=False, messages=False)
                res = q_sess.results.copy()
                if not res.empty and "Position" in res.columns and res["Position"].dropna().shape[0] > 0:
                    from apexgrid.utils.driver_mapping import filter_competing_drivers, normalize_driver_series
                    if "Abbreviation" in res.columns:
                        res["Abbreviation"] = normalize_driver_series(res["Abbreviation"])
                    res = filter_competing_drivers(res)
                    res["Year"] = y
                    res["Race"] = event_name
                    res["Session"] = "Qualifying"
                    tmp_quali = quali_file.with_suffix(".csv.tmp")
                    res.to_csv(tmp_quali, index=False)
                    os.replace(tmp_quali, quali_file)
                    successes.append(f"{y} Qualifying ({len(res)} drivers)")
                    newly_saved_quali = True
                    logger.info(f"  [OK] Saved {y} Qualifying: {len(res)} drivers.")
                else:
                    msg = f"{y} Qualifying: session results empty or no positions"
                    skips.append(msg)
                    logger.info(f"  [SKIP] {msg}")
            except Exception as e:
                msg = f"{y} Qualifying: {e}"
                failures.append(msg)
                logger.warning(f"  [FAIL] {msg}")

    # Build or update combined historical files
    combined_r_file = hist_dir / f"{t_key}_historical_races.csv"
    combined_q_file = hist_dir / f"{t_key}_historical_qualifying.csv"

    # Only regenerate combined files if new files were saved, if combined file is missing, or force=True
    if newly_saved_race or not combined_r_file.exists() or force:
        r_files = sorted(hist_dir.glob(f"{t_key}_*_race.csv"))
        r_files = [f for f in r_files if f.name != combined_r_file.name]
        dfs = []
        for rf in r_files:
            try:
                df = pd.read_csv(rf)
                if not df.empty:
                    dfs.append(df)
            except (OSError, ValueError, KeyError) as e:
                logger.warning(f"Could not read race CSV {rf}: {e}")
        if dfs:
            combined_r = pd.concat(dfs, ignore_index=True)
            from apexgrid.utils.json_cache import atomic_write_csv

            atomic_write_csv(combined_r, combined_r_file)
            logger.info(f"  [OK] Updated {combined_r_file.name}: {len(combined_r)} rows across {len(dfs)} seasons.")

    if newly_saved_quali or not combined_q_file.exists() or force:
        q_files = sorted(hist_dir.glob(f"{t_key}_*_qualifying.csv"))
        q_files = [f for f in q_files if f.name != combined_q_file.name]
        dfs = []
        for qf in q_files:
            try:
                df = pd.read_csv(qf)
                if not df.empty:
                    dfs.append(df)
            except (OSError, ValueError, KeyError) as e:
                logger.warning(f"Could not read qualifying CSV {qf}: {e}")
        if dfs:
            combined_q = pd.concat(dfs, ignore_index=True)
            from apexgrid.utils.json_cache import atomic_write_csv

            atomic_write_csv(combined_q, combined_q_file)
            logger.info(f"  [OK] Updated {combined_q_file.name}: {len(combined_q)} rows across {len(dfs)} seasons.")

    return {
        "track": t_key,
        "circuit_name": display_name,
        "successes": successes,
        "skips": skips,
        "failures": failures,
    }


if __name__ == "__main__":
    from apexgrid.utils.season_utils import get_active_season
    parser = argparse.ArgumentParser(description="Collect Weekend Session Data for Track")
    parser.add_argument("--track", type=str, required=True)
    parser.add_argument("--year", type=int, default=get_active_season())
    parser.add_argument("--historical", action="store_true", help="Collect historical race & qualifying sessions")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.historical:
        collect_historical_track_data(args.track, force=args.force)
    else:
        collect_track_data(args.track, args.year, force=args.force)
