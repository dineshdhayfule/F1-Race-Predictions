"""
ApexGrid — Historical Session Results Service (Option 1)
=========================================================
Retrieves and structures classified race results, qualifying classifications,
sprint classifications, and practice session timings across Formula 1 history (1950–2026).
"""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from apexgrid.data.data_loader import DataLoader
from apexgrid.historical.api_client import HistoricalAPIClient, HistoricalAPIError
from apexgrid.historical.classification_service import HistoricalClassificationService
from apexgrid.historical.models import (
    QualifyingResultEntry,
    RaceResultEntry,
    SprintResultEntry,
    calculate_positions_gained,
)
from apexgrid.historical.qualifying_service import HistoricalQualifyingService
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("historical_session_results")


def _clean_csv_text(value: Any, fallback: Optional[str] = None) -> Optional[str]:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    if not text or text.lower() in ("nan", "nat", "none", "null"):
        return fallback
    return text


def _optional_csv_int(value: Any) -> Optional[int]:
    if value is None or pd.isna(value):
        return None
    try:
        numeric = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return int(numeric) if math.isfinite(numeric) and numeric.is_integer() else None


def _format_lap_str(val: Any) -> Optional[str]:
    """Helper to convert raw lap time/timedelta strings to clean format (e.g. 1:28.723)."""
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "nat", "none"):
        return None
    # Handle timedelta formats like '0 days 00:01:27.869000'
    if "days" in s:
        s = s.split()[-1]
    clock_match = re.fullmatch(r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)", s)
    if clock_match:
        hours, minutes, seconds = clock_match.groups()
        s = f"{int(hours) * 60 + int(minutes)}:{seconds}"
    elif s.startswith("00:"):
        s = s[3:]
    if s.startswith("0") and len(s) > 1 and s[1].isdigit():
        s = s[1:]
    if "." in s:
        base, frac = s.split(".", 1)
        if len(frac) > 3:
            frac = frac[:3]
        s = f"{base}.{frac}"
    return s


def _validate_season_round(season: int, round_num: int) -> Tuple[int, int]:
    if isinstance(season, bool) or not isinstance(season, int) or season < 1950 or season > 2100:
        raise ValueError(f"Invalid season: {season!r}")
    if isinstance(round_num, bool) or not isinstance(round_num, int) or round_num < 1 or round_num > 100:
        raise ValueError(f"Invalid round_num: {round_num!r}")
    return season, round_num


class SessionResultsService:
    """Service for retrieving official session finishing classifications and telemetry."""

    def __init__(
        self,
        api_client: Optional[HistoricalAPIClient] = None,
        data_loader: Optional[DataLoader] = None,
        root_dir: Optional[Path] = None,
    ):
        self.api_client = api_client or HistoricalAPIClient()
        self.classification_service = HistoricalClassificationService(api_client=self.api_client)
        self.qualifying_service = HistoricalQualifyingService(api_client=self.api_client)
        from apexgrid.utils.paths import get_runtime_root
        self.root_dir = Path(root_dir) if root_dir else get_runtime_root()
        self.data_loader = data_loader or DataLoader(root_dir=self.root_dir)

    def is_sprint_round(self, season: int, round_num: int) -> bool:
        """
        Determines dynamically whether a round was or is a Sprint weekend.
        Sprint weekends exist strictly from 2021 onwards.
        Checks local season ground truth files first, then DataLoader, then API.
        """
        season, round_num = _validate_season_round(season, round_num)
        if season < 2021:
            return False

        # 1. Check local ground-truth files
        season_dirs = [
            self.root_dir / "data" / "raw" / "season" / str(season),
            self.root_dir / "data" / "processed" / "season" / str(season),
        ]
        for sdir in season_dirs:
            if sdir.exists():
                for pattern in (
                    f"{season}_round_{round_num}_sprint_race.csv",
                    f"{season}_round_{round_num}_sprint_qualifying.csv",
                    f"{season}_round_{round_num}_sq.csv",
                ):
                    if (sdir / pattern).exists():
                        return True

        # 2. Check DataLoader historical sprint round detection
        try:
            if self.data_loader.is_historical_sprint_round(season, round_num):
                return True
        except (OSError, ValueError, KeyError, AttributeError) as e:
            logger.debug(f"Historical sprint round check failed for {season} R{round_num}: {e}")

        # 3. Check API for 2021+ historical seasons
        endpoint = f"{season}/{round_num}/sprint"
        try:
            response = self.api_client.get_json(endpoint)
            mrdata = response.get("MRData") if isinstance(response, dict) else None
            mrdata = mrdata if isinstance(mrdata, dict) else {}
            race_table = mrdata.get("RaceTable")
            race_table = race_table if isinstance(race_table, dict) else {}
            races = race_table.get("Races")
            races = races if isinstance(races, list) else []
            race = races[0] if races and isinstance(races[0], dict) else {}
            sprint_results = race.get("SprintResults")
            if isinstance(sprint_results, list) and sprint_results:
                return True
        except (HistoricalAPIError, OSError, ValueError, KeyError, TypeError) as e:
            logger.debug(f"API sprint check failed for {season} R{round_num}: {e}")

        return False

    def get_race_results(self, season: int, round_num: int) -> List[RaceResultEntry]:
        """
        Retrieves official Grand Prix race finishing classification.
        Falls back to local season CSV files if provider API returns empty.
        """
        season, round_num = _validate_season_round(season, round_num)
        results = self.classification_service.get_race_classification(season, round_num)
        if results:
            return results

        # Fallback to local file (e.g. for simulated season 2026 or offline)
        local_file = self.root_dir / "data" / "raw" / "season" / str(season) / f"{season}_round_{round_num}_race.csv"
        if not local_file.exists():
            local_file = self.root_dir / "data" / "processed" / "season" / str(season) / f"{season}_round_{round_num}_race.csv"

        if local_file.exists():
            return self._parse_local_race_file(local_file)

        return []

    def get_qualifying_results(self, season: int, round_num: int) -> List[QualifyingResultEntry]:
        """
        Retrieves official qualifying results.
        Falls back to local season CSV files if provider API returns empty.
        """
        season, round_num = _validate_season_round(season, round_num)
        results = self.qualifying_service.get_round_qualifying(season, round_num)
        if results:
            return results

        local_file = self.root_dir / "data" / "raw" / "season" / str(season) / f"{season}_round_{round_num}_qualifying.csv"
        if not local_file.exists():
            local_file = self.root_dir / "data" / "processed" / "season" / str(season) / f"{season}_round_{round_num}_qualifying.csv"

        if local_file.exists():
            return self._parse_local_qualifying_file(local_file, is_sprint_quali=False)

        return []

    def get_sprint_results(self, season: int, round_num: int) -> List[SprintResultEntry]:
        """
        Retrieves official sprint session classification for sprint weekends (2021+).
        Returns empty list if no sprint was held.
        """
        if season < 2021:
            return []

        endpoint = f"{season}/{round_num}/sprint"
        try:
            response = self.api_client.get_json(endpoint)
            mrdata = response.get("MRData") if isinstance(response, dict) else None
            mrdata = mrdata if isinstance(mrdata, dict) else {}
            race_table = mrdata.get("RaceTable")
            race_table = race_table if isinstance(race_table, dict) else {}
            races = race_table.get("Races")
            races = races if isinstance(races, list) else []
            race = races[0] if races and isinstance(races[0], dict) else {}
            sprint_results_raw = race.get("SprintResults")
            if isinstance(sprint_results_raw, list) and sprint_results_raw:
                results: List[SprintResultEntry] = []
                for item in sprint_results_raw:
                    if not isinstance(item, dict):
                        continue
                    pos_text = str(item.get("positionText", "")).strip()
                    try:
                        pos = int(item.get("position", 0))
                    except (ValueError, TypeError, OverflowError):
                        pos = None

                    drv = item.get("Driver")
                    drv = drv if isinstance(drv, dict) else {}
                    driver_id = (_clean_csv_text(drv.get("driverId")) or "unknown").lower()
                    given = _clean_csv_text(drv.get("givenName"), "")
                    family = _clean_csv_text(drv.get("familyName"), "")
                    driver_name = f"{given} {family}".strip() or driver_id

                    constructor = item.get("Constructor")
                    constructor = constructor if isinstance(constructor, dict) else {}
                    constructor_name = _clean_csv_text(constructor.get("name"), "Unknown")

                    grid = _optional_csv_int(item.get("grid"))
                    laps = _optional_csv_int(item.get("laps")) or 0
                    try:
                        points = float(item.get("points", 0.0) or 0.0)
                        if not math.isfinite(points):
                            points = 0.0
                    except (ValueError, TypeError, OverflowError):
                        points = 0.0

                    status = _clean_csv_text(item.get("status"), "Unknown")
                    time_obj = item.get("Time")
                    time_str = _clean_csv_text(time_obj.get("time")) if isinstance(time_obj, dict) else None

                    results.append(
                        SprintResultEntry(
                            position=pos,
                            position_text=pos_text,
                            driver_id=driver_id,
                            driver_name=driver_name,
                            constructor_name=constructor_name or "Unknown",
                            grid_position=grid,
                            laps_completed=laps,
                            points=points,
                            status=status or "Finished",
                            race_time_or_gap=time_str,
                        )
                    )
                return results
        except Exception as e:
            logger.debug(f"API sprint retrieval note for {season} R{round_num}: {e}")

        # Fallback to local sprint race file
        local_file = self.root_dir / "data" / "raw" / "season" / str(season) / f"{season}_round_{round_num}_sprint_race.csv"
        if not local_file.exists():
            local_file = self.root_dir / "data" / "processed" / "season" / str(season) / f"{season}_round_{round_num}_sprint_race.csv"

        if local_file.exists():
            return self._parse_local_sprint_race_file(local_file)

        return []

    def get_sprint_qualifying_results(self, season: int, round_num: int) -> List[QualifyingResultEntry]:
        """
        Retrieves local sprint qualifying (SQ / Shootout) classifications.
        The provider API does not expose a supported sprint-qualifying endpoint.
        """
        season, round_num = _validate_season_round(season, round_num)
        if season < 2021:
            return []

        # Check local season directories
        candidate_names = (
            f"{season}_round_{round_num}_sprint_qualifying.csv",
            f"{season}_round_{round_num}_sprint_shootout.csv",
            f"{season}_round_{round_num}_sq.csv",
            f"{season}_round_{round_num}_sprint_quali.csv",
        )
        season_dirs = [
            self.root_dir / "data" / "raw" / "season" / str(season),
            self.root_dir / "data" / "processed" / "season" / str(season),
        ]
        for sdir in season_dirs:
            if sdir.exists():
                for cname in candidate_names:
                    target = sdir / cname
                    if target.exists():
                        return self._parse_local_qualifying_file(target, is_sprint_quali=True)

        return []

    def get_practice_classification(
        self,
        season: int,
        round_num: int,
        session_type: str = "fp1"
    ) -> List[Dict[str, Any]]:
        """
        Retrieves practice session classification for modern seasons (2018–2026).
        Returns list of driver lap classifications (fastest lap, lap count, delta).
        """
        season, round_num = _validate_season_round(season, round_num)
        stype = str(session_type).lower().strip()
        if stype not in {"fp1", "fp2", "fp3"}:
            raise ValueError(f"Invalid practice session_type: {session_type!r}")
        if season < 2018:
            return []

        df: Optional[pd.DataFrame] = None
        try:
            sessions_by_round = self.data_loader.load_all_practice_sessions(season, [round_num])
            round_sessions = sessions_by_round.get(round_num, {})
            df = round_sessions.get(stype)
        except Exception as e:
            logger.debug(f"DataLoader practice fetch note: {e}")

        # Check direct track folder if dataframe is empty
        if df is None or df.empty:
            local_season_file = self.root_dir / "data" / "raw" / "season" / str(season) / f"{season}_round_{round_num}_{stype}.csv"
            if local_season_file.exists():
                try:
                    df = pd.read_csv(local_season_file)
                except (OSError, ValueError) as e:
                    logger.warning(f"Failed to read local {stype} CSV {local_season_file} for {season} R{round_num}: {e}")
                    df = None

        if df is None or df.empty:
            return []

        driver_col = "Driver" if "Driver" in df.columns else ("Abbreviation" if "Abbreviation" in df.columns else None)
        time_col = "LapTimeSeconds" if "LapTimeSeconds" in df.columns else ("LapTime" if "LapTime" in df.columns else None)
        if not driver_col or not time_col:
            return []

        valid_laps = df.dropna(subset=[driver_col, time_col]).copy()
        if valid_laps.empty:
            return []

        if "Deleted" in valid_laps.columns:
            deleted_mask = valid_laps["Deleted"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            valid_laps = valid_laps.loc[~deleted_mask]
        for pit_col in ("PitInTime", "PitOutTime"):
            if pit_col in valid_laps.columns:
                valid_laps = valid_laps.loc[valid_laps[pit_col].isna()]
        if valid_laps.empty:
            return []

        # If LapTime is timedelta or string, convert
        if not pd.api.types.is_numeric_dtype(valid_laps[time_col]):
            if pd.api.types.is_timedelta64_dtype(valid_laps[time_col]):
                valid_laps["sec"] = valid_laps[time_col].dt.total_seconds()
            else:
                # If string lap time e.g. "1:27.869"
                valid_laps["sec"] = valid_laps[time_col].apply(self._parse_str_to_seconds)
        else:
            valid_laps["sec"] = valid_laps[time_col]

        valid_laps = valid_laps.dropna(subset=["sec"])
        if not valid_laps.empty:
            valid_laps = valid_laps[valid_laps["sec"].apply(lambda v: math.isfinite(float(v)) and float(v) > 50.0)]
        if valid_laps.empty:
            return []

        driver_best = valid_laps.groupby(driver_col).agg(
            best_lap=("sec", "min"),
            total_laps=("sec", "count"),
        ).reset_index()

        driver_best = driver_best.sort_values("best_lap").reset_index(drop=True)
        if driver_best.empty:
            return []
            
        p1_time = driver_best["best_lap"].iloc[0]

        rows = []
        for rank, row in driver_best.iterrows():
            b_time = row["best_lap"]
            gap = b_time - p1_time
            minutes = int(b_time // 60)
            seconds = b_time % 60
            time_fmt = f"{minutes}:{seconds:06.3f}" if minutes > 0 else f"{seconds:06.3f}"
            gap_fmt = f"+{gap:.3f}s" if rank > 0 else "P1"

            rows.append({
                "position": rank + 1,
                "driver": str(row[driver_col]),
                "best_lap_seconds": b_time,
                "best_lap_time": time_fmt,
                "gap": gap_fmt,
                "laps_completed": int(row["total_laps"]),
            })
        return rows

    # =========================================================================
    # Internal Helpers
    # =========================================================================

    @staticmethod
    def _parse_str_to_seconds(val: Any) -> Optional[float]:
        """Parses lap time strings ('1:27.869' or '87.869') into seconds."""
        if val is None or pd.isna(val):
            return None
        s = str(val).strip()
        if not s or s.lower() in ("nan", "nat", "none"):
            return None
        try:
            if ":" in s:
                parts = s.split(":")
                if len(parts) == 3:
                    hours = float(parts[0])
                    mins = float(parts[1])
                    secs = float(parts[2])
                    return hours * 3600.0 + mins * 60.0 + secs
                if len(parts) == 2:
                    mins = float(parts[0])
                    secs = float(parts[1])
                    return mins * 60.0 + secs
                return None
            return float(s)
        except (ValueError, TypeError, IndexError):
            return None

    def _parse_local_race_file(self, path: Path) -> List[RaceResultEntry]:
        """Parses a local race CSV into RaceResultEntry objects."""
        try:
            df = pd.read_csv(path)
            if "Position" in df.columns:
                df = df.assign(_pos_sort=pd.to_numeric(df["Position"], errors="coerce")).sort_values(
                    "_pos_sort", na_position="last"
                ).drop(columns=["_pos_sort"]).reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            entries: List[RaceResultEntry] = []
            for idx, row in df.iterrows():
                pos = _optional_csv_int(row.get("Position"))
                pos_text = str(pos) if pos is not None else _clean_csv_text(row.get("ClassifiedPosition"), "DNF")
                drv_id = (_clean_csv_text(row.get("DriverId")) or _clean_csv_text(row.get("Abbreviation")) or "unknown").lower()
                drv_name = _clean_csv_text(row.get("FullName")) or _clean_csv_text(row.get("BroadcastName")) or drv_id
                raw_num = row.get("DriverNumber")
                numeric_num = pd.to_numeric(raw_num, errors="coerce")
                if pd.notna(numeric_num) and math.isfinite(float(numeric_num)) and float(numeric_num).is_integer():
                    num: Optional[str] = str(int(numeric_num))
                else:
                    num = _clean_csv_text(raw_num)
                team_id = _clean_csv_text(row.get("TeamId"))
                c_name = _clean_csv_text(row.get("TeamName"), "Unknown") or "Unknown"
                c_id = (team_id or c_name or "unknown").lower()
                grid = _optional_csv_int(row.get("GridPosition"))
                raw_grid = str(grid) if grid is not None else ""
                gained = calculate_positions_gained(grid, pos)
                t_str = _clean_csv_text(row.get("Time"))
                laps = _optional_csv_int(row.get("Laps")) or 0
                try:
                    pts = float(row.get("Points")) if pd.notna(row.get("Points")) else 0.0
                    if not math.isfinite(pts):
                        pts = 0.0
                except (ValueError, TypeError, OverflowError):
                    pts = 0.0
                status = _clean_csv_text(row.get("Status"), "Finished") or "Finished"

                entries.append(
                    RaceResultEntry(
                        position=pos,
                        position_text=pos_text or "DNF",
                        driver_id=drv_id,
                        driver_name=drv_name,
                        driver_number=num,
                        constructor_id=c_id,
                        constructor_name=c_name,
                        grid_position=grid,
                        raw_grid_value=raw_grid,
                        positions_gained=gained,
                        race_time_or_gap=t_str,
                        laps_completed=laps,
                        points=pts,
                        status=status,
                    )
                )
            return entries
        except Exception as e:
            logger.warning(f"Error parsing local race CSV {path}: {e}")
            return []

    def _parse_local_sprint_race_file(self, path: Path) -> List[SprintResultEntry]:
        """Parses a local sprint race CSV into SprintResultEntry objects."""
        try:
            df = pd.read_csv(path)
            if "Position" in df.columns:
                df = df.assign(_pos_sort=pd.to_numeric(df["Position"], errors="coerce")).sort_values(
                    "_pos_sort", na_position="last"
                ).drop(columns=["_pos_sort"]).reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            entries: List[SprintResultEntry] = []
            for idx, row in df.iterrows():
                pos = _optional_csv_int(row.get("Position"))
                pos_text = str(pos) if pos is not None else (_clean_csv_text(row.get("ClassifiedPosition"), "DNF") or "DNF")
                drv_id = (_clean_csv_text(row.get("DriverId")) or _clean_csv_text(row.get("Abbreviation")) or "unknown").lower()
                drv_name = _clean_csv_text(row.get("FullName")) or _clean_csv_text(row.get("BroadcastName")) or drv_id
                c_name = _clean_csv_text(row.get("TeamName"), "Unknown") or "Unknown"
                grid = _optional_csv_int(row.get("GridPosition"))
                laps = _optional_csv_int(row.get("Laps")) or 0
                try:
                    pts = float(row.get("Points")) if pd.notna(row.get("Points")) else 0.0
                    if not math.isfinite(pts):
                        pts = 0.0
                except (ValueError, TypeError, OverflowError):
                    pts = 0.0
                status = _clean_csv_text(row.get("Status"), "Finished") or "Finished"
                t_str = _clean_csv_text(row.get("Time"))

                entries.append(
                    SprintResultEntry(
                        position=pos,
                        position_text=pos_text,
                        driver_id=drv_id,
                        driver_name=drv_name,
                        constructor_name=c_name,
                        grid_position=grid,
                        laps_completed=laps,
                        points=pts,
                        status=status,
                        race_time_or_gap=t_str,
                    )
                )
            return entries
        except Exception as e:
            logger.warning(f"Error parsing local sprint race CSV {path}: {e}")
            return []

    def _parse_local_qualifying_file(self, path: Path, is_sprint_quali: bool = False) -> List[QualifyingResultEntry]:
        """Parses a local qualifying or sprint qualifying CSV into QualifyingResultEntry objects."""
        try:
            df = pd.read_csv(path)
            if "Position" in df.columns:
                df = df.assign(_pos_sort=pd.to_numeric(df["Position"], errors="coerce")).sort_values(
                    "_pos_sort", na_position="last"
                ).drop(columns=["_pos_sort"]).reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            entries: List[QualifyingResultEntry] = []
            fmt = "Sprint Qualifying (SQ)" if is_sprint_quali else "Knockout"
            code = "SQ" if is_sprint_quali else "Q"

            for idx, row in df.iterrows():
                pos = _optional_csv_int(row.get("Position")) or idx + 1
                drv_id = (_clean_csv_text(row.get("DriverId")) or _clean_csv_text(row.get("Abbreviation")) or "unknown").lower()
                drv_name = _clean_csv_text(row.get("FullName")) or _clean_csv_text(row.get("BroadcastName")) or drv_id
                drv_code = _clean_csv_text(row.get("Abbreviation"), "")
                team_id = _clean_csv_text(row.get("TeamId"))
                c_name = _clean_csv_text(row.get("TeamName"), "Unknown") or "Unknown"
                c_id = (team_id or c_name or "unknown").lower()

                q1 = _format_lap_str(row.get("Q1"))
                q2 = _format_lap_str(row.get("Q2"))
                q3 = _format_lap_str(row.get("Q3"))
                best_lap = q3 or q2 or q1 or _format_lap_str(row.get("Time"))

                entries.append(
                    QualifyingResultEntry(
                        position=pos,
                        driver_id=drv_id,
                        driver_name=drv_name,
                        driver_code=drv_code if drv_code else None,
                        constructor_id=c_id,
                        constructor_name=c_name,
                        q1=q1,
                        q2=q2,
                        q3=q3,
                        best_lap_time=best_lap,
                        gap_to_pole=None,  # Computed below
                        session_format=fmt,
                        session_code=code,
                    )
                )

            # Compute gap to pole
            if entries and entries[0].best_lap_time:
                p1_sec = self._parse_str_to_seconds(entries[0].best_lap_time)
                if p1_sec:
                    updated_entries = []
                    for e in entries:
                        if e.position == 1:
                            updated_entries.append(e)
                        else:
                            e_sec = self._parse_str_to_seconds(e.best_lap_time)
                            gap_str = f"+{(e_sec - p1_sec):.3f}" if (e_sec and e_sec >= p1_sec) else None
                            updated_entries.append(
                                QualifyingResultEntry(
                                    position=e.position,
                                    driver_id=e.driver_id,
                                    driver_name=e.driver_name,
                                    driver_code=e.driver_code,
                                    constructor_id=e.constructor_id,
                                    constructor_name=e.constructor_name,
                                    q1=e.q1,
                                    q2=e.q2,
                                    q3=e.q3,
                                    best_lap_time=e.best_lap_time,
                                    gap_to_pole=gap_str,
                                    session_format=e.session_format,
                                    session_code=e.session_code,
                                )
                            )
                    return updated_entries

            return entries
        except Exception as e:
            logger.warning(f"Error parsing local qualifying CSV {path}: {e}")
            return []
