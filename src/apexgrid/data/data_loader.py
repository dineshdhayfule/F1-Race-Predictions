"""
Unified Stage-Aware Data Loader.
Enforces information cutoffs based on prediction stage.
"""

import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

from apexgrid.utils.driver_mapping import normalize_driver
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("data_loader")

_CSV_CACHE_LOCK = threading.Lock()
_CSV_CACHE: "OrderedDict[Tuple[str, int, int, bool, bool], pd.DataFrame]" = OrderedDict()
_CSV_CACHE_MAX = 128


SESSION_NORMALIZATION_MAP = {
    "fp1": "fp1",
    "practice 1": "fp1",
    "free practice 1": "fp1",
    "fp2": "fp2",
    "practice 2": "fp2",
    "free practice 2": "fp2",
    "fp3": "fp3",
    "practice 3": "fp3",
    "free practice 3": "fp3",
    "sprint qualifying": "sprint_qualifying",
    "sprint shootout": "sprint_qualifying",
    "sprint_shootout": "sprint_qualifying",
    "sprint_qualifying": "sprint_qualifying",
    "sq": "sprint_qualifying",
    "sprint": "sprint_race",
    "sprint race": "sprint_race",
    "sprint_race": "sprint_race",
    "qualifying": "qualifying",
    "quali": "qualifying",
    "race": "race",
}


def normalize_session_name(session_name: str) -> str:
    """
    Normalizes raw session names (e.g. from FastF1, user inputs, or filenames)
    into standard canonical tokens:
      - 'fp1', 'fp2', 'fp3', 'sprint_qualifying', 'sprint_race', 'qualifying', 'race'
    """
    if not session_name:
        return ""
    clean = str(session_name).strip().lower().replace("-", " ")
    if clean in SESSION_NORMALIZATION_MAP:
        return SESSION_NORMALIZATION_MAP[clean]
    clean_spaces = clean.replace("_", " ")
    if clean_spaces in SESSION_NORMALIZATION_MAP:
        return SESSION_NORMALIZATION_MAP[clean_spaces]
    return clean.replace(" ", "_")


def is_historical_sprint_round(
    year: int,
    round_num: int,
    season_dir: Optional[Path] = None,
    sprint_calendar: Optional[Dict[int, list]] = None,
) -> bool:
    """
    Determines whether a historical round was a Sprint weekend based strictly
    on (year, round) ground-truth session files or explicit calendar specification.
    NEVER uses circuit name or 2026 target configuration.
    """
    if sprint_calendar is not None and year in sprint_calendar:
        return round_num in sprint_calendar[year]

    if season_dir is None:
        import json

        from apexgrid.utils.paths import get_runtime_root, resolve_config_file

        runtime_root = get_runtime_root()
        raw_rel, proc_rel = "data/raw", "data/processed"
        settings_path = resolve_config_file("settings.json", runtime_root)
        if settings_path.exists():
            try:
                with open(settings_path, "r", encoding="utf-8") as sf:
                    p_cfg = json.load(sf).get("paths", {})
                raw_rel = p_cfg.get("raw_data_dir") or p_cfg.get("data_raw") or raw_rel
                proc_rel = p_cfg.get("processed_data_dir") or p_cfg.get("data_processed") or proc_rel
            except Exception:
                pass
        raw_base = Path(raw_rel) if Path(raw_rel).is_absolute() else (runtime_root / raw_rel)
        proc_base = Path(proc_rel) if Path(proc_rel).is_absolute() else (runtime_root / proc_rel)
        raw_season = raw_base / "season" / str(year)
        proc_season = proc_base / "season" / str(year)
        if raw_season.exists():
            season_dir = raw_season
        elif proc_season.exists():
            season_dir = proc_season
        else:
            season_dir = raw_season

    if not season_dir or not season_dir.exists():
        return False

    sq_names = [
        f"{year}_round_{round_num}_sprint_qualifying.csv",
        f"{year}_round_{round_num}_sprint_shootout.csv",
        f"{year}_round_{round_num}_sprint_quali.csv",
        f"{year}_round_{round_num}_sq.csv",
    ]
    sr_names = [
        f"{year}_round_{round_num}_sprint_race.csv",
        f"{year}_round_{round_num}_sprint.csv",
        f"{year}_round_{round_num}_sr.csv",
    ]

    has_sq = any((season_dir / f).exists() for f in sq_names)
    has_sr = any((season_dir / f).exists() for f in sr_names)
    return has_sq or has_sr


class DataLoader:
    """
    Loads raw and processed datasets while respecting strict stage boundaries.
    """

    STAGES = [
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
    ]

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        calendar_service: Optional[Any] = None,
        grid_retriever: Optional[Any] = None,
    ):
        from apexgrid.utils.json_cache import read_static_json_cached
        from apexgrid.utils.paths import get_cache_dir, get_runtime_root, resolve_config_file
        self._explicit_root = root_dir is not None
        provided = Path(root_dir) if root_dir else get_runtime_root()
        settings_path = resolve_config_file("settings.json", provided if self._explicit_root else None)
        paths_cfg: Dict[str, str] = read_static_json_cached(settings_path).get("paths", {})
        if not isinstance(paths_cfg, dict):
            paths_cfg = {}
        raw_rel = paths_cfg.get("raw_data_dir") or paths_cfg.get("data_raw") or "data/raw"
        proc_rel = paths_cfg.get("processed_data_dir") or "data/processed"

        if provided.name == "raw" and provided.parent.name == "data":
            self.root_dir = provided.parent.parent
            self.raw_data_dir = provided
            self.processed_data_dir = self.root_dir / proc_rel
        elif provided.name == "data":
            self.root_dir = provided.parent
            self.raw_data_dir = provided / "raw"
            self.processed_data_dir = provided / "processed"
        else:
            self.root_dir = provided
            raw_path = Path(raw_rel).expanduser()
            proc_path = Path(proc_rel).expanduser()
            self.raw_data_dir = raw_path if raw_path.is_absolute() else (self.root_dir / raw_path)
            self.processed_data_dir = proc_path if proc_path.is_absolute() else (self.root_dir / proc_path)
        self.cache_dir = get_cache_dir(self.root_dir)
        self._calendar_service = calendar_service
        self._grid_retriever = grid_retriever
        self.tracks_config = self._load_tracks_config()

    @property
    def calendar_service(self) -> Any:
        if self._calendar_service is None:
            from apexgrid.data.calendar_service import CalendarService

            self._calendar_service = CalendarService(root_dir=self.root_dir)
        return self._calendar_service

    @property
    def grid_retriever(self) -> Any:
        if self._grid_retriever is None:
            from apexgrid.data.grid_retriever import StartingGridRetriever

            self._grid_retriever = StartingGridRetriever(self.root_dir)
        return self._grid_retriever

    def _load_tracks_config(self) -> Dict:
        from apexgrid.utils.json_cache import read_static_json_cached
        from apexgrid.utils.paths import resolve_config_file
        config_path = resolve_config_file("tracks.json", self.root_dir if self._explicit_root else None)
        tracks = read_static_json_cached(config_path).get("tracks", {})
        return tracks if isinstance(tracks, dict) else {}

    def get_track_info(self, track_id: str) -> Dict:
        track_key = self._normalize_track_id(track_id, root_dir=self.root_dir)
        if track_key in self.tracks_config:
            return self.tracks_config[track_key]

        from apexgrid.features.track_profile_resolver import TrackProfileResolver

        profile = TrackProfileResolver.get_profile(track_id, root_dir=self.root_dir)
        display_name = profile.display_name
        circuit_name = profile.display_name
        country = ""
        try:
            from apexgrid.utils.season_utils import get_active_season

            event = self.calendar_service.get_event_by_circuit(
                get_active_season(), track_key or track_id
            )
            if event is not None:
                display_name = event.event_name or display_name
                circuit_name = event.circuit_name or circuit_name
                country = event.country or ""
        except Exception:
            pass

        return {
            "display_name": display_name,
            "circuit_name": circuit_name,
            "country": country,
            "circuit_type": profile.circuit_type,
            "track_length_km": profile.track_length_km,
            "laps": profile.laps,
            "turns": profile.turns,
            "overtaking_ease": profile.overtaking_ease,
            "straightness": 0.50,
            "speed_bias": 0.50,
            "historical_data_available": True,
            "historical_years": [],
            "is_synthetic": profile.is_synthetic,
        }

    @staticmethod
    def _normalize_track_id(
        track_id: Optional[str],
        root_dir: Optional[Path] = None,
    ) -> str:
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        raw_track = str(track_id or "").strip()
        normalized = raw_track.lower().replace("-", "_").replace(" ", "_")
        resolved = resolve_circuit_key(raw_track, fallback=normalized, root_dir=root_dir) or normalized
        if not resolved or not re.fullmatch(r"[a-z0-9_-]+", resolved):
            raise ValueError(f"Invalid track_id: {track_id!r}")
        return resolved

    def get_supported_seasons(self, workflow: str = "prediction") -> list:
        """
        Discovers and validates supported championship seasons from actual project datasets.
        """
        from apexgrid.data.season_discovery import SeasonDiscovery
        discovery = SeasonDiscovery(root_dir=self.root_dir)
        return discovery.discover_seasons(workflow=workflow)

    @staticmethod
    def safe_read_csv(
        file_path: Union[str, Path],
        normalize: bool = False,
        strict: bool = False,
    ) -> Optional[pd.DataFrame]:
        """
        Reads a CSV with optional strict handling for required datasets.
        Non-strict mode returns None for missing, empty, or malformed files;
        strict mode raises a descriptive exception instead.
        """
        p = Path(file_path)
        if not p.exists():
            if strict:
                raise FileNotFoundError(f"Required CSV dataset does not exist: {p}")
            return None

        stat = p.stat()
        if stat.st_size == 0:
            logger.warning(f"Skipping empty CSV file (0 bytes): {p}")
            if strict:
                raise ValueError(f"Required CSV dataset is empty: {p}")
            return None

        cache_key = (str(p.resolve()), int(stat.st_mtime_ns), int(stat.st_size), bool(normalize), bool(strict))
        with _CSV_CACHE_LOCK:
            cached = _CSV_CACHE.get(cache_key)
            if cached is not None:
                _CSV_CACHE.move_to_end(cache_key)
                return cached.copy()

        try:
            df = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            logger.warning(f"Skipping CSV file with no columns to parse: {p}")
            if strict:
                raise ValueError(f"Required CSV dataset has no parseable columns: {p}")
            return None
        except pd.errors.ParserError as e:
            logger.error(f"Failed to parse malformed CSV file {p}: {e}")
            if strict:
                raise ValueError(f"Malformed CSV dataset {p}: {e}") from e
            return None
        except UnicodeDecodeError as e:
            logger.error(f"Failed to decode CSV file {p}: {e}")
            if strict:
                raise ValueError(f"CSV dataset is not valid UTF-8 text: {p}") from e
            return None

        if df.empty:
            logger.warning(f"CSV file contains headers but zero data rows: {p}")
            if strict:
                raise ValueError(f"Required CSV dataset has headers but no data rows: {p}")
            if normalize:
                try:
                    df = normalize_driver(df)
                except ValueError as ve:
                    logger.warning(f"Header-only CSV missing driver column: {p} ({ve})")
            return df

        if normalize:
            df = normalize_driver(df)

        with _CSV_CACHE_LOCK:
            _CSV_CACHE[cache_key] = df.copy()
            _CSV_CACHE.move_to_end(cache_key)
            while len(_CSV_CACHE) > _CSV_CACHE_MAX:
                _CSV_CACHE.popitem(last=False)

        return df

    def is_sprint_weekend(
        self,
        track_id: Optional[str] = None,
        year: Optional[int] = None,
        round_num: Optional[int] = None,
    ) -> bool:
        """
        Determines Sprint format from the season's authoritative calendar event.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()

        service = self.calendar_service
        if round_num is not None:
            event = service.get_event_by_round(year, round_num)
        elif track_id:
            track_key = self._normalize_track_id(track_id, root_dir=self.root_dir)
            event = service.get_event_by_circuit(year, track_key)
        else:
            raise ValueError("A round number or track identifier is required to resolve Sprint format.")
        return bool(event and event.is_sprint)

    def is_historical_sprint_round(
        self,
        year: int,
        round_num: int,
        season_dir: Optional[Path] = None,
        sprint_calendar: Optional[Dict[int, list]] = None,
    ) -> bool:
        """
        Determines whether a historical round was a Sprint weekend based strictly
        on (year, round) ground-truth session files or explicit calendar specification.
        NEVER uses circuit name or 2026 target configuration.
        """
        if season_dir is None:
            season_dir = self.raw_data_dir / "season" / str(year)
            if not season_dir.exists():
                season_dir = self.processed_data_dir / "season" / str(year)

        return is_historical_sprint_round(
            year=year,
            round_num=round_num,
            season_dir=season_dir,
            sprint_calendar=sprint_calendar,
        )

    def load_season_races(self, year: int, max_round: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Loads all completed races and qualifying sessions for a given year up to max_round.
        """
        season_dir = self.raw_data_dir / "season" / str(year)
        races = []
        qualis = []

        if not season_dir.exists():
            # Fallback to processed season directory if raw not populated yet
            season_dir = self.processed_data_dir / "season" / str(year)

        if not season_dir.exists():
            return pd.DataFrame(), pd.DataFrame()

        # Find all round race/qualifying files (strictly excluding sprint races)
        def _round_sort_key(p: Path) -> int:
            parts = p.stem.split("_")
            if len(parts) >= 3 and parts[2].isascii() and parts[2].isdigit():
                return int(parts[2])
            return 10**9

        race_files = sorted(season_dir.glob(f"{year}_round_*_race.csv"), key=_round_sort_key)
        for rf in race_files:
            name = rf.stem
            # Strict DEF-02 protection: exclude sprint race files from grand prix race loading
            if "_sprint_" in name or name.endswith("_sprint_race") or name.endswith("_sr") or "sprint" in name.lower():
                continue
            parts = name.split("_")
            if len(parts) != 4 or parts[1] != "round" or parts[3] != "race":
                continue
            try:
                r_num = int(parts[2])
            except (IndexError, ValueError):
                continue

            if max_round is not None and r_num > max_round:
                continue

            qf = season_dir / f"{year}_round_{r_num}_qualifying.csv"

            df_r = self.safe_read_csv(rf, normalize=True, strict=True)
            if df_r is not None and not df_r.empty:
                from apexgrid.data.schemas import INGEST_RACE_SCHEMA

                df_r["Round"] = r_num
                df_r = INGEST_RACE_SCHEMA.validate(df_r)
                races.append(df_r)

            if qf.exists():
                df_q = self.safe_read_csv(qf, normalize=True, strict=True)
                if df_q is not None and not df_q.empty:
                    from apexgrid.data.schemas import INGEST_QUALI_SCHEMA

                    df_q["Round"] = r_num
                    df_q = INGEST_QUALI_SCHEMA.validate(df_q)
                    qualis.append(df_q)

        race_df = pd.concat(races, ignore_index=True) if races else pd.DataFrame()
        quali_df = pd.concat(qualis, ignore_index=True) if qualis else pd.DataFrame()
        return race_df, quali_df

    def load_season_rounds(self, year: int, rounds: list) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Loads race and qualifying results for an explicit list of round numbers.
        """
        raw_season_dir = self.raw_data_dir / "season" / str(year)
        proc_season_dir = self.processed_data_dir / "season" / str(year)
        season_dir = raw_season_dir if raw_season_dir.exists() else proc_season_dir

        from apexgrid.data.calendar_service import CalendarUnavailableError

        try:
            calendar_events = self.calendar_service.get_season_schedule(year)
            events_by_round = {event.round_number: event for event in calendar_events}
        except CalendarUnavailableError as exc:
            logger.warning(
                "Season schedule unavailable for %s; track-directory round lookup is disabled: %s",
                year,
                exc,
            )
            events_by_round = {}

        races = []
        qualis = []
        for r_num in rounds:
            rf = season_dir / f"{year}_round_{r_num}_race.csv"
            if not rf.exists() and proc_season_dir.exists():
                rf_proc = proc_season_dir / f"{year}_round_{r_num}_race.csv"
                if rf_proc.exists():
                    rf = rf_proc
            qf = season_dir / f"{year}_round_{r_num}_qualifying.csv"
            if not qf.exists() and proc_season_dir.exists():
                qf_proc = proc_season_dir / f"{year}_round_{r_num}_qualifying.csv"
                if qf_proc.exists():
                    qf = qf_proc

            event = events_by_round.get(int(r_num))
            track_key = event.circuit_key if event is not None else None
            if track_key and not rf.exists():
                for cand in [
                    self.raw_data_dir / "tracks" / track_key / str(year) / f"{year}_{track_key}_race.csv",
                    self.raw_data_dir / "tracks" / track_key / str(year) / "race.csv",
                    self.raw_data_dir / "tracks" / track_key / "history" / f"{track_key}_{year}_race.csv",
                ]:
                    if cand.exists():
                        rf = cand
                        break

            if track_key and not qf.exists():
                for cand in [
                    self.raw_data_dir / "tracks" / track_key / str(year) / f"{year}_{track_key}_qualifying.csv",
                    self.raw_data_dir / "tracks" / track_key / str(year) / "qualifying.csv",
                    self.raw_data_dir / "tracks" / track_key / "history" / f"{track_key}_{year}_qualifying.csv",
                ]:
                    if cand.exists():
                        qf = cand
                        break

            if rf.exists():
                df_r = self.safe_read_csv(rf, normalize=True, strict=True)
                if df_r is not None and not df_r.empty:
                    from apexgrid.data.schemas import INGEST_RACE_SCHEMA

                    df_r["Round"] = r_num
                    df_r = INGEST_RACE_SCHEMA.validate(df_r)
                    races.append(df_r)

            if qf.exists():
                df_q = self.safe_read_csv(qf, normalize=True, strict=True)
                if df_q is not None and not df_q.empty:
                    from apexgrid.data.schemas import INGEST_QUALI_SCHEMA

                    df_q["Round"] = r_num
                    df_q = INGEST_QUALI_SCHEMA.validate(df_q)
                    qualis.append(df_q)

        race_df = pd.concat(races, ignore_index=True) if races else pd.DataFrame()
        quali_df = pd.concat(qualis, ignore_index=True) if qualis else pd.DataFrame()
        return race_df, quali_df

    def load_all_practice_sessions(
        self,
        year: int,
        rounds: list,
        sprint_calendar: Optional[Dict[int, list]] = None,
    ) -> Dict[int, Dict[str, Optional[pd.DataFrame]]]:
        """
        Loads session data (practice and sprint sessions where applicable)
        for all requested completed rounds.
        Distinguishes Normal vs Sprint weekend per (year, round) without using
        track names or 2026 target configuration.
        """
        raw_season_dir = self.raw_data_dir / "season" / str(year)
        proc_season_dir = self.processed_data_dir / "season" / str(year)
        candidate_dirs = [
            d for d in (raw_season_dir, proc_season_dir, self.processed_data_dir)
            if d.exists()
        ]
        if not candidate_dirs:
            candidate_dirs = [raw_season_dir]

        def _find_session_file(*filenames: str) -> Optional[Path]:
            for base_dir in candidate_dirs:
                for fname in filenames:
                    cand = base_dir / fname
                    if cand.is_file() and cand.stat().st_size > 0:
                        return cand
            return None

        from apexgrid.data.calendar_service import CalendarUnavailableError

        sessions_by_round = {}
        for r_num in rounds:
            r_sessions = {
                "fp1": None,
                "fp2": None,
                "fp3": None,
                "sprint_qualifying": None,
                "sprint_race": None,
            }

            try:
                is_sprint = self.is_sprint_weekend(year=year, round_num=r_num)
            except CalendarUnavailableError as exc:
                logger.warning(
                    "Calendar unavailable for %s round %s; inferring Sprint format from local sessions: %s",
                    year,
                    r_num,
                    exc,
                )
                is_sprint = any(
                    self.is_historical_sprint_round(
                        year,
                        r_num,
                        season_dir=cdir,
                        sprint_calendar=sprint_calendar,
                    )
                    for cdir in candidate_dirs
                )

            if is_sprint:
                # Sprint weekend: load FP1, Sprint Qualifying, Sprint Race
                fp1_file = _find_session_file(f"{year}_round_{r_num}_fp1.csv")
                if fp1_file is not None:
                    df = self.safe_read_csv(fp1_file, normalize=True)
                    if df is not None:
                        from apexgrid.data.session_validation import validate_session_dataframe
                        ok, errs = validate_session_dataframe(df, "fp1")
                        if ok:
                            r_sessions["fp1"] = df
                        else:
                            logger.warning(f"Rejecting invalid practice CSV {fp1_file}: {errs}")

                # Sprint Qualifying / Shootout
                sq_file = _find_session_file(
                    *[f"{year}_round_{r_num}_{sq_name}.csv" for sq_name in ("sprint_qualifying", "sprint_shootout", "sprint_quali", "sq")]
                )
                if sq_file is not None:
                    df = self.safe_read_csv(sq_file, normalize=True)
                    if df is not None:
                        r_sessions["sprint_qualifying"] = df

                # Sprint Race
                sr_file = _find_session_file(
                    *[f"{year}_round_{r_num}_{sr_name}.csv" for sr_name in ("sprint_race", "sprint", "sr")]
                )
                if sr_file is not None:
                    df = self.safe_read_csv(sr_file, normalize=True)
                    if df is not None:
                        r_sessions["sprint_race"] = df

                # FP2 and FP3 remain None for Sprint weekends
            else:
                # Normal weekend: load FP1, FP2, FP3
                for s in ("fp1", "fp2", "fp3"):
                    sf = _find_session_file(f"{year}_round_{r_num}_{s}.csv")
                    if sf is not None:
                        df = self.safe_read_csv(sf, normalize=True)
                        if df is not None:
                            from apexgrid.data.session_validation import validate_session_dataframe
                            ok, errs = validate_session_dataframe(df, s)
                            if ok:
                                r_sessions[s] = df
                            else:
                                logger.warning(f"Rejecting invalid practice CSV {sf}: {errs}")

                # sprint_qualifying and sprint_race remain None for Normal weekends

            sessions_by_round[r_num] = r_sessions

        return sessions_by_round

    def _resolve_round_number(self, track_id: Optional[str], year: int, **kwargs) -> Optional[int]:
        """
        Resolves the championship round number for a track from the season calendar.
        """
        round_num = kwargs.get("round") or kwargs.get("round_num")
        if round_num is not None:
            try:
                return int(round_num)
            except (ValueError, TypeError):
                pass

        if not track_id:
            return None

        track_k = self._normalize_track_id(track_id, root_dir=self.root_dir)
        event = self.calendar_service.get_event_by_circuit(year, track_k)
        return int(event.round_number) if event is not None else None

    def _fetch_online_session_results(self, year: int, round_num: int, session_code: str) -> Optional[pd.DataFrame]:
        """Fetch and normalize official session results via FastF1 without writing to disk."""
        try:
            import fastf1

            from apexgrid.utils.driver_mapping import normalize_driver

            sess = fastf1.get_session(year, round_num, session_code)
            sess.load(laps=False, telemetry=False, weather=False, messages=False)
            results = getattr(sess, "results", None)
            if results is not None and not results.empty:
                return normalize_driver(results.copy())
        except Exception as exc:
            logger.debug(
                "FastF1 %s results fallback unavailable for %s R%s: %s",
                session_code,
                year,
                round_num,
                exc,
            )
        return None

    def _fetch_online_race_results(self, year: int, round_num: int) -> Optional[pd.DataFrame]:
        """Fetch official race results online (FastF1 first, Jolpica/Ergast fallback)."""
        df = self._fetch_online_session_results(year, round_num, "R")
        if df is not None and not df.empty:
            return df

        try:
            from apexgrid.historical.classification_service import HistoricalClassificationService
            from apexgrid.utils.driver_mapping import normalize_driver

            entries = HistoricalClassificationService().get_race_classification(year, round_num)
            if entries:
                rows = [
                    {
                        "FullName": e.driver_name,
                        "TeamName": e.constructor_name,
                        "DriverNumber": e.driver_number,
                        "GridPosition": e.grid_position,
                        "Position": e.position,
                        "ClassifiedPosition": e.position_text,
                        "Status": e.status,
                        "Points": e.points,
                        "Laps": e.laps_completed,
                    }
                    for e in entries
                ]
                return normalize_driver(pd.DataFrame(rows))
        except Exception as exc:
            logger.debug("Jolpica race results fallback unavailable for %s R%s: %s", year, round_num, exc)
        return None

    def load_target_qualifying(self, track_id: Optional[str] = None, year: Optional[int] = None, track_key: Optional[str] = None, allow_online: bool = True, **kwargs) -> Optional[pd.DataFrame]:
        """
        Loads current target qualifying session results.
        Searches local track/processed/season directories first, then falls back to online FastF1 if enabled.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        tid = track_id or track_key or kwargs.get("track") or ""
        track_k = self._normalize_track_id(tid, root_dir=self.root_dir)
        candidates = [
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_qualifying.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / "qualifying.csv",
            self.processed_data_dir / f"{year}_{track_k}_qualifying.csv",
        ]
        round_num = self._resolve_round_number(track_k, year, **kwargs)
        if round_num is not None:
            candidates.extend([
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_qualifying.csv",
                self.processed_data_dir / "season" / str(year) / f"{year}_round_{round_num}_qualifying.csv",
                self.processed_data_dir / f"{year}_round_{round_num}_qualifying.csv",
            ])
        for p in candidates:
            if p.exists():
                try:
                    df = self.safe_read_csv(p, normalize=True, strict=True)
                except ValueError as exc:
                    logger.warning(f"Skipping unreadable/empty qualifying CSV {p}: {exc}")
                    continue
                if df is not None:
                    return df
        if allow_online and round_num is not None:
            return self._fetch_online_session_results(year, round_num, "Q")
        return None

    def load_target_race(
        self,
        track_id: Optional[str] = None,
        year: Optional[int] = None,
        track_key: Optional[str] = None,
        allow_online: bool = True,
        **kwargs
    ) -> Optional[pd.DataFrame]:
        """
        Loads current target race session results (local CSV first, online FastF1/Jolpica fallback).
        NOTE: Permitted ONLY for post-race verification and evaluation.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        tid = track_id or track_key or kwargs.get("track") or ""
        track_k = self._normalize_track_id(tid, root_dir=self.root_dir)
        candidates = [
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_race.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / "race.csv",
            self.processed_data_dir / f"{year}_{track_k}_race.csv",
        ]
        round_num = self._resolve_round_number(track_k, year, **kwargs)
        if round_num is not None:
            candidates.extend([
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_race.csv",
                self.processed_data_dir / "season" / str(year) / f"{year}_round_{round_num}_race.csv",
                self.processed_data_dir / f"{year}_round_{round_num}_race.csv",
            ])
        for p in candidates:
            if p.exists():
                try:
                    df = self.safe_read_csv(p, normalize=True, strict=True)
                except ValueError as exc:
                    logger.warning(f"Skipping unreadable/empty race CSV {p}: {exc}")
                    continue
                if df is not None:
                    return df
        if allow_online and round_num is not None:
            return self._fetch_online_race_results(year, round_num)
        return None

    def load_target_sprint_qualifying(self, track_id: Optional[str] = None, year: Optional[int] = None, track_key: Optional[str] = None, **kwargs) -> Optional[pd.DataFrame]:
        """
        Loads current target sprint qualifying session results.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        tid = track_id or track_key or kwargs.get("track") or ""
        track_k = self._normalize_track_id(tid, root_dir=self.root_dir)
        candidates = [
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_sprint_qualifying.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_sprint_shootout.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / "sprint_qualifying.csv",
            self.processed_data_dir / f"{year}_{track_k}_sprint_qualifying.csv",
            self.processed_data_dir / f"{year}_{track_k}_sprint_shootout.csv",
        ]
        round_num = self._resolve_round_number(track_k, year, **kwargs)
        if round_num is not None:
            candidates.extend([
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_qualifying.csv",
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_shootout.csv",
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sq.csv",
                self.processed_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_qualifying.csv",
            ])
        for p in candidates:
            if p.exists():
                df = self.safe_read_csv(p, normalize=True)
                if df is not None:
                    return df
        return None

    def load_target_sprint_race(self, track_id: Optional[str] = None, year: Optional[int] = None, track_key: Optional[str] = None, **kwargs) -> Optional[pd.DataFrame]:
        """
        Loads current target sprint race results.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        tid = track_id or track_key or kwargs.get("track") or ""
        track_k = self._normalize_track_id(tid, root_dir=self.root_dir)
        candidates = [
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_sprint_race.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_sprint.csv",
            self.raw_data_dir / "tracks" / track_k / str(year) / "sprint_race.csv",
            self.processed_data_dir / f"{year}_{track_k}_sprint_race.csv",
            self.processed_data_dir / f"{year}_{track_k}_sprint.csv",
        ]
        round_num = self._resolve_round_number(track_k, year, **kwargs)
        if round_num is not None:
            candidates.extend([
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_race.csv",
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint.csv",
                self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sr.csv",
                self.processed_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_race.csv",
            ])
        for p in candidates:
            if p.exists():
                df = self.safe_read_csv(p, normalize=True)
                if df is not None:
                    return df
        return None

    def load_weekend_sessions(
        self,
        track_id: Optional[str] = None,
        year: Optional[int] = None,
        stage: str = "after_qualifying",
        track_key: Optional[str] = None,
        is_sprint: Optional[bool] = None,
        **kwargs
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Loads weekend sessions up to the declared stage cutoff.
        Respects weekend format (normal vs sprint) and prevents future-session data leakage.
        """
        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        stage = str(stage or "after_qualifying").lower().strip()
        if stage == "after_sprint":
            stage = "after_sprint_race"
        if stage not in self.STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of: {self.STAGES}")

        tid = track_id or track_key or kwargs.get("track") or ""
        track_k = self._normalize_track_id(tid, root_dir=self.root_dir)

        if is_sprint is None:
            event_round = kwargs.get("round_num") or kwargs.get("round")
            is_sprint = self.is_sprint_weekend(track_k, year, round_num=event_round)

        track_dir = self.raw_data_dir / "tracks" / track_k / str(year)
        if not track_dir.exists():
            track_dir = self.processed_data_dir

        sessions = {
            "fp1": None,
            "fp2": None,
            "fp3": None,
            "sprint_qualifying": None,
            "sprint_race": None,
            "qualifying": None,
            "race": None,
        }

        # Stage cutoffs depending on weekend format
        if is_sprint:
            if stage in ["after_fp2", "after_fp3"]:
                raise ValueError(
                    f"Stage '{stage}' is invalid for Sprint weekend format. "
                    f"Valid Sprint stages are: ['pre_fp1', 'after_fp1', 'after_sprint_qualifying', 'after_sprint_race', 'after_qualifying', 'before_race', 'post_race']."
                )
            if stage == "pre_fp1":
                allowed_sessions = []
            elif stage == "after_fp1":
                allowed_sessions = ["fp1"]
            elif stage == "after_sprint_qualifying":
                allowed_sessions = ["fp1", "sprint_qualifying"]
            elif stage == "after_sprint_race":
                allowed_sessions = ["fp1", "sprint_qualifying", "sprint_race"]
            elif stage in ("after_qualifying", "before_race"):
                allowed_sessions = ["fp1", "sprint_qualifying", "sprint_race", "qualifying"]
            elif stage == "post_race":
                allowed_sessions = ["fp1", "sprint_qualifying", "sprint_race", "qualifying", "race"]
            else:
                allowed_sessions = []
        else:
            if stage in ["after_sprint_qualifying", "after_sprint_race"]:
                raise ValueError(
                    f"Stage '{stage}' is invalid for Normal weekend format. "
                    f"Valid Normal stages are: ['pre_fp1', 'after_fp1', 'after_fp2', 'after_fp3', 'after_qualifying', 'before_race', 'post_race']."
                )
            if stage == "pre_fp1":
                allowed_sessions = []
            elif stage == "after_fp1":
                allowed_sessions = ["fp1"]
            elif stage == "after_fp2":
                allowed_sessions = ["fp1", "fp2"]
            elif stage == "after_fp3":
                allowed_sessions = ["fp1", "fp2", "fp3"]
            elif stage in ("after_qualifying", "before_race"):
                allowed_sessions = ["fp1", "fp2", "fp3", "qualifying"]
            elif stage == "post_race":
                allowed_sessions = ["fp1", "fp2", "fp3", "qualifying", "race"]
            else:
                allowed_sessions = []

        round_num = self._resolve_round_number(track_k, year, **kwargs)

        for s in allowed_sessions:
            candidates = []
            if track_dir != self.processed_data_dir:
                candidates.append(track_dir / f"{s}.csv")
            candidates.extend([
                track_dir / f"{year}_{track_k}_{s}.csv",
                self.processed_data_dir / f"{year}_{track_k}_{s}.csv",
                self.raw_data_dir / "tracks" / track_k / str(year) / f"{year}_{track_k}_{s}.csv",
                self.raw_data_dir / "tracks" / track_k / str(year) / f"{s}.csv",
            ])
            if round_num is not None:
                candidates.extend([
                    self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_{s}.csv",
                    self.processed_data_dir / "season" / str(year) / f"{year}_round_{round_num}_{s}.csv",
                ])
            if s == "sprint_qualifying":
                candidates.extend([
                    track_dir / f"{year}_{track_k}_sprint_shootout.csv",
                    track_dir / "sprint_shootout.csv",
                    self.processed_data_dir / f"{year}_{track_k}_sprint_shootout.csv",
                ])
                if round_num is not None:
                    candidates.extend([
                        self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint_shootout.csv",
                        self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sq.csv",
                    ])
            elif s == "sprint_race":
                candidates.extend([
                    track_dir / f"{year}_{track_k}_sprint.csv",
                    track_dir / "sprint.csv",
                    self.processed_data_dir / f"{year}_{track_k}_sprint.csv",
                ])
                if round_num is not None:
                    candidates.extend([
                        self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sprint.csv",
                        self.raw_data_dir / "season" / str(year) / f"{year}_round_{round_num}_sr.csv",
                    ])

            for p in candidates:
                if p.exists():
                    df = self.safe_read_csv(p, normalize=True)
                    if df is not None:
                        if s in ("fp1", "fp2", "fp3"):
                            from apexgrid.data.session_validation import validate_session_dataframe
                            ok, errs = validate_session_dataframe(df, s)
                            if not ok:
                                logger.warning(f"Rejecting invalid practice CSV {p}: {errs}")
                                continue
                        sessions[s] = df
                        break

        return sessions

    def load_historical_track_data(self, track_id: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Loads historical track data if configured as available.
        """
        info = self.get_track_info(track_id)
        if not info.get("historical_data_available", False):
            return None, None

        track_key = self._normalize_track_id(track_id, root_dir=self.root_dir)
        hist_dir = self.raw_data_dir / "tracks" / track_key / "history"
        if not hist_dir.exists():
            hist_dir = self.raw_data_dir / "tracks" / track_key / "historical"
        if not hist_dir.exists():
            hist_dir = self.processed_data_dir

        r_path = hist_dir / f"{track_key}_historical_races.csv"
        q_path = hist_dir / f"{track_key}_historical_qualifying.csv"

        df_r = self.safe_read_csv(r_path, normalize=False) if r_path.exists() else None
        df_q = self.safe_read_csv(q_path, normalize=False) if q_path.exists() else None
        return df_r, df_q

    def load_starting_grid(
        self,
        track_id: str,
        year: Optional[int] = None,
        round_num: Optional[int] = None,
        stage: str = "after_qualifying",
        quali_df: Optional[pd.DataFrame] = None,
        penalties: Optional[Dict[str, Any]] = None,
        expected_grid_size: Optional[int] = None,
        force_refresh: bool = False,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Loads the authoritative starting grid via StartingGridRetriever.
        Supports official manifests and fallback to algorithmic FIA resolution.
        """
        from apexgrid.data.roster_resolver import RosterResolver
        from apexgrid.utils.season_utils import get_active_season

        year = year or get_active_season()

        if round_num is None:
            round_num = self._resolve_round_number(track_id, year)
        if round_num is None:
            raise ValueError(f"Could not resolve round number for track '{track_id}' in {year}.")

        if expected_grid_size is None or expected_grid_size <= 0:
            expected_grid_size = RosterResolver.get_expected_grid_size(year, round_num)

        track_k = self._normalize_track_id(track_id, root_dir=self.root_dir)
        return self.grid_retriever.get_starting_grid(
            track_key=track_k,
            year=year,
            round_num=round_num,
            stage=stage,
            quali_df=quali_df,
            penalties=penalties,
            expected_grid_size=expected_grid_size,
            force_refresh=force_refresh,
        )


