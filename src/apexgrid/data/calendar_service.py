"""
Authoritative F1 Calendar Service
=================================
Retrieves, normalizes, and caches Formula 1 championship schedules using FastF1.
Provides dynamic, calendar-driven season and Grand Prix resolution without
relying on hardcoded 2026 calendar assumptions or silent year substitution.
"""

import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fastf1
import pandas as pd

from apexgrid.utils.circuit_mapping import load_tracks_config, resolve_circuit_key
from apexgrid.utils.json_cache import read_json_cache, write_json_cache
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("calendar_service")

MIN_CHAMPIONSHIP_YEAR = 1950
SCHEDULE_CACHE_TTL_SECONDS = 6 * 60 * 60
SCHEDULE_CACHE_SCHEMA_VERSION = 1


class CalendarRetrievalError(Exception):
    """Raised when FastF1 schedule retrieval fails due to network, API, or system errors."""
    pass


class CalendarUnavailableError(CalendarRetrievalError):
    """Raised when no usable schedule is available online or in the persistent cache."""


@dataclass
class CalendarEvent:
    """Normalized representation of a single Grand Prix event in an F1 championship season."""
    year: int
    round_number: int
    event_name: str
    official_event_name: str
    country: str
    location: str
    circuit_name: str
    circuit_key: Optional[str]
    event_date: Optional[str]
    event_format: str
    is_sprint: bool
    sessions: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CalendarService:
    """
    Centralized service for F1 championship calendar retrieval and normalization.
    Decoupled from CLI presentation and predictive pipeline internals.
    """

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        enable_cache: bool = True,
        cache_dir: Optional[Path] = None,
    ):
        """Create a calendar service.

        ``enable_cache`` controls FastF1's HTTP cache; normalized schedules are
        independently persisted under ``cache_dir/calendar``.
        """
        from apexgrid.utils.paths import get_cache_dir, get_runtime_root
        self.root_dir = Path(root_dir) if root_dir else get_runtime_root()
        self.enable_cache = enable_cache
        self.cache_dir = (
            Path(cache_dir).expanduser().resolve()
            if cache_dir is not None
            else get_cache_dir(self.root_dir)
        )
        self.calendar_cache_dir = self.cache_dir / "calendar"
        self._memory_cache: Dict[int, List[CalendarEvent]] = {}
        self._fastf1_cache_initialized = False

    def _ensure_fastf1_cache(self) -> None:
        if self.enable_cache and not self._fastf1_cache_initialized:
            from apexgrid.utils.paths import enable_fastf1_cache

            enable_fastf1_cache(cache_dir=self.cache_dir / "fastf1")
            self._fastf1_cache_initialized = True

    def clear_cache(self) -> None:
        """Clears in-memory calendars without deleting persistent schedule entries."""
        self._memory_cache.clear()

    def get_schedule_cache_path(self, year: int) -> Path:
        """Return the persistent normalized schedule cache path for a season."""
        return self.calendar_cache_dir / f"schedule_{year}.json"

    def _read_schedule_cache(self, year: int) -> Optional[Tuple[List[CalendarEvent], bool]]:
        entry = read_json_cache(self.get_schedule_cache_path(year))
        expected_context = {
            "type": "calendar_schedule",
            "year": year,
            "schema_version": SCHEDULE_CACHE_SCHEMA_VERSION,
        }
        if (
            entry is None
            or entry.domain != "calendar_schedule"
            or entry.domain_version != SCHEDULE_CACHE_SCHEMA_VERSION
            or entry.context != expected_context
        ):
            return None
        if not isinstance(entry.payload, list):
            logger.warning("Ignoring invalid cached schedule payload for %s.", year)
            return None
        try:
            events = [CalendarEvent(**event) for event in entry.payload]
            if not events:
                logger.warning("Ignoring empty cached schedule for %s.", year)
                return None
            if any(event.year != year for event in events):
                raise ValueError("Cached schedule contains an event for a different year.")
            if not self._has_contiguous_rounds(events):
                raise ValueError("Cached schedule has missing, duplicate, or invalid round numbers.")
        except (TypeError, ValueError) as exc:
            logger.warning("Ignoring invalid cached schedule for %s: %s", year, exc)
            return None
        return events, entry.is_fresh()

    @staticmethod
    def _has_contiguous_rounds(events: List[CalendarEvent]) -> bool:
        rounds = [event.round_number for event in events]
        return bool(rounds) and len(rounds) == len(set(rounds)) and all(r > 0 for r in rounds)

    def _write_schedule_cache(self, year: int, events: List[CalendarEvent]) -> None:
        write_json_cache(
            self.get_schedule_cache_path(year),
            [event.to_dict() for event in events],
            context={
                "type": "calendar_schedule",
                "year": year,
                "schema_version": SCHEDULE_CACHE_SCHEMA_VERSION,
            },
            ttl_seconds=SCHEDULE_CACHE_TTL_SECONDS,
            domain="calendar_schedule",
            domain_version=SCHEDULE_CACHE_SCHEMA_VERSION,
        )

    def _fetch_schedule(self, year: int, force_refresh: bool) -> Any:
        self._ensure_fastf1_cache()
        if force_refresh:
            # FastF1's cache is global; use its scoped bypass so this refresh
            # cannot leave force-renew enabled for unrelated requests.
            with fastf1.Cache.disabled():
                return fastf1.get_event_schedule(year)
        return fastf1.get_event_schedule(year)

    def get_season_schedule(self, year: int, force_refresh: bool = False) -> List[CalendarEvent]:
        """
        Retrieves and normalizes the full championship calendar for a season.

        Parameters
        ----------
        year : int
            Championship year (e.g. 2024, 2026).
        force_refresh : bool, default False
            If True, bypasses memory, disk, and FastF1 HTTP caches. If fetching
            fails, the last valid cached schedule is returned when available.

        Returns
        -------
        List[CalendarEvent]
            Chronological list of championship Grand Prix events (positive rounds).

        Raises
        ------
        ValueError
            If year is outside valid championship history (before 1950).
        CalendarRetrievalError
            If no usable online or cached schedule is available.
        """
        if not isinstance(year, int):
            try:
                year = int(year)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid championship year: {year}. Year must be an integer.")

        if year < MIN_CHAMPIONSHIP_YEAR:
            raise ValueError(f"Year {year} is earlier than the first F1 championship ({MIN_CHAMPIONSHIP_YEAR}).")

        cached_schedule = self._read_schedule_cache(year)
        current_year = date.today().year
        fallback_schedule = None
        if cached_schedule is not None and (year < current_year or cached_schedule[1]):
            fallback_schedule = cached_schedule[0]
        elif year < current_year:
            fallback_schedule = self._memory_cache.get(year)
        if not force_refresh and cached_schedule is not None and cached_schedule[1]:
            self._memory_cache[year] = deepcopy(cached_schedule[0])
            logger.debug("Using persistent cached calendar for season %s.", year)
            return deepcopy(cached_schedule[0])

        logger.info(f"Retrieving FastF1 event schedule for season {year}...")
        try:
            raw_schedule = self._fetch_schedule(year, force_refresh)
        except Exception as e:
            if fallback_schedule is not None:
                logger.warning(
                    "Schedule refresh failed for %s; using the last cached schedule: %s",
                    year,
                    e,
                )
                self._memory_cache[year] = deepcopy(fallback_schedule)
                return deepcopy(fallback_schedule)
            err_msg = f"Failed to retrieve FastF1 schedule for season {year}: {e}"
            logger.error(err_msg)
            raise CalendarUnavailableError(err_msg) from e

        if raw_schedule is None or (isinstance(raw_schedule, pd.DataFrame) and raw_schedule.empty):
            logger.warning(f"FastF1 returned empty schedule for season {year}.")
            if fallback_schedule is not None:
                self._memory_cache[year] = deepcopy(fallback_schedule)
                return deepcopy(fallback_schedule)
            raise CalendarUnavailableError(
                f"FastF1 returned no schedule for season {year}, and no cached schedule is available."
            )

        events = self._normalize_schedule(year, raw_schedule)
        if not events or not self._has_contiguous_rounds(events):
            logger.warning("FastF1 schedule for %s was empty or had incomplete round numbering.", year)
            if fallback_schedule is not None:
                self._memory_cache[year] = deepcopy(fallback_schedule)
                return deepcopy(fallback_schedule)
            raise CalendarUnavailableError(
                f"FastF1 returned no usable championship events for season {year}, "
                "and no cached schedule is available."
            )

        try:
            self._write_schedule_cache(year, events)
        except OSError as exc:
            logger.warning("Could not write schedule cache for %s: %s", year, exc)
        self._memory_cache[year] = deepcopy(events)
        return deepcopy(events)

    def get_calendar(self, year: int, force_refresh: bool = False) -> List[CalendarEvent]:
        """Backward-compatible alias for :meth:`get_season_schedule`."""
        return self.get_season_schedule(year, force_refresh=force_refresh)

    def get_event_by_round(
        self,
        year: int,
        round_number: Optional[int] = None,
        *,
        round_num: Optional[int] = None,
    ) -> Optional[CalendarEvent]:
        """Looks up a specific Grand Prix event by season year and round number."""
        selected_round = round_number if round_number is not None else round_num
        if selected_round is None:
            raise ValueError("round_number is required.")
        calendar = self.get_season_schedule(year)
        for ev in calendar:
            if ev.round_number == int(selected_round):
                return ev
        return None

    def get_event_by_circuit(
        self,
        year: int,
        track_key: Optional[str] = None,
        *,
        circuit_identifier: Optional[str] = None,
    ) -> Optional[CalendarEvent]:
        """
        Looks up a Grand Prix event in a season by circuit identifier,
        name pattern, display name, or alias.
        """
        identifier = track_key if track_key is not None else circuit_identifier
        if not identifier:
            raise ValueError("track_key is required.")
        canon_key = resolve_circuit_key(identifier, root_dir=self.root_dir)
        calendar = self.get_season_schedule(year)
        # Pass 1: exact canonical circuit key match
        if canon_key:
            for ev in calendar:
                if ev.circuit_key and ev.circuit_key == canon_key:
                    return ev
                if resolve_circuit_key(ev.event_name, root_dir=self.root_dir) == canon_key:
                    return ev

        # Pass 2: word-bounded substring match on event_name / location
        ident_lower = str(identifier).strip().lower()
        word_pattern = re.compile(rf"\b{re.escape(ident_lower)}\b") if ident_lower else None
        if word_pattern is not None:
            for ev in calendar:
                if word_pattern.search(ev.event_name.lower()):
                    return ev
                if word_pattern.search(ev.location.lower()):
                    return ev
        return None

    def _normalize_schedule(self, year: int, schedule: pd.DataFrame) -> List[CalendarEvent]:
        """
        Normalizes a raw FastF1 schedule DataFrame into a list of CalendarEvent objects.
        Filters out non-championship testing sessions (round <= 0).
        """
        if "RoundNumber" not in schedule.columns:
            logger.warning(f"Schedule for {year} does not contain 'RoundNumber' column.")
            return []

        # Filter strictly positive championship rounds
        valid_rounds_df = schedule.copy()
        valid_rounds_df["RoundNumber"] = pd.to_numeric(valid_rounds_df["RoundNumber"], errors="coerce")
        championship_df = valid_rounds_df[valid_rounds_df["RoundNumber"] > 0].copy()

        if championship_df.empty:
            logger.warning(f"No positive championship rounds found in schedule for season {year}.")
            return []

        championship_df = championship_df.sort_values(by="RoundNumber")

        tracks_cfg = load_tracks_config(root_dir=self.root_dir)
        normalized_events: List[CalendarEvent] = []

        for _, row in championship_df.iterrows():
            r_num = int(row["RoundNumber"])
            ev_name = str(row.get("EventName", f"Round {r_num}"))
            off_name = str(row.get("OfficialEventName", ev_name))
            country = str(row.get("Country", ""))
            location = str(row.get("Location", ""))
            fmt_raw = str(row.get("EventFormat", "")).strip().lower()

            # Event Date
            raw_date = row.get("EventDate")
            date_str = None
            if pd.notna(raw_date):
                if isinstance(raw_date, (datetime, date, pd.Timestamp)):
                    date_str = pd.Timestamp(raw_date).strftime("%Y-%m-%d")
                else:
                    date_str = str(raw_date).split(" ")[0]

            # Detect sessions (Session1 through Session5)
            sessions_dict = {}
            session_names = []
            for i in range(1, 6):
                s_col = f"Session{i}"
                if s_col in row and pd.notna(row[s_col]):
                    s_name = str(row[s_col]).strip()
                    if s_name:
                        session_names.append(s_name)
                        s_date = row.get(f"Session{i}DateUtc")
                        if pd.isna(s_date) or not str(s_date).strip():
                            s_date = row.get(f"Session{i}Date")
                        s_date = str(s_date) if pd.notna(s_date) else ""
                        sessions_dict[s_name] = s_date

            # Sprint format detection
            sprint_formats = {"sprint", "sprint_shootout", "sprint_qualifying"}
            is_sprint = fmt_raw in sprint_formats or any(
                "sprint" in session_name.lower() for session_name in session_names
            )

            # Resolve canonical circuit key
            circuit_key = self._resolve_event_circuit_key(
                event_name=ev_name,
                official_name=off_name,
                country=country,
                location=location,
                tracks_cfg=tracks_cfg,
            )

            # Determine circuit name
            circuit_name = ""
            if circuit_key and circuit_key in tracks_cfg:
                circuit_name = tracks_cfg[circuit_key].get("circuit_name", "")
            if not circuit_name:
                circuit_name = location or country or ev_name

            event = CalendarEvent(
                year=year,
                round_number=r_num,
                event_name=ev_name,
                official_event_name=off_name,
                country=country,
                location=location,
                circuit_name=circuit_name,
                circuit_key=circuit_key,
                event_date=date_str,
                event_format="sprint" if is_sprint else (fmt_raw or "conventional"),
                is_sprint=is_sprint,
                sessions=sessions_dict,
            )
            normalized_events.append(event)

        return normalized_events

    def _resolve_event_circuit_key(
        self,
        event_name: str,
        official_name: str,
        country: str,
        location: str,
        tracks_cfg: Dict[str, Any],
    ) -> Optional[str]:
        """
        Resolves the canonical circuit key for a schedule event using
        multiple heuristics (EventName, Location, Country, OfficialEventName).
        """
        # 1. Location first (disambiguates venues within the same country, e.g. Madrid vs Barcelona)
        if location:
            key = resolve_circuit_key(location, root_dir=self.root_dir)
            if key:
                return key

        # 2. Direct resolution via event name
        key = resolve_circuit_key(event_name, root_dir=self.root_dir)
        if key:
            return key

        # 3. Country
        if country:
            key = resolve_circuit_key(country, root_dir=self.root_dir)
            if key:
                return key

        # 4. Official event name
        if official_name:
            key = resolve_circuit_key(official_name, root_dir=self.root_dir)
            if key:
                return key

        # 5. Word-boundary match against tracks.json display_name and event_name_patterns
        search_corpus = f"{event_name} {official_name} {location} {country}".lower()
        for k, info in tracks_cfg.items():
            disp = str(info.get("display_name", "")).lower().strip()
            if disp and re.search(rf"\b{re.escape(disp)}\b", search_corpus):
                return k
            for pat in info.get("event_name_patterns", []):
                pat_str = str(pat).lower().strip()
                if pat_str and re.search(rf"\b{re.escape(pat_str)}\b", search_corpus):
                    return k

        return None
