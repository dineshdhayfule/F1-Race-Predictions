"""
ApexGrid — Historical Teammate Analytics Service
=================================================
Performs verified teammate head-to-head comparisons across Formula 1 history.
Enforces:
- Teammate constraint: drivers are only compared when entered for the same constructor in the same event.
- Shared-drive preservation: shared car entries are treated as ties rather than artificial losses.
- Missing qualifying data is never treated as a loss.
- Transparent denominators explaining exclusions (e.g. double DNFs, missing qualifying sessions).
- Fetch-only: In-memory calculations; zero disk persistence.
"""

import math
from typing import Dict, Optional, Tuple

from apexgrid.historical.analytics.models import TeammateComparisonStats
from apexgrid.historical.api_client import HistoricalAPIClient, HistoricalAPIError
from apexgrid.historical.classification_service import HistoricalClassificationService
from apexgrid.historical.qualifying_service import HistoricalQualifyingService
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("historical_teammate_analytics")


class TeammateAnalyticsService:
    """Computes verified head-to-head comparisons between Formula 1 teammates."""

    def __init__(
        self,
        api_client: Optional[HistoricalAPIClient] = None,
        classification_service: Optional[HistoricalClassificationService] = None,
        qualifying_service: Optional[HistoricalQualifyingService] = None,
    ):
        self.api_client = api_client or HistoricalAPIClient()
        self.classification_service = classification_service or HistoricalClassificationService(api_client=self.api_client)
        self.qualifying_service = qualifying_service or HistoricalQualifyingService(api_client=self.api_client)

    def compare_teammates(
        self,
        driver1_id: str,
        driver2_id: str,
        season: int,
        constructor_id: Optional[str] = None,
    ) -> Optional[TeammateComparisonStats]:
        """
        Computes the head-to-head comparison between two drivers in a specific season.

        Args:
            driver1_id: Canonical Ergast driver ID for driver 1 (e.g. 'hamilton').
            driver2_id: Canonical Ergast driver ID for driver 2 (e.g. 'rosberg').
            season: Championship season year.
            constructor_id: Optional specific constructor filter. If None, auto-detects shared constructor.

        Returns:
            Optional[TeammateComparisonStats]: Head-to-head statistics or None if not teammates.
        """
        d1 = str(driver1_id or "").strip().lower()
        d2 = str(driver2_id or "").strip().lower()
        if not d1 or not d2 or d1 == "nan" or d2 == "nan":
            return None

        # 1. Fetch race classifications for the season
        season_races = self.classification_service.get_season_classifications(season)
        if not season_races:
            logger.info(f"No race classification records found for season {season}")
            return None

        # 2. Fetch qualifying results for the season (empty for pre-1994)
        qualifying_error = None
        if season >= 1994:
            try:
                season_quali = self.qualifying_service.get_season_qualifying(season)
            except HistoricalAPIError as exc:
                logger.warning("Qualifying data unavailable for season %s: %s", season, exc)
                season_quali = {}
                qualifying_error = exc
        else:
            season_quali = {}

        # 2b. Fetch sprint points for the season (2021+)
        sprint_points_by_round, sprint_error = self._fetch_season_sprint_points(season)

        # 3. Identify shared rounds
        matched_rounds = []
        c_name = "Unknown Constructor"
        d1_display = d1
        d2_display = d2

        for rnd, entries in season_races.items():
            d1_entry = None
            d2_entry = None
            for e in entries:
                if e.driver_id == d1:
                    d1_entry = e
                    d1_display = e.driver_name
                elif e.driver_id == d2:
                    d2_entry = e
                    d2_display = e.driver_name

            if d1_entry and d2_entry:
                # Check that they drove for the same constructor
                if d1_entry.constructor_id == d2_entry.constructor_id:
                    if constructor_id is None or d1_entry.constructor_id == constructor_id.strip().lower():
                        c_name = d1_entry.constructor_name
                        matched_rounds.append((rnd, d1_entry, d2_entry))

        if not matched_rounds:
            logger.info(f"No cohabited races found for {d1} and {d2} in {season}")
            return None

        races_cohabited = len(matched_rounds)
        d1_race_ahead = 0
        d2_race_ahead = 0
        both_finished_count = 0
        d1_wins = 0
        d2_wins = 0
        d1_podiums = 0
        d2_podiums = 0
        d1_points = 0.0
        d2_points = 0.0
        d1_dnfs = 0
        d2_dnfs = 0

        for rnd, e1, e2 in matched_rounds:
            # Points (Grand Prix + Sprint across cohabited rounds for the shared constructor)
            rnd_sprint = sprint_points_by_round.get(rnd, {})
            d1_points += e1.points + rnd_sprint.get((d1, e1.constructor_id), 0.0)
            d2_points += e2.points + rnd_sprint.get((d2, e2.constructor_id), 0.0)

            # DNF check
            e1_status_lower = str(e1.status or "").strip().lower()
            e2_status_lower = str(e2.status or "").strip().lower()
            e1_position_text = str(e1.position_text or "").strip().upper()
            e2_position_text = str(e2.position_text or "").strip().upper()
            non_start_statuses = (
                "did not start", "dns", "withdrew", "withdrawn", "not started",
                "did not arrive", "did not qualify", "did not prequalify",
                "failed to qualify", "failed to prequalify",
            )
            e1_non_starter = e1_position_text in ("W", "DNQ", "DNPQ", "DNA", "DNS", "F", "N") or any(token in e1_status_lower for token in non_start_statuses)
            e2_non_starter = e2_position_text in ("W", "DNQ", "DNPQ", "DNA", "DNS", "F", "N") or any(token in e2_status_lower for token in non_start_statuses)
            e1_disqualified = e1_position_text == "D" or e1_status_lower in ("disqualified", "excluded")
            e2_disqualified = e2_position_text == "D" or e2_status_lower in ("disqualified", "excluded")
            e1_running = e1_status_lower in ("finished", "lapped") or e1_status_lower.startswith("+")
            e2_running = e2_status_lower in ("finished", "lapped") or e2_status_lower.startswith("+")
            e1_classified = not e1_non_starter and not e1_disqualified and (
                e1_running
                or e1_position_text.isdigit() or (e1.position is not None and e1.position > 0)
            )
            e2_classified = not e2_non_starter and not e2_disqualified and (
                e2_running
                or e2_position_text.isdigit() or (e2.position is not None and e2.position > 0)
            )
            if e1_classified:
                if e1.position == 1:
                    d1_wins += 1
                if e1.position in (1, 2, 3):
                    d1_podiums += 1
            if e2_classified:
                if e2.position == 1:
                    d2_wins += 1
                if e2.position in (1, 2, 3):
                    d2_podiums += 1
            e1_retired = not e1_running and not e1_non_starter and not e1_disqualified
            e2_retired = not e2_running and not e2_non_starter and not e2_disqualified
            if e1_retired:
                d1_dnfs += 1
            if e2_retired:
                d2_dnfs += 1

            # Race finish head-to-head
            if e1_classified and e2_classified:
                both_finished_count += 1
                if e1.position is not None and e2.position is not None:
                    if e1.position < e2.position:
                        d1_race_ahead += 1
                    elif e2.position < e1.position:
                        d2_race_ahead += 1
                    # Shared car tie -> neither ahead
            elif e1_classified and not e2_classified:
                d1_race_ahead += 1
            elif e2_classified and not e1_classified:
                d2_race_ahead += 1
            # If both retired, excluded from finish comparison denominator

        # 4. Qualifying head-to-head
        d1_q_ahead = 0
        d2_q_ahead = 0
        q_sessions_compared = 0
        notes = []

        if season < 1994:
            q_coverage_note = "Qualifying head-to-head unavailable for pre-1994 season (session results absent in provider data)."
            notes.append(q_coverage_note)
        elif qualifying_error is not None:
            q_coverage_note = "Qualifying head-to-head unavailable due to a provider/API error."
            notes.append(q_coverage_note)
        else:
            for rnd, _, _ in matched_rounds:
                q_entries = season_quali.get(rnd, [])
                q_entries = q_entries if isinstance(q_entries, list) else []
                q1_entry = next((q for q in q_entries if q.driver_id == d1), None)
                q2_entry = next((q for q in q_entries if q.driver_id == d2), None)

                # Both must have valid qualifying positions to establish a fair head-to-head
                if q1_entry and q2_entry and q1_entry.position > 0 and q2_entry.position > 0:
                    q_sessions_compared += 1
                    if q1_entry.position < q2_entry.position:
                        d1_q_ahead += 1
                    elif q2_entry.position < q1_entry.position:
                        d2_q_ahead += 1
                else:
                    # Missing or non-participating session excluded from comparison denominator
                    pass

            q_coverage_note = f"Qualifying head-to-head compared across {q_sessions_compared}/{races_cohabited} sessions where both drivers set classifications."

        if both_finished_count < races_cohabited:
            notes.append(f"Race head-to-head includes {races_cohabited - both_finished_count} rounds where one driver suffered a DNF.")
        if sprint_error is not None:
            notes.append("Sprint points unavailable due to a provider/API error; Championship Points reflect Grand Prix points only.")
        elif season >= 2021 and any(rnd in sprint_points_by_round for rnd, _, _ in matched_rounds):
            notes.append("Championship Points include both Grand Prix and Sprint race points across cohabited rounds.")

        return TeammateComparisonStats(
            driver1_id=d1,
            driver1_name=d1_display,
            driver2_id=d2,
            driver2_name=d2_display,
            constructor_name=c_name,
            season=season,
            races_cohabited=races_cohabited,
            both_finished_count=both_finished_count,
            race_h2h=(d1_race_ahead, d2_race_ahead),
            qualifying_sessions_compared=q_sessions_compared,
            qualifying_h2h=(d1_q_ahead, d2_q_ahead),
            qualifying_coverage_note=q_coverage_note,
            wins_comparison=(d1_wins, d2_wins),
            podiums_comparison=(d1_podiums, d2_podiums),
            points_comparison=(round(d1_points, 2), round(d2_points, 2)),
            dnfs_comparison=(d1_dnfs, d2_dnfs),
            notes=notes,
        )

    def _fetch_season_sprint_points(
        self, season: int
    ) -> Tuple[Dict[int, Dict[Tuple[str, str], float]], Optional[Exception]]:
        """Fetch Sprint race points keyed by round and (driver_id, constructor_id) for 2021+ seasons."""
        if season < 2021:
            return {}, None

        try:
            races_raw = self.api_client.get_all_pages(
                endpoint=f"{season}/sprint",
                table_key="RaceTable",
                items_key="Races",
            )
        except HistoricalAPIError as exc:
            logger.warning("Sprint data unavailable for season %s: %s", season, exc)
            return {}, exc
        except Exception as exc:
            logger.warning("Unexpected error fetching sprint data for season %s: %s", season, exc)
            return {}, exc

        sprint_points: Dict[int, Dict[Tuple[str, str], float]] = {}
        for race in races_raw:
            if not isinstance(race, dict):
                continue
            try:
                rnd = int(race.get("round", 0))
            except (ValueError, TypeError):
                continue
            results = race.get("SprintResults")
            if not isinstance(results, list):
                continue

            round_map = sprint_points.setdefault(rnd, {})
            for item in results:
                if not isinstance(item, dict):
                    continue
                drv = item.get("Driver")
                con = item.get("Constructor")
                driver_id = str((drv or {}).get("driverId") or "").strip().lower()
                constructor_id = str((con or {}).get("constructorId") or "").strip().lower()
                if not driver_id or not constructor_id:
                    continue
                try:
                    pts = float(item.get("points", 0.0))
                except (ValueError, TypeError):
                    pts = 0.0
                if not math.isfinite(pts):
                    pts = 0.0
                key = (driver_id, constructor_id)
                round_map[key] = round_map.get(key, 0.0) + pts

        return sprint_points, None
