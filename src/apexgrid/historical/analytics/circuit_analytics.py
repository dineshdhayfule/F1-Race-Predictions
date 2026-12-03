"""
ApexGrid — Historical Circuit Analytics Service
================================================
Analyzes Formula 1 circuit history, venue records, and historical winners across 1950–2026.
Enforces:
- Strictly reports provider-supplied circuit metadata (circuit_id, name, locality, country).
- Zero synthetic generation of unsupported metadata (corners, direction, lap records, length).
- Computes top winning drivers, winning constructors, and podium distribution from verified race classifications.
- Fetch-only: In-memory calculations; zero disk persistence.
"""

from typing import Optional, List, Dict, Any, Tuple
from collections import defaultdict

from apexgrid.historical.api_client import HistoricalAPIClient
from apexgrid.historical.circuits_service import HistoricalCircuitsService
from apexgrid.historical.analytics.models import CircuitAnalyticsSummary
from apexgrid.utils.circuit_mapping import resolve_ergast_circuit_id
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("historical_circuit_analytics")


def _driver_name(driver_info: Any) -> str:
    if not isinstance(driver_info, dict):
        return "Unknown"
    parts = []
    for key in ("givenName", "familyName"):
        value = driver_info.get(key)
        text = str(value).strip() if value is not None else ""
        if text and text.lower() not in ("nan", "none", "null"):
            parts.append(text)
    driver_id = str(driver_info.get("driverId") or "").strip()
    return " ".join(parts) or (driver_id if driver_id.lower() not in ("nan", "none", "null") else "Unknown")


class CircuitAnalyticsService:
    """Computes verified historical circuit analytics."""

    def __init__(
        self,
        api_client: Optional[HistoricalAPIClient] = None,
        circuits_service: Optional[HistoricalCircuitsService] = None,
    ):
        self.api_client = api_client or HistoricalAPIClient()
        self.circuits_service = circuits_service or HistoricalCircuitsService(api_client=self.api_client)

    def get_circuit_history(
        self,
        circuit_id: str,
    ) -> Optional[CircuitAnalyticsSummary]:
        """
        Retrieves historical Grand Prix statistics for a specific circuit venue.

        Args:
            circuit_id: Canonical Ergast circuit ID (e.g. 'monza', 'silverstone', 'spa').

        Returns:
            Optional[CircuitAnalyticsSummary]: Aggregated circuit statistics or None if not found.
        """
        c_clean = resolve_ergast_circuit_id(circuit_id)
        if not c_clean:
            return None

        # 1. Fetch circuit metadata
        circuit_meta = self.circuits_service.get_circuit(c_clean)
        circuit_name = circuit_meta.name if (circuit_meta and circuit_meta.name) else c_clean.replace("_", " ").title()
        locality = circuit_meta.locality if circuit_meta else None
        country = circuit_meta.country if circuit_meta else None

        # 2. Fetch all hosted Grand Prix event records
        races_endpoint = f"circuits/{c_clean}/races"
        try:
            races_raw = self.api_client.get_all_pages(
                endpoint=races_endpoint,
                table_key="RaceTable",
                items_key="Races",
            )
        except Exception as e:
            logger.warning(f"Error querying hosted races for '{c_clean}': {e}")
            return None

        if not races_raw:
            return None

        # Fetch full classifications so podium results beyond P1 are available.
        winners_endpoint = f"circuits/{c_clean}/results"
        try:
            winners_raw = self.api_client.get_all_pages(
                endpoint=winners_endpoint,
                table_key="RaceTable",
                items_key="Races",
            )
        except Exception as e:
            logger.warning(f"Error querying historical winners for '{c_clean}': {e}")
            winners_raw = []

        # 4. Map confirmed race winners by (season, round)
        # Guarantees sprint exclusion as endpoints strictly return official Grand Prix classifications
        winner_by_round: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for w_race in winners_raw:
            if not isinstance(w_race, dict):
                continue
            try:
                s_int = int(w_race.get("season", 0))
                r_int = int(w_race.get("round", 0))
            except (ValueError, TypeError):
                continue

            results = w_race.get("Results")
            if not isinstance(results, list):
                continue
            for res in results:
                if not isinstance(res, dict):
                    continue
                pos_raw = res.get("position")
                try:
                    pos_int = int(pos_raw) if pos_raw is not None else None
                except (ValueError, TypeError):
                    pos_int = None

                if pos_int == 1 or str(res.get("positionText", "")).strip() == "1":
                    winner_by_round[(s_int, r_int)] = res
                    break

        # 5. Reconcile hosted race events with winner records
        # Reconciling by (season, round) ensures scheduled or future events (e.g. 2026 rounds without
        # completed classifications) are not counted as completed race results.
        years_hosted: List[int] = []
        driver_wins: Dict[str, int] = defaultdict(int)
        constructor_wins: Dict[str, int] = defaultdict(int)
        driver_podiums: Dict[str, int] = defaultdict(int)
        recent_winners: List[Tuple[int, str, str]] = []
        completed_races_count = 0

        for race in races_raw:
            if not isinstance(race, dict):
                continue
            try:
                y = int(race.get("season", 0))
                rnd = int(race.get("round", 0))
            except (ValueError, TypeError):
                continue

            race_key = (y, rnd)
            if race_key in winner_by_round:
                completed_races_count += 1
                if y > 0:
                    years_hosted.append(y)

                res = winner_by_round[race_key]
                d_name = _driver_name(res.get("Driver"))

                c_info = res.get("Constructor")
                c_info = c_info if isinstance(c_info, dict) else {}
                c_name = c_info.get("name") or c_info.get("constructorId", "Unknown")
                if str(c_name).strip().lower() in ("nan", "none", "null", ""):
                    c_name = "Unknown"

                driver_wins[d_name] += 1
                constructor_wins[c_name] += 1
                driver_podiums[d_name] += 1
                if y > 0:
                    recent_winners.append((y, d_name, c_name))

        completed_rounds = set(winner_by_round)
        for w_race in winners_raw:
            if not isinstance(w_race, dict):
                continue
            try:
                race_key = (int(w_race.get("season", 0)), int(w_race.get("round", 0)))
            except (ValueError, TypeError):
                continue
            if race_key not in completed_rounds:
                continue
            results = w_race.get("Results")
            if not isinstance(results, list):
                continue
            for res in results:
                if not isinstance(res, dict):
                    continue
                pos_raw = res.get("position")
                try:
                    pos_int = int(pos_raw) if pos_raw is not None else None
                except (ValueError, TypeError):
                    pos_int = None

                if pos_int in (2, 3):
                    driver_podiums[_driver_name(res.get("Driver"))] += 1

        first_year = min(years_hosted) if years_hosted else None
        last_year = max(years_hosted) if years_hosted else None

        # Sort top winning drivers and constructors
        top_drivers = sorted(driver_wins.items(), key=lambda x: x[1], reverse=True)[:10]
        top_constructors = sorted(constructor_wins.items(), key=lambda x: x[1], reverse=True)[:10]
        top_podiums = sorted(driver_podiums.items(), key=lambda x: x[1], reverse=True)[:10]

        # Recent winners in chronological descending order (last 5)
        recent_sorted = sorted(recent_winners, key=lambda x: x[0], reverse=True)[:5]

        coverage_notes = [
            "Venue statistics strictly aggregate official Grand Prix race classifications.",
            "Sprint race sessions are excluded from historical circuit victory records.",
        ]

        total_races = completed_races_count

        return CircuitAnalyticsSummary(
            circuit_id=c_clean,
            circuit_name=circuit_name,
            locality=locality,
            country=country,
            total_races_hosted=total_races,
            first_gp_year=first_year,
            last_gp_year=last_year,
            top_winning_drivers=top_drivers,
            top_winning_constructors=top_constructors,
            top_podium_drivers=top_podiums,
            recent_winners=recent_sorted,
            coverage_notes=coverage_notes,
        )
