"""OpenF1 API starting-grid retrieval adapter."""

from __future__ import annotations

import http.client
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd

from apexgrid.data.grid_sources import read_bounded_response
from apexgrid.features.grid_features import GridProvenance, GridPublicationStatus, StartingGridStatus
from apexgrid.utils.driver_mapping import DRIVER_CATALOG
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("grid_retriever")


class OpenF1GridMixin:
    """Adapter for retrieving and parsing starting grids from the OpenF1 API."""

    def _retrieve_openf1(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: str,
        quali_df: Optional[pd.DataFrame] = None,
        expected_grid_size: int = 22,
        force_refresh: bool = False,
        allow_stale: bool = False,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        context = self._cache_context("openf1", year, round_num, track_key, stage)
        cache_path = self._grid_cache_path(context, "openf1")
        legacy_path = self._legacy_grid_cache_path("openf1", year, round_num)
        cached_data, is_fresh = self._load_grid_cache(
            cache_path, legacy_path, context, year, round_num, track_key
        )
        data = None

        if not force_refresh and is_fresh and cached_data is not None:
            data = cached_data

        if not data:
            data = self._fetch_openf1_live(track_key=track_key, year=year, round_num=round_num)
            if data and "grid" in data and len(data["grid"]) > 0:
                if self._grid_payload_matches(data, year, round_num, track_key):
                    try:
                        self._write_grid_cache(cache_path, data, context)
                    except OSError as e:
                        logger.warning(f"Could not write OpenF1 cache {cache_path}: {e}")
                else:
                    logger.warning("Live OpenF1 grid did not match the requested event context.")
                    data = None
            if not data and cached_data is not None:
                if allow_stale or getattr(self, "allow_stale_cache", False):
                    logger.warning("OpenF1 grid refresh failed; using stale cached data from %s.", cache_path)
                    data = cached_data
                else:
                    logger.warning("OpenF1 grid refresh failed; refusing stale/legacy cached data at %s.", cache_path)

        if not data or "grid" not in data or not data["grid"]:
            return None, {}

        df = self._openf1_to_dataframe(data, quali_df=quali_df, expected_grid_size=expected_grid_size)
        if df is None or df.empty:
            return None, {}

        if quali_df is not None and not quali_df.empty:
            pos_col = "Abbreviation" if "Abbreviation" in quali_df.columns else "Driver"
            quali_drivers = set(quali_df[pos_col].astype(str).str.upper().str.strip())
            grid_drivers = set(df["Abbreviation"].astype(str).str.upper().str.strip())
            if len(quali_drivers) != len(grid_drivers):
                logger.warning(
                    f"OpenF1 grid driver count ({len(grid_drivers)}) does not match qualifying session ({len(quali_drivers)}). Rejecting OpenF1 grid."
                )
                return None, {}

        valid, errs = self.validate_grid_dataframe(df, expected_grid_size=expected_grid_size)
        if not valid:
            logger.warning(f"OpenF1 starting grid validation failed: {errs}. Skipping.")
            return None, {}

        sess_key = data.get("session_key")
        metadata = {
            "provenance": GridProvenance.OPENF1_API.value,
            "publication_status": data.get("publication_status", GridPublicationStatus.PROVISIONAL.value),
            "document_reference": f"OpenF1 API (Session {sess_key})" if sess_key else "OpenF1 Starting Grid API",
            "source": data.get("source", "https://api.openf1.org/v1/starting_grid"),
            "session_key": sess_key,
            "meeting_key": data.get("meeting_key"),
            "retrieval_timestamp": data.get("retrieval_timestamp", ""),
            "season": year,
            "round": round_num,
            "circuit_key": track_key,
            "stage": stage,
        }
        logger.info(
            f"Successfully retrieved and validated OpenF1 starting grid for {track_key} Round {round_num} "
            f"({len(df)} drivers, Ref: {metadata['document_reference']})"
        )
        return df, metadata

    def _match_openf1_meeting(
        self,
        meetings: List[Dict[str, Any]],
        track_key: str,
        round_num: int,
    ) -> Optional[Dict[str, Any]]:
        """Matches a circuit key and round to an OpenF1 meeting record."""
        import unicodedata

        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        def _norm_txt(s: str) -> str:
            nfkd = unicodedata.normalize("NFKD", str(s or ""))
            return "".join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()

        canon_key = resolve_circuit_key(track_key, root_dir=self.root_dir) or str(track_key or "").strip().lower()
        tk_clean = _norm_txt(canon_key.replace("_", " "))

        synonyms = {
            "cota": ["united states", "austin"],
            "austin": ["united states", "austin"],
            "mexico": ["mexico", "hermanos rodriguez"],
            "silverstone": ["british", "great britain"],
            "monza": ["italian", "italy"],
            "spa": ["belgian", "belgium"],
            "red_bull_ring": ["austrian", "austria"],
            "austria": ["austrian", "austria", "spielberg"],
            "interlagos": ["sao paulo", "brazil"],
            "sao_paulo": ["sao paulo", "brazil", "interlagos"],
            "suzuka": ["japanese", "japan"],
            "japan": ["japanese", "japan", "suzuka"],
            "marina_bay": ["singapore"],
            "singapore": ["singapore", "marina bay"],
            "yas_marina": ["abu dhabi"],
            "abu_dhabi": ["abu dhabi", "yas marina"],
            "losail": ["qatar"],
            "qatar": ["qatar", "lusail", "losail"],
            "albert_park": ["australian", "australia"],
            "australia": ["australian", "australia", "melbourne"],
            "jeddah": ["saudi arabian", "saudi"],
            "bahrain": ["bahrain", "sakhir"],
            "sepang": ["malaysian", "malaysia", "sepang"],
            "baku": ["azerbaijan", "baku"],
            "monaco": ["monaco", "monte carlo"],
            "villeneuve": ["canadian", "canada"],
            "canada": ["canadian", "canada", "montreal"],
            "barcelona": ["spanish", "spain", "barcelona"],
            "hungaroring": ["hungarian", "hungary"],
            "zandvoort": ["dutch", "netherlands"],
            "shanghai": ["chinese", "china"],
            "china": ["chinese", "china", "shanghai"],
            "las_vegas": ["las vegas"],
            "miami": ["miami"],
        }
        patterns = synonyms.get(canon_key, synonyms.get(track_key.lower(), [tk_clean]))

        for m in meetings:
            m_name = _norm_txt(m.get("meeting_name", ""))
            m_loc = _norm_txt(m.get("location", ""))
            m_country = _norm_txt(m.get("country_name", ""))
            m_short = _norm_txt(m.get("circuit_short_name", ""))

            if any(p in m_name or p in m_loc or p in m_country or p in m_short for p in patterns):
                return m

        return None

    def _fetch_openf1_live(
        self,
        track_key: str,
        year: int,
        round_num: int,
    ) -> Optional[Dict[str, Any]]:
        """Performs live network query against OpenF1 API endpoints."""
        import urllib.request

        headers = {"User-Agent": "F1PredictionEngine/1.0"}
        timeout = 5

        try:
            url_meetings = f"https://api.openf1.org/v1/meetings?year={year}"
            req = urllib.request.Request(url_meetings, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                meetings = json.loads(read_bounded_response(resp).decode())
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError, ValueError, http.client.HTTPException) as e:
            logger.info(f"OpenF1 meetings query failed ({e}). Continuing to next source.")
            return None

        meeting = self._match_openf1_meeting(meetings, track_key=track_key, round_num=round_num)
        if not meeting:
            logger.info(f"OpenF1 meeting not found for circuit '{track_key}' {year}. Continuing to next source.")
            return None

        m_key = meeting.get("meeting_key")

        try:
            url_sessions = f"https://api.openf1.org/v1/sessions?meeting_key={m_key}"
            req = urllib.request.Request(url_sessions, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sessions = json.loads(read_bounded_response(resp).decode())
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError, ValueError, http.client.HTTPException) as e:
            logger.info(f"OpenF1 sessions query failed ({e}). Continuing to next source.")
            return None

        grid_records = None
        target_session_key = None

        race_sess = next(
            (s for s in sessions if str(s.get("session_name", "")).lower() == "race" or str(s.get("session_type", "")).lower() == "race"),
            None,
        )

        if race_sess:
            r_key = race_sess.get("session_key")
            try:
                g_url = f"https://api.openf1.org/v1/starting_grid?session_key={r_key}"
                req = urllib.request.Request(g_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(read_bounded_response(resp).decode())
                    if res and isinstance(res, list) and len(res) > 0:
                        grid_records = res
                        target_session_key = r_key
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                logger.warning(f"OpenF1 grid lookup failed for {year} R{round_num}: {e}")

        if not grid_records:
            try:
                g_url = f"https://api.openf1.org/v1/starting_grid?meeting_key={m_key}"
                req = urllib.request.Request(g_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(read_bounded_response(resp).decode())
                    if res and isinstance(res, list) and len(res) > 0:
                        grid_records = res
                        target_session_key = res[0].get("session_key", race_sess.get("session_key") if race_sess else None)
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                logger.warning(f"OpenF1 position lookup failed for {year} R{round_num}: {e}")

        if not grid_records:
            return None

        drivers_data = []
        if target_session_key:
            try:
                d_url = f"https://api.openf1.org/v1/drivers?session_key={target_session_key}"
                req = urllib.request.Request(d_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    drivers_data = json.loads(read_bounded_response(resp).decode())
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                logger.warning(f"OpenF1 driver roster lookup failed for session {target_session_key}: {e}")

        return {
            "retrieval_timestamp": datetime.now(timezone.utc).isoformat(),
            "source": f"https://api.openf1.org/v1/starting_grid?session_key={target_session_key}",
            "season": year,
            "round": round_num,
            "circuit_key": track_key,
            "meeting_key": m_key,
            "session_key": target_session_key,
            "publication_status": GridPublicationStatus.PROVISIONAL.value,
            "grid": grid_records,
            "drivers": drivers_data,
        }

    def _openf1_to_dataframe(
        self,
        data: Dict[str, Any],
        quali_df: Optional[pd.DataFrame] = None,
        expected_grid_size: int = 22,
    ) -> Optional[pd.DataFrame]:
        """Converts raw OpenF1 starting grid records to canonical DataFrame."""
        records = data.get("grid", [])
        if not records:
            return None

        num_to_code = {}
        num_to_team = {}

        if quali_df is not None and not quali_df.empty:
            for _, r in quali_df.iterrows():
                num = r.get("DriverNumber")
                abbr = r.get("Abbreviation") or r.get("Driver")
                team = r.get("TeamName") or r.get("Team")
                if pd.notna(num) and pd.notna(abbr):
                    try:
                        n_int = int(num)
                        num_to_code[n_int] = str(abbr).upper().strip()
                        if pd.notna(team):
                            num_to_team[n_int] = str(team).strip()
                    except (ValueError, TypeError):
                        pass

        for d in data.get("drivers", []):
            num = d.get("driver_number")
            acronym = d.get("name_acronym")
            team = d.get("team_name")
            if num is not None and acronym:
                try:
                    n_int = int(num)
                except (ValueError, TypeError):
                    continue
                if n_int not in num_to_code:
                    num_to_code[n_int] = str(acronym).upper().strip()
                if n_int not in num_to_team and team:
                    num_to_team[n_int] = str(team).strip()

        if expected_grid_size >= 22:
            num_counts: Dict[int, int] = {}
            for cat_info in DRIVER_CATALOG.values():
                cat_num = cat_info.get("number")
                if cat_num is not None:
                    num_counts[cat_num] = num_counts.get(cat_num, 0) + 1
            for code, cat_info in DRIVER_CATALOG.items():
                cat_num = cat_info.get("number")
                if cat_num and num_counts.get(cat_num, 0) == 1:
                    if cat_num not in num_to_code:
                        num_to_code[cat_num] = code
                    if cat_num not in num_to_team and cat_info.get("default_team"):
                        num_to_team[cat_num] = cat_info["default_team"]

        quali_map = {}
        if quali_df is not None and not quali_df.empty:
            from apexgrid.utils.driver_mapping import normalize_driver_code

            pos_col = "Position" if "Position" in quali_df.columns else "QualifyingPosition"
            abbr_col = "Abbreviation" if "Abbreviation" in quali_df.columns else "Driver"
            for _, r in quali_df.iterrows():
                d_abbr = normalize_driver_code(str(r[abbr_col]).upper().strip())
                p_val = r.get(pos_col)
                if pd.notna(p_val):
                    try:
                        quali_map[d_abbr] = float(p_val)
                    except (ValueError, TypeError):
                        logger.debug(f"Skipping non-numeric qualifying position '{p_val}' for {d_abbr}")

        total_entrants = len(records)
        parsed_entries = []
        for r in records:
            num = r.get("driver_number")
            try:
                num_key = int(num) if num is not None else None
            except (ValueError, TypeError):
                num_key = None
            raw_pos = r.get("position")
            try:
                pos_val = float(raw_pos) if raw_pos is not None else np.nan
            except (TypeError, ValueError):
                pos_val = np.nan
            if not np.isfinite(pos_val) or pos_val <= 0:
                pos_val = np.nan

            code = num_to_code.get(num_key, f"D{num}")
            team = num_to_team.get(num_key, "Unknown")
            q_pos = quali_map.get(code, pos_val if pd.notna(pos_val) else np.nan)

            is_pit = 1 if (pd.isna(pos_val) or r.get("is_pit_lane_start") == 1) else 0
            grid_pos = pos_val if (pd.notna(pos_val) and is_pit == 0) else np.nan
            parsed_entries.append({
                "code": code,
                "team": team,
                "q_pos": q_pos,
                "grid_pos": grid_pos,
                "is_pit": is_pit,
            })

        parsed_entries.sort(key=lambda e: (e["is_pit"], e["grid_pos"] if pd.notna(e["grid_pos"]) else float("inf"), e["code"]))
        rows = []
        for rank_idx, entry in enumerate(parsed_entries, start=1):
            sim_rank = float(rank_idx)
            code = entry["code"]
            team = entry["team"]
            q_pos = entry["q_pos"]
            grid_pos = entry["grid_pos"]
            is_pit = entry["is_pit"]

            ref_pos = grid_pos if pd.notna(grid_pos) else sim_rank
            delta = int(ref_pos - q_pos) if (pd.notna(ref_pos) and pd.notna(q_pos)) else 0
            pen_places = max(0, delta)

            status = StartingGridStatus.PIT_LANE.value if is_pit == 1 else (
                StartingGridStatus.PENALIZED.value if (pd.notna(grid_pos) and pd.notna(q_pos) and grid_pos > q_pos) else StartingGridStatus.CLASSIFIED.value
            )

            grid_norm = (sim_rank - 1.0) / float(max(total_entrants - 1, 1))

            rows.append({
                "Abbreviation": code,
                "TeamName": team,
                "QualifyingPosition": q_pos,
                "ActualStartingGrid": grid_pos,
                "simulation_start_rank": sim_rank,
                "is_pit_lane_start": is_pit,
                "StartingGridStatus": status,
                "GridPenalty": pen_places,
                "grid_penalty_places": pen_places,
                "grid_vs_quali_delta": delta,
                "grid_norm": grid_norm,
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("simulation_start_rank").reset_index(drop=True)
        return df
