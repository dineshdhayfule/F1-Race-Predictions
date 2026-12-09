"""Official Formula 1 website starting-grid retrieval adapter."""

from __future__ import annotations

import http.client
import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from apexgrid.data.grid_sources import read_bounded_response
from apexgrid.features.grid_features import GridProvenance, GridPublicationStatus, StartingGridStatus
from apexgrid.utils.driver_mapping import DRIVER_CATALOG
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("grid_retriever")


class F1WebsiteGridMixin:
    """Adapter for retrieving and parsing published starting grids from formula1.com."""

    def _retrieve_f1_website(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: str = "after_qualifying",
        quali_df: Optional[pd.DataFrame] = None,
        expected_grid_size: int = 22,
        timeout: float = 10.0,
        force_refresh: bool = False,
        allow_stale: bool = False,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        context = self._cache_context("f1_website", year, round_num, track_key, stage)
        f1_path = self._grid_cache_path(context, "f1_website")
        legacy_path = self._legacy_grid_cache_path("f1_website", year, round_num)
        cached_data, is_fresh = self._load_grid_cache(
            f1_path, legacy_path, context, year, round_num, track_key
        )
        data = None

        if not force_refresh and is_fresh and cached_data is not None:
            data = cached_data

        if not data:
            data = self._fetch_f1_website_live(
                track_key=track_key,
                year=year,
                round_num=round_num,
                quali_df=quali_df,
                timeout=timeout,
            )
            if data:
                valid, errs = self.validate_manifest_json(data)
                if valid and self._grid_payload_matches(data, year, round_num, track_key):
                    try:
                        self._write_grid_cache(f1_path, data, context)
                        logger.info(f"Cached validated official F1 website grid to {f1_path}")
                    except OSError as e:
                        logger.warning(f"Could not write F1 website cache {f1_path}: {e}")
                else:
                    logger.warning(f"Live F1 website grid failed validation: {errs}")
                    data = None
            if not data and cached_data is not None:
                if allow_stale or getattr(self, "allow_stale_cache", False):
                    logger.warning("F1 website grid refresh failed; using stale cached data from %s.", f1_path)
                    data = cached_data
                else:
                    logger.warning("F1 website grid refresh failed; refusing stale/legacy cached data at %s.", f1_path)

        if not data:
            return None, {}

        try:
            valid, errs = self.validate_manifest_json(data)
            if not valid or not self._grid_payload_matches(data, year, round_num, track_key):
                logger.warning("Cached F1 website grid at %s failed validation: %s", f1_path, errs)
                return None, {}
            df = self._manifest_to_dataframe(data, expected_grid_size=expected_grid_size)
            valid_df, df_errs = self.validate_grid_dataframe(df, expected_grid_size=expected_grid_size)
            if not valid_df:
                logger.warning(f"Official F1 website DataFrame validation failed: {df_errs}")
                return None, {}

            metadata = {
                "provenance": GridProvenance.F1_WEBSITE.value,
                "document_reference": data.get("document_reference", "F1 Official Website Published Starting Grid"),
                "publication_status": data.get("publication_status", GridPublicationStatus.FINAL.value),
                "season": year,
                "round": round_num,
                "circuit_key": track_key,
                "source_url": data.get("source_url", ""),
                "retrieval_timestamp": data.get("retrieval_timestamp", ""),
                "stewards_notes": data.get("stewards_notes", []),
                "stage": stage,
            }
            logger.info(
                f"Successfully loaded official F1 website starting grid for {track_key} Round {round_num} "
                f"({len(df)} drivers, Ref: {metadata['document_reference']})"
            )
            return df, metadata
        except (KeyError, TypeError, ValueError, OSError) as e:
            logger.error(f"Error parsing official F1 website grid: {e}")
            return None, {}

    def _resolve_f1_website_slugs(self, track_key: str) -> List[str]:
        """Resolve candidate formula1.com URL slugs from tracks.json and circuit_mapping."""
        from apexgrid.utils.circuit_mapping import resolve_circuit_key
        from apexgrid.utils.paths import resolve_config_file

        raw_key = str(track_key or "").lower().strip()
        canon_key = resolve_circuit_key(raw_key, root_dir=self.root_dir) or raw_key
        candidates: List[str] = []
        tracks_path = resolve_config_file("tracks.json", self.root_dir)
        if tracks_path.exists():
            try:
                tracks = json.loads(tracks_path.read_text(encoding="utf-8")).get("tracks", {})
                track_info = tracks.get(canon_key) or tracks.get(raw_key) or {}
                candidates.extend(str(s).lower() for s in track_info.get("f1_website_slugs", []) if s)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning("Failed to read f1_website_slugs from %s: %s", tracks_path, exc)

        for fallback in (canon_key.replace("_", "-"), canon_key, raw_key.replace("_", "-"), raw_key):
            if fallback and fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def _fetch_f1_website_live(
        self,
        track_key: str,
        year: int,
        round_num: int,
        quali_df: Optional[pd.DataFrame] = None,
        timeout: float = 10.0,
    ) -> Optional[Dict[str, Any]]:
        """Fetches and parses the official published starting grid from formula1.com."""
        import urllib.request

        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ApexGrid/2.0"}

        index_url = f"https://www.formula1.com/en/results/{year}/races"
        try:
            req = urllib.request.Request(index_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                html = read_bounded_response(resp).decode("utf-8", errors="ignore")
        except (OSError, TimeoutError, ValueError, re.error, http.client.HTTPException) as e:
            logger.warning(f"Error fetching season race index from {index_url}: {e}")
            return None

        matches = re.findall(rf'/en/results/{year}/races/(\d+)/([^"/]+)', html)
        seen = set()
        unique_races = []
        for r_id, slug in matches:
            if (r_id, slug) not in seen:
                seen.add((r_id, slug))
                unique_races.append((r_id, slug))

        if not unique_races:
            logger.warning(f"No race links discovered on {index_url}")
            return None

        patterns = self._resolve_f1_website_slugs(track_key)
        target_race_id = None
        target_slug = None

        if 1 <= round_num <= len(unique_races):
            cand_id, cand_slug = unique_races[round_num - 1]
            if any(p in cand_slug.lower() for p in patterns):
                target_race_id, target_slug = cand_id, cand_slug

        if not target_race_id:
            for cand_id, cand_slug in unique_races:
                if any(p in cand_slug.lower() for p in patterns):
                    target_race_id, target_slug = cand_id, cand_slug
                    break

        if not target_race_id:
            logger.warning(
                f"Could not match track '{track_key}' (Round {round_num}) in F1 season {year} calendar"
            )
            return None

        grid_url = f"https://www.formula1.com/en/results/{year}/races/{target_race_id}/{target_slug}/starting-grid"
        try:
            req = urllib.request.Request(grid_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                grid_html = read_bounded_response(resp).decode("utf-8", errors="ignore")
        except (OSError, TimeoutError, ValueError, re.error, http.client.HTTPException) as e:
            logger.warning(f"Error fetching starting grid from {grid_url}: {e}")
            return None

        tables = re.findall(r'<table[^>]*>(.*?)</table>', grid_html, re.DOTALL)
        if not tables:
            logger.warning(f"No table element found on {grid_url}")
            return None

        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', tables[0], re.DOTALL)
        if len(rows) < 2:
            logger.warning(f"Starting grid table has insufficient rows ({len(rows)}) on {grid_url}")
            return None

        first_data_row_text = re.sub(r'<[^>]+>', ' ', rows[1]).strip().lower()
        if "no results available" in first_data_row_text or "error" in first_data_row_text:
            logger.info(f"Starting grid is not yet published on {grid_url} ({first_data_row_text})")
            return None

        stewards_notes = []
        table_end = grid_html.find("</table>")
        if table_end != -1:
            snippet = grid_html[table_end:table_end + 3000]
            clean_snippet = re.sub(r'<[^>]+>', ' ', snippet)
            note_match = re.search(r'Note\s*-\s*([^\n\r<]+)', clean_snippet, re.IGNORECASE)
            if note_match:
                note_text = note_match.group(1).strip()
                if "OUR PARTNERS" in note_text:
                    note_text = note_text.split("OUR PARTNERS")[0].strip()
                if note_text:
                    stewards_notes.append(note_text)

        quali_lookup = {}
        quali_number_lookup = {}
        if quali_df is not None and not quali_df.empty:
            pos_col = "Position" if "Position" in quali_df.columns else "QualifyingPosition"
            drv_col = "Abbreviation" if "Abbreviation" in quali_df.columns else "Driver"
            number_col = next(
                (col for col in ("DriverNumber", "CarNumber", "Number") if col in quali_df.columns),
                None,
            )
            for _, qr in quali_df.iterrows():
                d_code = str(qr.get(drv_col, "")).upper().strip()
                q_p = qr.get(pos_col)
                if d_code and pd.notna(q_p):
                    try:
                        quali_lookup[d_code] = int(q_p)
                    except (ValueError, TypeError):
                        pass
                if number_col is not None and pd.notna(qr.get(number_col)) and d_code:
                    raw_num = qr[number_col]
                    try:
                        num_norm = str(int(float(raw_num)))
                    except (ValueError, TypeError):
                        num_norm = str(raw_num).strip()
                    quali_number_lookup[num_norm] = d_code

        raw_parsed = []
        for r in rows[1:]:
            cells = [re.sub(r'<[^>]+>', '', c).strip() for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', r, re.DOTALL)]
            if len(cells) < 4:
                continue
            pos_str = cells[0].strip()
            num_str = cells[1].strip()
            driver_cell = cells[2].strip()
            team_str = cells[3].strip()
            time_str = cells[4].strip() if len(cells) > 4 else ""

            clean_driver = driver_cell.replace("\xa0", " ").strip()
            from apexgrid.utils.driver_mapping import EXACT_NAME_TO_CODE

            abbr_canonical = EXACT_NAME_TO_CODE.get(clean_driver.upper())
            full_name = clean_driver
            number_driver = quali_number_lookup.get(num_str)
            if abbr_canonical is None and number_driver is not None:
                abbr_canonical = number_driver
                full_name = DRIVER_CATALOG.get(number_driver, {}).get("full_name", clean_driver)
            if abbr_canonical is None:
                match = re.fullmatch(r"(.+?)\s+([A-Z]{3})", clean_driver)
                if match:
                    candidate_name, candidate_code = match.groups()
                    known_name = DRIVER_CATALOG.get(candidate_code, {}).get("full_name", "")
                    candidate_norm = re.sub(r"[^a-z]", "", candidate_name.lower())
                    known_norm = re.sub(r"[^a-z]", "", known_name.lower())
                    if known_norm and candidate_norm == known_norm:
                        abbr_canonical = candidate_code
                        full_name = candidate_name.strip()
            if abbr_canonical is None:
                logger.warning("Skipping unverified F1 grid participant %r.", clean_driver)
                continue
            if quali_number_lookup:
                if number_driver is None or number_driver != abbr_canonical:
                    logger.warning(
                        "Skipping F1 grid row with driver/number mismatch: %s / %s.",
                        abbr_canonical,
                        num_str,
                    )
                    continue
            if "/" in abbr_canonical or "\\" in abbr_canonical:
                logger.warning("Skipping unresolved combined F1 grid participant %r.", clean_driver)
                continue

            is_pit = 1 if pos_str.upper() in ["PL", "PIT", "PIT LANE", "PITLANE"] else 0
            if not is_pit and stewards_notes:
                for note in stewards_notes:
                    if full_name.lower() in note.lower() and "pit lane" in note.lower():
                        is_pit = 1
                        break

            grid_pos = None
            if not is_pit:
                try:
                    grid_pos = int(pos_str)
                except (ValueError, TypeError):
                    grid_pos = None
                    is_pit = 1

            raw_parsed.append({
                "abbr": abbr_canonical,
                "full_name": full_name,
                "team": team_str,
                "car_number": num_str,
                "grid_pos": grid_pos,
                "is_pit": is_pit,
                "time_str": time_str,
            })

        if not raw_parsed:
            return None

        physical = [e for e in raw_parsed if e["is_pit"] == 0]
        pit = [e for e in raw_parsed if e["is_pit"] == 1]
        physical.sort(key=lambda x: x["grid_pos"])

        total_entrants = len(raw_parsed)
        grid_entries = []

        for rank, e in enumerate(physical, start=1):
            abbr = e["abbr"]
            q_pos = quali_lookup.get(abbr)
            grid_p = e["grid_pos"]
            delta = (grid_p - q_pos) if (q_pos is not None and grid_p is not None) else 0
            pen_places = max(0, delta)

            grid_entries.append({
                "driver": abbr,
                "full_name": e["full_name"],
                "team": e["team"],
                "car_number": e["car_number"],
                "grid_pos": grid_p,
                "qualifying_pos": q_pos,
                "simulation_start_rank": rank,
                "is_pit_lane_start": 0,
                "status": StartingGridStatus.CLASSIFIED.value,
                "grid_penalty_places": pen_places,
                "grid_vs_quali_delta": delta,
                "grid_norm": (rank - 1.0) / float(max(total_entrants - 1, 1)),
            })

        pit_start_rank = len(physical) + 1
        for i, e in enumerate(pit):
            rank = pit_start_rank + i
            abbr = e["abbr"]
            q_pos = quali_lookup.get(abbr)
            delta = (rank - q_pos) if q_pos is not None else 0
            pen_places = max(0, delta)

            grid_entries.append({
                "driver": abbr,
                "full_name": e["full_name"],
                "team": e["team"],
                "car_number": e["car_number"],
                "grid_pos": None,
                "qualifying_pos": q_pos,
                "simulation_start_rank": rank,
                "is_pit_lane_start": 1,
                "status": StartingGridStatus.PIT_LANE.value,
                "grid_penalty_places": pen_places,
                "grid_vs_quali_delta": delta,
                "grid_norm": (rank - 1.0) / float(max(total_entrants - 1, 1)),
            })

        return {
            "season": year,
            "round": round_num,
            "circuit_key": track_key,
            "document_reference": f"Official Formula 1 Website Published Starting Grid ({target_slug.title()} {year})",
            "publication_status": GridPublicationStatus.FINAL.value,
            "source_url": grid_url,
            "retrieval_timestamp": datetime.now(timezone.utc).isoformat(),
            "stewards_notes": stewards_notes,
            "grid": grid_entries,
        }
