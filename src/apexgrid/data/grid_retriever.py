"""
Starting-Grid Manifest and Multi-Source Retrieval System
========================================================
Authoritative loader and multi-source retrieval engine for F1 starting grids.
Supports:
- Source 1: Official FIA Starting Grid Manifests (data/grids/{year}/{year}_round_{round}_starting_grid.json)
- Source 2: Official Formula 1 Website Published Grid Data (data/raw/grids/{year}/...f1_website_grid.json)
- Source 3: OpenF1 Starting Grid API (GET https://api.openf1.org/v1/starting_grid) with persistent cache
- Source 4: Generic Deterministic FIA Grid Resolver (resolve_fia_starting_grid) fallback
- Canonical schema validation with physical contiguity and pit-lane nullness checks.
- Pre-qualifying cutoff enforcement (no future grids leaked into early stages).
- Full end-to-end metadata preservation (provenance, publication status, document reference).
"""

import http.client
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd

from apexgrid.features.grid_features import (
    GridProvenance,
    GridPublicationStatus,
    StartingGridStatus,
    resolve_fia_starting_grid,
)
from apexgrid.utils.driver_mapping import DRIVER_CATALOG, NAME_TO_CODE
from apexgrid.utils.json_cache import read_json_cache, write_json_cache
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("grid_retriever")

MAX_HTTP_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB cap for external grid fetches


def _read_bounded_response(resp: Any, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> bytes:
    """Read an HTTP response up to ``max_bytes``, raising ValueError if exceeded."""
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"HTTP response exceeded {max_bytes} byte limit.")
    return data

GRID_CACHE_TTL_SECONDS = 30 * 60
GRID_CACHE_SCHEMA_VERSION = 1


class StartingGridRetriever:
    """Authoritative multi-source retrieval and validation engine for F1 starting grids."""

    @staticmethod
    def _resolve_raw_data_dir(root_dir: Path) -> Path:
        from apexgrid.utils.paths import resolve_config_file

        settings_path = resolve_config_file("settings.json", root_dir)
        configured_dir = "data/raw"
        if settings_path.exists():
            try:
                paths = json.loads(settings_path.read_text(encoding="utf-8")).get("paths", {})
                configured_dir = paths.get("raw_data_dir") or configured_dir
            except (OSError, ValueError, TypeError):
                pass
        raw_path = Path(configured_dir).expanduser()
        return raw_path.resolve() if raw_path.is_absolute() else (root_dir / raw_path).resolve()

    def __init__(self, root_dir: Optional[Union[str, Path]] = None):
        from apexgrid.utils.paths import get_cache_dir, get_runtime_root
        self.root_dir = Path(root_dir) if root_dir else get_runtime_root()
        self.raw_data_dir = self._resolve_raw_data_dir(self.root_dir)
        self.grids_dir = self.root_dir / "data" / "grids"
        self.raw_grids_dir = self.raw_data_dir / "grids"
        self.cache_dir = get_cache_dir(self.root_dir)
        self.grid_cache_dir = self.cache_dir / "grids"

    def get_manifest_path(self, year: int, round_num: int) -> Path:
        """Returns the canonical path for an official starting grid manifest."""
        if isinstance(year, bool) or not isinstance(year, int) or year < 1950 or year > 2100:
            raise ValueError(f"Invalid year: {year!r}")
        if isinstance(round_num, bool) or not isinstance(round_num, int) or round_num < 1 or round_num > 100:
            raise ValueError(f"Invalid round_num: {round_num!r}")
        return self.grids_dir / str(year) / f"{year}_round_{round_num}_starting_grid.json"

    @staticmethod
    def _cache_context(
        source: str,
        year: int,
        round_num: int,
        track_key: str,
        stage: str,
        root_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        from apexgrid.utils.circuit_mapping import resolve_circuit_key

        circuit = resolve_circuit_key(track_key, root_dir=root_dir) or str(track_key).strip().lower()
        if not re.fullmatch(r"[a-z0-9_-]+", circuit):
            raise ValueError(f"Invalid circuit identifier for grid cache: {track_key!r}")
        stage_key = re.sub(r"[^a-z0-9_-]+", "_", str(stage or "after_qualifying").lower().strip()).strip("_")
        if not stage_key:
            stage_key = "after_qualifying"
        return {
            "type": "starting_grid",
            "schema_version": GRID_CACHE_SCHEMA_VERSION,
            "source": source,
            "year": int(year),
            "round": int(round_num),
            "circuit": circuit,
            "stage": stage_key,
        }

    def _grid_cache_path(self, context: Dict[str, Any], source: str) -> Path:
        return (
            self.grid_cache_dir
            / str(context["year"])
            / str(context["circuit"])
            / f"round_{context['round']}"
            / str(context["stage"])
            / f"{source}.json"
        )

    def get_openf1_cache_path(
        self,
        year: int,
        round_num: int,
        track_key: str = "unknown",
        stage: str = "after_qualifying",
    ) -> Path:
        """Return the namespaced OpenF1 cache path for a grid retrieval context."""
        context = self._cache_context("openf1", year, round_num, track_key, stage)
        return self._grid_cache_path(context, "openf1")

    def get_f1_website_cache_path(
        self,
        year: int,
        round_num: int,
        track_key: str = "unknown",
        stage: str = "after_qualifying",
    ) -> Path:
        """Return the namespaced F1 website cache path for a grid retrieval context."""
        context = self._cache_context("f1_website", year, round_num, track_key, stage)
        return self._grid_cache_path(context, "f1_website")

    def _legacy_grid_cache_path(self, source: str, year: int, round_num: int) -> Path:
        return self.raw_grids_dir / str(year) / f"{year}_round_{round_num}_{source}_grid.json"

    @staticmethod
    def _read_legacy_grid_cache(path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as cache_file:
                data = json.load(cache_file)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not read legacy grid cache %s: %s", path, exc)
            return None

    def _grid_payload_matches(
        self,
        data: Dict[str, Any],
        year: int,
        round_num: int,
        track_key: str,
    ) -> bool:
        if "season" not in data or "round" not in data or not data.get("circuit_key"):
            return False
        try:
            if int(data["season"]) != int(year) or int(data["round"]) != int(round_num):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        payload_circuit = str(data["circuit_key"]).strip().lower()
        if payload_circuit != str(track_key).strip().lower():
            from apexgrid.utils.circuit_mapping import resolve_circuit_key

            payload_key = resolve_circuit_key(payload_circuit, root_dir=self.root_dir)
            requested_key = resolve_circuit_key(track_key, root_dir=self.root_dir)
            if not payload_key or payload_key != requested_key:
                return False
        return True

    def _load_grid_cache(
        self,
        path: Path,
        legacy_path: Path,
        context: Dict[str, Any],
        year: int,
        round_num: int,
        track_key: str,
    ) -> Tuple[Optional[Dict[str, Any]], bool]:
        entry = read_json_cache(path)
        if (
            entry is not None
            and entry.domain == "starting_grid"
            and entry.domain_version == GRID_CACHE_SCHEMA_VERSION
            and entry.context == context
            and isinstance(entry.payload, dict)
        ):
            if self._grid_payload_matches(entry.payload, year, round_num, track_key):
                return entry.payload, entry.is_fresh()

        legacy_data = self._read_legacy_grid_cache(legacy_path)
        if legacy_data is not None and self._grid_payload_matches(legacy_data, year, round_num, track_key):
            try:
                age_seconds = max(0, int(datetime.now(timezone.utc).timestamp() - legacy_path.stat().st_mtime))
                age_description = f"{age_seconds} seconds"
            except OSError:
                age_description = "unknown (modification time unavailable)"
            logger.warning(
                "Using legacy grid cache %s (age: %s; season=%s, round=%s, source=%s). "
                "This file has no retrieval timestamp or stage metadata.",
                legacy_path,
                age_description,
                year,
                round_num,
                context.get("source", "unknown"),
            )
            return legacy_data, False
        return None, False

    @staticmethod
    def _write_grid_cache(path: Path, data: Dict[str, Any], context: Dict[str, Any]) -> None:
        write_json_cache(
            path,
            data,
            context=context,
            ttl_seconds=GRID_CACHE_TTL_SECONDS,
            domain="starting_grid",
            domain_version=GRID_CACHE_SCHEMA_VERSION,
        )

    def validate_manifest_json(self, data: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validates the schema and sporting invariants of a starting-grid manifest.

        Invariants checked:
        1. Required top-level fields present.
        2. Unique drivers across all entries.
        3. Contiguous physical grid positions 1..N_physical with zero duplicates or gaps.
        4. Pit-lane starters must have grid_pos = None / null and is_pit_lane_start = 1.
        5. Total simulation_start_ranks must be contiguous 1..N_total.
        6. Publication status is valid enum.
        """
        errors = []
        required_top = ["season", "round", "circuit_key", "publication_status", "grid"]
        for f in required_top:
            if f not in data:
                errors.append(f"Missing required top-level field: '{f}'")

        if errors:
            return False, errors

        grid_entries = data.get("grid", [])
        if not isinstance(grid_entries, list) or len(grid_entries) == 0:
            errors.append("Field 'grid' must be a non-empty list of driver records.")
            return False, errors

        drivers_seen = set()
        physical_positions = []
        sim_ranks = []
        n_pit = 0

        for idx, entry in enumerate(grid_entries):
            drv = entry.get("driver") or entry.get("Abbreviation")
            if not drv:
                errors.append(f"Entry {idx} missing driver abbreviation.")
                continue

            drv_clean = NAME_TO_CODE.get(str(drv).upper().strip(), str(drv).upper().strip())
            if "/" in drv_clean or "\\" in drv_clean:
                errors.append(f"Entry {idx} has unresolved shared-drive abbreviation: {drv_clean}")
                continue
            if drv_clean in drivers_seen:
                errors.append(f"Duplicate driver in grid manifest: {drv_clean}")
            drivers_seen.add(drv_clean)

            grid_pos = entry.get("grid_pos")
            if grid_pos is None:
                grid_pos = entry.get("ActualStartingGrid")
            sim_rank = entry.get("simulation_start_rank")
            raw_is_pit = entry.get("is_pit_lane_start", 0)
            try:
                is_pit = int(raw_is_pit) if raw_is_pit is not None and pd.notna(raw_is_pit) else 0
            except (TypeError, ValueError):
                is_pit = 0

            if is_pit == 1:
                n_pit += 1
                if grid_pos is not None and not (isinstance(grid_pos, float) and np.isnan(grid_pos)):
                    errors.append(
                        f"Pit-lane starter {drv_clean} has non-null physical grid_pos: {grid_pos}. "
                        "Pit-lane starters must have grid_pos = null."
                    )
            else:
                if grid_pos is None:
                    status = str(entry.get("status", "")).upper()
                    if status not in ["DNS", "DSQ"]:
                        errors.append(f"Physical starter {drv_clean} has null grid_pos without DNS/DSQ status.")
                else:
                    try:
                        physical_positions.append(int(grid_pos))
                    except (ValueError, TypeError):
                        errors.append(f"Driver {drv_clean} has invalid non-integer grid_pos: {grid_pos}")

            if sim_rank is not None:
                try:
                    sim_ranks.append(int(sim_rank))
                except (ValueError, TypeError):
                    errors.append(f"Driver {drv_clean} has invalid simulation_start_rank: {sim_rank}")

        # Check physical positions contiguity
        if physical_positions:
            n_phys = len(physical_positions)
            sorted_phys = sorted(physical_positions)
            expected_phys = list(range(1, n_phys + 1))
            if sorted_phys != expected_phys:
                errors.append(
                    f"Physical grid positions are not contiguous 1..{n_phys}: {sorted_phys}"
                )

        # Check simulation start ranks contiguity
        if sim_ranks:
            n_sim = len(sim_ranks)
            sorted_sim = sorted(sim_ranks)
            expected_sim = list(range(1, n_sim + 1))
            if sorted_sim != expected_sim:
                errors.append(
                    f"Simulation start ranks are not contiguous 1..{n_sim}: {sorted_sim}"
                )

        return len(errors) == 0, errors

    def validate_grid_dataframe(
        self,
        df: pd.DataFrame,
        expected_grid_size: int = 22,
    ) -> Tuple[bool, List[str]]:
        """
        Validates a canonical starting grid DataFrame for structural and sporting integrity.
        """
        errors = []
        if df is None or df.empty:
            return False, ["Starting grid DataFrame is empty."]

        # Check required columns
        req_cols = ["Abbreviation", "ActualStartingGrid", "simulation_start_rank", "is_pit_lane_start"]
        for c in req_cols:
            if c not in df.columns:
                errors.append(f"Missing required column in starting grid: '{c}'")

        if errors:
            return False, errors

        # Expected grid size validation (allow <= expected_grid_size for DNS/withdrawals)
        if expected_grid_size is not None and expected_grid_size > 0 and len(df) > expected_grid_size:
            errors.append(f"Grid size {len(df)} exceeds expected {expected_grid_size}.")

        # Unique drivers
        if df["Abbreviation"].duplicated().any():
            dups = df[df["Abbreviation"].duplicated()]["Abbreviation"].tolist()
            errors.append(f"Duplicate drivers in starting grid: {dups}")
        combined = df["Abbreviation"].astype(str).str.contains(r"[/\\]", regex=True)
        if combined.any():
            errors.append(
                "Unresolved combined driver abbreviations in starting grid: "
                f"{df.loc[combined, 'Abbreviation'].tolist()}"
            )

        # Physical starters validation
        phys_starters = df[df["is_pit_lane_start"] == 0]
        phys_positions = phys_starters["ActualStartingGrid"].dropna().tolist()
        if len(phys_positions) != len(set(phys_positions)):
            errors.append(f"Duplicate physical grid positions: {phys_positions}")

        try:
            sorted_phys = sorted([int(p) for p in phys_positions])
            expected_phys = list(range(1, len(phys_positions) + 1))
            if any(p < 1 for p in sorted_phys):
                errors.append(f"Physical grid positions must be >= 1: {sorted_phys}")
            elif (expected_grid_size is None or expected_grid_size <= 0 or len(df) == expected_grid_size) and sorted_phys != expected_phys:
                errors.append(f"Physical grid positions are not contiguous 1..{len(phys_positions)}: {sorted_phys}")
        except (ValueError, TypeError) as e:
            errors.append(f"Non-integer physical grid positions detected: {e}")

        # Pit-lane starters validation (must have NaN ActualStartingGrid)
        pit_starters = df[df["is_pit_lane_start"] == 1]
        for _, r in pit_starters.iterrows():
            if pd.notna(r["ActualStartingGrid"]):
                errors.append(f"Pit-lane starter {r['Abbreviation']} has non-null ActualStartingGrid: {r['ActualStartingGrid']}")

        # Simulation start ranks contiguity
        if df["simulation_start_rank"].isna().any():
            errors.append("Missing simulation_start_rank values detected in starting grid.")
        sim_ranks = df["simulation_start_rank"].dropna().tolist()
        try:
            sorted_sim = sorted([int(r) for r in sim_ranks])
            expected_sim = list(range(1, len(df) + 1))
            if sorted_sim != expected_sim:
                errors.append(f"Simulation start ranks are not contiguous 1..{len(df)}: {sorted_sim}")
        except (ValueError, TypeError) as e:
            errors.append(f"Non-integer simulation start ranks detected: {e}")

        return len(errors) == 0, errors

    def get_starting_grid(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: str = "after_qualifying",
        quali_df: Optional[pd.DataFrame] = None,
        penalties: Optional[Dict[str, Any]] = None,
        expected_grid_size: Optional[int] = None,
        force_refresh: bool = False,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Retrieves starting grid using strict multi-source priority:
        1. FIA Official Starting Grid Manifest (data/grids/{year}/)
        2. Official Formula 1 Website Published Grid
        3. OpenF1 Starting Grid API (with persistent local caching)
        4. Generic Deterministic FIA Grid Resolver (resolve_fia_starting_grid)
        """
        if expected_grid_size is None or expected_grid_size <= 0:
            from apexgrid.data.roster_resolver import RosterResolver
            expected_grid_size = RosterResolver.get_expected_grid_size(year, round_num)
        stage_clean = str(stage or "after_qualifying").lower().strip()
        # Strict stage cutoff: before qualifying, official starting grid cannot be published
        if stage_clean in ["pre_fp1", "after_fp1", "after_fp2", "after_fp3", "after_sprint_qualifying", "after_sprint_race", "after_sprint"]:
            logger.info(
                f"Stage '{stage_clean}' is prior to qualifying cutoff. Starting grid is unpublished."
            )
            return None, {
                "provenance": GridProvenance.UNPUBLISHED.value,
                "stage": stage_clean,
                "publication_status": GridPublicationStatus.UNOFFICIAL.value,
                "circuit_key": track_key,
                "season": year,
                "round": round_num,
                "document_reference": "Pre-Qualifying Cutoff",
            }

        # ---------------------------------------------------------------------
        # SOURCE 1: Official FIA Starting Grid Manifest
        # ---------------------------------------------------------------------
        df_fia, meta_fia = self._retrieve_fia_manifest(
            track_key=track_key,
            year=year,
            round_num=round_num,
            expected_grid_size=expected_grid_size,
        )
        if df_fia is not None:
            return df_fia, meta_fia

        # ---------------------------------------------------------------------
        # SOURCE 2: Official Formula 1 Website Published Grid
        # ---------------------------------------------------------------------
        df_f1, meta_f1 = self._retrieve_f1_website(
            track_key=track_key,
            year=year,
            round_num=round_num,
            stage=stage_clean,
            quali_df=quali_df,
            expected_grid_size=expected_grid_size,
            force_refresh=force_refresh,
        )
        if df_f1 is not None:
            return df_f1, meta_f1

        # ---------------------------------------------------------------------
        # SOURCE 3: OpenF1 Starting Grid API (with local persistent cache)
        # ---------------------------------------------------------------------
        df_openf1, meta_openf1 = self._retrieve_openf1(
            track_key=track_key,
            year=year,
            round_num=round_num,
            stage=stage_clean,
            quali_df=quali_df,
            expected_grid_size=expected_grid_size,
            force_refresh=force_refresh,
        )
        if df_openf1 is not None:
            return df_openf1, meta_openf1

        # ---------------------------------------------------------------------
        # SOURCE 4: Algorithmic Fallback (FIA Sporting Regulations Resolver)
        # ---------------------------------------------------------------------
        if quali_df is not None and not quali_df.empty:
            logger.info(
                f"No official manifest or published API grid found for {year} Round {round_num}. "
                "Executing deterministic FIA grid resolution algorithm (FIA Art 42.3)."
            )
            df_alg = resolve_fia_starting_grid(
                df=quali_df,
                penalties=penalties,
                expected_grid_size=expected_grid_size,
            )
            metadata = {
                "provenance": GridProvenance.ALGORITHMIC_FALLBACK.value,
                "publication_status": GridPublicationStatus.PROVISIONAL.value,
                "document_reference": "Algorithmic Provisional Grid (FIA Art 42.3)",
                "season": year,
                "round": round_num,
                "circuit_key": track_key,
                "stage": stage_clean,
            }
            return df_alg, metadata

        # ---------------------------------------------------------------------
        # SOURCE 5: Historical Race Results Grid Fallback (Ergast Archive)
        # ---------------------------------------------------------------------
        from apexgrid.utils.season_utils import get_active_season
        df_hist, meta_hist = (None, {})
        if stage_clean == "post_race" or year < get_active_season():
            df_hist, meta_hist = self._retrieve_historical_race_grid(
                track_key=track_key,
                year=year,
                round_num=round_num,
                stage=stage_clean,
                expected_grid_size=expected_grid_size,
            )
        if df_hist is not None:
            return df_hist, meta_hist

        logger.warning(
            f"Cannot resolve starting grid for {track_key} Round {round_num}: "
            "Neither published grid nor qualifying data was provided."
        )
        return None, {
            "provenance": GridProvenance.MISSING_DATA.value,
            "stage": stage_clean,
            "season": year,
            "round": round_num,
            "circuit_key": track_key,
            "document_reference": "No starting grid or qualifying data available",
        }

    # =========================================================================
    # SOURCE 1 IMPLEMENTATION: FIA OFFICIAL MANIFEST
    # =========================================================================
    def _retrieve_fia_manifest(
        self,
        track_key: str,
        year: int,
        round_num: int,
        expected_grid_size: int = 22,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        manifest_path = self.get_manifest_path(year, round_num)
        if not manifest_path.exists():
            return None, {}

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)

            valid, errs = self.validate_manifest_json(manifest_data)
            m_circuit = str(manifest_data.get("circuit_key", "")).lower()
            if valid and track_key and m_circuit and m_circuit != track_key.lower():
                logger.warning(
                    f"Manifest at {manifest_path} specifies circuit '{m_circuit}', which does not match requested '{track_key}'."
                )
                valid = False
                errs = [f"Circuit key mismatch: manifest={m_circuit} vs requested={track_key}"]

            if not valid:
                logger.warning(f"Manifest at {manifest_path} failed validation: {errs}. Skipping.")
                return None, {}

            df = self._manifest_to_dataframe(manifest_data, expected_grid_size=expected_grid_size)
            valid_df, df_errs = self.validate_grid_dataframe(df, expected_grid_size=expected_grid_size)
            if not valid_df:
                logger.warning(f"Manifest DataFrame validation failed: {df_errs}. Skipping.")
                return None, {}

            doc_ref = manifest_data.get("document_reference", "FIA Official Starting Grid")
            pub_status = manifest_data.get("publication_status", GridPublicationStatus.FINAL.value)
            logger.info(
                f"Loaded official FIA starting grid manifest for {track_key} Round {round_num} "
                f"(Ref: {doc_ref}, Status: {pub_status})"
            )
            metadata = {
                "provenance": GridProvenance.FIA_OFFICIAL.value,
                "manifest_path": str(manifest_path),
                "document_reference": doc_ref,
                "publication_status": pub_status,
                "stewards_notes": manifest_data.get("stewards_notes", []),
                "season": year,
                "round": round_num,
                "circuit_key": track_key,
            }
            return df, metadata
        except Exception as e:
            logger.error(f"Error parsing manifest {manifest_path}: {e}")
            return None, {}

    # =========================================================================
    # SOURCE 2 IMPLEMENTATION: OFFICIAL F1 WEBSITE PUBLISHED GRID
    # =========================================================================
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

        # Refresh stale/missing entries or bypass a fresh entry on explicit refresh.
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
        """
        Fetches and parses the official published starting grid from formula1.com.
        """
        import urllib.request

        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ApexGrid/2.0"}

        # 1. Fetch season races index
        index_url = f"https://www.formula1.com/en/results/{year}/races"
        try:
            req = urllib.request.Request(index_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                html = _read_bounded_response(resp).decode("utf-8", errors="ignore")
        except (OSError, TimeoutError, ValueError, re.error, http.client.HTTPException) as e:
            logger.warning(f"Error fetching season race index from {index_url}: {e}")
            return None

        # Discover race URLs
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

        # 2. Fetch starting grid page
        grid_url = f"https://www.formula1.com/en/results/{year}/races/{target_race_id}/{target_slug}/starting-grid"
        try:
            req = urllib.request.Request(grid_url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                grid_html = _read_bounded_response(resp).decode("utf-8", errors="ignore")
        except (OSError, TimeoutError, ValueError, re.error, http.client.HTTPException) as e:
            logger.warning(f"Error fetching starting grid from {grid_url}: {e}")
            return None

        # 3. Extract table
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

        # 4. Extract steward notes
        stewards_notes = []
        table_end = grid_html.find("</table>")
        if table_end != -1:
            snippet = grid_html[table_end:table_end+3000]
            clean_snippet = re.sub(r'<[^>]+>', ' ', snippet)
            note_match = re.search(r'Note\s*-\s*([^\n\r<]+)', clean_snippet, re.IGNORECASE)
            if note_match:
                note_text = note_match.group(1).strip()
                if "OUR PARTNERS" in note_text:
                    note_text = note_text.split("OUR PARTNERS")[0].strip()
                if note_text:
                    stewards_notes.append(note_text)

        # 5. Parse driver entries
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

        # Separate physical starters and pit lane starters
        physical = [e for e in raw_parsed if e["is_pit"] == 0]
        pit = [e for e in raw_parsed if e["is_pit"] == 1]

        # Sort physical starters by grid_pos
        physical.sort(key=lambda x: x["grid_pos"])

        # Build contiguous simulation start ranks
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

        manifest = {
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
        return manifest

    # =========================================================================
    # SOURCE 3 IMPLEMENTATION: OPENF1 STARTING GRID API
    # =========================================================================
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

        # Validate driver count against quali_df if provided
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

        # 1. Query meetings
        try:
            url_meetings = f"https://api.openf1.org/v1/meetings?year={year}"
            req = urllib.request.Request(url_meetings, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                meetings = json.loads(_read_bounded_response(resp).decode())
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError, ValueError, http.client.HTTPException) as e:
            logger.info(f"OpenF1 meetings query failed ({e}). Continuing to next source.")
            return None

        # 2. Match meeting
        meeting = self._match_openf1_meeting(meetings, track_key=track_key, round_num=round_num)
        if not meeting:
            logger.info(f"OpenF1 meeting not found for circuit '{track_key}' {year}. Continuing to next source.")
            return None

        m_key = meeting.get("meeting_key")

        # 3. Query sessions
        try:
            url_sessions = f"https://api.openf1.org/v1/sessions?meeting_key={m_key}"
            req = urllib.request.Request(url_sessions, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                sessions = json.loads(_read_bounded_response(resp).decode())
        except (URLError, HTTPError, TimeoutError, json.JSONDecodeError, ValueError, http.client.HTTPException) as e:
            logger.info(f"OpenF1 sessions query failed ({e}). Continuing to next source.")
            return None

        # 4. Locate Race session key (and fallback sessions)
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
                    res = json.loads(_read_bounded_response(resp).decode())
                    if res and isinstance(res, list) and len(res) > 0:
                        grid_records = res
                        target_session_key = r_key
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                logger.warning(f"OpenF1 grid lookup failed for {year} R{round_num}: {e}")

        if not grid_records:
            # Query by meeting_key (OpenF1 links some starting grids by meeting)
            try:
                g_url = f"https://api.openf1.org/v1/starting_grid?meeting_key={m_key}"
                req = urllib.request.Request(g_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    res = json.loads(_read_bounded_response(resp).decode())
                    if res and isinstance(res, list) and len(res) > 0:
                        grid_records = res
                        target_session_key = res[0].get("session_key", race_sess.get("session_key") if race_sess else None)
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                logger.warning(f"OpenF1 position lookup failed for {year} R{round_num}: {e}")

        if not grid_records:
            return None

        # 5. Fetch drivers for session to resolve names/numbers
        drivers_data = []
        if target_session_key:
            try:
                d_url = f"https://api.openf1.org/v1/drivers?session_key={target_session_key}"
                req = urllib.request.Request(d_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    drivers_data = json.loads(_read_bounded_response(resp).decode())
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

        # 1. Populate from quali_df if available (authoritative for current weekend)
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

        # 2. Populate from OpenF1 drivers list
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

        # 3. Populate from DRIVER_CATALOG fallback (active-era unique numbers only)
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

        # Assign contiguous simulation_start_rank 1..N (physical starters ordered by grid_pos, then pit-lane)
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

    def _manifest_to_dataframe(
        self,
        manifest_data: Dict[str, Any],
        expected_grid_size: int = 22,
    ) -> pd.DataFrame:
        """Converts validated manifest dictionary to canonical DataFrame."""
        entries = manifest_data.get("grid", [])
        total_entrants = len(entries)
        rows = []

        for e in entries:
            drv = e.get("driver") or e.get("Abbreviation")
            drv_clean = NAME_TO_CODE.get(str(drv).upper().strip(), str(drv).upper().strip())
            team = e.get("team") or e.get("TeamName") or "Unknown"

            q_pos = e.get("qualifying_pos")
            if q_pos is None:
                q_pos = e.get("QualifyingPosition")
            q_pos = float(q_pos) if q_pos is not None else np.nan

            grid_pos = e.get("grid_pos")
            if grid_pos is None:
                grid_pos = e.get("ActualStartingGrid")
            grid_pos = float(grid_pos) if (grid_pos is not None and not pd.isna(grid_pos)) else np.nan
            if pd.notna(grid_pos) and grid_pos <= 0:
                grid_pos = np.nan

            raw_is_pit = e.get("is_pit_lane_start")
            is_pit = int(raw_is_pit if raw_is_pit is not None else (1 if pd.isna(grid_pos) else 0))
            if is_pit == 1:
                grid_pos = np.nan

            sim_rank = e.get("simulation_start_rank")
            if sim_rank is None:
                sim_rank = grid_pos if pd.notna(grid_pos) else float(total_entrants)
            sim_rank = float(sim_rank) if sim_rank is not None else np.nan

            status = e.get("status") or (
                StartingGridStatus.PIT_LANE.value if is_pit == 1 else StartingGridStatus.CLASSIFIED.value
            )

            raw_pen = e.get("grid_penalty_places")
            if raw_pen is None:
                raw_pen = e.get("GridPenalty")
            pen_places = int(raw_pen if raw_pen is not None else 0)
            raw_delta = e.get("grid_vs_quali_delta")
            if raw_delta is not None:
                delta = int(raw_delta)
            else:
                ref_pos = grid_pos if pd.notna(grid_pos) else sim_rank
                delta = int(ref_pos - q_pos) if (pd.notna(ref_pos) and pd.notna(q_pos)) else 0

            grid_norm = e.get("grid_norm")
            if grid_norm is None:
                if pd.notna(sim_rank):
                    grid_norm = (sim_rank - 1.0) / float(max(total_entrants - 1, 1))
                else:
                    grid_norm = np.nan
            else:
                grid_norm = float(grid_norm)

            rows.append({
                "Abbreviation": drv_clean,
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

    def _retrieve_historical_race_grid(
        self,
        track_key: str,
        year: int,
        round_num: int,
        stage: str = "after_qualifying",
        expected_grid_size: Optional[int] = None,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """
        Extracts pre-race starting grid from historical race results (e.g. Ergast GridPosition)
        when separate qualifying or grid manifests are unavailable.

        Strictly enforces ZERO data leakage:
        Only extracts pre-race grid positions and driver identifiers.
        Excludes finishing Position, ClassifiedPosition, Points, Status, Time, and post-race outcome fields.
        """
        stage_clean = str(stage or "after_qualifying").lower().strip()
        from apexgrid.utils.season_utils import get_active_season

        retrospective_stage = stage_clean in {"after_qualifying", "before_race"}
        if stage_clean != "post_race" and (
            not retrospective_stage or year >= get_active_season()
        ):
            logger.info(
                "Skipping historical race-grid fallback for live stage '%s' in season %s.",
                stage_clean,
                year,
            )
            return None, {}

        tk = track_key.lower().strip()
        if not tk or not re.fullmatch(r"[a-z0-9_-]+", tk):
            raise ValueError(f"Invalid track_key: {track_key!r}")
        raw_root = self.raw_data_dir
        race_candidates = [
            raw_root / "season" / str(year) / f"{year}_round_{round_num}_race.csv",
            raw_root / "tracks" / tk / str(year) / f"{year}_{tk}_race.csv",
            raw_root / "tracks" / tk / str(year) / "race.csv",
            raw_root / "tracks" / tk / "history" / f"{tk}_{year}_race.csv",
        ]

        race_df = None
        for p in race_candidates:
            if p.exists() and p.stat().st_size > 0:
                try:
                    df = pd.read_csv(p)
                    if not df.empty and ("GridPosition" in df.columns or "grid" in df.columns):
                        race_df = df
                        break
                except (OSError, ValueError, KeyError) as e:
                    logger.warning(f"Could not read local race grid CSV {p}: {e}")

        # If not found on disk, attempt reading from FastF1 historical session if applicable
        if race_df is None and year < 2018:
            try:
                import fastf1
                sess = fastf1.get_session(year, round_num, "R")
                sess.load(laps=False, telemetry=False, weather=False, messages=False)
                if hasattr(sess, "results") and sess.results is not None and not sess.results.empty:
                    if "GridPosition" in sess.results.columns:
                        race_df = sess.results.copy()
            except (OSError, ValueError, KeyError, RuntimeError) as e:
                logger.warning(f"FastF1 race grid fallback failed for {year} R{round_num}: {e}")

        if race_df is None or race_df.empty:
            return None, {}

        result_columns = {
            "ActualFinish", "Position", "ClassifiedPosition", "Status",
            "Points", "Laps", "Time",
        }
        completed_race_verified = any(
            col in race_df.columns and race_df[col].notna().any()
            for col in result_columns
        )
        if stage_clean != "post_race" and not completed_race_verified:
            logger.warning(
                "Rejecting historical grid for %s %s Round %s: race completion is unverified.",
                track_key,
                year,
                round_num,
            )
            return None, {}

        grid_col = "GridPosition" if "GridPosition" in race_df.columns else "grid"
        if grid_col not in race_df.columns:
            return None, {}

        numeric_grid = pd.to_numeric(race_df[grid_col], errors="coerce")
        if numeric_grid.dropna().empty:
            return None, {}

        # STRICT DATA LEAKAGE PREVENTION:
        # Extract ONLY pre-race fields: DriverId, DriverNumber, FullName, Abbreviation, TeamName, GridPosition
        # Exclude: Position, ClassifiedPosition, Points, Status, Time, Laps, etc.
        from apexgrid.utils.driver_mapping import normalize_driver
        norm_df = normalize_driver(race_df)

        # SEPARATE PHYSICAL CARS FROM DRIVER PARTICIPATION
        # Group driver records by physical car (identified by CarNumber and GridPosition)
        car_col = "DriverNumber" if "DriverNumber" in norm_df.columns else "CarNumber"
        grouped_cars = {}
        for idx, r in norm_df.iterrows():
            c_num = r.get(car_col)
            raw_g = pd.to_numeric(r.get(grid_col), errors="coerce")
            c_key = (c_num, raw_g) if pd.notna(c_num) else (f"grid_{raw_g}", raw_g)
            if c_key not in grouped_cars:
                grouped_cars[c_key] = []
            grouped_cars[c_key].append(r)

        total_physical_cars = len(grouped_cars)
        max_grid_pos = max((int(k[1]) for k in grouped_cars if pd.notna(k[1]) and k[1] > 0), default=0)
        next_pit_rank = max_grid_pos + 1
        physical_entries = []
        driver_participations = []

        for c_key, driver_rows in grouped_cars.items():
            c_num, raw_g = c_key
            first_r = driver_rows[0]
            team = first_r.get("TeamName") or first_r.get("Team") or "Unknown"
            is_shared = len(driver_rows) > 1

            is_pit = 1 if (pd.isna(raw_g) or raw_g <= 0) else 0
            grid_pos = float(raw_g) if (pd.notna(raw_g) and raw_g > 0) else np.nan
            if pd.notna(grid_pos):
                sim_rank = grid_pos
            else:
                sim_rank = float(next_pit_rank)
                next_pit_rank += 1

            # Grid normalization computed strictly against the physical car count
            if pd.notna(sim_rank):
                grid_norm = (sim_rank - 1.0) / float(max(total_physical_cars - 1, 1))
            else:
                grid_norm = np.nan

            # Primary starting-driver identification:
            # Rules: Never infer starter from finish position, points, status, or row order.
            # If source data does not reliably establish starting driver, leave unresolved.
            has_source_starter = any("StartingDriver" in r and pd.notna(r["StartingDriver"]) for r in driver_rows)
            if not is_shared:
                starting_driver = first_r.get("Abbreviation")
                is_starter_resolved = True
                car_abbr = str(starting_driver).strip().upper()
                shared_drvs = [car_abbr]
            elif has_source_starter:
                starter_row = next(r for r in driver_rows if pd.notna(r.get("StartingDriver")))
                starting_driver = str(starter_row.get("Abbreviation")).strip().upper()
                is_starter_resolved = True
                car_abbr = starting_driver
                shared_drvs = [str(r.get("Abbreviation")).strip().upper() for r in driver_rows]
            else:
                starting_driver = None
                is_starter_resolved = False
                shared_drvs = sorted([str(r.get("Abbreviation")).strip().upper() for r in driver_rows])
                car_abbr = " / ".join(shared_drvs)
                logger.warning(
                    "Rejecting historical grid for %s %s: shared-drive car %s has no verified starter.",
                    track_key,
                    year,
                    car_abbr,
                )
                return None, {}

            physical_entries.append({
                "CarNumber": str(c_num) if pd.notna(c_num) else "",
                "Abbreviation": car_abbr,
                "TeamName": str(team).strip(),
                "QualifyingPosition": np.nan,
                "ActualStartingGrid": grid_pos,
                "simulation_start_rank": sim_rank,
                "is_pit_lane_start": is_pit,
                "StartingGridStatus": StartingGridStatus.PIT_LANE.value if is_pit else StartingGridStatus.CLASSIFIED.value,
                "GridPenalty": 0,
                "grid_penalty_places": 0,
                "grid_vs_quali_delta": 0,
                "grid_norm": grid_norm,
                "is_shared_drive": is_shared,
                "is_starting_driver_resolved": is_starter_resolved,
                "StartingDriver": starting_driver,
                "shared_drivers": shared_drvs,
            })

            # Preserve all individual driver participation records
            for r in driver_rows:
                drv = r.get("Abbreviation")
                full_name = r.get("FullName") or r.get("BroadcastName") or drv
                driver_id = r.get("DriverId") or drv
                driver_participations.append({
                    "DriverId": str(driver_id).strip(),
                    "DriverName": str(full_name).strip(),
                    "Abbreviation": str(drv).strip().upper(),
                    "CarNumber": str(c_num) if pd.notna(c_num) else "",
                    "TeamName": str(team).strip(),
                    "ParticipationRole": "shared_unresolved" if is_shared else "solo_starter",
                    "GridPosition": grid_pos,
                    "RaceResultReference": f"{year}_round_{round_num}_race",
                    "is_shared_drive": is_shared,
                    "is_starting_driver": None if is_shared else True,
                })

        grid_df = pd.DataFrame(physical_entries)
        grid_df["_sort_pit"] = grid_df["is_pit_lane_start"].astype(int)
        grid_df["_sort_pos"] = grid_df["ActualStartingGrid"].fillna(float("inf"))
        grid_df = grid_df.sort_values(["_sort_pit", "_sort_pos"]).drop(columns=["_sort_pit", "_sort_pos"]).reset_index(drop=True)
        grid_df["simulation_start_rank"] = np.arange(1, len(grid_df) + 1, dtype=float)
        grid_df["grid_norm"] = (grid_df["simulation_start_rank"] - 1.0) / float(max(len(grid_df) - 1, 1))

        # Store driver participation records in DataFrame attrs for downstream consumers
        grid_df.attrs["driver_participations"] = driver_participations

        metadata = {
            "provenance": GridProvenance.HISTORICAL_RACE_RESULTS.value,
            "publication_status": GridPublicationStatus.FINAL.value,
            "document_reference": "Historical Race Results Official Starting Grid (Ergast Archive)",
            "completed_race_verified": completed_race_verified,
            "season": year,
            "round": round_num,
            "circuit_key": track_key,
            "stage": stage,
            "total_entrants": len(grid_df),
            "total_physical_cars": len(grid_df),
            "total_driver_participations": len(driver_participations),
            "driver_participations": driver_participations,
            "shared_drive_cars_count": sum(1 for c in physical_entries if c["is_shared_drive"]),
        }
        logger.info(
            f"Successfully resolved historical starting grid from race results for {track_key} {year} "
            f"Round {round_num} ({len(grid_df)} physical cars, {len(driver_participations)} driver participations, Ref: {metadata['document_reference']})"
        )
        return grid_df, metadata

    def save_manifest(
        self,
        year: int,
        round_num: int,
        circuit_key: str,
        grid_df: pd.DataFrame,
        document_reference: str = "FIA Official Starting Grid",
        publication_status: str = "FINAL",
        stewards_notes: Optional[List[str]] = None,
    ) -> Path:
        """Saves a canonical starting-grid manifest JSON file."""
        target_path = self.get_manifest_path(year, round_num)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        grid_list = []
        for _, r in grid_df.iterrows():
            grid_pos = int(r["ActualStartingGrid"]) if pd.notna(r.get("ActualStartingGrid")) else None
            sim_rank = int(r["simulation_start_rank"]) if pd.notna(r.get("simulation_start_rank")) else None
            q_pos = int(r["QualifyingPosition"]) if pd.notna(r.get("QualifyingPosition")) else None

            raw_pit = r.get("is_pit_lane_start", 0)
            is_pit_val = int(raw_pit) if raw_pit is not None and pd.notna(raw_pit) else 0
            raw_pen = r.get("grid_penalty_places")
            if raw_pen is None or pd.isna(raw_pen):
                raw_pen = r.get("GridPenalty", 0)
            pen_val = int(raw_pen) if raw_pen is not None and pd.notna(raw_pen) else 0
            raw_delta = r.get("grid_vs_quali_delta", 0)
            delta_val = int(raw_delta) if raw_delta is not None and pd.notna(raw_delta) else 0
            raw_norm = r.get("grid_norm", 0.0)
            norm_val = float(raw_norm) if raw_norm is not None and pd.notna(raw_norm) and np.isfinite(float(raw_norm)) else 0.0

            entry = {
                "driver": str(r["Abbreviation"]),
                "team": str(r.get("TeamName", "Unknown")),
                "qualifying_pos": q_pos,
                "grid_pos": grid_pos,
                "simulation_start_rank": sim_rank,
                "is_pit_lane_start": is_pit_val,
                "status": str(r.get("StartingGridStatus", "CLASSIFIED")),
                "grid_penalty_places": pen_val,
                "grid_vs_quali_delta": delta_val,
                "grid_norm": norm_val,
            }
            grid_list.append(entry)

        manifest = {
            "season": year,
            "round": round_num,
            "circuit_key": circuit_key,
            "publication_status": publication_status,
            "document_reference": document_reference,
            "stewards_notes": stewards_notes or [],
            "grid": grid_list,
        }

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Saved starting grid manifest to {target_path}")
        return target_path
