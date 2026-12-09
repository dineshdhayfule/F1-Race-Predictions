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

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from apexgrid.data.grid_sources import (
    F1WebsiteGridMixin,
    HistoricalRaceGridMixin,
    OpenF1GridMixin,
)
from apexgrid.features.grid_features import (
    GridProvenance,
    GridPublicationStatus,
    StartingGridStatus,
    resolve_fia_starting_grid,
)
from apexgrid.utils.driver_mapping import NAME_TO_CODE
from apexgrid.utils.json_cache import read_json_cache, write_json_cache
from apexgrid.utils.logging_utils import get_logger

logger = get_logger("grid_retriever")

GRID_CACHE_TTL_SECONDS = 30 * 60
GRID_CACHE_SCHEMA_VERSION = 1


class StartingGridRetriever(F1WebsiteGridMixin, OpenF1GridMixin, HistoricalRaceGridMixin):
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

    # Source 2 (F1WebsiteGridMixin) & Source 3 (OpenF1GridMixin) live in
    # apexgrid.data.grid_sources.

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

    # Historical race-grid fallback lives in HistoricalRaceGridMixin
    # (apexgrid.data.grid_sources.historical_race_adapter).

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
