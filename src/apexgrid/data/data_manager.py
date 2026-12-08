"""
Safe Data Management and Deletion Engine
========================================
Provides selective, verified deletion of project-generated caches, datasets,
and prediction outputs with strict safety validations:
1. Preview before deletion (counts, exact paths, storage size).
2. Mandatory explicit confirmation (typed phrase for destructive operations).
3. Project-root boundary enforcement (rejects traversal, symlink escapes).
4. Centralized file protection (never deletes source code, configs, tests, docs, git metadata, audit logs).
5. Default protection of historical training datasets.
6. Persistent, append-only deletion audit logging.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from apexgrid.data.deletion_audit import DeletionAuditLogger
from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import (
    get_cache_dir,
    get_runtime_root,
    is_fastf1_cache_active,
    resolve_config_file,
)

logger = get_logger("data_manager")


class DataManager:
    """Safely manages and selectively deletes project-generated data artifacts."""

    PROTECTED_EXTENSIONS: Set[str] = {
        ".py", ".pyc", ".pyo", ".ini", ".toml", ".yaml", ".yml",
        ".env", ".gitignore", ".gitattributes", ".sh", ".bat", ".ps1"
    }

    PROTECTED_DIR_NAMES: Set[str] = {
        ".git", ".venv", "venv", "env", "src", "tests", "config",
        "docs", ".pytest_cache", ".idea", ".vscode", "logs"
    }

    def __init__(self, root_dir: Optional[Path] = None, audit_logger: Optional[DeletionAuditLogger] = None):
        self.root_dir = (Path(root_dir) if root_dir is not None else get_runtime_root()).resolve()
        self.cache_dir = get_cache_dir(self.root_dir)
        if self.cache_dir == self.root_dir or self.root_dir.is_relative_to(self.cache_dir):
            raise ValueError("Configured cache_dir must not equal or contain the runtime root.")
        self.audit_logger = audit_logger or DeletionAuditLogger(root_dir=self.root_dir)

        settings_path = resolve_config_file("settings.json", self.root_dir)
        try:
            with settings_path.open("r", encoding="utf-8") as settings_file:
                configured_paths = json.load(settings_file).get("paths", {})
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Unable to load configured data paths from %s: %s", settings_path, exc)
            configured_paths = {}

        def resolve_data_path(configured: Optional[str], default: str) -> Path:
            path = Path(configured or default).expanduser()
            return (path if path.is_absolute() else self.root_dir / path).resolve()

        self.raw_data_dir = resolve_data_path(
            configured_paths.get("raw_data_dir") or configured_paths.get("data_raw"),
            "data/raw",
        )
        self.processed_data_dir = resolve_data_path(
            configured_paths.get("processed_data_dir") or configured_paths.get("data_processed"),
            "data/processed",
        )
        self.outputs_dir = resolve_data_path(
            configured_paths.get("outputs_dir") or configured_paths.get("outputs"),
            "outputs",
        )

        # Configured tracks
        self.tracks_config_path = resolve_config_file("tracks.json", self.root_dir)
        self.tracks_config: Dict[str, Any] = {}
        if self.tracks_config_path.exists():
            try:
                with open(self.tracks_config_path, "r", encoding="utf-8") as f:
                    self.tracks_config = json.load(f).get("tracks", {})
            except Exception as e:
                logger.warning(f"Failed to load tracks config for data manager: {e}")

    # =========================================================================
    # PATH VALIDATION & SAFETY GUARDS
    # =========================================================================

    def validate_path(self, target: Path) -> Path:
        """
        Validates paths inside the project root or configured cache root.
        Raises ValueError for other paths, traversal attempts, or managed roots.
        """
        resolved = target.resolve()

        inside_project = resolved.is_relative_to(self.root_dir)
        inside_configured_cache = (
            self.cache_dir != self.root_dir
            and resolved.is_relative_to(self.cache_dir)
        )
        if not inside_project and not inside_configured_cache:
            raise ValueError(f"Safety violation: Target '{target}' is outside managed storage roots.")
        if resolved == self.root_dir or resolved == self.cache_dir:
            raise ValueError(f"Safety violation: Target cannot be a managed root directory ({resolved}).")

        # Disallow symlinks pointing outside root
        if target.is_symlink():
            link_target = target.readlink()
            link_resolved = (target.parent / link_target).resolve()
            if not (
                link_resolved.is_relative_to(self.root_dir)
                or (
                    self.cache_dir != self.root_dir
                    and link_resolved.is_relative_to(self.cache_dir)
                )
            ):
                raise ValueError(f"Safety violation: Symlink '{target}' points outside managed storage roots.")

        return resolved

    def _display_path(self, target: Path) -> str:
        resolved = target.resolve()
        if resolved.is_relative_to(self.root_dir):
            return resolved.relative_to(self.root_dir).as_posix()
        return str(resolved)

    def _is_managed_discovery_root(self, path: Path) -> bool:
        resolved = path.resolve()
        return (
            resolved != self.root_dir
            and resolved.is_relative_to(self.root_dir)
        ) or (
            resolved != self.cache_dir
            and resolved.is_relative_to(self.cache_dir)
        )

    def is_protected(self, target: Path, include_historical: bool = False) -> Tuple[bool, str]:
        """
        Determines whether a file or directory is protected from deletion.
        Returns (is_protected: bool, reason: str).
        """
        try:
            resolved = self.validate_path(target)
        except ValueError as e:
            return True, str(e)

        if resolved.is_relative_to(self.root_dir):
            rel = resolved.relative_to(self.root_dir)
        else:
            rel = resolved.relative_to(self.cache_dir)
        parts = rel.parts

        # Top-level directory protection
        if len(parts) >= 1 and parts[0] in self.PROTECTED_DIR_NAMES:
            return True, f"In protected system directory: '{parts[0]}'"

        # Extension protection
        if resolved.is_file() and resolved.suffix.lower() in self.PROTECTED_EXTENSIONS:
            return True, f"Protected file type extension: '{resolved.suffix}'"

        # Explicit documentation protection
        if resolved.name.lower().startswith("readme") or (len(parts) == 1 and resolved.suffix.lower() == ".md"):
            return True, f"Documentation file: '{resolved.name}'"

        # Protect executive reports in the configured outputs root
        if resolved.parent == self.outputs_dir and resolved.name.startswith("EXECUTIVE_REPORT"):
            return True, f"Protected executive architecture documentation: '{resolved.name}'"

        # Protect official FIA starting grid manifests
        if len(parts) >= 2 and parts[0] == "data" and parts[1] == "grids":
            return True, "Protected official FIA starting grid manifest"

        # Audit log protection
        if "deletion_audit.jsonl" in resolved.name or "logs" in parts:
            return True, "Protected deletion audit trail"

        # Historical training datasets protection by default
        if not include_historical:
            from apexgrid.utils.season_utils import get_active_season

            active_year = get_active_season()
            # Past seasons are retained regardless of the configured storage directory.
            raw_parts = resolved.relative_to(self.raw_data_dir).parts if resolved.is_relative_to(self.raw_data_dir) else ()
            processed_parts = (
                resolved.relative_to(self.processed_data_dir).parts
                if resolved.is_relative_to(self.processed_data_dir)
                else ()
            )
            season_parts = raw_parts if raw_parts and raw_parts[0] == "season" else processed_parts
            if len(season_parts) >= 2 and season_parts[0] == "season":
                try:
                    yr = int(season_parts[1])
                    if yr < active_year:
                        return True, f"Protected historical training dataset ({yr})"
                except ValueError:
                    pass

            track_parts = raw_parts if raw_parts and raw_parts[0] == "tracks" else processed_parts
            if len(track_parts) >= 3 and track_parts[0] == "tracks":
                if track_parts[2].lower() == "history":
                    return True, f"Protected historical circuit dataset ({track_parts[1]} history)"
                try:
                    yr = int(track_parts[2])
                    if yr < active_year:
                        return True, f"Protected historical circuit dataset ({track_parts[1]} {yr})"
                except ValueError:
                    pass

        return False, "Eligible"

    # =========================================================================
    # ARTIFACT DISCOVERY
    # =========================================================================

    def discover_cache_data(
        self,
        year: Optional[int] = None,
        track: Optional[str] = None,
        namespaces: Optional[Set[str]] = None,
    ) -> List[Path]:
        """
        Discovers disposable cache files only beneath the configured cache root.
        Event filters apply to structured calendar/grid namespaces; FastF1's
        shared HTTP database is included only for unfiltered cache cleanup or
        when 'fastf1' is explicitly requested in namespaces.
        """
        candidates: List[Path] = []
        if not self.cache_dir.exists():
            return candidates

        ns_filter = {str(n).lower().strip() for n in namespaces} if namespaces is not None else None
        track_key = track.lower().strip() if track else None
        if track_key:
            track_key = resolve_circuit_key(track_key, root_dir=self.root_dir) or track_key
        year_pattern = re.compile(rf"(?<!\d){re.escape(str(year))}(?!\d)") if year is not None else None

        def contains_year(path: Path, base: Path) -> bool:
            relative_parts = path.relative_to(base).parts
            return any(year_pattern.search(part) for part in relative_parts) if year_pattern else True

        for root, _, files in os.walk(self.cache_dir):
            for filename in files:
                path = Path(root) / filename
                relative_parts = [part.lower() for part in path.relative_to(self.cache_dir).parts]
                namespace = relative_parts[0] if relative_parts else ""

                if ns_filter is not None and namespace not in ns_filter:
                    continue
                if year is not None and not contains_year(path, self.cache_dir):
                    continue
                if track_key:
                    if namespace in {"calendar", "fastf1"}:
                        continue
                    if not any(track_key in part for part in relative_parts):
                        continue
                elif year is not None and namespace == "fastf1":
                    continue

                protected, _ = self.is_protected(path)
                if not protected:
                    candidates.append(path)

        # Remove pre-namespace grid-cache files without treating raw datasets
        # or authoritative manifests as disposable cache.
        if ns_filter is None or "grids" in ns_filter:
            legacy_grid_root = self.raw_data_dir / "grids"
            if legacy_grid_root.exists() and self._is_managed_discovery_root(legacy_grid_root):
                for path in legacy_grid_root.rglob("*.json"):
                    if not path.name.endswith(("_openf1_grid.json", "_f1_website_grid.json")):
                        continue
                    if year is not None and not contains_year(path, legacy_grid_root):
                        continue
                    if track_key and not self._legacy_grid_cache_matches_track(path, track_key):
                        continue
                    protected, _ = self.is_protected(path)
                    if not protected:
                        candidates.append(path)

        return sorted(list(set(candidates)))

    def check_fastf1_cache_metadata(self) -> Dict[str, Any]:
        """Inspect fastf1_cache_meta.json and report version/schema compatibility."""
        import fastf1

        from apexgrid.utils.paths import get_fastf1_cache_metadata

        current_ver = str(getattr(fastf1, "__version__", "unknown"))
        meta = get_fastf1_cache_metadata(self.root_dir)
        if meta is None:
            return {"present": False, "is_compatible": False, "current_version": current_ver, "cached_version": None}
        cached_ver = str(meta.get("fastf1_version", ""))
        schema_ver = meta.get("schema_version")
        compatible = (cached_ver == current_ver) and (schema_ver == 1)
        return {
            "present": True,
            "is_compatible": compatible,
            "current_version": current_ver,
            "cached_version": cached_ver,
            "schema_version": schema_ver,
        }

    def _legacy_grid_cache_matches_track(self, path: Path, track_key: str) -> bool:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not inspect legacy grid cache %s: %s", path, exc)
            return False
        if not isinstance(data, dict):
            logger.warning("Ignoring legacy grid cache with a non-object payload: %s", path)
            return False
        payload_circuit = str(data.get("circuit_key", "")).strip().lower()
        return (
            resolve_circuit_key(payload_circuit, root_dir=self.root_dir) or payload_circuit
        ) == track_key

    def get_cache_status(self) -> Dict[str, Any]:
        """Return cache namespace presence, size, and current FastF1 activation."""
        namespaces: Dict[str, Dict[str, Any]] = {}
        for name in ("calendar", "grids", "fastf1"):
            namespace_path = self.cache_dir / name
            files = [path for path in namespace_path.rglob("*") if path.is_file()] if namespace_path.exists() else []
            namespaces[name] = {
                "path": namespace_path,
                "exists": namespace_path.exists(),
                "file_count": len(files),
                "size_bytes": sum(path.stat().st_size for path in files),
            }
        return {
            "root": self.cache_dir,
            "root_exists": self.cache_dir.exists(),
            "fastf1_active": is_fastf1_cache_active(self.cache_dir),
            "namespaces": namespaces,
        }

    def discover_prediction_outputs(
        self,
        track_key: Optional[str] = None,
        year: Optional[int] = None
    ) -> List[Path]:
        """
        Discovers generated prediction outputs in outputs/:
        - Qualifying & race reports (.md)
        - Monte Carlo simulation tables & CSVs (.csv)
        - Model comparison tables
        """
        candidates: List[Path] = []
        out_root = self.outputs_dir
        if not self._is_managed_discovery_root(out_root):
            logger.warning("Skipping output discovery outside managed roots: %s", out_root)
            return []
        if not out_root.exists():
            return []

        search_dirs: List[Path] = []
        if track_key:
            clean_track = str(track_key).strip().lower()
            if any(sep in clean_track for sep in ["/", "\\", ".."]) or not re.match(r"^[a-z0-9_-]+$", clean_track):
                raise ValueError(f"Invalid or unsafe circuit identifier: '{track_key}'")
            try:
                canon = resolve_circuit_key(clean_track, root_dir=self.root_dir)
                if canon:
                    clean_track = canon
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.debug("Circuit key resolution fallback for '%s': %s", clean_track, exc)
            target_dir = (out_root / clean_track).resolve()
            if not target_dir.is_relative_to(out_root) or target_dir == out_root:
                raise ValueError(f"Unsafe path traversal detected in circuit identifier: '{track_key}'")
            search_dirs = [target_dir]
        else:
            search_dirs = [d for d in out_root.iterdir() if d.is_dir()]

        for d in search_dirs:
            if not d.exists():
                continue
            for root, _, files in os.walk(d):
                for f in files:
                    p = Path(root) / f
                    if year is not None and f"{year}" not in f:
                        continue
                    prot, _ = self.is_protected(p)
                    if not prot:
                        candidates.append(p)

        return sorted(list(set(candidates)))

    def discover_collected_datasets(
        self,
        categories: Optional[List[str]] = None,
        include_historical: bool = False,
        year: Optional[int] = None,
    ) -> Dict[str, List[Path]]:
        """
        Discovers collected datasets in data/raw/:
        - Practice: *fp1*, *fp2*, *fp3*
        - Qualifying: *qualifying*, *sprint_qualifying*, *shootout*
        - Race: *race*, *sprint_race*
        - Grids: cached OpenF1 grids (data/raw/grids)
        - Processed: data/processed
        """
        valid_cats = {"practice", "qualifying", "race", "grids", "processed"}
        selected_cats = set(categories) if categories else valid_cats

        classified: Dict[str, List[Path]] = {cat: [] for cat in selected_cats}
        raw_root = self.raw_data_dir
        proc_root = self.processed_data_dir

        # Search data/raw
        if raw_root.exists() and self._is_managed_discovery_root(raw_root):
            for root, _, files in os.walk(raw_root):
                for f in files:
                    p = Path(root) / f
                    if year is not None and not re.search(rf"(?<!\d){year}(?!\d)", str(p)):
                        continue

                    prot, _ = self.is_protected(p, include_historical=include_historical)
                    if prot:
                        continue

                    f_lower = f.lower()
                    if "grids" in p.parts:
                        if "grids" in selected_cats:
                            classified["grids"].append(p)
                    elif any(s in f_lower for s in ["fp1", "fp2", "fp3", "practice"]):
                        if "practice" in selected_cats:
                            classified["practice"].append(p)
                    elif any(s in f_lower for s in ["qualifying", "shootout", "quali"]):
                        if "qualifying" in selected_cats:
                            classified["qualifying"].append(p)
                    elif any(s in f_lower for s in ["race", "sprint"]):
                        if "race" in selected_cats:
                            classified["race"].append(p)
        elif raw_root.exists():
            logger.warning("Skipping raw dataset discovery outside managed roots: %s", raw_root)

        # Search data/processed
        if (
            "processed" in selected_cats
            and proc_root.exists()
            and self._is_managed_discovery_root(proc_root)
        ):
            for root, _, files in os.walk(proc_root):
                for f in files:
                    p = Path(root) / f
                    if year is not None and not re.search(rf"(?<!\d){year}(?!\d)", str(p)):
                        continue
                    prot, _ = self.is_protected(p, include_historical=include_historical)
                    if not prot:
                        classified["processed"].append(p)
        elif "processed" in selected_cats and proc_root.exists():
            logger.warning("Skipping processed dataset discovery outside managed roots: %s", proc_root)

        return {k: sorted(list(set(v))) for k, v in classified.items()}

    def discover_grand_prix_data(
        self,
        track_key: Optional[str] = None,
        year: Optional[int] = None,
        round_num: Optional[int] = None,
        include_historical: bool = False,
        track: Optional[str] = None,
    ) -> Dict[str, List[Path]]:
        """
        Discovers all artifacts belonging strictly to a specific Grand Prix event:
        - Collected session datasets for that round
        - Track-specific collected sessions
        - Event-specific prediction outputs
        - Event-specific cache entries
        """
        raw_track = (track or track_key or "").strip()
        clean_track = ""
        if raw_track:
            clean_track = raw_track.lower()
            if any(sep in clean_track for sep in ["/", "\\", ".."]) or not re.match(r"^[a-z0-9_-]+$", clean_track):
                raise ValueError(f"Invalid or unsafe circuit identifier: '{raw_track}'")
            try:
                canon = resolve_circuit_key(clean_track, root_dir=self.root_dir)
                if canon:
                    clean_track = canon
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.debug("Circuit key resolution fallback for '%s': %s", clean_track, exc)

        from apexgrid.utils.season_utils import get_active_season
        year = year or get_active_season()
        resolved_round = round_num
        if resolved_round is None and clean_track:
            from apexgrid.data.calendar_service import CalendarService, CalendarUnavailableError

            try:
                event = CalendarService(root_dir=self.root_dir).get_event_by_circuit(year, clean_track)
            except CalendarUnavailableError as exc:
                logger.warning(
                    "Calendar unavailable for Grand Prix cleanup %s %s; round-numbered session files "
                    "will not be included: %s",
                    clean_track,
                    year,
                    exc,
                )
            else:
                resolved_round = event.round_number if event is not None else None

        event_files: Dict[str, List[Path]] = {
            "session_data": [],
            "track_data": [],
            "prediction_outputs": [],
            "cached_data": [],
        }

        # 1. Round session data in data/raw/season/{year}
        if resolved_round is not None:
            season_dir = self.raw_data_dir / "season" / str(year)
            if season_dir.exists() and self._is_managed_discovery_root(season_dir):
                for f in season_dir.glob(f"{year}_round_{resolved_round}_*.csv"):
                    prot, _ = self.is_protected(f, include_historical=include_historical)
                    if not prot:
                        event_files["session_data"].append(f)

        # 2. Track data in data/raw/tracks/{clean_track}/{year}
        if clean_track:
            raw_tracks_root = (self.raw_data_dir / "tracks").resolve()
            track_dir = (raw_tracks_root / clean_track / str(year)).resolve()
            if not track_dir.is_relative_to(raw_tracks_root):
                raise ValueError(f"Unsafe track directory traversal: '{clean_track}'")
            if track_dir.exists() and self._is_managed_discovery_root(track_dir):
                for root, _, files in os.walk(track_dir):
                    for f in files:
                        p = Path(root) / f
                        prot, _ = self.is_protected(p, include_historical=include_historical)
                        if not prot:
                            event_files["track_data"].append(p)

            # 3. Prediction outputs in outputs/{clean_track}
            out_root = self.outputs_dir
            if not self._is_managed_discovery_root(out_root):
                logger.warning("Skipping Grand Prix output discovery outside managed roots: %s", out_root)
                out_root = None
            if out_root is None:
                out_dir = None
            else:
                out_dir = (out_root / clean_track).resolve()
            if out_dir is not None and not out_dir.is_relative_to(out_root):
                raise ValueError(f"Unsafe output directory traversal: '{clean_track}'")
            if out_dir is not None and out_dir.exists():
                for f in out_dir.iterdir():
                    if f.is_file() and f"{year}" in f.name:
                        prot, _ = self.is_protected(f, include_historical=include_historical)
                        if not prot:
                            event_files["prediction_outputs"].append(f)

            # 4. Cache files in data/cache/{year} matching track patterns
            event_files["cached_data"].extend(
                self.discover_cache_data(year=year, track=clean_track)
            )

        return {k: sorted(list(set(v))) for k, v in event_files.items()}

    def discover_historical_circuit_data(
        self,
        track_key: Optional[str] = None,
        categories: Optional[List[str]] = None,
    ) -> Dict[str, List[Path]]:
        """
        Discovers previous-years' track-specific historical datasets under
        ``data/raw/tracks/<track>/history/`` and prior-season ``data/raw/tracks/<track>/<year>/``.
        """
        valid_cats = {"qualifying", "race", "practice"}
        selected_cats = set(categories) if categories else valid_cats
        classified: Dict[str, List[Path]] = {cat: [] for cat in selected_cats}

        tracks_root = (self.raw_data_dir / "tracks").resolve()
        if not tracks_root.exists() or not self._is_managed_discovery_root(tracks_root):
            return classified

        if track_key:
            from apexgrid.utils.circuit_mapping import resolve_circuit_key

            clean_track = resolve_circuit_key(track_key, root_dir=self.root_dir) or str(track_key).strip().lower()
            candidate_dirs = [(tracks_root / clean_track).resolve()]
            if not candidate_dirs[0].is_relative_to(tracks_root):
                raise ValueError(f"Unsafe track directory traversal: '{track_key}'")
        else:
            candidate_dirs = sorted(p for p in tracks_root.iterdir() if p.is_dir())

        from apexgrid.utils.season_utils import get_active_season

        active_year = get_active_season()
        for t_dir in candidate_dirs:
            if not t_dir.exists() or not t_dir.is_dir():
                continue
            for sub in sorted(t_dir.iterdir()):
                if not sub.is_dir():
                    continue
                is_history_dir = sub.name == "history"
                is_prior_year_dir = sub.name.isdigit() and int(sub.name) < active_year
                if not (is_history_dir or is_prior_year_dir):
                    continue
                for root, _, files in os.walk(sub):
                    for fname in files:
                        p = Path(root) / fname
                        prot, _ = self.is_protected(p, include_historical=True)
                        if prot:
                            continue
                        f_lower = fname.lower()
                        if any(s in f_lower for s in ("qualifying", "shootout", "quali")):
                            if "qualifying" in selected_cats:
                                classified["qualifying"].append(p)
                        elif any(s in f_lower for s in ("fp1", "fp2", "fp3", "practice")):
                            if "practice" in selected_cats:
                                classified["practice"].append(p)
                        elif any(s in f_lower for s in ("race", "sprint")):
                            if "race" in selected_cats:
                                classified["race"].append(p)

        return {k: sorted(list(set(v))) for k, v in classified.items()}

    def discover_all_project_generated_data(self, include_historical: bool = False) -> Dict[str, List[Path]]:
        """
        Discovers all project-generated data across caches, datasets, and predictions.
        Strictly preserves historical training data unless include_historical=True.
        """
        cached_data = self.discover_cache_data()
        prediction_outputs = self.discover_prediction_outputs()
        collected_datasets = [
            f for flist in self.discover_collected_datasets(include_historical=include_historical).values()
            for f in flist
        ]
        return {
            "cached_data": sorted(set(cached_data)),
            "prediction_outputs": sorted(set(prediction_outputs)),
            "collected_datasets": sorted(set(collected_datasets) - set(cached_data)),
        }

    # =========================================================================
    # PREVIEW & EXECUTION
    # =========================================================================

    def build_deletion_preview(
        self,
        files: List[Path],
        operation_name: str,
        include_historical: bool = False,
        extra_metadata: Optional[Dict[str, Any]] = None,
        operation_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Constructs a structured deletion preview with file counts, estimated storage,
        and required confirmation requirements.
        """
        valid_files: List[Path] = []
        excluded_files: List[Tuple[Path, str]] = []
        total_bytes = 0

        for f in dict.fromkeys(files):
            try:
                prot, reason = self.is_protected(f, include_historical=include_historical)
                if prot:
                    excluded_files.append((f, reason))
                    continue

                res = self.validate_path(f)
                if res.is_file():
                    valid_files.append(res)
                    total_bytes += res.stat().st_size
            except Exception as e:
                excluded_files.append((f, str(e)))

        # Categorize valid files
        categories: Dict[str, int] = {}
        for vf in valid_files:
            rel = self._display_path(vf)
            is_legacy_grid_cache = (
                vf.is_relative_to(self.raw_data_dir / "grids")
                and vf.name.endswith(("_openf1_grid.json", "_f1_website_grid.json"))
            )
            if vf.is_relative_to(self.cache_dir) or is_legacy_grid_cache or vf.suffix.lower() in [".tmp", ".temp"]:
                cat = "Cache data"
            elif "outputs" in rel:
                cat = "Prediction outputs"
            elif "season" in rel:
                cat = "Season round datasets"
            elif "tracks" in rel:
                cat = "Circuit-specific datasets"
            elif "grids" in rel:
                cat = "Cached grid data"
            else:
                cat = "Other generated data"
            categories[cat] = categories.get(cat, 0) + 1

        # Explicit, operation-aware confirmation requirements:
        # 1. Comprehensive project-generated data deletion: "DELETE ALL GENERATED DATA"
        # 2. Historical training dataset deletion (opt-in): "DELETE HISTORICAL DATA"
        # 3. All other scoped operations (cache, outputs, datasets, grand prix): Yes/No (req_phrase = None)
        # Never infer destructive confirmation requirements merely from the word "all" in display labels.
        op_name_lower = (operation_name or "").lower().strip()
        is_comprehensive_all = (
            operation_type in ("all_project_generated_data", "clean_all", "all_generated_data")
            or op_name_lower in (
                "delete all project-generated data",
                "delete all project generated data",
                "delete all generated data",
            )
            or ("project-generated data" in op_name_lower and "delete all" in op_name_lower)
            or ("project generated data" in op_name_lower and "delete all" in op_name_lower)
        )

        req_phrase = None
        if is_comprehensive_all:
            req_phrase = "DELETE ALL GENERATED DATA"
        elif include_historical:
            req_phrase = "DELETE HISTORICAL DATA"

        return {
            "operation": operation_name,
            "operation_type": operation_type,
            "target_files": valid_files,
            "target_paths": [self._display_path(p) for p in valid_files],
            "file_count": len(valid_files),
            "total_bytes": total_bytes,
            "storage_formatted": self._format_size(total_bytes),
            "categories": categories,
            "excluded_count": len(excluded_files),
            "excluded_files": [(self._display_path(p) if p.is_relative_to(self.root_dir) or p.resolve().is_relative_to(self.cache_dir) else str(p), r) for p, r in excluded_files],
            "historical_included": include_historical,
            "required_confirmation_phrase": req_phrase,
            "metadata": extra_metadata or {},
        }

    def execute_deletion_plan(
        self,
        preview: Dict[str, Any],
        confirmed: bool = False,
        confirmation_phrase: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes approved deletion plan with strict path re-validation.
        Logs operation to persistent deletion_audit.jsonl.
        """
        op_name = preview.get("operation", "Unknown Deletion")
        target_files: List[Path] = preview.get("target_files", [])
        target_paths = preview.get("target_paths", [])
        hist_inc = preview.get("historical_included", False)
        req_phrase = preview.get("required_confirmation_phrase")

        if not confirmed:
            self.audit_logger.log_operation(
                operation_type=op_name,
                files_identified=preview.get("target_paths", []),
                files_deleted=[],
                files_excluded=[p for p, _ in preview.get("excluded_files", [])],
                failed_deletions=[],
                storage_reclaimed_bytes=0,
                historical_included=hist_inc,
                confirmed=False,
                status="CANCELLED",
                metadata=preview.get("metadata"),
            )
            return {
                "status": "CANCELLED",
                "message": "Operation cancelled by user.",
                "files_deleted_count": 0,
                "reclaimed_bytes": 0,
            }

        if req_phrase and (confirmation_phrase or "").strip() != req_phrase:
            return {
                "status": "REJECTED",
                "message": f"Confirmation phrase mismatch. Expected '{req_phrase}', got '{confirmation_phrase}'.",
                "files_deleted_count": 0,
                "reclaimed_bytes": 0,
            }

        if not isinstance(target_paths, (list, tuple, set)) or not target_paths:
            return {
                "status": "REJECTED",
                "message": "Safety violation: deletion preview has no approved target paths.",
                "files_deleted_count": 0,
                "reclaimed_bytes": 0,
            }

        approved_paths = {str(path) for path in target_paths}
        try:
            for target in target_files:
                resolved_target = self.validate_path(Path(target))
                if self._display_path(resolved_target) not in approved_paths:
                    raise ValueError(
                        f"Safety violation: Path '{target}' was not included in approved deletion preview."
                    )
        except (OSError, TypeError, ValueError) as exc:
            return {
                "status": "REJECTED",
                "message": str(exc),
                "files_deleted_count": 0,
                "reclaimed_bytes": 0,
            }

        deleted_paths: List[str] = []
        failed_deletions: List[Dict[str, str]] = []
        reclaimed_bytes = 0

        affected_dirs: Set[Path] = set()
        preview_target_paths = approved_paths

        for f in target_files:
            try:
                # Re-validate immediately before deletion
                prot, reason = self.is_protected(f, include_historical=hist_inc)
                if prot:
                    failed_deletions.append({"path": str(f), "error": f"Protected: {reason}"})
                    continue

                res = self.validate_path(f)
                rel_path = self._display_path(res)

                # Verify path was included in approved preview (preview tampering defense)
                if preview_target_paths and rel_path not in preview_target_paths:
                    failed_deletions.append({
                        "path": str(f),
                        "error": "Safety violation: Path was not included in approved deletion preview."
                    })
                    continue

                if Path(f).is_symlink():
                    # Unlink the symlink itself rather than following to target
                    Path(f).unlink()
                    deleted_paths.append(rel_path)
                elif res.is_file():
                    sz = res.stat().st_size
                    res.unlink()
                    reclaimed_bytes += sz
                    deleted_paths.append(rel_path)
                    affected_dirs.add(res.parent)
                else:
                    failed_deletions.append({"path": str(f), "error": "Target is not a regular file or does not exist."})
            except Exception as e:
                failed_deletions.append({"path": str(f), "error": str(e)})

        # Safely remove empty subdirectories up to root data/cache or outputs
        for d in sorted(list(affected_dirs), key=lambda x: len(x.parts), reverse=True):
            try:
                if d.exists() and d != self.root_dir and not any(d.iterdir()):
                    in_configured_cache = d.is_relative_to(self.cache_dir)
                    in_outputs = d.is_relative_to(self.outputs_dir)
                    legacy_grid_root = self.raw_data_dir / "grids"
                    in_legacy_grid_cache = d.is_relative_to(legacy_grid_root)
                    if d != self.cache_dir and d != legacy_grid_root and (
                        in_configured_cache or in_outputs or in_legacy_grid_cache
                    ):
                        d.rmdir()
            except (OSError, ValueError) as exc:
                logger.debug("Could not remove empty directory %s: %s", d, exc)

        status = "COMPLETED"
        if failed_deletions:
            status = "PARTIAL_FAILURE" if deleted_paths else "FAILED"

        audit_entry = self.audit_logger.log_operation(
            operation_type=op_name,
            files_identified=preview.get("target_paths", []),
            files_deleted=deleted_paths,
            files_excluded=[p for p, _ in preview.get("excluded_files", [])],
            failed_deletions=failed_deletions,
            storage_reclaimed_bytes=reclaimed_bytes,
            historical_included=hist_inc,
            confirmed=True,
            status=status,
            metadata=preview.get("metadata"),
        )

        if preview.get("operation_type") in {
            "cache",
            "all_generated_data",
            "clean_all",
            "all_project_generated_data",
        }:
            from apexgrid.historical.api_client import HistoricalAPIClient

            HistoricalAPIClient.clear_shared_cache()

        return {
            "status": status,
            "operation": op_name,
            "files_identified_count": len(target_files),
            "files_deleted_count": len(deleted_paths),
            "failed_count": len(failed_deletions),
            "failed_deletions": failed_deletions,
            "storage_reclaimed_bytes": reclaimed_bytes,
            "storage_reclaimed_formatted": self._format_size(reclaimed_bytes),
            "audit_log_path": str(self.audit_logger.log_path),
            "audit_entry": audit_entry,
        }

    # =========================================================================
    # HELPERS
    # =========================================================================

    @staticmethod
    def format_size(size_bytes: int) -> str:
        """Human-readable byte-size formatter."""
        return DataManager._format_size(size_bytes)

    @staticmethod
    def _format_size(size_bytes: int) -> str:
        """Formats byte count to human-readable size string."""
        if size_bytes < 1024:
            return f"{size_bytes} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes / 1024:.2f} KB"
        elif size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes / (1024 * 1024):.2f} MB"
        else:
            return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"
