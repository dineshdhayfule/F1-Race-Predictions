"""Root-aware track profile resolution and shared circuit-prior lookup."""

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import get_cache_dir, resolve_config_file

logger = get_logger("track_profile_resolver")

_CIRCUIT_TYPES = {"permanent", "street", "temporary"}
_SYNTHETIC_PROFILE = {
    "laps": 55,
    "track_length_km": 5.0,
    "turns": 16,
    "overtaking_ease": 0.50,
}


@dataclass(frozen=True)
class TrackProfile:
    track_key: str
    display_name: str
    circuit_type: str
    laps: int
    track_length_km: float
    turns: int
    overtaking_ease: float
    is_synthetic: bool = False
    confidence: float = 1.0

    @property
    def overtake_difficulty(self) -> float:
        return 1.0 - self.overtaking_ease


@lru_cache(maxsize=32)
def _read_tracks_config(config_path: str, mtime_ns: int) -> Dict[str, Dict[str, Any]]:
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as config_file:
            data = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Unable to read track profiles from %s: %s", path, exc)
        return {}
    tracks = data.get("tracks", {}) if isinstance(data, dict) else {}
    return tracks if isinstance(tracks, dict) else {}


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _custom_config_key(identifier: str, tracks: Mapping[str, Any]) -> Optional[str]:
    needle = _slug(identifier)
    if needle in tracks:
        return needle

    for key, info in tracks.items():
        if not isinstance(info, dict):
            continue
        aliases = info.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        event_patterns = info.get("event_name_patterns", [])
        if isinstance(event_patterns, str):
            event_patterns = [event_patterns]
        website_slugs = info.get("f1_website_slugs", [])
        if isinstance(website_slugs, str):
            website_slugs = [website_slugs]
        candidates = [
            info.get("display_name"),
            info.get("circuit_name"),
            info.get("ergast_circuit_id"),
            *aliases,
            *event_patterns,
            *website_slugs,
        ]
        if any(needle == _slug(candidate) for candidate in candidates if candidate):
            return str(key)
    return None


def _numeric_profile_value(value: Any, *, integer: bool, minimum: float, maximum: Optional[float] = None) -> Optional[Any]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        return None
    if integer and not number.is_integer():
        return None
    return int(number) if integer else number


class TrackProfileResolver:
    """Resolve catalogued venue profiles or return conservative synthetic profiles."""

    @classmethod
    def _discover_online_metadata(
        cls,
        track_key: str,
        raw_identifier: str,
        year: Optional[int] = None,
        root_dir: Optional[Path] = None,
    ) -> Optional[Dict[str, Any]]:
        """Auto-discover static track metadata from cached/online FastF1 and Jolpica."""
        cache_file = get_cache_dir(root_dir) / "tracks_auto" / f"{track_key}.json"
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and cached:
                    return cached
            except (OSError, json.JSONDecodeError):
                pass

        discovered: Dict[str, Any] = {}
        try:
            from apexgrid.historical.circuits_service import HistoricalCircuitsService

            circuit = HistoricalCircuitsService().get_circuit(track_key)
            if circuit is not None:
                if circuit.name:
                    discovered["display_name"] = circuit.name
                    discovered["circuit_name"] = circuit.name
                if any(m in (circuit.name or "").lower() for m in ("street", "marina", "strip")):
                    discovered["circuit_type"] = "street"
        except Exception as exc:
            logger.debug("Online circuit lookup failed for %s: %s", track_key, exc)

        if year is not None:
            try:
                import fastf1

                from apexgrid.data.calendar_service import CalendarService

                ev = CalendarService(root_dir=root_dir).get_event_by_circuit(year, track_key)
                if ev is not None:
                    discovered.setdefault("display_name", ev.event_name or ev.circuit_name)
                    sess = fastf1.get_session(year, ev.round_number, "R")
                    sess.load(laps=False, telemetry=False, weather=False, messages=False)
                    total_laps = getattr(sess, "total_laps", None)
                    if total_laps and int(total_laps) > 0:
                        discovered["laps"] = int(total_laps)
                    cinfo = sess.get_circuit_info()
                    corners = getattr(cinfo, "corners", None) if cinfo is not None else None
                    if corners is not None and len(corners) > 0:
                        discovered["turns"] = int(len(corners))
            except Exception as exc:
                logger.debug("FastF1 circuit metadata enrichment unavailable for %s: %s", track_key, exc)

        if discovered:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(discovered, indent=2), encoding="utf-8")
            except OSError:
                pass
            return discovered
        return None

    @classmethod
    def get_profile(
        cls,
        track_key_or_alias: str,
        root_dir: Optional[Path] = None,
        *,
        allow_online: bool = False,
        year: Optional[int] = None,
    ) -> TrackProfile:
        raw_identifier = str(track_key_or_alias or "").strip()
        normalized_key = _slug(raw_identifier) or "unknown"
        config_path = resolve_config_file("tracks.json", root_dir)
        try:
            mtime_ns = config_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = -1
        tracks = _read_tracks_config(str(config_path.resolve()), mtime_ns)

        canonical_key = resolve_circuit_key(raw_identifier, root_dir=root_dir)
        if not canonical_key or canonical_key not in tracks:
            canonical_key = _custom_config_key(raw_identifier, tracks)

        if canonical_key and isinstance(tracks.get(canonical_key), dict):
            source = tracks[canonical_key]
            circuit_type = str(source.get("circuit_type", "permanent")).strip().lower()
            synthetic = circuit_type not in _CIRCUIT_TYPES
            if synthetic:
                circuit_type = "permanent"

            values: Dict[str, Any] = {}
            for name, default in _SYNTHETIC_PROFILE.items():
                numeric = _numeric_profile_value(
                    source.get(name),
                    integer=name in {"laps", "turns"},
                    minimum=0 if name == "turns" else 0.0,
                    maximum=1.0 if name == "overtaking_ease" else None,
                )
                if numeric is None or (name in {"laps", "track_length_km"} and numeric <= 0):
                    values[name] = default
                    synthetic = True
                else:
                    values[name] = numeric

            if synthetic:
                logger.info(
                    "Track profile for %s is incomplete; using conservative profile defaults.",
                    canonical_key,
                )
            return TrackProfile(
                track_key=str(canonical_key),
                display_name=str(source.get("display_name") or str(canonical_key).replace("_", " ").title()),
                circuit_type=circuit_type,
                laps=values["laps"],
                track_length_km=values["track_length_km"],
                turns=values["turns"],
                overtaking_ease=values["overtaking_ease"],
                is_synthetic=synthetic,
                confidence=0.5 if synthetic else 1.0,
            )

        normalized_name = raw_identifier.lower()
        auto_meta: Optional[Dict[str, Any]] = None
        if allow_online:
            auto_meta = cls._discover_online_metadata(
                normalized_key, raw_identifier, year=year, root_dir=root_dir
            )
        else:
            auto_cache = get_cache_dir(root_dir) / "tracks_auto" / f"{normalized_key}.json"
            if auto_cache.is_file():
                try:
                    loaded = json.loads(auto_cache.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        auto_meta = loaded
                except (OSError, json.JSONDecodeError):
                    auto_meta = None

        if auto_meta:
            c_type = str(auto_meta.get("circuit_type") or (
                "street"
                if any(marker in normalized_name for marker in ("street", "marina", "strip"))
                else "permanent"
            )).lower()
            if c_type not in _CIRCUIT_TYPES:
                c_type = "permanent"
            laps_val = _numeric_profile_value(auto_meta.get("laps"), integer=True, minimum=1) or _SYNTHETIC_PROFILE["laps"]
            turns_val = _numeric_profile_value(auto_meta.get("turns"), integer=True, minimum=0) or _SYNTHETIC_PROFILE["turns"]
            length_val = _numeric_profile_value(auto_meta.get("track_length_km"), integer=False, minimum=0.1) or _SYNTHETIC_PROFILE["track_length_km"]
            ease_val = _numeric_profile_value(auto_meta.get("overtaking_ease"), integer=False, minimum=0.0, maximum=1.0) or _SYNTHETIC_PROFILE["overtaking_ease"]
            return TrackProfile(
                track_key=normalized_key,
                display_name=str(auto_meta.get("display_name") or raw_identifier or normalized_key.replace("_", " ").title()),
                circuit_type=c_type,
                laps=int(laps_val),
                track_length_km=float(length_val),
                turns=int(turns_val),
                overtaking_ease=float(ease_val),
                is_synthetic=True,
                confidence=0.75,
            )

        circuit_type = (
            "street"
            if any(marker in normalized_name for marker in ("street", "marina", "strip"))
            else "permanent"
        )
        logger.info(
            "No catalogued profile for %s; using a synthetic %s circuit profile.",
            raw_identifier or normalized_key,
            circuit_type,
        )
        return TrackProfile(
            track_key=normalized_key,
            display_name=raw_identifier or normalized_key.replace("_", " ").title(),
            circuit_type=circuit_type,
            **_SYNTHETIC_PROFILE,
            is_synthetic=True,
            confidence=0.5,
        )


def resolve_circuit_prior(
    circuit_priors: Optional[Mapping[str, Any]],
    circuit_key: Optional[str],
    circuit_type: Optional[str] = None,
    track_profile: Optional[TrackProfile] = None,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Merge global, layout, and exact-circuit priors from least to most specific."""
    priors = circuit_priors if isinstance(circuit_priors, Mapping) else {}
    profile = track_profile
    if profile is None and circuit_key:
        profile = TrackProfileResolver.get_profile(circuit_key, root_dir=root_dir)

    raw_key = _slug(circuit_key)
    canonical_key = resolve_circuit_key(circuit_key, root_dir=root_dir) if circuit_key else None
    selected_key = (
        canonical_key
        if canonical_key in priors
        else profile.track_key
        if profile and profile.track_key in priors
        else raw_key
    )
    selected_type = (circuit_type or (profile.circuit_type if profile else "")).strip().lower()
    layout_type = "street" if selected_type == "temporary" else selected_type

    merged: Dict[str, Any] = {}
    for key in ("default", f"default_{layout_type}", selected_key):
        value = priors.get(key)
        if isinstance(value, Mapping):
            merged.update(value)
    return merged
