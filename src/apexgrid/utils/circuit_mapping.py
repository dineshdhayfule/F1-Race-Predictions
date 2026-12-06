"""
Circuit Mapping and Canonical Identifier Resolution Utility
============================================================
Provides centralized, configuration-driven resolution of F1 circuit keys.
Uses config/tracks.json as the authoritative single source of truth.
Ensures feature modules, simulation models, and prediction pipelines always
receive canonical circuit keys ('baku', 'mexico', 'austin', 'canada', etc.)
regardless of whether the input is a display name, event pattern, slug, or alias.
"""

import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from apexgrid.utils.paths import get_config_path, resolve_config_file

TRACKS_CONFIG_PATH = get_config_path("tracks.json")

# Common known aliases mapping to canonical keys in config/tracks.json
CANONICAL_ALIASES: Dict[str, str] = {
    # Short abbreviations / acronyms / circuit nicknames
    "cota": "austin",
    "circuit_of_the_americas": "austin",
    "interlagos": "sao_paulo",
    "autodromo_jose_carlos_pace": "sao_paulo",
    "montreal": "canada",
    "circuit_gilles_villeneuve": "canada",
    "villeneuve": "canada",
    "suzuka": "japan",
    "albert_park": "australia",
    "melbourne": "australia",
    "shanghai": "china",
    "red_bull_ring": "austria",
    "spielberg": "austria",
    "catalunya": "barcelona",
    "hungaroring": "hungary",
    "budapest": "hungary",
    "marina_bay": "singapore",
    "yas_marina": "abu_dhabi",
    "losail": "qatar",
    "lusail": "qatar",
    "jeddah": "jeddah",
    "bahrain": "bahrain",
    "sakhir": "bahrain",
    "malaysia": "sepang",
    "malaysian_grand_prix": "sepang",
    "vegas": "las_vegas",
    "las_vegas_strip": "las_vegas",
    "brazil": "sao_paulo",
    "great_britain": "silverstone",
    "uk": "silverstone",
    "azerbaijan": "baku",
    "netherlands": "zandvoort",
    "uae": "abu_dhabi",
    "usa": "austin",
    "united_states": "austin",
}


@lru_cache(maxsize=16)
def _load_tracks_config_cached(path: str, mtime_ns: int) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    tracks = data.get("tracks", {}) if isinstance(data, dict) else {}
    return tracks if isinstance(tracks, dict) else {}


def load_tracks_config(root_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Loads tracks configuration, reloading when its path or modification time changes."""
    config_path = (
        resolve_config_file("tracks.json", root_dir)
        if root_dir is not None
        else TRACKS_CONFIG_PATH
    )
    try:
        mtime_ns = config_path.stat().st_mtime_ns
    except OSError:
        return {}
    return copy.deepcopy(_load_tracks_config_cached(str(config_path.resolve()), mtime_ns))


def get_canonical_circuit_keys(root_dir: Optional[Path] = None) -> List[str]:
    """Returns sorted list of all 23 canonical circuit keys configured in tracks.json."""
    return sorted(list(load_tracks_config(root_dir).keys()))


def resolve_circuit_key(
    identifier: Optional[str],
    fallback: Optional[str] = None,
    root_dir: Optional[Path] = None,
) -> Optional[str]:
    """
    Resolves any track identifier (canonical key, display name, circuit name,
    event name pattern, snake_case slug, or alias) into its canonical key.

    Parameters
    ----------
    identifier : str, optional
        Input track string (e.g. 'baku', 'Azerbaijan Grand Prix', 'azerbaijan_grand_prix', 'COTA').
    fallback : str, optional
        Fallback key to return if circuit cannot be identified (default: None).

    Returns
    -------
    str or None
        Canonical key from tracks.json, or fallback if unresolved.
    """
    if identifier is None:
        return fallback

    raw = str(identifier).strip()
    if not raw:
        return fallback

    clean_key = raw.lower().replace("-", "_").replace(" ", "_").strip()
    tracks_cfg = load_tracks_config(root_dir)

    # 1. Exact match against canonical keys in tracks.json
    if clean_key in tracks_cfg:
        return clean_key

    # 2. Match against common aliases
    if clean_key in CANONICAL_ALIASES:
        aliased = CANONICAL_ALIASES[clean_key]
        if aliased in tracks_cfg:
            return aliased

    # 3. Match against display names and circuit names in tracks.json
    clean_spaces = raw.lower().replace("_", " ").strip()
    for k, info in tracks_cfg.items():
        disp_name = str(info.get("display_name", "")).lower().strip()
        circ_name = str(info.get("circuit_name", "")).lower().strip()
        aliases = info.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        if any(
            clean_spaces == str(alias).lower().strip()
            or clean_key == str(alias).lower().replace(" ", "_").replace("-", "_").strip()
            for alias in aliases
        ):
            return k

        # Check exact display_name or slugified display_name
        if clean_spaces == disp_name or clean_key == disp_name.replace(" ", "_"):
            return k

        # Check circuit_name
        if clean_spaces == circ_name or clean_key == circ_name.replace(" ", "_"):
            return k

        # Check patterns declared in event_name_patterns
        patterns = info.get("event_name_patterns", [])
        for pat in patterns:
            pat_clean = str(pat).lower().strip()
            if pat_clean and (clean_spaces == pat_clean or clean_key == pat_clean.replace(" ", "_")):
                return k

        # Substring / token matching if display name contained in identifier
        if disp_name and disp_name in clean_spaces:
            return k

    # 4. Partial / fuzzy pattern match across event_name_patterns with word boundaries
    clean_key_spaces = clean_key.replace("_", " ")
    for k, info in tracks_cfg.items():
        patterns = info.get("event_name_patterns", [])
        for pat in patterns:
            pat_clean = str(pat).lower().strip()
            if not pat_clean:
                continue
            pat_rx = re.compile(rf"\b{re.escape(pat_clean)}\b")
            if pat_rx.search(clean_spaces) or pat_rx.search(clean_key_spaces):
                return k

    return fallback


def resolve_ergast_circuit_id(user_input: Optional[str], root_dir: Optional[Path] = None) -> str:
    """
    Resolves any circuit identifier (canonical key, nickname, country, or Ergast ID)
    into the Jolpica/Ergast API circuitId string.

    Falls back to the normalized input string when the venue is a historic circuit
    not present in tracks.json (e.g. 'nurburgring', 'hockenheimring', 'brands_hatch').
    """
    if user_input is None:
        return ""
    cleaned = str(user_input).strip().lower().replace("-", "_").replace(" ", "_")
    if not cleaned:
        return ""

    tracks_cfg = load_tracks_config(root_dir)
    canonical = resolve_circuit_key(cleaned, root_dir=root_dir)
    if canonical and canonical in tracks_cfg:
        ergast_id = tracks_cfg[canonical].get("ergast_circuit_id")
        if ergast_id:
            return str(ergast_id).strip().lower()

    # Check if user_input directly matches an ergast_circuit_id in tracks.json
    for info in tracks_cfg.values():
        ergast_id = str(info.get("ergast_circuit_id", "")).strip().lower()
        if ergast_id and cleaned == ergast_id:
            return ergast_id

    return cleaned
