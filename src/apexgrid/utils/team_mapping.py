"""
Team and constructor normalization utilities.
Handles name variations, title sponsors, and rebrands across seasons.
"""

TEAM_ALIASES = {
    "RED BULL RACING": "Red Bull Racing",
    "RED BULL": "Red Bull Racing",
    "RBR": "Red Bull Racing",
    "FERRARI": "Ferrari",
    "SCUDERIA FERRARI": "Ferrari",
    "MCLAREN": "McLaren",
    "MERCEDES": "Mercedes",
    "MERCEDES-AMG": "Mercedes",
    "ASTON MARTIN": "Aston Martin",
    "ASTON MARTIN ARAMCO": "Aston Martin",
    "ALPINE": "Alpine",
    "ALPINE F1 TEAM": "Alpine",
    "HAAS": "Haas F1 Team",
    "HAAS F1 TEAM": "Haas F1 Team",
    "WILLIAMS": "Williams",
    "WILLIAMS RACING": "Williams",
    "RACING BULLS": "Racing Bulls",
    "RB": "Racing Bulls",
    "ALPHATAURI": "Racing Bulls",
    "SCUDERIA ALPHATAURI": "Racing Bulls",
    "TORO ROSSO": "Racing Bulls",
    "AUDI": "Audi",
    "SAUBER": "Audi",
    "KICK SAUBER": "Audi",
    "ALFA ROMEO": "Audi",
    "CADILLAC": "Cadillac",
}


import re
import threading
from typing import Dict, Optional

import pandas as pd

_TEAM_LOCK = threading.RLock()


def normalize_team_name(name, registry: Optional["TeamRegistry"] = None):
    """
    Map various team string representations to canonical team name.
    Supports dynamic unseen constructors without requiring manual TEAM_ALIASES edits.
    """
    if registry is not None:
        return registry.normalize(name)
    if name is None or pd.isna(name) or not str(name).strip() or str(name).strip().lower() in {"nan", "none", ""}:
        return "Unknown"
    raw = str(name).strip()
    cleaned = re.sub(r"\s+", " ", raw.upper())
    with _TEAM_LOCK:
        if cleaned in TEAM_ALIASES:
            return TEAM_ALIASES[cleaned]

        stripped = re.sub(r"\b(FORMULA\s*1|FORMULA\s*ONE|F1\s*TEAM|F1|SCUDERIA)\b", "", cleaned)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if stripped in TEAM_ALIASES:
            return TEAM_ALIASES[stripped]

    return raw


def register_teams_from_df(df: Optional[pd.DataFrame]) -> int:
    """Dynamically registers unseen constructor names from a session DataFrame."""
    if df is None or df.empty:
        return 0
    team_col = "TeamName" if "TeamName" in df.columns else ("Team" if "Team" in df.columns else None)
    if not team_col:
        return 0
    added = 0
    with _TEAM_LOCK:
        for val in df[team_col].dropna().unique():
            raw = str(val).strip()
            if not raw or raw.lower() in {"nan", "none", "null", "unknown"}:
                continue
            key = re.sub(r"\s+", " ", raw.upper())
            if key not in TEAM_ALIASES:
                TEAM_ALIASES[key] = normalize_team_name(raw)
                added += 1
    return added


class TeamRegistry:
    """Thread-safe, run-scoped constructor normalization overlay."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        with _TEAM_LOCK:
            self._aliases: Dict[str, str] = dict(TEAM_ALIASES)

    def normalize(self, name: object) -> str:
        if name is None or pd.isna(name) or not str(name).strip() or str(name).strip().lower() in {"nan", "none", ""}:
            return "Unknown"
        raw = str(name).strip()
        cleaned = re.sub(r"\s+", " ", raw.upper())
        with self._lock:
            if cleaned in self._aliases:
                return self._aliases[cleaned]
            stripped = re.sub(r"\b(FORMULA\s*1|FORMULA\s*ONE|F1\s*TEAM|F1|SCUDERIA)\b", "", cleaned)
            stripped = re.sub(r"\s+", " ", stripped).strip()
            if stripped in self._aliases:
                return self._aliases[stripped]
        return raw

    def register_from_df(self, df: Optional[pd.DataFrame]) -> int:
        if df is None or df.empty:
            return 0
        team_col = "TeamName" if "TeamName" in df.columns else ("Team" if "Team" in df.columns else None)
        if not team_col:
            return 0
        added = 0
        with self._lock:
            for val in df[team_col].dropna().unique():
                raw = str(val).strip()
                if not raw or raw.lower() in {"nan", "none", "null", "unknown"}:
                    continue
                key = re.sub(r"\s+", " ", raw.upper())
                if key not in self._aliases:
                    self._aliases[key] = self.normalize(raw)
                    added += 1
        return added
