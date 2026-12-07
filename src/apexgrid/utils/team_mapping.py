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
from typing import Optional

import pandas as pd


def normalize_team_name(name):
    """
    Map various team string representations to canonical team name.
    Supports dynamic unseen constructors without requiring manual TEAM_ALIASES edits.
    """
    if name is None or pd.isna(name) or not str(name).strip() or str(name).strip().lower() in {"nan", "none", ""}:
        return "Unknown"
    raw = str(name).strip()
    cleaned = re.sub(r"\s+", " ", raw.upper())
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
    for val in df[team_col].dropna().unique():
        raw = str(val).strip()
        if not raw or raw.lower() in {"nan", "none", "null", "unknown"}:
            continue
        key = re.sub(r"\s+", " ", raw.upper())
        if key not in TEAM_ALIASES:
            TEAM_ALIASES[key] = normalize_team_name(raw)
            added += 1
    return added
