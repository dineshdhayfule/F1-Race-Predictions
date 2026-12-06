"""
Timing utilities for F1 lap time conversions and formatting.
"""

import re

import numpy as np
import pandas as pd

MIN_F1_LAP_SECONDS = 40.0
MAX_F1_LAP_SECONDS = 300.0


def timedelta_to_seconds(val, min_seconds: float = MIN_F1_LAP_SECONDS, max_seconds: float = MAX_F1_LAP_SECONDS):
    """
    Convert a lap time representation (timedelta, string, or number) to float seconds.
    Returns np.nan if invalid, empty, or negative.
    """
    if pd.isna(val) or val is None:
        return np.nan

    if isinstance(val, (int, float, np.integer, np.floating)):
        val_float = float(val)
        return val_float if min_seconds <= val_float <= max_seconds else np.nan

    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "nat", "dnf", "dns", "dq"}:
        return np.nan

    # Try pd.to_timedelta first (handles '0 days 00:01:35.123')
    try:
        td = pd.to_timedelta(s)
        secs = td.total_seconds()
        if min_seconds <= secs <= max_seconds:
            return secs
    except Exception:
        pass

    # Regex parse MM:SS.mmm or HH:MM:SS.mmm
    match = re.search(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", s)
    if match:
        h, m, sec = match.groups()
        total = (int(h) if h else 0) * 3600 + int(m) * 60 + float(sec)
        return total if min_seconds <= total <= max_seconds else np.nan

    try:
        f = float(s)
        return f if min_seconds <= f <= max_seconds else np.nan
    except Exception:
        return np.nan


def seconds_to_laptime(seconds, default="No Time"):
    """
    Convert float seconds into F1 standard M:SS.mmm string format.
    """
    if seconds is None or pd.isna(seconds):
        return default
    try:
        total_seconds = float(seconds)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(total_seconds) or total_seconds <= 0:
        return default

    total_milliseconds = int(round(total_seconds * 1000))
    minutes, milliseconds = divmod(total_milliseconds, 60_000)
    whole_seconds, fractional_milliseconds = divmod(milliseconds, 1000)
    return f"{minutes}:{whole_seconds:02d}.{fractional_milliseconds:03d}"

