"""
Driver normalization and identification mapping.
Maintains canonical 3-letter abbreviation, number, and full name mappings.
"""

import threading
from typing import Optional

import pandas as pd

_CATALOG_LOCK = threading.RLock()

# Active-era and historical driver catalog (numbers are active-era defaults and may collide across eras)
DRIVER_CATALOG = {
    "VER": {"full_name": "Max Verstappen", "number": 3, "default_team": "Red Bull Racing"},
    "HAM": {"full_name": "Lewis Hamilton", "number": 44, "default_team": "Ferrari"},
    "HAD": {"full_name": "Isack Hadjar", "number": 6, "default_team": "Red Bull Racing"},
    "ANT": {"full_name": "Kimi Antonelli", "number": 12, "default_team": "Mercedes"},
    "LEC": {"full_name": "Charles Leclerc", "number": 16, "default_team": "Ferrari"},
    "NOR": {"full_name": "Lando Norris", "number": 1, "default_team": "McLaren"},
    "PIA": {"full_name": "Oscar Piastri", "number": 81, "default_team": "McLaren"},
    "RUS": {"full_name": "George Russell", "number": 63, "default_team": "Mercedes"},
    "GAS": {"full_name": "Pierre Gasly", "number": 10, "default_team": "Alpine"},
    "BOR": {"full_name": "Gabriel Bortoleto", "number": 5, "default_team": "Audi"},
    "LAW": {"full_name": "Liam Lawson", "number": 30, "default_team": "Racing Bulls"},
    "ALO": {"full_name": "Fernando Alonso", "number": 14, "default_team": "Aston Martin"},
    "SAI": {"full_name": "Carlos Sainz", "number": 55, "default_team": "Williams"},
    "STR": {"full_name": "Lance Stroll", "number": 18, "default_team": "Aston Martin"},
    "COL": {"full_name": "Franco Colapinto", "number": 43, "default_team": "Alpine"},
    "LIN": {"full_name": "Arvid Lindblad", "number": 41, "default_team": "Racing Bulls"},
    "HUL": {"full_name": "Nico Hulkenberg", "number": 27, "default_team": "Audi"},
    "BEA": {"full_name": "Oliver Bearman", "number": 87, "default_team": "Haas F1 Team"},
    "OCO": {"full_name": "Esteban Ocon", "number": 31, "default_team": "Haas F1 Team"},
    "ALB": {"full_name": "Alexander Albon", "number": 23, "default_team": "Williams"},
    "BOT": {"full_name": "Valtteri Bottas", "number": 77, "default_team": "Cadillac"},
    "PER": {"full_name": "Sergio Perez", "number": 11, "default_team": "Cadillac"},
    "DOO": {"full_name": "Jack Doohan", "number": 7, "default_team": "Alpine"},
    "TSU": {"full_name": "Yuki Tsunoda", "number": 22, "default_team": "Racing Bulls"},
    "ZHO": {"full_name": "Guanyu Zhou", "number": 24, "default_team": "Kick Sauber"},
    "MAG": {"full_name": "Kevin Magnussen", "number": 20, "default_team": "Haas F1 Team"},
    "SAR": {"full_name": "Logan Sargeant", "number": 2, "default_team": "Williams"},
    "RIC": {"full_name": "Daniel Ricciardo", "number": 3, "default_team": "RB"},
    "VET": {"full_name": "Sebastian Vettel", "number": 5, "default_team": "Aston Martin"},
    "RAI": {"full_name": "Kimi Raikkonen", "number": 7, "default_team": "Alfa Romeo"},
    "GIO": {"full_name": "Antonio Giovinazzi", "number": 99, "default_team": "Alfa Romeo"},
    "MAZ": {"full_name": "Nikita Mazepin", "number": 9, "default_team": "Haas F1 Team"},
    "LAT": {"full_name": "Nicholas Latifi", "number": 6, "default_team": "Williams"},
    "MSC": {"full_name": "Mick Schumacher", "number": 47, "default_team": "Haas F1 Team"},
    "DEV": {"full_name": "Nyck de Vries", "number": 21, "default_team": "AlphaTauri"},
    "MAS": {"full_name": "Felipe Massa", "number": 19, "default_team": "Williams"},
    "ROS": {"full_name": "Nico Rosberg", "number": 6, "default_team": "Mercedes"},
    "BUT": {"full_name": "Jenson Button", "number": 22, "default_team": "McLaren"},
    "GRO": {"full_name": "Romain Grosjean", "number": 8, "default_team": "Haas F1 Team"},
    "KUB": {"full_name": "Robert Kubica", "number": 88, "default_team": "Alfa Romeo"},
    "KVY": {"full_name": "Daniil Kvyat", "number": 26, "default_team": "AlphaTauri"},
    "NAS": {"full_name": "Felipe Nasr", "number": 12, "default_team": "Sauber"},
    "PAL": {"full_name": "Jolyon Palmer", "number": 30, "default_team": "Renault"},
    "ERI": {"full_name": "Marcus Ericsson", "number": 9, "default_team": "Sauber"},
    "WEH": {"full_name": "Pascal Wehrlein", "number": 94, "default_team": "Sauber"},
    "GUT": {"full_name": "Esteban Gutierrez", "number": 21, "default_team": "Haas F1 Team"},
    "HAR": {"full_name": "Brendon Hartley", "number": 28, "default_team": "Toro Rosso"},
    "VAN": {"full_name": "Stoffel Vandoorne", "number": 2, "default_team": "McLaren"},
    "SIR": {"full_name": "Sergey Sirotkin", "number": 35, "default_team": "Williams"},
    "HIR": {"full_name": "Ryo Hirakawa", "number": 98, "default_team": "Haas F1 Team"},
}

FIA_COURSE_VEHICLES = {
    "SC1", "SC2", "SC3", "SC4", "SC5", "SC",
    "MC1", "MC2", "MC3", "MC4", "MC5", "MC",
    "FM1", "FM2", "FM3", "FM4", "FM5", "FM",
    "TC1", "TC2", "TC3", "TC4", "TC5", "TC",
}


def is_course_vehicle(item) -> bool:
    """
    Identifies whether an entry represents an FIA course/service vehicle
    (Safety Car, Medical Car, Fast Master / Test Car) rather than an entered F1 driver.
    """
    if isinstance(item, (str, bytes)):
        code = str(item).strip().upper()
        if code in FIA_COURSE_VEHICLES:
            return True
        if (code.startswith("SC") or code.startswith("MC") or code.startswith("FM") or code.startswith("TC")) and len(code) <= 4:
            if any(ch.isdigit() for ch in code):
                return True
        return False
    elif isinstance(item, (pd.Series, dict)):
        abbr = str(item.get("Abbreviation", "")).strip().upper()
        bcast = str(item.get("BroadcastName", "")).strip().upper()
        full = str(item.get("FullName", "")).strip().upper()
        team = item.get("TeamName") if "TeamName" in item else item.get("Team")
        num = item.get("DriverNumber")

        if is_course_vehicle(abbr):
            return True
        if any(kw in bcast for kw in ["SAFETY CAR", "MEDICAL CAR", "TEST CAR", "COURSE CAR"]):
            return True
        if any(kw in full for kw in ["SAFETY CAR", "MEDICAL CAR", "TEST CAR"]):
            return True
        if full == "NONE NONE" and (pd.isna(team) or str(team).strip().lower() in ["nan", "none", "", "null"]):
            return True
        if pd.isna(team) or str(team).strip().lower() in ["nan", "none", "", "null"]:
            if pd.notna(num):
                try:
                    if int(num) > 100:
                        return True
                except (ValueError, TypeError):
                    pass
            if is_course_vehicle(abbr):
                return True
        return False
    return False


def filter_competing_drivers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters DataFrame to retain only genuine competing Formula 1 drivers,
    filtering out FIA safety cars, medical cars, test cars, and non-driver course vehicles.
    If course vehicles were intercalated into official classification, re-aligns finishing Position
    to preserve contiguous finishing order for all valid competing drivers.
    """
    if df is None or df.empty:
        return df

    mask = ~df.apply(is_course_vehicle, axis=1)
    cleaned = df[mask].copy()

    # If non-driver rows were dropped and Position exists, re-index non-NaN positions in numeric order
    if len(cleaned) < len(df) and "Position" in cleaned.columns:
        pos_num = pd.to_numeric(cleaned["Position"], errors="coerce")
        has_pos = pos_num.notna()
        if has_pos.any():
            cleaned.loc[has_pos, "Position"] = pos_num[has_pos].rank(method="first").astype(int)

    return cleaned

# Alias resolution mapping: match exact codes and full names first, then unique surnames
EXACT_NAME_TO_CODE = {}
_surname_counts = {}
_surname_to_code = {}
for code, data in DRIVER_CATALOG.items():
    EXACT_NAME_TO_CODE[code.upper()] = code
    EXACT_NAME_TO_CODE[data["full_name"].upper()] = code
    parts = data["full_name"].upper().split()
    if len(parts) >= 2:
        surname = parts[-1]
        _surname_counts[surname] = _surname_counts.get(surname, 0) + 1
        _surname_to_code[surname] = code

SURNAME_TO_CODE = {
    surname: code
    for surname, code in _surname_to_code.items()
    if _surname_counts.get(surname, 0) == 1
}
NAME_TO_CODE = {**SURNAME_TO_CODE, **EXACT_NAME_TO_CODE}


def normalize_driver(df):
    """
    Ensures a DataFrame has a standard uppercase 'Abbreviation' column.
    Resolves from non-empty 'Abbreviation', 'Driver', 'FullName', 'BroadcastName', 'DriverId', 'driver', or 'code'.
    Treats empty strings, whitespace-only, and NaN abbreviations as missing values,
    falling back row-by-row to reliable available identifiers (FullName, DriverId, etc.).
    Preserves modern driver catalog codes and provides stable, collision-free identifiers
    for historical drivers without inventing arbitrary or conflicting 3-letter codes.
    """
    if df is None or df.empty:
        return df

    out = df.copy()
    candidates = ["Abbreviation", "Driver", "FullName", "BroadcastName", "DriverId", "driver", "code"]
    available_candidates = [c for c in candidates if c in out.columns]

    if not available_candidates:
        raise ValueError(f"No driver identifier column found in DataFrame. Available: {list(out.columns)}")

    resolved_abbr = pd.Series("", index=out.index, dtype=str)
    for cand in available_candidates:
        cand_vals = out[cand].fillna("").astype(str).str.strip()
        mask_empty = resolved_abbr.eq("") | resolved_abbr.str.upper().isin(["NAN", "NONE"])
        if mask_empty.any():
            valid_cand = cand_vals.ne("") & ~cand_vals.str.upper().isin(["NAN", "NONE"])
            fill_mask = mask_empty & valid_cand
            resolved_abbr.loc[fill_mask] = cand_vals.loc[fill_mask]

    def _map_identifier(val: str) -> str:
        if not val or val.upper() in ["NAN", "NONE"]:
            return ""
        text = str(val).strip().upper()
        with _CATALOG_LOCK:
            # Match exact code or full name first before single-token surname fallback
            if text in EXACT_NAME_TO_CODE:
                return EXACT_NAME_TO_CODE[text]
            if " " not in text and text in SURNAME_TO_CODE:
                return SURNAME_TO_CODE[text]
        # Otherwise keep the stable uppercase identifier without inventing conflicting codes
        return text

    out["Abbreviation"] = resolved_abbr.map(_map_identifier)
    out = filter_competing_drivers(out)
    return out


def register_drivers_from_df(df: Optional[pd.DataFrame]) -> int:
    """
    Dynamically registers unseen drivers from a FastF1/OpenF1 session or entry DataFrame
    into the runtime driver catalog and name lookup maps without requiring manual edits.
    """
    if df is None or df.empty:
        return 0

    added = 0
    abbr_col = "Abbreviation" if "Abbreviation" in df.columns else ("Driver" if "Driver" in df.columns else None)
    if not abbr_col:
        return 0

    name_col = "FullName" if "FullName" in df.columns else ("BroadcastName" if "BroadcastName" in df.columns else None)
    team_col = "TeamName" if "TeamName" in df.columns else ("Team" if "Team" in df.columns else None)
    num_col = "DriverNumber" if "DriverNumber" in df.columns else ("Number" if "Number" in df.columns else None)

    with _CATALOG_LOCK:
        for _, row in df.iterrows():
            raw_code = row.get(abbr_col)
            if pd.isna(raw_code):
                continue
            code = str(raw_code).strip().upper()
            if not code or code in {"NAN", "NONE", "NULL"} or is_course_vehicle(code):
                continue

            full_name = str(row.get(name_col, "")).strip() if name_col and pd.notna(row.get(name_col)) else ""
            team_name = str(row.get(team_col, "")).strip() if team_col and pd.notna(row.get(team_col)) else ""
            if team_name.lower() in {"nan", "none", "null", ""}:
                team_name = "Unknown"
            num_val = row.get(num_col) if num_col else None
            try:
                number = int(float(num_val)) if num_val is not None and pd.notna(num_val) else None
            except (ValueError, TypeError):
                number = None

            if code not in DRIVER_CATALOG:
                DRIVER_CATALOG[code] = {
                    "full_name": full_name or code,
                    "number": number,
                    "default_team": team_name,
                }
                added += 1
            elif team_name != "Unknown" and DRIVER_CATALOG[code].get("default_team") in {None, "", "Unknown"}:
                DRIVER_CATALOG[code]["default_team"] = team_name

            EXACT_NAME_TO_CODE.setdefault(code, code)
            NAME_TO_CODE.setdefault(code, code)
            if full_name and full_name.upper() not in {"NAN", "NONE", "NONE NONE"}:
                upper_full = full_name.upper()
                EXACT_NAME_TO_CODE.setdefault(upper_full, code)
                NAME_TO_CODE.setdefault(upper_full, code)
                parts = upper_full.split()
                if len(parts) >= 2:
                    surname = parts[-1]
                    if surname in SURNAME_TO_CODE and SURNAME_TO_CODE[surname] != code:
                        SURNAME_TO_CODE.pop(surname, None)

    return added


def normalize_driver_code(val: str, registry: Optional["DriverRegistry"] = None) -> str:
    """Normalizes a single driver name/abbreviation string to canonical 3-letter code."""
    if registry is not None:
        return registry.normalize_code(val)
    if pd.isna(val) or val is None:
        return ""
    text = str(val).strip().upper()
    with _CATALOG_LOCK:
        if text in EXACT_NAME_TO_CODE:
            return EXACT_NAME_TO_CODE[text]
        if " " not in text and text in SURNAME_TO_CODE:
            return SURNAME_TO_CODE[text]
    return text


def normalize_driver_series(series: pd.Series, registry: Optional["DriverRegistry"] = None) -> pd.Series:
    """Normalizes a pandas Series of driver identifiers to uppercase canonical 3-letter codes."""
    if registry is not None:
        return series.map(registry.normalize_code)
    return series.map(normalize_driver_code)


def resolve_driver_metadata(
    abbr: str,
    session_df: Optional[pd.DataFrame] = None,
    registry: Optional["DriverRegistry"] = None,
) -> dict:
    """
    Resolves driver metadata (full_name, number, default_team) dynamically from
    the provided session/season DataFrame first, falling back to DRIVER_CATALOG.
    """
    code = normalize_driver_code(abbr, registry=registry)
    if registry is not None:
        fallback = registry.get_metadata(code)
    else:
        with _CATALOG_LOCK:
            fallback = dict(DRIVER_CATALOG.get(code, {"full_name": code, "number": None, "default_team": "Unknown"}))
    if session_df is not None and not session_df.empty and "Abbreviation" in session_df.columns:
        match = session_df[session_df["Abbreviation"].astype(str).str.strip().str.upper() == code]
        if not match.empty:
            row = match.iloc[0]
            full_name = row.get("FullName")
            if full_name is None or pd.isna(full_name) or not str(full_name).strip():
                full_name = fallback.get("full_name", code)
            team_name = row.get("TeamName")
            if team_name is None or pd.isna(team_name) or not str(team_name).strip():
                team_name = fallback.get("default_team", "Unknown")
            number = row.get("DriverNumber")
            if number is None or pd.isna(number):
                number = fallback.get("number")
            return {
                "full_name": full_name,
                "number": number,
                "default_team": team_name,
            }
    return dict(fallback)


class DriverRegistry:
    """Thread-safe, run-scoped driver normalization and metadata overlay."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        with _CATALOG_LOCK:
            self._catalog: dict = {k: dict(v) for k, v in DRIVER_CATALOG.items()}
            self._exact: dict = dict(EXACT_NAME_TO_CODE)
            self._surname: dict = dict(SURNAME_TO_CODE)

    def normalize_code(self, val: object) -> str:
        if val is None or pd.isna(val):
            return ""
        text = str(val).strip().upper()
        with self._lock:
            if text in self._exact:
                return self._exact[text]
            if " " not in text and text in self._surname:
                return self._surname[text]
        return text

    def register_from_df(self, df: Optional[pd.DataFrame]) -> int:
        if df is None or df.empty:
            return 0
        abbr_col = "Abbreviation" if "Abbreviation" in df.columns else ("Driver" if "Driver" in df.columns else None)
        if not abbr_col:
            return 0
        name_col = "FullName" if "FullName" in df.columns else ("BroadcastName" if "BroadcastName" in df.columns else None)
        team_col = "TeamName" if "TeamName" in df.columns else ("Team" if "Team" in df.columns else None)
        num_col = "DriverNumber" if "DriverNumber" in df.columns else ("Number" if "Number" in df.columns else None)

        added = 0
        with self._lock:
            for _, row in df.iterrows():
                raw_code = row.get(abbr_col)
                if pd.isna(raw_code):
                    continue
                code = str(raw_code).strip().upper()
                if not code or code in {"NAN", "NONE", "NULL"} or is_course_vehicle(code):
                    continue
                full_name = str(row.get(name_col, "")).strip() if name_col and pd.notna(row.get(name_col)) else ""
                team_name = str(row.get(team_col, "")).strip() if team_col and pd.notna(row.get(team_col)) else ""
                if team_name.lower() in {"nan", "none", "null", ""}:
                    team_name = "Unknown"
                num_val = row.get(num_col) if num_col else None
                try:
                    number = int(float(num_val)) if num_val is not None and pd.notna(num_val) else None
                except (ValueError, TypeError):
                    number = None

                if code not in self._catalog:
                    self._catalog[code] = {
                        "full_name": full_name or code,
                        "number": number,
                        "default_team": team_name,
                    }
                    added += 1
                elif team_name != "Unknown" and self._catalog[code].get("default_team") in {None, "", "Unknown"}:
                    self._catalog[code]["default_team"] = team_name

                self._exact.setdefault(code, code)
                if full_name and full_name.upper() not in {"NAN", "NONE", "NONE NONE"}:
                    upper_full = full_name.upper()
                    self._exact.setdefault(upper_full, code)
                    parts = upper_full.split()
                    if len(parts) >= 2:
                        surname = parts[-1]
                        if surname in self._surname and self._surname[surname] != code:
                            self._surname.pop(surname, None)
        return added

    def get_metadata(self, code: str) -> dict:
        norm = self.normalize_code(code)
        with self._lock:
            return dict(self._catalog.get(norm, {"full_name": norm, "number": None, "default_team": "Unknown"}))

