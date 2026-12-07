"""
Weather-Aware Feature Engineering Module
=========================================
Extracts ambient temperature, track temperature, humidity, wind, and rain probability
from FastF1 session weather streams or forecast configurations.
Enforces strict stage-aware cutoffs and provides climate prior fallbacks.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apexgrid.utils.circuit_mapping import resolve_circuit_key
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import get_config_path, resolve_config_file

logger = get_logger("weather_features")

DEFAULT_STRATEGY_CFG_PATH = get_config_path("strategy_config.json")


def extract_session_weather_metrics(weather_df: Optional[pd.DataFrame]) -> Dict[str, float]:
    """
    Computes summary weather metrics from a FastF1 weather DataFrame.
    Columns typically: ['AirTemp', 'TrackTemp', 'Humidity', 'Pressure', 'WindSpeed', 'Rainfall']
    """
    if weather_df is None or weather_df.empty:
        return {}

    w = weather_df.copy()
    res = {}

    for src_col, dst_key in [
        ("AirTemp", "air_temperature"),
        ("TrackTemp", "track_temperature"),
        ("Humidity", "humidity"),
        ("WindSpeed", "wind_speed"),
    ]:
        if src_col in w.columns:
            valid_vals = pd.to_numeric(w[src_col], errors="coerce").dropna()
            if not valid_vals.empty:
                res[dst_key] = float(valid_vals.mean())
    if "Rainfall" in w.columns:
        def _parse_rainfall(val: Any) -> float:
            if pd.isna(val):
                return 0.0
            if isinstance(val, (bool, np.bool_)):
                return 1.0 if val else 0.0
            if isinstance(val, str):
                s = val.strip().lower()
                if s in {"true", "yes", "y", "1", "wet", "rain"}:
                    return 1.0
                if s in {"false", "no", "n", "0", "dry", ""}:
                    return 0.0
            num = pd.to_numeric(val, errors="coerce")
            return float(num) if pd.notna(num) else 0.0

        rain_series = w["Rainfall"].map(_parse_rainfall)
        # Proportion of session time with detected rainfall
        res["rain_fraction"] = float((rain_series > 0).mean())
        res["rain_detected"] = 1.0 if (rain_series > 0).any() else 0.0

    return res


class WeatherModel:
    """Manages weather features and forecast scenarios."""

    def __init__(self, config_path: Optional[Path] = None, root_dir: Optional[Path] = None):
        self.root_dir = Path(root_dir) if root_dir is not None else None
        cfg_path = config_path or (
            resolve_config_file("strategy_config.json", self.root_dir)
            if self.root_dir is not None
            else DEFAULT_STRATEGY_CFG_PATH
        )
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = {}

        self.wet_cfg = self.config.get("wet_weather", {})
        self.driver_wet_bonuses: Dict[str, float] = dict(
            self.wet_cfg.get("driver_wet_skill_bonuses", {})
        )

    @staticmethod
    def compute_driver_wet_bonuses(
        races_df: Optional[pd.DataFrame],
        shrinkage_k: float = 3.0,
    ) -> Dict[str, float]:
        """
        Computes empirical wet-weather pace bonuses from historical race results.
        Negative values represent faster/better wet performance (positions gained vs. dry).
        """
        if races_df is None or races_df.empty or "Abbreviation" not in races_df.columns:
            return {}

        df = races_df.copy()
        wet_col = next(
            (c for c in ("rain_detected", "IsWet", "wet_conditions_indicator", "rain_fraction", "Rainfall") if c in df.columns),
            None,
        )
        pos_col = next((c for c in ("Position", "FinishPosition", "ClassifiedPosition") if c in df.columns), None)
        grid_col = next((c for c in ("GridPosition", "ActualStartingGrid", "QualifyingPosition") if c in df.columns), None)
        if not wet_col or not pos_col or not grid_col:
            return {}

        df["_pos"] = pd.to_numeric(df[pos_col], errors="coerce")
        df["_grid"] = pd.to_numeric(df[grid_col], errors="coerce")
        df["_wet"] = pd.to_numeric(df[wet_col], errors="coerce").fillna(0.0) > 0.25
        df = df.dropna(subset=["_pos", "_grid"]).copy()
        if df.empty or not df["_wet"].any():
            return {}

        df["_delta"] = df["_pos"] - df["_grid"]
        bonuses: Dict[str, float] = {}
        for abbr, grp in df.groupby(df["Abbreviation"].astype(str).str.strip().str.upper()):
            wet_grp = grp[grp["_wet"]]
            if wet_grp.empty:
                continue
            dry_grp = grp[~grp["_wet"]]
            wet_mean = float(wet_grp["_delta"].mean())
            baseline = float(dry_grp["_delta"].mean()) if not dry_grp.empty else 0.0
            n_wet = float(len(wet_grp))
            shrunk = (wet_mean - baseline) * 0.15 * (n_wet / (n_wet + shrinkage_k))
            bonuses[abbr] = round(float(np.clip(shrunk, -0.80, 0.40)), 3)
        return bonuses

    def get_circuit_climate_default(self, circuit_key: Optional[str] = None) -> Dict[str, float]:
        """Provides default seasonal climate metrics for a circuit if live weather is unobserved."""
        # Empirically typical temperatures (Air / Track) and rain probabilities by venue
        climate_map = {
            "bahrain": {"air_temp": 28.0, "track_temp": 34.0, "humidity": 45.0, "wind_speed": 3.5, "rain_prob": 0.01},
            "jeddah": {"air_temp": 29.0, "track_temp": 35.0, "humidity": 55.0, "wind_speed": 4.0, "rain_prob": 0.02},
            "melbourne": {"air_temp": 20.0, "track_temp": 31.0, "humidity": 60.0, "wind_speed": 4.5, "rain_prob": 0.20},
            "australia": {"air_temp": 20.0, "track_temp": 31.0, "humidity": 60.0, "wind_speed": 4.5, "rain_prob": 0.20},
            "suzuka": {"air_temp": 19.0, "track_temp": 27.0, "humidity": 65.0, "wind_speed": 3.0, "rain_prob": 0.35},
            "japan": {"air_temp": 19.0, "track_temp": 27.0, "humidity": 65.0, "wind_speed": 3.0, "rain_prob": 0.35},
            "shanghai": {"air_temp": 21.0, "track_temp": 30.0, "humidity": 65.0, "wind_speed": 3.2, "rain_prob": 0.30},
            "china": {"air_temp": 21.0, "track_temp": 30.0, "humidity": 65.0, "wind_speed": 3.2, "rain_prob": 0.30},
            "miami": {"air_temp": 29.0, "track_temp": 46.0, "humidity": 62.0, "wind_speed": 3.8, "rain_prob": 0.25},
            "monaco": {"air_temp": 22.0, "track_temp": 38.0, "humidity": 58.0, "wind_speed": 2.5, "rain_prob": 0.20},
            "montreal": {"air_temp": 22.0, "track_temp": 36.0, "humidity": 55.0, "wind_speed": 3.5, "rain_prob": 0.35},
            "canada": {"air_temp": 22.0, "track_temp": 36.0, "humidity": 55.0, "wind_speed": 3.5, "rain_prob": 0.35},
            "barcelona": {"air_temp": 26.0, "track_temp": 42.0, "humidity": 50.0, "wind_speed": 2.8, "rain_prob": 0.10},
            "austria": {"air_temp": 22.0, "track_temp": 34.0, "humidity": 55.0, "wind_speed": 3.0, "rain_prob": 0.30},
            "silverstone": {"air_temp": 20.0, "track_temp": 32.0, "humidity": 70.0, "wind_speed": 5.0, "rain_prob": 0.40},
            "hungary": {"air_temp": 30.0, "track_temp": 48.0, "humidity": 45.0, "wind_speed": 2.5, "rain_prob": 0.15},
            "spa": {"air_temp": 18.0, "track_temp": 26.0, "humidity": 75.0, "wind_speed": 3.0, "rain_prob": 0.50},
            "zandvoort": {"air_temp": 19.0, "track_temp": 28.0, "humidity": 75.0, "wind_speed": 6.0, "rain_prob": 0.35},
            "monza": {"air_temp": 28.0, "track_temp": 44.0, "humidity": 48.0, "wind_speed": 2.2, "rain_prob": 0.15},
            "madrid": {"air_temp": 27.0, "track_temp": 41.0, "humidity": 45.0, "wind_speed": 2.8, "rain_prob": 0.10},
            "baku": {"air_temp": 24.0, "track_temp": 36.0, "humidity": 55.0, "wind_speed": 6.5, "rain_prob": 0.05},
            "singapore": {"air_temp": 30.0, "track_temp": 36.0, "humidity": 80.0, "wind_speed": 2.0, "rain_prob": 0.40},
            "austin": {"air_temp": 26.0, "track_temp": 40.0, "humidity": 52.0, "wind_speed": 3.0, "rain_prob": 0.15},
            "mexico": {"air_temp": 21.0, "track_temp": 42.0, "humidity": 45.0, "wind_speed": 2.5, "rain_prob": 0.15},
            "interlagos": {"air_temp": 23.0, "track_temp": 38.0, "humidity": 70.0, "wind_speed": 3.8, "rain_prob": 0.45},
            "sao_paulo": {"air_temp": 23.0, "track_temp": 38.0, "humidity": 70.0, "wind_speed": 3.8, "rain_prob": 0.45},
            "las_vegas": {"air_temp": 14.0, "track_temp": 17.0, "humidity": 35.0, "wind_speed": 3.0, "rain_prob": 0.05},
            "qatar": {"air_temp": 32.0, "track_temp": 38.0, "humidity": 60.0, "wind_speed": 4.5, "rain_prob": 0.01},
            "abu_dhabi": {"air_temp": 28.0, "track_temp": 33.0, "humidity": 60.0, "wind_speed": 3.0, "rain_prob": 0.01},
            "sepang": {"air_temp": 31.0, "track_temp": 45.0, "humidity": 82.0, "wind_speed": 2.5, "rain_prob": 0.55},
            "default": {"air_temp": 23.0, "track_temp": 35.0, "humidity": 60.0, "wind_speed": 3.5, "rain_prob": 0.20},
        }
        raw_key = str(circuit_key).lower().strip() if circuit_key else "default"
        canon_key = resolve_circuit_key(raw_key, root_dir=self.root_dir)
        for k in [canon_key, raw_key]:
            if k and k in climate_map:
                return climate_map[k]
        return climate_map["default"]

    def build_weather_features_for_stage(
        self,
        drivers: List[str],
        circuit_key: Optional[str] = None,
        observed_weather_list: Optional[List[pd.DataFrame]] = None,
        stage: str = "after_qualifying",
        season_races_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Builds driver-level weather features respecting prediction stage boundaries.
        At pre_fp1: Uses circuit climate priors.
        At after_fp1..after_qualifying: Uses observed weekend weather streams.
        """
        defaults = self.get_circuit_climate_default(circuit_key)

        air_temp = defaults["air_temp"]
        track_temp = defaults["track_temp"]
        humidity = defaults["humidity"]
        wind_speed = defaults["wind_speed"]
        rain_prob = defaults["rain_prob"]
        confidence = 0.30

        # If session weather dataframes are supplied from completed sessions:
        if observed_weather_list and str(stage or "").lower().strip() != "pre_fp1":
            valid_metrics = [extract_session_weather_metrics(w) for w in observed_weather_list if w is not None]
            valid_metrics = [m for m in valid_metrics if m]

            if valid_metrics:
                air_vals = [m["air_temperature"] for m in valid_metrics if "air_temperature" in m and np.isfinite(m["air_temperature"])]
                track_vals = [m["track_temperature"] for m in valid_metrics if "track_temperature" in m and np.isfinite(m["track_temperature"])]
                hum_vals = [m["humidity"] for m in valid_metrics if "humidity" in m and np.isfinite(m["humidity"])]
                wind_vals = [m["wind_speed"] for m in valid_metrics if "wind_speed" in m and np.isfinite(m["wind_speed"])]
                if air_vals:
                    air_temp = float(np.mean(air_vals))
                if track_vals:
                    track_temp = float(np.mean(track_vals))
                if hum_vals:
                    humidity = float(np.mean(hum_vals))
                if wind_vals:
                    wind_speed = float(np.mean(wind_vals))
                rain_fractions = [
                    m["rain_fraction"]
                    for m in valid_metrics
                    if "rain_fraction" in m and np.isfinite(m["rain_fraction"])
                ]
                if rain_fractions:
                    if all(rf == 0.0 for rf in rain_fractions):
                        rain_prob = min(rain_prob * 0.15, 0.05)
                    else:
                        rain_prob = float(np.clip(np.mean(rain_fractions) * 2.0, rain_prob * 0.5, 0.90))
                confidence = 0.85

        wet_indicator = 1.0 if rain_prob >= 0.50 else (0.5 if rain_prob >= 0.25 else 0.0)
        empirical_bonuses = self.compute_driver_wet_bonuses(season_races_df)

        rows = []
        for drv in drivers:
            drv_key = str(drv).strip().upper()
            wet_bonus = empirical_bonuses.get(drv_key, self.driver_wet_bonuses.get(drv_key, 0.0))
            rows.append({
                "Abbreviation": drv,
                "air_temperature": round(air_temp, 1),
                "track_temperature": round(track_temp, 1),
                "humidity": round(humidity, 1),
                "wind_speed": round(wind_speed, 1),
                "rain_probability": round(rain_prob, 2),
                "wet_conditions_indicator": wet_indicator,
                "weather_confidence": round(confidence, 2),
                "wet_skill_bonus": float(wet_bonus),
            })

        return pd.DataFrame(rows)


def build_weather_features(
    drivers: List[str],
    circuit_key: Optional[str] = None,
    session_weather_list: Optional[List[pd.DataFrame]] = None,
    stage: str = "after_qualifying",
    root_dir: Optional[Path] = None,
    season_races_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Unified entry point for weather feature extraction."""
    model = WeatherModel(root_dir=root_dir)
    return model.build_weather_features_for_stage(
        drivers=drivers,
        circuit_key=circuit_key,
        observed_weather_list=session_weather_list,
        stage=stage,
        season_races_df=season_races_df,
    )

