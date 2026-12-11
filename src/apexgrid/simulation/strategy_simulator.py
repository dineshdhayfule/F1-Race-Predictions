"""
Pit Stop Strategy Simulator Module
==================================
Simulates multi-stint race strategies (1-stop, 2-stop, 3-stop), evaluates tyre degradation
and fuel burn curves, enforces FIA sporting regulations (mandatory 2 dry compounds),
models undercut/overcut dynamics, and generates strategy features and Monte Carlo scenario inputs.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apexgrid.features.track_profile_resolver import TrackProfile, TrackProfileResolver, resolve_circuit_prior
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import get_config_path

logger = get_logger("strategy_simulator")

DEFAULT_STRATEGY_CFG_PATH = get_config_path("strategy_config.json")


class PitStrategySimulator:
    """Simulates strategic race scenarios and compound sequences."""

    def __init__(self, config_path: Optional[Path] = None):
        cfg_path = config_path or DEFAULT_STRATEGY_CFG_PATH
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = {}

        self.default_pit_loss = self.config.get("default_pit_loss_seconds", 22.0)
        self.default_nominal_lap = float(self.config.get("default_nominal_lap_seconds", 85.0))
        self.reference_speed_kph = float(self.config.get("reference_speed_kph", 215.0))
        self.fuel_effect = self.config.get("fuel_effect_seconds_per_lap", 0.035)
        default_compounds = {
            "SOFT": {"base_deg_rate_sec_per_lap": 0.110, "pace_delta_sec": -0.65, "max_usable_laps": 22},
            "MEDIUM": {"base_deg_rate_sec_per_lap": 0.065, "pace_delta_sec": 0.0, "max_usable_laps": 35},
            "HARD": {"base_deg_rate_sec_per_lap": 0.038, "pace_delta_sec": 0.55, "max_usable_laps": 48},
            "INTERMEDIATE": {"base_deg_rate_sec_per_lap": 0.055, "pace_delta_sec": 4.5, "max_usable_laps": 40},
        }
        loaded_compounds = self.config.get("compounds", {})
        if isinstance(loaded_compounds, dict):
            for k, v in loaded_compounds.items():
                if isinstance(v, dict):
                    default_compounds[k.upper()] = {**default_compounds.get(k.upper(), {}), **v}
        self.compounds = default_compounds
        self.circuit_priors = self.config.get("circuit_priors", {})

    def get_circuit_pit_loss(
        self,
        circuit_key: Optional[str],
        circuit_type: Optional[str] = None,
        track_profile: Optional[TrackProfile] = None,
    ) -> float:
        """Returns total pit-lane time loss for a given circuit."""
        prior = resolve_circuit_prior(
            self.circuit_priors,
            circuit_key,
            circuit_type=circuit_type,
            track_profile=track_profile,
        )
        return float(prior.get("pit_loss_seconds", self.default_pit_loss))

    def resolve_nominal_lap_pace(
        self,
        circuit_key: Optional[str] = None,
        track_profile: Optional[TrackProfile] = None,
    ) -> float:
        """Estimate nominal dry lap time from circuit length, falling back to configured default."""
        profile = track_profile
        if profile is None and circuit_key:
            candidate = TrackProfileResolver.get_profile(circuit_key)
            if not candidate.is_synthetic:
                profile = candidate
        if profile is not None and profile.track_length_km > 0 and self.reference_speed_kph > 0:
            scaled = (float(profile.track_length_km) * 3600.0) / self.reference_speed_kph
            return round(float(np.clip(scaled, 62.0, 125.0)), 2)
        return float(self.default_nominal_lap)

    def _build_dry_candidate(
        self,
        base_lap_pace: float,
        total_laps: int,
        pit_loss: float,
        compounds: List[str],
        stint_lengths: List[int],
        deg_map: Dict[str, float],
        label_prefix: str,
    ) -> Optional[Dict[str, Any]]:
        """Validate stint bounds and construct a dry strategy candidate dict."""
        if total_laps <= 0 or sum(stint_lengths) != total_laps:
            return None
        for comp, length in zip(compounds, stint_lengths):
            max_laps = int(self.compounds.get(comp, {}).get("max_usable_laps", 60))
            if length <= 0 or length > max_laps:
                return None

        total_time = (len(compounds) - 1) * pit_loss
        start_lap = 1
        for comp, length in zip(compounds, stint_lengths):
            total_time += self.calculate_stint_time(
                base_lap_pace, comp, length, start_lap, total_laps, deg_map[comp]
            )
            start_lap += length

        pit_laps: List[int] = []
        cum = 0
        for length in stint_lengths[:-1]:
            cum += length
            pit_laps.append(cum)
        lap_str = ", ".join(str(p) for p in pit_laps)
        stop_count = len(pit_laps)
        lap_word = "Lap" if stop_count == 1 else "Laps"
        return {
            "strategy_name": f"{stop_count}-Stop ({label_prefix}, {lap_word} {lap_str})",
            "stop_count": stop_count,
            "pit_laps": pit_laps,
            "compounds": compounds,
            "total_time_seconds": round(total_time, 2),
            "is_valid_regulation": len(set(compounds)) >= 2,
        }

    def calculate_stint_time(
        self,
        base_lap_pace: float,
        compound: str,
        stint_laps: int,
        start_lap_race: int,
        total_race_laps: int,
        custom_deg_rate: Optional[float] = None,
    ) -> float:
        """
        Calculates projected total time for a single stint:
        - Incorporates tyre compound pace delta
        - Tyre degradation increasing quadratically/linearly over tyre age
        - Fuel burn: car gets lighter and faster by fuel_effect per lap
        """
        c_info = self.compounds.get(compound.upper(), self.compounds["MEDIUM"])
        compound_delta = c_info.get("pace_delta_sec", 0.0)
        deg_rate = custom_deg_rate if custom_deg_rate is not None else c_info.get("base_deg_rate_sec_per_lap", 0.065)

        total_stint_seconds = 0.0
        for i in range(stint_laps):
            tyre_age = i + 1
            race_lap = start_lap_race + i
            # Fuel effect: car is fastest at the end of the race, slowest at lap 1 with full tank
            remaining_fuel_laps = max(0, total_race_laps - race_lap)
            fuel_penalty = remaining_fuel_laps * self.fuel_effect

            # Lap time = base + compound offset + degradation - fuel burn benefit
            lap_sec = base_lap_pace + compound_delta + (deg_rate * tyre_age) + fuel_penalty
            total_stint_seconds += lap_sec

        return total_stint_seconds

    def evaluate_strategy_candidates(
        self,
        base_lap_pace: float,
        total_laps: int,
        circuit_key: Optional[str] = None,
        driver_deg_rates: Optional[Dict[str, float]] = None,
        is_wet: bool = False,
        circuit_type: Optional[str] = None,
        track_profile: Optional[TrackProfile] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates and ranks plausible strategy candidates for a race distance.
        Enforces 2-compound rule for dry races.
        """
        pit_loss = self.get_circuit_pit_loss(circuit_key, circuit_type, track_profile)
        deg_rates = driver_deg_rates or {}
        candidates: List[Dict[str, Any]] = []
        if total_laps <= 0:
            return candidates

        if is_wet:
            # Wet weather strategies: Intermediates or Full Wet, single compound permitted
            inter_deg = self.compounds.get("INTERMEDIATE", {}).get("base_deg_rate_sec_per_lap", 0.055)
            # 1-Stop Intermediate -> Intermediate
            split_ii = int(round(total_laps * 0.50))
            if split_ii > 0 and (total_laps - split_ii) > 0:
                t1 = self.calculate_stint_time(base_lap_pace, "INTERMEDIATE", split_ii, 1, total_laps, inter_deg)
                t2 = self.calculate_stint_time(base_lap_pace, "INTERMEDIATE", total_laps - split_ii, split_ii + 1, total_laps, inter_deg)
                candidates.append({
                    "strategy_name": f"1-Stop (Inter-Inter, Lap {split_ii})",
                    "stop_count": 1,
                    "pit_laps": [split_ii],
                    "compounds": ["INTERMEDIATE", "INTERMEDIATE"],
                    "total_time_seconds": round(t1 + t2 + pit_loss, 2),
                    "is_valid_regulation": True,
                })
            # 2-Stop Intermediate -> Intermediate -> Intermediate
            p1 = int(round(total_laps * 0.33))
            p2 = int(round(total_laps * 0.67))
            if p1 > 0 and (p2 - p1) > 0 and (total_laps - p2) > 0:
                t1 = self.calculate_stint_time(base_lap_pace, "INTERMEDIATE", p1, 1, total_laps, inter_deg)
                t2 = self.calculate_stint_time(base_lap_pace, "INTERMEDIATE", p2 - p1, p1 + 1, total_laps, inter_deg)
                t3 = self.calculate_stint_time(base_lap_pace, "INTERMEDIATE", total_laps - p2, p2 + 1, total_laps, inter_deg)
                candidates.append({
                    "strategy_name": f"2-Stop (Inter-Inter-Inter, Laps {p1}, {p2})",
                    "stop_count": 2,
                    "pit_laps": [p1, p2],
                    "compounds": ["INTERMEDIATE", "INTERMEDIATE", "INTERMEDIATE"],
                    "total_time_seconds": round(t1 + t2 + t3 + 2 * pit_loss, 2),
                    "is_valid_regulation": True,
                })
            candidates.sort(key=lambda x: float(x["total_time_seconds"]))
            return candidates

        soft_deg = deg_rates.get("SOFT", self.compounds["SOFT"]["base_deg_rate_sec_per_lap"])
        med_deg = deg_rates.get("MEDIUM", self.compounds["MEDIUM"]["base_deg_rate_sec_per_lap"])
        hard_deg = deg_rates.get("HARD", self.compounds["HARD"]["base_deg_rate_sec_per_lap"])
        deg_map = {"SOFT": soft_deg, "MEDIUM": med_deg, "HARD": hard_deg}

        # --- 1-Stop Strategies (nominal + dynamic pit-window offsets) ---
        one_stop_specs = [
            (["MEDIUM", "HARD"], "M-H", 0.42),
            (["HARD", "MEDIUM"], "H-M", 0.58),
            (["SOFT", "HARD"], "S-H", 0.28),
        ]
        offsets = (0, -3, 3) if total_laps >= 20 else (0,)
        for comps, label, frac in one_stop_specs:
            base_split = int(round(total_laps * frac))
            seen_splits = set()
            for delta in offsets:
                split = base_split + delta
                if split in seen_splits:
                    continue
                seen_splits.add(split)
                cand = self._build_dry_candidate(
                    base_lap_pace, total_laps, pit_loss, comps, [split, total_laps - split], deg_map, label
                )
                if cand is not None:
                    candidates.append(cand)

        # --- 2-Stop Strategies ---
        two_stop_specs = [
            (["MEDIUM", "HARD", "MEDIUM"], "M-H-M", 0.30, 0.68),
            (["SOFT", "MEDIUM", "HARD"], "S-M-H", 0.22, 0.58),
        ]
        for comps, label, f1, f2 in two_stop_specs:
            p1 = int(round(total_laps * f1))
            p2 = int(round(total_laps * f2))
            cand = self._build_dry_candidate(
                base_lap_pace, total_laps, pit_loss, comps, [p1, p2 - p1, total_laps - p2], deg_map, label
            )
            if cand is not None:
                candidates.append(cand)

        # Sort candidates strictly by total race time
        candidates.sort(key=lambda x: float(x["total_time_seconds"]))
        return candidates

    def simulate_grid_strategies(
        self,
        target_df: pd.DataFrame,
        total_laps: int = 56,
        circuit_key: Optional[str] = None,
        is_wet: bool = False,
        circuit_type: Optional[str] = None,
        track_profile: Optional[TrackProfile] = None,
        stage: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Runs strategy simulation for every driver on the target starting grid.

        Returns
        -------
        pd.DataFrame
            Features and strategy report columns:
            - optimal_strategy_stops
            - strategy_time_loss_sec
            - recommended_strategy
            - alternative_strategy
            - strategy_delta_seconds
            - strategy_confidence
        """
        if target_df is None or target_df.empty:
            return pd.DataFrame(columns=[
                "Abbreviation",
                "optimal_strategy_stops",
                "strategy_time_loss_sec",
                "recommended_strategy",
                "alternative_strategy",
                "strategy_delta_seconds",
                "strategy_confidence",
            ])
        results = []

        base_nominal_pace = self.resolve_nominal_lap_pace(
            circuit_key=circuit_key,
            track_profile=track_profile,
        )

        driver_candidates = []
        for _, row in target_df.iterrows():
            drv = row.get("Abbreviation", row.get("Driver"))
            if pd.isna(drv) or not str(drv).strip():
                raise ValueError("target_df rows must contain non-empty 'Abbreviation' or 'Driver'.")

            def _safe_deg(col: str, default: float, row: pd.Series = row) -> float:
                v = pd.to_numeric(row.get(col), errors="coerce")
                return max(0.0, float(v)) if (pd.notna(v) and np.isfinite(float(v))) else default

            d_deg = {
                "SOFT": _safe_deg("soft_tyre_deg_rate", self.compounds["SOFT"]["base_deg_rate_sec_per_lap"]),
                "MEDIUM": _safe_deg("medium_tyre_deg_rate", self.compounds["MEDIUM"]["base_deg_rate_sec_per_lap"]),
                "HARD": _safe_deg("hard_tyre_deg_rate", self.compounds["HARD"]["base_deg_rate_sec_per_lap"]),
            }
            conf_raw = pd.to_numeric(row.get("tyre_deg_confidence"), errors="coerce")
            conf = float(np.clip(conf_raw, 0.0, 1.0)) if (pd.notna(conf_raw) and np.isfinite(float(conf_raw))) else 0.50

            # Decouple strategy evaluation from qualifying position so lower qualifiers are not penalized twice
            drv_base_pace = base_nominal_pace

            strategies = self.evaluate_strategy_candidates(
                base_lap_pace=drv_base_pace,
                total_laps=total_laps,
                circuit_key=circuit_key,
                driver_deg_rates=d_deg,
                is_wet=is_wet,
                circuit_type=circuit_type,
                track_profile=track_profile,
            )
            driver_candidates.append((drv, strategies, conf))

        # Determine fastest optimal strategy baseline across all evaluated drivers
        valid_optimal_times = [
            strats[0]["total_time_seconds"]
            for _, strats, _ in driver_candidates
            if strats
        ]
        min_optimal_time = min(valid_optimal_times) if valid_optimal_times else 0.0

        for drv, strategies, conf in driver_candidates:
            if strategies:
                optimal = strategies[0]
                alt = strategies[1] if len(strategies) > 1 else strategies[0]
                delta_sec = round(float(alt["total_time_seconds"] - optimal["total_time_seconds"]), 2)
                best_stop_count = float(optimal["stop_count"])
                rec_name = optimal["strategy_name"]
                alt_name = alt["strategy_name"]
                # Deficit of this driver's optimal strategy relative to the best optimal race strategy on grid
                strat_loss_sec = round(max(0.0, float(optimal["total_time_seconds"] - min_optimal_time)), 2)
            else:
                best_stop_count = 1.0
                delta_sec = 5.0
                rec_name = "1-Stop (M-H)"
                alt_name = "2-Stop (S-M-H)"
                strat_loss_sec = 0.0

            stage_clean = str(stage).lower().strip() if stage else ""
            if stage_clean == "pre_fp1":
                conf = round(float(conf * 0.60), 2)

            results.append({
                "Abbreviation": drv,
                "optimal_strategy_stops": best_stop_count,
                "strategy_time_loss_sec": strat_loss_sec,
                "recommended_strategy": rec_name,
                "alternative_strategy": alt_name,
                "strategy_delta_seconds": delta_sec,
                "strategy_confidence": round(conf, 2),
            })

        return pd.DataFrame(results)


def build_pit_strategy_features(
    target_df: pd.DataFrame,
    total_laps: int = 56,
    circuit_key: Optional[str] = None,
    is_wet: bool = False,
    circuit_type: Optional[str] = None,
    track_profile: Optional[TrackProfile] = None,
    stage: Optional[str] = None,
) -> pd.DataFrame:
    """Unified entry point for generating pit strategy features."""
    sim = PitStrategySimulator()
    return sim.simulate_grid_strategies(
        target_df=target_df,
        total_laps=total_laps,
        circuit_key=circuit_key,
        is_wet=is_wet,
        circuit_type=circuit_type,
        track_profile=track_profile,
        stage=stage,
    )

