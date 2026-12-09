"""
Race Control Probability and Incident Simulation Module
=======================================================
Models circuit-specific Safety Car (SC), Virtual Safety Car (VSC), and Red Flag probabilities.
Simulates field compression, cheap pit stop opportunities, and red-flag restarts inside Monte Carlo iterations
without double-counting baseline DNF hazard rates.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from apexgrid.features.track_profile_resolver import (
    TrackProfile,
    TrackProfileResolver,
    resolve_circuit_prior,
)
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import get_config_path

logger = get_logger("race_control")

DEFAULT_STRATEGY_CFG_PATH = get_config_path("strategy_config.json")


class RaceControlModel:
    """Estimates and simulates Safety Car, VSC, and Red Flag disruptions."""

    def __init__(self, config_path: Optional[Path] = None, sc_gain_scale: float = 0.15):
        cfg_path = config_path or DEFAULT_STRATEGY_CFG_PATH
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = {}

        self.circuit_priors = self.config.get("circuit_priors", {})
        self.sc_gain_scale = float(sc_gain_scale)

    def get_circuit_event_probabilities(
        self,
        circuit_key: Optional[str] = None,
        is_wet: bool = False,
        circuit_type: Optional[str] = None,
        track_profile: Optional[TrackProfile] = None,
    ) -> Dict[str, float]:
        """
        Retrieves smoothed empirical probabilities for SC, VSC, and Red Flag.
        Applies wet-weather hazard multipliers when track is wet.
        """
        info = resolve_circuit_prior(
            self.circuit_priors,
            circuit_key,
            circuit_type=circuit_type,
            track_profile=track_profile,
        )
        resolved_profile = track_profile or (
            TrackProfileResolver.get_profile(circuit_key) if circuit_key else None
        )
        ck = resolved_profile.track_key if resolved_profile is not None else "default"

        p_sc = float(info.get("sc_probability", 0.50))
        p_vsc = float(info.get("vsc_probability", 0.40))
        p_rf = float(info.get("red_flag_probability", 0.15))

        if is_wet:
            wet_mult = float(self.config.get("wet_weather", {}).get("sc_probability_wet_multiplier", 1.40))
            p_sc = min(0.95, p_sc * wet_mult)

        return {
            "p_safety_car": round(p_sc, 3),
            "p_vsc": round(p_vsc, 3),
            "p_red_flag": round(p_rf, 3),
            "circuit_key": ck,  # type: ignore[dict-item]
        }

    get_circuit_probabilities = get_circuit_event_probabilities

    def simulate_race_control_disruptions(
        self,
        base_scores: np.ndarray,
        p_sc: float,
        p_vsc: float,
        p_red_flag: float,
        rng: np.random.Generator,
        incident_shock_scale: float = 1.2,
        sc_gain_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, bool]]:
        """
        Simulates race control interventions for a single Monte Carlo run.
        Applies:
        - Field compression: Safety Car bunches the pack, shrinking pace deltas by ~25%
        - Opportunistic pit stops: random mid-field cars gain ~1.5 to 2.5 positions from pit stop timing
        - Red Flag restart: high volatility shuffle
        """
        scores = base_scores.copy()
        n = len(scores)

        has_sc = bool(rng.random() < p_sc)
        has_vsc = (not has_sc) and bool(rng.random() < p_vsc)
        has_rf = bool(rng.random() < p_red_flag)

        events_occurred = {
            "safety_car": has_sc,
            "vsc": has_vsc,
            "red_flag": has_rf,
        }

        def _rand_int(low: int, high: int) -> int:
            if hasattr(rng, "integers"):
                return int(rng.integers(low, high))
            return int(rng.randint(low, high))  # type: ignore[attr-defined]

        gain_scale = self.sc_gain_scale if sc_gain_scale is None else float(sc_gain_scale)
        if has_sc:
            # Field compression: shrink distance between cars towards mean
            mean_score = np.mean(scores)
            compression_factor = 0.75  # 25% gap reduction
            scores = mean_score + compression_factor * (scores - mean_score)

            # Opportunistic "cheap pit stop" under SC:
            # 2 to 4 random runners happen to pit at optimal SC moment, gaining 1.5 to 3.0 seconds
            n_lucky = _rand_int(2, 5)
            lucky_indices = rng.choice(n, size=min(n_lucky, n), replace=False)
            scores[lucky_indices] -= rng.uniform(1.5, 3.0, size=len(lucky_indices)) * gain_scale

        elif has_vsc:
            # VSC has milder compression (~10%) and smaller pit advantage
            mean_score = np.mean(scores)
            scores = mean_score + 0.90 * (scores - mean_score)
            n_lucky = _rand_int(1, 3)
            lucky_indices = rng.choice(n, size=min(n_lucky, n), replace=False)
            scores[lucky_indices] -= rng.uniform(0.6, 1.4, size=len(lucky_indices)) * gain_scale

        if has_rf:
            # Red flag neutralizes tyre degradation across the field and injects restart volatility
            restart_shock = rng.normal(0.0, incident_shock_scale, size=n)
            scores += restart_shock

        return scores, events_occurred

    def simulate_race_control_disruptions_batch(
        self,
        base_scores: np.ndarray,
        running_mask: np.ndarray,
        p_sc: float,
        p_vsc: float,
        p_red_flag: float,
        rng: np.random.Generator,
        incident_shock_scale: float = 1.2,
        sc_gain_scale: Optional[float] = None,
    ) -> np.ndarray:
        """
        Vectorized batch simulation of SC, VSC, and Red Flag disruptions over (S, N) arrays.
        Only cars with ``running_mask == True`` receive field compression, pit gains, or restart shocks.
        """
        scores = np.array(base_scores, dtype=float, copy=True)
        num_sims, n = scores.shape
        if num_sims == 0 or n == 0:
            return scores

        has_sc = rng.random((num_sims, 1)) < p_sc
        has_vsc = (~has_sc) & (rng.random((num_sims, 1)) < p_vsc)
        has_rf = rng.random((num_sims, 1)) < p_red_flag

        running = np.asarray(running_mask, dtype=bool)
        running_count = np.maximum(running.sum(axis=1, keepdims=True), 1)
        mean_score = np.sum(np.where(running, scores, 0.0), axis=1, keepdims=True) / running_count

        # Field compression for running cars
        scores = np.where(has_sc & running, mean_score + 0.75 * (scores - mean_score), scores)
        scores = np.where(has_vsc & running, mean_score + 0.90 * (scores - mean_score), scores)

        gain_scale = self.sc_gain_scale if sc_gain_scale is None else float(sc_gain_scale)
        # Opportunistic cheap pit stops under SC/VSC via per-simulation random rank of running cars
        if np.any(has_sc) or np.any(has_vsc):
            pit_keys = np.where(running, rng.random((num_sims, n)), 2.0)
            pit_order = np.argsort(np.argsort(pit_keys, axis=1), axis=1)

            if np.any(has_sc):
                n_lucky_sc = rng.integers(2, 5, size=(num_sims, 1))
                lucky_sc = has_sc & running & (pit_order < n_lucky_sc)
                sc_gain = rng.uniform(1.5, 3.0, size=(num_sims, 1)) * gain_scale
                scores = np.where(lucky_sc, scores - sc_gain, scores)

            if np.any(has_vsc):
                n_lucky_vsc = rng.integers(1, 3, size=(num_sims, 1))
                lucky_vsc = has_vsc & running & (pit_order < n_lucky_vsc)
                vsc_gain = rng.uniform(0.6, 1.4, size=(num_sims, 1)) * gain_scale
                scores = np.where(lucky_vsc, scores - vsc_gain, scores)

        if np.any(has_rf):
            restart_shock = rng.normal(0.0, incident_shock_scale, size=(num_sims, n))
            scores = np.where(has_rf & running, scores + restart_shock, scores)

        return scores


def build_race_control_features(
    circuit_key: Optional[str] = None,
    is_wet: bool = False,
    drivers: Optional[List[str]] = None,
    circuit_type: Optional[str] = None,
    track_profile: Optional[TrackProfile] = None,
) -> pd.DataFrame:
    """
    Generates circuit race-control features for driver feature matrices.
    """
    model = RaceControlModel()
    probs = model.get_circuit_event_probabilities(
        circuit_key,
        is_wet=is_wet,
        circuit_type=circuit_type,
        track_profile=track_profile,
    )
    drvs = drivers or []
    rows = []
    for drv in drvs:
        rows.append({
            "Abbreviation": drv,
            "p_safety_car": probs["p_safety_car"],
            "p_vsc": probs["p_vsc"],
            "p_red_flag": probs["p_red_flag"],
        })
    return pd.DataFrame(rows)

