"""
Monte Carlo Race Simulation Module
==================================
Runs 25,000 stochastic race simulations using data-driven uncertainty calibrated from
walk-forward out-of-fold residuals, empirical incident hazard rates, pit strategy variation,
circuit-specific race control (SC/VSC/Red Flag) disruptions, and weather effects.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

from apexgrid.features.grid_features import StartingGridStatus, normalize_starting_grid_status
from apexgrid.features.weather_features import WeatherModel
from apexgrid.simulation.race_control_model import RaceControlModel
from apexgrid.utils.logging_utils import get_logger
from apexgrid.utils.paths import resolve_config_file

logger = get_logger("monte_carlo")


class _UseConfiguredSimulationCount:
    """Explicit marker distinguishing an omitted override from an invalid None."""


_USE_CONFIGURED_SIMULATION_COUNT = _UseConfiguredSimulationCount()


class MonteCarloSimulator:
    """Stochastic race simulation engine for finishing distributions and probabilistic outcomes."""

    def __init__(self, config: Dict[str, Any], root_dir: Optional[Path] = None):
        self.config = config
        self.root_dir = Path(root_dir) if root_dir is not None else None
        sim_cfg = config.get("monte_carlo", config.get("simulation", {}))
        self.n_simulations = sim_cfg.get("default_simulations", sim_cfg.get("n_simulations", 10000))
        self.random_state = config.get("random_seed", 42)
        self.incident_scale = sim_cfg.get("incident_shock_scale", sim_cfg.get("incident_scale", 1.5))
        self.default_sigma = sim_cfg.get("fallback_sigma", sim_cfg.get("default_calibrated_sigma", 2.85))
        self.fallback_dnf_prob = sim_cfg.get("fallback_dnf_prob", 0.158)
        self.seconds_to_position_scale = float(sim_cfg.get("seconds_to_position_scale", 0.15))
        self.grid_tier_variance_scale = float(np.clip(sim_cfg.get("grid_tier_variance_scale", 0.12), 0.0, 0.35))

        # Capability toggles
        caps = config.get("capabilities", {})
        self.enable_race_control = caps.get("race_control_model", True)
        self.enable_weather = caps.get("weather_aware_prediction", False)
        self.enable_pit_strategy = caps.get("pit_strategy_simulator", False)

        strategy_cfg = resolve_config_file("strategy_config.json", self.root_dir) if self.root_dir is not None else None
        self.race_control_model = RaceControlModel(
            config_path=strategy_cfg,
            sc_gain_scale=self.seconds_to_position_scale,
        )
        self.weather_model = WeatherModel(config_path=strategy_cfg, root_dir=self.root_dir)

    def simulate(
        self,
        target_df: pd.DataFrame,
        deterministic_scores: np.ndarray,
        residuals: Optional[np.ndarray] = None,
        empirical_dnf_rate: Optional[float] = None,
        driver_dnf_probs: Optional[np.ndarray] = None,
        driver_dnf_driver_ids: Optional[list] = None,
        circuit_key: Optional[str] = None,
        n_simulations: Optional[int] | _UseConfiguredSimulationCount = _USE_CONFIGURED_SIMULATION_COUNT,
        pace_sigma: Optional[float] = None,
        team_residuals: Optional[Dict[str, np.ndarray]] = None,
        seed: Optional[int] = None,
        enable_race_control: Optional[bool] = None,
        enable_weather: Optional[bool] = None,
        enable_pit_strategy: Optional[bool] = None,
        return_finish_matrix: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes Monte Carlo simulations incorporating strategic, race control, and weather factors.

        Parameters
        ----------
        target_df : pd.DataFrame
            Target features dataframe with driver metadata.
        deterministic_scores : np.ndarray
            Base expected finishing score vector from predictor.
        residuals : np.ndarray, optional
            Walk-forward out-of-fold validation residuals for sigma calibration.
        empirical_dnf_rate : float, optional
            Empirical season DNF rate.
        driver_dnf_probs : np.ndarray, optional
            Per-driver in-race retirement probabilities aligned to target_df.
        driver_dnf_driver_ids : list, optional
            Driver identifiers used to validate probability alignment.
        circuit_key : str, optional
            Target circuit identifier.
        n_simulations : int, optional
            Positive draw-count override. Omit to use the configured count; explicit None is invalid.

        Returns
        -------
        tuple of (simulation_results_df, simulation_metadata_dict)
        """
        use_race_control = self.enable_race_control if enable_race_control is None else bool(enable_race_control)
        use_weather = self.enable_weather if enable_weather is None else bool(enable_weather)
        use_pit_strategy = self.enable_pit_strategy if enable_pit_strategy is None else bool(enable_pit_strategy)

        if "Abbreviation" not in target_df.columns and "Driver" in target_df.columns:
            target_df = target_df.assign(Abbreviation=target_df["Driver"])

        if n_simulations is None:
            raise ValueError("n_simulations must be a positive integer; got None.")
        requested_simulations = (
            self.n_simulations
            if n_simulations is _USE_CONFIGURED_SIMULATION_COUNT
            else n_simulations
        )
        if isinstance(requested_simulations, (bool, _UseConfiguredSimulationCount)):
            raise ValueError("n_simulations must be a positive integer.")
        try:
            num_sims = int(requested_simulations)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("n_simulations must be a positive integer.") from exc
        try:
            requested_as_float = float(requested_simulations)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("n_simulations must be a positive integer.") from exc
        if num_sims <= 0 or not np.isfinite(requested_as_float) or num_sims != requested_as_float:
            raise ValueError("n_simulations must be greater than zero.")
        mc_cfg = self.config.get("monte_carlo") or self.config.get("simulation") or {}
        max_simulations = int(mc_cfg.get("max_simulations", 250_000))
        if num_sims > max_simulations:
            raise ValueError(f"n_simulations ({num_sims}) exceeds configured max_simulations ({max_simulations}).")

        scores = np.asarray(deterministic_scores, dtype=float)
        if scores.ndim != 1 or len(scores) != len(target_df):
            raise ValueError(
                "deterministic_scores must be a one-dimensional vector with one "
                "finite score per target driver."
            )
        if not np.isfinite(scores).all():
            raise ValueError("deterministic_scores must contain only finite values.")

        rng = np.random.default_rng(self.random_state if seed is None else int(seed))

        # Calibrate sigma using MAD (robust standard deviation) if residuals available
        if pace_sigma is not None:
            calibrated_sigma = float(pace_sigma)
            if not np.isfinite(calibrated_sigma):
                calibrated_sigma = float(self.default_sigma)
            calibrated_sigma = max(calibrated_sigma, 1.2)
            logger.info(f"Using stage-adaptive pace sigma: {calibrated_sigma:.4f}")
        elif residuals is not None and len(residuals) > 0:
            finite_residuals = np.asarray(residuals, dtype=float)
            finite_residuals = finite_residuals[np.isfinite(finite_residuals)]
            if finite_residuals.size:
                calibrated_sigma = float(median_abs_deviation(finite_residuals) * 1.4826)
            else:
                calibrated_sigma = float(self.default_sigma)
            if not np.isfinite(calibrated_sigma):
                calibrated_sigma = float(self.default_sigma)
            calibrated_sigma = max(calibrated_sigma, 1.5)
            logger.info(
                f"Using residual-calibrated pace sigma: {calibrated_sigma:.4f} "
                f"(from {finite_residuals.size} finite samples)"
            )
        else:
            calibrated_sigma = float(self.default_sigma)
            logger.info(f"Using default pace sigma: {calibrated_sigma:.4f}")

        if not np.isfinite(calibrated_sigma):
            calibrated_sigma = float(self.default_sigma)

        if (
            empirical_dnf_rate is not None
            and pd.notna(empirical_dnf_rate)
            and np.isfinite(float(empirical_dnf_rate))
        ):
            dnf_prob = float(np.clip(float(empirical_dnf_rate), 0.05, 0.25))
        else:
            dnf_prob = float(self.fallback_dnf_prob)
        logger.info(f"Using empirical DNF incident probability: {dnf_prob:.4f}")

        per_driver_probs = None
        if driver_dnf_probs is not None:
            per_driver_probs = np.asarray(driver_dnf_probs, dtype=float)
            if per_driver_probs.ndim != 1 or len(per_driver_probs) != len(target_df):
                raise ValueError(
                    "driver_dnf_probs must be a one-dimensional vector with one "
                    "entry per target driver."
                )
            if not np.isfinite(per_driver_probs).all() or np.any((per_driver_probs < 0) | (per_driver_probs > 1)):
                raise ValueError("driver_dnf_probs must contain finite values in [0, 1].")
            if driver_dnf_driver_ids is not None:
                expected_ids = [str(x) for x in target_df["Abbreviation"].tolist()]
                supplied_ids = [str(x) for x in driver_dnf_driver_ids]
                if supplied_ids != expected_ids:
                    raise ValueError("driver_dnf_driver_ids do not match target_df ordering.")

        # Filter out DNS / Race DSQ entrants from active simulation
        if "StartingGridStatus" in target_df.columns:
            status_series = target_df["StartingGridStatus"].map(
                lambda value: normalize_starting_grid_status(value).value
            )
        else:
            status_series = pd.Series(
                [StartingGridStatus.CLASSIFIED.value] * len(target_df),
                index=target_df.index,
            )
        active_mask = ~status_series.isin(["DNS", "DSQ"])
        if not active_mask.all():
            logger.info(f"Excluding {sum(~active_mask)} DNS/DSQ entrants from active Monte Carlo race simulation.")
            active_df = target_df[active_mask].reset_index(drop=True)
            active_scores = scores[active_mask.values]
            if per_driver_probs is not None:
                per_driver_probs = per_driver_probs[active_mask.values]
        else:
            active_df = target_df.reset_index(drop=True)
            active_scores = scores

        n = len(active_df)
        if n < 20 and n > 0:
            calibrated_sigma = max(calibrated_sigma * (n / 20.0), 1.2)
            logger.info(f"Scaled pace sigma for {n}-car field: {calibrated_sigma:.4f}")

        global_sigma = max(float(calibrated_sigma), 1.20)
        driver_sigmas = np.full(n, global_sigma, dtype=float)
        shrunk_team_sigmas: Dict[str, float] = {}
        if team_residuals and n > 0:
            for idx, row in active_df.iterrows():
                team_name = str(row.get("TeamName", ""))
                t_res = team_residuals.get(team_name)
                if t_res is not None:
                    t_arr = np.asarray(t_res, dtype=float)
                    t_arr = t_arr[np.isfinite(t_arr)]
                    if len(t_arr) >= 8:
                        team_sigma = float(median_abs_deviation(t_arr) * 1.4826)
                        n_t = len(t_arr)
                        w_team = n_t / (n_t + 10.0)
                        upper_team = max(1.20, 1.60 * global_sigma)
                        shrunk = float(np.clip(w_team * team_sigma + (1.0 - w_team) * global_sigma, 1.20, upper_team))
                        driver_sigmas[idx] = shrunk
                        shrunk_team_sigmas[team_name] = round(shrunk, 4)
        if shrunk_team_sigmas:
            logger.info(f"Constructor-shrunk sigmas active ({len(shrunk_team_sigmas)} teams): {shrunk_team_sigmas}")

        if n > 0 and self.grid_tier_variance_scale > 0.0:
            scale = self.grid_tier_variance_scale
            for idx, row in active_df.iterrows():
                grid_val = np.nan
                for gcol in ("simulation_start_rank", "GridPosition", "provisional_grid_position"):
                    if gcol in active_df.columns and pd.notna(row.get(gcol)):
                        num_g = pd.to_numeric(row.get(gcol), errors="coerce")
                        if pd.notna(num_g) and np.isfinite(num_g):
                            grid_val = float(num_g)
                            break
                if np.isfinite(grid_val):
                    if grid_val <= 4.0:
                        mult = 1.0 - 0.5 * scale
                    elif grid_val <= 14.0:
                        mult = 1.0 + scale
                    else:
                        mult = 1.0 + 0.5 * scale
                    upper_tier = max(1.20, 1.5 * global_sigma)
                    driver_sigmas[idx] = float(np.clip(driver_sigmas[idx] * mult, 1.20, upper_tier))

        # Vectorized batch simulation over (S, N)
        if n == 0:
            p_sc = 0.50
            rain_prob = 0.15
            dnf_matrix: np.ndarray[Any, Any] = np.zeros((num_sims, 0), dtype=bool)
            dnf_counts = np.zeros(0, dtype=np.int64)
            sim_finishes: np.ndarray[Any, Any] = np.empty((num_sims, 0), dtype=np.int64)
            active_result = pd.DataFrame()
        else:
            # Extract circuit event probabilities for race control
            rc_defaults = (
                self.race_control_model.get_circuit_event_probabilities(circuit_key)
                if circuit_key
                else {}
            )
            p_sc = (
                float(active_df["p_safety_car"].iloc[0])
                if "p_safety_car" in active_df.columns and pd.notna(active_df["p_safety_car"].iloc[0])
                else float(rc_defaults.get("p_safety_car", 0.50))
            )
            p_vsc = (
                float(active_df["p_vsc"].iloc[0])
                if "p_vsc" in active_df.columns and pd.notna(active_df["p_vsc"].iloc[0])
                else float(rc_defaults.get("p_vsc", 0.40))
            )
            p_rf = (
                float(active_df["p_red_flag"].iloc[0])
                if "p_red_flag" in active_df.columns and pd.notna(active_df["p_red_flag"].iloc[0])
                else float(rc_defaults.get("p_red_flag", 0.15))
            )

            # Extract rain probability
            rain_prob = float(active_df["rain_probability"].iloc[0]) if "rain_probability" in active_df.columns and pd.notna(active_df["rain_probability"].iloc[0]) else 0.15

            # Vector of wet skill bonuses (data-driven column first, falling back to config map)
            if "wet_skill_bonus" in active_df.columns:
                wet_skill_bonuses = (
                    pd.to_numeric(active_df["wet_skill_bonus"], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
            else:
                wet_skill_bonuses = np.array(
                    [self.weather_model.driver_wet_bonuses.get(str(drv).upper(), 0.0) for drv in active_df["Abbreviation"]],
                    dtype=float,
                )

            # Vector of strategy time loss deltas (converted to position units via shared seconds_to_position_scale)
            strat_time_loss = np.zeros(n, dtype=float)
            if "strategy_time_loss_sec" in active_df.columns:
                strat_time_loss = np.clip(
                    pd.to_numeric(active_df["strategy_time_loss_sec"], errors="coerce").fillna(0.0).values
                    * self.seconds_to_position_scale,
                    0.0,
                    1.50,
                )

            # Weather scenario sampling (S, 1)
            if use_weather:
                is_wet = rng.random((num_sims, 1)) < rain_prob
            else:
                is_wet = np.zeros((num_sims, 1), dtype=bool)

            sigma_mat = np.where(is_wet, driver_sigmas[None, :] * 1.35, driver_sigmas[None, :])
            if per_driver_probs is not None:
                base_dnf = per_driver_probs[None, :]
                wet_dnf = np.maximum(base_dnf, np.clip(base_dnf + 0.05, 0.0, 0.35))
            else:
                base_dnf = np.full((1, n), dnf_prob, dtype=float)
                wet_dnf = np.clip(base_dnf + 0.05, 0.0, 0.35)
            dnf_prob_mat = np.where(is_wet, wet_dnf, base_dnf)

            # Stochastic DNF indicator (S, N)
            dnf_matrix = rng.random((num_sims, n)) < dnf_prob_mat
            dnf_counts = dnf_matrix.sum(axis=0, dtype=np.int64)

            # Baseline pace + correlated constructor shock + strategy execution noise (S, N)
            rho = 0.35
            team_keys = []
            for i_drv, drv_row in active_df.iterrows():
                t_val = str(drv_row.get("TeamName", "") or "").strip()
                if not t_val or t_val.lower() in {"nan", "none", "unknown"}:
                    team_keys.append(f"__solo_{i_drv}")
                else:
                    team_keys.append(t_val.lower())
            unique_teams: Dict[str, int] = {}
            team_idx = np.empty(n, dtype=np.int64)
            for i_drv, tk in enumerate(team_keys):
                if tk not in unique_teams:
                    unique_teams[tk] = len(unique_teams)
                team_idx[i_drv] = unique_teams[tk]
            team_z = rng.normal(0.0, 1.0, size=(num_sims, len(unique_teams)))
            driver_z = rng.normal(0.0, 1.0, size=(num_sims, n))
            combined_z = rho * team_z[:, team_idx] + np.sqrt(1.0 - rho ** 2) * driver_z
            noise = combined_z * sigma_mat
            if use_pit_strategy:
                strat_noise: Any = rng.normal(0.0, 0.75, size=(num_sims, n)) + strat_time_loss[None, :]
            else:
                strat_noise = 0.0

            wet_offset = np.where(is_wet, wet_skill_bonuses[None, :], 0.0)
            sim_scores = active_scores[None, :] + wet_offset + noise + strat_noise

            # Race control disruption sampling (Safety Car / VSC / Red Flag) for running cars only
            if use_race_control:
                sc_wet_mult = float(self.weather_model.wet_cfg.get("sc_probability_wet_multiplier", 1.40))
                p_sc_mat = np.where(is_wet, np.clip(p_sc * sc_wet_mult, 0.0, 0.98), p_sc)
                sim_scores = self.race_control_model.simulate_race_control_disruptions_batch(
                    base_scores=sim_scores,
                    running_mask=~dnf_matrix,
                    p_sc=p_sc_mat,  # type: ignore[arg-type]
                    p_vsc=p_vsc,
                    p_red_flag=p_rf,
                    rng=rng,
                    incident_shock_scale=self.incident_scale,
                )

            # Apply deterministic massive DNF penalty so retired cars never rank ahead of finishers
            sim_scores = np.where(dnf_matrix, sim_scores + 1000.0, sim_scores)
            # Micro-jitter breaks exact score ties without systematic row-order bias
            sim_scores = sim_scores + rng.uniform(-1e-9, 1e-9, size=sim_scores.shape)

            # Convert scores to finishing ranks (1 to n)
            sim_finishes = np.argsort(np.argsort(sim_scores, axis=1), axis=1) + 1

        def _to_finite_float(val: Any) -> Optional[float]:
            num = pd.to_numeric(val, errors="coerce")
            if pd.notna(num) and np.isfinite(num):
                return float(num)
            return None

        rows = []
        for idx, row in active_df.iterrows():
            finishes = sim_finishes[:, idx]

            # Robust handling of stage-masked or unobserved fields:
            q_num = _to_finite_float(row.get("QualifyingPosition"))
            q_pos_out = int(round(q_num)) if q_num is not None else np.nan

            actual_grid = _to_finite_float(row.get("ActualStartingGrid"))
            if actual_grid is None:
                actual_grid = np.nan

            sim_num = None
            for scol in ("simulation_start_rank", "ActualStartingGrid", "GridPosition", "provisional_grid_position"):
                sim_num = _to_finite_float(row.get(scol))
                if sim_num is not None:
                    break
            sim_rank_out = int(round(sim_num)) if sim_num is not None else (idx + 1)

            pit_num = _to_finite_float(row.get("is_pit_lane_start"))
            is_pit = int(round(pit_num)) if pit_num is not None else 0

            pen_num = _to_finite_float(row.get("grid_penalty_places"))
            if pen_num is None:
                pen_num = _to_finite_float(row.get("GridPenalty"))
            assessed_penalty = int(round(pen_num)) if pen_num is not None else 0

            grid_pos_out = np.nan if (is_pit == 1 or pd.isna(actual_grid)) else int(round(float(actual_grid)))
            ref_pos = grid_pos_out if pd.notna(grid_pos_out) else sim_rank_out
            delta = int(ref_pos - q_pos_out) if (pd.notna(ref_pos) and pd.notna(q_pos_out)) else 0
            prov_num = _to_finite_float(row.get("provisional_grid_position"))
            prov_pos_out = int(round(prov_num)) if prov_num is not None else np.nan

            abbr_val = row.get("Abbreviation", row.get("Driver", ""))
            rec_dict = {
                "Abbreviation": str(abbr_val),
                "TeamName": str(row.get("TeamName", "Unknown")),
                "QualifyingPosition": q_pos_out,
                "GridPenalty": assessed_penalty,
                "grid_penalty_places": assessed_penalty,
                "grid_vs_quali_delta": delta,
                "ActualStartingGrid": grid_pos_out,
                "provisional_grid_position": prov_pos_out,
                "simulation_start_rank": sim_rank_out,
                "is_pit_lane_start": is_pit,
                "StartingGridStatus": str(row.get("StartingGridStatus", "CLASSIFIED")),

                "ExpectedFinish": round(float(finishes.mean()), 2),
                "ExpFinishClassified": round(float(finishes[~dnf_matrix[:, idx]].mean()), 2) if (~dnf_matrix[:, idx]).any() else round(float(finishes.mean()), 2),
                "MedianFinish": int(np.median(finishes)),
                "WinProbability": round(float(np.mean((finishes == 1) & (~dnf_matrix[:, idx])) * 100), 2),
                "Top3Probability": round(float(np.mean((finishes <= 3) & (~dnf_matrix[:, idx])) * 100), 2),
                "Top5Probability": round(float(np.mean((finishes <= 5) & (~dnf_matrix[:, idx])) * 100), 2),
                "PointsProbability": round(float(np.mean((finishes <= 10) & (~dnf_matrix[:, idx])) * 100), 2),
                "DNFProbability": round(float(dnf_counts[idx] / num_sims * 100), 2),

                "P5": int(np.percentile(finishes, 5)),
                "P10": int(np.percentile(finishes, 10)),
                "P25": int(np.percentile(finishes, 25)),
                "P50": int(np.percentile(finishes, 50)),
                "P75": int(np.percentile(finishes, 75)),
                "P90": int(np.percentile(finishes, 90)),
                "P95": int(np.percentile(finishes, 95)),

                "MLExpectedFinish": round(float(active_scores[idx]), 2),
            }

            # Attach strategy recommendation columns if enabled
            if use_pit_strategy:
                if "recommended_strategy" in row and pd.notna(row["recommended_strategy"]):
                    rec_dict["RecommendedStrategy"] = str(row["recommended_strategy"])
                if "optimal_strategy_stops" in row and pd.notna(row["optimal_strategy_stops"]):
                    rec_dict["OptimalStops"] = int(round(float(row["optimal_strategy_stops"])))
                if "strategy_delta_seconds" in row and pd.notna(row["strategy_delta_seconds"]):
                    rec_dict["StrategyDeltaSec"] = round(float(row["strategy_delta_seconds"]), 2)

            rows.append(rec_dict)

        if rows:
            active_result = (
                pd.DataFrame(rows)
                .sort_values(
                    by=["ExpectedFinish", "WinProbability", "Top3Probability", "Abbreviation"],
                    ascending=[True, False, False, True],
                    kind="mergesort",
                )
                .reset_index(drop=True)
            )
            active_result["PredictedPosition"] = np.arange(1, len(active_result) + 1)
        else:
            active_result = pd.DataFrame(columns=[
                "Abbreviation", "TeamName", "QualifyingPosition", "GridPenalty",
                "grid_penalty_places", "grid_vs_quali_delta", "ActualStartingGrid",
                "provisional_grid_position", "simulation_start_rank", "is_pit_lane_start",
                "StartingGridStatus", "ExpectedFinish", "ExpFinishClassified", "MedianFinish",
                "WinProbability", "Top3Probability", "Top5Probability", "PointsProbability",
                "DNFProbability", "P5", "P10", "P25", "P50", "P75", "P90", "P95",
                "MLExpectedFinish", "PredictedPosition",
            ])

        excluded_rows = []
        if not active_mask.all():
            excluded_df = target_df[~active_mask].reset_index(drop=True)
            for _, ex_row in excluded_df.iterrows():
                q_num = _to_finite_float(ex_row.get("QualifyingPosition"))
                q_pos_out = int(round(q_num)) if q_num is not None else np.nan

                sim_num = _to_finite_float(ex_row.get("simulation_start_rank"))
                sim_rank_out = int(round(sim_num)) if sim_num is not None else np.nan

                actual_grid = _to_finite_float(ex_row.get("ActualStartingGrid"))
                pit_num = _to_finite_float(ex_row.get("is_pit_lane_start"))
                is_pit = int(round(pit_num)) if pit_num is not None else 0

                pen_num = _to_finite_float(ex_row.get("grid_penalty_places"))
                if pen_num is None:
                    pen_num = _to_finite_float(ex_row.get("GridPenalty"))
                assessed_penalty = int(round(pen_num)) if pen_num is not None else 0

                grid_pos_out = np.nan if (is_pit == 1 or actual_grid is None) else int(round(actual_grid))
                ref_pos = grid_pos_out if pd.notna(grid_pos_out) else sim_rank_out
                delta = int(ref_pos - q_pos_out) if (pd.notna(ref_pos) and pd.notna(q_pos_out)) else 0
                status_val = str(ex_row.get("StartingGridStatus", "NON_STARTER"))
                prov_num = _to_finite_float(ex_row.get("provisional_grid_position"))
                prov_pos_out = int(round(prov_num)) if prov_num is not None else np.nan

                ex_abbr = ex_row.get("Abbreviation", ex_row.get("Driver", ""))
                ex_dict = {
                    "Abbreviation": str(ex_abbr),
                    "TeamName": str(ex_row.get("TeamName", "Unknown")),
                    "QualifyingPosition": q_pos_out,
                    "GridPenalty": assessed_penalty,
                    "grid_penalty_places": assessed_penalty,
                    "grid_vs_quali_delta": delta,
                    "ActualStartingGrid": grid_pos_out,
                    "provisional_grid_position": prov_pos_out,
                    "simulation_start_rank": sim_rank_out,
                    "is_pit_lane_start": is_pit,
                    "StartingGridStatus": status_val,

                    "ExpectedFinish": np.nan,
                    "ExpFinishClassified": np.nan,
                    "MedianFinish": np.nan,
                    "WinProbability": 0.0,
                    "Top3Probability": 0.0,
                    "Top5Probability": 0.0,
                    "PointsProbability": 0.0,
                    "DNFProbability": np.nan,

                    "P5": np.nan,
                    "P10": np.nan,
                    "P25": np.nan,
                    "P50": np.nan,
                    "P75": np.nan,
                    "P90": np.nan,
                    "P95": np.nan,

                    "MLExpectedFinish": np.nan,
                    "PredictedPosition": np.nan,
                }
                excluded_rows.append(ex_dict)

        if excluded_rows:
            excluded_result = pd.DataFrame(excluded_rows)
            frames = [
                df
                for df in (active_result, excluded_result)
                if df is not None and not df.empty
            ]
            result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            result = active_result

        summary = {
            "n_simulations": num_sims,
            "calibrated_sigma": round(calibrated_sigma, 4),
            "constructor_shrunk_teams": len(shrunk_team_sigmas),
            "team_sigmas": shrunk_team_sigmas,
            "empirical_dnf_prob": round(dnf_prob, 4),
            "driver_count": len(result),
            "active_driver_count": n,
            "p_safety_car": round(p_sc, 3),
            "rain_probability": round(rain_prob, 3),
        }

        if return_finish_matrix:
            summary["sim_finishes"] = sim_finishes

        return result, summary
