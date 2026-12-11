"""Tests for MonteCarloSimulator, RaceControlModel, and PitStrategySimulator."""

import json

import numpy as np
import pandas as pd
import pytest

from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.simulation.race_control_model import RaceControlModel
from apexgrid.simulation.strategy_simulator import PitStrategySimulator


def test_monte_carlo_defaults_and_input_validation(fast_mc_config, synthetic_grid_20):
    sim = MonteCarloSimulator(fast_mc_config)
    assert sim.n_simulations == 200
    assert sim.enable_race_control is True
    assert sim.enable_weather is True
    assert sim.enable_pit_strategy is True
    assert sim.incident_scale == pytest.approx(1.5)

    for bad_n in (None, 0, -1):
        with pytest.raises(ValueError, match="n_simulations"):
            sim.simulate(synthetic_grid_20.iloc[:2], np.array([1.0, 2.0]), n_simulations=bad_n)
        assert not hasattr(sim, "last_sim_finishes")

    for bad_scores in (np.array([1.0]), np.array([1.0, np.nan]), np.array([1.0, np.inf])):
        with pytest.raises(ValueError, match="deterministic_scores"):
            sim.simulate(synthetic_grid_20.iloc[:2], bad_scores, n_simulations=10)

    _, summary = sim.simulate(synthetic_grid_20.iloc[:2], np.array([1.0, 2.0]), n_simulations="10")
    assert summary["n_simulations"] == 10

    with pytest.raises(ValueError, match="one-dimensional vector"):
        sim.simulate(synthetic_grid_20.iloc[:2], np.array([1.0, 2.0]), driver_dnf_probs=np.array([0.5]), n_simulations=10)
    with pytest.raises(ValueError, match="ordering"):
        sim.simulate(
            synthetic_grid_20.iloc[:2],
            np.array([1.0, 2.0]),
            driver_dnf_probs=np.array([0.1, 0.2]),
            driver_dnf_driver_ids=["PER", "VER"],
            n_simulations=10,
        )

    # Non-numeric grid strings ("PL") and Driver-only DataFrame should not crash
    driver_only = pd.DataFrame([
        {"Driver": "VER", "TeamName": "Red Bull", "GridPosition": "PL", "is_pit_lane_start": 1},
        {"Driver": "NOR", "TeamName": "McLaren", "GridPosition": "1", "is_pit_lane_start": 0},
    ])
    res_pl, _ = sim.simulate(driver_only, np.array([2.0, 1.0]), n_simulations=20)
    assert set(res_pl["Abbreviation"]) == {"VER", "NOR"}


def test_probability_conservation_monotonicity_and_determinism(fast_mc_config, synthetic_grid_20):
    scores = np.linspace(1.0, 20.0, 20)
    sim_a = MonteCarloSimulator(fast_mc_config)
    sim_b = MonteCarloSimulator(fast_mc_config)
    res_a, _ = sim_a.simulate(synthetic_grid_20, scores, n_simulations=300)
    res_b, _ = sim_b.simulate(synthetic_grid_20, scores, n_simulations=300)
    pd.testing.assert_frame_equal(res_a, res_b)

    assert res_a["WinProbability"].sum() == pytest.approx(100.0, abs=0.05)
    assert res_a["Top3Probability"].sum() == pytest.approx(300.0, abs=0.05)
    assert res_a["Top5Probability"].sum() == pytest.approx(500.0, abs=0.05)
    assert (res_a["WinProbability"] <= res_a["Top3Probability"] + 1e-6).all()
    assert (res_a["Top3Probability"] <= res_a["Top5Probability"] + 1e-6).all()
    assert (res_a["Top5Probability"] <= res_a["PointsProbability"] + 1e-6).all()
    assert (res_a["P5"] <= res_a["P25"]).all()
    assert (res_a["P25"] <= res_a["P50"]).all()
    assert (res_a["P50"] <= res_a["P75"]).all()
    assert (res_a["P75"] <= res_a["P95"]).all()


def test_mad_sigma_floors_and_non_finite_fallbacks(fast_mc_config, synthetic_grid_20):
    sim = MonteCarloSimulator(fast_mc_config)
    _, meta_full = sim.simulate(
        synthetic_grid_20,
        np.arange(1.0, 21.0),
        residuals=np.array([0.01, -0.01, 0.02, 0.0, -0.02]),
        n_simulations=100,
    )
    assert meta_full["calibrated_sigma"] == pytest.approx(1.5)

    _, meta_sparse = sim.simulate(
        synthetic_grid_20.iloc[:2],
        np.array([1.0, 2.0]),
        residuals=np.array([0.01, -0.01, 0.02, 0.0, -0.02]),
        n_simulations=100,
    )
    assert meta_sparse["calibrated_sigma"] == pytest.approx(1.2)

    _, meta_fallback = sim.simulate(
        synthetic_grid_20,
        np.arange(1.0, 21.0),
        residuals=np.array([np.nan, np.inf, -np.inf]),
        empirical_dnf_rate=np.nan,
        n_simulations=100,
    )
    assert meta_fallback["calibrated_sigma"] == pytest.approx(2.85)
    assert meta_fallback["empirical_dnf_prob"] == pytest.approx(0.158)

    for bad_sigma, expected in ((0.0, 1.2), (-2.5, 1.2), (np.nan, 2.85)):
        _, meta_clamped = sim.simulate(
            synthetic_grid_20, np.arange(1.0, 21.0), pace_sigma=bad_sigma, n_simulations=50
        )
        assert meta_clamped["calibrated_sigma"] == pytest.approx(expected)


def test_constructor_shrinkage_and_intra_team_correlation(fast_mc_config, synthetic_grid_20):
    cfg = {
        **fast_mc_config,
        "capabilities": {
            "race_control_model": False,
            "weather_aware_prediction": False,
            "pit_strategy_simulator": False,
        },
    }
    sim = MonteCarloSimulator(cfg)
    team_residuals = {
        "Red Bull Racing": np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.0, 0.15]),
        "McLaren": np.array([5.0, -5.0, 4.0]),
    }
    res, meta = sim.simulate(
        synthetic_grid_20,
        np.full(20, 10.0),
        pace_sigma=2.5,
        empirical_dnf_rate=0.0,
        n_simulations=400,
        team_residuals=team_residuals,
        return_finish_matrix=True,
    )
    assert "ExpFinishClassified" in res.columns
    assert res["ExpFinishClassified"].notna().all()
    assert meta["calibrated_sigma"] == pytest.approx(2.5)

    # Verify rho=0.35 intra-team correlation produces higher teammate finish correlation than non-teammates
    finishes = meta["sim_finishes"]
    teammate_corrs = [
        np.corrcoef(finishes[:, i], finishes[:, i + 1])[0, 1]
        for i in range(0, 20, 2)
    ]
    non_teammate_corrs = [
        np.corrcoef(finishes[:, i], finishes[:, (i + 2) % 20])[0, 1]
        for i in range(0, 20, 2)
    ]
    assert np.mean(teammate_corrs) > np.mean(non_teammate_corrs)


def test_dnf_1000_penalty_and_dns_dsq_exclusion(fast_mc_config, synthetic_grid_20):
    sim = MonteCarloSimulator(fast_mc_config)
    target = synthetic_grid_20.copy()
    target["rain_probability"] = 0.0
    target.loc[18, "StartingGridStatus"] = "DNS"
    target.loc[19, "StartingGridStatus"] = "DSQ"

    dnf_probs = np.zeros(20)
    dnf_probs[0] = 1.0  # Pole-sitter guaranteed DNF
    result, summary = sim.simulate(
        target,
        np.linspace(1.0, 20.0, 20),
        driver_dnf_probs=dnf_probs,
        driver_dnf_driver_ids=target["Abbreviation"].tolist(),
        n_simulations=100,
    )
    assert summary["active_driver_count"] == 18
    assert summary["driver_count"] == 20

    ver = result.loc[result["Abbreviation"] == "VER"].iloc[0]
    assert ver["DNFProbability"] == pytest.approx(100.0)
    assert ver["WinProbability"] == pytest.approx(0.0)
    assert ver["Top3Probability"] == pytest.approx(0.0)
    assert ver["ExpectedFinish"] == pytest.approx(18.0)

    non_starters = result[result["StartingGridStatus"].isin(["DNS", "DSQ"])]
    assert non_starters["ExpectedFinish"].isna().all()
    assert (non_starters["WinProbability"] == 0.0).all()


def test_wet_weather_multipliers_and_dnf_cap(fast_mc_config, synthetic_grid_20, monkeypatch):
    cfg = {
        **fast_mc_config,
        "capabilities": {
            "race_control_model": True,
            "weather_aware_prediction": True,
            "pit_strategy_simulator": False,
        },
    }
    sim = MonteCarloSimulator(cfg)
    captured = {}

    def spy_rc(*, base_scores, running_mask, p_sc, p_vsc, p_red_flag, rng, incident_shock_scale):
        captured["p_sc"] = np.asarray(p_sc, dtype=float)
        return base_scores

    monkeypatch.setattr(sim.race_control_model, "simulate_race_control_disruptions_batch", spy_rc)

    wet_target = synthetic_grid_20.copy()
    wet_target["rain_probability"] = 1.0
    wet_target["p_safety_car"] = 0.50

    res, _ = sim.simulate(
        wet_target,
        np.arange(1.0, 21.0),
        pace_sigma=2.0,
        empirical_dnf_rate=0.33,
        n_simulations=400,
    )
    # 0.50 * 1.40 = 0.70 wet safety car probability
    assert np.allclose(captured["p_sc"], 0.70)
    # DNF rate 0.33 + 0.05 = 0.38 -> capped at 0.35 (35%)
    assert res["DNFProbability"].mean() <= 39.0


def test_strategy_loss_direction_and_grid_tier_variance(fast_mc_config, synthetic_grid_20):
    cfg = {**fast_mc_config, "capabilities": {"pit_strategy_simulator": True}}
    sim = MonteCarloSimulator(cfg)

    t_pair = synthetic_grid_20.iloc[:2].copy()
    t_pair["strategy_time_loss_sec"] = [0.0, 15.0]
    res, _ = sim.simulate(t_pair, np.array([2.0, 2.0]), n_simulations=300)
    res_idx = res.set_index("Abbreviation")
    assert res_idx.loc["VER", "WinProbability"] > res_idx.loc["PER", "WinProbability"]
    assert res_idx.loc["VER", "ExpectedFinish"] < res_idx.loc["PER", "ExpectedFinish"]

    t_zero = synthetic_grid_20.iloc[:2].copy()
    t_zero["strategy_time_loss_sec"] = [0.0, 0.0]
    r_zero, _ = sim.simulate(t_zero, np.array([2.0, 3.0]), n_simulations=200)
    r_none, _ = sim.simulate(synthetic_grid_20.iloc[:2], np.array([2.0, 3.0]), n_simulations=200)
    pd.testing.assert_series_equal(r_zero["ExpectedFinish"], r_none["ExpectedFinish"], rtol=1e-3)

    sim_flat = MonteCarloSimulator({**fast_mc_config, "monte_carlo": {"default_simulations": 200, "grid_tier_variance_scale": 0.0}})
    sim_tiered = MonteCarloSimulator({**fast_mc_config, "monte_carlo": {"default_simulations": 200, "grid_tier_variance_scale": 0.25}})
    r_flat, _ = sim_flat.simulate(synthetic_grid_20, np.arange(1.0, 21.0), n_simulations=200)
    r_tiered, _ = sim_tiered.simulate(synthetic_grid_20, np.arange(1.0, 21.0), n_simulations=200)
    assert not np.allclose(r_flat["ExpectedFinish"].values, r_tiered["ExpectedFinish"].values)


def test_race_control_model_priors_wet_sc_and_shared_pit_gain(tmp_path):
    cfg_path = tmp_path / "strategy_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "wet_weather": {"sc_probability_wet_multiplier": 2.0},
                "circuit_priors": {
                    "default": {"sc_probability": 0.1, "vsc_probability": 0.2, "red_flag_probability": 0.3},
                    "default_street": {"sc_probability": 0.7, "vsc_probability": 0.5, "red_flag_probability": 0.2},
                    "partial_street": {"red_flag_probability": 0.3},
                },
            }
        ),
        encoding="utf-8",
    )
    model = RaceControlModel(cfg_path)
    probs = model.get_circuit_event_probabilities("partial_street", circuit_type="street")
    assert probs["p_safety_car"] == pytest.approx(0.7)
    assert probs["p_vsc"] == pytest.approx(0.5)
    assert probs["p_red_flag"] == pytest.approx(0.3)
    wet = model.get_circuit_event_probabilities("unknown", is_wet=True)
    assert wet["p_safety_car"] == pytest.approx(0.2)
    assert wet["p_vsc"] == pytest.approx(0.2)
    assert wet["p_red_flag"] == pytest.approx(0.3)

    base = np.tile(np.arange(8.0), (12, 1))
    mask = np.ones_like(base, dtype=bool)
    no_shock = model.simulate_race_control_disruptions_batch(
        base, mask, p_sc=0.0, p_vsc=0.0, p_red_flag=1.0, rng=np.random.default_rng(42), incident_shock_scale=0.0
    )
    with_shock = model.simulate_race_control_disruptions_batch(
        base, mask, p_sc=0.0, p_vsc=0.0, p_red_flag=1.0, rng=np.random.default_rng(42), incident_shock_scale=5.0
    )
    assert not np.array_equal(no_shock, with_shock)

    sc_scores = model.simulate_race_control_disruptions_batch(
        base, mask, p_sc=1.0, p_vsc=0.0, p_red_flag=0.0, rng=np.random.default_rng(42)
    )
    compressed = base.mean(axis=1, keepdims=True) + 0.75 * (base - base.mean(axis=1, keepdims=True))
    for row in sc_scores - compressed:
        assert len(np.unique(np.round(row[row != 0.0], 10))) <= 1


def test_pit_strategy_simulator_pace_windows_and_non_negative_loss():
    strat_sim = PitStrategySimulator()
    assert strat_sim.resolve_nominal_lap_pace(circuit_key="spa") > 100.0
    assert strat_sim.resolve_nominal_lap_pace(circuit_key="nonexistent_circuit_xyz") == pytest.approx(85.0)

    cands = strat_sim.evaluate_strategy_candidates(85.0, total_laps=57, circuit_key="bahrain", is_wet=False)
    mh_splits = sorted(c["pit_laps"][0] for c in cands if c["compounds"] == ["MEDIUM", "HARD"])
    assert len(mh_splits) >= 3

    target = pd.DataFrame(
        {
            "Abbreviation": ["VER", "NOR"],
            "QualifyingPosition": [1, 2],
            "GridPosition": [1, 2],
            "soft_tyre_deg_rate": [0.095, 0.115],
            "medium_tyre_deg_rate": [0.055, 0.068],
            "hard_tyre_deg_rate": [0.032, 0.041],
        }
    )
    res = strat_sim.simulate_grid_strategies(target, total_laps=57, circuit_key="bahrain")
    assert (res["strategy_time_loss_sec"] >= 0.0).all()
    assert "recommended_strategy" in res.columns
