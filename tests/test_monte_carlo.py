import json

import numpy as np
import pandas as pd
import pytest

from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.simulation.race_control_model import RaceControlModel


def _config():
    return {
        "random_seed": 42,
        "monte_carlo": {
            "default_simulations": 10000,
            "precision_simulations": 25000,
            "fallback_sigma": 2.85,
            "fallback_dnf_prob": 0.158,
        },
    }


def _target():
    return pd.DataFrame({
        "Abbreviation": [f"D{i}" for i in range(1, 23)],
        "TeamName": [f"T{i//2}" for i in range(1, 23)],
        "GridPosition": list(range(1, 23)),
        "StartingGridStatus": ["CLASSIFIED"] * 22,
        "is_pit_lane_start": [0] * 22,
    })


def test_default_draw_count():
    simulator = MonteCarloSimulator(_config())
    assert simulator.n_simulations == 10000


def test_omitted_simulation_count_uses_configured_default():
    simulator = MonteCarloSimulator(_config())
    _, summary = simulator.simulate(_target().iloc[:2], np.array([1.0, 2.0]))
    assert summary["n_simulations"] == 10000


@pytest.mark.parametrize("n_simulations", [None, 0, -1])
def test_non_positive_simulation_count_is_rejected(n_simulations):
    simulator = MonteCarloSimulator(_config())
    with pytest.raises(ValueError, match="n_simulations"):
        simulator.simulate(
            _target().iloc[:2],
            np.array([1.0, 2.0]),
            n_simulations=n_simulations,
        )


@pytest.mark.parametrize(
    "scores",
    [
        np.array([1.0]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ],
)
def test_invalid_deterministic_scores_are_rejected(scores):
    simulator = MonteCarloSimulator(_config())
    with pytest.raises(ValueError, match="deterministic_scores"):
        simulator.simulate(_target().iloc[:2], scores, n_simulations=10)


def test_integer_string_simulation_override_is_accepted():
    simulator = MonteCarloSimulator(_config())
    _, summary = simulator.simulate(
        _target().iloc[:2],
        np.array([1.0, 2.0]),
        n_simulations="10",
    )
    assert summary["n_simulations"] == 10


def test_configured_incident_shock_scale_reaches_race_control(monkeypatch):
    config = _config()
    config["monte_carlo"]["incident_shock_scale"] = 4.5
    simulator = MonteCarloSimulator(config)
    received_scale = []
    original = simulator.race_control_model.simulate_race_control_disruptions_batch

    def capture_scale(*args, **kwargs):
        received_scale.append(kwargs["incident_shock_scale"])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        simulator.race_control_model,
        "simulate_race_control_disruptions_batch",
        capture_scale,
    )
    simulator.simulate(_target().iloc[:2], np.array([1.0, 2.0]), n_simulations=20)
    assert received_scale == [4.5]


def test_incident_shock_scale_changes_red_flag_scores():
    model = RaceControlModel()
    base_scores = np.tile(np.arange(4.0), (20, 1))
    running_mask = np.ones_like(base_scores, dtype=bool)
    common = {
        "base_scores": base_scores,
        "running_mask": running_mask,
        "p_sc": 0.0,
        "p_vsc": 0.0,
        "p_red_flag": 1.0,
    }

    no_shock = model.simulate_race_control_disruptions_batch(
        **common,
        rng=np.random.default_rng(42),
        incident_shock_scale=0.0,
    )
    with_shock = model.simulate_race_control_disruptions_batch(
        **common,
        rng=np.random.default_rng(42),
        incident_shock_scale=5.0,
    )

    assert not np.array_equal(no_shock, with_shock)


def test_race_control_uses_layout_prior_and_circuit_override(tmp_path):
    config_path = tmp_path / "strategy_config.json"
    config_path.write_text(json.dumps({
        "circuit_priors": {
            "default": {
                "sc_probability": 0.5,
                "vsc_probability": 0.4,
                "red_flag_probability": 0.15,
            },
            "default_street": {
                "sc_probability": 0.7,
                "vsc_probability": 0.5,
                "red_flag_probability": 0.2,
            },
            "partial_street": {"red_flag_probability": 0.3},
        }
    }), encoding="utf-8")
    model = RaceControlModel(config_path)

    probabilities = model.get_circuit_event_probabilities(
        "partial_street",
        circuit_type="street",
    )

    assert probabilities["p_safety_car"] == 0.7
    assert probabilities["p_vsc"] == 0.5
    assert probabilities["p_red_flag"] == 0.3


def test_wet_weather_multiplier_changes_only_safety_car_probability(tmp_path):
    config_path = tmp_path / "strategy_config.json"
    config_path.write_text(json.dumps({
        "wet_weather": {"sc_probability_wet_multiplier": 2.0},
        "circuit_priors": {
            "default": {
                "sc_probability": 0.1,
                "vsc_probability": 0.2,
                "red_flag_probability": 0.3,
            },
        },
    }), encoding="utf-8")
    model = RaceControlModel(config_path)

    dry = model.get_circuit_event_probabilities("unknown")
    wet = model.get_circuit_event_probabilities("unknown", is_wet=True)

    assert wet["p_safety_car"] == 0.2
    assert wet["p_vsc"] == dry["p_vsc"] == 0.2
    assert wet["p_red_flag"] == dry["p_red_flag"] == 0.3


def test_lucky_pit_gain_is_shared_across_drivers_in_each_event():
    model = RaceControlModel()
    base_scores = np.tile(np.arange(8.0), (12, 1))
    running_mask = np.ones_like(base_scores, dtype=bool)
    scores = model.simulate_race_control_disruptions_batch(
        base_scores,
        running_mask,
        p_sc=1.0,
        p_vsc=0.0,
        p_red_flag=0.0,
        rng=np.random.default_rng(42),
    )
    compressed = base_scores.mean(axis=1, keepdims=True) + 0.75 * (
        base_scores - base_scores.mean(axis=1, keepdims=True)
    )
    gains = scores - compressed

    for row in gains:
        distinct_gains = np.unique(np.round(row[row != 0.0], 10))
        assert len(distinct_gains) <= 1


@pytest.mark.slow
def test_10k_and_25k_draw_depth():
    simulator = MonteCarloSimulator(_config())
    target = _target()
    scores = np.arange(1.0, 23.0)
    r10, m10 = simulator.simulate(target, scores, n_simulations=10000)
    r25, m25 = simulator.simulate(target, scores, n_simulations=25000)
    assert m10["n_simulations"] == 10000
    assert m25["n_simulations"] == 25000
    assert len(r10) == len(r25) == 22


def test_fixed_seed_is_deterministic():
    target = _target()
    scores = np.linspace(1.0, 22.0, 22)
    simulator_a = MonteCarloSimulator(_config())
    simulator_b = MonteCarloSimulator(_config())
    result_a, _ = simulator_a.simulate(target, scores, n_simulations=200)
    result_b, _ = simulator_b.simulate(target, scores, n_simulations=200)
    pd.testing.assert_frame_equal(result_a, result_b)


def test_probability_monotonicity():
    simulator = MonteCarloSimulator(_config())
    result, _ = simulator.simulate(_target(), np.linspace(1.5, 21.5, 22), n_simulations=1000)
    for _, row in result.iterrows():
        assert row["WinProbability"] <= row["Top3Probability"] + 1e-4
        assert row["Top3Probability"] <= row["Top5Probability"] + 1e-4
        assert row["Top5Probability"] <= row["PointsProbability"] + 1e-4


def test_nan_grid_and_pit_lane_are_handled():
    target = _target()
    target["GridPosition"] = np.nan
    target["is_pit_lane_start"] = np.nan
    simulator = MonteCarloSimulator(_config())
    result, _ = simulator.simulate(target, np.arange(1.0, 23.0), n_simulations=100)
    assert len(result) == 22
    assert not result["ExpectedFinish"].isna().any()


def test_residual_sigma_floor():
    simulator = MonteCarloSimulator(_config())
    full_target = _target()
    _, meta = simulator.simulate(
        full_target,
        np.arange(1.0, len(full_target) + 1.0),
        residuals=np.array([0.01, -0.01, 0.02, 0.0, -0.02]),
        n_simulations=100,
    )
    assert meta["calibrated_sigma"] == 1.5

    # Sparse-grid n < 20 scaling clamps 1.5 * (2 / 20) to the 1.20 floor
    _, meta_sparse = simulator.simulate(
        full_target.iloc[:2],
        np.array([1.0, 2.0]),
        residuals=np.array([0.01, -0.01, 0.02, 0.0, -0.02]),
        n_simulations=100,
    )
    assert meta_sparse["calibrated_sigma"] == 1.2


def test_non_finite_residual_sigma_and_dnf_rate_use_fallbacks():
    simulator = MonteCarloSimulator(_config())
    _, meta = simulator.simulate(
        _target(),
        np.arange(1.0, 23.0),
        residuals=np.array([np.nan, np.inf, -np.inf]),
        empirical_dnf_rate=np.nan,
        n_simulations=100,
    )
    assert meta["calibrated_sigma"] == 2.85
    assert meta["empirical_dnf_prob"] == 0.158


def test_dnf_fallback_probability_is_configured():
    assert _config()["monte_carlo"]["fallback_dnf_prob"] == 0.158


def test_driver_specific_dnf_probabilities_are_reported():
    simulator = MonteCarloSimulator(_config())
    simulator.enable_weather = False
    target = _target().iloc[:2].copy()
    result, _ = simulator.simulate(
        target,
        np.array([1.0, 2.0]),
        driver_dnf_probs=np.array([0.0, 1.0]),
        driver_dnf_driver_ids=target["Abbreviation"].tolist(),
        n_simulations=500,
    )
    assert result.loc[result["Abbreviation"] == "D1", "DNFProbability"].iloc[0] == 0.0
    assert result.loc[result["Abbreviation"] == "D2", "DNFProbability"].iloc[0] == 100.0


def test_driver_specific_dnf_probability_alignment_is_validated():
    simulator = MonteCarloSimulator(_config())
    target = _target().iloc[:2].copy()
    with pytest.raises(ValueError, match="one-dimensional vector"):
        simulator.simulate(target, np.array([1.0, 2.0]), driver_dnf_probs=np.array([0.5]), n_simulations=10)
    with pytest.raises(ValueError, match="ordering"):
        simulator.simulate(
            target,
            np.array([1.0, 2.0]),
            driver_dnf_probs=np.array([0.1, 0.2]),
            driver_dnf_driver_ids=["D2", "D1"],
            n_simulations=10,
        )


def test_vectorized_percentile_ordering_and_dns_exclusion():
    simulator = MonteCarloSimulator(_config())
    target = _target()
    target.loc[20, "StartingGridStatus"] = "DNS"
    target.loc[21, "StartingGridStatus"] = "DSQ"
    result, summary = simulator.simulate(target, np.linspace(1.0, 22.0, 22), n_simulations=1000)

    assert summary["active_driver_count"] == 20
    assert summary["driver_count"] == 22
    active = result[result["StartingGridStatus"] == "CLASSIFIED"]
    assert (active["P5"] <= active["P25"]).all()
    assert (active["P25"] <= active["P50"]).all()
    assert (active["P50"] <= active["P75"]).all()
    assert (active["P75"] <= active["P95"]).all()
    for col in ("WinProbability", "Top3Probability", "Top5Probability", "PointsProbability", "DNFProbability"):
        assert (active[col] >= 0.0).all() and (active[col] <= 100.0).all()

    non_starters = result[result["StartingGridStatus"].isin(["DNS", "DSQ"])]
    assert len(non_starters) == 2
    assert non_starters["ExpectedFinish"].isna().all()
    assert (non_starters["WinProbability"] == 0.0).all()


def test_capability_defaults_and_incident_shock_scale():
    simulator = MonteCarloSimulator({})
    assert simulator.enable_race_control is True
    assert simulator.enable_weather is False
    assert simulator.enable_pit_strategy is False
    assert simulator.incident_scale == 1.5


@pytest.mark.parametrize("bad_sigma,expected", [(0.0, 1.2), (-2.5, 1.2), (np.nan, 2.85)])
def test_pace_sigma_clamped_and_validated(bad_sigma, expected):
    simulator = MonteCarloSimulator(_config())
    _, meta = simulator.simulate(
        _target(),
        np.arange(1.0, 23.0),
        pace_sigma=bad_sigma,
        n_simulations=50,
    )
    assert meta["calibrated_sigma"] == expected


def test_dnf_drivers_receive_zero_win_and_top3_probability():
    simulator = MonteCarloSimulator(_config())
    simulator.enable_weather = False
    target = _target().iloc[:4].copy()
    result, _ = simulator.simulate(
        target,
        np.array([1.0, 2.0, 3.0, 4.0]),
        driver_dnf_probs=np.array([1.0, 1.0, 1.0, 1.0]),
        driver_dnf_driver_ids=target["Abbreviation"].tolist(),
        n_simulations=100,
    )
    assert (result["WinProbability"] == 0.0).all()
    assert (result["Top3Probability"] == 0.0).all()
