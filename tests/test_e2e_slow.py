"""Slow end-to-end tests: full ML fits, 10k/25k MC draws, walk-forward calibration, and CLI integration."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from apexgrid.cli.typer_app import app
from apexgrid.models.evaluate import ModelEvaluator
from apexgrid.models.train import ModelTrainer
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.simulation.monte_carlo import MonteCarloSimulator


@pytest.mark.slow
def test_rf_and_xgb_hyperparameters(model_config, rng):
    features = model_config["features"]
    df = pd.DataFrame({f: rng.standard_normal(60) for f in features})
    df["ActualFinish"] = rng.integers(1, 21, size=60)
    df["PaceEligible"] = 1

    _, rf, xgb_model, _, _ = ModelTrainer(model_config).fit(df, return_ridge=True)
    assert rf.n_estimators == 500
    assert rf.max_depth == 6
    assert rf.min_samples_leaf == 4
    assert rf.random_state == 42

    params = xgb_model.get_params()
    assert params["n_estimators"] == 250
    assert params["max_depth"] == 3
    assert params["learning_rate"] == pytest.approx(0.015)
    assert params["min_child_weight"] == 2
    assert params["reg_alpha"] == pytest.approx(1.0)
    assert params["reg_lambda"] == pytest.approx(2.0)


@pytest.mark.slow
def test_10k_and_25k_monte_carlo_draw_depth(model_config, synthetic_grid_20):
    sim = MonteCarloSimulator(model_config)
    scores = np.arange(1.0, 21.0)
    r10, m10 = sim.simulate(synthetic_grid_20, scores, n_simulations=10000)
    r25, m25 = sim.simulate(synthetic_grid_20, scores, n_simulations=25000)

    assert m10["n_simulations"] == 10000
    assert m25["n_simulations"] == 25000
    assert len(r10) == len(r25) == 20
    assert r25["WinProbability"].sum() == pytest.approx(100.0, abs=0.1)
    assert r25["Top3Probability"].sum() == pytest.approx(300.0, abs=0.1)


@pytest.mark.slow
def test_walk_forward_probabilistic_calibration_and_circuit_breakdown(rng):
    circuit_map = {1: "monza", 2: "monaco", 3: "silverstone", 4: "baku", 5: "spa"}
    df = pd.DataFrame(
        [
            {
                "Round": rnd,
                "Track": circuit_map[rnd],
                "Abbreviation": f"D{pos}",
                "ActualFinish": float(pos),
                "PaceEligible": 1,
                "f": float(pos) + rng.normal(0.0, 0.2),
            }
            for rnd in range(1, 6)
            for pos in range(1, 11)
        ]
    )
    evaluator = ModelEvaluator(
        {"features": ["f"], "random_seed": 42, "validation": {"min_train_rounds": 3, "min_train_samples": 6}, "models": {}}
    )
    cal = evaluator.evaluate_probabilistic_calibration(df, n_simulations=500)
    assert cal["status"] == "CHRONOLOGICAL_WALK_FORWARD"
    assert cal["validation_rounds"] == [4, 5]
    assert 0.0 <= cal["ranked_probability_score"] <= 1.0

    wf = evaluator.evaluate_walk_forward(df)
    assert [m["circuit_key"] for m in wf["fold_metadata"]] == ["baku", "spa"]
    assert [m["circuit_type"] for m in wf["fold_metadata"]] == ["street", "permanent"]
    assert set(wf["circuit_type_breakdown"].keys()) == {"street", "permanent"}


@pytest.mark.slow
def test_capability_ablation_preserves_feature_engineer_flags(isolated_root):
    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    pipeline.feature_engineer.enable_tire_degradation = False
    pipeline.feature_engineer.enable_pit_strategy = False
    pipeline.feature_engineer.enable_weather = False

    races = pd.DataFrame(
        [
            {"Round": r, "Abbreviation": d, "TeamName": t, "GridPosition": p, "Position": p, "ActualFinish": p, "Status": "Finished"}
            for r in (1, 2)
            for p, (d, t) in enumerate([("VER", "Red Bull"), ("NOR", "McLaren")], start=1)
        ]
    )
    qualis = races[["Round", "Abbreviation", "TeamName", "Position"]].copy()

    ablation = pipeline.evaluate_capability_ablation(
        races_df=races,
        qualis_df=qualis,
        practice_sessions_by_round={1: {}, 2: {}},
        train_rounds=[1, 2],
        capability_profiles={
            "baseline": {"race_pace_intelligence": True, "tire_degradation_modeling": False, "pit_strategy_simulator": False, "weather_aware_prediction": False},
            "all_enabled": {"race_pace_intelligence": True, "tire_degradation_modeling": True, "pit_strategy_simulator": True, "weather_aware_prediction": True},
        },
    )
    assert [p["profile"] for p in ablation["profiles"]] == ["baseline", "all_enabled"]
    assert pipeline.feature_engineer.enable_tire_degradation is False
    assert pipeline.feature_engineer.enable_pit_strategy is False
    assert pipeline.feature_engineer.enable_weather is False


@pytest.mark.slow
def test_end_to_end_pipeline_and_validate_cli(isolated_root, synthetic_season_data):
    races, qualis, sessions = synthetic_season_data
    season_dir = isolated_root / "data" / "raw" / "season" / "2026"
    season_dir.mkdir(parents=True, exist_ok=True)
    for rnd in range(1, 5):
        races[races["Round"] == rnd].to_csv(season_dir / f"2026_round_{rnd}_race.csv", index=False)
        qualis[qualis["Round"] == rnd].to_csv(season_dir / f"2026_round_{rnd}_qualifying.csv", index=False)
        sessions[rnd]["fp1"].to_csv(season_dir / f"2026_round_{rnd}_fp1.csv", index=False)
        if "sprint_race" in sessions[rnd]:
            sessions[rnd]["sprint_race"].to_csv(season_dir / f"2026_round_{rnd}_sprint_race.csv", index=False)
    sessions[5]["fp1"].to_csv(season_dir / "2026_round_5_fp1.csv", index=False)
    qualis[qualis["Round"] == 5].to_csv(season_dir / "2026_round_5_qualifying.csv", index=False)

    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    events = {
        rnd: SimpleNamespace(round_number=rnd, circuit_key="monza", event_name="Italian Grand Prix", is_sprint=(rnd == 2))
        for rnd in range(1, 6)
    }

    with (
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_round", side_effect=lambda y, r: events.get(r)),
        patch("apexgrid.data.calendar_service.CalendarService.get_event_by_circuit", return_value=events[5]),
        patch("apexgrid.data.calendar_service.CalendarService.get_season_schedule", return_value=list(events.values())),
        patch("apexgrid.data.grid_retriever.StartingGridRetriever._fetch_f1_website_live", return_value=None),
        patch("apexgrid.data.grid_retriever.StartingGridRetriever._fetch_openf1_live", return_value=None),
    ):
        q_res = pipeline.qualifying_predictor.predict(track_key="monza", year=2026, round_num=5, stage="after_fp1", model="auto")
        assert len(q_res["predictions"]) == 20
        assert q_res["calibration_source"] == "walk_forward_oof"

        r_res = pipeline.run(track_key="monza", year=2026, round_num=5, stage="after_qualifying", model="auto", n_simulations=100)
        assert len(r_res["predictions"]) == 20
        assert r_res["is_out_of_sample"] is True
        assert r_res["selected_mae"] is not None

        with patch("apexgrid.pipeline.race_prediction_pipeline.RacePredictionPipeline", return_value=pipeline):
            cli_res = CliRunner().invoke(
                app, ["validate", "--track", "monza", "--year", "2026", "--stage", "after_qualifying"]
            )
            assert cli_res.exit_code == 0, cli_res.output
            assert "PASSED" in cli_res.output
