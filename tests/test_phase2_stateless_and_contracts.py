"""Phase 2 tests: stateless execution, thread-safe registries, no side-channels, and boundary schemas."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from apexgrid.data.data_loader import DataLoader
from apexgrid.data.data_validator import DataValidator
from apexgrid.data.roster_resolver import RosterResolver
from apexgrid.data.schemas import SchemaValidationError
from apexgrid.pipeline.contracts import CapabilitiesSpec
from apexgrid.pipeline.race_prediction_pipeline import RacePredictionPipeline
from apexgrid.simulation.monte_carlo import MonteCarloSimulator
from apexgrid.utils.driver_mapping import DRIVER_CATALOG, DriverRegistry
from apexgrid.utils.team_mapping import TEAM_ALIASES, TeamRegistry


def test_stateless_engines_do_not_mutate_self_across_concurrent_calls(isolated_root, fast_mc_config, synthetic_grid_20):
    pipeline = RacePredictionPipeline(root_dir=isolated_root)
    orig_trainer_cols = list(pipeline.model_trainer.feature_cols)
    orig_eval_cols = list(pipeline.model_evaluator.feature_cols)
    orig_pred_cols = list(pipeline.predictor.feature_cols)
    orig_fe_grid = pipeline.feature_engineer.expected_grid_size

    races = pd.DataFrame([
        {
            "Year": 2026,
            "Round": r,
            "Abbreviation": f"D{i:02d}",
            "TeamName": f"Team{i % 5}",
            "Position": i + 1,
            "GridPosition": i + 1,
            "Status": "Finished",
            "Points": float(max(0, 25 - i * 2)),
            "Race": f"Race {r}",
        }
        for r in range(1, 5)
        for i in range(10)
    ])
    qualis = pd.DataFrame([
        {
            "Year": 2026,
            "Round": r,
            "Abbreviation": f"D{i:02d}",
            "TeamName": f"Team{i % 5}",
            "Position": i + 1,
            "Q1": 80.0 + i * 0.2,
        }
        for r in range(1, 5)
        for i in range(10)
    ])

    def worker(idx: int):
        caps = CapabilitiesSpec(
            race_pace_intelligence=True,
            tire_degradation_modeling=(idx % 2 == 0),
            pit_strategy_simulator=False,
            race_control_model=(idx % 2 == 1),
            weather_aware_prediction=False,
        )
        train_df = pipeline.feature_engineer.build_training_dataset(
            races_df=races,
            qualis_df=qualis,
            practice_sessions_by_round={r: {} for r in range(1, 5)},
            train_rounds=[1, 2, 3, 4],
            stage="after_qualifying",
            capabilities=caps,
            expected_grid_size=10 + (idx % 3),
        )
        subset_cols = ["grid_norm", "quali_pos_norm"] if idx % 2 == 0 else ["grid_norm", "driver_finish_ewma"]
        imp, rf, xgb_m, ridge_m, used_cols = pipeline.model_trainer.fit(
            train_df, return_ridge=True, feature_cols=subset_cols
        )
        assert list(used_cols) == subset_cols
        target_df = train_df[train_df["Round"] == 4].drop(columns=["ActualFinish"]).reset_index(drop=True)
        _, scores = pipeline.predictor.predict_deterministic(
            target_df=target_df,
            imputer=imp,
            rf_model=rf,
            xgb_model=xgb_m,
            ridge_model=ridge_m,
            feature_cols=subset_cols,
        )
        res, _ = pipeline.simulator.simulate(
            target_df=target_df,
            deterministic_scores=scores,
            n_simulations=40,
            seed=42 + idx,
            enable_race_control=caps.race_control_model,
            enable_weather=caps.weather_aware_prediction,
            enable_pit_strategy=caps.pit_strategy_simulator,
        )
        return res["ExpectedFinish"].to_numpy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))

    assert len(results) == 8
    assert pipeline.model_trainer.feature_cols == orig_trainer_cols
    assert pipeline.model_evaluator.feature_cols == orig_eval_cols
    assert pipeline.predictor.feature_cols == orig_pred_cols
    assert pipeline.feature_engineer.expected_grid_size == orig_fe_grid
    assert not hasattr(pipeline, "dnf_hazard_model")
    assert not hasattr(pipeline, "_run_lock")


def test_monte_carlo_no_side_channel_state(isolated_root, fast_mc_config, synthetic_grid_20):
    sim = MonteCarloSimulator(fast_mc_config, root_dir=isolated_root)
    _, meta_default = sim.simulate(synthetic_grid_20, np.arange(1.0, 21.0), n_simulations=25, seed=7)
    assert not hasattr(sim, "last_sim_finishes")
    assert "sim_finishes" not in meta_default

    _, meta_with_mat = sim.simulate(
        synthetic_grid_20, np.arange(1.0, 21.0), n_simulations=25, seed=7, return_finish_matrix=True
    )
    assert not hasattr(sim, "last_sim_finishes")
    assert meta_with_mat["sim_finishes"].shape == (25, 20)


def test_thread_safe_registries_and_roster_resolver_isolation(isolated_root):
    d_reg = DriverRegistry()
    t_reg = TeamRegistry()

    def fuzz(idx: int):
        df = pd.DataFrame([
            {
                "Abbreviation": f"Z{idx:02d}",
                "FullName": f"Fuzz Driver {idx}",
                "TeamName": f"Fuzz Motorsport {idx} F1 Team",
                "DriverNumber": 70 + idx,
            }
        ])
        d_reg.register_from_df(df)
        t_reg.register_from_df(df)
        assert d_reg.normalize_code(f"Fuzz Driver {idx}") == f"Z{idx:02d}"
        assert t_reg.normalize(f"Fuzz Motorsport {idx} F1 Team") != "Unknown"

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fuzz, range(16)))

    assert "Z00" not in DRIVER_CATALOG
    assert "FUZZ MOTORSPORT 0 F1 TEAM" not in TEAM_ALIASES

    resolver = RosterResolver(root_dir=isolated_root)
    unseen_df = pd.DataFrame([
        {"Abbreviation": "ZZZ", "FullName": "Zeta Unseen", "TeamName": "Zeta Racing", "DriverNumber": 99}
    ])
    roster = resolver._extract_from_dataframe(unseen_df, "test", "HIGH", 2027)
    assert len(roster) == 1
    assert "ZZZ" not in DRIVER_CATALOG
    assert "ZETA RACING" not in TEAM_ALIASES


def test_boundary_validation_and_schema_drift(isolated_root):
    ok_none, errs_none = DataValidator.validate_target_grid(None)
    assert not ok_none
    assert "None" in errs_none[0]

    bad_train = pd.DataFrame([
        {"Round": 1, "Abbreviation": "VER", "ActualFinish": np.nan, "GridPosition": 1}
    ])
    ok_train, errs_train = DataValidator.validate_training_dataset(bad_train)
    assert not ok_train
    assert any("ActualFinish" in e for e in errs_train)

    season_dir = isolated_root / "data" / "raw" / "season" / "2026"
    season_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"Round": 1, "Abbreviation": "VER"}]).to_csv(season_dir / "2026_round_1_race.csv", index=False)
    loader = DataLoader(root_dir=isolated_root)
    with pytest.raises(SchemaValidationError, match="ingest_race"):
        loader.load_season_rounds(2026, [1])
